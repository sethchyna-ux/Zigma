# Architectural Specification: Tenant Context Isolation & Ephemeral Memory Zeroization

**Document ID:** ARCH-ZIGMA-SEC-006  
**Author:** Senior Backend Developer  
**Status:** Approved / Implemented  
**Target Systems:** `zigma-core::security::tenant`  
**Parent Epic:** Epic #11 (Level 3 ADLC - Private Context Isolation & Cryptographic Tenancy)  
**Backlog Ticket:** Ticket #12 (`46f73490-b994-432c-a4a1-f18835816147`)  
**Compliance Standards:** ISO 42001 (Section A.9), GDPR (Article 32 Security of Processing), HIPAA (164.312 Technical Safeguards)

---

## 1. Executive Summary & Threat Model

Deploying multi-tenant generative AI runtimes across shared compute and memory hardware introduces acute security challenges:
1. **Cross-Tenant Context Pollution:** Accidental bleed of cached prompt prefixes, attention state (KV cache), or retrieved RAG context between distinct tenant organizations.
2. **Cold-Boot Memory Forensics:** Sensitive user credentials, proprietary code snippets, and personally identifiable information (PII) persisting in dirty deallocated heap pages after session teardown.
3. **Concurrent Namespace Collisions:** Multi-threaded inference streams sharing in-memory vector stores or caching layers susceptible to race-induced cross-tenant lookups.

To achieve **Level 3 ADLC (Private Context Isolation & Cryptographic Tenancy)**, Zigma implements strict kernel-like namespace segregation and hardware-level volatile memory zeroization across all ephemeral context allocations.

---

## 2. Tenant Context & Lifecycle State Machine

### 2.1 Topology

Each cognitive turn and execution stream is bound to a validated `TenantContext`:

```
┌─────────────────────────────────────────────────────────────┐
│                        TenantContext                        │
├─────────────────────────────┬───────────────────────────────┤
│ TenantId                    │ Strongly typed UUID/Slug      │
│ SessionId                   │ Ephemeral stream identifier   │
│ IsolationBoundary           │ Process, Cryptographic, TEE   │
│ TenantLifecycleState        │ Active, Suspended, Flushing,  │
│                             │ Terminated                    │
│ created_at_epoch_ms         │ High-resolution timestamp     │
│ metadata                    │ Tenant attributes & tags      │
└─────────────────────────────┴───────────────────────────────┘
```

### 2.2 Lifecycle Transitions

```
    [Initializing]
          │
          ▼
      [Active] ◄────────┐
       │     │          │
       │     ▼          │
       │  [Suspended] ──┘
       │     │
       ▼     ▼
     [Flushing] (Eviction & Zeroization)
          │
          ▼
    [Terminated] (Irreversible Terminal State)
```

- Any attempt to execute reads, writes, or searches under an inactive or terminated context produces an explicit `TenantSecurityError::TenantTerminated` or `TenantSecurityError::InactiveContext`.
- State transitions are strictly validated to prevent resurrected sessions.

---

## 3. Strict Namespace Segregation

### 3.1 In-Memory KV Cache (`TenantKvCache`)
- Storage model uses partitioned two-level associative maps: `HashMap<TenantId, HashMap<String, (SessionId, ZeroizingBuffer)>>`.
- Key lookups are strictly scoped to `ctx.tenant_id`.
- If Tenant B queries Key `K`, it only searches Tenant B's partition. Tenant A's Key `K` is entirely invisible (`None`).
- Explicit cross-tenant access attempts via `get_or_deny(&ctx, &target_tenant, key)` trip an automated `TenantSecurityError::CrossTenantAccessViolation`.

### 3.2 Embedding Registry (`TenantEmbeddingRegistry`)
- Document and chunk vectors (`EphemeralScratchVector`) are indexed under `TenantId`.
- Similarity search operations (`search(&ctx, query, top_k)`) calculate cosine distance strictly over vectors belonging to `ctx.tenant_id`. Foreign tenant vectors are bypassed completely at the lookup root.

### 3.3 Prompt Assembly Buffer (`PromptAssemblyBuffer`)
- Scratchpad used to assemble system instructions, retrieved RAG chunks, and user queries prior to model inference.
- Bound to `(TenantId, SessionId)`.
- Concurrent or cross-tenant append/assemble calls trigger immediate access violations.

---

## 4. Mechanical Sympathy & Ephemeral Memory Zeroization

In modern managed and systems runtimes, deallocating a vector or string merely updates allocator free-lists without erasing physical heap pages. Forensic analysis or subsequent uninitialized page allocations could leak plaintexts.

### 4.1 Volatile Zeroization Protocol
Zigma employs `zeroize` with explicit `write_volatile` barriers to prevent LLVM optimization passes from eliminating memory wipes:

```rust
impl Zeroize for ZeroizingBuffer {
    fn zeroize(&mut self) {
        for byte in self.data.iter_mut() {
            unsafe {
                std::ptr::write_volatile(byte as *mut u8, 0u8);
            }
        }
    }
}
```

- **`ZeroizingBuffer`**: Wraps raw byte buffers, wiping all bytes to `0x00` on drop.
- **`EphemeralScratchVector`**: Wraps `Vec<f32>` embedding and activation buffers, zeroing all IEEE 754 float values to `0.0f32` on drop.
- **`PromptAssemblyBuffer`**: Implements `ZeroizeOnDrop`, scrubbing system prompts, retrieved contexts, and scratchpad strings when the prompt assembly scope exits.
- **Session Eviction**: Calling `TenantIsolationManager::terminate_session()` triggers atomic removal of all cached KV entries, zeroizing their memory contents immediately.

---

## 5. Concurrency & Multi-Tenant Parallelism

`TenantIsolationManager` is engineered for thread-safe lock contention minimization:
- Uses fine-grained reader-writer locks (`std::sync::RwLock`).
- Parallel read queries across separate tenants execute concurrently without serialization stalls.
- Multi-tenant stress tests with 16 parallel threads verify zero race conditions and 100% boundary isolation.
