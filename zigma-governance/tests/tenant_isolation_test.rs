use std::sync::{Arc, Barrier};
use std::thread;
use zeroize::Zeroize;
use zigma_governance::security::tenant::{
    EphemeralScratchVector, IsolationBoundary, PromptAssemblyBuffer, TenantId,
    TenantIsolationManager, TenantLifecycleState, TenantSecurityError, ZeroizingBuffer,
};

#[test]
fn test_strict_namespace_segregation_and_unauthorized_cross_tenant_access_blocked() {
    let manager = TenantIsolationManager::new();

    let tenant_alpha = TenantId::new("enterprise-tenant-alpha");
    let tenant_beta = TenantId::new("enterprise-tenant-beta");

    let ctx_alpha = manager
        .create_session(
            tenant_alpha.clone(),
            IsolationBoundary::CryptographicBoundary,
        )
        .expect("Alpha session creation failed");

    let ctx_beta = manager
        .create_session(
            tenant_beta.clone(),
            IsolationBoundary::CryptographicBoundary,
        )
        .expect("Beta session creation failed");

    // 1. KV Cache segregation
    let cache_key = "user_financial_records_2026";
    let alpha_secret_payload = b"RESTRICTED_ALPHA_LEDGER_DATA_98765".to_vec();

    manager
        .kv_cache()
        .put(&ctx_alpha, cache_key, alpha_secret_payload.clone())
        .expect("Alpha put failed");

    // Beta attempts to read Alpha's key within its own context (should return None, not Alpha's data)
    let beta_lookup = manager
        .kv_cache()
        .get(&ctx_beta, cache_key)
        .expect("Beta lookup call should succeed");
    assert!(
        beta_lookup.is_none(),
        "Beta must never see Alpha's cache entry"
    );

    // Beta attempts explicit cross-tenant request for Alpha's resource
    let unauthorized_attempt =
        manager
            .kv_cache()
            .get_or_deny(&ctx_beta, &ctx_alpha.tenant_id, cache_key);
    assert!(matches!(
        unauthorized_attempt,
        Err(TenantSecurityError::CrossTenantAccessViolation {
            requesting_tenant,
            resource_tenant,
            ..
        }) if requesting_tenant == "enterprise-tenant-beta" && resource_tenant == "enterprise-tenant-alpha"
    ));

    // 2. Embedding Registry segregation
    let doc_id = "quarterly_earnings_report";
    let embedding_vector = vec![0.5, 0.5, 0.5, 0.5];

    manager
        .embedding_registry()
        .register(&ctx_alpha, doc_id, embedding_vector.clone())
        .expect("Alpha embedding registration failed");

    // Beta should find 0 documents when searching with same query vector
    let beta_search = manager
        .embedding_registry()
        .search(&ctx_beta, &embedding_vector, 10)
        .expect("Beta search failed");
    assert!(
        beta_search.is_empty(),
        "Beta search must return 0 results from Alpha's vector store"
    );

    // Alpha should find its document
    let alpha_search = manager
        .embedding_registry()
        .search(&ctx_alpha, &embedding_vector, 10)
        .expect("Alpha search failed");
    assert_eq!(alpha_search.len(), 1);
    assert_eq!(alpha_search[0].0, doc_id);

    // 3. Prompt Assembly Buffer segregation
    let mut alpha_prompt =
        PromptAssemblyBuffer::new(&ctx_alpha).expect("Prompt buffer creation failed");
    alpha_prompt
        .set_system_prompt(&ctx_alpha, "Confidential financial system prompt")
        .expect("Set prompt");

    // Beta attempts to mutate Alpha's prompt buffer
    let beta_tamper = alpha_prompt.append_context(&ctx_beta, "Tampered unauthorized context");
    assert!(matches!(
        beta_tamper,
        Err(TenantSecurityError::CrossTenantAccessViolation { .. })
    ));
}

#[test]
fn test_ephemeral_memory_zeroization_on_session_drop_and_eviction() {
    let manager = TenantIsolationManager::new();
    let tenant = TenantId::new("zeroization-audit-tenant");

    let ctx = manager
        .create_session(
            tenant.clone(),
            IsolationBoundary::SharedProcessIsolatedMemory,
        )
        .expect("Session creation failed");

    // 1. Test ZeroizingBuffer volatile zeroization
    let mut secret_buf = ZeroizingBuffer::new(b"DAY_ZERO_CRITICAL_CREDENTIAL_KEY".to_vec());
    assert!(!secret_buf.is_zeroed());
    assert_eq!(secret_buf.len(), 32);

    secret_buf.zeroize();
    assert!(secret_buf.is_zeroed());
    assert_eq!(secret_buf.as_bytes(), &[0u8; 32]);

    // 2. Test EphemeralScratchVector zeroization
    let mut scratch_vec = EphemeralScratchVector::new(vec![42.0, 1337.0, -99.9]);
    assert!(!scratch_vec.is_zeroed());

    scratch_vec.zeroize();
    assert!(scratch_vec.is_zeroed());
    assert_eq!(scratch_vec.as_slice(), &[0.0, 0.0, 0.0]);

    // 3. Test Session termination evicts and zeroizes KV store
    let session_key = "ephemeral_working_memory";
    manager
        .kv_cache()
        .put(&ctx, session_key, b"TEMPORARY_PII_BUFFER".to_vec())
        .expect("Put should succeed");

    assert_eq!(manager.kv_cache().tenant_entry_count(&ctx.tenant_id), 1);

    // Terminate session
    let terminated_ctx = manager
        .terminate_session(&ctx.session_id)
        .expect("Termination should succeed");

    assert_eq!(terminated_ctx.state, TenantLifecycleState::Terminated);
    assert_eq!(manager.kv_cache().tenant_entry_count(&ctx.tenant_id), 0);

    // Pre-existing cloned TenantContext handles must be revoked immediately without waiting for re-fetch.
    assert!(ctx.is_revoked());
    assert!(matches!(
        ctx.assert_active(),
        Err(TenantSecurityError::TenantTerminated { .. })
    ));
    assert!(matches!(
        manager.kv_cache().put(&ctx, "stale_put", b"DATA".to_vec()),
        Err(TenantSecurityError::TenantTerminated { .. })
    ));
    assert!(matches!(
        manager
            .embedding_registry()
            .register(&ctx, "stale_doc", vec![1.0]),
        Err(TenantSecurityError::TenantTerminated { .. })
    ));

    // Operations on terminated context must be refused
    let post_term_put = manager
        .kv_cache()
        .put(&terminated_ctx, "another_key", b"DATA".to_vec());
    assert!(matches!(
        post_term_put,
        Err(TenantSecurityError::TenantTerminated { .. })
    ));
}

#[test]
fn test_high_concurrency_multi_tenant_parallel_streams() {
    let manager = Arc::new(TenantIsolationManager::new());
    let num_tenants = 16;
    let iterations = 50;
    let barrier = Arc::new(Barrier::new(num_tenants));

    let mut handles = Vec::new();

    for tenant_idx in 0..num_tenants {
        let mgr = Arc::clone(&manager);
        let bar = Arc::clone(&barrier);
        let tenant_name = format!("tenant-{:02}", tenant_idx);

        let handle = thread::spawn(move || {
            let tenant_id = TenantId::new(tenant_name);
            let ctx = mgr
                .create_session(tenant_id.clone(), IsolationBoundary::CryptographicBoundary)
                .expect("Failed to create tenant session");

            bar.wait(); // Synchronize all 16 threads

            for i in 0..iterations {
                let key = format!("secret_key_{}", i);
                let payload = format!("VALUE_{}_{}", ctx.tenant_id, i).into_bytes();

                // Put KV
                mgr.kv_cache()
                    .put(&ctx, &key, payload.clone())
                    .expect("Put failed");

                // Get KV
                let val = mgr
                    .kv_cache()
                    .get(&ctx, &key)
                    .expect("Get failed")
                    .expect("Missing value");
                assert_eq!(val.as_bytes(), payload.as_slice());

                // Register Vector
                let vec = vec![
                    1.0 + (tenant_idx as f32),
                    (i as f32) * 0.1,
                    ((i * i) as f32) * 0.01 + 0.1,
                ];
                mgr.embedding_registry()
                    .register(&ctx, &key, vec.clone())
                    .expect("Embedding registration failed");

                // Search Vector
                let hits = mgr
                    .embedding_registry()
                    .search(&ctx, &vec, 5)
                    .expect("Search failed");
                assert!(!hits.is_empty());
                assert!(
                    hits.iter().any(|(hit_id, _)| hit_id == &key),
                    "Target key must be found in tenant search results"
                );
            }

            // Verify count
            assert_eq!(
                mgr.kv_cache().tenant_entry_count(&ctx.tenant_id),
                iterations
            );

            // Terminate session
            mgr.terminate_session(&ctx.session_id)
                .expect("Terminate session failed");
            assert_eq!(mgr.kv_cache().tenant_entry_count(&ctx.tenant_id), 0);
        });

        handles.push(handle);
    }

    for h in handles {
        h.join().expect("Thread crashed");
    }
}
