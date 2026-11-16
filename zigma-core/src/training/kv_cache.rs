//! High-Performance KV-Cache for Autoregressive Transformer Inference.
//!
//! Provides pre-allocated, cache-aligned Key-Value buffers for single-token
//! autoregressive decode steps, eliminating redundant $O(N^2)$ recomputation of
//! prior sequence activations. Supports sliding-window context eviction when
//! exceeding maximum sequence capacity.

/// KV-Cache buffer for a single Transformer layer.
#[derive(Debug, Clone)]
pub struct LayerKvCache {
    /// Maximum sequence length capacity
    pub max_seq_len: usize,
    /// Embedding dimension $d_{model}$
    pub d_model: usize,
    /// Key cache buffer [max_seq_len * d_model]
    pub k_cache: Vec<f32>,
    /// Value cache buffer [max_seq_len * d_model]
    pub v_cache: Vec<f32>,
    /// Number of active tokens currently stored in this layer's cache
    pub current_len: usize,
}

impl LayerKvCache {
    /// Creates a new zero-initialized KV cache for a layer.
    pub fn new(max_seq_len: usize, d_model: usize) -> Self {
        Self {
            max_seq_len,
            d_model,
            k_cache: vec![0.0; max_seq_len * d_model],
            v_cache: vec![0.0; max_seq_len * d_model],
            current_len: 0,
        }
    }

    /// Resets the cache to empty state without reallocating buffers.
    pub fn clear(&mut self) {
        self.current_len = 0;
        self.k_cache.fill(0.0);
        self.v_cache.fill(0.0);
    }

    /// Appends key and value vectors ($1 \times d_{model}$) to the layer's cache.
    /// Returns the assigned sequence slot index.
    pub fn append(&mut self, k: &[f32], v: &[f32]) -> usize {
        assert_eq!(k.len(), self.d_model, "Key dimension must match d_model");
        assert_eq!(v.len(), self.d_model, "Value dimension must match d_model");

        if self.current_len < self.max_seq_len {
            let slot = self.current_len;
            let offset = slot * self.d_model;
            self.k_cache[offset..offset + self.d_model].copy_from_slice(k);
            self.v_cache[offset..offset + self.d_model].copy_from_slice(v);
            self.current_len += 1;
            slot
        } else {
            // Sliding window eviction: shift left by 1 token
            let shift_len = (self.max_seq_len - 1) * self.d_model;
            self.k_cache
                .copy_within(self.d_model..self.max_seq_len * self.d_model, 0);
            self.v_cache
                .copy_within(self.d_model..self.max_seq_len * self.d_model, 0);

            // Insert at the final slot
            self.k_cache[shift_len..shift_len + self.d_model].copy_from_slice(k);
            self.v_cache[shift_len..shift_len + self.d_model].copy_from_slice(v);
            self.max_seq_len - 1
        }
    }

    /// Returns a slice of the cached keys up to the current sequence length.
    pub fn keys(&self) -> &[f32] {
        &self.k_cache[..self.current_len * self.d_model]
    }

    /// Returns a slice of the cached values up to the current sequence length.
    pub fn values(&self) -> &[f32] {
        &self.v_cache[..self.current_len * self.d_model]
    }
}

/// Full Multi-Layer KV-Cache for the entire Transformer model.
#[derive(Debug, Clone)]
pub struct ModelKvCache {
    /// Per-layer KV buffers
    pub layers: Vec<LayerKvCache>,
    /// Configured maximum sequence capacity
    pub max_seq_len: usize,
    /// Model hidden dimension
    pub d_model: usize,
}

impl ModelKvCache {
    /// Allocates KV cache buffers for all layers of a model.
    pub fn new(num_layers: usize, max_seq_len: usize, d_model: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layers.push(LayerKvCache::new(max_seq_len, d_model));
        }
        Self {
            layers,
            max_seq_len,
            d_model,
        }
    }

    /// Clears all layers without reallocating heap memory.
    pub fn clear(&mut self) {
        for l in &mut self.layers {
            l.clear();
        }
    }

    /// Current sequence length across the model.
    pub fn current_len(&self) -> usize {
        self.layers.first().map(|l| l.current_len).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_layer_kv_cache_append_and_eviction() {
        let mut cache = LayerKvCache::new(3, 4);
        assert_eq!(cache.current_len, 0);

        // Append token 0
        let k0 = vec![1.0, 1.0, 1.0, 1.0];
        let v0 = vec![10.0, 10.0, 10.0, 10.0];
        let s0 = cache.append(&k0, &v0);
        assert_eq!(s0, 0);
        assert_eq!(cache.current_len, 1);

        // Append token 1
        let k1 = vec![2.0, 2.0, 2.0, 2.0];
        let v1 = vec![20.0, 20.0, 20.0, 20.0];
        let s1 = cache.append(&k1, &v1);
        assert_eq!(s1, 1);
        assert_eq!(cache.current_len, 2);

        // Append token 2 (capacity full)
        let k2 = vec![3.0, 3.0, 3.0, 3.0];
        let v2 = vec![30.0, 30.0, 30.0, 30.0];
        let s2 = cache.append(&k2, &v2);
        assert_eq!(s2, 2);
        assert_eq!(cache.current_len, 3);

        // Append token 3 (should slide: drop token 0, keep token 1 & 2, append token 3)
        let k3 = vec![4.0, 4.0, 4.0, 4.0];
        let v3 = vec![40.0, 40.0, 40.0, 40.0];
        let s3 = cache.append(&k3, &v3);
        assert_eq!(s3, 2);
        assert_eq!(cache.current_len, 3);

        // Verify slot 0 is now k1, slot 1 is k2, slot 2 is k3
        let keys = cache.keys();
        assert_eq!(&keys[0..4], &[2.0, 2.0, 2.0, 2.0]);
        assert_eq!(&keys[4..8], &[3.0, 3.0, 3.0, 3.0]);
        assert_eq!(&keys[8..12], &[4.0, 4.0, 4.0, 4.0]);
    }
}
