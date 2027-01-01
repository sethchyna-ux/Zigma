//! Reference tensor-parallel primitives used by row-split execution plans.
//!
//! A row-split weight matrix partitions its input (K) dimension across devices.
//! Each device computes a partial `M x N` product and an all-reduce sum combines
//! those partials.  This implementation is deliberately backend-independent so
//! the planner and correctness tests can validate the exact partition semantics
//! before dispatching equivalent WGPU kernels on each device.

use thiserror::Error;

use super::buffer_accounting::MultiGpuMemoryPlan;

#[derive(Debug, Error, PartialEq)]
pub enum TensorParallelError {
    #[error("matrix dimensions must be positive")]
    InvalidDimensions,
    #[error("input length {actual} does not match M*K ({expected})")]
    InputLength { actual: usize, expected: usize },
    #[error("weight length {actual} does not match K*N ({expected})")]
    WeightLength { actual: usize, expected: usize },
    #[error("tensor shard fractions must be non-empty")]
    EmptyShards,
    #[error("tensor shard fraction {index} is invalid: {fraction}")]
    InvalidFraction { index: usize, fraction: f64 },
    #[error("tensor shard fractions sum to {sum}, expected 1.0")]
    FractionSum { sum: f64 },
}

/// Executes a row-split matrix multiplication with an all-reduce over partials.
///
/// `weight` is laid out row-major as `[K, N]`; each shard owns a contiguous range
/// of rows. `shard_fractions` must sum to one and determines the K-row ranges.
/// The returned matrix is `[M, N]` and is numerically identical to a dense GEMM.
pub fn row_parallel_matmul(
    input: &[f32],
    weight: &[f32],
    m: usize,
    k: usize,
    n: usize,
    shard_fractions: &[f64],
) -> Result<Vec<f32>, TensorParallelError> {
    if m == 0 || k == 0 || n == 0 {
        return Err(TensorParallelError::InvalidDimensions);
    }
    let mk = m
        .checked_mul(k)
        .ok_or(TensorParallelError::InvalidDimensions)?;
    let kn = k
        .checked_mul(n)
        .ok_or(TensorParallelError::InvalidDimensions)?;
    let mn = m
        .checked_mul(n)
        .ok_or(TensorParallelError::InvalidDimensions)?;
    if input.len() != mk {
        return Err(TensorParallelError::InputLength {
            actual: input.len(),
            expected: mk,
        });
    }
    if weight.len() != kn {
        return Err(TensorParallelError::WeightLength {
            actual: weight.len(),
            expected: kn,
        });
    }
    let ranges = shard_ranges(k, shard_fractions)?;
    let mut output = vec![0.0f32; mn];

    // Each iteration is the local GEMM on one device. Adding into `output` is
    // the all-reduce sum; the sequential reference keeps the operation
    // deterministic while preserving the exact distributed math.
    for (start, end) in ranges {
        for row in 0..m {
            let out_row = &mut output[row * n..(row + 1) * n];
            for inner in start..end {
                let a = input[row * k + inner];
                if a == 0.0 {
                    continue;
                }
                let w_row = &weight[inner * n..(inner + 1) * n];
                for (o, &w) in out_row.iter_mut().zip(w_row) {
                    *o += a * w;
                }
            }
        }
    }
    Ok(output)
}

/// Executes a row-split GEMM using the shard proportions recorded by a planner
/// memory plan. This is the bridge from serialized planning artifacts to the
/// concrete tensor-parallel primitive.
pub fn row_parallel_matmul_for_plan(
    input: &[f32],
    weight: &[f32],
    m: usize,
    k: usize,
    n: usize,
    plan: &MultiGpuMemoryPlan,
) -> Result<Vec<f32>, TensorParallelError> {
    let fractions = plan
        .devices
        .iter()
        .map(|device| device.row_split_fraction)
        .collect::<Option<Vec<_>>>()
        .ok_or(TensorParallelError::EmptyShards)?;
    row_parallel_matmul(input, weight, m, k, n, &fractions)
}

/// Converts proportional shard sizes into contiguous, gap-free K-row ranges.
pub fn shard_ranges(
    total_rows: usize,
    shard_fractions: &[f64],
) -> Result<Vec<(usize, usize)>, TensorParallelError> {
    if shard_fractions.is_empty() {
        return Err(TensorParallelError::EmptyShards);
    }
    let mut sum = 0.0;
    for (index, fraction) in shard_fractions.iter().copied().enumerate() {
        if !fraction.is_finite() || fraction <= 0.0 {
            return Err(TensorParallelError::InvalidFraction { index, fraction });
        }
        sum += fraction;
    }
    if (sum - 1.0).abs() > 1e-9 {
        return Err(TensorParallelError::FractionSum { sum });
    }

    let mut ranges = Vec::with_capacity(shard_fractions.len());
    let mut start = 0usize;
    let mut cumulative = 0.0;
    for (index, fraction) in shard_fractions.iter().copied().enumerate() {
        cumulative += fraction;
        let end = if index + 1 == shard_fractions.len() {
            total_rows
        } else {
            (total_rows as f64 * cumulative).round() as usize
        };
        let end = end.clamp(start, total_rows);
        ranges.push((start, end));
        start = end;
    }
    // Positive fractions can still round away a row for very small matrices;
    // assigning the remainder to the final shard guarantees full coverage.
    if let Some(last) = ranges.last_mut() {
        last.1 = total_rows;
    }
    Ok(ranges)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense(input: &[f32], weight: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut output = vec![0.0; m * n];
        for row in 0..m {
            for col in 0..n {
                for inner in 0..k {
                    output[row * n + col] += input[row * k + inner] * weight[inner * n + col];
                }
            }
        }
        output
    }

    #[test]
    fn row_split_all_reduce_matches_dense_gemm() {
        let input = (0..15).map(|value| value as f32 * 0.25).collect::<Vec<_>>();
        let weight = (0..20)
            .map(|value| value as f32 * -0.125)
            .collect::<Vec<_>>();
        let expected = dense(&input, &weight, 3, 5, 4);
        let actual = row_parallel_matmul(&input, &weight, 3, 5, 4, &[0.4, 0.6]).unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn shard_ranges_are_gap_free_and_cover_all_rows() {
        let ranges = shard_ranges(7, &[0.33, 0.33, 0.34]).unwrap();
        assert_eq!(ranges, vec![(0, 2), (2, 5), (5, 7)]);
    }

    #[test]
    fn invalid_shards_are_rejected() {
        assert_eq!(
            row_parallel_matmul(&[1.0], &[1.0], 1, 1, 1, &[]),
            Err(TensorParallelError::EmptyShards)
        );
        assert!(matches!(
            shard_ranges(4, &[0.5, 0.25]),
            Err(TensorParallelError::FractionSum { .. })
        ));
    }

    #[test]
    fn planner_row_fractions_drive_execution() {
        let devices = vec![
            crate::compute::GpuDevice::new(0, "a", 8 << 30, 7 << 30),
            crate::compute::GpuDevice::new(1, "b", 8 << 30, 7 << 30),
        ];
        let model = crate::compute::ModelSpec::new_transformer("test", 2, 4, 8, 2, 2, 4.0, 0);
        let plan = crate::compute::MemoryAccountingEngine::calculate_row_split(
            &devices, &model, 1, 2, None,
        )
        .unwrap();
        let input = vec![1.0, 2.0, 3.0, 4.0];
        let weight = vec![
            0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0,
        ];
        let actual = row_parallel_matmul_for_plan(&input, &weight, 1, 4, 4, &plan).unwrap();
        let expected = dense(&input, &weight, 1, 4, 4);
        assert_eq!(actual, expected);
    }
}
