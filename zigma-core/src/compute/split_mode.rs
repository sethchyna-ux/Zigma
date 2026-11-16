use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;
use thiserror::Error;

/// Multi-GPU execution partitioning strategy across available compute devices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum, Default)]
#[serde(rename_all = "snake_case")]
pub enum SplitMode {
    /// Sequential transformer blocks distributed across GPUs proportionally to available VRAM.
    /// Residual streams are transferred across GPUs at layer block boundaries over standard PCIe.
    #[default]
    Layer,
    /// Tensor-parallel matrix multiplication slices across GPUs within every layer.
    /// Slices weight rows/columns in parallel and synchronizes via all-reduce reductions over
    /// high-speed interconnects (NVLink/PCIe P2P).
    Row,
}

impl fmt::Display for SplitMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Layer => write!(f, "layer"),
            Self::Row => write!(f, "row"),
        }
    }
}

#[derive(Debug, Error)]
#[error("invalid split mode: '{0}', expected 'layer' or 'row'")]
pub struct ParseSplitModeError(String);

impl FromStr for SplitMode {
    type Err = ParseSplitModeError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "layer" => Ok(Self::Layer),
            "row" => Ok(Self::Row),
            _ => Err(ParseSplitModeError(s.to_string())),
        }
    }
}

/// Strategy for applying Low-Rank Adaptation (LoRA) weights to model parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum, Default)]
#[serde(rename_all = "snake_case")]
pub enum LoraApplyMode {
    /// In-place static patching of weight tensors prior to execution (W = W + B * A * scale).
    /// Not supported on row-split tensors, as direct static patching cannot alter partitioned
    /// tensor shards without mutating distributed memory buffers.
    Immediately,
    /// Dynamic activation-level evaluation at runtime: y = x * W + x * (B * A) * scale.
    /// Compatible with both single-GPU, layer-split, and row-split tensor setups.
    #[default]
    Runtime,
}

impl fmt::Display for LoraApplyMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Immediately => write!(f, "immediately"),
            Self::Runtime => write!(f, "runtime"),
        }
    }
}

#[derive(Debug, Error)]
#[error("invalid lora apply mode: '{0}', expected 'immediately' or 'runtime'")]
pub struct ParseLoraApplyModeError(String);

impl FromStr for LoraApplyMode {
    type Err = ParseLoraApplyModeError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "immediately" | "immediate" => Ok(Self::Immediately),
            "runtime" => Ok(Self::Runtime),
            _ => Err(ParseLoraApplyModeError(s.to_string())),
        }
    }
}
