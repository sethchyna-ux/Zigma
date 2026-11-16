use candle::{safetensors, Device, Result as CandleResult, Tensor};
use std::collections::HashMap;
use std::path::Path;

/// Load a checkpoint stored in the `.safetensors` format into a `candle::Tensor`.
/// Returns a map from variable name → Tensor.
pub fn load_safetensors<P: AsRef<Path>>(path: P) -> CandleResult<HashMap<String, Tensor>> {
    safetensors::load(path, &Device::Cpu)
}
