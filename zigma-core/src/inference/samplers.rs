use candle::{DType, Device, Result, Tensor};
use candle_transformers::models::stable_diffusion::schedulers::Scheduler;
use rand::{rngs::StdRng, RngExt, SeedableRng};

/// Supported sigma schedule curves for K-diffusion samplers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KSigmaSchedule {
    Karras,
    Exponential,
    Normal,
    SgmUniform,
    Beta,
    Trailing,
    Linspace,
}

impl KSigmaSchedule {
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "karras" => Some(Self::Karras),
            "exponential" | "exp" => Some(Self::Exponential),
            "normal" | "leading" => Some(Self::Normal),
            "sgm_uniform" | "sgm" => Some(Self::SgmUniform),
            "beta" => Some(Self::Beta),
            "trailing" => Some(Self::Trailing),
            "linspace" => Some(Self::Linspace),
            _ => None,
        }
    }
}

/// Supported K-diffusion sampler algorithms implemented natively in Zigma.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KSamplerKind {
    Euler,
    EulerAncestral,
    Dpmpp2m,
    Dpmpp2mSde,
    DpmppSde,
    Heun,
    Lcm,
}

/// Computes the 1000-step SD1.5/SDXL scaled-linear `alphas_cumprod` and discrete `sigmas`.
fn sd_discrete_sigmas() -> (Vec<f64>, Vec<f64>) {
    const N: usize = 1000;
    const BETA_START: f64 = 0.00085;
    const BETA_END: f64 = 0.012;
    let sqrt_start = BETA_START.sqrt();
    let sqrt_end = BETA_END.sqrt();

    let mut alphas_cumprod = Vec::with_capacity(N);
    let mut sigmas = Vec::with_capacity(N);
    let mut prod = 1.0f64;
    for i in 0..N {
        let frac = i as f64 / (N - 1) as f64;
        let b_sqrt = sqrt_start + frac * (sqrt_end - sqrt_start);
        let beta = b_sqrt * b_sqrt;
        prod *= 1.0 - beta;
        alphas_cumprod.push(prod);
        sigmas.push(((1.0 - prod) / prod).sqrt());
    }
    (alphas_cumprod, sigmas)
}

/// Linearly interpolates a continuous timestep index `t` into the monotonic `sigmas_all` table.
fn t_to_sigma(t: f64, sigmas_all: &[f64]) -> f64 {
    let max_idx = sigmas_all.len().saturating_sub(1);
    let t_clamped = t.clamp(0.0, max_idx as f64);
    let lo = t_clamped.floor() as usize;
    let hi = (lo + 1).min(max_idx);
    let w = t_clamped - lo as f64;
    let log_lo = sigmas_all[lo].max(1e-12).ln();
    let log_hi = sigmas_all[hi].max(1e-12).ln();
    (log_lo + w * (log_hi - log_lo)).exp()
}

/// Maps a noise level `sigma` back to the nearest discrete training timestep `0..=999`.
fn sigma_to_t(sigma: f64, sigmas_all: &[f64]) -> usize {
    if sigmas_all.is_empty() {
        return 0;
    }
    let log_s = sigma.max(1e-12).ln();
    let idx = sigmas_all.partition_point(|&s| s.max(1e-12).ln() < log_s);
    if idx == 0 {
        return 0;
    }
    if idx >= sigmas_all.len() {
        return sigmas_all.len() - 1;
    }
    let lo = sigmas_all[idx - 1].max(1e-12).ln();
    let hi = sigmas_all[idx].max(1e-12).ln();
    if (log_s - lo).abs() <= (hi - log_s).abs() {
        idx - 1
    } else {
        idx
    }
}

/// Generates `steps + 1` sigmas (ending in `0.0`) and `steps` discrete timesteps.
pub fn build_sigma_schedule(
    schedule: KSigmaSchedule,
    steps: usize,
) -> (Vec<f64>, Vec<usize>, Vec<f64>) {
    let (alphas_cumprod, sigmas_all) = sd_discrete_sigmas();
    let sigma_min = sigmas_all.first().copied().unwrap_or(0.0291675);
    let sigma_max = sigmas_all.last().copied().unwrap_or(14.6146);
    let n = steps.max(1);

    let mut sigmas = Vec::with_capacity(n + 1);
    let mut timesteps = Vec::with_capacity(n);

    match schedule {
        KSigmaSchedule::Karras => {
            let rho = 7.0f64;
            let min_inv = sigma_min.powf(1.0 / rho);
            let max_inv = sigma_max.powf(1.0 / rho);
            for i in 0..n {
                let ramp = if n == 1 {
                    0.0
                } else {
                    i as f64 / (n - 1) as f64
                };
                let s = (max_inv + ramp * (min_inv - max_inv)).powf(rho);
                sigmas.push(s);
                timesteps.push(sigma_to_t(s, &sigmas_all));
            }
        }
        KSigmaSchedule::Exponential => {
            let log_max = sigma_max.ln();
            let log_min = sigma_min.ln();
            for i in 0..n {
                let ramp = if n == 1 {
                    0.0
                } else {
                    i as f64 / (n - 1) as f64
                };
                let s = (log_max + ramp * (log_min - log_max)).exp();
                sigmas.push(s);
                timesteps.push(sigma_to_t(s, &sigmas_all));
            }
        }
        KSigmaSchedule::Normal => {
            // Leading spacing matching Diffusers default (e.g. 10 steps -> 900, 800, ..., 0).
            // Float ratio avoids integer truncation to 0 when n > 1000.
            let step_ratio = 1000.0 / n as f64;
            for i in 0..n {
                let t = (((n - 1 - i) as f64) * step_ratio)
                    .round()
                    .clamp(0.0, 999.0);
                let s = t_to_sigma(t, &sigmas_all);
                sigmas.push(s);
                timesteps.push(t as usize);
            }
        }
        KSigmaSchedule::Linspace => {
            for i in 0..n {
                let ramp = if n == 1 {
                    0.0
                } else {
                    i as f64 / (n - 1) as f64
                };
                let t = 999.0 * (1.0 - ramp);
                let s = t_to_sigma(t, &sigmas_all);
                sigmas.push(s);
                timesteps.push(t.round().clamp(0.0, 999.0) as usize);
            }
        }
        KSigmaSchedule::SgmUniform | KSigmaSchedule::Trailing => {
            let step_ratio = 1000.0 / n as f64;
            for i in 0..n {
                let t = (999.0 - (i as f64 * step_ratio).floor()).clamp(0.0, 999.0);
                let s = t_to_sigma(t, &sigmas_all);
                sigmas.push(s);
                timesteps.push(t as usize);
            }
        }
        KSigmaSchedule::Beta => {
            // Smooth Beta(0.6, 0.6)-like quantile curve via cosine-warped ramp:
            // concentrates steps near both high-noise structure formation and low-noise detail refinement.
            for i in 0..n {
                let u = if n == 1 {
                    0.0
                } else {
                    i as f64 / (n - 1) as f64
                };
                // Smooth symmetric S-curve inverse CDF approximation for Beta(0.6, 0.6)
                let warped = 0.5 * (1.0 - (std::f64::consts::PI * u).cos());
                let blend = 0.65 * warped + 0.35 * u;
                let t = 999.0 * (1.0 - blend);
                let s = t_to_sigma(t, &sigmas_all);
                sigmas.push(s);
                timesteps.push(t.round().clamp(0.0, 999.0) as usize);
            }
        }
    }

    sigmas.push(0.0);
    (sigmas, timesteps, alphas_cumprod)
}

/// Deterministic Box-Muller Gaussian tensor matching `shape`, `dtype`, and `device`.
fn seeded_randn(
    rng: &mut StdRng,
    shape: &[usize],
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let n_elems: usize = shape.iter().product();
    let mut vals = Vec::with_capacity(n_elems);
    while vals.len() < n_elems {
        let u1: f32 = rng.random::<f32>().max(1e-7);
        let u2: f32 = rng.random::<f32>();
        let mag = (-2.0 * u1.ln()).sqrt();
        let angle = 2.0 * std::f32::consts::PI * u2;
        vals.push(mag * angle.cos());
        if vals.len() < n_elems {
            vals.push(mag * angle.sin());
        }
    }
    let t = Tensor::from_vec(vals, shape, device)?;
    if dtype != DType::F32 {
        t.to_dtype(dtype)
    } else {
        Ok(t)
    }
}

/// Unified K-diffusion & LCM scheduler supporting Karras, Exponential, Normal, SGM Uniform, and Beta schedules.
pub struct KDiffusionScheduler {
    kind: KSamplerKind,
    sigmas: Vec<f64>,
    timesteps: Vec<usize>,
    alphas_cumprod: Vec<f64>,
    step_index: usize,
    prev_denoised: Option<Tensor>,
    prev_derivative: Option<Tensor>,
    prev_dt: Option<f64>,
    prev_lambda: Option<f64>,
    rng: StdRng,
}

impl KDiffusionScheduler {
    pub fn new(kind: KSamplerKind, schedule: KSigmaSchedule, steps: usize, seed: u64) -> Self {
        let (sigmas, timesteps, alphas_cumprod) = build_sigma_schedule(schedule, steps);
        Self {
            kind,
            sigmas,
            timesteps,
            alphas_cumprod,
            step_index: 0,
            prev_denoised: None,
            prev_derivative: None,
            prev_dt: None,
            prev_lambda: None,
            rng: StdRng::seed_from_u64(seed.wrapping_add(0x9E37_79B9_7F4A_7C15)),
        }
    }

    fn index_for_timestep(&self, timestep: usize) -> usize {
        if self.step_index < self.timesteps.len() && self.timesteps[self.step_index] == timestep {
            return self.step_index;
        }
        self.timesteps
            .iter()
            .position(|&t| t == timestep)
            .unwrap_or_else(|| self.step_index.min(self.timesteps.len().saturating_sub(1)))
    }
}

impl Scheduler for KDiffusionScheduler {
    fn timesteps(&self) -> &[usize] {
        &self.timesteps
    }

    fn init_noise_sigma(&self) -> f64 {
        let s0 = self.sigmas.first().copied().unwrap_or(14.6146);
        match self.kind {
            KSamplerKind::Lcm => 1.0,
            _ => (s0 * s0 + 1.0).sqrt(),
        }
    }

    fn scale_model_input(&self, sample: Tensor, timestep: usize) -> Result<Tensor> {
        if self.kind == KSamplerKind::Lcm {
            return Ok(sample);
        }
        let idx = self.index_for_timestep(timestep);
        let sigma = self.sigmas.get(idx).copied().unwrap_or(0.0);
        let scale = (sigma * sigma + 1.0).sqrt();
        sample / scale
    }

    fn add_noise(&self, original: &Tensor, noise: Tensor, timestep: usize) -> Result<Tensor> {
        let dtype = original.dtype();
        let orig_f32 = original.to_dtype(DType::F32)?;
        let noise_f32 = noise.to_dtype(DType::F32)?;

        let out = if self.kind == KSamplerKind::Lcm {
            let t_idx = timestep.min(self.alphas_cumprod.len().saturating_sub(1));
            let alpha_prod = self.alphas_cumprod[t_idx];
            let sqrt_alpha = alpha_prod.sqrt();
            let sqrt_one_minus = (1.0 - alpha_prod).sqrt();
            ((orig_f32 * sqrt_alpha)? + (noise_f32 * sqrt_one_minus)?)?
        } else {
            let idx = self.index_for_timestep(timestep);
            let sigma = self.sigmas.get(idx).copied().unwrap_or(0.0);
            (orig_f32 + (noise_f32 * sigma)?)?
        };
        if dtype != DType::F32 {
            out.to_dtype(dtype)
        } else {
            Ok(out)
        }
    }

    fn step(&mut self, model_output: &Tensor, timestep: usize, sample: &Tensor) -> Result<Tensor> {
        let idx = self.index_for_timestep(timestep);
        let sigma = self.sigmas.get(idx).copied().unwrap_or(0.0);
        let sigma_next = self.sigmas.get(idx + 1).copied().unwrap_or(0.0);

        let orig_dtype = sample.dtype();
        let x = sample.to_dtype(DType::F32)?;
        let eps = model_output.to_dtype(DType::F32)?;

        // Denoised x_0 prediction in EDM/VE form: x_0 = x - sigma * eps
        let denoised = (&x - (&eps * sigma)?)?;

        let next_f32 = match self.kind {
            KSamplerKind::Euler => {
                // d = (x - denoised) / sigma = eps; x_next = x + d * (sigma_next - sigma)
                let dt = sigma_next - sigma;
                (&x + (&eps * dt)?)?
            }
            KSamplerKind::EulerAncestral => {
                if sigma_next <= 1e-8 || sigma <= 1e-8 {
                    denoised
                } else {
                    let s2 = sigma * sigma;
                    let sn2 = sigma_next * sigma_next;
                    let sigma_up = ((sn2 * (s2 - sn2).max(0.0)) / s2).sqrt().min(sigma_next);
                    let sigma_down = (sn2 - sigma_up * sigma_up).max(0.0).sqrt();
                    let dt = sigma_down - sigma;
                    let base = (&x + (&eps * dt)?)?;
                    if sigma_up > 1e-8 {
                        let noise = seeded_randn(&mut self.rng, x.dims(), DType::F32, x.device())?;
                        (&base + (noise * sigma_up)?)?
                    } else {
                        base
                    }
                }
            }
            KSamplerKind::Dpmpp2m => {
                if sigma_next <= 1e-8 || sigma <= 1e-8 {
                    self.prev_denoised = Some(denoised.clone());
                    denoised
                } else {
                    let lambda = -sigma.ln();
                    let lambda_next = -sigma_next.ln();
                    let h = lambda_next - lambda;
                    let ratio = sigma_next / sigma;
                    let coeff = (-h).exp() - 1.0;

                    let d_term = match (&self.prev_denoised, self.prev_lambda) {
                        (Some(prev_d), Some(prev_l)) if (lambda - prev_l).abs() > 1e-8 => {
                            let h_last = lambda - prev_l;
                            let r = h_last / h;
                            let c1 = 1.0 + 1.0 / (2.0 * r);
                            let c2 = 1.0 / (2.0 * r);
                            ((&denoised * c1)? - (prev_d * c2)?)?
                        }
                        _ => denoised.clone(),
                    };
                    self.prev_denoised = Some(denoised);
                    self.prev_lambda = Some(lambda);
                    ((&x * ratio)? - (&d_term * coeff)?)?
                }
            }
            KSamplerKind::Dpmpp2mSde => {
                if sigma_next <= 1e-8 || sigma <= 1e-8 {
                    self.prev_denoised = Some(denoised.clone());
                    denoised
                } else {
                    let lambda = -sigma.ln();
                    let lambda_next = -sigma_next.ln();
                    let h = lambda_next - lambda;
                    let exp_neg_h = (-h).exp();
                    let exp_neg_2h = (-2.0 * h).exp();
                    let x_coeff = (sigma_next / sigma) * exp_neg_h;
                    let d_coeff = 1.0 - exp_neg_2h;
                    let noise_coeff = sigma_next * (1.0 - exp_neg_2h).max(0.0).sqrt();

                    let d_term = match (&self.prev_denoised, self.prev_lambda) {
                        (Some(prev_d), Some(prev_l)) if (lambda - prev_l).abs() > 1e-8 => {
                            let h_last = lambda - prev_l;
                            let r = h_last / h;
                            let delta = (&denoised - prev_d)?;
                            (&denoised + (delta * (1.0 / (2.0 * r)))?)?
                        }
                        _ => denoised.clone(),
                    };
                    self.prev_denoised = Some(denoised);
                    self.prev_lambda = Some(lambda);

                    let det = ((&x * x_coeff)? + (&d_term * d_coeff)?)?;
                    if noise_coeff > 1e-8 {
                        let noise = seeded_randn(&mut self.rng, x.dims(), DType::F32, x.device())?;
                        (&det + (noise * noise_coeff)?)?
                    } else {
                        det
                    }
                }
            }
            KSamplerKind::DpmppSde => {
                if sigma_next <= 1e-8 || sigma <= 1e-8 {
                    denoised
                } else {
                    let lambda = -sigma.ln();
                    let lambda_next = -sigma_next.ln();
                    let h = lambda_next - lambda;
                    let exp_neg_h = (-h).exp();
                    let exp_neg_2h = (-2.0 * h).exp();
                    let x_coeff = (sigma_next / sigma) * exp_neg_h;
                    let d_coeff = 1.0 - exp_neg_2h;
                    let noise_coeff = sigma_next * (1.0 - exp_neg_2h).max(0.0).sqrt();
                    let det = ((&x * x_coeff)? + (&denoised * d_coeff)?)?;
                    if noise_coeff > 1e-8 {
                        let noise = seeded_randn(&mut self.rng, x.dims(), DType::F32, x.device())?;
                        (&det + (noise * noise_coeff)?)?
                    } else {
                        det
                    }
                }
            }
            KSamplerKind::Heun => {
                // Variable-step 2nd-order Adams-Bashforth multistep using previous derivative
                // and previous step size (reduces to 1.5*eps - 0.5*prev_d on uniform sigma grids).
                let dt = sigma_next - sigma;
                let next = match (&self.prev_derivative, self.prev_dt) {
                    (Some(prev_d), Some(prev_dt))
                        if prev_dt.is_finite() && prev_dt.abs() > 1e-12 =>
                    {
                        let r = dt / prev_dt;
                        let c1 = 1.0 + 0.5 * r;
                        let c2 = 0.5 * r;
                        let d_ab2 = ((&eps * c1)? - (prev_d * c2)?)?;
                        (&x + (d_ab2 * dt)?)?
                    }
                    _ => (&x + (&eps * dt)?)?,
                };
                self.prev_derivative = Some(eps);
                self.prev_dt = Some(dt);
                next
            }
            KSamplerKind::Lcm => {
                let t_idx = timestep.min(self.alphas_cumprod.len().saturating_sub(1));
                let alpha_prod = self.alphas_cumprod[t_idx];
                let sqrt_alpha = alpha_prod.sqrt().max(1e-8);
                let sqrt_beta = (1.0 - alpha_prod).sqrt();
                // x_0 = (x - sqrt(1 - alpha_t) * eps) / sqrt(alpha_t)
                let x0 = ((&x - (&eps * sqrt_beta)?)? / sqrt_alpha)?;
                if idx + 1 >= self.timesteps.len() {
                    x0
                } else {
                    let next_t =
                        self.timesteps[idx + 1].min(self.alphas_cumprod.len().saturating_sub(1));
                    let next_alpha = self.alphas_cumprod[next_t];
                    let noise = seeded_randn(&mut self.rng, x.dims(), DType::F32, x.device())?;
                    ((&x0 * next_alpha.sqrt())? + (noise * (1.0 - next_alpha).sqrt())?)?
                }
            }
        };

        self.step_index = (idx + 1).min(self.timesteps.len());
        if orig_dtype != DType::F32 {
            next_f32.to_dtype(orig_dtype)
        } else {
            Ok(next_f32)
        }
    }
}

/// Rectified-Flow / Flow-Matching Euler Scheduler (LTX-Video, Flux, SD3).
///
/// Uses continuous noise levels `sigma in [1.0, 0.0]` with optional resolution-dependent
/// timestep shifting: `sigma' = (shift * sigma) / (1 + (shift - 1) * sigma)`.
pub struct FlowMatchEulerScheduler {
    sigmas: Vec<f64>,
    timesteps: Vec<usize>,
    step_index: usize,
}

impl FlowMatchEulerScheduler {
    pub fn new(steps: usize, shift: f64) -> Self {
        let n = steps.max(1);
        let shift = shift.max(0.05);
        let mut sigmas = Vec::with_capacity(n + 1);
        let mut timesteps = Vec::with_capacity(n);

        for i in 0..n {
            let linear = 1.0 - (i as f64 / n as f64);
            let shifted = (shift * linear) / (1.0 + (shift - 1.0) * linear);
            sigmas.push(shifted.clamp(0.0, 1.0));
            timesteps.push((shifted * 1000.0).round().clamp(0.0, 1000.0) as usize);
        }
        sigmas.push(0.0);

        Self {
            sigmas,
            timesteps,
            step_index: 0,
        }
    }

    /// Computes LTX-Video dynamic resolution-dependent shift (linearly interpolated by token count).
    pub fn ltx_dynamic_shift(num_tokens: usize) -> f64 {
        const BASE_SEQ: f64 = 256.0;
        const MAX_SEQ: f64 = 4096.0;
        const BASE_SHIFT: f64 = 0.5;
        const MAX_SHIFT: f64 = 1.15;
        let m = (MAX_SHIFT - BASE_SHIFT) / (MAX_SEQ - BASE_SEQ);
        let b = BASE_SHIFT - m * BASE_SEQ;
        let mu = (num_tokens as f64 * m + b).clamp(BASE_SHIFT, 2.05);
        mu.exp()
    }

    pub fn sigmas(&self) -> &[f64] {
        &self.sigmas
    }
}

impl Scheduler for FlowMatchEulerScheduler {
    fn timesteps(&self) -> &[usize] {
        &self.timesteps
    }

    fn init_noise_sigma(&self) -> f64 {
        1.0
    }

    fn scale_model_input(&self, sample: Tensor, _timestep: usize) -> Result<Tensor> {
        Ok(sample)
    }

    fn add_noise(&self, original: &Tensor, noise: Tensor, timestep: usize) -> Result<Tensor> {
        let sigma = (timestep as f64 / 1000.0).clamp(0.0, 1.0);
        let dtype = original.dtype();
        let x0 = original.to_dtype(DType::F32)?;
        let n = noise.to_dtype(DType::F32)?;
        let noisy = ((x0 * (1.0 - sigma))? + (n * sigma)?)?;
        if dtype != DType::F32 {
            noisy.to_dtype(dtype)
        } else {
            Ok(noisy)
        }
    }

    fn step(&mut self, model_output: &Tensor, timestep: usize, sample: &Tensor) -> Result<Tensor> {
        let idx = if self.step_index < self.timesteps.len()
            && self.timesteps[self.step_index] == timestep
        {
            self.step_index
        } else {
            self.timesteps
                .iter()
                .position(|&t| t == timestep)
                .unwrap_or_else(|| self.step_index.min(self.timesteps.len().saturating_sub(1)))
        };
        let sigma = self.sigmas.get(idx).copied().unwrap_or(0.0);
        let sigma_next = self.sigmas.get(idx + 1).copied().unwrap_or(0.0);
        let dt = sigma_next - sigma; // negative

        let dtype = sample.dtype();
        let x = sample.to_dtype(DType::F32)?;
        let v = model_output.to_dtype(DType::F32)?;
        let next = (&x + (&v * dt)?)?;
        self.step_index = (idx + 1).min(self.timesteps.len());
        if dtype != DType::F32 {
            next.to_dtype(dtype)
        } else {
            Ok(next)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn karras_and_exponential_sigmas_are_strictly_decreasing_and_distinct() {
        let (karras, t_karras, _) = build_sigma_schedule(KSigmaSchedule::Karras, 20);
        let (exp, t_exp, _) = build_sigma_schedule(KSigmaSchedule::Exponential, 20);
        let (_normal, t_normal, _) = build_sigma_schedule(KSigmaSchedule::Normal, 20);
        let (beta, _, _) = build_sigma_schedule(KSigmaSchedule::Beta, 20);

        assert_eq!(karras.len(), 21);
        assert_eq!(*karras.last().unwrap(), 0.0);
        for w in karras.windows(2) {
            assert!(w[0] > w[1], "karras sigmas must strictly decrease: {:?}", w);
        }
        for w in exp.windows(2) {
            assert!(w[0] > w[1], "exp sigmas must strictly decrease: {:?}", w);
        }
        assert_ne!(t_karras, t_normal);
        assert_ne!(t_karras, t_exp);
        assert_ne!(karras[10], beta[10]);
    }

    #[test]
    fn dpmpp_2m_karras_converges_on_known_x0() {
        let dev = Device::Cpu;
        let x0 = Tensor::from_vec(vec![0.5f32, -1.25, 0.75, 0.25], (1, 4, 1, 1), &dev).unwrap();
        let eps_true =
            Tensor::from_vec(vec![1.0f32, -0.5, 0.25, -1.0], (1, 4, 1, 1), &dev).unwrap();

        let mut sched =
            KDiffusionScheduler::new(KSamplerKind::Dpmpp2m, KSigmaSchedule::Karras, 12, 42);
        let timesteps = sched.timesteps().to_vec();
        let mut x = sched
            .add_noise(&x0, eps_true.clone(), timesteps[0])
            .unwrap();
        for &t in &timesteps {
            x = sched.step(&eps_true, t, &x).unwrap();
        }
        let recovered: Vec<f32> = x.flatten_all().unwrap().to_vec1().unwrap();
        let expected: Vec<f32> = x0.flatten_all().unwrap().to_vec1().unwrap();
        for (a, b) in recovered.iter().zip(expected.iter()) {
            assert!(
                (a - b).abs() < 1e-3,
                "DPM++ 2M Karras should recover exact x0 when eps is exact: got {a}, expected {b}"
            );
        }
    }

    #[test]
    fn flow_match_euler_exact_rectified_flow_recovery() {
        let dev = Device::Cpu;
        let x0 = Tensor::from_vec(vec![1.0f32, -2.0, 0.5, 3.0], (1, 4), &dev).unwrap();
        let noise = Tensor::from_vec(vec![-0.5f32, 1.0, 2.0, -1.5], (1, 4), &dev).unwrap();
        // True rectified-flow velocity v = noise - x0
        let v_true = (&noise - &x0).unwrap();

        let shift = FlowMatchEulerScheduler::ltx_dynamic_shift(1024);
        assert!(shift > 1.0);
        let mut sched = FlowMatchEulerScheduler::new(8, shift);
        let timesteps = sched.timesteps().to_vec();
        let mut x = noise.clone();
        for &t in &timesteps {
            x = sched.step(&v_true, t, &x).unwrap();
        }
        let got: Vec<f32> = x.flatten_all().unwrap().to_vec1().unwrap();
        let want: Vec<f32> = x0.flatten_all().unwrap().to_vec1().unwrap();
        for (a, b) in got.iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-4, "FlowMatchEuler mismatch: {a} vs {b}");
        }
    }
}
