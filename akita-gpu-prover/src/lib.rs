//! Q14 Qwen3 execution with token-contiguous layer boundaries on Metal.
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use std::path::Path;

#[cfg(target_os = "macos")]
mod metal;
#[cfg(target_os = "macos")]
pub use metal::{Executor, Output, Remainders, Segment};

pub mod projection;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub(crate) const SCALE: i32 = 1 << 14;
pub(crate) const LIMIT: i32 = 1 << 23;
#[cfg(target_os = "macos")]
pub(crate) const TABLE_RADIUS: i32 = 4096;

#[derive(Deserialize)]
struct Config {
    model_type: String,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    max_position_embeddings: usize,
    vocab_size: usize,
    rope_theta: f64,
    rms_norm_eps: f64,
    hidden_act: String,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    use_sliding_window: bool,
    rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    tie_word_embeddings: bool,
}

struct Layer {
    input_norm: Vec<i32>,
    q: Vec<i32>,
    k: Vec<i32>,
    v: Vec<i32>,
    q_norm: Vec<i32>,
    k_norm: Vec<i32>,
    o: Vec<i32>,
    mlp_norm: Vec<i32>,
    gate: Vec<i32>,
    up: Vec<i32>,
    down: Vec<i32>,
}

pub struct Checkpoint {
    config: Config,
    embedding: Vec<i32>,
    head: Option<Vec<i32>>,
    norm: Vec<i32>,
    layers: Vec<Layer>,
}

impl Checkpoint {
    pub fn load(directory: &Path) -> Result<Self> {
        let config: Config =
            serde_json::from_slice(&std::fs::read(directory.join("config.json"))?)?;
        config.validate()?;
        let bytes = std::fs::read(directory.join("model.safetensors"))?;
        let tensors = SafeTensors::deserialize(&bytes)?;
        let read = |name: &str, shape: &[usize]| -> Result<Vec<i32>> {
            let tensor = tensors.tensor(name)?;
            if tensor.shape() != shape {
                return Err(format!("wrong tensor shape for {name}").into());
            }
            match tensor.dtype() {
                Dtype::F32 => tensor
                    .data()
                    .chunks_exact(4)
                    .map(|x| quantize(f32::from_le_bytes(x.try_into().expect("four bytes")) as f64))
                    .collect(),
                Dtype::F16 | Dtype::BF16 => tensor
                    .data()
                    .chunks_exact(2)
                    .map(|x| {
                        let bits = u16::from_le_bytes(x.try_into().expect("two bytes"));
                        let value = if tensor.dtype() == Dtype::BF16 {
                            half::bf16::from_bits(bits).to_f64()
                        } else {
                            half::f16::from_bits(bits).to_f64()
                        };
                        quantize(value)
                    })
                    .collect(),
                _ => Err(format!("unsupported tensor dtype for {name}").into()),
            }
        };
        let h = config.hidden_size;
        let f = config.intermediate_size;
        let d = config.head_dim;
        let q = d * config.num_attention_heads;
        let kv = d * config.num_key_value_heads;
        let embedding = read("model.embed_tokens.weight", &[config.vocab_size, h])?;
        let head = if config.tie_word_embeddings {
            None
        } else {
            Some(read("lm_head.weight", &[config.vocab_size, h])?)
        };
        let norm = read("model.norm.weight", &[h])?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for index in 0..config.num_hidden_layers {
            let weight = |suffix: &str, shape: &[usize]| {
                read(&format!("model.layers.{index}.{suffix}.weight"), shape)
            };
            layers.push(Layer {
                input_norm: weight("input_layernorm", &[h])?,
                q: weight("self_attn.q_proj", &[q, h])?,
                k: weight("self_attn.k_proj", &[kv, h])?,
                v: weight("self_attn.v_proj", &[kv, h])?,
                q_norm: weight("self_attn.q_norm", &[d])?,
                k_norm: weight("self_attn.k_norm", &[d])?,
                o: weight("self_attn.o_proj", &[h, q])?,
                mlp_norm: weight("post_attention_layernorm", &[h])?,
                gate: weight("mlp.gate_proj", &[f, h])?,
                up: weight("mlp.up_proj", &[f, h])?,
                down: weight("mlp.down_proj", &[h, f])?,
            });
        }
        Ok(Self {
            config,
            embedding,
            head,
            norm,
            layers,
        })
    }
}

impl Config {
    fn validate(&self) -> Result<()> {
        let heads = self.num_attention_heads;
        let kv = self.num_key_value_heads;
        let d = self.head_dim;
        if self.model_type != "qwen3"
            || self.hidden_act != "silu"
            || self.attention_bias
            || self.use_sliding_window
            || self.rope_scaling.is_some()
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.
            || !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.
            || self.rms_norm_eps * f64::from(SCALE).powi(2) > f64::from(u32::MAX)
            || ![self.hidden_size, self.intermediate_size, d]
                .into_iter()
                .all(|n| (1..=8192).contains(&n))
            || !(1..=128).contains(&heads)
            || kv == 0
            || !heads.is_multiple_of(kv)
            || !d.is_multiple_of(2)
            || d * heads > 8192
            || !(1..=256).contains(&self.num_hidden_layers)
            || !(1..=1 << 20).contains(&self.vocab_size)
            || self.vocab_size * self.hidden_size > u32::MAX as usize
            || self.max_position_embeddings == 0
        {
            return Err("unsupported Qwen3 checkpoint configuration".into());
        }
        Ok(())
    }
}

fn quantize(value: f64) -> Result<i32> {
    let value = (value * f64::from(SCALE)).round();
    if !value.is_finite() || value.abs() >= f64::from(LIMIT) {
        return Err("checkpoint coefficient exceeds the Q14 bound".into());
    }
    Ok(value as i32)
}

#[cfg(all(test, target_os = "macos"))]
#[path = "../tests/support/model.rs"]
mod tests;
