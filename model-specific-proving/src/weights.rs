use super::{
    Activation, Architecture, Attention, Layer, Mlp, Model, NormalizationParameters, Projection,
    PublicEmbeddings, Rotary, SoftmaxTables,
};
use crate::models;
use crate::models::{Definition, Family, Family::*};
use atlas_trace::{
    semantics::{
        softmax,
        tables::{table, IndexRule, TableKind},
    },
    Scale, SemVersion,
};
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::{fs, path::Path, sync::OnceLock};

type Load<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Affine = (Vec<i32>, Vec<i32>);

struct LayerData {
    attention: [Affine; 4],
    mlp: [Affine; 2],
    norm: [Affine; 2],
    qk: Option<[Affine; 2]>,
    gate: Option<Affine>,
}
pub struct ModelWeights {
    definition: &'static Definition,
    bits: u8,
    width: usize,
    head: usize,
    limit: usize,
    epsilon: i64,
    theta: Option<f64>,
    tokens: Vec<i32>,
    positions: Option<Vec<i32>>,
    segments: Option<Vec<i32>>,
    layers: Vec<LayerData>,
    norm: Affine,
    activation: (i32, Vec<i32>),
    soft: softmax::SoftmaxTables,
    rotary: Vec<OnceLock<Affine>>,
}

struct Weights<'a> {
    content: SafeTensors<'a>,
    scale: f64,
}

impl Weights<'_> {
    fn read(&self, key: &str, shape: &[usize]) -> Load<Vec<i32>> {
        let tensor = self.content.tensor(key)?;
        if tensor.shape() != shape {
            return Err(format!("wrong tensor shape: {key}").into());
        }
        let (n, convert): (usize, fn(&[u8]) -> f64) = match tensor.dtype() {
            Dtype::BF16 => (2, |b| {
                half::bf16::from_bits(u16::from_le_bytes(b.try_into().unwrap())).to_f64()
            }),
            Dtype::F16 => (2, |b| {
                half::f16::from_bits(u16::from_le_bytes(b.try_into().unwrap())).to_f64()
            }),
            Dtype::F32 => (4, |b| f32::from_le_bytes(b.try_into().unwrap()) as f64),
            Dtype::F64 => (8, |b| f64::from_le_bytes(b.try_into().unwrap())),
            _ => return Err(format!("unsupported weight encoding: {key}").into()),
        };
        tensor
            .data()
            .chunks_exact(n)
            .map(|b| {
                let value = (convert(b) * self.scale).round();
                if !(i32::MIN as f64..=i32::MAX as f64).contains(&value) {
                    return Err(format!("weight exceeds i32: {key}").into());
                }
                Ok(value as i32)
            })
            .collect()
    }
    fn affine(&self, key: &str, shape: &[usize], bias: bool, transpose: bool) -> Load<Affine> {
        let n = shape[0];
        let source = transpose.then(|| [shape[1], n]);
        let mut w = self.read(
            &format!("{key}.weight"),
            source.as_ref().map_or(shape, |s| s),
        )?;
        if transpose {
            w = (0..n)
                .flat_map(|i| w[i..].iter().step_by(n).copied())
                .collect();
        }
        let b = bias
            .then(|| self.read(&format!("{key}.bias"), &[n]))
            .transpose()?;
        Ok((w, b.unwrap_or_else(|| vec![0; n])))
    }
}

impl ModelWeights {
    pub fn from_safetensors(dir: &Path, bits: u8) -> Load<Self> {
        if bits > 15 {
            return Err("unsupported fractional precision".into());
        }
        let config: Value = serde_json::from_slice(&fs::read(dir.join("config.json"))?)?;
        let definition = match config["model_type"].as_str() {
            Some("gpt2") => &models::gpt2::DEFINITION,
            Some("bert") => &models::bert::DEFINITION,
            Some("qwen2") => &models::qwen2::DEFINITION,
            Some("qwen3") => &models::qwen3::DEFINITION,
            _ => return Err("unsupported model type".into()),
        };
        let family = definition.family;
        let names = &definition.names;
        let act = definition.activation;
        let epsilon_key = definition.epsilon_key;
        let gpt = family == Gpt;
        let qwen = matches!(family, Qwen2 | Qwen3);
        let key = |gpt_name, other| if gpt { gpt_name } else { other };
        let dim = |k: &str| -> Load<usize> {
            config[k]
                .as_u64()
                .filter(|x| (1..=1 << 20).contains(x))
                .map(|x| x as usize)
                .ok_or_else(|| format!("invalid model dimension: {k}").into())
        };
        let width = dim(key("n_embd", "hidden_size"))?;
        let heads = dim(key("n_head", "num_attention_heads"))?;
        let optional_dim = |key: &str, default| -> Load<usize> {
            if config.get(key).is_none() {
                Ok(default)
            } else {
                dim(key)
            }
        };
        let head = if qwen {
            optional_dim("head_dim", width / heads)?
        } else {
            width / heads
        };
        let kv = if qwen {
            optional_dim("num_key_value_heads", heads)?
        } else {
            heads
        };
        let limit = dim(key("n_positions", "max_position_embeddings"))?;
        let inner = if gpt && config["n_inner"].is_null() {
            width * 4
        } else {
            optional_dim(key("n_inner", "intermediate_size"), width * 4)?
        };
        let layers = dim(key("n_layer", "num_hidden_layers"))?;
        let vocab = dim("vocab_size")?;
        let on = |name| config[name].as_bool() == Some(true);
        let valid = match family {
            Gpt => {
                !on("scale_attn_by_inverse_layer_idx")
                    && config["scale_attn_weights"].as_bool() != Some(false)
            }
            Bert => {
                !on("is_decoder")
                    && !on("add_cross_attention")
                    && config["position_embedding_type"]
                        .as_str()
                        .is_none_or(|x| x == "absolute")
            }
            _ => {
                config["rope_scaling"].is_null()
                    && config.get("rope_parameters").is_none()
                    && !on("use_sliding_window")
                    && config.get("layer_types").is_none_or(|v| {
                        v.as_array().is_some_and(|types| {
                            types.len() == layers
                                && types.iter().all(|t| t.as_str() == Some("full_attention"))
                        })
                    })
            }
        };
        if !valid || !head.is_power_of_two() || heads % kv != 0 || (!qwen && head * heads != width)
        {
            return Err("unsupported transformer configuration".into());
        }
        if config[key("activation_function", "hidden_act")]
            .as_str()
            .is_some_and(|x| x != act)
        {
            return Err("unsupported activation".into());
        }
        let scale = Scale::new(bits)?;
        let factor = f64::from(scale.denom_i32());
        let eps = config[epsilon_key]
            .as_f64()
            .ok_or("missing normalization epsilon")?;
        let epsilon = (eps * factor * factor).round().max(1.0);
        if !eps.is_finite() || eps < 0.0 || epsilon >= i64::MAX as f64 {
            return Err("invalid normalization epsilon".into());
        }
        let theta = qwen
            .then(|| {
                config["rope_theta"]
                    .as_f64()
                    .filter(|x| x.is_finite() && *x > 0.0)
                    .ok_or("invalid RoPE base")
            })
            .transpose()?;
        let bytes = fs::read(dir.join("model.safetensors"))?;
        let f = Weights {
            content: SafeTensors::deserialize(&bytes)?,
            scale: factor,
        };
        let has = |name: &str| f.content.tensor(name).is_ok();
        let [embed, position, segment] = names.embeddings;
        let prefix = if qwen || has(&format!("{}{embed}.weight", names.prefix)) {
            names.prefix
        } else {
            ""
        };
        let embedding = |name, rows| f.read(&format!("{prefix}{name}.weight"), &[rows, width]);
        let tokens = embedding(embed, vocab)?;
        if family != Bert && config["tie_word_embeddings"].as_bool() == Some(false) {
            return Err("decoder requires tied embeddings".into());
        }
        if family != Bert
            && has("lm_head.weight")
            && f.read("lm_head.weight", &[vocab, width])? != tokens
        {
            return Err("decoder requires tied embeddings".into());
        }
        let positions = (!qwen).then(|| embedding(position, limit)).transpose()?;
        let segments = (family == Bert)
            .then(|| embedding(segment, dim("type_vocab_size")?))
            .transpose()?;
        let norm = f.affine(&format!("{prefix}{}", names.head), &[width], !qwen, false)?;
        let bias = family != Qwen3 || on("attention_bias");
        let [q_proj, k_proj, v_proj] = names.qkv;
        let [up, down] = names.feed;
        let [pre, post] = names.norm;
        let mut data = Vec::with_capacity(layers);
        for layer in 0..layers {
            let stem = format!("{prefix}{}.{layer}", names.blocks);
            let name = |k| format!("{stem}.{k}");
            let mat = |k, n, m, b| f.affine(&name(k), &[n, m], b, gpt);
            let norm = |k, n| f.affine(&name(k), &[n], !qwen, false);
            let [q, k, v] = if gpt {
                let (w, b) = mat(q_proj, width * 3, width, true)?;
                std::array::from_fn(|i| {
                    let at = i * width;
                    (
                        w[at * width..][..width * width].to_vec(),
                        b[at..][..width].to_vec(),
                    )
                })
            } else {
                [
                    mat(q_proj, heads * head, width, bias)?,
                    mat(k_proj, kv * head, width, bias)?,
                    mat(v_proj, kv * head, width, bias)?,
                ]
            };
            let output_bias = !qwen || family == Qwen3 && bias;
            let out = mat(names.output, width, heads * head, output_bias)?;
            let qk = definition
                .head_normalization
                .then(|| -> Load<_> {
                    Ok([
                        norm("self_attn.q_norm", head)?,
                        norm("self_attn.k_norm", head)?,
                    ])
                })
                .transpose()?;
            data.push(LayerData {
                attention: [q, k, v, out],
                mlp: [
                    mat(up, inner, width, !qwen)?,
                    mat(down, width, inner, !qwen)?,
                ],
                norm: [norm(pre, width)?, norm(post, width)?],
                qk,
                gate: definition
                    .gated
                    .then(|| mat("mlp.gate_proj", inner, width, false))
                    .transpose()?,
            });
        }
        let activation = activation(scale, family)?;
        let soft = softmax::softmax_tables(scale, SemVersion::V3);
        let rotary = (0..=limit.next_power_of_two().ilog2())
            .map(|_| OnceLock::new())
            .collect();
        Ok(Self {
            definition,
            bits,
            width,
            head,
            limit,
            epsilon: epsilon as i64,
            theta,
            tokens,
            positions,
            segments,
            layers: data,
            norm,
            activation,
            soft,
            rotary,
        })
    }
    fn rotation(&self, rows: usize) -> Option<Rotary<'_>> {
        let theta = self.theta?;
        let n = rows.next_power_of_two();
        let i = n.ilog2() as usize;
        let half = self.head / 2;
        let (c, s) = self.rotary[i..]
            .iter()
            .find_map(OnceLock::get)
            .unwrap_or_else(|| {
                self.rotary[i].get_or_init(|| {
                    let scale = (1u64 << self.bits) as f64;
                    let waves: Vec<_> = (0..half)
                        .map(|i| libm::pow(theta, -((2 * i) as f64) / self.head as f64))
                        .collect();
                    (0..n.min(self.limit))
                        .flat_map(|r| {
                            waves.iter().map(move |&w| {
                                let (s, c) = libm::sincos(r as f64 * w);
                                ((c * scale).round() as i32, (s * scale).round() as i32)
                            })
                        })
                        .unzip()
                })
            });
        Some(Rotary {
            cos: &c[..rows * half],
            sin: &s[..rows * half],
        })
    }
    pub fn model<'a>(&'a self, rows: usize) -> crate::Result<Model<'a>> {
        if !(1..=self.limit).contains(&rows) {
            return Err("invalid sequence length");
        }
        let rotary = self.rotation(rows);
        let normalize = |(gain, bias): &'a Affine| NormalizationParameters {
            kind: self.definition.normalization,
            gain,
            bias,
            epsilon_variance_units: self.epsilon,
        };
        let encoder = self.definition.encoder;
        let mask = self.definition.mask;
        let tables = SoftmaxTables {
            probabilities: &self.soft.out,
            sums: &self.soft.sum,
            limit: self.soft.sum_scale as i32,
        };
        let factor = ((1u64 << self.bits) as f64 / libm::sqrt(self.head as f64)).round() as i32;
        let activation = Activation {
            lower: self.activation.0,
            correction: &self.activation.1,
        };
        let (layers, norms) = self
            .layers
            .iter()
            .map(|l| {
                let [q, k, v, o] = &l.attention;
                let [up, down] = l.mlp.each_ref().map(projection);
                let heads = |(w, b): &'a Affine| {
                    w.chunks_exact(self.width * self.head)
                        .zip(b.chunks_exact(self.head))
                        .map(|(weights, bias)| Projection { weights, bias })
                };
                let norm = l.qk.as_ref().map(|pair| pair.each_ref().map(normalize));
                let layer = Layer {
                    attention: Attention {
                        queries: heads(q).collect(),
                        groups: heads(k).zip(heads(v)).map(|(k, v)| [k, v]).collect(),
                        output: projection(o),
                        rotary,
                        mask,
                        tables,
                        factor,
                    },
                    mlp: Mlp {
                        up,
                        down,
                        gate: l.gate.as_ref().map(projection),
                        activation,
                    },
                    attention_norm: normalize(&l.norm[0]),
                    mlp_norm: normalize(&l.norm[1]),
                };
                (layer, norm)
            })
            .unzip();
        let norm = normalize(&self.norm);
        let arch = if encoder {
            Architecture::Encoder {
                embedding_norm: norm,
            }
        } else {
            Architecture::Decoder { final_norm: norm }
        };
        let input = PublicEmbeddings {
            width: self.width,
            tokens: &self.tokens,
            positions: self.positions.as_deref(),
            segments: self.segments.as_deref(),
        };
        Model::with_heads(rows, self.bits, input, layers, arch, norms)
    }
}

fn activation(scale: Scale, family: Family) -> Load<(i32, Vec<i32>)> {
    if family == Gpt {
        let factor = f64::from(scale.denom_i32());
        let bound = 8 * scale.denom_i32();
        let a = libm::sqrt(2.0 / std::f64::consts::PI);
        let values = (0..2 * bound)
            .map(|i| {
                let magnitude = f64::from((i - bound).abs());
                let x = magnitude / factor;
                let tail = 0.5 * magnitude * (1.0 - libm::tanh(a * (x + 0.044715 * x.powi(3))));
                libm::floor(0.5 - tail) as i32
            })
            .collect();
        return Ok((-bound, values));
    }
    let kind = if family == Bert {
        TableKind::GeluErf
    } else {
        TableKind::Silu
    };
    let t = table(kind, scale, SemVersion::V3);
    let IndexRule::SymClamp { bound_log } = t.index else {
        return Err("unsupported activation table".into());
    };
    Ok((-(1 << bound_log), t.entries))
}

fn projection((weights, bias): &Affine) -> Projection<'_> {
    Projection { weights, bias }
}
