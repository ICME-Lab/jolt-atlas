use super::*;

const NAMES: Names = Names {
    prefix: "model.",
    embeddings: ["embed_tokens", "", ""],
    head: "norm",
    blocks: "layers",
    qkv: ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
    output: "self_attn.o_proj",
    feed: ["mlp.up_proj", "mlp.down_proj"],
    norm: ["input_layernorm", "post_attention_layernorm"],
};
pub(crate) const DEFINITION: Definition = Definition {
    family: Family::Qwen2,
    names: NAMES,
    activation: "silu",
    epsilon_key: "rms_norm_eps",
    normalization: NormalizationKind::Rms,
    mask: SoftmaxMask::Causal,
    encoder: false,
    gated: true,
    head_normalization: false,
};
