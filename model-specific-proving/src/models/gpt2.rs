use super::*;

const NAMES: Names = Names {
    prefix: "transformer.",
    embeddings: ["wte", "wpe", ""],
    head: "ln_f",
    blocks: "h",
    qkv: ["attn.c_attn", "", ""],
    output: "attn.c_proj",
    feed: ["mlp.c_fc", "mlp.c_proj"],
    norm: ["ln_1", "ln_2"],
};
pub(crate) const DEFINITION: Definition = Definition {
    family: Family::Gpt,
    names: NAMES,
    activation: "gelu_new",
    epsilon_key: "layer_norm_epsilon",
    normalization: NormalizationKind::Layer,
    mask: SoftmaxMask::Causal,
    encoder: false,
    gated: false,
    head_normalization: false,
};
