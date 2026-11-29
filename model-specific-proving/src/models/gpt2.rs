use super::*;

pub(crate) const DEFINITION: Definition = Definition {
    family: Family::Gpt,
    prefix: "transformer.",
    embeddings: ["wte", "wpe", ""],
    head: "ln_f",
    blocks: "h",
    qkv: ["attn.c_attn", "", ""],
    output: "attn.c_proj",
    feed: ["mlp.c_fc", "mlp.c_proj"],
    norm: ["ln_1", "ln_2"],
    activation: "gelu_new",
    epsilon_key: "layer_norm_epsilon",
    normalization: NormalizationKind::Layer,
    mask: SoftmaxMask::Causal,
    encoder: false,
    gated: false,
    head_normalization: false,
};
