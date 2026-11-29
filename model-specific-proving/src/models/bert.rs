use super::*;

pub(crate) const DEFINITION: Definition = Definition {
    family: Family::Bert,
    prefix: "bert.",
    embeddings: [
        "embeddings.word_embeddings",
        "embeddings.position_embeddings",
        "embeddings.token_type_embeddings",
    ],
    head: "embeddings.LayerNorm",
    blocks: "encoder.layer",
    qkv: [
        "attention.self.query",
        "attention.self.key",
        "attention.self.value",
    ],
    output: "attention.output.dense",
    feed: ["intermediate.dense", "output.dense"],
    norm: ["attention.output.LayerNorm", "output.LayerNorm"],
    activation: "gelu",
    epsilon_key: "layer_norm_eps",
    normalization: NormalizationKind::Layer,
    mask: SoftmaxMask::Full,
    encoder: true,
    gated: false,
    head_normalization: false,
};
