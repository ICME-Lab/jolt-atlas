use super::*;

pub(crate) const DEFINITION: Definition = Definition {
    family: Family::Qwen3,
    head_normalization: true,
    ..qwen2::DEFINITION
};
