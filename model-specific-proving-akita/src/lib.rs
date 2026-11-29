//! Model-specific fixed-point proofs built with the Jolt crates.
//!
//! Akita-only restoration of the grouped one-hot Transformer prover.

pub mod layers;
pub mod models;
pub mod protocol;
#[cfg(feature = "safetensors-weights")]
pub mod weights;
