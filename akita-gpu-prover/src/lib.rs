//! GPU kernels for the standalone Akita model prover.
pub const METAL_SOURCE: &str = include_str!("prover.metal");
pub const MODULUS: u128 = u128::MAX - 0xa7f6;
