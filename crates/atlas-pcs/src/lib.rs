//! Atlas polynomial commitments and the optional direct Akita adapter.

#[cfg(any(feature = "akita", feature = "akita-verifier"))]
pub mod akita;
pub mod bitz;
pub mod commitment_scheme;
