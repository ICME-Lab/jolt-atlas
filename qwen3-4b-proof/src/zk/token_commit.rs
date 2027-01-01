//! Shared 256-byte LHL-salted compressed Ajtai commitments over `Q64Ext2Profile`
//! ($p = 2^{64} - 59$, 169-bit ADPS16 Q-SVP).
//!
//! Matches `zkarc-akita-commit::Q64Committer` byte-for-byte (`ring_dim = 128`,
//! `output_rank = 4`, `TwoLevelBinaryCompression<F, 64, 32, 4>`, disjoint matrix/compression
//! seeds `seed[0] ^ 0xA1` / `seed[0] ^ 0xC2`) so that `qwen3-4b-proof` and Jolt 1--4
//! open the exact same 256-byte commitments $C_{\mathrm{in}}, C_{\mathrm{out}}$ on shared
//! padded token tensors without revealing token IDs or logical sequence lengths.

use crate::model::{T, V};
use akita_algebra::{tables::q128_primes, CrtNttParamSet, CyclotomicCrtNtt};
use akita_error::AkitaError;
use akita_params::zk::{
    blinding_cols_for, DigitAlphabet, HiddenImage, HiddenRows, BLINDING_LOG_BASIS,
};
use akita_types::zk::{ImageCompression, ImageCompressor};
use akita_types::{AkitaExpandedSetup, AkitaSetupSeed};
use akita_zk_common::pad_commit::{PreparedMatrix, TwoLevelBinaryCompression};
use akita_zk_common::{AkitaZkProfile, Q64Ext2Profile};
use akita_zk_prover::pad_commit::PreparedCompression;
use jolt_field::Zero;
use jolt_transcript::Encoding;
use qwen3_akita::F;
use rand_core::{CryptoRng, RngCore};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use zeroize::Zeroizing;

/// Exact compressed commitment length in bytes (`32 * 8 = 256` bytes over `Prime64Offset59`).
pub const TOKEN_COMMITMENT_BYTES: usize = 256;

/// Ring dimension matching `zkarc-akita-commit::Q64Committer`.
pub const TOKEN_COMMIT_RING_DIM: usize = 128;

/// Output rank matching `zkarc-akita-commit::Q64Committer` (`output_rank = 4`, `image_len = 512`).
pub const TOKEN_COMMIT_OUTPUT_RANK: usize = 4;

/// Balanced radix-16 digits per token ID (`16^5 = 1,048,576 > V = 151,936`).
pub const DIGITS_PER_TOKEN: usize = 5;

/// Fixed 16-byte domain tag matching `zkarc_akita_commit::CommitTag::TensorBoundary`.
pub const TENSOR_BOUNDARY_TAG: [u8; 16] = *b"zkARc-v2-tensor!";

/// Public 256-byte LHL-salted commitment to a fixed-capacity padded token tensor.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TokenCommitment {
    pub bytes: Vec<u8>,
}

/// Private opening witness for a [`TokenCommitment`] (zeroized on drop).
#[derive(Clone)]
pub struct TokenOpening {
    pub tokens: Vec<u32>,
    pub message_digits: Zeroizing<Vec<i8>>,
    pub salt_digits: Zeroizing<Vec<i8>>,
    pub compressed_payload: Vec<F>,
    pub compression_witness: Zeroizing<Vec<i8>>,
}

/// Geometry of the `Q64Ext2Profile` LHL-salted token committer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenCommitGeometry {
    pub ring_dim: usize,
    pub output_rank: usize,
    pub msg_cols: usize,
    pub blinding_cols: usize,
    pub total_cols: usize,
    pub image_len: usize,
}

/// Deterministic `Q64Ext2Profile` LHL-salted token committer matching `zkarc-akita-commit::Q64Committer`.
pub struct Q64TokenCommitter {
    geometry: TokenCommitGeometry,
    matrix: PreparedMatrix<TOKEN_COMMIT_RING_DIM, 4>,
    compression: TwoLevelBinaryCompression<F, 64, 32, 4>,
}

/// Digit length of a packed padded token tensor with capacity `2^padded_dim_log2`:
/// `18`-byte domain header (`36` nibbles) + `5 * 2^padded_dim_log2` balanced radix-16 digits.
pub fn packed_token_digit_len(padded_dim_log2: u8) -> usize {
    36 + (1usize << padded_dim_log2) * DIGITS_PER_TOKEN
}

/// Pack a token slice into balanced radix-16 digits `[-8, 7]` with zero-padding to `2^padded_dim_log2`.
pub fn pack_token_tensor_digits(
    edge_id: u8,
    tokens: &[u32],
    padded_dim_log2: u8,
) -> Result<Vec<i8>, AkitaError> {
    let cap = 1usize << padded_dim_log2;
    if tokens.len() > cap {
        return Err(AkitaError::InvalidInput(format!(
            "token length {} exceeds padded capacity 2^{padded_dim_log2}",
            tokens.len()
        )));
    }
    for (i, &tok) in tokens.iter().enumerate() {
        if tok as usize >= V {
            return Err(AkitaError::InvalidInput(format!(
                "token {tok} at index {i} outside [0, {V})"
            )));
        }
    }
    let mut header = [0u8; 18];
    header[..16].copy_from_slice(&TENSOR_BOUNDARY_TAG);
    header[16] = edge_id;
    header[17] = padded_dim_log2;

    let mut digits = Vec::with_capacity(packed_token_digit_len(padded_dim_log2));
    for &b in &header {
        digits.push(((b & 0x0f) as i8) - 8);
        digits.push((((b >> 4) & 0x0f) as i8) - 8);
    }
    for i in 0..cap {
        let mut val = tokens.get(i).copied().unwrap_or(0);
        for _ in 0..DIGITS_PER_TOKEN {
            digits.push(((val & 0x0f) as i8) - 8);
            val >>= 4;
        }
    }
    Ok(digits)
}

fn apply_ring_matrix_i8<const D: usize, const N: usize>(
    matrix: &[CyclotomicCrtNtt<i32, N, D>],
    rows: usize,
    cols: usize,
    params: &CrtNttParamSet<i32, N, D>,
    coords: &[i8],
) -> Result<Vec<F>, AkitaError> {
    let expected = cols * D;
    if coords.len() != expected {
        return Err(AkitaError::InvalidSize {
            expected,
            actual: coords.len(),
        });
    }
    if rows.checked_mul(cols) != Some(matrix.len()) {
        return Err(AkitaError::InvalidSetup(
            "invalid prepared matrix dimensions".into(),
        ));
    }
    let mut accs = vec![CyclotomicCrtNtt::<i32, N, D>::zero(); rows];
    let mut col_ntt = CyclotomicCrtNtt::<i32, N, D>::zero();
    for (col, arr) in coords.as_chunks::<D>().0.iter().enumerate() {
        col_ntt.assign_i8_with_params(arr, params);
        for (row, acc) in accs.iter_mut().enumerate() {
            acc.add_assign_pointwise_mul(&matrix[row * cols + col], &col_ntt, params);
        }
    }
    col_ntt.wipe();
    let mut out = Vec::with_capacity(rows * D);
    for acc in &mut accs {
        let ring = acc.to_ring_ct::<F>(params);
        out.extend_from_slice(ring.coefficients());
        acc.wipe();
    }
    Ok(out)
}

impl Q64TokenCommitter {
    /// Construct a `Q64Ext2Profile` committer (`ring_dim = 128`, `output_rank = 4`,
    /// 256-byte terminal compression, certified LHL blinding) matching `zkarc-akita-commit::Q64Committer`.
    pub fn new(setup_seed: [u8; 32], padded_dim_log2: u8) -> Result<Self, AkitaError> {
        let max_digits = packed_token_digit_len(padded_dim_log2);
        let ring_dim = TOKEN_COMMIT_RING_DIM;
        let output_rank = TOKEN_COMMIT_OUTPUT_RANK;
        let msg_cols = max_digits.div_ceil(ring_dim).max(1);
        let blinding_cols = blinding_cols_for(
            HiddenImage {
                rows: output_rank,
                ring_dim,
                modulus: Q64Ext2Profile::MODULUS_PROFILE,
                hidden: HiddenRows::None,
            },
            DigitAlphabet {
                log_basis: BLINDING_LOG_BASIS,
            },
        )?;
        let total_cols = msg_cols + blinding_cols;
        let image_len = output_rank * ring_dim;
        let main_elems = output_rank * total_cols * ring_dim;

        let mut mat_seed = setup_seed;
        mat_seed[0] ^= 0xA1;
        let mut cmp_seed = setup_seed;
        cmp_seed[0] ^= 0xC2;

        let expanded_mat = Arc::new(AkitaExpandedSetup::<F>::derive_stream(
            AkitaSetupSeed::shake256_paged_v1(mat_seed),
            main_elems,
        )?);
        let ring_view = expanded_mat
            .shared_matrix()
            .ring_view::<TOKEN_COMMIT_RING_DIM>(output_rank, total_cols)?;
        let primes_table = q128_primes();
        let primes: [akita_algebra::ntt::NttPrime<i32>; 4] = primes_table[..4]
            .try_into()
            .map_err(|_| AkitaError::InvalidSetup("invalid CRT prime count".into()))?;
        let matrix = PreparedMatrix::<TOKEN_COMMIT_RING_DIM, 4>::new(ring_view.as_slice(), primes);
        let compression = TwoLevelBinaryCompression::<F, 64, 32, 4>::new(cmp_seed, image_len)?;
        Ok(Self {
            geometry: TokenCommitGeometry {
                ring_dim,
                output_rank,
                msg_cols,
                blinding_cols,
                total_cols,
                image_len,
            },
            matrix,
            compression,
        })
    }

    pub fn geometry(&self) -> TokenCommitGeometry {
        self.geometry
    }

    /// Commit a padded token sequence with fresh LHL blinding salt.
    pub fn commit<R: RngCore + CryptoRng>(
        &self,
        edge_id: u8,
        tokens: &[u32],
        padded_dim_log2: u8,
        rng: &mut R,
    ) -> Result<(TokenCommitment, TokenOpening), AkitaError> {
        let mut msg_digits = pack_token_tensor_digits(edge_id, tokens, padded_dim_log2)?;
        msg_digits.resize(self.geometry.msg_cols * self.geometry.ring_dim, 0);
        let salt_len = self.geometry.blinding_cols * self.geometry.ring_dim;
        let mut raw = vec![0u8; salt_len.div_ceil(2)];
        rng.fill_bytes(&mut raw);
        let mut salt_digits = Zeroizing::new(Vec::with_capacity(salt_len));
        for &b in &raw {
            if salt_digits.len() < salt_len {
                salt_digits.push(((b & 0x0f) as i8) - 8);
            }
            if salt_digits.len() < salt_len {
                salt_digits.push((((b >> 4) & 0x0f) as i8) - 8);
            }
        }

        let mut combined = Zeroizing::new(Vec::with_capacity(
            self.geometry.total_cols * self.geometry.ring_dim,
        ));
        combined.extend_from_slice(&msg_digits);
        combined.extend_from_slice(&salt_digits);

        let image = apply_ring_matrix_i8(
            &self.matrix.rings,
            self.geometry.output_rank,
            self.geometry.total_cols,
            &self.matrix.params,
            &combined,
        )?;
        let prepared = PreparedCompression(&self.compression);
        let compressed = prepared.compress(&image)?;

        let mut bytes = vec![0u8; TOKEN_COMMITMENT_BYTES];
        for (i, elem) in compressed.payload.iter().enumerate() {
            bytes[i * 8..(i + 1) * 8].copy_from_slice(elem.encode().as_ref());
        }

        Ok((
            TokenCommitment { bytes },
            TokenOpening {
                tokens: tokens.to_vec(),
                message_digits: Zeroizing::new(msg_digits),
                salt_digits,
                compressed_payload: compressed.payload,
                compression_witness: Zeroizing::new(compressed.witness),
            },
        ))
    }

    /// Verify a `TokenOpening` against its 256-byte `TokenCommitment` and token sequence.
    pub fn verify_opening(
        &self,
        commitment: &TokenCommitment,
        opening: &TokenOpening,
        edge_id: u8,
        padded_dim_log2: u8,
    ) -> Result<(), AkitaError> {
        if commitment.bytes.len() != TOKEN_COMMITMENT_BYTES {
            return Err(AkitaError::InvalidSize {
                expected: TOKEN_COMMITMENT_BYTES,
                actual: commitment.bytes.len(),
            });
        }
        let mut expected_msg = pack_token_tensor_digits(edge_id, &opening.tokens, padded_dim_log2)?;
        expected_msg.resize(self.geometry.msg_cols * self.geometry.ring_dim, 0);
        if opening.message_digits.as_slice() != expected_msg.as_slice() {
            return Err(AkitaError::InvalidInput(
                "token message digits mismatch".into(),
            ));
        }
        if opening.salt_digits.len() != self.geometry.blinding_cols * self.geometry.ring_dim {
            return Err(AkitaError::InvalidInput("salt length mismatch".into()));
        }
        for &d in opening.salt_digits.iter() {
            if !(-8..=7).contains(&d) {
                return Err(AkitaError::InvalidInput("salt digit out of range".into()));
            }
        }
        let mut combined = Zeroizing::new(Vec::with_capacity(
            self.geometry.total_cols * self.geometry.ring_dim,
        ));
        combined.extend_from_slice(&opening.message_digits);
        combined.extend_from_slice(&opening.salt_digits);
        let expected_image = apply_ring_matrix_i8(
            &self.matrix.rings,
            self.geometry.output_rank,
            self.geometry.total_cols,
            &self.matrix.params,
            &combined,
        )?;

        self.compression.check(
            self.geometry.image_len,
            &opening.compressed_payload,
            &opening.compression_witness,
        )?;
        let reconstructed = self
            .compression
            .reconstruct(self.geometry.image_len, &opening.compression_witness)?;
        if reconstructed != expected_image {
            return Err(AkitaError::InvalidInput(
                "two-level compression image reconstruction mismatch".into(),
            ));
        }

        let mut expected_bytes = vec![0u8; TOKEN_COMMITMENT_BYTES];
        for (i, elem) in opening.compressed_payload.iter().enumerate() {
            expected_bytes[i * 8..(i + 1) * 8].copy_from_slice(elem.encode().as_ref());
        }
        if expected_bytes != commitment.bytes {
            return Err(AkitaError::InvalidInput(
                "token commitment bytes mismatch".into(),
            ));
        }
        Ok(())
    }

    /// Evaluate the multilinear extension of the padded token tensor (zero-padded to `T = 1024`)
    /// at a random point `r` of length `log2(T) = 10`.
    pub fn eval_padded_mle(tokens: &[u32], point: &[qwen3_akita::E]) -> qwen3_akita::E {
        assert_eq!(point.len(), 10);
        let weights = crate::wire::eq(point);
        let mut acc = qwen3_akita::E::zero();
        for (i, &tok) in tokens.iter().take(T).enumerate() {
            acc += crate::wire::scale(weights[i], i64::from(tok));
        }
        acc
    }
}
