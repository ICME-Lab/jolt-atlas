//! Bit-exact SHAKE256 masked transcript matching `device/transcript.cuh` (`Q4Step01`,
//! `Q4Bulk01`, `Q4Bits24`, `Q4Hist22`) for the full 36-layer Qwen3-4B Whiteout IOP.
//!
//! Unlike cleartext `crate::wire::Wire`, this transcript:
//! 1. Starts from a 32-byte `zk_init_seed` squeezed from Whiteout's Spongefish transcript
//!    after absorbing `(model_pin, C_in, C_out, C_adv, C_trace, C_model, cm_pad)`.
//! 2. Absorbs ONLY masked field elements `m_hat = m + p` (never plaintext `Advice` or
//!    plaintext IOP messages), the mid-IOP hiding commitment `cm_late` (256 bytes), and
//!    the two PoW nonces (`Q4Bits24`, `Q4Hist22`) derived solely from the masked chain.
//! 3. Emits a 32-byte final chain digest `chain_end` that is absorbed back into Whiteout's
//!    Spongefish transcript before Stream 2 (zero-leak Advice sumchecks) and Akita's
//!    6-group masked opening prefix.

use crate::zk::sym::Sym;
use jolt_field::{Ring, Zero};
use jolt_zk::masking::{PadIndex, ZkError};
use qwen3_akita::{E, F, P};
use rayon::prelude::*;
use sha3::digest::{ExtendableOutput, Update, XofReader};
use shake::Shake256;

/// Exact fixed count of masked `E` field messages emitted by the 36-layer Qwen3-4B IOP
/// (excluding the 2 PoW nonces and 256-byte `cm_late`, which occupy 18 unmasked 16-byte
/// slots in CUDA's `p.fields[0..7734]`).
pub const FULL_36L_MASKED_FIELDS: usize = 7716;

/// Exact 16-byte slot index of `price<24>` PoW nonce inside CUDA's `p.fields`.
pub const CUDA_SLOT_POW24: usize = 0;

fn expand(parts: &[&[u8]]) -> impl XofReader {
    let mut h = Shake256::default();
    for p in parts {
        Update::update(&mut h, p);
    }
    h.finalize_xof()
}

fn sample(mut stream: impl XofReader, out: &mut [E]) {
    let mut valid = || loop {
        let mut raw = [0u8; 8];
        stream.read(&mut raw);
        let v = u64::from_le_bytes(raw);
        if v < P {
            break F::from_u64(v);
        }
    };
    for elem in out {
        *elem = E::new(valid(), valid());
    }
}

/// Bit-exact SHAKE256 masked transcript reader for the 36-layer Qwen3-4B IOP.
///
/// Mirrors `device/transcript.cuh`'s `Program::draw`, `price<24>`, and `price<22>`
/// when `p.started = true` and `p.mail->seed = zk_init_seed`.
pub struct ShakeMaskedIo<'a> {
    chain: [u8; 32],
    pending: Vec<u8>,
    masked_fields: &'a [E],
    field_cursor: usize,
    pad_base: usize,
    nonce24: u32,
    nonce22: u32,
    cm_late: &'a [u8],
    used_pow24: bool,
    used_pow22: bool,
    used_cm_late: bool,
}

impl<'a> ShakeMaskedIo<'a> {
    pub fn new(
        init_seed: [u8; 32],
        masked_fields: &'a [E],
        pad_base: usize,
        nonce24: u32,
        nonce22: u32,
        cm_late: &'a [u8],
    ) -> Self {
        Self {
            chain: init_seed,
            pending: Vec::with_capacity(4096),
            masked_fields,
            field_cursor: 0,
            pad_base,
            nonce24,
            nonce22,
            cm_late,
            used_pow24: false,
            used_pow22: false,
            used_cm_late: false,
        }
    }

    pub fn fields_consumed(&self) -> usize {
        self.field_cursor
    }

    /// Finalize by flushing any remaining pending masked bytes (`draw(0)`) and returning
    /// the 32-byte final chain digest.
    pub fn finish(mut self) -> Result<[u8; 32], ZkError> {
        if self.field_cursor != self.masked_fields.len() {
            return Err(ZkError::InvalidRelation {
                reason: "trailing masked fields in 36-layer SHAKE transcript",
            });
        }
        if !self.used_pow24 || !self.used_pow22 || !self.used_cm_late {
            return Err(ZkError::InvalidRelation {
                reason: "incomplete 36-layer SHAKE transcript milestones",
            });
        }
        if !self.pending.is_empty() {
            let _ = self.draw(0);
        }
        Ok(self.chain)
    }

    /// Read the next masked extension-field element `m_hat = m + p`, append its canonical
    /// 16 little-endian bytes to `pending`, and return its symbolic `Sym` over `pad_base + idx`.
    pub fn next_field(&mut self) -> Result<Sym, ZkError> {
        let idx = self.field_cursor;
        let m_hat = *self
            .masked_fields
            .get(idx)
            .ok_or(ZkError::InvalidRelation {
                reason: "truncated masked fields in 36-layer SHAKE transcript",
            })?;
        self.field_cursor += 1;
        self.pending
            .extend_from_slice(&m_hat.coeffs[0].to_canonical_u64().to_le_bytes());
        self.pending
            .extend_from_slice(&m_hat.coeffs[1].to_canonical_u64().to_le_bytes());
        Ok(Sym::masked(m_hat, PadIndex(self.pad_base + idx)))
    }

    /// Read `n` masked extension-field elements.
    pub fn take_fields(&mut self, n: usize) -> Result<Vec<Sym>, ZkError> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.next_field()?);
        }
        Ok(out)
    }

    /// Absorb the mid-IOP hiding commitment `cm_late` (256 raw canonical bytes) into `pending`
    /// at the exact boundary matching `device/lookup.cuh::bind_table`.
    pub fn absorb_cm_late(&mut self) -> Result<(), ZkError> {
        if self.used_cm_late || self.cm_late.len() != 256 {
            return Err(ZkError::InvalidRelation {
                reason: "invalid cm_late absorption",
            });
        }
        self.used_cm_late = true;
        self.pending.extend_from_slice(self.cm_late);
        Ok(())
    }

    /// Verify and advance one of the two PoW-guarded draws (`Q4Bits24` or `Q4Hist22`),
    /// matching `device/transcript.cuh::price<24>` / `price<22>` and `Wire::guarded` bit-for-bit.
    pub fn guarded(&mut self, early: bool) -> Result<Vec<E>, ZkError> {
        let _ = self.draw(0);
        let (domain, bits, nonce_u32) = if early {
            if self.used_pow24 {
                return Err(ZkError::InvalidRelation {
                    reason: "duplicate Q4Bits24 draw",
                });
            }
            self.used_pow24 = true;
            (&b"Q4Bits24"[..], 24u32, self.nonce24)
        } else {
            if self.used_pow22 {
                return Err(ZkError::InvalidRelation {
                    reason: "duplicate Q4Hist22 draw",
                });
            }
            self.used_pow22 = true;
            (&b"Q4Hist22"[..], 22u32, self.nonce22)
        };
        if nonce_u32 == u32::MAX {
            return Err(ZkError::InvalidRelation {
                reason: "invalid PoW nonce sentinel",
            });
        }
        let nonce_bytes = u64::from(nonce_u32).to_le_bytes();
        let mut stream = expand(&[domain, &self.chain, &nonce_bytes]);
        let mut work = [0u8; 8];
        stream.read(&mut work);
        if (u64::from_le_bytes(work) & ((1u64 << bits) - 1)) != 0 {
            return Err(ZkError::InvalidRelation {
                reason: "PoW predicate failed on masked SHAKE transcript",
            });
        }
        stream.read(&mut self.chain);
        let mut out = vec![E::zero(); if early { 2 } else { 1 }];
        sample(stream, &mut out);
        Ok(out)
    }

    /// Absorb `pending` into `chain` via `Q4Step01` (and `Q4Bulk01` when `n > 6`) and draw `n` coins.
    pub fn draw(&mut self, n: usize) -> Vec<E> {
        let mut stream = expand(&[
            b"Q4Step01",
            &self.chain,
            &(n as u64).to_le_bytes(),
            &(self.pending.len() as u64).to_le_bytes(),
            &self.pending,
        ]);
        self.pending.clear();
        stream.read(&mut self.chain);
        let mut out = vec![E::zero(); n];
        if n <= 6 {
            sample(stream, &mut out);
        } else {
            out.par_chunks_mut(8).enumerate().for_each(|(i, b)| {
                sample(
                    expand(&[b"Q4Bulk01", &self.chain, &((i + 1) as u64).to_le_bytes()]),
                    b,
                );
            });
        }
        out
    }

    /// Draw a single coin (`draw(1)[0]`).
    pub fn coin(&mut self) -> E {
        self.draw(1)[0]
    }
}

/// CPU helper for grinding a valid `Q4Bits24` or `Q4Hist22` PoW nonce on a masked chain
/// (used in local parity tests without GPU; on RTX 5090, `device/transcript.cuh::price` grinds in <1 ms).
pub fn grind_pow_nonce(chain: &[u8; 32], early: bool) -> u32 {
    let (domain, bits) = if early {
        (&b"Q4Bits24"[..], 24u32)
    } else {
        (&b"Q4Hist22"[..], 22u32)
    };
    let mask = (1u64 << bits) - 1;
    let found = (0u32..u32::MAX)
        .into_par_iter()
        .by_exponential_blocks()
        .find_first(|&nonce| {
            let mut stream = expand(&[domain, chain, &u64::from(nonce).to_le_bytes()]);
            let mut work = [0u8; 8];
            stream.read(&mut work);
            (u64::from_le_bytes(work) & mask) == 0
        });
    found.expect("valid PoW nonce")
}

/// Counting-only stand-in for `ShakeMaskedIo` used during deterministic `PadLayout` sizing.
pub struct CountingShakeIo {
    pub count: usize,
    pub pad_base: usize,
    coin_idx: u64,
}

impl CountingShakeIo {
    pub fn new(pad_base: usize) -> Self {
        Self {
            count: 0,
            pad_base,
            coin_idx: 1,
        }
    }

    pub fn next_field(&mut self) -> Result<Sym, ZkError> {
        let idx = self.count;
        self.count += 1;
        Ok(Sym::masked(E::zero(), PadIndex(self.pad_base + idx)))
    }

    pub fn draw(&mut self, n: usize) -> Vec<E> {
        (0..n)
            .map(|_| {
                self.coin_idx += 1;
                E::new(
                    F::from_u64(self.coin_idx * 13 + 7),
                    F::from_u64(self.coin_idx * 29 + 11),
                )
            })
            .collect()
    }
}

/// Unified trait implemented by both [`ShakeMaskedIo`] (real proving/verification) and
/// [`CountingShakeIo`] (pad counting) so Stream 1 replay code runs identically in both modes.
pub trait Stream1Io {
    fn next_field(&mut self) -> Result<Sym, ZkError>;
    fn absorb_cm_late(&mut self) -> Result<(), ZkError>;
    fn guarded(&mut self, early: bool) -> Result<Vec<E>, ZkError>;
    fn draw(&mut self, n: usize) -> Vec<E>;
    fn coin(&mut self) -> E {
        self.draw(1)[0]
    }
    fn take_fields(&mut self, n: usize) -> Result<Vec<Sym>, ZkError> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.next_field()?);
        }
        Ok(out)
    }
}

impl Stream1Io for ShakeMaskedIo<'_> {
    fn next_field(&mut self) -> Result<Sym, ZkError> {
        ShakeMaskedIo::next_field(self)
    }
    fn absorb_cm_late(&mut self) -> Result<(), ZkError> {
        ShakeMaskedIo::absorb_cm_late(self)
    }
    fn guarded(&mut self, early: bool) -> Result<Vec<E>, ZkError> {
        ShakeMaskedIo::guarded(self, early)
    }
    fn draw(&mut self, n: usize) -> Vec<E> {
        ShakeMaskedIo::draw(self, n)
    }
}

impl Stream1Io for CountingShakeIo {
    fn next_field(&mut self) -> Result<Sym, ZkError> {
        CountingShakeIo::next_field(self)
    }
    fn absorb_cm_late(&mut self) -> Result<(), ZkError> {
        Ok(())
    }
    fn guarded(&mut self, early: bool) -> Result<Vec<E>, ZkError> {
        Ok(self.draw(if early { 2 } else { 1 }))
    }
    fn draw(&mut self, n: usize) -> Vec<E> {
        CountingShakeIo::draw(self, n)
    }
}
