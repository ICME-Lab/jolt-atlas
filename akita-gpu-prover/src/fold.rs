#[path = "challenges.rs"]
mod challenges;
pub use challenges::SparseFamily;

use super::{message, Bytes, Object, PreparedOpening, ERROR_LEN};
use crate::{
    transcript::{append_nonce, commitment_digest, Transcript},
    Field,
};
use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
};

extern "C" {
    fn akita_metal_fold(
        metal: *mut c_void,
        source: *mut c_void,
        opening: *mut c_void,
        commitment: *mut c_void,
        prefix: *mut c_void,
        input: *const Bytes,
        shape: *const u32,
        rejected: *mut bool,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
}

pub struct FoldLayout {
    pub chunks: u32,
    pub digit_bits: u32,
    pub digits: u32,
    pub coefficient_bound: u32,
}

pub struct Folded<'a> {
    pub(super) state: Object,
    pub(super) opening: &'a PreparedOpening<'a>,
    pub(super) chunks: u32,
    pub(super) depth: u32,
}

/// Root transcript parameters from the application's trusted Akita schedule.
pub struct RootSchedule<'a> {
    pub descriptor: &'a [u8],
    pub commitment_header: &'a [u8],
    pub evaluation_work: u32,
    pub fold_work: u32,
    pub response_attempts: u32,
    pub family: SparseFamily,
}

pub struct RootFold<'a> {
    pub response: Folded<'a>,
    pub argument: Vec<u8>,
    pub row_weights: Vec<Field>,
    pub transcript: Transcript,
}

impl PreparedOpening<'_> {
    /// Replay a standalone q128 packed root through its first accepted response.
    pub fn fold_root(
        &self,
        layout: &FoldLayout,
        schedule: &RootSchedule<'_>,
    ) -> Result<RootFold<'_>, String> {
        if layout.chunks != self.shape.chunks
            || schedule.response_attempts == 0
            || schedule.descriptor.is_empty()
            || schedule.descriptor.len() % 8 != 0
            || schedule.commitment_header.is_empty()
        {
            return Err("invalid Akita packed root transcript parameters".into());
        }
        let pairs = self.group.source.columns as usize * self.group.shape.blocks as usize;
        let shell = schedule
            .family
            .shell(self.retained as usize)
            .ok_or("invalid sparse family")?;
        let len = shell
            .message_len(pairs)
            .ok_or("Akita group message exceeds bounds")?;
        let mut transcript = Transcript::standalone(&self.session, schedule.descriptor);
        transcript.absorb(&commitment_digest(
            schedule.commitment_header,
            self.group.root(),
        ));
        // Akita serializes point coordinates from the least significant index bit.
        for value in self.point.iter().rev().chain(&self.evaluations) {
            transcript.absorb(&value.to_bytes());
        }
        transcript.absorb(&self.payload);
        let mut argument = self.payload.to_vec();
        let row_weights = if self.evaluations.len() > 1 {
            transcript.work(schedule.evaluation_work, &mut argument)?;
            transcript.field_challenges(self.evaluations.len())?
        } else {
            if schedule.evaluation_work != 0 {
                return Err("unexpected Akita single-claim evaluation work".into());
            }
            vec![Field::ONE]
        };
        let prefix = argument.len();
        let mut message = vec![0u8; len];
        for nonce in 0..schedule.response_attempts {
            let mut candidate = transcript.clone();
            argument.truncate(prefix);
            let word = u64::from(nonce);
            candidate.absorb(&word.to_le_bytes());
            append_nonce(&mut argument, word);
            candidate.work(schedule.fold_work, &mut argument)?;
            candidate.squeeze(&mut message);
            let (end, terms) = shell
                .decode(pairs, &message)
                .ok_or("invalid Akita group squeeze")?;
            if let Some(response) = self.fold_words(layout, &end, &terms)? {
                return Ok(RootFold {
                    response,
                    argument,
                    row_weights,
                    transcript: candidate,
                });
            }
        }
        Err("Akita fold-response nonce range exhausted".into())
    }

    #[cfg(test)]
    pub(crate) fn fold_message(
        &self,
        layout: &FoldLayout,
        family: SparseFamily,
        message: &[u8],
    ) -> Result<Folded<'_>, String> {
        if layout.chunks != self.shape.chunks {
            return Err("Akita D and fold chunk geometry disagree".into());
        }
        let pairs = self.group.source.columns as usize * self.group.shape.blocks as usize;
        let (end, terms) = family
            .shell(self.retained as usize)
            .and_then(|shell| shell.decode(pairs, message))
            .ok_or("invalid Akita sparse group message")?;
        self.fold_words(layout, &end, &terms)?
            .ok_or_else(|| "Akita fold response exceeds its bound".into())
    }

    fn fold_words(
        &self,
        layout: &FoldLayout,
        end: &[u32],
        terms: &[u32],
    ) -> Result<Option<Folded<'_>>, String> {
        let group = self.group;
        let source = group.source;
        let pairs = (source.columns as usize) * (group.shape.blocks as usize);
        let extent = group.shape.da as usize * group.shape.positions as usize;
        let tiles = extent.div_ceil(256).max(pairs.div_ceil(32));
        let FoldLayout {
            chunks,
            digit_bits,
            digits,
            coefficient_bound,
        } = *layout;
        if end.len() != pairs + 1
            || !matches!(chunks, 1 | 2 | 4 | 8)
            || !(2..=8).contains(&digit_bits)
            || digits == 0
            || digits > 32
            || coefficient_bound > i32::MAX as u32
            || tiles
                .checked_mul(group.shape.ra as usize * group.shape.da as usize)
                .is_none_or(|count| count > u32::MAX as usize)
            || group
                .shape
                .da
                .checked_mul(group.shape.positions)
                .and_then(|n| n.checked_mul(chunks))
                .and_then(|n| n.checked_mul(digits))
                .is_none()
        {
            return Err("invalid Akita fold geometry".into());
        }
        let shape = [
            source.columns,
            source.indices,
            group.shape.blocks,
            group.shape.da,
            group.shape.positions,
            self.retained,
            chunks,
            digit_bits,
            digits,
            coefficient_bound,
            group.shape.ra,
        ];
        let input = [Bytes::new(end), Bytes::new(terms)];
        let mut rejected = false;
        let mut error = [0; ERROR_LEN];
        // Only the bound and consistency status are read back; both witness spans stay resident.
        let state = unsafe {
            akita_metal_fold(
                source.owner.0 .0.as_ptr(),
                source.buffer.0.as_ptr(),
                self.state.0.as_ptr(),
                group.commitment._state.0.as_ptr(),
                group.setup.prefix.0.as_ptr(),
                input.as_ptr(),
                shape.as_ptr(),
                &mut rejected,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if rejected {
            return Ok(None);
        }
        let state = NonNull::new(state)
            .map(Object)
            .ok_or_else(|| message(&error))?;
        Ok(Some(Folded {
            state,
            opening: self,
            chunks,
            depth: digits,
        }))
    }
}

#[cfg(test)]
impl Folded<'_> {
    pub(crate) fn bytes(
        &self,
        metal: &super::Metal,
        digits: &mut [i8],
        quotients: &mut [[u8; 16]],
    ) {
        super::super::read_state(metal, &self.state, digits, quotients);
    }
}
