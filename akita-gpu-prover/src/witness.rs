use super::{
    digit_parameters, message, CommittedWitness, Folded, K16Layout, Object, Setup, Shape, ERROR_LEN,
};
use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
};

extern "C" {
    fn akita_metal_witness(
        metal: *mut c_void,
        fold: *mut c_void,
        commitment: *mut c_void,
        opening: *mut c_void,
        spans: *const [u32; 24],
        num_spans: usize,
        size: usize,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
}

pub struct Witness<'a> {
    pub(super) buffer: Object,
    pub(super) setup: &'a Setup<'a>,
    pub(super) live: usize,
    pub(super) padded: usize,
}

impl Witness<'_> {
    pub fn live_len(&self) -> usize {
        self.live
    }

    pub fn padded_len(&self) -> usize {
        self.padded
    }
}

pub struct SuccessorKey<'a> {
    setup: &'a Setup<'a>,
    a: Object,
    b: Object,
    inner: Shape,
    outer: Shape,
    encoding: [u32; 3],
}

impl<'a> SuccessorKey<'a> {
    /// Prepare the two public matrix views for a compressed successor.
    pub fn prepare(
        setup: &'a Setup<'a>,
        live: usize,
        layout: &K16Layout,
        digit_bits: u32,
        input_digits: u32,
    ) -> Result<SuccessorKey<'a>, String> {
        let coefficients =
            u32::try_from(live).map_err(|_| "successor length exceeds Metal indices")?;
        let shape = (|| {
            if !(2..=8).contains(&digit_bits)
                || input_digits == 0
                || input_digits > 8
                || !matches!(layout.inner_dimension, 64 | 128)
            {
                return None;
            }
            let span = layout.inner_dimension.checked_mul(layout.inner_positions)?;
            if span == 0 {
                return None;
            }
            let outer = layout.shape_for_blocks(1, coefficients.div_ceil(span))?;
            let mut inner = outer;
            inner.db = outer.da;
            inner.rb = outer.ra;
            inner.width = outer.positions.checked_mul(input_digits)?;
            inner.slices = outer.blocks;
            let words = inner.width.checked_mul(inner.db)?;
            words
                .checked_mul(2)?
                .checked_mul(inner.slices.max(inner.rb))?;
            // The same two CRT primes must represent each signed 32-bit limb exactly.
            if u128::from(u32::MAX) * u128::from(1u32 << (digit_bits - 1)) * u128::from(words)
                > 2013265921u128 * 1811939329 / 2
            {
                return None;
            }
            Some((inner, outer))
        })()
        .ok_or("invalid successor commitment geometry")?;
        let (inner, outer) = shape;
        if outer.prefix() > setup.count {
            return Err("invalid successor public prefix".into());
        }
        let device = setup.owner;
        let a = device.prepare_matrix(setup, &inner, false)?;
        let b = device.prepare_matrix(setup, &outer, true)?;
        Ok(SuccessorKey {
            setup,
            a,
            b,
            inner,
            outer,
            encoding: [coefficients, digit_bits, input_digits],
        })
    }
}

impl Witness<'_> {
    pub fn commit(&self, key: &SuccessorKey<'_>) -> Result<CommittedWitness<'_>, String> {
        if !std::ptr::eq(self.setup, key.setup) || self.live != key.encoding[0] as usize {
            return Err("successor witness and commitment key disagree".into());
        }
        let commitment = self.setup.owner.root(
            &self.buffer,
            self.setup,
            key.outer.count(),
            Some((&key.b, &key.outer)),
            Some((&key.a, &key.inner, &key.encoding)),
        )?;
        Ok(CommittedWitness {
            source: self,
            commitment,
        })
    }
}

impl<'a> Folded<'a> {
    /// Assemble the compressed, quotient-lift successor for one committed group.
    pub fn witness(
        &self,
        quotient_bits: u32,
        quotient_digits: u32,
        successor_block: u32,
    ) -> Result<Witness<'a>, String> {
        if self.chunks != self.opening.shape.chunks || !successor_block.is_power_of_two() {
            return Err("successor witness and D/H chunk geometry disagree".into());
        }
        digit_parameters(quotient_bits, quotient_digits)
            .ok_or("invalid quotient digit parameters")?;
        let opening = self.opening;
        let group = opening.group;
        let (source, d) = (&group.shape, &opening.shape);
        let packed = u64::from(d.da);
        let ring = u64::from(source.da);
        let b_dim = u64::from(source.db);
        let d_dim = u64::from(d.db);
        let blocks = u64::from(source.blocks);
        let columns = u64::from(source.columns);
        let z_len = u64::from(source.positions) * ring * u64::from(self.depth);
        let a_count = ring * u64::from(source.ra);
        let b_count = u64::from(source.count());
        let d_count = u64::from(d.count());
        let alignment = packed.min(ring).min(b_dim).min(d_dim);
        let mut spans = Vec::new();
        let mut offset = 0u64;
        let mut add =
            |offset: &mut u64, kind, source, start, count, dim, bits, depth, local, stride| {
                let length = count * if kind == 2 { 128 } else { u64::from(depth) };
                let mut config = [0u32; 24];
                config[..8].copy_from_slice(&[
                    kind,
                    source,
                    u32::try_from(*offset).ok()?,
                    u32::try_from(start).ok()?,
                    u32::try_from(count).ok()?,
                    u32::try_from(dim).ok()?,
                    bits,
                    depth,
                ]);
                if kind == 1 {
                    config[8..22].copy_from_slice(&digit_parameters(bits, depth)?);
                }
                config[22] = u32::try_from(local).ok()?;
                config[23] = u32::try_from(stride).ok()?;
                spans.push(config);
                *offset += length;
                Some(())
            };
        let plan = (|| {
            for chunk in 0..u64::from(self.chunks) {
                let begin = chunk * blocks / u64::from(self.chunks);
                let end = (chunk + 1) * blocks / u64::from(self.chunks);
                add(&mut offset, 0, 0, chunk * z_len, z_len, 1, 0, 1, 0, 0)?;
                for (id, per_block, dimension, bits, depth) in [
                    (1, packed, d_dim, d.bits, d.depth),
                    (2, a_count, b_dim, source.bits, source.depth),
                ] {
                    let local = (end - begin) * per_block;
                    if local > 0 {
                        add(
                            &mut offset,
                            1,
                            id,
                            begin * per_block,
                            columns * local,
                            dimension,
                            bits,
                            depth,
                            local,
                            blocks * per_block,
                        )?;
                    }
                }
                if self.chunks > 1 {
                    offset =
                        offset.div_ceil(u64::from(successor_block)) * u64::from(successor_block);
                }
            }
            for (id, start, count, dim) in [
                (3, 0, packed, packed),
                (3, packed, a_count, ring),
                (4, 0, b_count, b_dim),
                (5, 0, d_count, d_dim),
            ] {
                add(
                    &mut offset,
                    1,
                    id,
                    start,
                    count,
                    dim,
                    quotient_bits,
                    quotient_digits,
                    0,
                    0,
                )?;
            }
            offset = offset.div_ceil(alignment) * alignment;
            for (layer, f_count, h_count, dim) in [(0, b_count, d_count, 32), (1, 32, 32, 16)] {
                offset = offset.div_ceil(dim) * dim;
                let id = 6 + 4 * layer;
                add(&mut offset, 2, id, 0, f_count, dim, 0, 1, 0, 0)?;
                add(&mut offset, 2, id + 2, 0, h_count, dim, 0, 1, 0, 0)?;
                add(
                    &mut offset,
                    1,
                    id + 1,
                    0,
                    dim,
                    dim,
                    quotient_bits,
                    quotient_digits,
                    0,
                    0,
                )?;
                add(
                    &mut offset,
                    1,
                    id + 3,
                    0,
                    dim,
                    dim,
                    quotient_bits,
                    quotient_digits,
                    0,
                    0,
                )?;
            }
            let live = usize::try_from(offset.div_ceil(alignment) * alignment).ok()?;
            let padded = live
                .checked_next_power_of_two()
                .filter(|&n| n <= (1usize << 31))?;
            Some((live, padded))
        })()
        .ok_or("successor witness exceeds device bounds")?;

        let (live, padded) = plan;
        let mut error = [0; ERROR_LEN];
        // Every source is a retained buffer from this opening and its source commitment.
        let buffer = unsafe {
            akita_metal_witness(
                group.source.owner.0 .0.as_ptr(),
                self.state.0.as_ptr(),
                group.commitment._state.0.as_ptr(),
                opening.state.0.as_ptr(),
                spans.as_ptr(),
                spans.len(),
                padded,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        let buffer = NonNull::new(buffer)
            .map(Object)
            .ok_or_else(|| message(&error))?;
        Ok(Witness {
            buffer,
            setup: group.setup,
            live,
            padded,
        })
    }
}

#[cfg(test)]
impl Witness<'_> {
    pub(crate) fn bytes(&self, metal: &super::Metal) -> Vec<i8> {
        let mut bytes = vec![0; self.padded];
        super::super::read_state(metal, &self.buffer, &mut bytes, &mut []);
        bytes
    }
}
