#[path = "range.rs"]
mod range;
pub use range::{CommittedWitness, Stage1, Stage1Schedule};

#[path = "witness.rs"]
mod witness;
pub use witness::{SuccessorKey, Witness};

#[path = "fold.rs"]
mod fold;
pub use fold::{FoldLayout, Folded, RootFold, RootSchedule, SparseFamily};

use super::{message, Bytes, Compressed, Metal, Object, Setup, ERROR_LEN};
use super::{suffixes, Records};
use crate::{Batch, Field, Opening, Request, MODULUS};
use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
};

extern "C" {
    fn akita_metal_opening(
        metal: *mut c_void,
        source: *mut c_void,
        weights: Bytes,
        shape: *const u32,
        evaluations: *mut u8,
        prefix: *mut c_void,
        key: *mut c_void,
        matrix: *const Shape,
        payload: *mut u8,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;

    fn akita_metal_prepare(
        metal: *mut c_void,
        prefix: *mut c_void,
        tables: *const Bytes,
        shape: *const Shape,
        quotient: bool,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
}

/// Matrix geometry supplied by the caller’s trusted commitment schedule.
pub struct K16Layout {
    pub inner_dimension: u32,
    pub inner_positions: u32,
    pub inner_rank: u32,
    pub outer_dimension: u32,
    pub outer_rank: u32,
    pub slices: u32,
    pub digit_bits: u32,
    pub digits: u32,
}

pub struct Selectors<'a> {
    owner: &'a Metal,
    buffer: Object,
    columns: u32,
    indices: u32,
}

pub struct CommittedK16<'a> {
    source: &'a Selectors<'a>,
    setup: &'a Setup<'a>,
    commitment: Compressed,
    shape: Shape,
}

pub struct PreparedOpening<'a> {
    group: &'a CommittedK16<'a>,
    state: Object,
    retained: u32,
    shape: Shape,
    payload: [u8; 256],
    evaluations: Vec<Field>,
    point: Vec<Field>,
    session: [u8; 32],
}

impl PreparedOpening<'_> {
    pub fn payload(&self) -> &[u8; 256] {
        &self.payload
    }

    pub fn evaluations(&self) -> &[Field] {
        &self.evaluations
    }

    pub fn session(&self) -> &[u8; 32] {
        &self.session
    }
}

impl<'a> CommittedK16<'a> {
    pub fn root(&self) -> &[u8; 256] {
        self.commitment.root()
    }

    pub fn batch<'b>(&'b self, context: [u8; 32], requests: &'b [Request<'b>]) -> Batch<'b> {
        Batch {
            context,
            commitment: self.root(),
            columns: self.source.columns as usize,
            variables: self.source.indices.next_power_of_two().ilog2() as usize + 4,
            requests,
        }
    }

    pub fn reduce(&self, context: [u8; 32], requests: &[Request<'_>]) -> Result<Records, String> {
        let batch = self.batch(context, requests);
        self.source
            .owner
            .reduce_device(&batch, &self.source.buffer, self.source.indices)
    }

    /// Prepare the D matrix for one group with a shared base-field opening point.
    pub fn opening_key(&self, layout: &OpeningLayout) -> Result<OpeningKey<'a>, String> {
        let shape = layout
            .shape(self.source.columns, self.shape.blocks, self.shape.da)
            .ok_or("invalid Akita opening matrix layout")?;
        if shape.prefix() > self.setup.count {
            return Err("invalid Akita opening public prefix".into());
        }
        let matrix = self.source.owner.prepare_matrix(self.setup, &shape, true)?;
        Ok(OpeningKey {
            setup: self.setup,
            matrix,
            shape,
        })
    }

    /// Form packed partials, check their scalar values and compress their D image.
    pub fn prepare_opening<'b>(
        &'b self,
        opening: Opening<'_>,
        key: &OpeningKey<'_>,
    ) -> Result<PreparedOpening<'b>, String> {
        let retained = key.shape.da;
        let n = self.source.indices.next_power_of_two().ilog2() as usize + 4;
        if opening.commitment != self.root()
            || opening.point.len() != n
            || opening.evaluations.len() != self.source.columns as usize
            || !std::ptr::eq(self.setup, key.setup)
            || key.shape.blocks != self.shape.blocks
            || key.shape.columns != self.source.columns
            || retained > self.shape.da
        {
            return Err("opening and committed K16 source disagree".into());
        }
        let ratio = self.shape.da / retained;
        let low_bits = ratio.ilog2() as usize;
        let ring_bits = self.shape.da.ilog2() as usize;
        let position_bits = self.shape.positions.ilog2() as usize;
        let geometry = ring_bits + position_bits;
        // The virtual table has zero high coordinates when it fits inside one block.
        let mut point = vec![Field::ZERO; geometry.saturating_sub(n)];
        point.extend_from_slice(opening.point);
        let (block, rest) = point.split_at(point.len() - geometry);
        let (position, inner) = rest.split_at(position_bits);
        let (inner, pack) = inner.split_at(ring_bits - low_bits);
        let weights = |point: &[Field]| {
            let mut tree = Vec::new();
            suffixes(point, &mut tree);
            tree.split_off(1 << point.len())
        };
        let pack: Vec<_> = weights(pack)
            .into_iter()
            .map(|value| Field::from_bytes(value).unwrap())
            .collect();
        let mut table = Vec::new();
        for q in weights(position) {
            let q = Field::from_bytes(q).unwrap();
            table.extend(pack.iter().map(|&a| (q * a).to_bytes()));
        }
        table.extend(weights(inner));
        table.extend(weights(block).into_iter().take(self.shape.blocks as usize));

        let shape = [
            self.source.columns,
            self.source.indices,
            self.shape.blocks,
            self.shape.da,
            self.shape.positions,
            retained,
        ];
        let mut evaluations = vec![[0u8; 16]; self.source.columns as usize];
        let mut error = [0; ERROR_LEN];
        let mut payload = [0; 256];
        // One submission retains the partials and opening commitment state on Metal.
        let state = unsafe {
            akita_metal_opening(
                self.source.owner.0 .0.as_ptr(),
                self.source.buffer.0.as_ptr(),
                Bytes::new(&table),
                shape.as_ptr(),
                evaluations.as_mut_ptr().cast(),
                self.setup.prefix.0.as_ptr(),
                key.matrix.0.as_ptr(),
                &key.shape,
                payload.as_mut_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        let state = NonNull::new(state)
            .map(Object)
            .ok_or_else(|| message(&error))?;
        let evaluations = evaluations
            .into_iter()
            .map(Field::from_bytes)
            .collect::<Option<Vec<_>>>()
            .ok_or("noncanonical K16 opening evaluation from Metal")?;
        if evaluations != opening.evaluations {
            return Err("K16 partials do not reproduce the opening claims".into());
        }
        Ok(PreparedOpening {
            group: self,
            state,
            retained,
            shape: key.shape,
            payload,
            evaluations,
            point: opening.point.to_vec(),
            session: opening.session,
        })
    }
}

pub struct OpeningLayout {
    pub chunks: u32,
    pub retained_dimension: u32,
    pub matrix_dimension: u32,
    pub matrix_rank: u32,
    pub digit_bits: u32,
    pub digits: u32,
}

impl OpeningLayout {
    fn shape(&self, columns: u32, blocks: u32, ring: u32) -> Option<Shape> {
        if self.retained_dimension > ring || !matches!(self.chunks, 1 | 2 | 4 | 8) {
            return None;
        }
        let mut shape = K16Layout {
            inner_dimension: self.retained_dimension,
            inner_positions: 1,
            inner_rank: 1,
            outer_dimension: self.matrix_dimension,
            outer_rank: self.matrix_rank,
            slices: 1,
            digit_bits: self.digit_bits,
            digits: self.digits,
        }
        .shape_for_blocks(columns, blocks)?;
        shape.chunks = self.chunks;
        Some(shape)
    }
}

pub struct OpeningKey<'a> {
    setup: &'a Setup<'a>,
    matrix: Object,
    shape: Shape,
}

pub struct K16Key<'a> {
    setup: &'a Setup<'a>,
    device: Object,
    shape: Shape,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(super) struct Shape {
    columns: u32,
    indices: u32,
    blocks: u32,
    da: u32,
    positions: u32,
    ra: u32,
    db: u32,
    rb: u32,
    slices: u32,
    bits: u32,
    depth: u32,
    width: u32,
    block_width: u32,
    decomposition: [u32; 14],
    cyclic: u32,
    chunks: u32,
}

impl Metal {
    /// Upload one selector per consecutive 16 coefficients. A 255 is an empty chunk.
    pub fn selectors(
        &self,
        columns: u32,
        indices: u32,
        data: &[u8],
    ) -> Result<Selectors<'_>, String> {
        if indices == 0
            || indices > u32::MAX / 16
            || columns == 0
            || columns.checked_mul(indices).map(|n| n as usize) != Some(data.len())
            || data.iter().any(|&i| i >= 16 && i != 255)
        {
            return Err("invalid Akita K16 selectors".into());
        }
        Ok(Selectors {
            owner: self,
            buffer: self.upload_bytes(Bytes::new(data))?,
            columns,
            indices,
        })
    }

    /// Prepare a public matrix transform for the selected commitment geometry.
    pub fn prepare_k16<'a>(
        &'a self,
        setup: &'a Setup<'a>,
        layout: &K16Layout,
        columns: u32,
        indices: u32,
    ) -> Result<K16Key<'a>, String> {
        let shape = layout
            .shape(columns, indices)
            .ok_or("invalid Akita K16 layout")?;
        if shape.prefix() > setup.count {
            return Err("invalid Akita commitment public prefix".into());
        }
        let device = self.prepare_matrix(setup, &shape, true)?;
        Ok(K16Key {
            setup,
            device,
            shape,
        })
    }

    fn prepare_matrix(
        &self,
        setup: &Setup<'_>,
        shape: &Shape,
        quotient: bool,
    ) -> Result<Object, String> {
        let count = shape.width as usize * shape.rb as usize * shape.db as usize;
        if !std::ptr::eq(self, setup.owner) || count > setup.count {
            return Err("invalid Akita matrix public prefix".into());
        }
        let table = tables(shape.db);
        let mut error = [0; ERROR_LEN];
        // The bridge uploads the table synchronously and retains the prepared key.
        let device = unsafe {
            akita_metal_prepare(
                self.0 .0.as_ptr(),
                setup.prefix.0.as_ptr(),
                &Bytes::new(&table),
                shape,
                quotient,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        NonNull::new(device)
            .map(Object)
            .ok_or_else(|| message(&error))
    }

    pub fn commit_k16<'a>(
        &self,
        source: &'a Selectors<'a>,
        key: &K16Key<'a>,
    ) -> Result<CommittedK16<'a>, String> {
        if !std::ptr::eq(self, source.owner)
            || !std::ptr::eq(self, key.setup.owner)
            || source.columns != key.shape.columns
            || source.indices != key.shape.indices
        {
            return Err("Akita K16 source and key disagree".into());
        }
        let commitment = self.root(
            &source.buffer,
            key.setup,
            key.shape.count(),
            Some((&key.device, &key.shape)),
            None,
        )?;
        Ok(CommittedK16 {
            source,
            setup: key.setup,
            commitment,
            shape: key.shape,
        })
    }
}

impl K16Layout {
    /// Required prefix capacity for these matrix views and both compression maps.
    pub fn setup_coefficients(&self, columns: u32, indices: u32) -> Option<usize> {
        self.shape(columns, indices).map(|shape| shape.prefix())
    }

    /// Required shared prefix capacity for the source and its compressed opening.
    pub fn opening_setup_coefficients(
        &self,
        columns: u32,
        indices: u32,
        opening: &OpeningLayout,
    ) -> Option<usize> {
        let source = self.shape(columns, indices)?;
        let target = opening.shape(columns, source.blocks, source.da)?;
        Some(source.prefix().max(target.prefix()))
    }

    fn shape(&self, columns: u32, indices: u32) -> Option<Shape> {
        let block_len = (self.inner_dimension / 16).checked_mul(self.inner_positions)?;
        if indices == 0 || indices > u32::MAX / 16 || block_len == 0 {
            return None;
        }
        let mut shape = self.shape_for_blocks(columns, indices.div_ceil(block_len))?;
        shape.indices = indices;
        Some(shape)
    }

    fn shape_for_blocks(&self, columns: u32, blocks: u32) -> Option<Shape> {
        let Self {
            inner_dimension: da,
            inner_positions: positions,
            inner_rank: ra,
            outer_dimension: db,
            outer_rank: rb,
            slices,
            digit_bits: bits,
            digits: depth,
        } = *self;
        let digit_width = bits.checked_mul(depth)?;
        let count = db.checked_mul(rb)?.checked_mul(slices)?;
        if !(64..=1024).contains(&da)
            || !da.is_power_of_two()
            || !matches!(db, 64 | 128)
            || da < db
            || !matches!(slices, 1 | 2 | 4 | 8)
            || count == 0
            || count > 512
            || !positions.is_power_of_two()
            || ra == 0
            || !(2..=8).contains(&bits)
            || !(128..=128 + bits).contains(&digit_width)
            || columns == 0
            || slices > blocks
        {
            return None;
        }
        let block_width = (da / db).checked_mul(ra)?.checked_mul(depth)?;
        let width = blocks
            .div_ceil(slices)
            .checked_mul(block_width)?
            .checked_mul(columns)?;
        let outer_coefficients = db.checked_mul(width)?;
        // The two primes must recover every signed convolution limb without aliasing.
        if (u32::MAX as u128) * u128::from(1u32 << (bits - 1)) * u128::from(outer_coefficients)
            > (2013265921u128 * 1811939329) / 2
        {
            return None;
        }
        da.checked_mul(positions)?.checked_mul(ra)?;
        // Index bounds for each of the two-prime work buffers and padded slices.
        outer_coefficients
            .checked_mul(2)?
            .checked_mul(rb.max(slices))?;
        let decomposition = digit_parameters(bits, depth)?;
        Some(Shape {
            columns,
            indices: 0,
            blocks,
            da,
            positions,
            ra,
            db,
            rb,
            slices,
            bits,
            depth,
            width,
            block_width,
            decomposition,
            cyclic: 0,
            chunks: 1,
        })
    }
}

impl Shape {
    fn count(&self) -> u32 {
        self.db * self.rb * self.slices
    }

    fn prefix(&self) -> usize {
        (self.da * self.positions * self.ra)
            .max(self.db * self.width * self.rb)
            .max(128 * self.count()) as usize
    }
}

fn digit_parameters(bits: u32, depth: u32) -> Option<[u32; 14]> {
    let digit_width = bits.checked_mul(depth)?;
    if !(2..=8).contains(&bits) || !(128..=128 + bits).contains(&digit_width) {
        return None;
    }
    let base = 1u128 << bits;
    let threshold = if digit_width == 128 {
        (MODULUS / 2).min((base / 2 - 1) * (u128::MAX / (base - 1)))
    } else {
        MODULUS / 2
    };
    let mut bias = [0u32; 5];
    for k in 0..depth {
        let bit = ((k + 1) * bits - 1) as usize;
        bias[bit / 32] |= 1 << (bit % 32);
    }
    let bias_low = (0..4)
        .rev()
        .fold(0u128, |x, i| (x << 32) | u128::from(bias[i]));
    let (negative, borrow) = bias_low.overflowing_sub(MODULUS);
    let negative = std::array::from_fn::<_, 5, _>(|i| {
        if i == 4 {
            bias[i].wrapping_sub(u32::from(borrow))
        } else {
            (negative >> (32 * i)) as u32
        }
    });
    let mut result = [0u32; 14];
    for (i, word) in result[..4].iter_mut().enumerate() {
        *word = (threshold >> (32 * i)) as u32;
    }
    result[4..9].copy_from_slice(&bias);
    result[9..14].copy_from_slice(&negative);
    Some(result)
}

fn tables(d: u32) -> Vec<u32> {
    let mut tables = Vec::with_capacity((8 + 4 * d) as usize);
    for (q, generator, negative_inverse, r2) in [
        (2013265921u64, 31u64, 0x77ffffffu32, 1172168163u32),
        (1811939329, 13, 0x6bffffff, 959408210),
    ] {
        let pow = |mut base: u64, mut n: u64| {
            let mut result = 1;
            while n > 0 {
                if n & 1 == 1 {
                    result = result * base % q;
                }
                base = base * base % q;
                n >>= 1;
            }
            result
        };
        tables.extend([
            q as u32,
            negative_inverse,
            r2,
            pow(u64::from(d), q - 2) as u32,
        ]);
        let psi = pow(generator, (q - 1) / u64::from(2 * d));
        let mut power = (1u64 << 32) % q;
        for _ in 0..2 * d {
            tables.push(power as u32);
            power = power * psi % q;
        }
    }
    tables
}
