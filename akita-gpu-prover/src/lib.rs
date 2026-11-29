//! GPU-owned arithmetic for an Akita prover, over its original 128-bit field.
//!
//! No model-proving implementation is imported. Public setup data and small
//! protocol messages may live on the host; witness arrays stay in Metal buffers.
//! These kernels are not, by themselves, a complete Akita PCS implementation.

use std::{fmt, ops::Range, rc::Rc};

use bytemuck::{NoUninit, Pod, Zeroable};
use jolt_field::{One, Ring, Zero};
use jolt_metal::{
    runtime::{Batch, Binding, Device, DeviceBuffer, Grid, LibrarySpec, ShaderLibrary},
    shaders::FIELD_HEADERS,
    MetalError,
};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};

pub type F = jolt_field::solinas::Prime128OffsetA7F7;
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub enum Error {
    Metal(MetalError),
    Shape(&'static str),
    Arithmetic(&'static str),
    Sumcheck(SumcheckError<F>),
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}
impl From<MetalError> for Error {
    fn from(e: MetalError) -> Self {
        Self::Metal(e)
    }
}
impl From<SumcheckError<F>> for Error {
    fn from(e: SumcheckError<F>) -> Self {
        Self::Sumcheck(e)
    }
}

const THREADS: usize = 128;
const COLUMNS: usize = 8;
const PRIMES: [u32; 6] = [
    1073707009, 1073698817, 1073692673, 1073682433, 1073668097, 1073655809,
];
const KERNELS: &[&str] = &[
    "round_sum",
    "reduce",
    "bind_columns",
    "end_values",
    "gram",
    "decompose",
    "recompose",
    "ntt",
    "ntt_dot",
    "crt",
    "linear_map",
    "digit_norm",
    "public_values",
    "response_norm",
    "response_norm_reduce",
    "copy_digits",
];

/// An input representation. `base_round` is the number of already bound bits.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Meta {
    kind: u32,
    len: u32,
    base_round: u32,
    reserved: u32,
}

/// A private GPU column. Cloning shares immutable storage, never host arrays.
#[derive(Clone)]
pub struct Column {
    words: Rc<DeviceBuffer<u32>>,
    meta: Meta,
    device: Rc<Identity>,
}
struct Identity;
/// One scheduled interval in a recursive digit witness. Unfilled intervals are zero.
pub struct DigitPart<'a> {
    pub source: &'a Column,
    pub range: Range<usize>,
    pub destination: usize,
}
impl Column {
    pub fn len(&self) -> usize {
        self.meta.len as usize
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn allocated_bytes(&self) -> usize {
        self.words.len() * 4
    }
}

/// A product of at most five columns, with a public coefficient.
#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
pub struct Term {
    coefficient: F,
    factors: [u32; 5],
    degree: u32,
    reserved: [u32; 2],
}
impl Term {
    pub fn new(coefficient: F, factors: &[usize]) -> Result<Self> {
        if factors.len() > 5 || factors.iter().any(|&i| i >= COLUMNS) {
            return Err(Error::Shape(
                "a term supports at most five factors and eight columns",
            ));
        }
        let mut ids = [0; 5];
        for (dst, &src) in ids.iter_mut().zip(factors) {
            *dst = src as u32;
        }
        Ok(Self {
            coefficient,
            factors: ids,
            degree: factors.len() as u32,
            reserved: [0; 2],
        })
    }
    pub fn evaluate(&self, values: &[F]) -> Result<F> {
        let mut value = self.coefficient;
        for &i in &self.factors[..self.degree as usize] {
            value *= *values
                .get(i as usize)
                .ok_or(Error::Shape("missing terminal column"))?;
        }
        Ok(value)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    len: u32,
    round: u32,
    columns: u32,
    terms: u32,
    degree: u32,
    extra: [u32; 3],
}
#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
struct Scales {
    a: F,
    b: F,
}

/// One Metal device, with pipelines compiled once and no CPU proving fallback.
pub struct Gpu {
    device: Device,
    library: ShaderLibrary,
    identity: Rc<Identity>,
}
impl Gpu {
    pub fn new() -> Result<Self> {
        let device = Device::system_default()?;
        let mut spec = LibrarySpec::new();
        for (name, text) in FIELD_HEADERS {
            spec = spec.source(name, text);
        }
        spec = spec.source("akita-gpu-prover.metal", include_str!("prover.metal"));
        for name in KERNELS {
            spec = spec.kernel(name);
        }
        let library = ShaderLibrary::compile(&device, &spec)?;
        Ok(Self {
            device,
            library,
            identity: Rc::new(Identity),
        })
    }
    pub fn name(&self) -> &str {
        self.device.name()
    }

    fn same(&self, column: &Column) -> Result<()> {
        if Rc::ptr_eq(&self.identity, &column.device) {
            Ok(())
        } else {
            Err(Error::Shape(
                "column belongs to another GPU execution context",
            ))
        }
    }
    fn size(n: usize) -> Result<u32> {
        if n == 0 || n > (1 << 30) {
            return Err(Error::Shape("invalid GPU domain length"));
        }
        Ok(n as u32)
    }
    fn column(
        &self,
        words: DeviceBuffer<u32>,
        kind: u32,
        len: usize,
        round: usize,
    ) -> Result<Column> {
        Ok(Column {
            words: Rc::new(words),
            device: self.identity.clone(),
            meta: Meta {
                kind,
                len: Self::size(len)?,
                base_round: round as u32,
                reserved: 0,
            },
        })
    }
    fn dispatch(
        &self,
        name: &str,
        bindings: &[Binding<'_>],
        threads: usize,
        group: usize,
    ) -> Result<()> {
        let mut batch = Batch::new(&self.device)?;
        // Each private call below validates lengths, offsets and ownership. Kernels
        // write disjoint outputs, except explicitly atomic failure flags.
        unsafe {
            batch.dispatch_unchecked(
                self.library.pipeline(name)?,
                bindings,
                Grid::linear(threads, group),
            )?;
        }
        batch.commit_and_wait()?;
        Ok(())
    }
    pub fn fields(&self, values: &[F]) -> Result<Column> {
        Self::size(values.len())?;
        let words: &[u32] = bytemuck::cast_slice(values);
        self.column(
            DeviceBuffer::from_slice(&self.device, words)?,
            0,
            values.len(),
            0,
        )
    }
    pub fn digits(&self, values: &[i8]) -> Result<Column> {
        Self::size(values.len())?;
        let mut words = vec![0u32; values.len().div_ceil(4)];
        for (i, &v) in values.iter().enumerate() {
            words[i / 4] |= u32::from(v as u8) << (8 * (i % 4));
        }
        self.column(
            DeviceBuffer::from_slice(&self.device, &words)?,
            1,
            values.len(),
            0,
        )
    }
    /// Virtual range image d(d+1), sharing the packed digit source. Its terminal
    /// claim still needs the Stage-2 binding to d; it is not a commitment.
    pub fn range_image(&self, digits: &Column) -> Result<Column> {
        self.same(digits)?;
        if digits.meta.kind != 1 || digits.meta.base_round != 0 {
            return Err(Error::Shape("range image requires unbound packed digits"));
        }
        let mut image = digits.clone();
        image.meta.kind = 4;
        Ok(image)
    }
    /// A K=16 one-hot table, address variable first. 16 denotes an all-zero row.
    pub fn one_hot(&self, addresses: &[u8]) -> Result<Column> {
        let len = addresses
            .len()
            .checked_mul(16)
            .ok_or(Error::Shape("one-hot size overflow"))?;
        Self::size(len)?;
        if addresses.iter().any(|&a| a > 16) {
            return Err(Error::Shape("invalid K=16 address"));
        }
        let mut words = vec![0u32; addresses.len().div_ceil(4)];
        for (i, &a) in addresses.iter().enumerate() {
            words[i / 4] |= u32::from(a) << (8 * (i % 4));
        }
        self.column(DeviceBuffer::from_slice(&self.device, &words)?, 2, len, 0)
    }
    /// Factored equality weights, without allocating 2^point.len() field elements.
    pub fn equality(&self, point: &[F]) -> Result<Column> {
        if point.len() > 30 {
            return Err(Error::Shape("equality point too long"));
        }
        let words: &[u32] = bytemuck::cast_slice(point);
        let data = if words.is_empty() { &[0u32][..] } else { words };
        self.column(
            DeviceBuffer::from_slice(&self.device, data)?,
            3,
            1usize << point.len(),
            0,
        )
    }
    fn input_bindings<'a>(&self, columns: &'a [Column]) -> Vec<Binding<'a>> {
        (0..COLUMNS)
            .map(|i| Binding::buffer(columns.get(i).unwrap_or(&columns[0]).words.as_ref()))
            .collect()
    }
    fn metadata(&self, columns: &[Column]) -> Result<DeviceBuffer<Meta>> {
        let mut meta = [Meta::zeroed(); COLUMNS];
        for (dst, c) in meta.iter_mut().zip(columns) {
            self.same(c)?;
            *dst = c.meta;
        }
        Ok(DeviceBuffer::from_slice(&self.device, &meta)?)
    }
    fn point(&self, point: &[F]) -> Result<DeviceBuffer<F>> {
        let zero = [F::zero()];
        Ok(DeviceBuffer::from_slice(
            &self.device,
            if point.is_empty() { &zero } else { point },
        )?)
    }
    fn reduce(&self, input: &DeviceBuffer<F>, rows: usize, components: usize) -> Result<Vec<F>> {
        let mut output = DeviceBuffer::<F>::zeroed(&self.device, components)?;
        let p = [rows as u32, components as u32];
        self.dispatch(
            "reduce",
            &[
                Binding::buffer(input),
                Binding::buffer(&output),
                Binding::value(&p),
            ],
            components * THREADS,
            THREADS,
        )?;
        Ok(output.read()?.to_vec())
    }
    fn fold_column(&self, column: &Column, point: &[F]) -> Result<Column> {
        self.same(column)?;
        let base = column.meta.base_round as usize;
        let extra = point
            .len()
            .checked_sub(base)
            .ok_or(Error::Shape("fold goes backwards"))?;
        if extra > 4 || column.len() >> extra == 0 {
            return Err(Error::Shape("invalid deferred fold"));
        }
        let len = column.len() >> extra;
        let output = DeviceBuffer::<u32>::zeroed(&self.device, len * 4)?;
        let challenges = self.point(point)?;
        let p = [len as u32, point.len() as u32];
        self.dispatch(
            "bind_columns",
            &[
                Binding::buffer(column.words.as_ref()),
                Binding::buffer(&output),
                Binding::value(&column.meta),
                Binding::buffer(&challenges),
                Binding::value(&p),
            ],
            len,
            THREADS,
        )?;
        self.column(output, 0, len, point.len())
    }
    /// Reads only one final evaluation per column. This is not a PCS opening.
    pub fn evaluations(&self, columns: &[Column], point: &[F]) -> Result<Vec<F>> {
        if columns.is_empty() || columns.len() > COLUMNS {
            return Err(Error::Shape("invalid column count"));
        }
        for c in columns {
            let extra = point
                .len()
                .checked_sub(c.meta.base_round as usize)
                .ok_or(Error::Shape("fold goes backwards"))?;
            if (c.meta.kind != 3 && extra > 4) || c.len() != 1usize << extra {
                return Err(Error::Shape("columns not reduced to terminal size"));
            }
        }
        let meta = self.metadata(columns)?;
        let challenges = self.point(point)?;
        let mut output = DeviceBuffer::<F>::zeroed(&self.device, columns.len())?;
        let p = [columns.len() as u32, point.len() as u32];
        let mut bindings = self.input_bindings(columns);
        bindings.extend([
            Binding::buffer(&meta),
            Binding::buffer(&challenges),
            Binding::buffer(&output),
            Binding::value(&p),
        ]);
        self.dispatch("end_values", &bindings, columns.len(), THREADS)?;
        Ok(output.read()?.to_vec())
    }

    /// Balanced base-2^bits digits, value-major. Fails if the requested depth loses a carry.
    pub fn decompose(&self, values: &Column, bits: u32, depth: usize) -> Result<Column> {
        self.same(values)?;
        if values.meta.kind != 0 || !(2..=8).contains(&bits) || depth == 0 || depth > 129 {
            return Err(Error::Shape("invalid balanced decomposition"));
        }
        let len = values
            .len()
            .checked_mul(depth)
            .ok_or(Error::Shape("digit size overflow"))?;
        Self::size(len)?;
        let output = DeviceBuffer::<u32>::zeroed(&self.device, len.div_ceil(4))?;
        let mut failure = DeviceBuffer::<u32>::zeroed(&self.device, 1)?;
        let p = [values.len() as u32, bits, depth as u32, len as u32];
        self.dispatch(
            "decompose",
            &[
                Binding::buffer(values.words.as_ref()),
                Binding::buffer(&output),
                Binding::buffer(&failure),
                Binding::value(&p),
            ],
            len.div_ceil(4),
            THREADS,
        )?;
        if failure.read()?[0] != 0 {
            return Err(Error::Arithmetic("balanced decomposition exceeds depth"));
        }
        self.column(output, 1, len, 0)
    }
    pub fn recompose(&self, digits: &Column, bits: u32, depth: usize) -> Result<Column> {
        self.same(digits)?;
        if digits.meta.kind != 1
            || !(2..=8).contains(&bits)
            || depth == 0
            || !digits.len().is_multiple_of(depth)
        {
            return Err(Error::Shape("invalid digit recomposition"));
        }
        let n = digits.len() / depth;
        let output = DeviceBuffer::<u32>::zeroed(&self.device, n * 4)?;
        let p = [n as u32, bits, depth as u32, 0];
        self.dispatch(
            "recompose",
            &[
                Binding::buffer(digits.words.as_ref()),
                Binding::buffer(&output),
                Binding::value(&p),
            ],
            n,
            THREADS,
        )?;
        self.column(output, 0, n, 0)
    }
    /// Exact squared norm of i8 digits; the admitted length makes the integer sum <= 2^44.
    pub fn digit_norm(&self, digits: &Column) -> Result<F> {
        self.same(digits)?;
        if digits.meta.kind != 1 {
            return Err(Error::Shape("norm requires packed signed digits"));
        }
        let blocks = digits.len().div_ceil(THREADS);
        let partials = DeviceBuffer::<F>::zeroed(&self.device, blocks)?;
        let n = digits.len() as u32;
        self.dispatch(
            "digit_norm",
            &[
                Binding::buffer(digits.words.as_ref()),
                Binding::buffer(&partials),
                Binding::value(&n),
            ],
            blocks * THREADS,
            THREADS,
        )?;
        Ok(self.reduce(&partials, blocks, 1)?[0])
    }
    /// Explicitly export public values, such as the short inner commitment.
    /// Private Sumcheck paths do not call this method.
    pub fn public_values(&self, values: &Column) -> Result<Vec<F>> {
        self.same(values)?;
        if values.meta.base_round != 0 {
            return Err(Error::Shape("cannot export a partially bound column"));
        }
        let mut output = DeviceBuffer::<F>::zeroed(&self.device, values.len())?;
        let n = values.len() as u32;
        self.dispatch(
            "public_values",
            &[
                Binding::buffer(values.words.as_ref()),
                Binding::buffer(&output),
                Binding::value(&values.meta),
                Binding::value(&n),
            ],
            values.len(),
            THREADS,
        )?;
        Ok(output.read()?.to_vec())
    }

    /// Exact integer L2 norm of centered field representatives. Rejects a norm
    /// exceeding u128 rather than reducing it modulo F. No response is read back.
    pub fn response_norm(&self, values: &Column) -> Result<u128> {
        self.same(values)?;
        if values.meta.kind != 0 || values.meta.base_round != 0 {
            return Err(Error::Shape("response norm requires unbound field values"));
        }
        let blocks = values.len().div_ceil(THREADS);
        let partials = DeviceBuffer::<[u64; 2]>::zeroed(&self.device, blocks)?;
        let mut output = DeviceBuffer::<[u64; 2]>::zeroed(&self.device, 1)?;
        let mut failure = DeviceBuffer::<u32>::zeroed(&self.device, 1)?;
        let count = values.len() as u32;
        let rows = blocks as u32;
        let mut batch = Batch::new(&self.device)?;
        // A thread owns each partial. Both reduction levels detect 128-bit
        // overflow; a coefficient wider than u64 cannot have a u128 square.
        unsafe {
            batch.dispatch_unchecked(
                self.library.pipeline("response_norm")?,
                &[
                    Binding::buffer(values.words.as_ref()),
                    Binding::buffer(&partials),
                    Binding::buffer(&failure),
                    Binding::value(&count),
                ],
                Grid::linear(blocks * THREADS, THREADS),
            )?;
            batch.dispatch_unchecked(
                self.library.pipeline("response_norm_reduce")?,
                &[
                    Binding::buffer(&partials),
                    Binding::buffer(&output),
                    Binding::buffer(&failure),
                    Binding::value(&rows),
                ],
                Grid::linear(THREADS, THREADS),
            )?;
        }
        batch.commit_and_wait()?;
        if failure.read()?[0] != 0 {
            return Err(Error::Arithmetic("integer response norm exceeds u128"));
        }
        let [lo, hi] = output.read()?[0];
        Ok(u128::from(lo) | u128::from(hi) << 64)
    }

    /// Assemble response/opening/commitment digit intervals on the device.
    /// This copies according to a caller-provided public layout; native Akita
    /// integration must supply and authenticate the actual scheduled layout.
    pub fn assemble_digits(&self, len: usize, parts: &[DigitPart<'_>]) -> Result<Column> {
        Self::size(len)?;
        let mut previous_end = 0;
        let mut parameters = Vec::with_capacity(parts.len());
        for part in parts {
            self.same(part.source)?;
            let count = part
                .range
                .end
                .checked_sub(part.range.start)
                .ok_or(Error::Shape("reversed digit interval"))?;
            let end = part
                .destination
                .checked_add(count)
                .ok_or(Error::Shape("digit destination overflow"))?;
            if count == 0
                || part.source.meta.kind != 1
                || part.source.meta.base_round != 0
                || part.range.end > part.source.len()
                || part.destination < previous_end
                || end > len
            {
                return Err(Error::Shape("invalid or overlapping digit intervals"));
            }
            previous_end = end;
            parameters.push([
                part.range.start as u32,
                part.destination as u32,
                count as u32,
                (part.destination / 4) as u32,
            ]);
        }
        let output = DeviceBuffer::<u32>::zeroed(&self.device, len.div_ceil(4))?;
        if parts.is_empty() {
            return self.column(output, 1, len, 0);
        }
        let mut batch = Batch::new(&self.device)?;
        for (part, p) in parts.iter().zip(&parameters) {
            let words = ((part.destination % 4) + (part.range.end - part.range.start)).div_ceil(4);
            // Each dispatch writes distinct packed words. Dispatch order preserves
            // bytes shared by adjacent unaligned intervals in different parts.
            unsafe {
                batch.dispatch_unchecked(
                    self.library.pipeline("copy_digits")?,
                    &[
                        Binding::buffer(part.source.words.as_ref()),
                        Binding::buffer(&output),
                        Binding::value(p),
                    ],
                    Grid::linear(words, THREADS),
                )?;
            }
        }
        batch.commit_and_wait()?;
        self.column(output, 1, len, 0)
    }
}

/// GPU Sumcheck for a public sum of products. Source order binds low index bits first.
/// Its terminal values must be checked against a PCS or a public polynomial.
pub struct Sumcheck<'a> {
    gpu: &'a Gpu,
    columns: Vec<Column>,
    terms: Vec<Term>,
    term_buffer: DeviceBuffer<Term>,
    original_len: usize,
    degree: usize,
    point: Vec<F>,
    pending: bool,
    gram: Option<(Vec<F>, usize)>,
}
impl<'a> Sumcheck<'a> {
    pub fn new(gpu: &'a Gpu, columns: Vec<Column>, terms: Vec<Term>) -> Result<Self> {
        let len = columns
            .first()
            .ok_or(Error::Shape("missing columns"))?
            .len();
        if columns.len() > COLUMNS
            || !len.is_power_of_two()
            || len < 2
            || terms.is_empty()
            || terms.len() > 64
        {
            return Err(Error::Shape("invalid Sumcheck shape"));
        }
        for c in &columns {
            gpu.same(c)?;
            if c.len() != len || c.meta.base_round != 0 {
                return Err(Error::Shape("Sumcheck input shape mismatch"));
            }
        }
        if terms.iter().any(|t| {
            t.factors[..t.degree as usize]
                .iter()
                .any(|&i| i as usize >= columns.len())
        }) {
            return Err(Error::Shape("invalid product factor"));
        }
        let degree = terms
            .iter()
            .map(|t| t.degree as usize)
            .max()
            .unwrap()
            .max(1);
        let term_buffer = DeviceBuffer::from_slice(&gpu.device, &terms)?;
        Ok(Self {
            gpu,
            columns,
            terms,
            term_buffer,
            original_len: len,
            degree,
            point: vec![],
            pending: false,
            gram: None,
        })
    }
    pub fn degree(&self) -> usize {
        self.degree
    }
    pub fn columns(&self) -> &[Column] {
        &self.columns
    }
    pub fn point(&self) -> &[F] {
        &self.point
    }
    /// Build the exact cross-inner-product matrix for up to three low variables.
    /// This changes arithmetic only, not the verifier or challenge order.
    pub fn prepare_gram(&mut self, variables: usize) -> Result<()> {
        if self.pending
            || self.gram.is_some()
            || !(1..=3).contains(&variables)
            || self.terms.iter().any(|t| t.degree != 2)
            || variables > self.num_rounds() - self.point.len()
        {
            return Err(Error::Shape(
                "Gram folding requires a fresh quadratic block",
            ));
        }
        let width = 1usize << variables;
        let high_len = self.original_len >> (self.point.len() + variables);
        let blocks = high_len.div_ceil(THREADS);
        let partials = DeviceBuffer::<F>::zeroed(&self.gpu.device, blocks * width * width)?;
        let meta = self.gpu.metadata(&self.columns)?;
        let point = self.gpu.point(&self.point)?;
        let p = Params {
            len: high_len as u32,
            round: self.point.len() as u32,
            columns: self.columns.len() as u32,
            terms: self.terms.len() as u32,
            degree: variables as u32,
            extra: [blocks as u32, 0, 0],
        };
        let mut bindings = self.gpu.input_bindings(&self.columns);
        bindings.extend([
            Binding::buffer(&meta),
            Binding::buffer(&self.term_buffer),
            Binding::buffer(&point),
            Binding::buffer(&partials),
            Binding::value(&p),
        ]);
        self.gpu
            .dispatch("gram", &bindings, blocks * width * width * THREADS, THREADS)?;
        self.gram = Some((self.gpu.reduce(&partials, blocks, width * width)?, width));
        Ok(())
    }
    fn bind(&mut self, challenge: F) -> Result<()> {
        if !self.pending {
            return Err(Error::Shape("no pending Sumcheck round"));
        }
        self.point.push(challenge);
        if let Some((matrix, width)) = self.gram.take() {
            let next = width / 2;
            if next > 1 {
                let a = F::one() - challenge;
                let mut folded = vec![F::zero(); next * next];
                for i in 0..next {
                    for j in 0..next {
                        folded[i * next + j] = a * a * matrix[2 * i * width + 2 * j]
                            + a * challenge
                                * (matrix[2 * i * width + 2 * j + 1]
                                    + matrix[(2 * i + 1) * width + 2 * j])
                            + challenge * challenge * matrix[(2 * i + 1) * width + 2 * j + 1];
                    }
                }
                self.gram = Some((folded, next));
            }
        }
        let finished = self.point.len() == self.num_rounds_value();
        if self.gram.is_none() {
            for c in &mut self.columns {
                let extra = self.point.len() - c.meta.base_round as usize;
                let compact = matches!(c.meta.kind, 1 | 2 | 4);
                if c.meta.kind != 3 && (!compact || extra >= 4 || finished) {
                    *c = self.gpu.fold_column(c, &self.point)?;
                }
            }
        }
        self.pending = false;
        Ok(())
    }
    fn num_rounds_value(&self) -> usize {
        self.original_len.ilog2() as usize
    }
    pub fn terminal_values(&self) -> Result<Vec<F>> {
        if self.pending || self.point.len() != self.num_rounds_value() {
            return Err(Error::Shape("Sumcheck not finished"));
        }
        self.gpu.evaluations(&self.columns, &self.point)
    }
    pub fn terminal_expression(&self) -> Result<F> {
        let values = self.terminal_values()?;
        self.terms
            .iter()
            .try_fold(F::zero(), |sum, t| Ok(sum + t.evaluate(&values)?))
    }
}
impl ProveRounds<F, Error> for Sumcheck<'_> {
    fn num_rounds(&self) -> usize {
        self.num_rounds_value()
    }
    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>> {
        if let Some(r) = bind {
            self.bind(r)?;
        }
        if self.pending || round != self.point.len() || round >= self.num_rounds_value() {
            return Err(Error::Shape("out-of-order Sumcheck round"));
        }
        let coefficients = if let Some((g, n)) = &self.gram {
            let mut q = vec![F::zero(); 3];
            for i in 0..n / 2 {
                let a = g[(2 * i) * n + 2 * i];
                let b = g[(2 * i) * n + 2 * i + 1] + g[(2 * i + 1) * n + 2 * i];
                let c = g[(2 * i + 1) * n + 2 * i + 1];
                q[0] += a;
                q[1] += b - a - a;
                q[2] += a - b + c;
            }
            q
        } else {
            let len = self.original_len >> (round + 1);
            let blocks = len.div_ceil(THREADS);
            let partials = DeviceBuffer::<F>::zeroed(&self.gpu.device, blocks * (self.degree + 1))?;
            let meta = self.gpu.metadata(&self.columns)?;
            let point = self.gpu.point(&self.point)?;
            let p = Params {
                len: len as u32,
                round: round as u32,
                columns: self.columns.len() as u32,
                terms: self.terms.len() as u32,
                degree: self.degree as u32,
                extra: [0; 3],
            };
            let mut bindings = self.gpu.input_bindings(&self.columns);
            bindings.extend([
                Binding::buffer(&meta),
                Binding::buffer(&self.term_buffer),
                Binding::buffer(&point),
                Binding::buffer(&partials),
                Binding::value(&p),
            ]);
            self.gpu
                .dispatch("round_sum", &bindings, blocks * THREADS, THREADS)?;
            self.gpu.reduce(&partials, blocks, self.degree + 1)?
        };
        let sum = coefficients.iter().copied().sum::<F>() + coefficients[0];
        if sum != previous_claim {
            return Err(Error::Arithmetic("Sumcheck input claim does not hold"));
        }
        self.pending = true;
        Ok(UnivariatePoly::new(coefficients))
    }
    fn finish_rounds(&mut self, bind: F) -> Result<()> {
        self.bind(bind)?;
        if self.point.len() != self.num_rounds_value() {
            return Err(Error::Shape("Sumcheck finished early"));
        }
        Ok(())
    }
}

fn mod_pow(mut a: u64, mut e: u64, p: u64) -> u32 {
    let mut r = 1;
    while e != 0 {
        if e & 1 != 0 {
            r = r * a % p;
        }
        a = a * a % p;
        e >>= 1;
    }
    r as u32
}

/// A transformed public Ajtai matrix. Only the public setup is prepared on CPU.
/// Entries are row/column/coefficient, modulo the same F used by Akita.
pub struct RingKey {
    transformed: DeviceBuffer<u32>,
    twiddles: DeviceBuffer<u32>,
    parameters: DeviceBuffer<u32>,
    inverses: DeviceBuffer<u32>,
    products: DeviceBuffer<F>,
    rows: usize,
    columns: usize,
    degree: usize,
    owner: Rc<Identity>,
}
impl Gpu {
    pub fn ring_key(
        &self,
        matrix: &[F],
        rows: usize,
        columns: usize,
        degree: usize,
    ) -> Result<RingKey> {
        if rows == 0
            || columns == 0
            || !degree.is_power_of_two()
            || !(2..=1024).contains(&degree)
            || rows
                .checked_mul(columns)
                .and_then(|x| x.checked_mul(degree))
                != Some(matrix.len())
            || matrix
                .len()
                .checked_mul(6)
                .is_none_or(|n| n > u32::MAX as usize)
            || (degree as u128) * columns as u128 * 128 > 1u128 << 48
        {
            return Err(Error::Shape("invalid or CRT-unsafe ring matrix"));
        }
        Self::size(matrix.len())?;
        let mut params = Vec::new();
        let mut twiddles = Vec::new();
        let mut inverses = vec![0; 36];
        let mut prefix = F::one();
        let mut products = Vec::new();
        for (i, &p) in PRIMES.iter().enumerate() {
            let p64 = u64::from(p);
            let root = (2u64..)
                .map(|g| mod_pow(g, (p64 - 1) / (2 * degree) as u64, p64))
                .find(|&r| mod_pow(u64::from(r), degree as u64, p64) == p - 1)
                .unwrap();
            let inv_root = mod_pow(u64::from(root), p64 - 2, p64);
            params.extend([
                p,
                mod_pow(2, 32, p64),
                mod_pow(degree as u64, p64 - 2, p64),
                0,
            ]);
            for base in [
                root,
                inv_root,
                mod_pow(u64::from(root), 2, p64),
                mod_pow(u64::from(inv_root), 2, p64),
            ] {
                let mut x = 1u64;
                for _ in 0..degree {
                    twiddles.push(x as u32);
                    x = x * u64::from(base) % p64;
                }
            }
            for (j, &q) in PRIMES.iter().enumerate().take(i) {
                inverses[i * 6 + j] = mod_pow(u64::from(q), p64 - 2, p64);
            }
            products.push(prefix);
            prefix *= F::from_u64(p64);
        }
        products.push(prefix);
        let parameters = DeviceBuffer::from_slice(&self.device, &params)?;
        let twiddles = DeviceBuffer::from_slice(&self.device, &twiddles)?;
        let inverses = DeviceBuffer::from_slice(&self.device, &inverses)?;
        let products = DeviceBuffer::from_slice(&self.device, &products)?;
        let input = self.fields(matrix)?;
        let transformed = DeviceBuffer::<u32>::zeroed(&self.device, 6 * matrix.len())?;
        let p = [degree as u32, (rows * columns) as u32, 0, 0];
        self.dispatch(
            "ntt",
            &[
                Binding::buffer(input.words.as_ref()),
                Binding::buffer(&transformed),
                Binding::buffer(&parameters),
                Binding::buffer(&twiddles),
                Binding::value(&p),
            ],
            6 * rows * columns * degree / 2,
            degree / 2,
        )?;
        Ok(RingKey {
            transformed,
            twiddles,
            parameters,
            inverses,
            products,
            rows,
            columns,
            degree,
            owner: self.identity.clone(),
        })
    }
    /// Exact inner Ajtai commitment A*w in F[X]/(X^D+1), for packed signed digits
    /// or K=16 one-hot addresses. Neither source is expanded on the CPU.
    /// A CRT result is centered before reduction, including negative convolutions.
    pub fn inner_commit(&self, key: &RingKey, digits: &Column) -> Result<Column> {
        self.same(digits)?;
        if !Rc::ptr_eq(&self.identity, &key.owner)
            || !matches!(digits.meta.kind, 1 | 2)
            || digits.len() != key.columns * key.degree
            || digits.meta.base_round != 0
        {
            return Err(Error::Shape("ring key and digit source differ"));
        }
        let n = key.degree;
        let w = DeviceBuffer::<u32>::zeroed(&self.device, 6 * digits.len())?;
        let pointwise = DeviceBuffer::<u32>::zeroed(&self.device, 6 * key.rows * n)?;
        let residues = DeviceBuffer::<u32>::zeroed(&self.device, 6 * key.rows * n)?;
        let output = DeviceBuffer::<u32>::zeroed(&self.device, key.rows * n * 4)?;
        let forward = [
            n as u32,
            key.columns as u32,
            if digits.meta.kind == 1 { 1 } else { 3 },
            0,
        ];
        let inverse = [n as u32, key.rows as u32, 2, 1];
        let dot = [n as u32, key.rows as u32, key.columns as u32, 0];
        let count = (key.rows * n) as u32;
        let mut batch = Batch::new(&self.device)?;
        // All transforms use one threadgroup per polynomial and private shared
        // memory. The four dispatches share only producer/consumer buffers.
        unsafe {
            batch.dispatch_unchecked(
                self.library.pipeline("ntt")?,
                &[
                    Binding::buffer(digits.words.as_ref()),
                    Binding::buffer(&w),
                    Binding::buffer(&key.parameters),
                    Binding::buffer(&key.twiddles),
                    Binding::value(&forward),
                ],
                Grid::linear(6 * key.columns * n / 2, n / 2),
            )?;
            batch.dispatch_unchecked(
                self.library.pipeline("ntt_dot")?,
                &[
                    Binding::buffer(&key.transformed),
                    Binding::buffer(&w),
                    Binding::buffer(&pointwise),
                    Binding::buffer(&key.parameters),
                    Binding::value(&dot),
                ],
                Grid::linear(6 * key.rows * n, THREADS),
            )?;
            batch.dispatch_unchecked(
                self.library.pipeline("ntt")?,
                &[
                    Binding::buffer(&pointwise),
                    Binding::buffer(&residues),
                    Binding::buffer(&key.parameters),
                    Binding::buffer(&key.twiddles),
                    Binding::value(&inverse),
                ],
                Grid::linear(6 * key.rows * n / 2, n / 2),
            )?;
            batch.dispatch_unchecked(
                self.library.pipeline("crt")?,
                &[
                    Binding::buffer(&residues),
                    Binding::buffer(&output),
                    Binding::buffer(&key.parameters),
                    Binding::buffer(&key.inverses),
                    Binding::buffer(&key.products),
                    Binding::value(&count),
                ],
                Grid::linear(key.rows * n, THREADS),
            )?;
        }
        batch.commit_and_wait()?;
        self.column(output, 0, key.rows * n, 0)
    }
    /// Device-side linear combination; can connect residual/fanout evaluations
    /// without adding a commitment. Inputs must already have the same shape.
    pub fn linear(&self, left: &Column, right: &Column, a: F, b: F) -> Result<Column> {
        self.same(left)?;
        self.same(right)?;
        if left.len() != right.len() || left.meta.base_round != 0 || right.meta.base_round != 0 {
            return Err(Error::Shape("linear input shape mismatch"));
        }
        let output = DeviceBuffer::<u32>::zeroed(&self.device, left.len() * 4)?;
        let coefficients = Scales { a, b };
        let p = [left.len() as u32, 0];
        self.dispatch(
            "linear_map",
            &[
                Binding::buffer(left.words.as_ref()),
                Binding::buffer(right.words.as_ref()),
                Binding::buffer(&output),
                Binding::value(&left.meta),
                Binding::value(&right.meta),
                Binding::value(&coefficients),
                Binding::value(&p),
            ],
            left.len(),
            THREADS,
        )?;
        self.column(output, 0, left.len(), 0)
    }
}
