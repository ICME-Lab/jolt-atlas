//! GPU-owned arithmetic for an Akita prover, over its original 128-bit field.
//!
//! No model-proving implementation is imported. Public setup data and small
//! protocol messages may live on the host; witness arrays stay in Metal buffers.
//! These kernels are not, by themselves, a complete Akita PCS implementation.

use std::{cell::Cell, fmt, ops::Range, rc::Rc, time::Instant};

use bytemuck::{NoUninit, Pod, Zeroable};
use jolt_field::{Field, One, Ring, Zero};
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
const COLUMNS: usize = 12;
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
    "digit_planes",
    "contract_axis",
    "contract_reduce",
    "project_matrix",
    "activate_integer",
    "combine_integer",
    "range_onehot",
    "pad_matrix",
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
    metrics: Cell<GpuMetrics>,
}
/// Actual command-buffer timestamps and host synchronization. Source preparation
/// is included only in the caller's wall clock, not in GPU execution time.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuMetrics {
    pub submissions: u64,
    pub dispatches: u64,
    pub gpu_seconds: f64,
    pub submit_wait_seconds: f64,
    pub host_inspected_bytes: u64,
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
            metrics: Cell::new(GpuMetrics::default()),
        })
    }
    pub fn name(&self) -> &str {
        self.device.name()
    }
    pub fn metrics(&self) -> GpuMetrics {
        self.metrics.get()
    }
    pub fn reset_metrics(&self) {
        self.metrics.set(GpuMetrics::default());
    }
    fn inspected(&self, bytes: usize) {
        let mut m = self.metrics.get();
        m.host_inspected_bytes += bytes as u64;
        self.metrics.set(m);
    }
    fn submit(&self, batch: Batch<'_>, dispatches: usize) -> Result<()> {
        let start = Instant::now();
        let gpu_time = batch.commit_and_wait()?;
        let mut m = self.metrics.get();
        m.submissions += 1;
        m.dispatches += dispatches as u64;
        m.gpu_seconds += gpu_time.as_secs_f64();
        m.submit_wait_seconds += start.elapsed().as_secs_f64();
        self.metrics.set(m);
        Ok(())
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
        self.submit(batch, 1)?;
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
        let values = output.read()?.to_vec();
        self.inspected(values.len() * 16);
        Ok(values)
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
    // Reference: FlashProve 9e2bdd8, prover/hiding/token_sumcheck.cuh:173-209.
    // Keep pending folds and the next sums in one submission. Akita retains its
    // CPU transcript; Metal uses command-buffer barriers instead of CUDA's
    // resident-grid synchronization. No future challenge is predicted.
    fn fused_round(
        &self,
        columns: &[Column],
        terms: &DeviceBuffer<Term>,
        point: &[F],
        degree: usize,
        domain: usize,
        equality: Option<usize>,
    ) -> Result<(Vec<Column>, Vec<F>)> {
        let round = point.len();
        let jobs: Vec<u32> = columns
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                let extra = round - c.meta.base_round as usize;
                let compact = matches!(c.meta.kind, 1 | 2 | 4);
                (!matches!(c.meta.kind, 3 | 8 | 9 | 15) && extra != 0 && (!compact || extra >= 4))
                    .then_some(i as u32)
            })
            .collect();
        let storage_len = jobs
            .len()
            .checked_mul(domain)
            .and_then(|x| x.checked_mul(4))
            .filter(|&n| n <= u32::MAX as usize)
            .ok_or(Error::Shape("folded workspace overflow"))?;
        let storage = if jobs.is_empty() {
            None
        } else {
            Some(Rc::new(DeviceBuffer::<u32>::zeroed(
                &self.device,
                storage_len,
            )?))
        };
        let mut folded = columns.to_vec();
        for (j, &i) in jobs.iter().enumerate() {
            folded[i as usize] = Column {
                words: storage.as_ref().unwrap().clone(),
                device: self.identity.clone(),
                meta: Meta {
                    kind: 0,
                    len: domain as u32,
                    base_round: round as u32,
                    reserved: (j * domain) as u32,
                },
            };
        }
        let before = self.metadata(columns)?;
        let challenges = self.point(point)?;
        let mask = jobs.iter().fold(0u32, |mask, &i| mask | (1 << i));
        let dummy = DeviceBuffer::<u32>::zeroed(&self.device, 1)?;
        let destination = storage.as_deref().unwrap_or(&dummy);
        let len = domain / 2;
        let blocks = len.div_ceil(THREADS);
        let partials = DeviceBuffer::<F>::zeroed(&self.device, blocks * (degree + 1))?;
        let mut output = DeviceBuffer::<F>::zeroed(&self.device, degree + 1)?;
        let params = Params {
            len: len as u32,
            round: round as u32,
            columns: columns.len() as u32,
            terms: terms.len() as u32,
            degree: degree as u32,
            extra: [equality.map_or(0, |i| i as u32 + 1), mask, 0],
        };
        let reduction = [blocks as u32, (degree + 1) as u32];
        let mut batch = Batch::new(&self.device)?;
        // The same thread computes bound pairs, writes the next state and
        // accumulates its round polynomial; no second pass reads folded data.
        unsafe {
            let mut args = self.input_bindings(columns);
            args.extend([
                Binding::buffer(&before),
                Binding::buffer(terms),
                Binding::buffer(&challenges),
                Binding::buffer(&partials),
                Binding::value(&params),
                Binding::buffer(destination),
            ]);
            batch.dispatch_unchecked(
                self.library.pipeline("round_sum")?,
                &args,
                Grid::linear(blocks * THREADS, THREADS),
            )?;
            batch.dispatch_unchecked(
                self.library.pipeline("reduce")?,
                &[
                    Binding::buffer(&partials),
                    Binding::buffer(&output),
                    Binding::value(&reduction),
                ],
                Grid::linear((degree + 1) * THREADS, THREADS),
            )?;
        }
        self.submit(batch, 2)?;
        let q = output.read()?.to_vec();
        self.inspected(q.len() * 16);
        Ok((folded, q))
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
            if (!matches!(c.meta.kind, 3 | 8 | 9 | 15) && extra > 4) || c.len() != 1usize << extra {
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
        let values = output.read()?.to_vec();
        self.inspected(values.len() * 16);
        Ok(values)
    }

    /// Fixed-point model values stay signed 32-bit on the device until a
    /// random fold requires field elements. No host field-array conversion.
    pub fn integers(&self, values: &[i32]) -> Result<Column> {
        Self::size(values.len())?;
        self.column(
            DeviceBuffer::from_slice(&self.device, bytemuck::cast_slice(values))?,
            5,
            values.len(),
            0,
        )
    }
    /// Sum over one tensor axis with public multilinear equality weights.
    /// Layout is [outer][axis][inner], output [outer][inner].
    pub fn contract(&self, source: &Column, inner: usize, point: &[F]) -> Result<Column> {
        self.same(source)?;
        let axis = 1usize
            .checked_shl(point.len() as u32)
            .ok_or(Error::Shape("contraction axis overflow"))?;
        let stride = inner
            .checked_mul(axis)
            .filter(|&n| n != 0)
            .ok_or(Error::Shape("invalid contraction shape"))?;
        if source.meta.base_round != 0
            || !source.len().is_multiple_of(stride)
            || source.meta.kind == 3
        {
            return Err(Error::Shape("invalid tensor contraction"));
        }
        if point.is_empty() {
            return Ok(source.clone());
        }
        let len = source.len() / axis;
        let split = point.len().min(7);
        let low_len = 1usize << split;
        let blocks = axis / low_len;
        // Public Gruen-style split equality factors. Jolt expects MSB-first
        // points, while this crate binds the low bit first.
        let low: Vec<_> = point[..split].iter().rev().copied().collect();
        let high: Vec<_> = point[split..].iter().rev().copied().collect();
        let mut factors = jolt_poly::EqPolynomial::<F>::evals(&low, None);
        factors.extend(jolt_poly::EqPolynomial::<F>::evals(&high, None));
        let weights = DeviceBuffer::from_slice(&self.device, &factors)?;
        let partials = DeviceBuffer::<u32>::zeroed(&self.device, blocks * len * 4)?;
        let output = DeviceBuffer::<u32>::zeroed(&self.device, len * 4)?;
        let params = [inner as u32, axis as u32, len as u32, low_len as u32];
        let reduction = [len as u32, blocks as u32];
        let mut batch = Batch::new(&self.device)?;
        unsafe {
            // Each block owns one [outer,feature] partial sum. Factor reuse
            // avoids both a full equality table and per-cell O(log axis) work.
            batch.dispatch_unchecked(
                self.library.pipeline("contract_axis")?,
                &[
                    Binding::buffer(source.words.as_ref()),
                    Binding::buffer(&partials),
                    Binding::buffer(&weights),
                    Binding::value(&source.meta),
                    Binding::value(&params),
                ],
                Grid::linear(blocks * len, THREADS),
            )?;
            batch.dispatch_unchecked(
                self.library.pipeline("contract_reduce")?,
                &[
                    Binding::buffer(&partials),
                    Binding::buffer(&output),
                    Binding::value(&reduction),
                ],
                Grid::linear(len * THREADS, THREADS),
            )?;
        }
        self.submit(batch, 2)?;
        self.column(output, 0, len, 0)
    }

    /// Balanced digit planes [ring][digit][coefficient], matching the
    /// mathematical Akita witness order rather than value-major GPU storage.
    pub fn digit_planes(
        &self,
        source: &Column,
        bits: u32,
        depth: usize,
        degree: usize,
    ) -> Result<Column> {
        let mut work = self.plane_work(source, bits, depth, degree)?;
        let mut batch = Batch::new(&self.device)?;
        self.encode_planes(source, &work, &mut batch)?;
        self.submit(batch, 1)?;
        self.inspected(4);
        if work.failure.read()?[0] != 0 {
            return Err(Error::Arithmetic("ring digit decomposition exceeds depth"));
        }
        Ok(work.output)
    }
    fn plane_work(
        &self,
        source: &Column,
        bits: u32,
        depth: usize,
        degree: usize,
    ) -> Result<PlaneWork> {
        self.same(source)?;
        if source.meta.kind != 0
            || source.meta.base_round != 0
            || !(2..=8).contains(&bits)
            || depth == 0
            || depth > 129
            || degree < 4
            || !degree.is_power_of_two()
            || !source.len().is_multiple_of(degree)
        {
            return Err(Error::Shape("invalid ring digit planes"));
        }
        let len = source
            .len()
            .checked_mul(depth)
            .ok_or(Error::Shape("digit plane overflow"))?;
        Self::size(len)?;
        let output = DeviceBuffer::<u32>::zeroed(&self.device, len / 4)?;
        let failure = DeviceBuffer::<u32>::zeroed(&self.device, 1)?;
        let params = [source.len() as u32, bits, depth as u32, degree as u32];
        Ok(PlaneWork {
            output: self.column(output, 1, len, 0)?,
            failure,
            params,
        })
    }
    fn encode_planes<'a>(
        &'a self,
        source: &'a Column,
        work: &'a PlaneWork,
        batch: &mut Batch<'a>,
    ) -> Result<()> {
        // Each thread owns a complete packed word in every output digit plane.
        unsafe {
            batch.dispatch_unchecked(
                self.library.pipeline("digit_planes")?,
                &[
                    Binding::buffer(source.words.as_ref()),
                    Binding::buffer(work.output.words.as_ref()),
                    Binding::buffer(&work.failure),
                    Binding::value(&work.params),
                ],
                Grid::linear(source.len() / 4, THREADS),
            )?;
        }
        Ok(())
    }

    /// Both Ajtai stages for one polynomial, possibly multiple outer slices.
    /// State stays on GPU; only explicit public_values() exposes the public commitment.
    pub fn commit(
        &self,
        source: &Column,
        inner: &RingKey,
        outer: &RingKey,
        bits: u32,
        depth: usize,
    ) -> Result<Commitment> {
        if !inner.degree.is_multiple_of(outer.degree) {
            return Err(Error::Shape("incompatible commitment rings"));
        }
        let a = self.commit_work(inner, source)?;
        let mut planes = self.plane_work(&a.output, bits, depth, outer.degree)?;
        let b = self.commit_work(outer, &planes.output)?;
        let mut batch = Batch::new(&self.device)?;
        self.encode_commit(inner, source, &a, &mut batch)?;
        self.encode_planes(&a.output, &planes, &mut batch)?;
        self.encode_commit(outer, &planes.output, &b, &mut batch)?;
        self.submit(batch, 9)?;
        self.inspected(4);
        if planes.failure.read()?[0] != 0 {
            return Err(Error::Arithmetic("ring digit decomposition exceeds depth"));
        }
        Ok(Commitment {
            images: a.output,
            digits: planes.output,
            root: b.output,
        })
    }

    /// Exact fixed-point matrix projection. Weights are output-major. The GPU
    /// accumulates signed 128-bit integers, then checks i32 output and records
    /// the nonnegative rescaling remainder. Outliers never silently wrap i64.
    pub fn project(
        &self,
        input: &Column,
        weights: &Column,
        bias: &Column,
        rows: usize,
        bits: u32,
    ) -> Result<Projected> {
        self.same(input)?;
        self.same(weights)?;
        self.same(bias)?;
        if rows == 0
            || !input.len().is_multiple_of(rows)
            || bits > 30
            || [input, weights, bias]
                .iter()
                .any(|c| c.meta.kind != 5 || c.meta.base_round != 0)
        {
            return Err(Error::Shape("invalid fixed-point projection"));
        }
        let width = input.len() / rows;
        let out = bias.len();
        if width.checked_mul(out) != Some(weights.len()) {
            return Err(Error::Shape("projection weights disagree"));
        }
        let len = rows
            .checked_mul(out)
            .ok_or(Error::Shape("projection extent overflow"))?;
        Self::size(len)?;
        let output = DeviceBuffer::<u32>::zeroed(&self.device, len)?;
        let remainder = DeviceBuffer::<u32>::zeroed(&self.device, len)?;
        let mut failure = DeviceBuffer::<u32>::zeroed(&self.device, 1)?;
        let params = [rows as u32, width as u32, out as u32, bits];
        self.dispatch(
            "project_matrix",
            &[
                Binding::buffer(input.words.as_ref()),
                Binding::buffer(weights.words.as_ref()),
                Binding::buffer(bias.words.as_ref()),
                Binding::buffer(&output),
                Binding::buffer(&remainder),
                Binding::buffer(&failure),
                Binding::value(&params),
            ],
            rows.div_ceil(8) * out.div_ceil(8) * 32,
            32,
        )?;
        self.inspected(4);
        if failure.read()?[0] != 0 {
            return Err(Error::Arithmetic("projection exceeds i32"));
        }
        Ok(Projected {
            output: self.column(output, 5, len, 0)?,
            remainder: self.column(remainder, 6, len, 0)?,
            rows,
            width: out,
            bits,
        })
    }
    /// Reduce an output evaluation through an exact matrix multiplication.
    /// The returned remainder claim still needs a range-constrained PCS
    /// opening. It must be transcript-bound before the Sumcheck challenges.
    pub fn projection_sumcheck<'a>(
        &'a self,
        input: &Column,
        weights: &Column,
        bias: &Column,
        trace: &Projected,
        point: &[F],
        output_claim: F,
    ) -> Result<ProjectionSumcheck<'a>> {
        if trace.rows == 0
            || trace.width == 0
            || trace.bits > 30
            || !input.len().is_multiple_of(trace.rows)
        {
            return Err(Error::Shape("invalid projection trace"));
        }
        let width = input.len() / trace.rows;
        let padded_width = width.next_power_of_two();
        let output_width = trace.width.next_power_of_two();
        if point.len()
            != trace.rows.next_power_of_two().ilog2() as usize + output_width.ilog2() as usize
            || weights.len() != trace.width * width
            || bias.len() != trace.width
            || trace.remainder.len() != trace.rows * trace.width
        {
            return Err(Error::Shape("invalid projection evaluation shape"));
        }
        let (feature, token) = point.split_at(output_width.ilog2() as usize);
        let x = self.contract(&self.pad(input, trace.rows, width)?, padded_width, token)?;
        let w = self.contract(
            &self.pad(weights, trace.width, width)?,
            padded_width,
            feature,
        )?;
        let b = self.contract(&self.pad(bias, 1, trace.width)?, 1, feature)?;
        let rem = self.contract(
            &self.pad(&trace.remainder, trace.rows, trace.width)?,
            1,
            point,
        )?;
        let row_mask = (0..trace.rows)
            .map(|i| {
                token
                    .iter()
                    .enumerate()
                    .map(|(j, &r)| if i & (1 << j) == 0 { F::one() - r } else { r })
                    .product::<F>()
            })
            .sum::<F>();
        let public = self.public_values(&b)?[0] * row_mask;
        let remainder = self.public_values(&rem)?[0];
        let claim = F::from_u64(1u64 << trace.bits) * (output_claim - public) + remainder;
        let kernel = Sumcheck::new(self, vec![x, w], vec![Term::new(F::one(), &[0, 1])?])?;
        Ok(ProjectionSumcheck {
            kernel,
            claim,
            remainder,
            token_point: token.to_vec(),
        })
    }
    pub fn activate(&self, input: &Column, table: &Column, lower: i32) -> Result<Activated> {
        self.same(input)?;
        self.same(table)?;
        if input.meta.kind != 5
            || table.meta.kind != 5
            || input.meta.base_round != 0
            || table.len() > (1 << 24)
            || table.len() < 2
            || !table.len().is_power_of_two()
        {
            return Err(Error::Shape("invalid fixed activation table"));
        }
        let n = input.len();
        let make = |kind, words| {
            self.column(
                DeviceBuffer::<u32>::zeroed(&self.device, words)?,
                kind,
                n,
                0,
            )
        };
        let output = make(5, n)?;
        let correction = make(5, n)?;
        let helper = |kind: u32| {
            let mut view = input.clone();
            view.meta.kind = kind;
            view.meta.reserved = lower as u32;
            view
        };
        let sign = helper(10);
        let absolute = helper(11);
        let low = helper(13);
        let index = helper(12 | ((table.len() as u32 - 1) << 8));
        let high = helper(14 | ((table.len() as u32 - 1) << 8));
        let mut failure = DeviceBuffer::<u32>::zeroed(&self.device, 1)?;
        let params = [n as u32, table.len() as u32, lower as u32, 0];
        self.dispatch(
            "activate_integer",
            &[
                Binding::buffer(input.words.as_ref()),
                Binding::buffer(table.words.as_ref()),
                Binding::buffer(output.words.as_ref()),
                Binding::buffer(correction.words.as_ref()),
                Binding::buffer(&failure),
                Binding::value(&params),
            ],
            n,
            THREADS,
        )?;
        self.inspected(4);
        if failure.read()?[0] != 0 {
            return Err(Error::Arithmetic("activation exceeds i32"));
        }
        Ok(Activated {
            input: input.clone(),
            rows: 1,
            output,
            index,
            correction,
            sign,
            absolute,
            low,
            high,
            lower,
            last: table.len() - 1,
        })
    }
    /// Residual addition or rescaled gate product on resident integer tensors.
    pub fn combine(&self, left: &Column, right: &Column, bits: Option<u32>) -> Result<Projected> {
        self.same(left)?;
        self.same(right)?;
        if left.meta.kind != 5
            || right.meta.kind != 5
            || left.meta.base_round != 0
            || right.meta.base_round != 0
            || left.len() != right.len()
            || bits.is_some_and(|b| b > 30)
        {
            return Err(Error::Shape("invalid integer combination"));
        }
        let n = left.len();
        let output = DeviceBuffer::<u32>::zeroed(&self.device, n)?;
        let remainder = DeviceBuffer::<u32>::zeroed(&self.device, n)?;
        let mut failure = DeviceBuffer::<u32>::zeroed(&self.device, 1)?;
        let params = [n as u32, bits.unwrap_or(0), u32::from(bits.is_some()), 0];
        self.dispatch(
            "combine_integer",
            &[
                Binding::buffer(left.words.as_ref()),
                Binding::buffer(right.words.as_ref()),
                Binding::buffer(&output),
                Binding::buffer(&remainder),
                Binding::buffer(&failure),
                Binding::value(&params),
            ],
            n,
            THREADS,
        )?;
        self.inspected(4);
        if failure.read()?[0] != 0 {
            return Err(Error::Arithmetic("integer combination exceeds i32"));
        }
        Ok(Projected {
            output: self.column(output, 5, n, 0)?,
            remainder: self.column(remainder, 6, n, 0)?,
            rows: 1,
            width: n,
            bits: bits.unwrap_or(0),
        })
    }
    /// Public table reads and range witnesses remain obligations, not trusted
    /// evaluations. Bind those witnesses before choosing spot and mixing coins.
    pub fn activation_sumcheck<'a>(
        &'a self,
        trace: &Activated,
        point: &[F],
        spot: &[F],
        mix: [F; 4],
        up: Option<&Column>,
    ) -> Result<Sumcheck<'a>> {
        let cols = trace.input.len() / trace.rows;
        let n = trace.rows.next_power_of_two() * cols.next_power_of_two();
        if point.len() != n.ilog2() as usize || spot.len() != point.len() {
            return Err(Error::Shape("invalid activation evaluation point"));
        }
        let pad = |c: &Column| self.pad(c, trace.rows, cols);
        let mut columns = vec![
            pad(&trace.input)?,
            pad(&trace.correction)?,
            pad(&trace.sign)?,
            pad(&trace.absolute)?,
            pad(&trace.index)?,
            pad(&trace.low)?,
            pad(&trace.high)?,
        ];
        if let Some(up) = up {
            self.same(up)?;
            if up.len() != trace.input.len() {
                return Err(Error::Shape("gated activation shape differs"));
            }
            columns.push(pad(up)?);
        }
        let out_eq = columns.len();
        columns.push(self.equality(point)?);
        let stat = columns.len();
        columns.push(self.equality(spot)?);
        let mask = columns.len();
        columns.push(self.shape_mask(trace.rows, cols)?);
        let mut a = vec![0, 2, out_eq];
        let mut b = vec![1, out_eq];
        if up.is_some() {
            a.push(7);
            b.push(7);
        }
        let last = F::from_u64(trace.last as u64);
        let terms = vec![
            Term::new(F::one(), &a)?,
            Term::new(F::one(), &b)?,
            Term::new(mix[0] + mix[1], &[0, stat])?,
            Term::new(-(mix[0] + mix[0]), &[2, 3, stat])?,
            Term::new(mix[0], &[3, stat])?,
            Term::new(-mix[1] * F::from_i64(i64::from(trace.lower)), &[mask, stat])?,
            Term::new(-mix[1], &[4, stat])?,
            Term::new(mix[1], &[5, stat])?,
            Term::new(-mix[1] + mix[3] * last, &[6, stat])?,
            Term::new(mix[2], &[4, 5, stat])?,
            Term::new(-mix[3], &[4, 6, stat])?,
        ];
        Sumcheck::new(self, columns, terms)
    }
    /// Gate and up projections consume two fixed claims at the same row point.
    /// Their input fanout is absorbed by one Sumcheck, without a commitment.
    pub fn projection_pair<'a>(
        &'a self,
        input: &Column,
        a: ProjectionClaim<'_>,
        b: ProjectionClaim<'_>,
        mix: [F; 2],
    ) -> Result<ProjectionPair<'a>> {
        let left = self.projection_sumcheck(input, a.weights, a.bias, a.trace, a.point, a.value)?;
        let right =
            self.projection_sumcheck(input, b.weights, b.bias, b.trace, b.point, b.value)?;
        if left.token_point != right.token_point
            || left.kernel.num_rounds_value() != right.kernel.num_rounds_value()
        {
            return Err(Error::Shape(
                "projection pair requires the same input row point",
            ));
        }
        let weights = self.linear(
            &left.kernel.columns[1],
            &right.kernel.columns[1],
            mix[0],
            mix[1],
        )?;
        let kernel = Sumcheck::new(
            self,
            vec![left.kernel.columns[0].clone(), weights],
            vec![Term::new(F::one(), &[0, 1])?],
        )?;
        Ok(ProjectionPair {
            kernel,
            claim: mix[0] * left.claim + mix[1] * right.claim,
            remainders: [left.remainder, right.remainder],
            token_point: left.token_point,
        })
    }
    pub fn mlp(
        &self,
        input: &Column,
        rows: usize,
        bits: u32,
        weights: &MlpWeights,
    ) -> Result<MlpTrace> {
        let up = self.project(input, &weights.up.weights, &weights.up.bias, rows, bits)?;
        let gate = weights
            .gate
            .as_ref()
            .map(|g| self.project(input, &g.weights, &g.bias, rows, bits))
            .transpose()?;
        if gate.as_ref().is_some_and(|g| g.width != up.width) {
            return Err(Error::Shape("MLP gate width differs"));
        }
        let mut activated = self.activate(
            gate.as_ref().map_or(&up.output, |g| &g.output),
            &weights.table,
            weights.lower,
        )?;
        activated.rows = rows;
        let product = gate
            .as_ref()
            .map(|_| self.combine(&up.output, &activated.output, Some(bits)))
            .transpose()?;
        let value = product.as_ref().map_or(&activated.output, |p| &p.output);
        let output = self.project(value, &weights.down.weights, &weights.down.bias, rows, bits)?;
        Ok(MlpTrace {
            up,
            gate,
            activated,
            product,
            output,
        })
    }
    /// The only stored application witness is a packed radix-16 address per
    /// digit. No field-valued range polynomial is uploaded or committed.
    pub fn range_onehot(&self, source: &Column, bits: u32, signed: bool) -> Result<RangeWitness> {
        self.same(source)?;
        if !(1..=96).contains(&bits)
            || source.meta.base_round != 0
            || !source.len().is_power_of_two()
            || !(matches!(source.meta.kind, 0 | 5 | 6)
                || (10..=14).contains(&(source.meta.kind & 255)))
        {
            return Err(Error::Shape("invalid integer range witness"));
        }
        let chunks = (bits as usize).div_ceil(4).next_power_of_two();
        let addresses = source
            .len()
            .checked_mul(chunks)
            .ok_or(Error::Shape("range addresses overflow"))?;
        let logical = addresses
            .checked_mul(16)
            .ok_or(Error::Shape("range domain overflow"))?;
        Self::size(logical)?;
        let output = DeviceBuffer::<u32>::zeroed(&self.device, addresses.div_ceil(4))?;
        let mut failure = DeviceBuffer::<u32>::zeroed(&self.device, 1)?;
        let params = [source.len() as u32, bits, chunks as u32, u32::from(signed)];
        self.dispatch(
            "range_onehot",
            &[
                Binding::buffer(source.words.as_ref()),
                Binding::buffer(&output),
                Binding::buffer(&failure),
                Binding::value(&source.meta),
                Binding::value(&params),
            ],
            addresses.div_ceil(4),
            THREADS,
        )?;
        self.inspected(4);
        if failure.read()?[0] != 0 {
            return Err(Error::Arithmetic("integer exceeds range witness"));
        }
        Ok(RangeWitness {
            onehot: self.column(output, 2, logical, 0)?,
            bits,
            signed,
            cells: source.len(),
            chunks,
        })
    }
    /// One randomized relation for reconstruction, per-row one-hot sums and
    /// Booleanity. Challenges must follow the commitment and source claim.
    /// A public predicate separately excludes unused high bits in the last
    /// nibble. Padding digit rows are required to contain no one-hot entry.
    pub fn range_sumcheck<'a>(
        &'a self,
        witness: &RangeWitness,
        point: &[F],
        source_claim: F,
        spot: &[F],
        mix: [F; 3],
    ) -> Result<RangeSumcheck<'a>> {
        self.same(&witness.onehot)?;
        if !(1..=96).contains(&witness.bits)
            || !witness.cells.is_power_of_two()
            || witness.chunks != (witness.bits as usize).div_ceil(4).next_power_of_two()
            || witness
                .cells
                .checked_mul(witness.chunks)
                .and_then(|n| n.checked_mul(16))
                != Some(witness.onehot.len())
            || witness.onehot.meta.kind != 2
            || witness.onehot.meta.base_round != 0
        {
            return Err(Error::Shape("range witness metadata differs"));
        }
        let prefix = 4 + witness.chunks.ilog2() as usize;
        if point.len() != witness.cells.ilog2() as usize || spot.len() != point.len() + prefix {
            return Err(Error::Shape("invalid range Sumcheck shape"));
        }
        let half = F::from_u64(2)
            .inverse()
            .ok_or(Error::Arithmetic("field has no half"))?;
        let mut source_eq = vec![half; prefix];
        source_eq.extend_from_slice(point);
        let mut row_eq = vec![half; 4];
        row_eq.extend_from_slice(&spot[4..]);
        let dummy = DeviceBuffer::<u32>::zeroed(&self.device, 1)?;
        let mut weights = self.column(dummy, 8, witness.onehot.len(), 0)?;
        weights.meta.reserved = witness.chunks as u32;
        let mut columns = vec![
            witness.onehot.clone(),
            weights,
            self.equality(&source_eq)?,
            self.equality(&row_eq)?,
            self.equality(spot)?,
        ];
        let mut terms = vec![
            Term::new(F::from_u64(1u64 << prefix), &[0, 1, 2])?,
            Term::new(mix[0] * F::from_u64(16), &[0, 3])?,
            Term::new(mix[1], &[0, 0, 4])?,
            Term::new(-mix[1], &[0, 4])?,
        ];
        if !witness.bits.is_multiple_of(4) {
            let mut cap = self.column(
                DeviceBuffer::<u32>::zeroed(&self.device, 1)?,
                15,
                witness.onehot.len(),
                0,
            )?;
            cap.meta.reserved = witness.bits | ((witness.chunks as u32) << 8);
            columns.push(cap);
            terms.push(Term::new(mix[2], &[0, 4, 5])?);
        }
        let active = (0..(witness.bits as usize).div_ceil(4))
            .map(|i| {
                spot[4..prefix]
                    .iter()
                    .enumerate()
                    .map(|(j, &r)| if i & (1 << j) == 0 { F::one() - r } else { r })
                    .product::<F>()
            })
            .sum::<F>();
        let offset = if witness.signed {
            F::from_u128(1u128 << (witness.bits - 1))
        } else {
            F::zero()
        };
        let claim = source_claim + offset + mix[0] * active;
        Ok(RangeSumcheck {
            kernel: Sumcheck::new(self, columns, terms)?,
            claim,
        })
    }
    /// Canonical tensor padding is done on GPU and keeps integer storage.
    pub fn pad(&self, source: &Column, rows: usize, cols: usize) -> Result<Column> {
        self.same(source)?;
        if rows.checked_mul(cols) != Some(source.len())
            || !(matches!(source.meta.kind, 0 | 5 | 6)
                || (10..=14).contains(&(source.meta.kind & 255)))
            || source.meta.base_round != 0
        {
            return Err(Error::Shape("invalid matrix padding"));
        }
        let height = rows
            .checked_next_power_of_two()
            .ok_or(Error::Shape("padding height overflow"))?;
        let stride = cols
            .checked_next_power_of_two()
            .ok_or(Error::Shape("padding stride overflow"))?;
        let len = height
            .checked_mul(stride)
            .ok_or(Error::Shape("padding overflow"))?;
        Self::size(len)?;
        if len == source.len() {
            return Ok(source.clone());
        }
        let kind = if matches!(source.meta.kind, 5 | 6) {
            source.meta.kind
        } else {
            0
        };
        let words = len * if kind == 0 { 4 } else { 1 };
        let output = DeviceBuffer::<u32>::zeroed(&self.device, words)?;
        let params = [rows as u32, cols as u32, stride as u32, len as u32];
        self.dispatch(
            "pad_matrix",
            &[
                Binding::buffer(source.words.as_ref()),
                Binding::buffer(&output),
                Binding::value(&source.meta),
                Binding::value(&params),
            ],
            len,
            THREADS,
        )?;
        self.column(output, kind, len, 0)
    }
    pub fn shape_mask(&self, rows: usize, cols: usize) -> Result<Column> {
        if rows == 0 || cols == 0 {
            return Err(Error::Shape("empty mask"));
        }
        let height = rows
            .checked_next_power_of_two()
            .ok_or(Error::Shape("mask overflow"))?;
        let stride = cols
            .checked_next_power_of_two()
            .ok_or(Error::Shape("mask overflow"))?;
        let len = height
            .checked_mul(stride)
            .ok_or(Error::Shape("mask overflow"))?;
        Self::size(len)?;
        let params = [rows as u32, cols as u32, stride.ilog2(), height.ilog2()];
        self.column(DeviceBuffer::from_slice(&self.device, &params)?, 9, len, 0)
    }
    /// Balanced base-2^bits digits, value-major. Fails if the requested depth loses a carry.
    pub fn decompose(&self, values: &Column, bits: u32, depth: usize) -> Result<Column> {
        self.same(values)?;
        if values.meta.kind != 0
            || values.meta.base_round != 0
            || !(2..=8).contains(&bits)
            || depth == 0
            || depth > 129
        {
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
        self.inspected(4);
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
        let values = output.read()?.to_vec();
        self.inspected(values.len() * 16);
        Ok(values)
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
        self.submit(batch, 2)?;
        self.inspected(4);
        if failure.read()?[0] != 0 {
            return Err(Error::Arithmetic("integer response norm exceeds u128"));
        }
        let [lo, hi] = output.read()?[0];
        self.inspected(16);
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
        self.submit(batch, parts.len())?;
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
        if !self.point.is_empty() {
            for c in &mut self.columns {
                if c.meta.kind != 3 && c.meta.base_round as usize != self.point.len() {
                    *c = self.gpu.fold_column(c, &self.point)?;
                }
            }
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
    pub fn bind_challenge(&mut self, challenge: F) -> Result<()> {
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
            self.bind_challenge(r)?;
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
            let (columns, q) = self.gpu.fused_round(
                &self.columns,
                &self.term_buffer,
                &self.point,
                self.degree,
                self.original_len >> round,
                None,
            )?;
            self.columns = columns;
            q
        };
        let sum = coefficients.iter().copied().sum::<F>() + coefficients[0];
        if sum != previous_claim {
            return Err(Error::Arithmetic("Sumcheck input claim does not hold"));
        }
        self.pending = true;
        Ok(UnivariatePoly::new(coefficients))
    }
    fn finish_rounds(&mut self, bind: F) -> Result<()> {
        self.bind_challenge(bind)?;
        if self.point.len() != self.num_rounds_value() {
            return Err(Error::Shape("Sumcheck finished early"));
        }
        Ok(())
    }
}

/// Normalized eq(tau,x) * P(x), used by Akita's range checks. Only the inner
/// polynomial is transmitted. Following FlashProve token_sumcheck.cuh:35-49,
/// already-bound and current equality factors are omitted, never divided out.
pub struct EqSumcheck<'a> {
    kernel: Sumcheck<'a>,
    tau: Vec<F>,
    equality: usize,
}
impl<'a> EqSumcheck<'a> {
    pub fn new(mut kernel: Sumcheck<'a>, tau: &[F]) -> Result<Self> {
        if !kernel.point.is_empty()
            || kernel.pending
            || kernel.gram.is_some()
            || tau.len() != kernel.num_rounds_value()
            || kernel.columns.len() == COLUMNS
            || kernel.degree == 5
        {
            return Err(Error::Shape("invalid normalized equality Sumcheck"));
        }
        let equality = kernel.columns.len();
        kernel.columns.push(kernel.gpu.equality(tau)?);
        for term in &mut kernel.terms {
            term.factors[term.degree as usize] = equality as u32;
            term.degree += 1;
        }
        kernel.term_buffer = DeviceBuffer::from_slice(&kernel.gpu.device, &kernel.terms)?;
        Ok(Self {
            kernel,
            tau: tau.to_vec(),
            equality,
        })
    }
    pub fn num_rounds(&self) -> usize {
        self.tau.len()
    }
    pub fn degree(&self) -> usize {
        self.kernel.degree
    }
    pub fn current_tau(&self) -> F {
        self.tau
            .get(self.kernel.point.len())
            .copied()
            .unwrap_or(F::zero())
    }
    pub fn round_polynomial(
        &mut self,
        round: usize,
        claim: F,
    ) -> Result<jolt_poly::OmittedConstantPoly<F>> {
        let k = &mut self.kernel;
        if k.pending || round != k.point.len() || round >= self.tau.len() {
            return Err(Error::Shape("out-of-order normalized round"));
        }
        let (columns, q) = k.gpu.fused_round(
            &k.columns,
            &k.term_buffer,
            &k.point,
            k.degree,
            k.original_len >> round,
            Some(self.equality),
        )?;
        if q[0] + self.tau[round] * q[1..].iter().copied().sum::<F>() != claim {
            return Err(Error::Arithmetic("normalized input claim does not hold"));
        }
        k.columns = columns;
        k.pending = true;
        Ok(jolt_poly::OmittedConstantPoly::from_q_coefficients(q))
    }
    pub fn bind_challenge(&mut self, round: usize, challenge: F) -> Result<()> {
        if round != self.kernel.point.len() {
            return Err(Error::Shape("out-of-order normalized challenge"));
        }
        self.kernel.bind_challenge(challenge)
    }
    pub fn finish(&self) -> Result<()> {
        if self.kernel.pending || self.kernel.point.len() != self.tau.len() {
            return Err(Error::Shape("normalized Sumcheck not finished"));
        }
        Ok(())
    }
    pub fn terminal_expression(&self) -> Result<F> {
        let mut values = self.kernel.terminal_values()?;
        values[self.equality] = F::one();
        self.kernel
            .terms
            .iter()
            .try_fold(F::zero(), |sum, t| Ok(sum + t.evaluate(&values)?))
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
        let work = self.commit_work(key, digits)?;
        let mut batch = Batch::new(&self.device)?;
        self.encode_commit(key, digits, &work, &mut batch)?;
        self.submit(batch, 4)?;
        Ok(work.output)
    }
    fn commit_work(&self, key: &RingKey, digits: &Column) -> Result<CommitWork> {
        self.same(digits)?;
        if !Rc::ptr_eq(&self.identity, &key.owner)
            || !matches!(digits.meta.kind, 1 | 2)
            || !digits.len().is_multiple_of(key.columns * key.degree)
            || digits.meta.base_round != 0
        {
            return Err(Error::Shape("ring key and digit source differ"));
        }
        Self::size(
            digits
                .len()
                .checked_mul(6)
                .ok_or(Error::Shape("transform extent overflow"))?,
        )?;
        let n = key.degree;
        let batches = digits.len() / (key.columns * n);
        let result_len = batches
            .checked_mul(key.rows)
            .and_then(|x| x.checked_mul(n))
            .ok_or(Error::Shape("commitment extent overflow"))?;
        Self::size(
            result_len
                .checked_mul(6)
                .ok_or(Error::Shape("commitment residues overflow"))?,
        )?;
        let w = DeviceBuffer::<u32>::zeroed(&self.device, 6 * digits.len())?;
        let pointwise = DeviceBuffer::<u32>::zeroed(&self.device, 6 * result_len)?;
        let output = DeviceBuffer::<u32>::zeroed(&self.device, result_len * 4)?;
        let forward = [
            n as u32,
            (batches * key.columns) as u32,
            if digits.meta.kind == 1 { 1 } else { 3 },
            0,
        ];
        let inverse = [n as u32, (batches * key.rows) as u32, 2, 1];
        let dot = [
            n as u32,
            key.rows as u32,
            key.columns as u32,
            batches as u32,
        ];
        let count = result_len as u32;
        Ok(CommitWork {
            w,
            pointwise,
            output: self.column(output, 0, result_len, 0)?,
            forward,
            inverse,
            dot,
            count,
            result_len,
            batches,
        })
    }
    fn encode_commit<'a>(
        &'a self,
        key: &'a RingKey,
        digits: &'a Column,
        work: &'a CommitWork,
        batch: &mut Batch<'a>,
    ) -> Result<()> {
        let n = key.degree;
        let batches = work.batches;
        let result_len = work.result_len;
        // All transforms use one threadgroup per polynomial and private shared
        // memory. The four dispatches share only producer/consumer buffers.
        unsafe {
            batch.dispatch_unchecked(
                self.library.pipeline("ntt")?,
                &[
                    Binding::buffer(digits.words.as_ref()),
                    Binding::buffer(&work.w),
                    Binding::buffer(&key.parameters),
                    Binding::buffer(&key.twiddles),
                    Binding::value(&work.forward),
                ],
                Grid::linear(6 * batches * key.columns * n / 2, n / 2),
            )?;
            batch.dispatch_unchecked(
                self.library.pipeline("ntt_dot")?,
                &[
                    Binding::buffer(&key.transformed),
                    Binding::buffer(&work.w),
                    Binding::buffer(&work.pointwise),
                    Binding::buffer(&key.parameters),
                    Binding::value(&work.dot),
                ],
                Grid::linear(6 * result_len, THREADS),
            )?;
            batch.dispatch_unchecked(
                self.library.pipeline("ntt")?,
                &[
                    Binding::buffer(&work.pointwise),
                    Binding::buffer(&work.pointwise),
                    Binding::buffer(&key.parameters),
                    Binding::buffer(&key.twiddles),
                    Binding::value(&work.inverse),
                ],
                Grid::linear(6 * result_len / 2, n / 2),
            )?;
            batch.dispatch_unchecked(
                self.library.pipeline("crt")?,
                &[
                    Binding::buffer(&work.pointwise),
                    Binding::buffer(work.output.words.as_ref()),
                    Binding::buffer(&key.parameters),
                    Binding::buffer(&key.inverses),
                    Binding::buffer(&key.products),
                    Binding::value(&work.count),
                ],
                Grid::linear(result_len, THREADS),
            )?;
        }
        Ok(())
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

/// Resident material for both commitment stages. This is not an opening proof.
pub struct Commitment {
    pub images: Column,
    pub digits: Column,
    pub root: Column,
}
pub struct Projected {
    pub output: Column,
    pub remainder: Column,
    pub rows: usize,
    pub width: usize,
    pub bits: u32,
}
pub struct ProjectionSumcheck<'a> {
    pub kernel: Sumcheck<'a>,
    pub claim: F,
    pub remainder: F,
    pub token_point: Vec<F>,
}

pub struct Affine {
    pub weights: Column,
    pub bias: Column,
}
pub struct MlpWeights {
    pub up: Affine,
    pub gate: Option<Affine>,
    pub down: Affine,
    pub table: Column,
    pub lower: i32,
}
pub struct Activated {
    pub input: Column,
    rows: usize,
    pub output: Column,
    pub index: Column,
    pub correction: Column,
    pub sign: Column,
    pub absolute: Column,
    pub low: Column,
    pub high: Column,
    lower: i32,
    last: usize,
}
pub struct MlpTrace {
    pub up: Projected,
    pub gate: Option<Projected>,
    pub activated: Activated,
    pub product: Option<Projected>,
    pub output: Projected,
}

pub struct RangeWitness {
    pub onehot: Column,
    pub bits: u32,
    pub signed: bool,
    pub cells: usize,
    pub chunks: usize,
}
pub struct RangeSumcheck<'a> {
    pub kernel: Sumcheck<'a>,
    pub claim: F,
}

struct CommitWork {
    w: DeviceBuffer<u32>,
    pointwise: DeviceBuffer<u32>,
    output: Column,
    forward: [u32; 4],
    inverse: [u32; 4],
    dot: [u32; 4],
    count: u32,
    result_len: usize,
    batches: usize,
}
struct PlaneWork {
    output: Column,
    failure: DeviceBuffer<u32>,
    params: [u32; 4],
}

pub struct ProjectionClaim<'a> {
    pub weights: &'a Column,
    pub bias: &'a Column,
    pub trace: &'a Projected,
    pub point: &'a [F],
    pub value: F,
}
pub struct ProjectionPair<'a> {
    pub kernel: Sumcheck<'a>,
    pub claim: F,
    pub remainders: [F; 2],
    pub token_point: Vec<F>,
}
