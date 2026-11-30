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
    Protocol(String),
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

impl From<akita_error::AkitaError> for Error {
    fn from(e: akita_error::AkitaError) -> Self {
        Self::Protocol(e.to_string())
    }
}

fn public_matrix(
    setup: &akita_types::AkitaSetupDescriptor,
    rows: usize,
    columns: usize,
    degree: usize,
) -> Result<akita_params::FlatMatrix<F>> {
    let count = rows
        .checked_mul(columns)
        .and_then(|n| n.checked_mul(degree))
        .filter(|&n| n <= setup.num_field_elements)
        .ok_or(Error::Shape("matrix exceeds admitted setup"))?;
    Ok(akita_types::derive_public_matrix_prefix(
        count,
        &setup.setup_seed,
    ))
}

const THREADS: usize = 128;
const COLUMNS: usize = 12;
const PRIMES: [u32; 6] = [
    1073707009, 1073698817, 1073692673, 1073682433, 1073668097, 1073655809,
];
const KERNELS: &[&str] = &[
    "device_words",
    "device_draw",
    "device_factors",
    "device_init",
    "device_absorb",
    "device_begin",
    "device_prepare",
    "device_grind",
    "device_finish",
    "device_tail",
    "round_sum",
    "reduce",
    "bind_columns",
    "end_values",
    "gram",
    "decompose",
    "recompose",
    "ntt",
    "commit_ntt",
    "commit_reduce",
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
    "norm_statistics",
    "normalize_integer",
    "copy_model_rows",
    "transpose_integer",
    "softmax_integer",
    "softmax_lookup",
    "softmax_excess",
    "rotary_integer",
    "embedding_integer",
    "head_slice",
    "head_store",
    "fold_response",
    "fold_images",
    "sum_blocks",
    "physical_response",
    "join_ring_planes",
    "slice_outer_digits",
    "negative_binary",
];

/// An input representation. `base_round` is the number of already bound bits.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Meta {
    kind: u32,
    len: u32,
    base_round: u32,
    reserved: u32,
    period: u32,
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
                period: 0,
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
    fn point(&self, point: &[F]) -> Result<DeviceBuffer<u32>> {
        let zero = [F::zero()];
        Ok(DeviceBuffer::from_slice(
            &self.device,
            bytemuck::cast_slice(if point.is_empty() { &zero } else { point }),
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
        let jobs: Vec<(usize, usize)> = columns
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                let extra = round - c.meta.base_round as usize;
                let compact = matches!(c.meta.kind, 1 | 2 | 4 | 31 | 32 | 34 | 35);
                let periodic = matches!(c.meta.kind, 21..=23);
                let deferred_row = (c.meta.kind == 19 && round < c.meta.period.ilog2() as usize)
                    || (matches!(c.meta.kind, 37 | 38) && round < c.meta.reserved.ilog2() as usize);
                let fixed = matches!(c.meta.kind, 3 | 8 | 9 | 15 | 24 | 27 | 33)
                    || (periodic && c.meta.period == 1);
                (!fixed && !deferred_row && extra != 0 && (!compact || extra >= 4)).then(|| {
                    (
                        i,
                        if c.meta.kind == 29 {
                            (c.meta.period as usize).div_ceil(1usize << extra)
                        } else if periodic {
                            (c.meta.period as usize >> extra).max(1)
                        } else {
                            domain
                        },
                    )
                })
            })
            .collect();
        let storage_len = jobs
            .iter()
            .try_fold(0usize, |sum, &(_, len)| sum.checked_add(len))
            .and_then(|n| n.checked_mul(4))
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
        let mut offset = 0;
        for &(i, len) in &jobs {
            let periodic = matches!(columns[i].meta.kind, 21..=23);
            let prefix = columns[i].meta.kind == 29;
            folded[i] = Column {
                words: storage.as_ref().unwrap().clone(),
                device: self.identity.clone(),
                meta: Meta {
                    kind: if prefix {
                        29
                    } else if periodic {
                        21
                    } else {
                        0
                    },
                    len: domain as u32,
                    base_round: round as u32,
                    reserved: offset as u32,
                    period: if periodic || prefix { len as u32 } else { 0 },
                },
            };
            offset += len;
        }
        let before = self.metadata(columns)?;
        let after = self.metadata(&folded)?;
        let challenges = self.point(point)?;
        let mask = jobs.iter().fold(0u32, |mask, &(i, _)| mask | (1 << i));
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
                Binding::buffer(&after),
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
            if (!(matches!(c.meta.kind, 3 | 8 | 9 | 15 | 19 | 24 | 27 | 33 | 37 | 38)
                || (matches!(c.meta.kind, 21..=23) && c.meta.period == 1))
                && extra > 4)
                || c.len() != 1usize << extra
            {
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

    /// Prepare the base-field Lagrange opening used by Akita's evaluation-trace
    /// path. Source layout is [block][position][ring coefficient], low bits
    /// first. This creates E rows and their native digit planes on GPU, not an
    /// authenticated opening proof. Geometry and digit parameters must come
    /// from the admitted public schedule.
    pub fn prepare_opening(
        &self,
        source: &Column,
        point: &[F],
        p: OpeningParameters,
        opening_degree: usize,
    ) -> Result<OpeningTrace> {
        self.same(source)?;
        let span = p
            .degree
            .checked_mul(p.positions)
            .filter(|&n| n != 0)
            .ok_or(Error::Shape("opening extent overflow"))?;
        if !matches!(source.meta.kind, 1 | 2 | 34 | 35)
            || source.meta.base_round != 0
            || point.len() != source.len().next_power_of_two().ilog2() as usize
            || !p.degree.is_power_of_two()
            || !(4..=1024).contains(&p.degree)
            || !p.positions.is_power_of_two()
            || !opening_degree.is_power_of_two()
            || opening_degree < 4
            || !p.degree.is_multiple_of(opening_degree)
        {
            return Err(Error::Shape("invalid evaluation-trace opening geometry"));
        }
        let alpha = p.degree.ilog2() as usize;
        let split = alpha + p.positions.ilog2() as usize;
        if point.len() < split {
            return Err(Error::Shape("opening point shorter than block axes"));
        }
        let padded = self.extend_compact(source, source.len().max(span).next_power_of_two())?;
        let mut rows = self.contract(&padded, p.degree, &point[alpha..split])?;
        if rows.meta.kind != 0 {
            rows = self.linear(&rows, &rows, F::one(), F::zero())?;
        }
        let folded = self.contract(&rows, p.degree, &point[split..])?;
        let value = self.contract(&folded, 1, &point[..alpha])?;
        let evaluation = self.public_values(&value)?[0];
        rows.meta.len = Self::size(source.len().div_ceil(span) * p.degree)?;
        let digits = self.digit_planes(&rows, p.bits, p.depth, opening_degree)?;
        Ok(OpeningTrace {
            rows,
            folded,
            evaluation,
            digits,
        })
    }
    /// Sparse public ring challenges act on compact sources directly. Exact
    /// integer response bounds are checked before digit decomposition. The
    /// protocol caller owns challenge sampling, retry order and transcript.
    pub fn fold_response(
        &self,
        source: &Column,
        challenges: &[akita_challenges::SparseChallenge],
        p: ResponseParameters,
    ) -> Result<FoldResponse> {
        self.fold_response_chunk_inner(
            source,
            challenges,
            p,
            0..challenges.len(),
            challenges.len(),
            1,
        )
    }
    /// Chunk-local Z, with the full ambient response width. Claims share the
    /// same block interval; a short final block contributes virtual zeros.
    pub fn fold_response_chunk(
        &self,
        source: &Column,
        challenges: &akita_challenges::Challenges,
        subring: usize,
        p: ResponseParameters,
        blocks: Range<usize>,
    ) -> Result<FoldResponse> {
        let embedded = challenges.embed_subring_positions(
            subring,
            p.opening
                .degree
                .checked_div(subring)
                .ok_or(Error::Shape("empty challenge subring"))?,
            p.opening.degree,
        )?;
        self.fold_response_chunk_inner(
            source,
            embedded.as_slice(),
            p,
            blocks,
            challenges.num_live_blocks_per_claim(),
            challenges.num_claims(),
        )
    }
    fn fold_response_chunk_inner(
        &self,
        source: &Column,
        challenges: &[akita_challenges::SparseChallenge],
        p: ResponseParameters,
        selected: Range<usize>,
        blocks: usize,
        claims: usize,
    ) -> Result<FoldResponse> {
        self.same(source)?;
        let g = p.opening;
        let span = g
            .degree
            .checked_mul(g.positions)
            .filter(|&n| n != 0)
            .ok_or(Error::Shape("response extent overflow"))?;
        if !matches!(source.meta.kind, 1 | 2)
            || source.meta.base_round != 0
            || !(4..=1024).contains(&g.degree)
            || !g.degree.is_power_of_two()
            || !g.positions.is_power_of_two()
            || claims == 0
            || !source.len().is_multiple_of(claims)
            || (source.len() / claims).div_ceil(span) != blocks
            || blocks.checked_mul(claims) != Some(challenges.len())
            || selected.start > selected.end
            || selected.end > blocks
            || p.coefficient_cap > i64::MAX as u64
        {
            return Err(Error::Shape("invalid sparse response geometry"));
        }
        let mut offsets = vec![0u32];
        let mut terms = Vec::new();
        let mut bound = 0u128;
        for challenge in challenges {
            challenge
                .validate_dyn(g.degree)
                .map_err(|_| Error::Shape("invalid sparse ring challenge"))?;
            for (&at, &coefficient) in challenge.positions.iter().zip(&challenge.coeffs) {
                bound += u128::from(coefficient.unsigned_abs()) * 128;
                terms.push([at, i32::from(coefficient) as u32]);
            }
            offsets.push(Self::size(terms.len())?);
        }
        if bound > i64::MAX as u128 {
            return Err(Error::Shape("sparse response exceeds exact accumulator"));
        }
        let offsets = DeviceBuffer::from_slice(&self.device, &offsets)?;
        let terms = DeviceBuffer::from_slice(&self.device, &terms)?;
        let output = DeviceBuffer::<u32>::zeroed(&self.device, span * 4)?;
        let mut failure = DeviceBuffer::<u32>::zeroed(&self.device, 1)?;
        let params = [
            g.degree as u32,
            g.positions as u32,
            blocks as u32,
            p.coefficient_cap as u32,
            (p.coefficient_cap >> 32) as u32,
            selected.start as u32,
            selected.len() as u32,
            claims as u32,
            (source.len() / claims) as u32,
        ];
        self.dispatch(
            "fold_response",
            &[
                Binding::buffer(source.words.as_ref()),
                Binding::buffer(&output),
                Binding::buffer(&offsets),
                Binding::buffer(&terms),
                Binding::buffer(&failure),
                Binding::value(&source.meta),
                Binding::value(&params),
            ],
            span,
            THREADS,
        )?;
        self.inspected(4);
        if failure.read()?[0] != 0 {
            return Err(Error::Arithmetic("fold response exceeds coefficient cap"));
        }
        let values = self.column(output, 0, span, 0)?;
        let norm = self.response_norm(&values)?;
        if norm > p.norm_cap {
            return Err(Error::Arithmetic("fold response exceeds norm cap"));
        }
        let digits = self.digit_planes(&values, g.bits, g.depth, g.degree)?;
        Ok(FoldResponse {
            values,
            digits,
            norm,
        })
    }
    /// Embed native subring challenges before folding a compact source in A.
    pub fn fold_subring_response(
        &self,
        source: &Column,
        challenges: &akita_challenges::Challenges,
        subring: usize,
        p: ResponseParameters,
    ) -> Result<FoldResponse> {
        self.fold_response_chunk(
            source,
            challenges,
            subring,
            p,
            0..challenges.num_live_blocks_per_claim(),
        )
    }
    /// Fold A images with the same embedded challenges as the source response.
    /// These are field polynomials; integer norm checks belong to Z, not T.
    pub fn fold_images(
        &self,
        source: &Column,
        challenges: &akita_challenges::Challenges,
        subring: usize,
        degree: usize,
        rows: usize,
    ) -> Result<Column> {
        Ok(self
            .fold_image_product(source, challenges, subring, degree, rows)?
            .reduced)
    }
    pub fn fold_image_product(
        &self,
        source: &Column,
        challenges: &akita_challenges::Challenges,
        subring: usize,
        degree: usize,
        rows: usize,
    ) -> Result<RelationProduct> {
        self.same(source)?;
        let embedded = challenges.embed_subring_positions(
            subring,
            degree
                .checked_div(subring)
                .ok_or(Error::Shape("empty challenge subring"))?,
            degree,
        )?;
        let span = degree
            .checked_mul(rows)
            .filter(|&n| n != 0)
            .ok_or(Error::Shape("image fold extent overflow"))?;
        if source.meta.kind != 0
            || source.meta.base_round != 0
            || embedded.as_slice().len().checked_mul(span) != Some(source.len())
        {
            return Err(Error::Shape("image fold differs from challenge geometry"));
        }
        let mut offsets = vec![0u32];
        let mut terms = Vec::new();
        for challenge in embedded.as_slice() {
            challenge.validate_dyn(degree)?;
            terms.extend(
                challenge
                    .positions
                    .iter()
                    .zip(&challenge.coeffs)
                    .map(|(&position, &coefficient)| [position, i32::from(coefficient) as u32]),
            );
            offsets.push(Self::size(terms.len())?);
        }
        let offsets = DeviceBuffer::from_slice(&self.device, &offsets)?;
        let terms = DeviceBuffer::from_slice(&self.device, &terms)?;
        let output = self.column(
            DeviceBuffer::<u32>::zeroed(&self.device, span * 4)?,
            0,
            span,
            0,
        )?;
        let quotient = self.column(
            DeviceBuffer::<u32>::zeroed(&self.device, span * 4)?,
            0,
            span,
            0,
        )?;
        self.dispatch(
            "fold_images",
            &[
                Binding::buffer(source.words.as_ref()),
                Binding::buffer(output.words.as_ref()),
                Binding::buffer(&offsets),
                Binding::buffer(&terms),
                Binding::value(&source.meta),
                Binding::value(&[
                    degree as u32,
                    rows as u32,
                    embedded.as_slice().len() as u32,
                    0,
                ]),
                Binding::buffer(quotient.words.as_ref()),
            ],
            span,
            THREADS,
        )?;
        Ok(RelationProduct {
            reduced: output,
            quotient,
        })
    }
    /// Akita's canonical Stage-1 range topology, including its product stages.
    /// Public factorization comes from DigitRangePlan; every node is evaluated
    /// directly from packed signed digits until its first random fold.
    pub fn digit_range_stage<'a>(
        &'a self,
        digits: &Column,
        plan: akita_params::DigitRangePlan,
        stage: usize,
        tau: &[F],
        weights: &[F],
    ) -> Result<EqSumcheck<'a>> {
        self.same(digits)?;
        let arities = plan.product_stage_arities();
        if digits.meta.kind != 1
            || digits.meta.base_round != 0
            || !digits.len().is_power_of_two()
            || tau.len() != digits.len().ilog2() as usize
            || stage > arities.len()
        {
            return Err(Error::Shape("invalid native digit-range stage"));
        }
        let parents = arities[..stage].iter().product::<usize>();
        if weights.len() != parents {
            return Err(Error::Shape(
                "digit-range batch width differs from native plan",
            ));
        }
        let (columns, terms) = if stage < arities.len() {
            let arity = arities[stage];
            let children = parents * arity;
            let roots = plan.basis() / 2 / children;
            let columns = (0..children)
                .map(|child| {
                    let mut view = digits.clone();
                    view.meta.kind = 28;
                    view.meta.reserved = ((roots as u32) << 16) | (child * roots) as u32;
                    view
                })
                .collect();
            let terms = weights
                .iter()
                .enumerate()
                .map(|(i, &w)| Term::new(w, &(i * arity..(i + 1) * arity).collect::<Vec<_>>()))
                .collect::<Result<_>>()?;
            (columns, terms)
        } else {
            let coefficients = plan
                .batch_leaf_polynomials(weights, &plan.leaf_coeffs::<F>())
                .map_err(|_| Error::Shape("invalid native range leaf"))?;
            let terms = coefficients
                .into_iter()
                .enumerate()
                .map(|(power, c)| Term::new(c, &vec![0; power]))
                .collect::<Result<_>>()?;
            (vec![self.range_image(digits)?], terms)
        };
        EqSumcheck::new(Sumcheck::new(self, columns, terms)?, tau)
    }
    /// The MLE of eq(tau,i) restricted to native negative-binary addresses.
    /// This is not eq(tau,x) times a separately extended support mask.
    pub fn restricted_equality(
        &self,
        layout: &akita_params::WitnessLayout,
        tau: &[F],
    ) -> Result<Column> {
        let len = 1usize
            .checked_shl(tau.len() as u32)
            .ok_or(Error::Shape("restricted equality domain overflow"))?;
        let support = akita_types::NegativeBinarySupport::new(layout, len)?;
        let mut words = vec![0u32; 4];
        for interval in support.intervals() {
            let mut start = interval.start;
            while start < interval.end {
                let remaining = interval.end - start;
                let bits = remaining.ilog2().min(if start == 0 {
                    tau.len() as u32
                } else {
                    start.trailing_zeros()
                });
                words.extend([Self::size(start)?, bits]);
                start += 1usize << bits;
            }
        }
        words[0] = ((words.len() - 4) / 2) as u32;
        if !words.len().is_multiple_of(4) {
            words.extend([0, 0]);
        }
        let offset = words.len() / 4;
        words.extend_from_slice(bytemuck::cast_slice(tau));
        let mut column =
            self.column(DeviceBuffer::from_slice(&self.device, &words)?, 33, len, 0)?;
        column.meta.reserved = offset as u32;
        Ok(column)
    }
    /// A sparse public linear addend, such as native F/H compression weights.
    /// Preserve sparsity through coefficient rounds, then fold only the smaller
    /// lane domain. No private polynomial is uploaded or newly committed.
    pub fn sparse_relation_weights(
        &self,
        plan: &akita_types::RelationRangeImagePlan,
        entries: &[(usize, F)],
    ) -> Result<Column> {
        let n = plan.digit_witness_domain().domain_len();
        Self::size(n)?;
        let mut merged = std::collections::BTreeMap::<usize, F>::new();
        for &(index, value) in entries {
            if index >= plan.witness_layout().live_coeff_len() {
                return Err(Error::Shape("sparse relation index exceeds live witness"));
            }
            *merged.entry(index).or_insert(F::zero()) += value;
        }
        merged.retain(|_, value| !value.is_zero());
        let count = merged.len();
        let mut words = vec![0u32; (count * 4 + count.div_ceil(4) * 4).max(4)];
        for (position, (&index, value)) in merged.iter().enumerate() {
            words[position * 4..position * 4 + 4]
                .copy_from_slice(bytemuck::cast_slice(std::slice::from_ref(value)));
            words[count * 4 + position] = index as u32;
        }
        let mut column = self.column(DeviceBuffer::from_slice(&self.device, &words)?, 38, n, 0)?;
        column.meta.reserved = Self::size(
            plan.relation_address_geometry()
                .relation_coefficient_block_len(),
        )?;
        column.meta.period = count as u32;
        Ok(column)
    }
    pub fn compression_weights(
        &self,
        setup: &akita_types::AkitaExpandedSetup<F>,
        inputs: &akita_types::CoefficientPackingBatchSemanticInputs<'_, '_, '_, F, F>,
    ) -> Result<Column> {
        let plan = inputs.relation_plan;
        let entries = akita_types::build_compression_relation_weights(
            setup,
            inputs.relation,
            inputs.alpha,
            inputs.level_params,
            inputs.tau1,
            plan.witness_layout(),
            plan.relation_address_geometry()
                .outgoing_witness_ring_dimension(),
            plan.digit_witness_domain().domain_len(),
        )?
        .into_sparse_entries()?;
        self.sparse_relation_weights(plan, &entries)
    }
    /// Compile all ordinary quotient-lift rows from native addresses and public
    /// setup. F/H compression remains a separate sparse Sumcheck addend.
    pub fn quotient_packing_weights(
        &self,
        setup: &akita_types::AkitaExpandedSetup<F>,
        inputs: akita_types::CoefficientPackingBatchSemanticInputs<'_, '_, '_, F, F>,
    ) -> Result<Vec<Column>> {
        use akita_params::RelationRowFamily as Row;
        use akita_types::RelationWeightContribution::{Constraint, SetupMatrix};
        let (lp, plan, instance, alpha) = (
            inputs.level_params,
            inputs.relation_plan,
            inputs.relation,
            inputs.alpha,
        );
        if lp.ring_relation_mode != akita_params::RingRelationMode::QuotientLift
            || !matches!(
                lp.opening_method(),
                akita_params::OpeningMethod::SubringCoefficientPacking { .. }
            )
            || instance.extension_degree() != 1
            || instance.segment_layout(lp, None)? != *plan.witness_layout()
        {
            return Err(Error::Shape("quotient relation differs from native plan"));
        }
        let batch = instance.opening_batch();
        let layout = plan.witness_layout();
        let families = plan
            .relation_witness_geometry()
            .rhs_layout()
            .row_families()?;
        if inputs.tau1.len() != plan.relation_row_index_num_vars()? {
            return Err(Error::Shape("relation row challenge length differs"));
        }
        let row_weights: Vec<_> = (0..families.len())
            .map(|index| {
                inputs
                    .tau1
                    .iter()
                    .enumerate()
                    .map(|(bit, &r)| {
                        if index & (1 << bit) == 0 {
                            F::one() - r
                        } else {
                            r
                        }
                    })
                    .product::<F>()
            })
            .collect();
        let power = |exponent: usize| {
            let (mut value, mut base, mut exponent) = (F::one(), alpha, exponent);
            while exponent != 0 {
                if exponent & 1 != 0 {
                    value *= base;
                }
                base *= base;
                exponent >>= 1;
            }
            value
        };
        let project =
            |rows: usize, columns: usize, degree: usize, weights: &[F]| -> Result<Vec<F>> {
                let count = rows
                    .checked_mul(columns)
                    .and_then(|n| n.checked_mul(degree))
                    .ok_or(Error::Shape("setup projection overflow"))?;
                let matrix = setup
                    .shared_matrix()
                    .as_field_slice()
                    .get(..count)
                    .ok_or(Error::Shape("relation matrix exceeds public setup"))?;
                if weights.len() != rows {
                    return Err(Error::Shape("setup row weights differ"));
                }
                let mut output = vec![F::zero(); columns];
                for (row, &weight) in weights.iter().enumerate() {
                    for (column, destination) in output.iter_mut().enumerate() {
                        let mut coefficient = F::one();
                        for &value in &matrix[(row * columns + column) * degree
                            ..(row * columns + column + 1) * degree]
                        {
                            *destination += weight * coefficient * value;
                            coefficient *= alpha;
                        }
                    }
                }
                Ok(output)
            };
        let selected =
            |predicate: &dyn Fn(&Row) -> Option<usize>, count: usize| -> Result<Vec<F>> {
                let mut result = vec![F::zero(); count];
                let mut seen = vec![false; count];
                for (family, &weight) in families.iter().zip(&row_weights) {
                    if let Some(index) = predicate(family) {
                        let slot = result
                            .get_mut(index)
                            .ok_or(Error::Shape("relation row exceeds setup rank"))?;
                        if seen[index] {
                            return Err(Error::Shape("duplicate relation row"));
                        }
                        seen[index] = true;
                        *slot = weight;
                    }
                }
                if seen.iter().any(|value| !value) {
                    return Err(Error::Shape("missing relation row"));
                }
                Ok(result)
            };
        let d = lp.open().matrix;
        let d_weights = selected(
            &|family| match *family {
                Row::Opening { row, .. } => Some(row),
                _ => None,
            },
            d.output_rank(),
        )?;
        let projected_d = project(
            d.output_rank(),
            d.input_width(),
            d.ring_dimension(),
            &d_weights,
        )?;
        let mut d_offsets = vec![0; batch.num_groups()];
        let mut cursor = 0;
        for group_index in batch.root_group_order()? {
            let group = lp.group_params_geometry(batch, group_index)?;
            let opening_width = plan
                .relation_witness_geometry()
                .group_opening_geometry(group_index)?
                .physical_coefficient_width();
            if !opening_width.is_multiple_of(d.ring_dimension()) {
                return Err(Error::Shape("unaligned group opening role"));
            }
            d_offsets[group_index] = cursor;
            cursor += batch.group_layout(group_index)?.num_polynomials()
                * group.num_live_blocks()
                * group.num_digits_open()
                * (opening_width / d.ring_dimension());
        }
        if cursor > d.input_width() {
            return Err(Error::Shape("relation groups exceed D setup width"));
        }
        let mut events = Vec::new();
        let mut add =
            |start: usize, width: usize, exponent: usize, scalar: F, contribution| -> Result<()> {
                if !scalar.is_zero() {
                    events.push(akita_types::RelationWeightEvent::new(
                        start..start + width,
                        exponent,
                        scalar,
                        contribution,
                    )?);
                }
                Ok(())
            };
        for group_plan in plan.groups() {
            let group_index = group_plan.group_index();
            let group = lp.group_params_geometry(batch, group_index)?;
            let a = group.inner_commit_matrix_params();
            let b = group.profile.outer.matrix;
            let (da, db, dd) = (a.ring_dimension(), b.ring_dimension(), d.ring_dimension());
            let na = a.output_rank();
            let claims = batch.group_layout(group_index)?.num_polynomials();
            let (blocks, positions) = (group.num_live_blocks(), group.num_positions_per_block());
            let (inner_depth, commit_depth, open_depth, fold_depth) = (
                group.num_digits_inner(),
                group.num_digits_outer(),
                group.num_digits_open(),
                group.num_digits_fold(),
            );
            let slices = akita_params::CommitmentSliceGeometry::try_new(
                group.outer_slice_count(),
                blocks,
                claims,
                na,
                commit_depth,
                da,
                db,
            )?;
            let a_weights = selected(
                &|family| match *family {
                    Row::Inner {
                        group_index: id,
                        row,
                        ..
                    } if id == group_index => Some(row),
                    _ => None,
                },
                na,
            )?;
            let projected_a = project(na, a.input_width(), da, &a_weights)?;
            let projected_b: Vec<_> = (0..slices.slice_count().get())
                .map(|slice| {
                    let weights = selected(
                        &|family| match *family {
                            Row::Outer {
                                group_index: id,
                                slice_index,
                                physical_row,
                                ..
                            } if id == group_index && slice_index == slice => Some(physical_row),
                            _ => None,
                        },
                        b.output_rank(),
                    )?;
                    project(b.output_rank(), b.input_width(), db, &weights)
                })
                .collect::<Result<_>>()?;
            let consistency = row_weights[plan.consistency_row_index(group_index)?];
            let challenges = instance.group_ambient_a_challenges(group_index)?;
            let alpha_a: Vec<_> = (0..da).map(power).collect();
            let c = challenges.evals_at_pows::<F, F>(&alpha_a)?;
            let trace = matches!(
                group.opening_method(),
                akita_params::OpeningMethod::EvaluationTrace
            );
            let open_width = plan
                .relation_witness_geometry()
                .group_opening_geometry(group_index)?
                .physical_coefficient_width();
            let subcolumns = open_width / dd;
            let gadget = |depth, bits| akita_params::gadget_row_scalars::<F>(depth, bits);
            let g_open = gadget(open_depth, group.log_basis_open());
            let g_commit = gadget(commit_depth, group.profile.outer.digits.log_basis);
            let g_inner = gadget(inner_depth, group.profile.inner.digits.log_basis);
            let g_fold = gadget(fold_depth, group.log_basis_open());
            for unit in layout.units_for_group(group_index)? {
                for claim in 0..claims {
                    for block in unit.global_block_range() {
                        let challenge = claim * blocks + block;
                        let (slice, local_block) = slices.block_coordinates(block)?;
                        for (digit, &gadget) in g_open.iter().enumerate() {
                            for subcolumn in 0..subcolumns {
                                let start = unit.e_coefficient_index(
                                    dd, claims, open_depth, claim, block, subcolumn, digit, 0,
                                )?;
                                let column = d_offsets[group_index]
                                    + (challenge * subcolumns + subcolumn) * open_depth
                                    + digit;
                                add(start, dd, 0, projected_d[column], SetupMatrix)?;
                                if trace {
                                    add(
                                        start,
                                        dd,
                                        subcolumn * dd,
                                        consistency * gadget * c[challenge],
                                        Constraint,
                                    )?;
                                }
                            }
                        }
                        for (row, &a_weight) in a_weights.iter().enumerate() {
                            for (digit, &gadget) in g_commit.iter().enumerate() {
                                for subcolumn in 0..da / db {
                                    let start = unit.t_coefficient_index(
                                        da,
                                        db,
                                        claims,
                                        na,
                                        commit_depth,
                                        claim,
                                        block,
                                        row,
                                        subcolumn,
                                        digit,
                                        0,
                                    )?;
                                    let column = (((claim * slices.max_blocks_per_slice()
                                        + local_block)
                                        * na
                                        + row)
                                        * (da / db)
                                        + subcolumn)
                                        * commit_depth
                                        + digit;
                                    add(start, db, 0, projected_b[slice][column], SetupMatrix)?;
                                    add(
                                        start,
                                        db,
                                        subcolumn * db,
                                        a_weight * gadget * c[challenge],
                                        Constraint,
                                    )?;
                                }
                            }
                        }
                    }
                }
                for position in 0..positions {
                    for (witness_digit, &inner_gadget) in g_inner.iter().enumerate() {
                        let open = if trace {
                            instance
                                .group_ring_multiplier_point(group_index)?
                                .eval_position_at::<F>(position, &alpha_a)?
                        } else {
                            F::zero()
                        };
                        for (fold_digit, &fold_gadget) in g_fold.iter().enumerate() {
                            let start = unit.z_coefficient_index(
                                da,
                                positions,
                                inner_depth,
                                fold_depth,
                                position,
                                witness_digit,
                                fold_digit,
                                0,
                            )?;
                            add(
                                start,
                                da,
                                0,
                                -fold_gadget * projected_a[position * inner_depth + witness_digit],
                                SetupMatrix,
                            )?;
                            add(
                                start,
                                da,
                                0,
                                -fold_gadget * consistency * inner_gadget * open,
                                Constraint,
                            )?;
                        }
                    }
                }
            }
        }
        let depth = layout
            .quotient_depth()
            .ok_or(Error::Shape("quotient depth missing"))?;
        let g = akita_params::gadget_row_scalars::<F>(depth, lp.open().digits.log_basis);
        for (row_index, ((family, _row), &weight)) in families
            .iter()
            .zip(layout.r_rows())
            .zip(&row_weights)
            .enumerate()
        {
            if matches!(
                family,
                Row::CompressionF { .. }
                    | Row::CompressionH { .. }
                    | Row::Consistency {
                        opening_method: akita_params::OpeningMethod::SubringCoefficientPacking { .. },
                        ..
                    }
            ) {
                continue;
            }
            if family.geometry().coordinate_plane_count() != 1 {
                return Err(Error::Shape("extension relation not supported"));
            }
            let width = family.geometry().polynomial_modulus_dimension();
            for (digit, &gadget) in g.iter().enumerate() {
                add(
                    layout.r_coefficient_index(row_index, digit, 0, 0)?,
                    width,
                    0,
                    -weight * (power(width) + F::one()) * gadget,
                    Constraint,
                )?;
            }
        }
        let compression = if lp.payload_mode.is_compressed() {
            Some(self.compression_weights(setup, &inputs)?)
        } else {
            None
        };
        let packing =
            self.packing_linear_weights(akita_types::CoefficientPackingBatchSemanticInputs {
                level_params: inputs.level_params,
                opening_batch: inputs.opening_batch,
                relation_plan: inputs.relation_plan,
                relation: inputs.relation,
                prepared_points: inputs.prepared_points,
                alpha: inputs.alpha,
                tau1: inputs.tau1,
                claim_coefficients: inputs.claim_coefficients,
            })?;
        let ordinary = self.packing_weights(inputs, &events)?;
        let mut result = vec![ordinary, packing];
        result.extend(compression);
        Ok(result)
    }
    /// The two non-power packing addends: direct scalar opening and Z consistency.
    /// Only their E/Z support is stored; padding and all unrelated slots stay virtual.
    pub fn packing_linear_weights(
        &self,
        inputs: akita_types::CoefficientPackingBatchSemanticInputs<'_, '_, '_, F, F>,
    ) -> Result<Column> {
        let plan = inputs.relation_plan;
        let semantics = akita_types::prepare_coefficient_packing_batch_semantics(inputs)?;
        let mut entries = Vec::new();
        for group in semantics.groups() {
            let geometry = group.geometry();
            if geometry.extension_degree() != 1 {
                return Err(Error::Shape("packing extension differs from GPU field"));
            }
            let tables =
                akita_types::SubringCoefficientPackingTables::new(group.prepared_point().clone())?;
            let (da, dd) = (geometry.a_ring_dimension(), group.d_d());
            let mut direct = Vec::new();
            for &basis in group.basis() {
                direct.extend(tables.tail_weights().iter().map(|&x| basis * x));
            }
            let mut z = vec![F::zero(); da];
            for (low, &weight) in tables.packing_weights().iter().enumerate() {
                for (coefficient, &power) in group.alpha_powers().iter().enumerate() {
                    z[geometry.a_ring_coefficient_index(low, coefficient)?] = weight * power;
                }
            }
            for unit in group.witness_units() {
                for (claim, &weight) in group.group_claim_coefficients().iter().enumerate() {
                    for block in unit.global_block_range() {
                        for (digit, &gadget) in group.opening_gadget().iter().enumerate() {
                            let scalar = group.scalar_claim_weight()
                                * weight
                                * tables.live_block_weights()[block]
                                * gadget;
                            for (subcolumn, source) in direct.chunks_exact(dd).enumerate() {
                                let start = unit.e_coefficient_index(
                                    dd,
                                    group.group_claim_coefficients().len(),
                                    group.num_digits_open(),
                                    claim,
                                    block,
                                    subcolumn,
                                    digit,
                                    0,
                                )?;
                                entries.extend(
                                    source
                                        .iter()
                                        .enumerate()
                                        .map(|(i, &x)| (start + i, scalar * x)),
                                );
                            }
                        }
                    }
                }
                for (position, &weight) in tables.position_weights().iter().enumerate() {
                    for (witness_digit, &inner) in group.witness_gadget().iter().enumerate() {
                        for (fold_digit, &fold) in group.fold_gadget().iter().enumerate() {
                            let start = unit.z_coefficient_index(
                                da,
                                tables.position_weights().len(),
                                group.witness_gadget().len(),
                                group.fold_gadget().len(),
                                position,
                                witness_digit,
                                fold_digit,
                                0,
                            )?;
                            let scalar = -group.consistency_weight() * weight * inner * fold;
                            entries.extend(
                                z.iter().enumerate().map(|(i, &x)| (start + i, scalar * x)),
                            );
                        }
                    }
                }
            }
        }
        self.sparse_relation_weights(plan, &entries)
    }
    /// Power-event portion of native packing constraints, including quotient rows.
    /// packing_linear_weights supplies the Z and direct scalar-opening addends.
    /// A/B/D, compression and physical-norm contributions remain separate.
    pub fn packing_weights(
        &self,
        inputs: akita_types::CoefficientPackingBatchSemanticInputs<'_, '_, '_, F, F>,
        additional_events: &[akita_types::RelationWeightEvent<F>],
    ) -> Result<Column> {
        let (plan, alpha) = (inputs.relation_plan, inputs.alpha);
        let semantics = akita_types::prepare_coefficient_packing_batch_semantics(inputs)?;
        let mut events = additional_events.to_vec();
        for group in semantics.groups() {
            events.extend(akita_types::coefficient_packing_relation_events::<F, F>(
                group,
            )?);
        }
        self.relation_power_weights(plan, alpha, &events)
    }
    /// Compile native quotient-lift events without a padded field table.
    /// The caller supplies the complete event set from the transcript-bound
    /// relation. This does not stand in for reduced-evaluation weights.
    pub fn relation_power_weights(
        &self,
        plan: &akita_types::RelationRangeImagePlan,
        alpha: F,
        events: &[akita_types::RelationWeightEvent<F>],
    ) -> Result<Column> {
        if !matches!(
            plan.witness_layout().relation_quotient_layout(),
            akita_params::RelationQuotientLayout::QuotientLift { .. }
        ) {
            return Err(Error::Shape("power weights require quotient lifting"));
        }
        let n = plan.digit_witness_domain().domain_len();
        Self::size(n)?;
        let block = plan
            .relation_address_geometry()
            .relation_coefficient_block_len();
        if !block.is_power_of_two() || !n.is_multiple_of(block) {
            return Err(Error::Shape("unaligned power relation geometry"));
        }
        let mut lanes = vec![F::zero(); n / block];
        let power = |mut exponent: usize| {
            let (mut result, mut base) = (F::one(), alpha);
            while exponent != 0 {
                if exponent & 1 != 0 {
                    result *= base;
                }
                base *= base;
                exponent >>= 1;
            }
            result
        };
        let stride = power(block);
        for event in events {
            let range = event.physical_coefficients();
            if range.start >= range.end
                || range.end > plan.witness_layout().live_coeff_len()
                || !range.start.is_multiple_of(block)
                || !range.len().is_multiple_of(block)
                || event
                    .alpha_exponent_start()
                    .checked_add(range.len())
                    .is_none()
            {
                return Err(Error::Shape("relation event exceeds aligned live witness"));
            }
            let mut scalar = event.scalar() * power(event.alpha_exponent_start());
            for lane in &mut lanes[range.start / block..range.end / block] {
                *lane += scalar;
                scalar *= stride;
            }
        }
        let mut values = Vec::with_capacity(block + lanes.len());
        let mut coefficient = F::one();
        for _ in 0..block {
            values.push(coefficient);
            coefficient *= alpha;
        }
        values.extend(lanes);
        let mut column = self.column(
            DeviceBuffer::from_slice(&self.device, bytemuck::cast_slice(&values))?,
            37,
            n,
            0,
        )?;
        column.meta.reserved = Self::size(block)?;
        Ok(column)
    }

    /// Zero suffixes share the physical prefix allocation. Folding retains
    /// only the live prefix instead of allocating a full padded field table.
    pub fn zero_extend(&self, source: &Column, len: usize) -> Result<Column> {
        self.same(source)?;
        if source.meta.kind != 0 || source.meta.base_round != 0 || len < source.len() {
            return Err(Error::Shape("invalid zero-extended field table"));
        }
        let mut view = source.clone();
        view.meta.kind = 29;
        view.meta.period = source.len() as u32;
        view.meta.len = Self::size(len)?;
        Ok(view)
    }
    /// Native direct physical-L2 equation fused with the final range leaf.
    /// Stage 2 must still bind the virtual response to its Z digit addresses.
    /// The protocol caller binds the norm claim before sampling norm_merge.
    pub fn digit_range_norm<'a>(
        &'a self,
        digits: &Column,
        response: &Column,
        plan: akita_params::DigitRangePlan,
        tau: &[F],
        weights: &[F],
        norm_merge: F,
    ) -> Result<Sumcheck<'a>> {
        self.same(response)?;
        if response.len() != digits.len()
            || response.meta.base_round != 0
            || !matches!(response.meta.kind, 0 | 29)
        {
            return Err(Error::Shape(
                "physical response domain differs from range domain",
            ));
        }
        let mut kernel = self
            .digit_range_stage(
                digits,
                plan,
                plan.product_stage_arities().len(),
                tau,
                weights,
            )?
            .kernel;
        // EqSumcheck omits the current equality factor. This is the native
        // standard fused range/norm sumcheck, so its degree includes it.
        kernel.degree += 1;
        let index = kernel.columns.len();
        kernel.columns.push(response.clone());
        kernel.terms.push(Term::new(norm_merge, &[index, index])?);
        kernel.term_buffer = DeviceBuffer::from_slice(&self.device, &kernel.terms)?;
        Ok(kernel)
    }
    /// Public linear weights that bind a direct physical response evaluation
    /// back to its Z digit slots. Only split equality factors and native
    /// segment descriptors are uploaded, never an expanded weight vector.
    pub fn response_weights(
        &self,
        layout: &akita_params::WitnessLayout,
        p: OpeningParameters,
        point: &[F],
    ) -> Result<Column> {
        layout
            .validate_internal_ranges()
            .map_err(|_| Error::Shape("invalid response witness layout"))?;
        if point.len() > 30
            || !(4..=1024).contains(&p.degree)
            || !p.degree.is_power_of_two()
            || !(2..=8).contains(&p.bits)
            || p.depth == 0
            || p.depth > 129
            || layout.live_coeff_len() > 1usize << point.len()
        {
            return Err(Error::Shape("invalid physical response weights"));
        }
        let mut words = vec![0u32; 8];
        let mut physical = 0usize;
        let stride = p.depth * p.degree;
        for unit in layout.units() {
            let z = unit.z_range();
            if unit.group_index() != 0 || !z.len().is_multiple_of(stride) {
                return Err(Error::Shape("response Z is not a scalar digit grid"));
            }
            words.extend([z.start as u32, z.len() as u32, physical as u32, 0]);
            physical += z.len() / p.depth;
        }
        if physical == 0 || physical > 1usize << point.len() {
            return Err(Error::Shape("physical response exceeds evaluation domain"));
        }
        let split = point.len().min(7);
        let low: Vec<_> = point[..split].iter().rev().copied().collect();
        let high: Vec<_> = point[split..].iter().rev().copied().collect();
        let mut factors = jolt_poly::EqPolynomial::<F>::evals(&low, None);
        factors.extend(jolt_poly::EqPolynomial::<F>::evals(&high, None));
        let mut power = F::one();
        let base = F::from_u64(1u64 << p.bits);
        for _ in 0..p.depth {
            factors.push(power);
            power *= base;
        }
        words[..8].copy_from_slice(&[
            layout.units().len() as u32,
            p.degree as u32,
            p.depth as u32,
            1u32 << split,
            1u32 << (point.len() - split),
            0,
            0,
            0,
        ]);
        let offset = words.len() / 4;
        words.extend_from_slice(bytemuck::cast_slice(&factors));
        let mut column = self.column(
            DeviceBuffer::from_slice(&self.device, &words)?,
            30,
            1usize << point.len(),
            0,
        )?;
        column.meta.reserved = offset as u32;
        Ok(column)
    }
    /// Canonical degree-one subring coefficient packing required by Akita's
    /// leading folds. Public axis splits are supplied by Akita, not inferred
    /// from model tensor dimensions. Partial coordinates are then decomposed
    /// at the independently scheduled opening-ring degree.
    pub fn prepare_packed_opening(
        &self,
        source: &Column,
        point: &[F],
        p: OpeningParameters,
        subring: usize,
        opening_degree: usize,
    ) -> Result<OpeningTrace> {
        self.same(source)?;
        if !matches!(source.meta.kind, 1 | 2 | 34 | 35)
            || source.meta.base_round != 0
            || !p.degree.is_power_of_two()
            || !(4..=1024).contains(&p.degree)
            || (matches!(source.meta.kind, 2 | 35) && source.len() < p.degree)
            || !p.positions.is_power_of_two()
            || !opening_degree.is_power_of_two()
            || opening_degree < 4
            || !subring.is_multiple_of(opening_degree)
        {
            return Err(Error::Shape(
                "invalid packed opening source or role projection",
            ));
        }
        let geometry =
            akita_params::SubringCoefficientPackingGeometry::try_new(1, p.degree, subring)
                .map_err(|e| Error::Protocol(e.to_string()))?;
        let prepared = akita_types::PreparedSubringCoefficientPackingPoint::new(
            geometry,
            akita_params::BasisMode::Lagrange,
            source.len().div_ceil(p.degree),
            p.positions,
            source.len().next_power_of_two().ilog2() as usize,
            point,
        )
        .map_err(|e| Error::Protocol(e.to_string()))?;
        let span = p
            .positions
            .checked_mul(p.degree)
            .ok_or(Error::Shape("packed opening extent overflow"))?;
        let padded = self.extend_compact(source, source.len().max(span).next_power_of_two())?;
        let positions = self.contract(&padded, p.degree, prepared.position_point())?;
        let mut rows = self.contract(&positions, 1, prepared.packing_point())?;
        if rows.meta.kind != 0 {
            rows = self.linear(&rows, &rows, F::one(), F::zero())?;
        }
        let folded = self.contract(&rows, subring, prepared.block_point())?;
        rows.meta.len = Self::size(prepared.num_live_blocks() * subring)?;
        let value = self.contract(&folded, 1, prepared.tail_point())?;
        let evaluation = self.public_values(&value)?[0];
        let digits = self.digit_planes(&rows, p.bits, p.depth, opening_degree)?;
        Ok(OpeningTrace {
            rows,
            folded,
            evaluation,
            digits,
        })
    }
    pub fn compact_slice(&self, source: &Column, range: Range<usize>) -> Result<Column> {
        self.same(source)?;
        if !matches!(source.meta.kind, 1 | 2)
            || source.meta.base_round != 0
            || range.is_empty()
            || range.end > source.len()
        {
            return Err(Error::Shape("invalid compact source slice"));
        }
        let mut view = source.clone();
        view.meta.kind = if source.meta.kind == 1 { 34 } else { 35 };
        view.meta.len = Self::size(range.len())?;
        view.meta.reserved = range.len() as u32;
        view.meta.period = range.start as u32;
        Ok(view)
    }
    fn extend_compact(&self, source: &Column, len: usize) -> Result<Column> {
        self.same(source)?;
        if !matches!(source.meta.kind, 1 | 2 | 34 | 35)
            || source.meta.base_round != 0
            || len < source.len()
        {
            return Err(Error::Shape("invalid compact zero padding"));
        }
        if len == source.len() {
            return Ok(source.clone());
        }
        let mut view = source.clone();
        if matches!(source.meta.kind, 34 | 35) {
            view.meta.len = Self::size(len)?;
            return Ok(view);
        }
        view.meta.kind = 31;
        view.meta.reserved = source.meta.kind;
        view.meta.period = source.len() as u32;
        view.meta.len = Self::size(len)?;
        Ok(view)
    }
    /// Prepare every Z/E/T body segment for one native commitment group.
    /// Compression and quotient tails are separate mandatory layout segments.
    pub fn prepare_group(&self, input: GroupOpening<'_>) -> Result<GroupWitness> {
        let group = input
            .fold
            .groups()
            .get(input.group)
            .ok_or(Error::Shape("opening group missing from fold"))?;
        let claims = group.profile.group.num_polynomials();
        let blocks = group.num_live_blocks();
        let d_a = group.profile.inner.matrix.ring_dimension();
        let d_d = input.fold.open().matrix.ring_dimension();
        let p = input.response.opening;
        if input.challenges.num_claims() != claims
            || input.challenges.num_live_blocks_per_claim() != blocks
            || !input.source.len().is_multiple_of(claims)
            || group.num_digits_inner() != 1
            || p.degree != d_a
            || p.positions != group.num_positions_per_block()
            || p.bits != group.log_basis_open()
            || p.depth != group.num_digits_fold()
        {
            return Err(Error::Shape("group opening differs from native geometry"));
        }
        let live = input.source.len() / claims;
        let opening = OpeningParameters {
            depth: group.num_digits_open(),
            ..p
        };
        let mut openings = Vec::with_capacity(claims);
        let (subring, packing) = match group.opening_method() {
            akita_params::OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension: s,
            } => (s, true),
            akita_params::OpeningMethod::EvaluationTrace => (d_a, false),
        };
        for claim in 0..claims {
            let source = self.compact_slice(input.source, claim * live..(claim + 1) * live)?;
            openings.push(if packing {
                self.prepare_packed_opening(&source, input.point, opening, subring, d_d)?
            } else {
                self.prepare_opening(&source, input.point, opening, d_d)?
            });
        }
        let mut responses = Vec::new();
        let mut norm = 0u128;
        for unit in input.plan.witness_layout().units_for_group(input.group)? {
            let response = self.fold_response_chunk(
                input.source,
                input.challenges,
                subring,
                input.response,
                unit.global_block_range(),
            )?;
            if response.digits.len() != unit.z_range().len() {
                return Err(Error::Shape("Z response differs from native witness unit"));
            }
            norm = norm
                .checked_add(response.norm)
                .filter(|&v| v <= input.response.norm_cap)
                .ok_or(Error::Arithmetic(
                    "combined chunk norm exceeds scheduled cap",
                ))?;
            responses.push(response);
        }
        Ok(GroupWitness {
            group: input.group,
            openings,
            responses,
            blocks,
            norm,
        })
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

    /// Freeze this fold's A/B and optional compression transforms from the
    /// admitted descriptor. Public setup is separate from private execution.
    pub fn commitment_keys(&self, plan: &AkitaPlan, level: usize) -> Result<CommitmentKeys> {
        let fold = plan.fold(level)?;
        let lp = &fold.params;
        let profile = lp.final_group().profile;
        let polynomials = profile.group.num_polynomials();
        let slices = lp.validate_commitment_request(level, polynomials)?;
        if lp.inner().digits.num_digits != 1 {
            return Err(Error::Shape(
                "scheduled witness must already be in signed digits",
            ));
        }
        let make_key = |rows: usize, columns: usize, degree: usize| -> Result<RingKey> {
            let public = public_matrix(&plan.descriptor, rows, columns, degree)?;
            self.ring_key(public.as_field_slice(), rows, columns, degree)
        };
        let inner = lp.inner().matrix;
        let outer = lp.outer().matrix;
        let compression = if lp.payload_mode.is_compressed() {
            let chain = profile
                .try_outer_compression_plan()?
                .ok_or(Error::Shape("native compression plan missing"))?;
            let keys = self.compression_keys(&chain, &plan.descriptor, lp.ring_relation_mode)?;
            Some((chain, keys))
        } else {
            None
        };
        let len = if level == 0 {
            (1usize << profile.group.num_vars()) * polynomials
        } else {
            fold.input_witness_len
        };
        let padded_len =
            lp.blocks().live_blocks * inner.input_width() * inner.ring_dimension() * polynomials;
        if padded_len < len || (polynomials > 1 && padded_len != len) {
            return Err(Error::Shape("unsupported per-polynomial source padding"));
        }
        Ok(CommitmentKeys {
            inner: make_key(
                inner.output_rank(),
                inner.input_width(),
                inner.ring_dimension(),
            )?,
            outer: make_key(
                outer.output_rank(),
                outer.input_width(),
                outer.ring_dimension(),
            )?,
            compression,
            slices,
            len,
            padded_len,
            kind: if level == 0 { 2 } else { 1 },
            bits: lp.outer().digits.log_basis,
            depth: lp.outer().digits.num_digits,
        })
    }
    /// Scheduled A, T digits, sliced B and optional compressed payload. A
    /// recursive witness's short last block is zero-extended without a copy.
    pub fn commit_witness(
        &self,
        keys: &CommitmentKeys,
        source: &Column,
    ) -> Result<CommittedWitness> {
        if source.meta.kind != keys.kind || source.len() != keys.len || source.meta.base_round != 0
        {
            return Err(Error::Shape("source differs from admitted commitment"));
        }
        let padded = self.extend_compact(source, keys.padded_len)?;
        let images = self.inner_commit(&keys.inner, &padded)?;
        let digits = self.digit_planes(&images, keys.bits, keys.depth, keys.outer.degree)?;
        let outer = self.sliced_outer_commit(&keys.outer, &digits, &keys.slices)?;
        let compression = keys
            .compression
            .as_ref()
            .map(|(plan, transforms)| self.compression_chain(&outer.root, plan, transforms))
            .transpose()?;
        Ok(CommittedWitness {
            images,
            digits,
            outer,
            compression,
        })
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
        if bits > 30 {
            return Err(Error::Shape("invalid fractional precision"));
        }
        self.project_scaled(input, weights, bias, rows, [bits, 1])
    }
    pub fn project_scaled(
        &self,
        input: &Column,
        weights: &Column,
        bias: &Column,
        rows: usize,
        scale: [u32; 2],
    ) -> Result<Projected> {
        let [bits, factor] = scale;
        self.same(input)?;
        self.same(weights)?;
        self.same(bias)?;
        if rows == 0
            || !input.len().is_multiple_of(rows)
            || bits > 62
            || factor == 0
            || factor > i32::MAX as u32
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
        let rem_kind = if bits <= 32 { 6 } else { 0 };
        let remainder =
            DeviceBuffer::<u32>::zeroed(&self.device, len * if rem_kind == 0 { 4 } else { 1 })?;
        let mut failure = DeviceBuffer::<u32>::zeroed(&self.device, 1)?;
        let params = [rows as u32, width as u32, out as u32, bits, factor, 0];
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
            remainder: self.column(remainder, rem_kind, len, 0)?,
            rows,
            width: out,
            bits,
            factor,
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
            || trace.bits > 62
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
        let kernel = Sumcheck::new(
            self,
            vec![x, w],
            vec![Term::new(F::from_u64(u64::from(trace.factor)), &[0, 1])?],
        )?;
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
            factor: 1,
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
            mix[0] * F::from_u64(u64::from(a.trace.factor)),
            mix[1] * F::from_u64(u64::from(b.trace.factor)),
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
            || !(matches!(source.meta.kind, 0 | 5 | 6 | 20)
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
            || !(matches!(source.meta.kind, 0 | 5 | 6 | 20)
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
    /// LayerNorm/RMSNorm with exact integer statistics and floor divisions.
    /// The normalization denominator is floor(sqrt(variance + epsilon)).
    pub fn normalize(
        &self,
        input: &Column,
        rows: usize,
        bits: u32,
        p: &Normalization,
    ) -> Result<Normalized> {
        self.same(input)?;
        self.same(&p.gain)?;
        self.same(&p.bias)?;
        let width = p.gain.len();
        if rows == 0
            || rows.checked_mul(width) != Some(input.len())
            || p.bias.len() != width
            || bits > 30
            || p.epsilon == 0
            || p.epsilon > i64::MAX as u64
            || [input, &p.gain, &p.bias]
                .iter()
                .any(|c| c.meta.kind != 5 || c.meta.base_round != 0)
        {
            return Err(Error::Shape("invalid normalization parameters"));
        }
        let n = input.len();
        let stats_len = rows
            .checked_mul(9)
            .ok_or(Error::Shape("normalization statistics overflow"))?;
        Self::size(stats_len)?;
        let statistics = self.column(
            DeviceBuffer::<u32>::zeroed(&self.device, stats_len * 4)?,
            0,
            stats_len,
            0,
        )?;
        let output = self.column(DeviceBuffer::<u32>::zeroed(&self.device, n)?, 5, n, 0)?;
        let quotient = self.column(DeviceBuffer::<u32>::zeroed(&self.device, n * 4)?, 0, n, 0)?;
        let division_remainder =
            self.column(DeviceBuffer::<u32>::zeroed(&self.device, n * 4)?, 0, n, 0)?;
        let scale_remainder =
            self.column(DeviceBuffer::<u32>::zeroed(&self.device, n)?, 6, n, 0)?;
        let mut failure = DeviceBuffer::<u32>::zeroed(&self.device, 1)?;
        let params = [
            rows as u32,
            width as u32,
            bits,
            u32::from(p.centered),
            p.epsilon as u32,
            (p.epsilon >> 32) as u32,
            0,
            0,
        ];
        let mut batch = Batch::new(&self.device)?;
        unsafe {
            // One group per row reduces sums and exact squared magnitudes.
            batch.dispatch_unchecked(
                self.library.pipeline("norm_statistics")?,
                &[
                    Binding::buffer(input.words.as_ref()),
                    Binding::buffer(statistics.words.as_ref()),
                    Binding::value(&params),
                ],
                Grid::linear(rows * THREADS, THREADS),
            )?;
            batch.dispatch_unchecked(
                self.library.pipeline("normalize_integer")?,
                &[
                    Binding::buffer(input.words.as_ref()),
                    Binding::buffer(p.gain.words.as_ref()),
                    Binding::buffer(p.bias.words.as_ref()),
                    Binding::buffer(statistics.words.as_ref()),
                    Binding::buffer(output.words.as_ref()),
                    Binding::buffer(quotient.words.as_ref()),
                    Binding::buffer(division_remainder.words.as_ref()),
                    Binding::buffer(scale_remainder.words.as_ref()),
                    Binding::buffer(&failure),
                    Binding::value(&params),
                ],
                Grid::linear(n, THREADS),
            )?;
        }
        self.submit(batch, 2)?;
        self.inspected(4);
        if failure.read()?[0] != 0 {
            return Err(Error::Arithmetic("normalization exceeds i32"));
        }
        Ok(Normalized {
            output,
            quotient,
            division_remainder,
            scale_remainder,
            statistics,
            rows,
            width,
            bits,
        })
    }
    /// A narrow row statistic is constant along the low feature variables.
    pub fn repeat_rows(&self, values: &Column, width: usize) -> Result<Column> {
        self.same(values)?;
        if values.meta.kind != 0
            || values.meta.base_round != 0
            || values.meta.reserved != 0
            || !width.is_power_of_two()
        {
            return Err(Error::Shape("invalid repeated row statistics"));
        }
        let mut view = values.clone();
        view.meta.len = Self::size(
            values
                .len()
                .checked_mul(width)
                .ok_or(Error::Shape("row broadcast overflow"))?,
        )?;
        view.meta.kind = 19;
        view.meta.period = width as u32;
        Ok(view)
    }
    /// A feature vector is shared by all token rows. Only its unique prefix
    /// is folded, retaining a single scalar after feature variables are bound.
    pub fn repeat_columns(&self, values: &Column, rows: usize) -> Result<Column> {
        self.same(values)?;
        if !matches!(values.meta.kind, 0 | 5 | 6)
            || values.meta.base_round != 0
            || values.meta.reserved != 0
            || !values.len().is_power_of_two()
            || !rows.is_power_of_two()
        {
            return Err(Error::Shape("invalid repeated feature values"));
        }
        let mut view = values.clone();
        view.meta.len = Self::size(
            values
                .len()
                .checked_mul(rows)
                .ok_or(Error::Shape("feature broadcast overflow"))?,
        )?;
        view.meta.period = values.len() as u32;
        view.meta.kind = if values.meta.kind == 0 {
            21
        } else if values.meta.kind == 5 {
            22
        } else {
            23
        };
        Ok(view)
    }
    pub fn normalization_statistic(&self, trace: &Normalized, column: usize) -> Result<Column> {
        if column >= 9 || trace.rows.checked_mul(9) != Some(trace.statistics.len()) {
            return Err(Error::Shape("invalid row statistic"));
        }
        let mut view = self.pad(&trace.statistics, trace.rows, 9)?;
        view.meta.kind = 20;
        view.meta.len = trace.rows.next_power_of_two() as u32;
        view.meta.period = 16;
        view.meta.reserved = column as u32;
        Ok(view)
    }
    fn repeated_statistic(&self, trace: &Normalized, column: usize) -> Result<Column> {
        let mut view = self.normalization_statistic(trace, column)?;
        view.meta.kind = 19;
        view.meta.reserved = (view.meta.period << 16) | column as u32;
        view.meta.period = trace.width.next_power_of_two() as u32;
        view.meta.len = Self::size(
            trace
                .rows
                .next_power_of_two()
                .checked_mul(view.meta.period as usize)
                .ok_or(Error::Shape("normalization broadcast overflow"))?,
        )?;
        Ok(view)
    }
    /// Reverse output scaling and division through the same resident tensor.
    /// Quotient, remainder and statistics claims must close through range
    /// witnesses; this arithmetic reduction alone does not authenticate them.
    pub fn normalization_sumcheck<'a>(
        &'a self,
        input: &Column,
        trace: &Normalized,
        p: &Normalization,
        point: &[F],
        spot: &[F],
        mix: F,
    ) -> Result<Sumcheck<'a>> {
        let cols = trace.width;
        let rows = trace.rows;
        if !rows.is_power_of_two()
            || point.len() != rows.ilog2() as usize + cols.next_power_of_two().ilog2() as usize
            || spot.len() != point.len()
            || input.len() != rows * cols
            || trace.bits > 30
        {
            return Err(Error::Shape("invalid normalization reverse shape"));
        }
        let pad = |c: &Column| self.pad(c, rows, cols);
        let gain = self.repeat_columns(&self.pad(&p.gain, 1, cols)?, rows)?;
        let bias = self.repeat_columns(&self.pad(&p.bias, 1, cols)?, rows)?;
        let columns = vec![
            pad(input)?,
            pad(&trace.quotient)?,
            gain,
            bias,
            pad(&trace.scale_remainder)?,
            self.repeated_statistic(trace, 3)?,
            self.repeated_statistic(trace, 6)?,
            pad(&trace.division_remainder)?,
            self.equality(point)?,
            self.equality(spot)?,
            self.shape_mask(rows, cols)?,
        ];
        let scale = F::from_u64(1u64 << trace.bits);
        let inverse = scale
            .inverse()
            .ok_or(Error::Arithmetic("invalid normalization scale"))?;
        let terms = vec![
            Term::new(inverse, &[1, 2, 8])?,
            Term::new(-inverse, &[4, 8])?,
            Term::new(F::one(), &[3, 8, 10])?,
            Term::new(mix * scale, &[0, 9])?,
            Term::new(-mix * scale, &[6, 9, 10])?,
            Term::new(-mix, &[1, 5, 9])?,
            Term::new(-mix, &[7, 9])?,
        ];
        Sumcheck::new(self, columns, terms)
    }
    /// Row mean/variance and floor-sqrt identities are independent equations,
    /// mixed after their one-hot witness commitments. All row/cell statistics
    /// are broadcasts rather than expanded private tensors.
    pub fn normalization_moments<'a>(
        &'a self,
        input: &Column,
        trace: &Normalized,
        p: &Normalization,
        row_point: &[F],
        mix: [F; 2],
    ) -> Result<Sumcheck<'a>> {
        let (rows, cols) = (trace.rows, trace.width);
        let stride = cols.next_power_of_two();
        if !rows.is_power_of_two()
            || row_point.len() != rows.ilog2() as usize
            || input.len() != rows * cols
        {
            return Err(Error::Shape("invalid normalization moments"));
        }
        let half = F::from_u64(2)
            .inverse()
            .ok_or(Error::Arithmetic("field has no half"))?;
        let mut all = vec![half; stride.ilog2() as usize];
        all.extend_from_slice(row_point);
        let mut first = vec![F::zero(); stride.ilog2() as usize];
        first.extend_from_slice(row_point);
        let columns = vec![
            self.pad(input, rows, cols)?,
            self.repeated_statistic(trace, 6)?,
            self.repeated_statistic(trace, 0)?,
            self.repeated_statistic(trace, 1)?,
            self.repeated_statistic(trace, 7)?,
            self.repeated_statistic(trace, 3)?,
            self.repeated_statistic(trace, 4)?,
            self.shape_mask(rows, cols)?,
            self.equality(&all)?,
            self.equality(&first)?,
        ];
        let s = F::from_u64(stride as u64);
        let n = F::from_u64(cols as u64);
        let mut terms = vec![
            Term::new(s, &[0, 0, 7, 8])?,
            Term::new(-(s + s), &[0, 1, 7, 8])?,
            Term::new(s, &[1, 1, 7, 8])?,
            Term::new(-n, &[2, 9])?,
            Term::new(n * F::from_u64(p.epsilon), &[9])?,
            Term::new(-F::one(), &[3, 9])?,
            Term::new(mix[1], &[2, 9])?,
            Term::new(-mix[1], &[5, 5, 9])?,
            Term::new(-mix[1], &[6, 9])?,
        ];
        if p.centered {
            terms.extend([
                Term::new(mix[0] * s, &[0, 7, 8])?,
                Term::new(-mix[0] * n, &[1, 9])?,
                Term::new(-mix[0], &[4, 9])?,
            ]);
        } else {
            terms.push(Term::new(mix[0], &[1, 9])?);
        }
        Sumcheck::new(self, columns, terms)
    }
    pub fn model_rows(
        &self,
        source: &Column,
        start: usize,
        rows: usize,
        width: usize,
    ) -> Result<Column> {
        self.same(source)?;
        let begin = start
            .checked_mul(width)
            .ok_or(Error::Shape("model slice overflow"))?;
        let len = rows
            .checked_mul(width)
            .ok_or(Error::Shape("model slice overflow"))?;
        if source.meta.kind != 5
            || source.meta.base_round != 0
            || begin.checked_add(len).is_none_or(|end| end > source.len())
        {
            return Err(Error::Shape("invalid model row slice"));
        }
        if begin == 0 {
            let mut view = source.clone();
            view.meta.len = Self::size(len)?;
            return Ok(view);
        }
        Self::size(len)?;
        let output = DeviceBuffer::<u32>::zeroed(&self.device, len)?;
        let params = [begin as u32, len as u32];
        self.dispatch(
            "copy_model_rows",
            &[
                Binding::buffer(source.words.as_ref()),
                Binding::buffer(&output),
                Binding::value(&params),
            ],
            len,
            THREADS,
        )?;
        self.column(output, 5, len, 0)
    }
    pub fn transpose(&self, source: &Column, rows: usize, width: usize) -> Result<Column> {
        self.same(source)?;
        if source.meta.kind != 5
            || source.meta.base_round != 0
            || rows.checked_mul(width) != Some(source.len())
        {
            return Err(Error::Shape("invalid integer transpose"));
        }
        let output = DeviceBuffer::<u32>::zeroed(&self.device, source.len())?;
        let params = [rows as u32, width as u32];
        self.dispatch(
            "transpose_integer",
            &[
                Binding::buffer(source.words.as_ref()),
                Binding::buffer(&output),
                Binding::value(&params),
            ],
            source.len(),
            THREADS,
        )?;
        self.column(output, 5, source.len(), 0)
    }
    pub fn softmax_tables(
        &self,
        probabilities: &[i32],
        sums: &[i32],
        limit: i32,
    ) -> Result<SoftmaxTables> {
        let n = sums.len();
        if n < 2
            || !n.is_power_of_two()
            || probabilities.len() != n
            || !(1..i32::MAX).contains(&limit)
            || sums.iter().chain(probabilities).any(|&v| v < 0)
            || sums.windows(2).any(|v| v[0] < v[1])
            || sums[n - 2] != sums[n - 1]
        {
            return Err(Error::Shape("invalid Softmax tables"));
        }
        let previous: Vec<_> = (0..n)
            .map(|i| if i == 0 { limit + 1 } else { sums[i - 1] })
            .collect();
        Ok(SoftmaxTables {
            probabilities: self.integers(probabilities)?,
            sums: self.integers(sums)?,
            previous: self.integers(&previous)?,
            limit,
            last_sum: sums[n - 1],
        })
    }
    pub fn softmax(
        &self,
        scores: &Column,
        rows: usize,
        keys: usize,
        start: usize,
        causal: bool,
        tables: &SoftmaxTables,
    ) -> Result<SoftmaxTrace> {
        self.same(scores)?;
        self.same(&tables.sums)?;
        self.same(&tables.probabilities)?;
        if !rows.is_power_of_two()
            || rows.checked_mul(keys) != Some(scores.len())
            || scores.meta.kind != 5
            || (causal && (!start.is_multiple_of(rows) || start + rows != keys))
            || keys as u128 * tables.last_sum as u128 > tables.limit as u128
        {
            return Err(Error::Shape("invalid Softmax tile"));
        }
        let n = scores.len();
        let probabilities = self.column(DeviceBuffer::<u32>::zeroed(&self.device, n)?, 5, n, 0)?;
        let addresses = self.column(DeviceBuffer::<u32>::zeroed(&self.device, n)?, 6, n, 0)?;
        let statistics = self.column(
            DeviceBuffer::<u32>::zeroed(&self.device, rows * 3 * 4)?,
            0,
            rows * 3,
            0,
        )?;
        let params = [
            rows as u32,
            keys as u32,
            start as u32,
            tables.sums.len() as u32,
            tables.limit as u32,
            u32::from(causal),
            0,
            0,
        ];
        self.dispatch(
            "softmax_integer",
            &[
                Binding::buffer(scores.words.as_ref()),
                Binding::buffer(tables.probabilities.words.as_ref()),
                Binding::buffer(tables.sums.words.as_ref()),
                Binding::buffer(probabilities.words.as_ref()),
                Binding::buffer(addresses.words.as_ref()),
                Binding::buffer(statistics.words.as_ref()),
                Binding::value(&params),
            ],
            rows * THREADS,
            THREADS,
        )?;
        Ok(SoftmaxTrace {
            scores: scores.clone(),
            probabilities,
            addresses,
            statistics,
            rows,
            keys,
            start,
            causal,
        })
    }
    /// FlashProve attn/forward_kernels.cuh processes query chunks against their
    /// shared key/value prefix. A causal tile retains at most rows*prefix scores,
    /// rather than a full attention matrix for all query tokens and heads.
    pub fn attention_tile(
        &self,
        q: &Column,
        k: &Column,
        v: &Column,
        p: AttentionParameters,
        tables: &SoftmaxTables,
    ) -> Result<AttentionTrace> {
        if p.query_start
            .checked_add(p.query_rows)
            .is_none_or(|n| n > p.tokens)
            || q.len() != p.tokens * p.channels
            || k.len() != q.len()
            || v.len() != p.tokens * p.value_width
            || p.bits > 30
        {
            return Err(Error::Shape("invalid attention geometry"));
        }
        let keys = if p.causal {
            p.query_start + p.query_rows
        } else {
            p.tokens
        };
        let query = self.model_rows(q, p.query_start, p.query_rows, p.channels)?;
        let key = self.model_rows(k, 0, keys, p.channels)?;
        let value = self.model_rows(v, 0, keys, p.value_width)?;
        let zero = self.integers(&vec![0; keys])?;
        let score = self.project_scaled(
            &query,
            &key,
            &zero,
            p.query_rows,
            [p.score_shift, p.score_factor],
        )?;
        let softmax = self.softmax(
            &score.output,
            p.query_rows,
            keys,
            p.query_start,
            p.causal,
            tables,
        )?;
        let transposed = self.transpose(&value, keys, p.value_width)?;
        let output = self.project(
            &softmax.probabilities,
            &transposed,
            &self.integers(&vec![0; p.value_width])?,
            p.query_rows,
            p.bits,
        )?;
        Ok(AttentionTrace {
            query,
            key,
            value,
            score,
            softmax,
            transposed,
            output,
        })
    }
    fn broadcast_statistic(
        &self,
        values: &Column,
        rows: usize,
        fields: usize,
        width: usize,
        column: usize,
    ) -> Result<Column> {
        if column >= fields
            || rows.checked_mul(fields) != Some(values.len())
            || !width.is_power_of_two()
        {
            return Err(Error::Shape("invalid broadcast statistic"));
        }
        let mut view = self.pad(values, rows, fields)?;
        view.meta.kind = 19;
        view.meta.period = width as u32;
        view.meta.reserved = ((fields.next_power_of_two() as u32) << 16) | column as u32;
        view.meta.len = Self::size(
            rows.next_power_of_two()
                .checked_mul(width)
                .ok_or(Error::Shape("statistic broadcast overflow"))?,
        )?;
        Ok(view)
    }
    pub fn softmax_witness(
        &self,
        trace: &SoftmaxTrace,
        tables: &SoftmaxTables,
    ) -> Result<SoftmaxWitness> {
        self.same(&trace.scores)?;
        self.same(&trace.addresses)?;
        self.same(&trace.statistics)?;
        self.same(&tables.sums)?;
        if !trace.rows.is_power_of_two()
            || trace.rows.checked_mul(trace.keys) != Some(trace.scores.len())
            || trace.addresses.len() != trace.scores.len()
            || trace.rows.checked_mul(3) != Some(trace.statistics.len())
            || trace.scores.meta.kind != 5
            || trace.addresses.meta.kind != 6
            || trace.statistics.meta.kind != 0
        {
            return Err(Error::Shape("invalid Softmax witness sources"));
        }
        let index = self.pad(&trace.addresses, trace.rows, trace.keys)?;
        let n = index.len();
        let make = |kind, mult| {
            self.column(
                DeviceBuffer::<u32>::zeroed(&self.device, n * mult)?,
                kind,
                n,
                0,
            )
        };
        let probability = make(5, 1)?;
        let current = make(5, 1)?;
        let previous = make(5, 1)?;
        let excess = make(0, 4)?;
        let lookup = [n as u32, tables.sums.len() as u32];
        let params = [
            trace.rows as u32,
            trace.keys as u32,
            trace.start as u32,
            trace.keys.next_power_of_two() as u32,
            u32::from(trace.causal),
            0,
            0,
            0,
        ];
        let mut batch = Batch::new(&self.device)?;
        unsafe {
            batch.dispatch_unchecked(
                self.library.pipeline("softmax_lookup")?,
                &[
                    Binding::buffer(index.words.as_ref()),
                    Binding::buffer(tables.probabilities.words.as_ref()),
                    Binding::buffer(tables.sums.words.as_ref()),
                    Binding::buffer(tables.previous.words.as_ref()),
                    Binding::buffer(probability.words.as_ref()),
                    Binding::buffer(current.words.as_ref()),
                    Binding::buffer(previous.words.as_ref()),
                    Binding::value(&lookup),
                ],
                Grid::linear(n, THREADS),
            )?;
            batch.dispatch_unchecked(
                self.library.pipeline("softmax_excess")?,
                &[
                    Binding::buffer(trace.scores.words.as_ref()),
                    Binding::buffer(trace.addresses.words.as_ref()),
                    Binding::buffer(trace.statistics.words.as_ref()),
                    Binding::buffer(excess.words.as_ref()),
                    Binding::value(&params),
                ],
                Grid::linear(n, THREADS),
            )?;
        }
        self.submit(batch, 2)?;
        Ok(SoftmaxWitness {
            index,
            probability,
            current,
            previous,
            excess,
        })
    }
    pub fn softmax_sumcheck<'a>(
        &'a self,
        trace: &SoftmaxTrace,
        w: &SoftmaxWitness,
        tables: &SoftmaxTables,
        point: &[F],
        spot: &[F],
        mix: [F; 4],
    ) -> Result<Sumcheck<'a>> {
        let stride = trace.keys.next_power_of_two();
        let n = trace.rows * stride;
        let key_bits = stride.ilog2() as usize;
        if !trace.rows.is_power_of_two()
            || point.len() != n.ilog2() as usize
            || spot.len() != point.len()
            || w.index.len() != n
        {
            return Err(Error::Shape("invalid Softmax reduction"));
        }
        let shift = self.broadcast_statistic(&trace.statistics, trace.rows, 3, stride, 0)?;
        let mut below = self.broadcast_statistic(&trace.statistics, trace.rows, 3, 1, 1)?;
        let above = self.broadcast_statistic(&trace.statistics, trace.rows, 3, 1, 2)?;
        below = self.linear(&below, &above, mix[2], -mix[3])?;
        let combined = self.repeat_rows(&below, stride)?;
        let mask = if trace.causal {
            let mut mask = self.column(DeviceBuffer::<u32>::zeroed(&self.device, 1)?, 24, n, 0)?;
            mask.meta.reserved = trace.start as u32;
            mask.meta.period = stride as u32;
            mask
        } else {
            self.shape_mask(trace.rows, trace.keys)?
        };
        let half = F::from_u64(2)
            .inverse()
            .ok_or(Error::Arithmetic("field has no half"))?;
        let mut rows = vec![half; key_bits];
        rows.extend_from_slice(&spot[key_bits..]);
        let columns = vec![
            w.index.clone(),
            w.probability.clone(),
            w.current.clone(),
            w.previous.clone(),
            self.pad(&trace.scores, trace.rows, trace.keys)?,
            shift,
            combined,
            w.excess.clone(),
            mask,
            self.equality(point)?,
            self.equality(spot)?,
            self.equality(&rows)?,
        ];
        let last = F::from_u64((tables.sums.len() - 1) as u64);
        let limit = F::from_i64(i64::from(tables.limit));
        let width = F::from_u64(stride as u64);
        let terms = vec![
            Term::new(F::one(), &[1, 8, 9])?,
            Term::new(mix[0], &[5, 8, 10])?,
            Term::new(-mix[0], &[4, 8, 10])?,
            Term::new(-mix[0], &[0, 8, 10])?,
            Term::new(-mix[0], &[7, 10])?,
            Term::new(mix[1] * last, &[7, 10])?,
            Term::new(-mix[1], &[0, 7, 10])?,
            Term::new(mix[2] * width, &[2, 8, 11])?,
            Term::new(mix[3] * width, &[3, 8, 11])?,
            Term::new(F::one(), &[6, 11])?,
            Term::new(-mix[2] * limit - mix[3] * (limit + F::one()), &[11])?,
        ];
        Sumcheck::new(self, columns, terms)
    }
    /// Public embedding lookup. The verifier can reconstruct this model input
    /// from the same token IDs and public table; no vocabulary commitment.
    pub fn embedding(&self, table: &Column, tokens: &[u32], width: usize) -> Result<Column> {
        self.same(table)?;
        if width == 0
            || table.meta.kind != 5
            || table.meta.base_round != 0
            || !table.len().is_multiple_of(width)
            || tokens.iter().any(|&t| t as usize >= table.len() / width)
        {
            return Err(Error::Shape("invalid public embedding lookup"));
        }
        let len = tokens
            .len()
            .checked_mul(width)
            .ok_or(Error::Shape("embedding extent overflow"))?;
        Self::size(len)?;
        let ids = DeviceBuffer::from_slice(&self.device, tokens)?;
        let output = DeviceBuffer::<u32>::zeroed(&self.device, len)?;
        let params = [tokens.len() as u32, width as u32];
        self.dispatch(
            "embedding_integer",
            &[
                Binding::buffer(table.words.as_ref()),
                Binding::buffer(&ids),
                Binding::buffer(&output),
                Binding::value(&params),
            ],
            len,
            THREADS,
        )?;
        self.column(output, 5, len, 0)
    }
    pub fn rotary(
        &self,
        input: &Column,
        cos: &Column,
        sin: &Column,
        rows: usize,
        bits: u32,
    ) -> Result<Rotated> {
        self.same(input)?;
        self.same(cos)?;
        self.same(sin)?;
        if rows == 0
            || !input.len().is_multiple_of(rows)
            || bits > 30
            || [input, cos, sin]
                .iter()
                .any(|c| c.meta.kind != 5 || c.meta.base_round != 0)
        {
            return Err(Error::Shape("invalid rotary input"));
        }
        let width = input.len() / rows;
        if width < 2
            || !width.is_power_of_two()
            || cos.len() != input.len() / 2
            || sin.len() != cos.len()
        {
            return Err(Error::Shape("invalid rotary tables"));
        }
        let n = input.len();
        let output = DeviceBuffer::<u32>::zeroed(&self.device, n)?;
        let rem = DeviceBuffer::<u32>::zeroed(&self.device, n)?;
        let mut failure = DeviceBuffer::<u32>::zeroed(&self.device, 1)?;
        let params = [rows as u32, width as u32, bits, 0];
        self.dispatch(
            "rotary_integer",
            &[
                Binding::buffer(input.words.as_ref()),
                Binding::buffer(cos.words.as_ref()),
                Binding::buffer(sin.words.as_ref()),
                Binding::buffer(&output),
                Binding::buffer(&rem),
                Binding::buffer(&failure),
                Binding::value(&params),
            ],
            n,
            THREADS,
        )?;
        self.inspected(4);
        if failure.read()?[0] != 0 {
            return Err(Error::Arithmetic("rotary output exceeds i32"));
        }
        Ok(Rotated {
            input: input.clone(),
            cos: cos.clone(),
            sin: sin.clone(),
            output: Projected {
                output: self.column(output, 5, n, 0)?,
                remainder: self.column(rem, 6, n, 0)?,
                rows,
                width,
                bits,
                factor: 1,
            },
        })
    }
    fn head_slice(
        &self,
        source: &Column,
        rows: usize,
        heads: usize,
        head: usize,
        width: usize,
    ) -> Result<Column> {
        self.same(source)?;
        let stride = heads
            .checked_mul(width)
            .ok_or(Error::Shape("head extent overflow"))?;
        if head >= heads
            || rows.checked_mul(stride) != Some(source.len())
            || source.meta.kind != 5
            || source.meta.base_round != 0
        {
            return Err(Error::Shape("invalid head slice"));
        }
        let n = Self::size(
            rows.checked_mul(width)
                .ok_or(Error::Shape("head extent overflow"))?,
        )?;
        let output = DeviceBuffer::<u32>::zeroed(&self.device, n as usize)?;
        self.dispatch(
            "head_slice",
            &[
                Binding::buffer(source.words.as_ref()),
                Binding::buffer(&output),
                Binding::value(&[n, stride as u32, width as u32, (head * width) as u32]),
            ],
            n as usize,
            THREADS,
        )?;
        self.column(output, 5, n as usize, 0)
    }
    /// Literal Qwen3 flow. Trace consumers may write records immediately; this
    /// function retains only the current layer and one Attention query tile.
    /// This executes the model; authenticated reverse proving is separate.
    pub fn qwen3(
        &self,
        model: &Qwen3,
        tokens: &[u32],
        trace: &mut impl Qwen3Recorder,
    ) -> Result<Normalized> {
        let p = &model.parameters;
        let rows = tokens.len();
        let q_width = p
            .query_heads
            .checked_mul(p.head_width)
            .ok_or(Error::Shape("Qwen head extent overflow"))?;
        let kv_width = p
            .kv_heads
            .checked_mul(p.head_width)
            .ok_or(Error::Shape("Qwen head extent overflow"))?;
        if !rows.is_power_of_two()
            || p.hidden == 0
            || p.kv_heads == 0
            || p.query_heads == 0
            || !p.query_heads.is_multiple_of(p.kv_heads)
            || !p.head_width.is_power_of_two()
            || p.head_width < 2
            || !p.query_rows.is_power_of_two()
            || p.bits > 30
            || p.score_shift > 62
            || p.score_factor == 0
            || model.layers.is_empty()
            || !model.embedding.len().is_multiple_of(p.hidden)
            || model.final_norm.gain.len() != p.hidden
            || model.final_norm.centered
            || rows.checked_mul(p.head_width / 2) != Some(model.cosine.len())
            || model.sine.len() != model.cosine.len()
        {
            return Err(Error::Shape("invalid Qwen3 parameters"));
        }
        for w in &model.layers {
            if w.input_norm.gain.len() != p.hidden
                || w.post_norm.gain.len() != p.hidden
                || w.query_norm.gain.len() != p.head_width
                || w.key_norm.gain.len() != p.head_width
                || [&w.input_norm, &w.post_norm, &w.query_norm, &w.key_norm]
                    .iter()
                    .any(|n| n.centered)
                || w.query.bias.len() != q_width
                || w.key.bias.len() != kv_width
                || w.value.bias.len() != kv_width
                || w.output.bias.len() != p.hidden
                || w.mlp.down.bias.len() != p.hidden
                || w.mlp.gate.is_none()
            {
                return Err(Error::Shape("Qwen3 layer disagrees with model geometry"));
            }
        }
        let mut input = self.embedding(&model.embedding, tokens, p.hidden)?;
        for (layer, w) in model.layers.iter().enumerate() {
            let normalized = self.normalize(&input, rows, p.bits, &w.input_norm)?;
            let project =
                |a: &Affine| self.project(&normalized.output, &a.weights, &a.bias, rows, p.bits);
            let query = project(&w.query)?;
            let key = project(&w.key)?;
            let value = project(&w.value)?;
            let n = Self::size(
                rows.checked_mul(q_width)
                    .ok_or(Error::Shape("Qwen attention extent overflow"))?,
            )?;
            let joined = self.column(
                DeviceBuffer::<u32>::zeroed(&self.device, n as usize)?,
                5,
                n as usize,
                0,
            )?;
            let mut keys = Vec::with_capacity(p.kv_heads);
            let mut queries = Vec::with_capacity(p.query_heads);
            for kv in 0..p.kv_heads {
                let k = self.head_slice(&key.output, rows, p.kv_heads, kv, p.head_width)?;
                let k_norm = self.normalize(&k, rows, p.bits, &w.key_norm)?;
                let rotated =
                    self.rotary(&k_norm.output, &model.cosine, &model.sine, rows, p.bits)?;
                let v = self.head_slice(&value.output, rows, p.kv_heads, kv, p.head_width)?;
                for h in kv * (p.query_heads / p.kv_heads)..(kv + 1) * (p.query_heads / p.kv_heads)
                {
                    let q = self.head_slice(&query.output, rows, p.query_heads, h, p.head_width)?;
                    let q_norm = self.normalize(&q, rows, p.bits, &w.query_norm)?;
                    let q_rotated =
                        self.rotary(&q_norm.output, &model.cosine, &model.sine, rows, p.bits)?;
                    let tile = p.query_rows.min(rows);
                    for start in (0..rows).step_by(tile) {
                        let attention = self.attention_tile(
                            &q_rotated.output.output,
                            &rotated.output.output,
                            &v,
                            AttentionParameters {
                                tokens: rows,
                                query_start: start,
                                query_rows: tile,
                                channels: p.head_width,
                                value_width: p.head_width,
                                bits: p.bits,
                                score_shift: p.score_shift,
                                score_factor: p.score_factor,
                                causal: true,
                            },
                            &model.softmax,
                        )?;
                        self.dispatch(
                            "head_store",
                            &[
                                Binding::buffer(attention.output.output.words.as_ref()),
                                Binding::buffer(joined.words.as_ref()),
                                Binding::value(&[
                                    tile as u32,
                                    q_width as u32,
                                    p.head_width as u32,
                                    (h * p.head_width) as u32,
                                    start as u32,
                                ]),
                            ],
                            tile * p.head_width,
                            THREADS,
                        )?;
                        trace.attention(layer, h, start, attention)?;
                    }
                    queries.push(Qwen3Head {
                        normalized: q_norm,
                        rotated: q_rotated,
                    });
                }
                keys.push(Qwen3Head {
                    normalized: k_norm,
                    rotated,
                });
            }
            let projected =
                self.project(&joined, &w.output.weights, &w.output.bias, rows, p.bits)?;
            let residual = self.combine(&input, &projected.output, None)?;
            let post = self.normalize(&residual.output, rows, p.bits, &w.post_norm)?;
            let mlp = self.mlp(&post.output, rows, p.bits, &w.mlp)?;
            let output = self.combine(&residual.output, &mlp.output.output, None)?;
            let next = output.output.clone();
            trace.layer(
                layer,
                Qwen3LayerTrace {
                    input,
                    normalized,
                    query,
                    key,
                    value,
                    queries,
                    keys,
                    joined,
                    projected,
                    residual,
                    post,
                    mlp,
                    output,
                },
            )?;
            input = next;
        }
        self.normalize(&input, rows, p.bits, &model.final_norm)
    }
    pub fn rotary_sumcheck<'a>(
        &'a self,
        trace: &Rotated,
        point: &[F],
        output_claim: F,
    ) -> Result<RotarySumcheck<'a>> {
        let n = trace.input.len();
        let width = trace.output.width;
        if !n.is_power_of_two() || point.len() != n.ilog2() as usize {
            return Err(Error::Shape("invalid rotary evaluation point"));
        }
        let view = |source: &Column, kind| {
            let mut c = source.clone();
            c.meta.kind = kind;
            c.meta.len = n as u32;
            c.meta.period = (width / 2) as u32;
            c
        };
        let mut sign = self.column(DeviceBuffer::<u32>::zeroed(&self.device, 1)?, 27, n, 0)?;
        sign.meta.reserved = width.ilog2() - 1;
        let columns = vec![
            trace.input.clone(),
            view(&trace.input, 26),
            view(&trace.cos, 25),
            view(&trace.sin, 25),
            sign,
            self.equality(point)?,
        ];
        let rem = self.public_values(&self.contract(&trace.output.remainder, 1, point)?)?[0];
        let kernel = Sumcheck::new(
            self,
            columns,
            vec![
                Term::new(F::one(), &[0, 2, 5])?,
                Term::new(F::one(), &[1, 3, 4, 5])?,
            ],
        )?;
        Ok(RotarySumcheck {
            kernel,
            claim: F::from_u64(1u64 << trace.output.bits) * output_claim + rem,
            remainder: rem,
            flipped_bit: width.ilog2() as usize - 1,
        })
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
    /// Proving paths export only their required scalars, not witness arrays.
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
    /// Fill every non-padding segment of the native recursive layout. A
    /// quotient, compression span or Z/E/T segment cannot be silently omitted.
    pub fn assemble_witness(
        &self,
        layout: &akita_params::WitnessLayout,
        domain_len: usize,
        parts: &[DigitPart<'_>],
    ) -> Result<Column> {
        layout
            .validate_internal_ranges()
            .map_err(|_| Error::Shape("invalid native witness partition"))?;
        if domain_len < layout.live_coeff_len() {
            return Err(Error::Shape("native witness exceeds commitment domain"));
        }
        let mut ranges = Vec::new();
        for unit in layout.units() {
            ranges.extend([unit.z_range(), unit.e_range(), unit.t_range()]);
        }
        ranges.extend(layout.r_rows().iter().map(|row| row.range()));
        for layer in layout.compression_layers() {
            ranges.extend(layer.f_spans().iter().map(|(_, span)| span.range()));
            ranges.push(layer.h_span().range());
        }
        ranges.retain(|r| !r.is_empty());
        ranges.sort_unstable_by_key(|r| r.start);
        let mut part = 0;
        for range in ranges {
            let mut cursor = range.start;
            while cursor < range.end {
                let item = parts
                    .get(part)
                    .ok_or(Error::Shape("native witness segment missing"))?;
                if item.destination != cursor
                    || item.range.is_empty()
                    || item.range.len() > range.end - cursor
                {
                    return Err(Error::Shape("native witness segment missing or misplaced"));
                }
                cursor += item.range.len();
                part += 1;
            }
        }
        if part != parts.len() {
            return Err(Error::Shape("unexpected native witness segment"));
        }
        self.assemble_digits(domain_len, parts)
    }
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
                || !matches!(part.source.meta.kind, 1 | 32)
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
                part.source.meta.kind,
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

    pub fn record(
        self,
        program: &mut ProofProgram<'_>,
        claim: &Column,
        site: akita_params::GrindingSite,
    ) -> Result<DeviceReduction> {
        if !self.point.is_empty() || self.pending || self.gram.is_some() {
            return Err(Error::Shape("record requires a fresh model relation"));
        }
        program.sumcheck(self.columns, self.terms, claim, site)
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

    pub fn record(
        self,
        program: &mut ProofProgram<'_>,
        claim: &Column,
        site: akita_params::GrindingSite,
    ) -> Result<DeviceReduction> {
        if !self.kernel.point.is_empty() || self.kernel.pending || self.kernel.gram.is_some() {
            return Err(Error::Shape("record requires a fresh normalized relation"));
        }
        program.record(
            self.kernel.columns,
            self.kernel.terms,
            claim,
            site,
            Some(self.equality),
        )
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
    pub fn terminal_values(&self) -> Result<Vec<F>> {
        let mut values = self.kernel.terminal_values()?;
        values.truncate(self.equality);
        Ok(values)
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
        self.ring_key_mode(matrix, rows, columns, degree, false)
    }
    /// Both reductions of the same ordinary polynomial product are needed
    /// for Akita's quotient-lift relation. Only the public matrix is prepared
    /// on the host; products and quotients stay on the device.
    pub fn relation_key(
        &self,
        matrix: &[F],
        rows: usize,
        columns: usize,
        degree: usize,
    ) -> Result<RelationKey> {
        Ok(RelationKey {
            commitment: self.ring_key(matrix, rows, columns, degree)?,
            cyclic: self.ring_key_mode(matrix, rows, columns, degree, true)?,
        })
    }
    fn ring_key_mode(
        &self,
        matrix: &[F],
        rows: usize,
        columns: usize,
        degree: usize,
        cyclic: bool,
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
                if cyclic { 1 } else { root },
                if cyclic { 1 } else { inv_root },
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
    /// Full-field ring multiplication, not an Ajtai commitment to field data.
    /// Seventeen balanced byte planes keep each CRT convolution within the
    /// existing signed-digit bound. The public key transform is reused.
    pub fn field_ring_product(&self, key: &RingKey, source: &Column) -> Result<Column> {
        self.same(source)?;
        if source.meta.kind != 0
            || source.meta.reserved != 0
            || source.meta.base_round != 0
            || key.degree < 4
            || !source.len().is_multiple_of(key.columns * key.degree)
        {
            return Err(Error::Shape("invalid full-field ring source"));
        }
        let mut planes = self.plane_work(source, 8, 17, key.degree)?;
        // Reinterpret [batch,column,digit,coefficient] as digit batches without
        // copying or repeating the public setup seventeen times.
        let mut view = planes.output.clone();
        view.meta.kind = 36;
        view.meta.reserved = key.degree as u32;
        view.meta.period = key.columns as u32;
        let work = self.commit_work(key, &view)?;
        let len = work.result_len / 17;
        let output = self.column(
            DeviceBuffer::<u32>::zeroed(&self.device, len * 4)?,
            0,
            len,
            0,
        )?;
        let params = [len as u32, (key.rows * key.degree) as u32];
        let mut batch = Batch::new(&self.device)?;
        self.encode_planes(source, &planes, &mut batch)?;
        self.encode_commit(key, &view, &work, &mut batch)?;
        unsafe {
            // One output coefficient per thread. All digit products precede
            // this dispatch in the same ordered command buffer.
            batch.dispatch_unchecked(
                self.library.pipeline("join_ring_planes")?,
                &[
                    Binding::buffer(work.output.words.as_ref()),
                    Binding::buffer(output.words.as_ref()),
                    Binding::value(&params),
                ],
                Grid::linear(len, THREADS),
            )?;
        }
        self.submit(batch, 6)?;
        self.inspected(4);
        if planes.failure.read()?[0] != 0 {
            return Err(Error::Arithmetic("full-field byte decomposition overflow"));
        }
        Ok(output)
    }
    pub fn relation_product(&self, key: &RelationKey, source: &Column) -> Result<RelationProduct> {
        let negative = self.commit_work(&key.commitment, source)?;
        let cyclic = self.commit_work(&key.cyclic, source)?;
        let quotient = self.column(
            DeviceBuffer::<u32>::zeroed(&self.device, negative.result_len * 4)?,
            0,
            negative.result_len,
            0,
        )?;
        let half = F::from_u64(2)
            .inverse()
            .ok_or(Error::Arithmetic("field has no half"))?;
        let scales = Scales { a: half, b: -half };
        let params = [negative.result_len as u32, 0];
        let mut batch = Batch::new(&self.device)?;
        self.encode_commit(&key.commitment, source, &negative, &mut batch)?;
        self.encode_commit(&key.cyclic, source, &cyclic, &mut batch)?;
        unsafe {
            // Pointwise writes are disjoint. Both earlier reductions are
            // complete in this ordered command buffer before their use.
            batch.dispatch_unchecked(
                self.library.pipeline("linear_map")?,
                &[
                    Binding::buffer(cyclic.output.words.as_ref()),
                    Binding::buffer(negative.output.words.as_ref()),
                    Binding::buffer(quotient.words.as_ref()),
                    Binding::value(&cyclic.output.meta),
                    Binding::value(&negative.output.meta),
                    Binding::value(&scales),
                    Binding::value(&params),
                ],
                Grid::linear(negative.result_len, THREADS),
            )?;
        }
        self.submit(batch, 9)?;
        Ok(RelationProduct {
            reduced: negative.output,
            quotient,
        })
    }
    pub fn product_key(
        &self,
        matrix: &[F],
        rows: usize,
        columns: usize,
        degree: usize,
        mode: akita_params::RingRelationMode,
    ) -> Result<ProductKey> {
        Ok(match mode {
            akita_params::RingRelationMode::QuotientLift => {
                ProductKey::Quotient(Box::new(self.relation_key(matrix, rows, columns, degree)?))
            }
            akita_params::RingRelationMode::ReducedEvaluation => {
                ProductKey::Reduced(Box::new(self.ring_key(matrix, rows, columns, degree)?))
            }
        })
    }
    fn product(&self, key: &ProductKey, source: &Column) -> Result<(Column, Option<Column>)> {
        Ok(match key {
            ProductKey::Quotient(key) => {
                let product = self.relation_product(key, source)?;
                (product.reduced, Some(product.quotient))
            }
            ProductKey::Reduced(key) => (self.inner_commit(key, source)?, None),
        })
    }
    fn sum_blocks(&self, source: &Column, width: usize) -> Result<Column> {
        self.same(source)?;
        if width == 0 || !source.len().is_multiple_of(width) || source.meta.base_round != 0 {
            return Err(Error::Shape("invalid block sum geometry"));
        }
        if source.len() == width {
            return Ok(source.clone());
        }
        let output = self.column(
            DeviceBuffer::<u32>::zeroed(&self.device, width * 4)?,
            0,
            width,
            0,
        )?;
        self.dispatch(
            "sum_blocks",
            &[
                Binding::buffer(source.words.as_ref()),
                Binding::buffer(output.words.as_ref()),
                Binding::value(&source.meta),
                Binding::value(&[width as u32, (source.len() / width) as u32]),
            ],
            width,
            THREADS,
        )?;
        Ok(output)
    }
    /// Public cyclic transforms for the native consistency/A/B quotient rows.
    /// The expanded A gadget is a relation matrix, never a new SIS commitment key.
    pub fn group_relation_keys(
        &self,
        group: &akita_params::GroupOpenPhaseParams,
        setup: &akita_types::AkitaSetupDescriptor,
    ) -> Result<GroupRelationKeys> {
        if group.num_digits_inner() != 1 {
            return Err(Error::Shape("group source is not digit encoded"));
        }
        let a = group.profile.inner.matrix;
        let b = group.profile.outer.matrix;
        let public = public_matrix(setup, a.output_rank(), a.input_width(), a.ring_dimension())?;
        let depth = group.num_digits_fold();
        let mut expanded = Vec::with_capacity(public.as_field_slice().len() * depth);
        for row in 0..a.output_rank() {
            for col in 0..a.input_width() {
                let mut power = F::one();
                for _ in 0..depth {
                    let at = (row * a.input_width() + col) * a.ring_dimension();
                    expanded.extend(
                        public.as_field_slice()[at..at + a.ring_dimension()]
                            .iter()
                            .map(|&v| v * power),
                    );
                    power *= F::from_u64(1u64 << group.log_basis_open());
                }
            }
        }
        let b_public = public_matrix(setup, b.output_rank(), b.input_width(), b.ring_dimension())?;
        Ok(GroupRelationKeys {
            a_cyclic: self.ring_key_mode(
                &expanded,
                a.output_rank(),
                a.input_width() * depth,
                a.ring_dimension(),
                true,
            )?,
            b_cyclic: self.ring_key_mode(
                b_public.as_field_slice(),
                b.output_rank(),
                b.input_width(),
                b.ring_dimension(),
                true,
            )?,
            subring: match group.opening_method() {
                akita_params::OpeningMethod::EvaluationTrace => a.ring_dimension(),
                akita_params::OpeningMethod::SubringCoefficientPacking {
                    challenge_subring_dimension,
                } => challenge_subring_dimension,
            },
        })
    }
    /// Native group quotient signs: R_A = high(C*T) - high(A*Z),
    /// R_B = high(B*T_hat). Base-field consistency has no Z-side high half.
    /// Cached negative images avoid repeating the corresponding ring products.
    pub fn group_quotients(
        &self,
        keys: &GroupRelationKeys,
        witness: &GroupWitness,
        commitment: &CommittedWitness,
        challenges: &akita_challenges::Challenges,
    ) -> Result<GroupQuotients> {
        let a = &keys.a_cyclic;
        if witness.openings.len() != challenges.num_claims()
            || witness.blocks != challenges.num_live_blocks_per_claim()
            || witness.responses.is_empty()
        {
            return Err(Error::Shape("quotient group differs from challenges"));
        }
        let z_width = a.columns * a.degree;
        let z_parts: Vec<_> = witness
            .responses
            .iter()
            .enumerate()
            .map(|(i, response)| DigitPart {
                source: &response.digits,
                range: 0..response.digits.len(),
                destination: i * z_width,
            })
            .collect();
        if witness
            .responses
            .iter()
            .any(|response| response.digits.len() != z_width)
        {
            return Err(Error::Shape("Z digit width differs from A gadget"));
        }
        let z = self.assemble_digits(witness.responses.len() * z_width, &z_parts)?;
        let az_cyclic = self.sum_blocks(&self.inner_commit(a, &z)?, a.rows * a.degree)?;
        let t = self.fold_image_product(
            &commitment.images,
            challenges,
            keys.subring,
            a.degree,
            a.rows,
        )?;
        let half = F::from_u64(2)
            .inverse()
            .ok_or(Error::Arithmetic("field has no half"))?;
        let a_quotient = self.linear(
            &self.linear(&t.reduced, &t.quotient, F::one(), F::from_u64(2))?,
            &az_cyclic,
            half,
            -half,
        )?;
        let b_cyclic = self.inner_commit(&keys.b_cyclic, &commitment.outer.input)?;
        let b_quotient = self.linear(&b_cyclic, &commitment.outer.root, half, -half)?;
        let mut consistency: Option<RelationProduct> = None;
        for (claim, opening) in witness.openings.iter().enumerate() {
            if opening.rows.len() != witness.blocks * keys.subring {
                return Err(Error::Shape("opening rows differ from native subring"));
            }
            let local = akita_challenges::Challenges::from_sparse(
                challenges.as_slice()[claim * witness.blocks..(claim + 1) * witness.blocks]
                    .to_vec(),
                witness.blocks,
                1,
            )?;
            let product =
                self.fold_image_product(&opening.rows, &local, keys.subring, keys.subring, 1)?;
            consistency = Some(match consistency {
                None => product,
                Some(sum) => RelationProduct {
                    reduced: self.linear(&sum.reduced, &product.reduced, F::one(), F::one())?,
                    quotient: self.linear(&sum.quotient, &product.quotient, F::one(), F::one())?,
                },
            });
        }
        Ok(GroupQuotients {
            consistency: consistency.ok_or(Error::Shape("empty consistency batch"))?,
            inner: a_quotient,
            outer: b_quotient,
        })
    }
    pub fn fold_relation_keys(
        &self,
        fold: &akita_params::CommittedGroupParams,
        plan: &akita_types::RelationRangeImagePlan,
        setup: &akita_types::AkitaSetupDescriptor,
    ) -> Result<FoldRelationKeys> {
        let d = fold.open().matrix;
        let public = public_matrix(setup, d.output_rank(), d.input_width(), d.ring_dimension())?;
        let opening = self.product_key(
            public.as_field_slice(),
            d.output_rank(),
            d.input_width(),
            d.ring_dimension(),
            fold.ring_relation_mode,
        )?;
        let h = if fold.payload_mode.is_compressed() {
            self.compression_keys(
                plan.relation_witness_geometry()
                    .rhs_layout()
                    .opening_compression_plan()?,
                setup,
                fold.ring_relation_mode,
            )?
        } else {
            Vec::new()
        };
        Ok(FoldRelationKeys { opening, h })
    }
    fn compression_digits(
        &self,
        source: Option<&CompressionTrace>,
        bits: u32,
        depth: Option<usize>,
    ) -> Result<Vec<Column>> {
        let (Some(source), Some(depth)) = (source, depth) else {
            return Ok(Vec::new());
        };
        source
            .stages
            .iter()
            .map(|stage| {
                let q = stage
                    .quotient
                    .as_ref()
                    .ok_or(Error::Shape("compression quotient missing"))?;
                self.digit_planes(q, bits, depth, q.len())
            })
            .collect()
    }
    /// Build the complete native recursive witness, including every quotient
    /// and compression span. This constructs data, not the full PCS transcript.
    pub fn assemble_recursive(
        &self,
        fold: &akita_params::CommittedGroupParams,
        plan: &akita_types::RelationRangeImagePlan,
        keys: &FoldRelationKeys,
        groups: &[GroupMaterial<'_>],
    ) -> Result<RecursiveWitness> {
        use akita_params::RelationRowFamily as Row;
        let layout = plan.witness_layout();
        let depth = layout.quotient_depth();
        let bits = fold.open().digits.log_basis;
        let locate = |id: usize| {
            groups
                .iter()
                .position(|g| g.witness.group == id)
                .ok_or(Error::Shape("recursive witness group missing"))
        };
        if groups.len() != plan.groups().len()
            || groups.iter().enumerate().any(|(i, g)| {
                groups[..i]
                    .iter()
                    .any(|other| other.witness.group == g.witness.group)
            })
        {
            return Err(Error::Shape("recursive groups missing or duplicated"));
        }
        let mut e_parts = Vec::new();
        let mut cursor = 0;
        for group in plan.groups() {
            for opening in &groups[locate(group.group_index())?].witness.openings {
                e_parts.push(DigitPart {
                    source: &opening.digits,
                    range: 0..opening.digits.len(),
                    destination: cursor,
                });
                cursor += opening.digits.len();
            }
        }
        let d = keys.opening.ring();
        let e_len = d.columns * d.degree;
        if cursor > e_len {
            return Err(Error::Shape("E inputs exceed native D width"));
        }
        let e = self.assemble_digits(e_len, &e_parts)?;
        let (opening, d_quotient) = self.product(&keys.opening, &e)?;
        let h = if fold.payload_mode.is_compressed() {
            Some(
                self.compression_chain(
                    &opening,
                    plan.relation_witness_geometry()
                        .rhs_layout()
                        .opening_compression_plan()?,
                    &keys.h,
                )?,
            )
        } else {
            None
        };
        let d_digits = depth
            .map(|depth| {
                self.digit_planes(
                    d_quotient
                        .as_ref()
                        .ok_or(Error::Shape("D quotient missing"))?,
                    bits,
                    depth,
                    d.degree,
                )
            })
            .transpose()?;
        let mut group_digits = Vec::new();
        if let Some(depth) = depth {
            for group in groups {
                let native = fold
                    .groups()
                    .get(group.witness.group)
                    .ok_or(Error::Shape("unknown quotient group"))?;
                let q = group
                    .quotients
                    .ok_or(Error::Shape("group quotients missing"))?;
                let f = self.compression_digits(
                    group.commitment.compression.as_ref(),
                    bits,
                    Some(depth),
                )?;
                group_digits.push(QuotientDigits {
                    consistency: self.digit_planes(
                        &q.consistency.quotient,
                        bits,
                        depth,
                        q.consistency.quotient.len(),
                    )?,
                    inner: self.digit_planes(
                        &q.inner,
                        bits,
                        depth,
                        native.profile.inner.matrix.ring_dimension(),
                    )?,
                    outer: self.digit_planes(
                        &q.outer,
                        bits,
                        depth,
                        native.profile.outer.matrix.ring_dimension(),
                    )?,
                    compression: f,
                });
            }
        }
        let h_digits = self.compression_digits(h.as_ref(), bits, depth)?;
        let families = plan
            .relation_witness_geometry()
            .rhs_layout()
            .row_families()?;
        if depth.is_some() && families.len() != layout.r_rows().len() {
            return Err(Error::Shape("quotient row count differs"));
        }
        let mut parts = Vec::new();
        for group in groups {
            parts.extend(group.witness.parts(layout, group.commitment)?);
        }
        if let Some(depth) = depth {
            for (family, row_layout) in families.iter().zip(layout.r_rows()) {
                let width = family.geometry().physical_coefficient_width();
                if family.geometry().coordinate_plane_count() != 1
                    || row_layout.range().len() != width * depth
                {
                    return Err(Error::Shape("quotient coordinate geometry differs"));
                }
                let (source, row) = match *family {
                    Row::Consistency { group_index, .. } => {
                        (&group_digits[locate(group_index)?].consistency, 0)
                    }
                    Row::Inner {
                        group_index, row, ..
                    } => (&group_digits[locate(group_index)?].inner, row),
                    Row::Outer {
                        group_index,
                        slice_index,
                        physical_row,
                        ..
                    } => {
                        let rank = fold.groups()[group_index]
                            .profile
                            .outer
                            .matrix
                            .output_rank();
                        (
                            &group_digits[locate(group_index)?].outer,
                            slice_index * rank + physical_row,
                        )
                    }
                    Row::Opening { row, .. } => (
                        d_digits.as_ref().ok_or(Error::Shape("D digits missing"))?,
                        row,
                    ),
                    Row::CompressionF {
                        group_index,
                        map_index,
                        ..
                    } => (
                        group_digits[locate(group_index)?]
                            .compression
                            .get(map_index)
                            .ok_or(Error::Shape("F quotient missing"))?,
                        0,
                    ),
                    Row::CompressionH { map_index, .. } => (
                        h_digits
                            .get(map_index)
                            .ok_or(Error::Shape("H quotient missing"))?,
                        0,
                    ),
                };
                parts.push(DigitPart {
                    source,
                    range: row * width * depth..(row + 1) * width * depth,
                    destination: row_layout.range().start,
                });
            }
        }
        for (map_index, layer) in layout.compression_layers().iter().enumerate() {
            for (group_index, span) in layer.f_spans() {
                let compressed = groups[locate(*group_index)?]
                    .commitment
                    .compression
                    .as_ref()
                    .and_then(|f| f.stages.get(map_index))
                    .ok_or(Error::Shape("F compression bits missing"))?;
                parts.push(DigitPart {
                    source: &compressed.digits,
                    range: 0..span.range().len(),
                    destination: span.range().start,
                });
            }
            let compressed = h
                .as_ref()
                .and_then(|h| h.stages.get(map_index))
                .ok_or(Error::Shape("H compression bits missing"))?;
            parts.push(DigitPart {
                source: &compressed.digits,
                range: 0..layer.h_span().range().len(),
                destination: layer.h_span().range().start,
            });
        }
        parts.sort_unstable_by_key(|part| part.destination);
        let domain =
            self.assemble_witness(layout, plan.digit_witness_domain().domain_len(), &parts)?;
        let mut source = domain.clone();
        source.meta.len = Self::size(layout.live_coeff_len())?;
        Ok(RecursiveWitness {
            source,
            domain,
            opening,
            compression: h,
        })
    }
    /// Recompose only the physical Z prefix required by native direct L2.
    /// No padded field table and no host witness reconstruction are used.
    pub fn physical_response(
        &self,
        source: &Column,
        fold: &akita_params::CommittedGroupParams,
        relation: &akita_types::RelationRangeImagePlan,
    ) -> Result<Option<Column>> {
        let Some(plan) = akita_types::PhysicalResponsePlan::new(fold, relation)? else {
            return Ok(None);
        };
        let layout = relation.witness_layout();
        self.same(source)?;
        if source.meta.kind != 1
            || source.meta.base_round != 0
            || source.len() != plan.domain().domain_len()
            || !matches!(
                plan.shape(),
                akita_params::PhysicalL2NormProofShape::Direct { .. }
            )
        {
            return Err(Error::Shape("invalid direct physical response source"));
        }
        let mut physical_len = 0;
        let segments: Vec<_> = layout
            .units()
            .iter()
            .map(|unit| {
                let len = unit.z_range().len() / plan.fold_digit_count();
                let segment = [unit.z_range().start as u32, physical_len as u32, len as u32];
                physical_len += len;
                segment
            })
            .collect();
        if physical_len != plan.shape().physical_response_len() {
            return Err(Error::Shape("physical Z prefix differs from plan"));
        }
        let degree = fold.d_a();
        let segments = DeviceBuffer::from_slice(&self.device, &segments)?;
        let output = self.column(
            DeviceBuffer::<u32>::zeroed(&self.device, physical_len * 4)?,
            0,
            physical_len,
            0,
        )?;
        let params = [
            physical_len as u32,
            layout.units().len() as u32,
            degree as u32,
            plan.fold_digit_count() as u32,
            plan.fold_basis() as u32,
        ];
        self.dispatch(
            "physical_response",
            &[
                Binding::buffer(source.words.as_ref()),
                Binding::buffer(output.words.as_ref()),
                Binding::buffer(&segments),
                Binding::value(&params),
            ],
            physical_len,
            THREADS,
        )?;
        Ok(Some(self.zero_extend(&output, source.len())?))
    }
    /// Apply the native B slice layout, including per-polynomial zero padding,
    /// before all slices share one batched commitment submission.
    pub fn sliced_outer_commit(
        &self,
        key: &RingKey,
        digits: &Column,
        geometry: &akita_params::CommitmentSliceGeometry,
    ) -> Result<OuterCommitment> {
        self.same(digits)?;
        let size = geometry
            .physical_input_width()
            .checked_mul(key.degree)
            .and_then(|n| n.checked_mul(geometry.slice_count().get()))
            .ok_or(Error::Shape("B slice extent overflow"))?;
        if !Rc::ptr_eq(&self.identity, &key.owner)
            || digits.meta.kind != 1
            || digits.meta.base_round != 0
            || key.degree < 4
            || geometry.physical_input_width() != key.columns
            || geometry.logical_input_width().checked_mul(key.degree) != Some(digits.len())
            || geometry
                .complete_source_coefficients(1)
                .map_err(|e| Error::Protocol(e.to_string()))?
                != geometry.slice_count().get() * key.degree
        {
            return Err(Error::Shape(
                "B slices disagree with the native commitment geometry",
            ));
        }
        Self::size(size)?;
        let input = self.column(
            DeviceBuffer::<u32>::zeroed(&self.device, size.div_ceil(4))?,
            1,
            size,
            0,
        )?;
        let ranges: Vec<_> = geometry
            .block_ranges()
            .iter()
            .map(|r| [r.start as u32, r.len() as u32])
            .collect();
        let ranges = DeviceBuffer::from_slice(&self.device, &ranges)?;
        let params = [
            (geometry.ring_elements_per_block_per_polynomial() * key.degree) as u32,
            geometry.max_blocks_per_slice() as u32,
            geometry.num_live_blocks() as u32,
            geometry.num_polynomials() as u32,
            size as u32,
        ];
        let work = self.commit_work(key, &input)?;
        let mut batch = Batch::new(&self.device)?;
        unsafe {
            // Each output word belongs to one padded polynomial block. Native
            // role-ring widths make block and slice boundaries word aligned.
            batch.dispatch_unchecked(
                self.library.pipeline("slice_outer_digits")?,
                &[
                    Binding::buffer(digits.words.as_ref()),
                    Binding::buffer(input.words.as_ref()),
                    Binding::buffer(&ranges),
                    Binding::value(&params),
                ],
                Grid::linear(size / 4, THREADS),
            )?;
        }
        self.encode_commit(key, &input, &work, &mut batch)?;
        self.submit(batch, 5)?;
        Ok(OuterCommitment {
            input,
            root: work.output,
        })
    }
    fn binary_work(
        &self,
        source: &Column,
        map: akita_params::CompressionMapPlan,
    ) -> Result<(Column, [u32; 4])> {
        self.same(source)?;
        if source.meta.kind != 0
            || source.meta.base_round != 0
            || source.len() != map.input_coefficients()
            || map.modulus_profile() != akita_params::SisModulusProfileId::Q128OffsetA7F7
        {
            return Err(Error::Shape(
                "negative-binary source differs from native compression map",
            ));
        }
        let len = map.padded_digit_count();
        Self::size(len)?;
        let output = self.column(
            DeviceBuffer::<u32>::zeroed(&self.device, len.div_ceil(32))?,
            32,
            len,
            0,
        )?;
        Ok((
            output,
            [
                source.len() as u32,
                map.real_digit_count() as u32,
                len as u32,
                0,
            ],
        ))
    }
    fn encode_binary<'a>(
        &'a self,
        source: &'a Column,
        output: &'a Column,
        params: &'a [u32; 4],
        batch: &mut Batch<'a>,
    ) -> Result<()> {
        unsafe {
            // Each thread owns one packed 32-bit word; padding bits are zero.
            batch.dispatch_unchecked(
                self.library.pipeline("negative_binary")?,
                &[
                    Binding::buffer(source.words.as_ref()),
                    Binding::buffer(output.words.as_ref()),
                    Binding::value(&source.meta),
                    Binding::value(params),
                ],
                Grid::linear(output.len().div_ceil(32), THREADS),
            )?;
        }
        Ok(())
    }
    pub fn negative_binary(
        &self,
        source: &Column,
        map: akita_params::CompressionMapPlan,
    ) -> Result<Column> {
        let (output, params) = self.binary_work(source, map)?;
        let mut batch = Batch::new(&self.device)?;
        self.encode_binary(source, &output, &params, &mut batch)?;
        self.submit(batch, 1)?;
        Ok(output)
    }
    /// Native negative-binary compression, retaining one bit per logical
    /// coefficient. Conversion and the ring product share one submission.
    pub fn compress_map(
        &self,
        source: &Column,
        key: &RingKey,
        map: akita_params::CompressionMapPlan,
    ) -> Result<CompressedMap> {
        if key.degree != map.ring_dimension()
            || key.columns != map.input_width()
            || key.rows != map.output_rank()
        {
            return Err(Error::Shape(
                "compression key differs from native SIS geometry",
            ));
        }
        let (digits, params) = self.binary_work(source, map)?;
        let work = self.commit_work(key, &digits)?;
        let mut batch = Batch::new(&self.device)?;
        self.encode_binary(source, &digits, &params, &mut batch)?;
        self.encode_commit(key, &digits, &work, &mut batch)?;
        self.submit(batch, 5)?;
        Ok(CompressedMap {
            digits,
            image: work.output,
        })
    }
    /// Prepare reusable public compression transforms from the same native
    /// seed as A/B/D. No model or PCS witness is read on the CPU.
    pub fn compression_keys(
        &self,
        plan: &akita_params::CompressionChainPlan,
        setup: &akita_types::AkitaSetupDescriptor,
        mode: akita_params::RingRelationMode,
    ) -> Result<Vec<ProductKey>> {
        if plan.modulus_profile() != akita_params::SisModulusProfileId::Q128OffsetA7F7 {
            return Err(Error::Shape("compression field differs from Akita setup"));
        }
        plan.maps()
            .iter()
            .map(|map| {
                let matrix = public_matrix(
                    setup,
                    map.output_rank(),
                    map.input_width(),
                    map.ring_dimension(),
                )?;
                self.product_key(
                    matrix.as_field_slice(),
                    map.output_rank(),
                    map.input_width(),
                    map.ring_dimension(),
                    mode,
                )
            })
            .collect()
    }
    /// Execute the canonical compression ladder with its quotient witnesses.
    /// Retain packed F/H bits and the small quotient rows, not every image.
    pub fn compression_chain(
        &self,
        source: &Column,
        plan: &akita_params::CompressionChainPlan,
        keys: &[ProductKey],
    ) -> Result<CompressionTrace> {
        self.same(source)?;
        if source.len() != plan.source_coefficients() || keys.len() != plan.maps().len() {
            return Err(Error::Shape("compression chain disagrees with native plan"));
        }
        let mut image = source.clone();
        let mut stages = Vec::with_capacity(keys.len());
        for (&map, key) in plan.maps().iter().zip(keys) {
            let ring = key.ring();
            if ring.degree != map.ring_dimension()
                || ring.rows != map.output_rank()
                || ring.columns != map.input_width()
            {
                return Err(Error::Shape(
                    "compression transform differs from native map",
                ));
            }
            match key {
                ProductKey::Quotient(key) => {
                    let digits = self.negative_binary(&image, map)?;
                    let product = self.relation_product(key, &digits)?;
                    stages.push(CompressionStage {
                        digits,
                        quotient: Some(product.quotient),
                    });
                    image = product.reduced;
                }
                ProductKey::Reduced(key) => {
                    let result = self.compress_map(&image, key, map)?;
                    stages.push(CompressionStage {
                        digits: result.digits,
                        quotient: None,
                    });
                    image = result.image;
                }
            }
        }
        Ok(CompressionTrace {
            stages,
            terminal: image,
        })
    }
    fn commit_work(&self, key: &RingKey, digits: &Column) -> Result<CommitWork> {
        self.same(digits)?;
        if !Rc::ptr_eq(&self.identity, &key.owner)
            || !matches!(digits.meta.kind, 1 | 2 | 31 | 32 | 36)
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
        let row_tiles = key.rows.div_ceil(4);
        // Avoid serializing a small root into six long-running FFT groups.
        // Large batches retain wide column tiles and small scratch space.
        let base = 6 * batches * row_tiles;
        let parallel_columns = 96usize.div_ceil(base).min(key.columns).max(1);
        let tile = (key.columns / parallel_columns).clamp(1, 32);
        let tiles = key.columns.div_ceil(tile);
        let partial_len = result_len
            .checked_mul(6)
            .and_then(|n| n.checked_mul(tiles))
            .ok_or(Error::Shape("commitment partial overflow"))?;
        Self::size(partial_len)?;
        let w = DeviceBuffer::<u32>::zeroed(&self.device, partial_len)?;
        let pointwise = DeviceBuffer::<u32>::zeroed(&self.device, 6 * result_len)?;
        let output = DeviceBuffer::<u32>::zeroed(&self.device, result_len * 4)?;
        let forward = [
            n as u32,
            key.rows as u32,
            key.columns as u32,
            batches as u32,
            tile as u32,
            tiles as u32,
            row_tiles as u32,
            0,
        ];
        let inverse = [n as u32, (batches * key.rows) as u32, 2, 1];
        let count = result_len as u32;
        Ok(CommitWork {
            w,
            pointwise,
            output: self.column(output, 0, result_len, 0)?,
            forward,
            inverse,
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
                self.library.pipeline("commit_ntt")?,
                &[
                    Binding::buffer(digits.words.as_ref()),
                    Binding::buffer(&key.transformed),
                    Binding::buffer(&work.w),
                    Binding::buffer(&key.parameters),
                    Binding::buffer(&key.twiddles),
                    Binding::value(&digits.meta),
                    Binding::value(&work.forward),
                ],
                Grid::linear(
                    6 * batches * work.forward[5] as usize * work.forward[6] as usize * n / 2,
                    n / 2,
                ),
            )?;
            batch.dispatch_unchecked(
                self.library.pipeline("commit_reduce")?,
                &[
                    Binding::buffer(&work.w),
                    Binding::buffer(&work.pointwise),
                    Binding::buffer(&key.parameters),
                    Binding::value(&work.forward),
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
    pub factor: u32,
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
    forward: [u32; 8],
    inverse: [u32; 4],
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

pub struct Normalization {
    pub gain: Column,
    pub bias: Column,
    pub epsilon: u64,
    pub centered: bool,
}
pub struct Normalized {
    pub output: Column,
    pub quotient: Column,
    pub division_remainder: Column,
    pub scale_remainder: Column,
    pub statistics: Column,
    pub rows: usize,
    pub width: usize,
    pub bits: u32,
}

pub struct SoftmaxTables {
    probabilities: Column,
    sums: Column,
    previous: Column,
    limit: i32,
    last_sum: i32,
}
pub struct SoftmaxTrace {
    pub scores: Column,
    pub probabilities: Column,
    pub addresses: Column,
    pub statistics: Column,
    pub rows: usize,
    pub keys: usize,
    pub start: usize,
    pub causal: bool,
}
pub struct SoftmaxWitness {
    pub index: Column,
    pub probability: Column,
    pub current: Column,
    pub previous: Column,
    pub excess: Column,
}
#[derive(Clone, Copy)]
pub struct AttentionParameters {
    pub tokens: usize,
    pub query_start: usize,
    pub query_rows: usize,
    pub channels: usize,
    pub value_width: usize,
    pub bits: u32,
    pub score_shift: u32,
    pub score_factor: u32,
    pub causal: bool,
}
pub struct AttentionTrace {
    pub query: Column,
    pub key: Column,
    pub value: Column,
    pub score: Projected,
    pub softmax: SoftmaxTrace,
    pub transposed: Column,
    pub output: Projected,
}

pub struct Rotated {
    pub input: Column,
    pub cos: Column,
    pub sin: Column,
    pub output: Projected,
}
pub struct RotarySumcheck<'a> {
    pub kernel: Sumcheck<'a>,
    pub claim: F,
    pub remainder: F,
    pub flipped_bit: usize,
}

/// Public geometry, independent of a particular token count. Fixed-point
/// scales are explicit; they are not inferred from floating-point weights.
pub struct Qwen3Parameters {
    pub hidden: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
    pub query_rows: usize,
    pub bits: u32,
    pub score_shift: u32,
    pub score_factor: u32,
}
pub struct Qwen3 {
    pub parameters: Qwen3Parameters,
    pub embedding: Column,
    pub layers: Vec<Qwen3Layer>,
    pub final_norm: Normalization,
    pub cosine: Column,
    pub sine: Column,
    pub softmax: SoftmaxTables,
}
pub struct Qwen3Layer {
    pub input_norm: Normalization,
    pub query: Affine,
    pub key: Affine,
    pub value: Affine,
    pub query_norm: Normalization,
    pub key_norm: Normalization,
    pub output: Affine,
    pub post_norm: Normalization,
    pub mlp: MlpWeights,
}
pub struct Qwen3Head {
    pub normalized: Normalized,
    pub rotated: Rotated,
}
pub struct Qwen3LayerTrace {
    pub input: Column,
    pub normalized: Normalized,
    pub query: Projected,
    pub key: Projected,
    pub value: Projected,
    pub queries: Vec<Qwen3Head>,
    pub keys: Vec<Qwen3Head>,
    pub joined: Column,
    pub projected: Projected,
    pub residual: Projected,
    pub post: Normalized,
    pub mlp: MlpTrace,
    pub output: Projected,
}
/// Consume records in execution order, without requiring all layers' tensors
/// to remain resident. A consumer that retains records owns that memory cost.
/// No record is a commitment or an authenticated evaluation claim.
pub trait Qwen3Recorder {
    fn attention(
        &mut self,
        layer: usize,
        head: usize,
        start: usize,
        trace: AttentionTrace,
    ) -> Result<()>;
    fn layer(&mut self, layer: usize, trace: Qwen3LayerTrace) -> Result<()>;
}

#[derive(Clone, Copy)]
pub struct OpeningParameters {
    pub degree: usize,
    pub positions: usize,
    pub bits: u32,
    pub depth: usize,
}
pub struct OpeningTrace {
    pub rows: Column,
    pub folded: Column,
    pub evaluation: F,
    pub digits: Column,
}
#[derive(Clone, Copy)]
pub struct ResponseParameters {
    pub opening: OpeningParameters,
    pub coefficient_cap: u64,
    pub norm_cap: u128,
}
pub struct FoldResponse {
    pub values: Column,
    pub digits: Column,
    pub norm: u128,
}

/// The cyclic transform is private so it cannot accidentally be used as an
/// Ajtai commitment key. The commitment field is always negacyclic.
pub struct RelationKey {
    commitment: RingKey,
    cyclic: RingKey,
}
pub struct RelationProduct {
    pub reduced: Column,
    pub quotient: Column,
}

impl RelationKey {
    pub fn commitment_key(&self) -> &RingKey {
        &self.commitment
    }
}

/// The shipped K=16, eight-chunk/two-level family. Artifact admission remains
/// Akita's responsibility; kernels do not synthesize their own SIS parameters.
pub struct AkitaPlan {
    catalog: akita_config::TrustedScheduleCatalog<AkitaConfig>,
    schedule: akita_params::FoldSchedule,
    descriptor: akita_types::AkitaSetupDescriptor,
}
impl AkitaPlan {
    pub fn standard(variables: usize, polynomials: usize) -> Result<Self> {
        let chunking = akita_params::ChunkedWitnessCfg {
            num_chunks: 8,
            num_activated_levels: 2,
        };
        let catalog = akita_config::TrustedScheduleCatalog::from_artifact_bytes(
            include_bytes!("../parameters/jolt-fp128-onehot-k16-w8r2.aks"),
            chunking,
        )
        .map_err(|e| Error::Protocol(e.to_string()))?;
        let key = akita_params::ScheduleLookupKey::single(
            akita_params::PolynomialGroupLayout::new(variables, polynomials),
        );
        let schedule = catalog
            .resolve_key(&key)
            .map_err(|e| Error::Protocol(e.to_string()))?
            .schedule()
            .clone();
        let capacity = akita_params::setup_matrix_capacity_for_schedule(&schedule)
            .map_err(|e| Error::Protocol(e.to_string()))?;
        let descriptor = akita_types::AkitaSetupDescriptor {
            max_num_vars: variables,
            max_num_batched_polys: polynomials,
            num_field_elements: capacity.num_field_elements,
            setup_seed: akita_types::sample_akita_setup_seed(),
        };
        Ok(Self {
            catalog,
            schedule,
            descriptor,
        })
    }
    pub fn schedule(&self) -> &akita_params::FoldSchedule {
        &self.schedule
    }
    fn fold(&self, level: usize) -> Result<&akita_params::FoldParams> {
        if level == 0 {
            Ok(&self.schedule.root)
        } else {
            self.schedule
                .recursive_folds
                .get(level - 1)
                .ok_or(Error::Shape("level exceeds nonterminal schedule"))
        }
    }
    /// Resolve recursive address/layout metadata only from the admitted schedule.
    /// The terminal suffix has no Stage-1/2 relation and is intentionally excluded.
    pub fn relation_plan(&self, level: usize) -> Result<akita_types::RelationRangeImagePlan> {
        use akita_params::{
            DigitRangePlan, RelationQuotientPlan, RelationWitnessGeometry, WitnessLayout,
        };
        let fold = self.fold(level)?;
        let lp = &fold.params;
        let outgoing_degree = self.schedule.recursive_folds.get(level).map_or(
            self.schedule.terminal.inner.matrix.ring_dimension(),
            |next| next.params.d_a(),
        );
        let opening = lp.opening_layout_for_final_group(lp.final_group().profile.group)?;
        let geometry = RelationWitnessGeometry::for_level(lp, &opening, 1)?;
        let layout = WitnessLayout::new(
            lp,
            &opening,
            &geometry,
            if level < 2 { 8 } else { 1 },
            RelationQuotientPlan::for_field_bits(lp, 128)?,
        )?;
        let address =
            lp.relation_address_geometry(&opening, 1, outgoing_degree, layout.live_coeff_len())?;
        Ok(akita_types::RelationRangeImagePlan::new(
            geometry,
            address,
            DigitRangePlan::new(1usize << lp.open().digits.log_basis)?,
            layout,
            &opening,
        )?)
    }
    pub fn descriptor(&self) -> &akita_types::AkitaSetupDescriptor {
        &self.descriptor
    }
    pub fn catalog(&self) -> &akita_config::TrustedScheduleCatalog<AkitaConfig> {
        &self.catalog
    }
}

/// Bind the historical Jolt catalog identity to Akita's unchanged fp128 K=16
/// security policy, including recursive setup offloading. No CPU backend is
/// used. Artifact admission checks the complete policy against this config.
#[derive(Clone, Copy)]
pub struct AkitaConfig;
impl akita_config::CommitmentConfig for AkitaConfig {
    type Field = F;
    type ExtField = F;
    const RING_DIMENSION_SCHEDULE: akita_schedules::RingDimensionSchedule=<akita_config::proof_optimized::fp128::OneHot as akita_config::CommitmentConfig>::RING_DIMENSION_SCHEDULE;
    fn schedule_family_name() -> &'static str {
        "jolt-fp128-onehot-k16"
    }
    fn decomposition() -> akita_params::DecompositionParams {
        <akita_config::proof_optimized::fp128::OneHot as akita_config::CommitmentConfig>::decomposition()
    }
    fn ring_challenge_config(
        d: usize,
    ) -> std::result::Result<akita_challenges::SparseChallengeConfig, akita_error::AkitaError> {
        <akita_config::proof_optimized::fp128::OneHot as akita_config::CommitmentConfig>::ring_challenge_config(d)
    }
    fn sis_modulus_profile() -> akita_params::SisModulusProfileId {
        <akita_config::proof_optimized::fp128::OneHot as akita_config::CommitmentConfig>::sis_modulus_profile()
    }
    fn opening_basis_range() -> (u32, u32) {
        <akita_config::proof_optimized::fp128::OneHot as akita_config::CommitmentConfig>::opening_basis_range()
    }
    fn inner_basis_range() -> (u32, u32) {
        <akita_config::proof_optimized::fp128::OneHot as akita_config::CommitmentConfig>::inner_basis_range()
    }
    fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
        <akita_config::proof_optimized::fp128::OneHot as akita_config::CommitmentConfig>::committed_source_class()
    }
    fn recursive_setup_planning() -> bool {
        true
    }
}

pub struct CommitmentKeys {
    inner: RingKey,
    outer: RingKey,
    compression: Option<(akita_params::CompressionChainPlan, Vec<ProductKey>)>,
    slices: akita_params::CommitmentSliceGeometry,
    len: usize,
    padded_len: usize,
    kind: u32,
    bits: u32,
    depth: usize,
}
pub struct CommittedWitness {
    pub images: Column,
    pub digits: Column,
    pub outer: OuterCommitment,
    pub compression: Option<CompressionTrace>,
}
pub struct OuterCommitment {
    pub input: Column,
    pub root: Column,
}

pub struct CompressedMap {
    pub digits: Column,
    pub image: Column,
}

pub struct CompressionStage {
    pub digits: Column,
    pub quotient: Option<Column>,
}
pub struct CompressionTrace {
    pub stages: Vec<CompressionStage>,
    pub terminal: Column,
}

pub enum ProductKey {
    Quotient(Box<RelationKey>),
    Reduced(Box<RingKey>),
}
impl ProductKey {
    fn ring(&self) -> &RingKey {
        match self {
            Self::Quotient(key) => &key.commitment,
            Self::Reduced(key) => key,
        }
    }
}
struct QuotientDigits {
    consistency: Column,
    inner: Column,
    outer: Column,
    compression: Vec<Column>,
}
pub struct FoldRelationKeys {
    opening: ProductKey,
    h: Vec<ProductKey>,
}
pub struct GroupMaterial<'a> {
    pub witness: &'a GroupWitness,
    pub commitment: &'a CommittedWitness,
    pub quotients: Option<&'a GroupQuotients>,
}
pub struct RecursiveWitness {
    pub source: Column,
    pub domain: Column,
    pub opening: Column,
    pub compression: Option<CompressionTrace>,
}
pub struct GroupRelationKeys {
    a_cyclic: RingKey,
    b_cyclic: RingKey,
    subring: usize,
}
pub struct GroupQuotients {
    pub consistency: RelationProduct,
    pub inner: Column,
    pub outer: Column,
}
pub struct GroupOpening<'a> {
    pub fold: &'a akita_params::CommittedGroupParams,
    pub plan: &'a akita_types::RelationRangeImagePlan,
    pub group: usize,
    pub source: &'a Column,
    pub point: &'a [F],
    pub challenges: &'a akita_challenges::Challenges,
    pub response: ResponseParameters,
}
pub struct GroupWitness {
    pub norm: u128,
    group: usize,
    blocks: usize,
    pub openings: Vec<OpeningTrace>,
    pub responses: Vec<FoldResponse>,
}
impl GroupWitness {
    /// Borrow source intervals directly; no E/T concatenation copy is needed.
    pub fn parts<'a>(
        &'a self,
        layout: &akita_params::WitnessLayout,
        commitment: &'a CommittedWitness,
    ) -> Result<Vec<DigitPart<'a>>> {
        let claims = self.openings.len();
        let stride = claims
            .checked_mul(self.blocks)
            .filter(|&n| n != 0)
            .ok_or(Error::Shape("empty group witness"))?;
        if !commitment.digits.len().is_multiple_of(stride) {
            return Err(Error::Shape("T material differs from native group"));
        }
        let t_block = commitment.digits.len() / stride;
        let units = layout.units_for_group(self.group)?.collect::<Vec<_>>();
        if units.len() != self.responses.len() {
            return Err(Error::Shape("response chunk count differs"));
        }
        let mut parts = Vec::new();
        for (unit, response) in units.into_iter().zip(&self.responses) {
            if unit.z_range().len() != response.digits.len()
                || unit.t_range().len() != claims * unit.num_live_blocks() * t_block
                || unit.e_range().len()
                    != self
                        .openings
                        .iter()
                        .map(|o| o.digits.len() / self.blocks * unit.num_live_blocks())
                        .sum::<usize>()
            {
                return Err(Error::Shape(
                    "group material differs from native body segments",
                ));
            }
            parts.push(DigitPart {
                source: &response.digits,
                range: 0..response.digits.len(),
                destination: unit.z_range().start,
            });
            for (claim, opening) in self.openings.iter().enumerate() {
                if !opening.digits.len().is_multiple_of(self.blocks) {
                    return Err(Error::Shape("E block count differs"));
                }
                let width = opening.digits.len() / self.blocks;
                let count = width * unit.num_live_blocks();
                if count != 0 {
                    parts.push(DigitPart {
                        source: &opening.digits,
                        range: unit.global_block_start() * width
                            ..unit.global_block_start() * width + count,
                        destination: unit.e_range().start + claim * count,
                    });
                }
            }
            let count = unit.num_live_blocks() * t_block;
            for claim in 0..claims {
                if count != 0 {
                    let start = (claim * self.blocks + unit.global_block_start()) * t_block;
                    parts.push(DigitPart {
                        source: &commitment.digits,
                        range: start..start + count,
                        destination: unit.t_range().start + claim * count,
                    });
                }
            }
        }
        parts.sort_unstable_by_key(|part| part.destination);
        Ok(parts)
    }
}
/// A complete sequence of GPU-owned transcript operations. Recording allocates
/// resources and checks the public schedule; run submits once, then reads proof
/// messages. No round coefficient, challenge or nonce returns to CPU mid-proof.
pub struct ProofProgram<'a> {
    gpu: &'a Gpu,
    seed: DeviceBuffer<u64>,
    state: DeviceBuffer<DeviceSponge>,
    dummy: DeviceBuffer<F>,
    runs: Vec<akita_params::GrindingRun>,
    cursor: (usize, u64),
    operations: Vec<DeviceOperation>,
    started: bool,
}
enum DeviceOperation {
    Words {
        words: DeviceBuffer<u64>,
        count: u32,
    },
    Draw {
        output: Column,
        nonce: DeviceBuffer<u64>,
        config: DeviceRoundConfig,
        shape: [u32; 2],
    },
    Contract(Box<DeviceContract>),
    Fields {
        source: Column,
        wire: Option<DeviceBuffer<F>>,
    },
    Linear {
        left: Column,
        right: Column,
        output: Column,
        scales: Scales,
        shape: [u32; 2],
    },
    Sumcheck(Box<DeviceSumcheck>),
}
/// Evaluation claims and points are GPU buffers, usable by subsequent work.
#[derive(Clone)]
pub struct DeviceReduction {
    pub point: Column,
    pub claim: Column,
    pub values: Column,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DeviceSponge {
    lanes: [u64; 25],
    absorb: u32,
    squeeze: u32,
    error: u32,
    reserved: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DeviceRoundConfig {
    round: u32,
    degree: u32,
    columns: u32,
    terms: u32,
    len: u32,
    rounds: u32,
    equality: u32,
    bits: u32,
}
struct DeviceRound {
    inputs: Vec<Column>,
    before: DeviceBuffer<Meta>,
    after: DeviceBuffer<Meta>,
    destination: Rc<DeviceBuffer<u32>>,
    params: Params,
    reduction: [u32; 2],
    config: DeviceRoundConfig,
}
struct DeviceContract {
    source: Column,
    point: Column,
    factors: DeviceBuffer<F>,
    partials: DeviceBuffer<u32>,
    output: Column,
    shape: [u32; 2],
    params: [u32; 4],
    reduction: [u32; 2],
}
struct DeviceSumcheck {
    pools: [Rc<DeviceBuffer<u32>>; 2],
    pool_sizes: [usize; 2],
    partial_len: usize,
    input: Column,
    terms: DeviceBuffer<Term>,
    prefix: Vec<DeviceRound>,
    tail_inputs: Vec<Column>,
    tail_meta: DeviceBuffer<Meta>,
    tail: DeviceRoundConfig,
    bits: DeviceBuffer<u32>,
    proof_bits: Vec<u32>,
    partials: Rc<DeviceBuffer<F>>,
    polynomial: DeviceBuffer<F>,
    messages: DeviceBuffer<F>,
    nonces: DeviceBuffer<u64>,
    tau: Column,
    output: DeviceReduction,
}
impl<'a> ProofProgram<'a> {
    pub fn new(gpu: &'a Gpu, session: &[u8], plan: &akita_params::GrindingPlan) -> Result<Self> {
        let id = spongefish::derive_session_id::<jolt_transcript::Shake128>(
            &akita_transcript::STANDALONE_SESSION_TAG,
        );
        let mut bytes = id.as_ref().to_vec();
        bytes.extend_from_slice(&(session.len() as u64).to_le_bytes());
        bytes.extend_from_slice(session);
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        let words: Vec<_> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| u64::from_le_bytes(*b))
            .collect();
        Ok(Self {
            gpu,
            seed: DeviceBuffer::from_slice(&gpu.device, &words)?,
            state: DeviceBuffer::zeroed(&gpu.device, 1)?,
            dummy: DeviceBuffer::zeroed(&gpu.device, 1)?,
            runs: plan.runs().to_vec(),
            cursor: (0, 0),
            operations: Vec::new(),
            started: false,
        })
    }
    /// Bind the native protocol tag and length-prefixed public descriptor.
    pub fn bind_instance(&mut self, descriptor: &[u8]) -> Result<()> {
        let mut bytes = akita_transcript::PROTOCOL_TAG.to_vec();
        bytes.extend_from_slice(&(descriptor.len() as u64).to_le_bytes());
        bytes.extend_from_slice(descriptor);
        bytes.resize(bytes.len().next_multiple_of(8), 0);
        let words: Vec<_> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| u64::from_le_bytes(*b))
            .collect();
        let count = Gpu::size(words.len())?;
        self.operations.push(DeviceOperation::Words {
            words: DeviceBuffer::from_slice(&self.gpu.device, &words)?,
            count,
        });
        Ok(())
    }
    /// One native fixed-tape draw, not repeated scalar draws with a different codec.
    pub fn challenge(&mut self, site: akita_params::GrindingSite, count: usize) -> Result<Column> {
        use akita_transcript::ChallengeCodec;
        if count == 0 || count > 4096 || site.kind() != akita_params::GrindingQueryKind::ProofOfWork
        {
            return Err(Error::Shape("invalid device challenge request"));
        }
        let candidates = F::challenge_bytes(count)
            .ok_or(Error::Shape("unsupported device challenge pool"))?
            / 16;
        let output = self.gpu.column(
            DeviceBuffer::zeroed(&self.gpu.device, count * 4)?,
            0,
            count,
            0,
        )?;
        let bits = self.work_bits(site)?;
        self.operations.push(DeviceOperation::Draw {
            output: output.clone(),
            nonce: DeviceBuffer::zeroed(&self.gpu.device, 1)?,
            config: DeviceRoundConfig {
                round: 0,
                degree: 0,
                columns: 0,
                terms: 0,
                len: 0,
                rounds: 0,
                equality: 0,
                bits,
            },
            shape: [count as u32, candidates as u32],
        });
        Ok(output)
    }
    /// Tensor-axis contraction against a GPU-generated evaluation point.
    pub fn contract(&mut self, source: &Column, inner: usize, point: &Column) -> Result<Column> {
        self.gpu.same(source)?;
        self.gpu.same(point)?;
        if point.meta.kind != 0
            || point.meta.base_round != 0
            || point.len() > 30
            || source.meta.base_round != 0
            || inner == 0
        {
            return Err(Error::Shape("invalid device contraction"));
        }
        let axis = 1usize << point.len();
        if inner
            .checked_mul(axis)
            .is_none_or(|n| !source.len().is_multiple_of(n))
        {
            return Err(Error::Shape("device contraction axes differ"));
        }
        let len = source.len() / axis;
        let split = point.len().min(7);
        let low = 1 << split;
        let blocks = axis / low;
        let output =
            self.gpu
                .column(DeviceBuffer::zeroed(&self.gpu.device, len * 4)?, 0, len, 0)?;
        self.operations
            .push(DeviceOperation::Contract(Box::new(DeviceContract {
                source: source.clone(),
                point: point.clone(),
                factors: DeviceBuffer::zeroed(&self.gpu.device, low + blocks)?,
                partials: DeviceBuffer::zeroed(&self.gpu.device, blocks * len * 4)?,
                output: output.clone(),
                shape: [point.len() as u32, split as u32],
                params: [inner as u32, axis as u32, len as u32, low as u32],
                reduction: [len as u32, blocks as u32],
            })));
        Ok(output)
    }
    pub fn public_fields(&mut self, source: &Column) -> Result<()> {
        self.fields(source, false)
    }
    pub fn send_fields(&mut self, source: &Column) -> Result<()> {
        self.fields(source, true)
    }
    fn fields(&mut self, source: &Column, send: bool) -> Result<()> {
        self.gpu.same(source)?;
        if source.meta.kind != 0 || source.meta.base_round != 0 {
            return Err(Error::Shape("device message must be a field buffer"));
        }
        let wire = if send {
            Some(DeviceBuffer::zeroed(&self.gpu.device, source.len())?)
        } else {
            None
        };
        self.operations.push(DeviceOperation::Fields {
            source: source.clone(),
            wire,
        });
        Ok(())
    }
    pub fn linear(&mut self, left: &Column, right: &Column, a: F, b: F) -> Result<Column> {
        self.gpu.same(left)?;
        self.gpu.same(right)?;
        if left.len() != right.len() || left.meta.base_round != 0 || right.meta.base_round != 0 {
            return Err(Error::Shape("invalid device linear operation"));
        }
        let output = self.gpu.column(
            DeviceBuffer::zeroed(&self.gpu.device, left.len() * 4)?,
            0,
            left.len(),
            0,
        )?;
        self.operations.push(DeviceOperation::Linear {
            left: left.clone(),
            right: right.clone(),
            output: output.clone(),
            scales: Scales { a, b },
            shape: [left.len() as u32, 0],
        });
        Ok(output)
    }
    fn work_bits(&mut self, site: akita_params::GrindingSite) -> Result<u32> {
        let run = self
            .runs
            .get(self.cursor.0)
            .ok_or(Error::Shape("GPU proof exhausted grinding schedule"))?;
        let bits = run.grind_bits();
        if run.site() != site
            || bits > akita_transcript::MAX_GRINDING_BITS
            || run.nonce_bits() != if bits == 0 { 0 } else { bits + 7 }
        {
            return Err(Error::Shape("GPU proof differs from grinding schedule"));
        }
        self.cursor.1 += 1;
        if self.cursor.1 == run.multiplicity() {
            self.cursor = (self.cursor.0 + 1, 0);
        }
        Ok(bits.into())
    }
    pub fn sumcheck(
        &mut self,
        columns: Vec<Column>,
        terms: Vec<Term>,
        claim: &Column,
        site: akita_params::GrindingSite,
    ) -> Result<DeviceReduction> {
        self.record(columns, terms, claim, site, None)
    }
    pub fn eq_sumcheck(
        &mut self,
        mut columns: Vec<Column>,
        mut terms: Vec<Term>,
        claim: &Column,
        tau: &Column,
        site: akita_params::GrindingSite,
    ) -> Result<DeviceReduction> {
        if tau.meta.kind != 3 || columns.len() >= COLUMNS {
            return Err(Error::Shape("invalid GPU equality factor"));
        }
        let equality = columns.len();
        columns.push(tau.clone());
        for term in &mut terms {
            if term.degree >= 5 {
                return Err(Error::Shape("GPU equality degree exceeds kernel"));
            }
            term.factors[term.degree as usize] = equality as u32;
            term.degree += 1;
        }
        self.record(columns, terms, claim, site, Some(equality))
    }
    fn record(
        &mut self,
        columns: Vec<Column>,
        terms: Vec<Term>,
        claim: &Column,
        site: akita_params::GrindingSite,
        equality: Option<usize>,
    ) -> Result<DeviceReduction> {
        use akita_params::GrindingSite;
        let GrindingSite::SumcheckRound {
            protocol,
            level,
            stage,
            round: 0,
        } = site
        else {
            return Err(Error::Shape("expected first sumcheck grinding site"));
        };
        let n = columns
            .first()
            .ok_or(Error::Shape("empty GPU sumcheck"))?
            .len();
        self.gpu.same(claim)?;
        if claim.meta.kind != 0
            || claim.len() != 1
            || claim.meta.base_round != 0
            || !n.is_power_of_two()
            || n < 2
            || columns.len() > COLUMNS
            || terms.is_empty()
            || terms.len() > 64
        {
            return Err(Error::Shape("invalid GPU proof shape"));
        }
        for column in &columns {
            self.gpu.same(column)?;
            if column.len() != n || column.meta.base_round != 0 {
                return Err(Error::Shape("GPU sumcheck domains differ"));
            }
        }
        for term in &terms {
            if term.degree > 5
                || term.factors[..term.degree as usize]
                    .iter()
                    .any(|&i| i as usize >= columns.len())
            {
                return Err(Error::Shape("invalid GPU proof term"));
            }
        }
        let rounds = n.ilog2() as usize;
        let degree = terms
            .iter()
            .map(|t| t.degree as usize)
            .max()
            .unwrap()
            .saturating_sub(usize::from(equality.is_some()))
            .max(1);
        let bits: Vec<_> = (0..rounds)
            .map(|round| {
                self.work_bits(GrindingSite::SumcheckRound {
                    protocol,
                    level,
                    stage,
                    round: round as u32,
                })
            })
            .collect::<Result<_>>()?;
        // At most 24 KiB of field tables; the remaining threadgroup memory is
        // for reductions and the shared PoW search. This scales with arity.
        let capacity = (1536 / columns.len()).min(512).next_power_of_two()
            / if (1536 / columns.len()).min(512).is_power_of_two() {
                1
            } else {
                2
            };
        let tail_len = n.min(capacity);
        let prefix_count = rounds - tail_len.ilog2() as usize;
        let mut metas: Vec<_> = columns.iter().map(|c| c.meta).collect();
        let mut capacities = [0usize; 2];
        let mut descriptions = Vec::new();
        for round in 0..prefix_count {
            let domain = n >> round;
            let before = metas.clone();
            let mut storage = 0usize;
            let mut mask = 0u32;
            for (i, meta) in metas.iter_mut().enumerate() {
                let extra = round - meta.base_round as usize;
                let compact = matches!(meta.kind, 1 | 2 | 4 | 31 | 32 | 34 | 35);
                let periodic = matches!(meta.kind, 21..=23);
                let fixed = matches!(meta.kind, 3 | 8 | 9 | 15 | 24 | 27 | 33)
                    || (periodic && meta.period == 1);
                let deferred = (meta.kind == 19 && round < meta.period.ilog2() as usize)
                    || (matches!(meta.kind, 37 | 38) && round < meta.reserved.ilog2() as usize);
                if fixed || deferred || extra == 0 || (compact && extra < 4) {
                    continue;
                }
                let prefix = meta.kind == 29;
                let len = if prefix {
                    (meta.period as usize).div_ceil(1 << extra)
                } else if periodic {
                    (meta.period as usize >> extra).max(1)
                } else {
                    domain
                };
                *meta = Meta {
                    kind: if prefix {
                        29
                    } else if periodic {
                        21
                    } else {
                        0
                    },
                    len: domain as u32,
                    base_round: round as u32,
                    reserved: storage as u32,
                    period: if periodic || prefix { len as u32 } else { 0 },
                };
                storage = storage
                    .checked_add(len)
                    .ok_or(Error::Shape("GPU proof workspace overflow"))?;
                mask |= 1 << i;
            }
            capacities[round % 2] = capacities[round % 2].max(storage);
            descriptions.push((before, metas.clone(), mask));
        }
        for size in capacities {
            Gpu::size(
                size.max(1)
                    .checked_mul(4)
                    .ok_or(Error::Shape("device pool byte extent overflow"))?,
            )?;
        }
        let pools = [
            Rc::new(DeviceBuffer::zeroed(&self.gpu.device, 1)?),
            Rc::new(DeviceBuffer::zeroed(&self.gpu.device, 1)?),
        ];
        let mut current = columns.clone();
        let mut prefix = Vec::new();
        for (round, (before, after, mask)) in descriptions.into_iter().enumerate() {
            let domain = n >> round;
            let blocks = (domain / 2).div_ceil(THREADS);
            let config = DeviceRoundConfig {
                round: round as u32,
                degree: degree as u32,
                columns: columns.len() as u32,
                terms: terms.len() as u32,
                len: tail_len as u32,
                rounds: rounds as u32,
                equality: equality.map_or(0, |i| i as u32 + 1),
                bits: bits[round],
            };
            prefix.push(DeviceRound {
                inputs: current.clone(),
                before: DeviceBuffer::from_slice(&self.gpu.device, &before)?,
                after: DeviceBuffer::from_slice(&self.gpu.device, &after)?,
                destination: pools[round % 2].clone(),
                params: Params {
                    len: (domain / 2) as u32,
                    round: round as u32,
                    columns: columns.len() as u32,
                    terms: terms.len() as u32,
                    degree: degree as u32,
                    extra: [config.equality, mask, 0],
                },
                reduction: [blocks as u32, degree as u32 + 1],
                config,
            });
            for i in 0..current.len() {
                if mask & (1 << i) != 0 {
                    current[i] = Column {
                        words: pools[round % 2].clone(),
                        meta: after[i],
                        device: self.gpu.identity.clone(),
                    };
                }
            }
        }
        let output = DeviceReduction {
            point: self.gpu.column(
                DeviceBuffer::zeroed(&self.gpu.device, rounds * 4)?,
                0,
                rounds,
                0,
            )?,
            claim: self
                .gpu
                .column(DeviceBuffer::zeroed(&self.gpu.device, 4)?, 0, 1, 0)?,
            values: self.gpu.column(
                DeviceBuffer::zeroed(&self.gpu.device, columns.len() * 4)?,
                0,
                columns.len(),
                0,
            )?,
        };
        let config = DeviceRoundConfig {
            round: prefix_count as u32,
            degree: degree as u32,
            columns: columns.len() as u32,
            terms: terms.len() as u32,
            len: tail_len as u32,
            rounds: rounds as u32,
            equality: equality.map_or(0, |i| i as u32 + 1),
            bits: 0,
        };
        let tau = equality.map_or_else(|| claim.clone(), |i| columns[i].clone());
        self.operations
            .push(DeviceOperation::Sumcheck(Box::new(DeviceSumcheck {
                input: claim.clone(),
                pools,
                pool_sizes: capacities,
                partial_len: (n / 2).div_ceil(THREADS) * (degree + 1),
                terms: DeviceBuffer::from_slice(&self.gpu.device, &terms)?,
                prefix,
                tail_meta: self.gpu.metadata(&current)?,
                tail_inputs: current,
                tail: config,
                bits: DeviceBuffer::from_slice(&self.gpu.device, &bits)?,
                proof_bits: bits,
                partials: Rc::new(DeviceBuffer::zeroed(&self.gpu.device, 1)?),
                polynomial: DeviceBuffer::zeroed(&self.gpu.device, degree + 1)?,
                messages: DeviceBuffer::zeroed(&self.gpu.device, rounds * degree)?,
                nonces: DeviceBuffer::zeroed(&self.gpu.device, rounds)?,
                tau,
                output: output.clone(),
            })));
        Ok(output)
    }
    fn scratch_sizes(&self) -> ([usize; 2], usize) {
        let mut pools = [0usize; 2];
        let mut partials = 0;
        for operation in &self.operations {
            if let DeviceOperation::Sumcheck(work) = operation {
                for (slot, size) in pools.iter_mut().enumerate() {
                    *size = (*size).max(work.pool_sizes[slot]);
                }
                partials = partials.max(work.partial_len);
            }
        }
        (pools, partials)
    }
    /// Sumcheck scratch only, excluding inputs, outputs, proof and Metal runtime.
    pub fn workspace_bytes(&self) -> usize {
        let (pools, partials) = self.scratch_sizes();
        (pools[0] + pools[1]) * 4 + partials * 16
    }
    pub fn run(mut self) -> Result<Vec<u8>> {
        if self.cursor != (self.runs.len(), 0) {
            return Err(Error::Shape("GPU proof left scheduled grinding entries"));
        }
        self.flush()
    }
    /// Execute a memory-bounded portion while retaining the live GPU sponge.
    /// Returned proof chunks concatenate in order. This boundary is for input
    /// streaming, never a requirement between sumcheck rounds or invocations.
    pub fn flush(&mut self) -> Result<Vec<u8>> {
        if self.operations.is_empty() {
            return Ok(Vec::new());
        }
        let (sizes, partial_len) = self.scratch_sizes();
        let pools = [
            Rc::new(DeviceBuffer::zeroed(&self.gpu.device, sizes[0].max(1) * 4)?),
            Rc::new(DeviceBuffer::zeroed(&self.gpu.device, sizes[1].max(1) * 4)?),
        ];
        let shared_partials = Rc::new(DeviceBuffer::zeroed(&self.gpu.device, partial_len.max(1))?);
        for operation in &mut self.operations {
            if let DeviceOperation::Sumcheck(work) = operation {
                for (slot, pool) in pools.iter().enumerate() {
                    for round in &mut work.prefix {
                        if Rc::ptr_eq(&round.destination, &work.pools[slot]) {
                            round.destination = pool.clone();
                        }
                        for column in &mut round.inputs {
                            if Rc::ptr_eq(&column.words, &work.pools[slot]) {
                                column.words = pool.clone();
                            }
                        }
                    }
                    for column in &mut work.tail_inputs {
                        if Rc::ptr_eq(&column.words, &work.pools[slot]) {
                            column.words = pool.clone();
                        }
                    }
                }
                work.pools = pools.clone();
                work.partials = shared_partials.clone();
            }
        }
        let seed_count = self.seed.len() as u32;
        let send_flags = [0u32, 1];
        let mut batch = Batch::new(&self.gpu.device)?;
        let mut dispatches = usize::from(!self.started);
        unsafe {
            if !self.started {
                batch.dispatch_unchecked(
                    self.gpu.library.pipeline("device_init")?,
                    &[
                        Binding::buffer(&self.state),
                        Binding::buffer(&self.seed),
                        Binding::value(&seed_count),
                    ],
                    Grid::linear(1, 1),
                )?;
            }
            for operation in &self.operations {
                match operation {
                    DeviceOperation::Words { words, count } => {
                        batch.dispatch_unchecked(
                            self.gpu.library.pipeline("device_words")?,
                            &[
                                Binding::buffer(&self.state),
                                Binding::buffer(words),
                                Binding::value(count),
                            ],
                            Grid::linear(1, 1),
                        )?;
                        dispatches += 1;
                    }
                    DeviceOperation::Draw {
                        output,
                        nonce,
                        config,
                        shape,
                    } => {
                        batch.dispatch_unchecked(
                            self.gpu.library.pipeline("device_grind")?,
                            &[
                                Binding::buffer(&self.state),
                                Binding::buffer(nonce),
                                Binding::value(config),
                            ],
                            Grid::linear(THREADS, THREADS),
                        )?;
                        batch.dispatch_unchecked(
                            self.gpu.library.pipeline("device_draw")?,
                            &[
                                Binding::buffer(&self.state),
                                Binding::buffer(nonce),
                                Binding::buffer(output.words.as_ref()),
                                Binding::value(config),
                                Binding::value(shape),
                            ],
                            Grid::linear(1, 1),
                        )?;
                        dispatches += 2;
                    }
                    DeviceOperation::Contract(work) => {
                        let count =
                            (1usize << work.shape[1]) + (1usize << (work.shape[0] - work.shape[1]));
                        batch.dispatch_unchecked(
                            self.gpu.library.pipeline("device_factors")?,
                            &[
                                Binding::buffer(work.point.words.as_ref()),
                                Binding::value(&work.point.meta),
                                Binding::buffer(&work.factors),
                                Binding::value(&work.shape),
                            ],
                            Grid::linear(count, THREADS),
                        )?;
                        batch.dispatch_unchecked(
                            self.gpu.library.pipeline("contract_axis")?,
                            &[
                                Binding::buffer(work.source.words.as_ref()),
                                Binding::buffer(&work.partials),
                                Binding::buffer(&work.factors),
                                Binding::value(&work.source.meta),
                                Binding::value(&work.params),
                            ],
                            Grid::linear(
                                work.reduction[0] as usize * work.reduction[1] as usize,
                                THREADS,
                            ),
                        )?;
                        batch.dispatch_unchecked(
                            self.gpu.library.pipeline("contract_reduce")?,
                            &[
                                Binding::buffer(&work.partials),
                                Binding::buffer(work.output.words.as_ref()),
                                Binding::value(&work.reduction),
                            ],
                            Grid::linear(work.output.len() * THREADS, THREADS),
                        )?;
                        dispatches += 3;
                    }
                    DeviceOperation::Fields { source, wire } => {
                        batch.dispatch_unchecked(
                            self.gpu.library.pipeline("device_absorb")?,
                            &[
                                Binding::buffer(&self.state),
                                Binding::buffer(source.words.as_ref()),
                                wire.as_ref()
                                    .map_or_else(|| Binding::buffer(&self.dummy), Binding::buffer),
                                Binding::value(&source.meta),
                                Binding::value(&send_flags[usize::from(wire.is_some())]),
                            ],
                            Grid::linear(1, 1),
                        )?;
                        dispatches += 1;
                    }
                    DeviceOperation::Linear {
                        left,
                        right,
                        output,
                        scales,
                        shape,
                    } => {
                        batch.dispatch_unchecked(
                            self.gpu.library.pipeline("linear_map")?,
                            &[
                                Binding::buffer(left.words.as_ref()),
                                Binding::buffer(right.words.as_ref()),
                                Binding::buffer(output.words.as_ref()),
                                Binding::value(&left.meta),
                                Binding::value(&right.meta),
                                Binding::value(scales),
                                Binding::value(shape),
                            ],
                            Grid::linear(output.len(), THREADS),
                        )?;
                        dispatches += 1;
                    }
                    DeviceOperation::Sumcheck(work) => {
                        batch.dispatch_unchecked(
                            self.gpu.library.pipeline("device_begin")?,
                            &[
                                Binding::buffer(&self.state),
                                Binding::buffer(work.input.words.as_ref()),
                                Binding::value(&work.input.meta),
                                Binding::buffer(work.output.claim.words.as_ref()),
                            ],
                            Grid::linear(1, 1),
                        )?;
                        dispatches += 1;
                        for round in &work.prefix {
                            let mut arguments = self.gpu.input_bindings(&round.inputs);
                            arguments.extend([
                                Binding::buffer(&round.before),
                                Binding::buffer(&work.terms),
                                Binding::buffer(work.output.point.words.as_ref()),
                                Binding::buffer(work.partials.as_ref()),
                                Binding::value(&round.params),
                                Binding::buffer(round.destination.as_ref()),
                                Binding::buffer(&round.after),
                            ]);
                            batch.dispatch_unchecked(
                                self.gpu.library.pipeline("round_sum")?,
                                &arguments,
                                Grid::linear(
                                    (round.params.len as usize).div_ceil(THREADS) * THREADS,
                                    THREADS,
                                ),
                            )?;
                            batch.dispatch_unchecked(
                                self.gpu.library.pipeline("reduce")?,
                                &[
                                    Binding::buffer(work.partials.as_ref()),
                                    Binding::buffer(&work.polynomial),
                                    Binding::value(&round.reduction),
                                ],
                                Grid::linear((work.tail.degree as usize + 1) * THREADS, THREADS),
                            )?;
                            batch.dispatch_unchecked(
                                self.gpu.library.pipeline("device_prepare")?,
                                &[
                                    Binding::buffer(&self.state),
                                    Binding::buffer(&work.polynomial),
                                    Binding::buffer(work.output.claim.words.as_ref()),
                                    Binding::buffer(&work.messages),
                                    Binding::buffer(work.tau.words.as_ref()),
                                    Binding::value(&round.config),
                                ],
                                Grid::linear(1, 1),
                            )?;
                            batch.dispatch_unchecked(
                                self.gpu.library.pipeline("device_grind")?,
                                &[
                                    Binding::buffer(&self.state),
                                    Binding::buffer(&work.nonces),
                                    Binding::value(&round.config),
                                ],
                                Grid::linear(THREADS, THREADS),
                            )?;
                            batch.dispatch_unchecked(
                                self.gpu.library.pipeline("device_finish")?,
                                &[
                                    Binding::buffer(&self.state),
                                    Binding::buffer(&work.polynomial),
                                    Binding::buffer(work.output.claim.words.as_ref()),
                                    Binding::buffer(&work.nonces),
                                    Binding::buffer(work.output.point.words.as_ref()),
                                    Binding::value(&round.config),
                                ],
                                Grid::linear(1, 1),
                            )?;
                            dispatches += 5;
                        }
                        let mut arguments = self.gpu.input_bindings(&work.tail_inputs);
                        arguments.extend([
                            Binding::buffer(&work.tail_meta),
                            Binding::buffer(&work.terms),
                            Binding::buffer(&self.state),
                            Binding::buffer(work.output.point.words.as_ref()),
                            Binding::buffer(work.output.claim.words.as_ref()),
                            Binding::buffer(&work.polynomial),
                            Binding::buffer(&work.messages),
                            Binding::buffer(&work.nonces),
                            Binding::buffer(&work.bits),
                            Binding::value(&work.tail),
                            Binding::buffer(work.output.values.words.as_ref()),
                        ]);
                        batch.dispatch_unchecked(
                            self.gpu.library.pipeline("device_tail")?,
                            &arguments,
                            Grid::linear(THREADS, THREADS),
                        )?;
                        dispatches += 1;
                    }
                }
            }
        }
        self.gpu.submit(batch, dispatches)?;
        self.started = true;
        self.gpu.inspected(std::mem::size_of::<DeviceSponge>());
        let error = self.state.read()?[0].error;
        if error != 0 {
            return Err(Error::Protocol(format!(
                "GPU proof rejected with code {error}"
            )));
        }
        let mut proof = Vec::new();
        for operation in &mut self.operations {
            match operation {
                DeviceOperation::Draw { nonce, config, .. } if config.bits != 0 => {
                    let mut nonce = nonce.read()?[0];
                    self.gpu.inspected(8);
                    loop {
                        let byte = (nonce & 127) as u8;
                        nonce >>= 7;
                        proof.push(byte | if nonce != 0 { 128 } else { 0 });
                        if nonce == 0 {
                            break;
                        }
                    }
                }
                DeviceOperation::Fields {
                    wire: Some(wire), ..
                } => {
                    let fields = wire.read()?;
                    self.gpu.inspected(fields.len() * 16);
                    for field in fields {
                        proof.extend_from_slice(&field.to_canonical_u128().to_le_bytes());
                    }
                }
                DeviceOperation::Sumcheck(work) => {
                    let fields = work.messages.read()?;
                    let nonces = work.nonces.read()?;
                    self.gpu.inspected(fields.len() * 16 + nonces.len() * 8);
                    for (round, coefficients) in
                        fields.chunks_exact(work.tail.degree as usize).enumerate()
                    {
                        for field in coefficients {
                            proof.extend_from_slice(&field.to_canonical_u128().to_le_bytes());
                        }
                        if work.proof_bits[round] != 0 {
                            let mut nonce = nonces[round];
                            loop {
                                let byte = (nonce & 127) as u8;
                                nonce >>= 7;
                                proof.push(byte | if nonce != 0 { 128 } else { 0 });
                                if nonce == 0 {
                                    break;
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        self.operations.clear();
        Ok(proof)
    }
}
