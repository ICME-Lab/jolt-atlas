#![cfg(target_os = "macos")]

//! Independently written GPU command recorder for the Akita model prover.
//! Numerical helpers only record work. Execution has one explicit host wait.
//! Ring commitments here are arithmetic primitives, not complete PCS proofs.
use std::{
    fmt,
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

pub type Result<T> = std::result::Result<T, Error>;
#[derive(Debug)]
pub enum Error {
    Metal(MetalError),
    Shape(&'static str),
    Arithmetic(u32),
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
const THREADS: usize = 128;
static OWNERS: AtomicU64 = AtomicU64::new(1);
const KERNELS: [&str; 42] = [
    "projection",
    "lookup",
    "combine",
    "onehot",
    "linear",
    "round_coefficients",
    "fold",
    "key_transform",
    "ring_product",
    "ring_finish",
    "channel",
    "sumcheck_start",
    "sumcheck_round",
    "sumcheck_end",
    "sumcheck_tail",
    "setup_pages",
    "balanced_digits",
    "norm_statistics",
    "normalize",
    "activate",
    "rotary",
    "attention_scores",
    "softmax_rows",
    "softmax_values",
    "attention_values",
    "scatter",
    "embedding",
    "eq_split",
    "field_map",
    "eq_coefficients",
    "eq_round",
    "polynomial_end",
    "contract_axis",
    "contract_finish",
    "claim_join",
    "relation_coefficients",
    "relation_round",
    "relation_end",
    "negative_binary",
    "root_addresses",
    "outer_slices",
    "ring_quotient",
];

pub struct Gpu {
    device: Device,
    library: ShaderLibrary,
}
#[derive(Clone, Copy, Debug)]
pub struct Tensor {
    owner: u64,
    allocation: usize,
    offset: u32,
    len: u32,
    kind: u32,
}
impl Tensor {
    pub fn len(self) -> usize {
        self.len as usize
    }
    pub fn is_empty(self) -> bool {
        self.len == 0
    }
}
struct Command {
    kernel: &'static str,
    tensors: [Tensor; 4],
    auxiliary: Option<Tensor>,
    params: [u32; 24],
    threads: usize,
    group: usize,
}
pub struct Program<'a> {
    gpu: &'a Gpu,
    owner: u64,
    buffers: Vec<Option<Buffer>>,
    retired: Vec<usize>,
    poisoned: bool,
    commands: Vec<Command>,
    status: Buffer,
}
pub struct Execution {
    pub outputs: Vec<Vec<u32>>,
    pub gpu_time: Duration,
    pub wall_time: Duration,
    pub dispatches: usize,
    pub submissions: usize,
}
#[derive(Clone, Copy)]
pub struct Projection {
    pub values: Tensor,
    pub remainders: Tensor,
}
pub struct RingKey {
    owner: u64,
    transformed: Tensor,
    coefficients: Tensor,
    parameters: Tensor,
    rows: usize,
    columns: usize,
    degree: usize,
}
impl Gpu {
    pub fn new() -> Result<Self> {
        let device = Device::system_default()?;
        let library = ShaderLibrary::compile(&device, include_str!("prover.metal"), &KERNELS)?;
        if library
            .pipeline("round_coefficients")?
            .thread_execution_width()
            != 32
        {
            return Err(Error::Shape("32-lane SIMD required"));
        }
        Ok(Self { device, library })
    }
    pub fn program(&self) -> Result<Program<'_>> {
        Ok(Program {
            gpu: self,
            owner: OWNERS.fetch_add(1, Ordering::Relaxed),
            buffers: Vec::new(),
            retired: Vec::new(),
            poisoned: false,
            commands: Vec::new(),
            status: Buffer::zeroed(&self.device, 1)?,
        })
    }
}
fn size(n: usize) -> Result<u32> {
    u32::try_from(n)
        .ok()
        .filter(|&x| x > 0 && x <= u32::MAX / 4)
        .ok_or(Error::Shape("unsupported tensor extent"))
}
fn extent(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .filter(|&x| x > 0)
        .ok_or(Error::Shape("extent overflow"))
}
impl Program<'_> {
    fn check(&self, t: Tensor, kind: Option<u32>) -> Result<()> {
        if self.poisoned
            || t.owner != self.owner
            || t.allocation >= self.buffers.len()
            || self.buffers[t.allocation].is_none()
            || kind.is_some_and(|k| t.kind != k)
        {
            return Err(Error::Shape("tensor ownership or type"));
        }
        Ok(())
    }
    fn numeric(&self, t: Tensor) -> Result<()> {
        self.check(t, None)?;
        if !matches!(t.kind, 0 | 1 | 2 | 3 | 5 | 6) {
            return Err(Error::Shape("opaque GPU storage is not a scalar tensor"));
        }
        Ok(())
    }
    fn allocation(
        &mut self,
        words: usize,
        len: usize,
        kind: u32,
        input: Option<&[u32]>,
    ) -> Result<Tensor> {
        if self.poisoned {
            return Err(Error::Shape("failed GPU program"));
        }
        size(words)?;
        let len = size(len)?;
        let b = match input {
            Some(data) if data.len() == words => Buffer::from_slice(&self.gpu.device, data)?,
            Some(_) => return Err(Error::Shape("input length")),
            None if kind == 4 => Buffer::zeroed(&self.gpu.device, words)?,
            None => Buffer::writer(&self.gpu.device, words)?,
        };
        let allocation = self.buffers.len();
        self.buffers.push(Some(b));
        Ok(Tensor {
            owner: self.owner,
            allocation,
            offset: 0,
            len,
            kind,
        })
    }
    fn output(&mut self, len: usize, kind: u32) -> Result<Tensor> {
        let words = if kind == 0 { extent(len, 4)? } else { len };
        self.allocation(words, len, kind, None)
    }
    fn record(
        &mut self,
        kernel: &'static str,
        t: [Tensor; 4],
        op: &[u32],
        threads: usize,
        group: usize,
    ) -> Result<()> {
        if op.len() > 12 || threads == 0 || group == 0 {
            return Err(Error::Shape("dispatch shape"));
        }
        size(threads)?;
        let mut params = [0u32; 24];
        for (i, x) in t.iter().enumerate() {
            self.check(*x, None)?;
            params[i] = x.offset;
            params[4 + i] = x.len;
            params[8 + i] = x.kind;
        }
        params[12..12 + op.len()].copy_from_slice(op);
        self.commands.push(Command {
            kernel,
            tensors: t,
            auxiliary: None,
            params,
            threads,
            group,
        });
        Ok(())
    }
    pub fn integers(&mut self, input: &[i32]) -> Result<Tensor> {
        let words: Vec<_> = input.iter().map(|&x| x as u32).collect();
        self.allocation(words.len(), input.len(), 1, Some(&words))
    }
    pub fn fields(&mut self, input: &[F]) -> Result<Tensor> {
        let words: Vec<_> = input
            .iter()
            .flat_map(|x| {
                let v = x.to_canonical_u128();
                [
                    v as u32,
                    (v >> 32) as u32,
                    (v >> 64) as u32,
                    (v >> 96) as u32,
                ]
            })
            .collect();
        self.allocation(words.len(), input.len(), 0, Some(&words))
    }
    pub fn digits(&mut self, input: &[i8]) -> Result<Tensor> {
        let mut words = vec![0; input.len().div_ceil(4)];
        for (i, &x) in input.iter().enumerate() {
            words[i / 4] |= (x as u8 as u32) << (8 * (i % 4));
        }
        self.allocation(words.len(), input.len(), 3, Some(&words))
    }
    /// One byte per row; 16 is the all-zero row. No dense one-hot upload.
    pub fn addresses(&mut self, input: &[u8]) -> Result<Tensor> {
        if input.iter().any(|&x| x > 16) {
            return Err(Error::Shape("K16 address"));
        }
        let mut words = vec![0; input.len().div_ceil(4)];
        for (i, &x) in input.iter().enumerate() {
            words[i / 4] |= (x as u32) << (8 * (i % 4));
        }
        self.allocation(words.len(), extent(input.len(), 16)?, 2, Some(&words))
    }
    /// Exact i128 dot products, floor rescaling and nonnegative remainders.
    pub fn projection(
        &mut self,
        x: Tensor,
        w: Tensor,
        bias: Tensor,
        shape: [usize; 3],
        fraction: u32,
    ) -> Result<Projection> {
        let [rows, input, output] = shape;
        for t in [x, w, bias] {
            self.check(t, Some(1))?;
        }
        if x.len() != extent(rows, input)?
            || w.len() != extent(output, input)?
            || bias.len() != output
            || fraction > 30
        {
            return Err(Error::Shape("projection dimensions"));
        }
        let n = extent(rows, output)?;
        let values = self.allocation(extent(n, 2)?, n, 1, None)?;
        let remainders = Tensor {
            offset: size(n)?,
            kind: 1,
            ..values
        };
        self.record(
            "projection",
            [x, w, bias, values],
            &[size(input)?, size(output)?, fraction],
            n,
            THREADS,
        )?;
        Ok(Projection { values, remainders })
    }
    /// Public LUT with explicit lower bound. Index/excess witnesses are separate.
    pub fn lookup(&mut self, x: Tensor, table: Tensor, lower: i32) -> Result<Tensor> {
        self.check(x, Some(1))?;
        self.check(table, Some(1))?;
        let y = self.output(x.len(), 1)?;
        self.record(
            "lookup",
            [x, table, table, y],
            &[lower as u32],
            x.len(),
            THREADS,
        )?;
        Ok(y)
    }
    pub fn add(&mut self, a: Tensor, b: Tensor) -> Result<Tensor> {
        self.check(a, Some(1))?;
        self.check(b, Some(1))?;
        if a.len != b.len {
            return Err(Error::Shape("add dimensions"));
        }
        let y = self.output(a.len(), 1)?;
        self.record("combine", [a, b, b, y], &[], a.len(), THREADS)?;
        Ok(y)
    }
    /// One K16 address per nibble. Signed ranges use the exact public offset.
    pub fn range_addresses(&mut self, x: Tensor, bits: u32, signed: bool) -> Result<Tensor> {
        self.check(x, None)?;
        if !matches!(x.kind, 1 | 5 | 6) || x.kind == 6 && signed || bits == 0 || bits > 64 {
            return Err(Error::Shape("range width"));
        }
        let n = extent(x.len(), bits.div_ceil(4) as usize)?;
        let y = self.allocation(n.div_ceil(4), extent(n, 16)?, 2, None)?;
        self.record(
            "onehot",
            [x, x, x, y],
            &[bits, n as u32, signed as u32],
            n.div_ceil(4),
            THREADS,
        )?;
        Ok(y)
    }
    pub fn linear(&mut self, a: Tensor, b: Tensor, coefficient: Tensor) -> Result<Tensor> {
        self.numeric(a)?;
        self.numeric(b)?;
        self.check(coefficient, Some(0))?;
        if a.len != b.len || coefficient.len() != 2 {
            return Err(Error::Shape("linear dimensions"));
        }
        let y = self.output(a.len(), 0)?;
        self.record("linear", [a, b, coefficient, y], &[], a.len(), THREADS)?;
        Ok(y)
    }
    /// Sum coefficients of a(X)b(X) over paired entries. No transcript shortcut.
    pub fn quadratic_coefficients(&mut self, a: Tensor, b: Tensor) -> Result<Tensor> {
        self.numeric(a)?;
        self.numeric(b)?;
        if a.len != b.len || a.len < 2 || !a.len.is_power_of_two() {
            return Err(Error::Shape("quadratic domain"));
        }
        let groups = (a.len() / 2).div_ceil(THREADS);
        let y = self.output(groups * 3, 0)?;
        self.record(
            "round_coefficients",
            [a, b, b, y],
            &[],
            groups * THREADS,
            THREADS,
        )?;
        Ok(y)
    }
    /// Fold with a GPU-resident field challenge. The challenge is not read by Rust.
    pub fn fold(&mut self, x: Tensor, challenge: Tensor) -> Result<Tensor> {
        self.numeric(x)?;
        self.check(challenge, Some(0))?;
        if x.len < 2 || !x.len.is_power_of_two() || challenge.len() != 1 {
            return Err(Error::Shape("fold dimensions"));
        }
        let y = self.output(x.len() / 2, 0)?;
        self.record("fold", [x, challenge, challenge, y], &[], y.len(), THREADS)?;
        Ok(y)
    }
    /// Public keys enter as canonical field coefficients. Preparation is queued.
    pub fn ring_key(
        &mut self,
        coefficients: Tensor,
        rows: usize,
        columns: usize,
        degree: usize,
    ) -> Result<RingKey> {
        self.check(coefficients, Some(0))?;
        if !(4..=1024).contains(&degree)
            || !degree.is_power_of_two()
            || coefficients.len() != extent(extent(rows, columns)?, degree)?
            || extent(columns, degree)? > (1 << 27)
        {
            return Err(Error::Shape("ring key dimensions"));
        }
        let params = ring_parameters(degree);
        let parameters = self.allocation(params.len(), params.len(), 4, Some(&params))?;
        let transformed = self.transform_key(coefficients, parameters, degree, false)?;
        Ok(RingKey {
            owner: self.owner,
            transformed,
            coefficients,
            parameters,
            rows,
            columns,
            degree,
        })
    }
    fn transform_key(
        &mut self,
        coefficients: Tensor,
        parameters: Tensor,
        degree: usize,
        cyclic: bool,
    ) -> Result<Tensor> {
        let words = extent(coefficients.len(), 6)?;
        let transformed = self.output(words, 4)?;
        self.record(
            "key_transform",
            [coefficients, coefficients, parameters, transformed],
            &[degree as u32, coefficients.len() as u32, cyclic as u32],
            words / 2,
            degree / 2,
        )?;
        Ok(transformed)
    }
    /// Exact negacyclic Ajtai image; successor operations consume its GPU handle.
    /// This does not claim to provide the recursive Akita opening protocol.
    pub fn ring_commit(&mut self, key: &RingKey, source: Tensor) -> Result<Tensor> {
        self.ring_image(key, source, false)
    }
    fn ring_image(&mut self, key: &RingKey, source: Tensor, cyclic: bool) -> Result<Tensor> {
        self.check(source, None)?;
        if key.owner != self.owner
            || !matches!(source.kind, 2 | 3)
            || !source.len().is_multiple_of(key.columns * key.degree)
        {
            return Err(Error::Shape("ring source"));
        }
        let batches = source.len() / (key.columns * key.degree);
        let tile = 16.min(key.columns);
        let tiles = key.columns.div_ceil(tile);
        let output = extent(extent(batches, key.rows)?, key.degree)?;
        let residues = self.output(extent(extent(output, 6)?, tiles)?, 4)?;
        let p = [
            key.degree as u32,
            key.rows as u32,
            key.columns as u32,
            batches as u32,
            tile as u32,
            tiles as u32,
            cyclic as u32,
        ];
        let transformed = if cyclic {
            self.transform_key(key.coefficients, key.parameters, key.degree, true)?
        } else {
            key.transformed
        };
        self.record(
            "ring_product",
            [source, transformed, key.parameters, residues],
            &p,
            6 * batches * key.rows.div_ceil(4) * tiles * (key.degree / 2),
            key.degree / 2,
        )?;
        let y = self.output(output, 0)?;
        self.record(
            "ring_finish",
            [residues, residues, key.parameters, y],
            &p,
            output / key.degree * (key.degree / 2),
            key.degree / 2,
        )?;
        self.retire(residues)?;
        if cyclic {
            self.retire(transformed)?;
        }
        Ok(y)
    }
    /// Release an allocation after the next explicit window finishes. All its
    /// views then become invalid. No queued command loses its input early.
    pub fn retire(&mut self, tensor: Tensor) -> Result<()> {
        self.check(tensor, None)?;
        self.retired.push(tensor.allocation);
        Ok(())
    }
    /// Final execution uses the same boundary as an explicit streaming window.
    pub fn execute(mut self, outputs: &[Tensor]) -> Result<Execution> {
        self.flush(outputs)
    }
    /// The only submission/wait boundary. Resident tensors and transcript state
    /// survive; only explicitly retired allocations are reclaimed afterwards.
    pub fn flush(&mut self, outputs: &[Tensor]) -> Result<Execution> {
        if self.poisoned {
            return Err(Error::Shape("failed GPU program"));
        }
        for &t in outputs {
            self.check(t, None)?;
        }
        self.poisoned = true;
        let start = Instant::now();
        let commands = std::mem::take(&mut self.commands);
        let mut batch = Batch::new(&self.gpu.device)?;
        for command in &commands {
            let t = command.tensors;
            let buffer = |t: Tensor| self.buffers[t.allocation].as_ref().unwrap();
            let args = [
                Binding::buffer(buffer(t[0])),
                Binding::buffer(buffer(t[1])),
                Binding::buffer(buffer(t[2])),
                Binding::buffer(buffer(t[3])),
                Binding::value(&command.params),
                Binding::buffer(&self.status),
                Binding::buffer(buffer(command.auxiliary.unwrap_or(t[0]))),
            ];
            // SAFETY: handles and shapes are validated when recording. Outputs
            // are fresh or explicitly shared state; dispatch order serializes them.
            unsafe {
                batch.dispatch_unchecked(
                    self.gpu.library.pipeline(command.kernel)?,
                    &args,
                    Grid::linear(command.threads, command.group),
                )?;
            }
        }
        let gpu_time = batch.commit_and_wait()?;
        let status = self.status.read()?[0];
        if status != 0 {
            return Err(Error::Arithmetic(status));
        }
        let mut result = Vec::with_capacity(outputs.len());
        for &t in outputs {
            let len = match t.kind {
                0 => t.len() * 4,
                2 => t.len().div_ceil(64),
                3 => t.len().div_ceil(4),
                5 | 6 => t.len() * 2,
                _ => t.len(),
            };
            let raw = self.buffers[t.allocation].as_mut().unwrap().read()?;
            let first = t.offset as usize;
            result.push(raw[first..first + len].to_vec());
        }
        for index in self.retired.drain(..) {
            self.buffers[index] = None;
        }
        self.poisoned = false;
        Ok(Execution {
            outputs: result,
            gpu_time,
            wall_time: start.elapsed(),
            dispatches: commands.len(),
            submissions: 1,
        })
    }
}
fn power(mut x: u64, mut n: u64, p: u64) -> u32 {
    let mut y = 1;
    while n > 0 {
        if n & 1 != 0 {
            y = y * x % p;
        }
        x = x * x % p;
        n >>= 1;
    }
    y as u32
}
fn prime(n: u32) -> bool {
    if n < 2 {
        return false;
    }
    let mut d = 2u64;
    while d * d <= n as u64 {
        if (n as u64).is_multiple_of(d) {
            return false;
        }
        d += if d == 2 { 1 } else { 2 };
    }
    true
}
fn ring_parameters(n: usize) -> Vec<u32> {
    let stride = 8 + 4 * n;
    let mut out = vec![0; 6 * stride];
    let mut candidate = (1u32 << 30) - 2 * n as u32 + 1;
    let mut primes = Vec::new();
    while primes.len() < 6 {
        if prime(candidate) {
            primes.push(candidate);
        }
        candidate -= 2 * n as u32;
    }
    for (i, &p) in primes.iter().enumerate() {
        let q = p as u64;
        let mut g = 2;
        while power(g, (q - 1) / 2, q) == 1 {
            g += 1;
        }
        let psi = power(g, (q - 1) / (2 * n) as u64, q) as u64;
        let invpsi = power(psi, q - 2, q) as u64;
        let pref = primes[..i].iter().fold(1u64, |x, &v| x * v as u64 % q);
        out[i * stride] = p;
        out[i * stride + 1] = power(n as u64, q - 2, q);
        out[i * stride + 2] = power(pref, q - 2, q);
        for (k, root) in [psi, psi * psi % q, invpsi * invpsi % q, invpsi]
            .into_iter()
            .enumerate()
        {
            let mut v = 1;
            for j in 0..n {
                out[i * stride + 8 + k * n + j] = v as u32;
                v = v * root % q;
            }
        }
    }
    out
}

/// Canonical arithmetic modulo 2^128 - 0xffffa7f7.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct F(u128);
impl F {
    const C: u128 = 0xffffa7f7;
    const P: u128 = u128::MAX - Self::C + 1;
    pub const fn zero() -> Self {
        Self(0)
    }
    pub const fn one() -> Self {
        Self(1)
    }
    pub fn from_u128(x: u128) -> Self {
        Self(if x >= Self::P { x - Self::P } else { x })
    }
    pub fn from_u64(x: u64) -> Self {
        Self(x as u128)
    }
    pub fn from_i64(x: i64) -> Self {
        if x < 0 {
            -Self(x.unsigned_abs() as u128)
        } else {
            Self(x as u128)
        }
    }
    pub fn to_canonical_u128(self) -> u128 {
        self.0
    }
}
impl std::ops::Add for F {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        let (v, carry) = self.0.overflowing_add(b.0);
        Self::from_u128(if carry { v + Self::C } else { v })
    }
}
impl std::ops::Sub for F {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Self(if self.0 >= b.0 {
            self.0 - b.0
        } else {
            Self::P - (b.0 - self.0)
        })
    }
}
impl std::ops::Neg for F {
    type Output = Self;
    fn neg(self) -> Self {
        if self.0 == 0 {
            self
        } else {
            Self(Self::P - self.0)
        }
    }
}
impl std::ops::Mul for F {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        let a: [u32; 4] = std::array::from_fn(|i| (self.0 >> (32 * i)) as u32);
        let b: [u32; 4] = std::array::from_fn(|i| (b.0 >> (32 * i)) as u32);
        let mut wide = [0u32; 8];
        for i in 0..4 {
            let mut carry = 0u64;
            for j in 0..4 {
                let t = a[i] as u64 * b[j] as u64 + wide[i + j] as u64 + carry;
                wide[i + j] = t as u32;
                carry = t >> 32;
            }
            wide[i + 4] = carry as u32;
        }
        let mut z = Self::zero();
        for &word in wide.iter().rev() {
            let correction = (z.0 >> 96) * Self::C + word as u128;
            let (v, carry) = (z.0 << 32).overflowing_add(correction);
            z = Self::from_u128(if carry { v + Self::C } else { v });
        }
        z
    }
}
impl std::ops::AddAssign for F {
    fn add_assign(&mut self, b: Self) {
        *self = *self + b;
    }
}

#[derive(Debug)]
pub struct MetalError(String);
impl fmt::Display for MetalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for MetalError {}

// All Objective-C objects and buffer access stay private to the recorder.
// +1 references use Owned; autoreleased command objects are retained explicitly.
#[cfg(target_os = "macos")]
mod native {
    use super::MetalError;
    use std::{
        collections::BTreeMap,
        ffi::{c_char, c_void, CStr},
        marker::PhantomData,
        mem, ptr,
        time::Duration,
    };
    type Id = *mut c_void;
    #[link(name = "objc")]
    unsafe extern "C" {
        fn objc_getClass(name: *const c_char) -> Id;
        fn sel_registerName(name: *const c_char) -> Id;
        fn objc_msgSend();
        fn objc_autoreleasePoolPush() -> Id;
        fn objc_autoreleasePoolPop(pool: Id);
    }
    #[link(name = "Metal", kind = "framework")]
    unsafe extern "C" {
        fn MTLCreateSystemDefaultDevice() -> Id;
    }
    #[link(name = "Foundation", kind = "framework")]
    unsafe extern "C" {}
    macro_rules! message {
        ($object:expr,$selector:literal,($($ty:ty),*) -> $return:ty $(,$arg:expr)*) => {{
            let selector=unsafe {sel_registerName(concat!($selector,"\0").as_ptr().cast())};
            let call:unsafe extern "C" fn(Id,Id,$($ty),*)->$return=unsafe{mem::transmute(objc_msgSend as unsafe extern "C" fn())};
            unsafe {call($object,selector,$($arg),*)}
        }};
    }
    struct Pool(Id);
    impl Pool {
        fn new() -> Self {
            Self(unsafe { objc_autoreleasePoolPush() })
        }
    }
    impl Drop for Pool {
        fn drop(&mut self) {
            unsafe { objc_autoreleasePoolPop(self.0) };
        }
    }
    struct Owned(Id);
    impl Owned {
        fn take(id: Id, what: &str) -> Result<Self, MetalError> {
            if id.is_null() {
                Err(MetalError(what.into()))
            } else {
                Ok(Self(id))
            }
        }
    }
    impl Drop for Owned {
        fn drop(&mut self) {
            message!(self.0,"release",()->());
        }
    }
    fn retained(id: Id) -> Result<Owned, MetalError> {
        Owned::take(message!(id,"retain",()->Id), "retain Metal object")
    }
    fn text(s: &str) -> Result<Owned, MetalError> {
        let class = unsafe { objc_getClass(c"NSString".as_ptr()) };
        let allocated = message!(class,"alloc",()->Id);
        Owned::take(
            message!(allocated,"initWithBytes:length:encoding:",(*const c_void,usize,usize)->Id,s.as_ptr().cast(),s.len(),4),
            "NSString allocation",
        )
    }
    fn diagnostic(error: Id, fallback: &str) -> MetalError {
        if error.is_null() {
            return MetalError(fallback.into());
        }
        let description = message!(error,"localizedDescription",()->Id);
        let bytes = message!(description,"UTF8String",()->*const c_char);
        if bytes.is_null() {
            MetalError(fallback.into())
        } else {
            MetalError(
                unsafe { CStr::from_ptr(bytes) }
                    .to_string_lossy()
                    .into_owned(),
            )
        }
    }
    pub(super) struct Device {
        raw: Owned,
        queue: Owned,
    }
    impl Device {
        pub fn system_default() -> Result<Self, MetalError> {
            let _pool = Pool::new();
            let raw = Owned::take(
                unsafe { MTLCreateSystemDefaultDevice() },
                "Metal device unavailable",
            )?;
            let queue = Owned::take(
                message!(raw.0,"newCommandQueue",()->Id),
                "Metal command queue",
            )?;
            Ok(Self { raw, queue })
        }
        fn allocate(
            &self,
            len: usize,
            input: Option<&[u32]>,
            clear: bool,
        ) -> Result<Buffer, MetalError> {
            let bytes = len
                .checked_mul(4)
                .ok_or_else(|| MetalError("buffer length overflow".into()))?;
            let limit = message!(self.raw.0,"maxBufferLength",()->usize);
            if bytes == 0 || bytes > limit {
                return Err(MetalError("buffer length exceeds device limit".into()));
            }
            let id = match input {
                Some(data) => {
                    message!(self.raw.0,"newBufferWithBytes:length:options:",(*const c_void,usize,usize)->Id,data.as_ptr().cast(),bytes,0)
                }
                None => {
                    message!(self.raw.0,"newBufferWithLength:options:",(usize,usize)->Id,bytes,0)
                }
            };
            let raw = Owned::take(id, "Metal buffer allocation")?;
            if input.is_none() && clear {
                let pointer = message!(raw.0,"contents",()->*mut u32);
                if pointer.is_null() {
                    return Err(MetalError("Metal shared storage unavailable".into()));
                }
                unsafe {
                    ptr::write_bytes(pointer, 0, len);
                }
            }
            Ok(Buffer { raw, len })
        }
    }
    pub(super) struct Buffer {
        raw: Owned,
        len: usize,
    }
    impl Buffer {
        pub fn zeroed(device: &Device, len: usize) -> Result<Self, MetalError> {
            device.allocate(len, None, true)
        }
        // GPU-only output. No host slice exists until a successful completion.
        pub fn writer(device: &Device, len: usize) -> Result<Self, MetalError> {
            device.allocate(len, None, false)
        }
        pub fn from_slice(device: &Device, data: &[u32]) -> Result<Self, MetalError> {
            device.allocate(data.len(), Some(data), false)
        }
        // Only called after the single completion wait in Program::execute.
        pub fn read(&mut self) -> Result<&[u32], MetalError> {
            let pointer = message!(self.raw.0,"contents",()->*const u32);
            if pointer.is_null() {
                return Err(MetalError("Metal shared readback".into()));
            }
            Ok(unsafe { std::slice::from_raw_parts(pointer, self.len) })
        }
    }
    pub(super) struct Pipeline {
        raw: Owned,
    }
    impl Pipeline {
        pub fn thread_execution_width(&self) -> usize {
            message!(self.raw.0,"threadExecutionWidth",()->usize)
        }
    }
    pub(super) struct ShaderLibrary {
        pipelines: BTreeMap<&'static str, Pipeline>,
    }
    impl ShaderLibrary {
        pub fn compile(
            device: &Device,
            source: &str,
            names: &[&'static str],
        ) -> Result<Self, MetalError> {
            let _pool = Pool::new();
            let source = text(source)?;
            let mut error = ptr::null_mut();
            let raw = message!(device.raw.0,"newLibraryWithSource:options:error:",(Id,Id,*mut Id)->Id,source.0,ptr::null_mut(),&mut error);
            if raw.is_null() {
                return Err(diagnostic(error, "Metal shader compilation"));
            }
            let library = Owned::take(raw, "Metal library")?;
            let mut pipelines = BTreeMap::new();
            for &name in names {
                let label = text(name)?;
                let function = Owned::take(
                    message!(library.0,"newFunctionWithName:",(Id)->Id,label.0),
                    name,
                )?;
                let mut error = ptr::null_mut();
                let raw = message!(device.raw.0,"newComputePipelineStateWithFunction:error:",(Id,*mut Id)->Id,function.0,&mut error);
                if raw.is_null() {
                    return Err(diagnostic(error, "Metal pipeline compilation"));
                }
                pipelines.insert(
                    name,
                    Pipeline {
                        raw: Owned::take(raw, name)?,
                    },
                );
            }
            Ok(Self { pipelines })
        }
        pub fn pipeline(&self, name: &str) -> Result<&Pipeline, MetalError> {
            self.pipelines
                .get(name)
                .ok_or_else(|| MetalError(format!("unknown kernel {name}")))
        }
    }
    pub(super) enum Binding<'a> {
        Buffer(&'a Buffer),
        Value(&'a [u32; 24]),
    }
    impl<'a> Binding<'a> {
        pub fn buffer(b: &'a Buffer) -> Self {
            Self::Buffer(b)
        }
        pub fn value(v: &'a [u32; 24]) -> Self {
            Self::Value(v)
        }
    }
    pub(super) struct Grid {
        threads: usize,
        group: usize,
    }
    impl Grid {
        pub fn linear(threads: usize, group: usize) -> Self {
            Self { threads, group }
        }
    }
    #[repr(C)]
    struct Dimensions {
        width: usize,
        height: usize,
        depth: usize,
    }
    pub(super) struct Batch<'a> {
        command: Owned,
        encoder: Owned,
        _buffers: PhantomData<&'a Buffer>,
        _pool: Pool,
    }
    impl<'a> Batch<'a> {
        pub fn new(device: &Device) -> Result<Self, MetalError> {
            let pool = Pool::new();
            let command = retained(message!(device.queue.0,"commandBuffer",()->Id))?;
            let encoder = retained(message!(command.0,"computeCommandEncoder",()->Id))?;
            Ok(Self {
                command,
                encoder,
                _buffers: PhantomData,
                _pool: pool,
            })
        }
        pub unsafe fn dispatch_unchecked(
            &mut self,
            pipeline: &Pipeline,
            bindings: &[Binding<'a>],
            grid: Grid,
        ) -> Result<(), MetalError> {
            let max = message!(pipeline.raw.0,"maxTotalThreadsPerThreadgroup",()->usize);
            if grid.group == 0 || grid.group > max {
                return Err(MetalError("threadgroup size exceeds kernel limit".into()));
            }
            message!(self.encoder.0,"setComputePipelineState:",(Id)->(),pipeline.raw.0);
            for (i, binding) in bindings.iter().enumerate() {
                match binding {
                    Binding::Buffer(b) => {
                        message!(self.encoder.0,"setBuffer:offset:atIndex:",(Id,usize,usize)->(),b.raw.0,0,i)
                    }
                    Binding::Value(v) => {
                        message!(self.encoder.0,"setBytes:length:atIndex:",(*const c_void,usize,usize)->(),v.as_ptr().cast(),96,i)
                    }
                }
            }
            let groups = Dimensions {
                width: grid.threads.div_ceil(grid.group),
                height: 1,
                depth: 1,
            };
            let size = Dimensions {
                width: grid.group,
                height: 1,
                depth: 1,
            };
            message!(self.encoder.0,"dispatchThreadgroups:threadsPerThreadgroup:",(Dimensions,Dimensions)->(),groups,size);
            Ok(())
        }
        pub fn commit_and_wait(self) -> Result<Duration, MetalError> {
            message!(self.encoder.0,"endEncoding",()->());
            message!(self.command.0,"commit",()->());
            message!(self.command.0,"waitUntilCompleted",()->());
            if message!(self.command.0,"status",()->usize) != 4 {
                return Err(diagnostic(
                    message!(self.command.0,"error",()->Id),
                    "Metal command failed",
                ));
            }
            let start = message!(self.command.0,"GPUStartTime",()->f64);
            let end = message!(self.command.0,"GPUEndTime",()->f64);
            Ok(Duration::from_secs_f64((end - start).max(0.)))
        }
    }
}
#[cfg(target_os = "macos")]
use native::{Batch, Binding, Buffer, Device, Grid, ShaderLibrary};

/// One resident native overwrite-mode Keccak transcript. It is never read back.
pub struct Transcript {
    state: Tensor,
}
#[derive(Clone, Copy)]
pub struct Wire {
    pub storage: Tensor,
    nonce_at: Option<usize>,
}
impl Wire {
    pub fn bytes(self, words: &[u32]) -> Result<Vec<u8>> {
        let mut bytes: Vec<_> = words.iter().flat_map(|&x| x.to_le_bytes()).collect();
        if let Some(at) = self.nonce_at {
            let len = *words.get(at / 4 + 3).ok_or(Error::Shape("wire length"))? as usize;
            if len > 10 || at + len > bytes.len() {
                return Err(Error::Shape("nonce encoding length"));
            }
            bytes.truncate(at + len);
        }
        Ok(bytes)
    }
}
pub struct Reduction {
    pub point: Tensor,
    pub claim: Tensor,
    pub left: Tensor,
    pub right: Tensor,
    pub messages: Vec<Wire>,
}
fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks(4)
        .map(|b| {
            let mut x = [0u8; 4];
            x[..b.len()].copy_from_slice(b);
            u32::from_le_bytes(x)
        })
        .collect()
}
fn length_prefix(bytes: &[u8], out: &mut Vec<u8>) {
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(bytes);
    out.resize(out.len().next_multiple_of(8), 0);
}
fn challenge_candidates(count: usize) -> Result<u32> {
    for spare in 0..=64usize {
        let total = count
            .checked_add(spare)
            .ok_or(Error::Shape("challenge size"))?;
        let bits = usize::BITS - total.saturating_sub(1).leading_zeros();
        if bits < 96 && (spare + 1) * (96 - bits as usize) >= 161 {
            return size(total);
        }
    }
    Err(Error::Shape("challenge rejection budget"))
}
fn work_bits(loss: u64) -> Result<u32> {
    let bits = 64 - loss.leading_zeros();
    if bits > 57 {
        return Err(Error::Shape("native PoW limit"));
    }
    Ok(bits)
}
impl Program<'_> {
    /// The session identifier is SHAKE128 Init(domain)||tag for Akita v8.
    /// It is public protocol data, not an imported hash/transcript implementation.
    pub fn transcript(&mut self, session: &[u8], descriptor: &[u8]) -> Result<Transcript> {
        const ID: [u8; 32] = [
            0xfc, 0x35, 0x0b, 0xc8, 0x2d, 0xea, 0x48, 0x5b, 0x3a, 0x18, 0xb3, 0x1a, 0x78, 0x45,
            0xe8, 0xa0, 0x2d, 0x86, 0x31, 0xed, 0x8a, 0xdd, 0x01, 0x34, 0x1e, 0x45, 0x88, 0x1e,
            0xaa, 0xc3, 0x75, 0x7e,
        ];
        let mut prefix = ID.to_vec();
        length_prefix(session, &mut prefix);
        let mut tag = [0u8; 32];
        let label = b"akita-pcs/transcript/v8/sha3";
        tag[..label.len()].copy_from_slice(label);
        prefix.extend_from_slice(&tag);
        length_prefix(descriptor, &mut prefix);
        let encoded = words(&prefix);
        let input = self.allocation(encoded.len(), encoded.len(), 4, Some(&encoded))?;
        let state = self.output(52, 4)?;
        let dummy = self.output(12, 4)?;
        self.record(
            "channel",
            [state, input, dummy, dummy],
            &[0, prefix.len() as u32, 0, 0, 0],
            THREADS,
            THREADS,
        )?;
        Ok(Transcript { state })
    }
    /// Bind a GPU-generated public commitment, claim or fixed-count message.
    pub fn send_fields(&mut self, t: &mut Transcript, values: Tensor) -> Result<Wire> {
        self.check(t.state, Some(4))?;
        self.check(values, Some(0))?;
        self.record(
            "channel",
            [t.state, values, values, values],
            &[1, (values.len() * 16) as u32, 0, 0, 0],
            THREADS,
            THREADS,
        )?;
        Ok(Wire {
            storage: values,
            nonce_at: None,
        })
    }
    /// Apply native bounded work, then draw a fixed-budget rejection pool.
    /// The public statement must already bind the site's loss and order.
    pub fn challenges(
        &mut self,
        t: &mut Transcript,
        count: usize,
        loss: u64,
    ) -> Result<(Tensor, Wire)> {
        self.check(t.state, Some(4))?;
        let candidates = challenge_candidates(count)?;
        let bits = work_bits(loss)?;
        let values = self.output(count, 0)?;
        let wire = self.output(12, 4)?;
        self.record(
            "channel",
            [t.state, values, values, wire],
            &[2, 0, bits, count as u32, candidates],
            THREADS,
            THREADS,
        )?;
        Ok((
            values,
            Wire {
                storage: wire,
                nonce_at: Some(0),
            },
        ))
    }
    /// Reduce an inner-product claim. Terminal values remain GPU handles for
    /// the next relation or PCS; this reduction alone is not a complete proof.
    pub fn quadratic_sumcheck(
        &mut self,
        t: &mut Transcript,
        mut a: Tensor,
        mut b: Tensor,
        claim: Tensor,
        loss: u64,
    ) -> Result<Reduction> {
        self.check(t.state, Some(4))?;
        self.numeric(a)?;
        self.numeric(b)?;
        self.check(claim, Some(0))?;
        if a.len != b.len || a.len < 2 || !a.len.is_power_of_two() || claim.len() != 1 || loss < 2 {
            return Err(Error::Shape("sumcheck statement"));
        }
        let rounds = a.len.ilog2() as usize;
        let control = self.output(rounds + 3, 0)?;
        let dummy = self.output(12, 4)?;
        self.record(
            "sumcheck_start",
            [t.state, claim, control, dummy],
            &[],
            THREADS,
            THREADS,
        )?;
        let bits = work_bits(loss)?;
        let mut messages = Vec::with_capacity(rounds);
        for round in 0..rounds {
            if a.len() <= 256 {
                let remaining = rounds - round;
                let wire = self.output(12 * remaining, 4)?;
                self.record(
                    "sumcheck_tail",
                    [a, b, control, wire],
                    &[round as u32, bits, t.state.offset, rounds as u32],
                    THREADS,
                    THREADS,
                )?;
                self.commands.last_mut().unwrap().auxiliary = Some(t.state);
                for j in 0..remaining {
                    messages.push(Wire {
                        storage: Tensor {
                            offset: (12 * j) as u32,
                            len: 12,
                            ..wire
                        },
                        nonce_at: Some(32),
                    });
                }
                a = Tensor {
                    offset: (4 * (rounds + 1)) as u32,
                    len: 1,
                    ..control
                };
                b = Tensor {
                    offset: (4 * (rounds + 2)) as u32,
                    len: 1,
                    ..control
                };
                break;
            }
            let partials = self.quadratic_coefficients(a, b)?;
            let wire = self.output(12, 4)?;
            self.record(
                "sumcheck_round",
                [t.state, partials, control, wire],
                &[round as u32, bits],
                THREADS,
                THREADS,
            )?;
            let challenge = Tensor {
                offset: (4 * (round + 1)) as u32,
                len: 1,
                ..control
            };
            let identical =
                a.allocation == b.allocation && a.offset == b.offset && a.kind == b.kind;
            a = self.fold(a, challenge)?;
            b = if identical {
                a
            } else {
                self.fold(b, challenge)?
            };
            messages.push(Wire {
                storage: wire,
                nonce_at: Some(32),
            });
        }
        self.record("sumcheck_end", [a, b, control, dummy], &[], 1, 1)?;
        Ok(Reduction {
            point: Tensor {
                offset: 4,
                len: rounds as u32,
                ..control
            },
            claim: Tensor { len: 1, ..control },
            left: a,
            right: b,
            messages,
        })
    }
}

impl Program<'_> {
    /// Public SHAKE256PagedV1 stream, with the exact native page domains.
    /// Derivation, key transforms and private commitment work share one queue.
    pub fn public_setup(&mut self, seed: [u8; 32], count: usize) -> Result<Tensor> {
        fn item(out: &mut Vec<u8>, label: &[u8], value: &[u8]) {
            out.extend_from_slice(&(label.len() as u64).to_le_bytes());
            out.extend_from_slice(label);
            out.extend_from_slice(&(value.len() as u64).to_le_bytes());
            out.extend_from_slice(value);
        }
        let mut prefix = Vec::new();
        item(
            &mut prefix,
            b"domain",
            b"akita/commitment/public-field-stream",
        );
        item(&mut prefix, b"derivation", b"shake256-paged-v1");
        item(&mut prefix, b"page_field_elements", &4096u64.to_le_bytes());
        item(&mut prefix, b"seed", &seed);
        let mut modulus = [0u8; 32];
        modulus[16..].copy_from_slice(&(u128::MAX - 0xffffa7f7 + 1).to_be_bytes());
        item(&mut prefix, b"field", &modulus);
        // The page value is emitted by the shader; retain its length prefix here.
        prefix.extend_from_slice(&4u64.to_le_bytes());
        prefix.extend_from_slice(b"page");
        prefix.extend_from_slice(&8u64.to_le_bytes());
        let data = words(&prefix);
        let parameters = self.allocation(data.len(), data.len(), 4, Some(&data))?;
        let output = self.output(count, 0)?;
        self.record(
            "setup_pages",
            [parameters, parameters, parameters, output],
            &[prefix.len() as u32],
            count.div_ceil(4096),
            32,
        )?;
        Ok(output)
    }
    /// Balanced digits in [ring, digit, coefficient] order. The source field
    /// is centered first; insufficient depth rejects rather than losing a carry.
    pub fn balanced_digits(
        &mut self,
        source: Tensor,
        bits: u32,
        depth: usize,
        degree: usize,
    ) -> Result<Tensor> {
        self.check(source, Some(0))?;
        if !(1..=7).contains(&bits)
            || depth == 0
            || depth > 128
            || degree < 4
            || !degree.is_power_of_two()
            || !source.len().is_multiple_of(degree)
        {
            return Err(Error::Shape("balanced digit geometry"));
        }
        let len = extent(source.len(), depth)?;
        let output = self.allocation(len.div_ceil(4), len, 3, None)?;
        self.record(
            "balanced_digits",
            [source, source, source, output],
            &[bits, depth as u32, degree as u32],
            source.len() / 4,
            THREADS,
        )?;
        Ok(output)
    }
}

pub struct Affine {
    pub weights: Tensor,
    pub bias: Tensor,
    pub input: usize,
    pub output: usize,
}
pub struct Normalization {
    pub gain: Tensor,
    pub bias: Tensor,
    pub epsilon: u64,
    pub centered: bool,
}
pub struct Normalized {
    pub values: Tensor,
    pub quotient: Tensor,
    pub division_remainder: Tensor,
    pub product_remainder: Tensor,
    pub statistics: Tensor,
}
pub struct Activation {
    pub correction: Tensor,
    pub lower: i32,
}
pub struct Activated {
    pub values: Tensor,
    pub activated: Tensor,
    pub remainder: Tensor,
}
pub struct Mlp {
    pub up: Affine,
    pub gate: Option<Affine>,
    pub down: Affine,
    pub activation: Activation,
}
pub struct FeedForward {
    pub up: Projection,
    pub gate: Option<Projection>,
    pub product: Activated,
    pub down: Projection,
}
impl Program<'_> {
    pub fn affine(
        &mut self,
        input: Tensor,
        rows: usize,
        weights: &Affine,
        fraction: u32,
    ) -> Result<Projection> {
        self.projection(
            input,
            weights.weights,
            weights.bias,
            [rows, weights.input, weights.output],
            fraction,
        )
    }
    pub fn normalize(
        &mut self,
        input: Tensor,
        rows: usize,
        width: usize,
        fraction: u32,
        weights: &Normalization,
    ) -> Result<Normalized> {
        self.check(input, Some(1))?;
        self.check(weights.gain, Some(1))?;
        self.check(weights.bias, Some(1))?;
        let n = extent(rows, width)?;
        if input.len() != n
            || weights.gain.len() != width
            || weights.bias.len() != width
            || fraction > 30
            || weights.epsilon == 0
        {
            return Err(Error::Shape("normalization parameters"));
        }
        let statistics = self.output(extent(rows, 16)?, 4)?;
        self.record(
            "norm_statistics",
            [input, input, input, statistics],
            &[
                width as u32,
                weights.centered as u32,
                weights.epsilon as u32,
                (weights.epsilon >> 32) as u32,
            ],
            rows,
            THREADS,
        )?;
        let storage = self.allocation(extent(n, 6)?, n, 1, None)?;
        self.record(
            "normalize",
            [input, weights.gain, weights.bias, storage],
            &[width as u32, fraction, statistics.offset],
            n,
            THREADS,
        )?;
        self.commands.last_mut().unwrap().auxiliary = Some(statistics);
        Ok(Normalized {
            values: storage,
            quotient: Tensor {
                offset: n as u32,
                kind: 5,
                ..storage
            },
            division_remainder: Tensor {
                offset: (3 * n) as u32,
                kind: 6,
                ..storage
            },
            product_remainder: Tensor {
                offset: (5 * n) as u32,
                kind: 1,
                ..storage
            },
            statistics,
        })
    }
    pub fn activate(
        &mut self,
        up: Tensor,
        gate: Option<Tensor>,
        fraction: u32,
        table: &Activation,
    ) -> Result<Activated> {
        self.check(up, Some(1))?;
        self.check(table.correction, Some(1))?;
        let source = gate.unwrap_or(up);
        self.check(source, Some(1))?;
        if source.len != up.len || fraction > 30 {
            return Err(Error::Shape("activation dimensions"));
        }
        let n = up.len();
        let values = self.allocation(extent(n, 3)?, n, 1, None)?;
        self.record(
            "activate",
            [up, source, table.correction, values],
            &[table.lower as u32, fraction, gate.is_some() as u32],
            n,
            THREADS,
        )?;
        Ok(Activated {
            values,
            activated: Tensor {
                offset: n as u32,
                ..values
            },
            remainder: Tensor {
                offset: (2 * n) as u32,
                kind: 1,
                ..values
            },
        })
    }
    pub fn mlp(
        &mut self,
        input: Tensor,
        rows: usize,
        fraction: u32,
        weights: &Mlp,
    ) -> Result<FeedForward> {
        if weights.up.output != weights.down.input
            || weights.up.input != weights.down.output
            || weights
                .gate
                .as_ref()
                .is_some_and(|g| g.input != weights.up.input || g.output != weights.up.output)
        {
            return Err(Error::Shape("MLP dimensions"));
        }
        let up = self.affine(input, rows, &weights.up, fraction)?;
        let gate = weights
            .gate
            .as_ref()
            .map(|g| self.affine(input, rows, g, fraction))
            .transpose()?;
        let product = self.activate(
            up.values,
            gate.as_ref().map(|g| g.values),
            fraction,
            &weights.activation,
        )?;
        let down = self.affine(product.values, rows, &weights.down, fraction)?;
        Ok(FeedForward {
            up,
            gate,
            product,
            down,
        })
    }
}

pub struct Rotary {
    pub cos: Tensor,
    pub sin: Tensor,
}
pub struct SoftmaxTables {
    probabilities: Tensor,
    sums: Tensor,
    limit: i32,
    max_rows: usize,
}
pub struct Attention {
    pub queries: Affine,
    pub keys: Affine,
    pub values: Affine,
    pub output: Affine,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
    pub query_norm: Option<Normalization>,
    pub key_norm: Option<Normalization>,
    pub rotary: Option<Rotary>,
    pub tables: SoftmaxTables,
    pub scale: i32,
    pub causal: bool,
}
pub struct AttentionTile {
    pub first: usize,
    pub rows: usize,
    pub scores: Projection,
    pub probabilities: Tensor,
    pub addresses: Tensor,
    pub excess: Tensor,
    pub shifts: Tensor,
    pub below: Tensor,
    pub above: Tensor,
    pub product: Projection,
}
pub struct AttentionForward {
    pub queries: Projection,
    pub keys: Projection,
    pub values: Projection,
    pub query_norm: Option<Normalized>,
    pub key_norm: Option<Normalized>,
    pub query_rotary: Option<Projection>,
    pub key_rotary: Option<Projection>,
    pub joined: Tensor,
    pub output: Projection,
}
impl Program<'_> {
    pub fn softmax_tables(
        &mut self,
        probabilities: &[i32],
        sums: &[i32],
        limit: i32,
        max_rows: usize,
    ) -> Result<SoftmaxTables> {
        let len = sums.len();
        if len < 2
            || !len.is_power_of_two()
            || probabilities.len() != len
            || limit <= 0
            || max_rows == 0
            || probabilities.iter().any(|&v| v < 0)
            || sums.iter().any(|&v| v < 0)
            || sums.windows(2).any(|w| w[0] < w[1])
            || sums[len - 2] != sums[len - 1]
            || max_rows as u128 * sums[len - 1] as u128 > limit as u128
        {
            return Err(Error::Shape("softmax table contract"));
        }
        Ok(SoftmaxTables {
            probabilities: self.integers(probabilities)?,
            sums: self.integers(sums)?,
            limit,
            max_rows,
        })
    }
    pub fn rotary(
        &mut self,
        input: Tensor,
        shape: [usize; 3],
        fraction: u32,
        table: &Rotary,
    ) -> Result<Projection> {
        let [rows, heads, width] = shape;
        self.check(input, Some(1))?;
        self.check(table.cos, Some(1))?;
        self.check(table.sin, Some(1))?;
        let n = extent(extent(rows, heads)?, width)?;
        if width < 2
            || !width.is_power_of_two()
            || input.len() != n
            || table.cos.len() != extent(rows, width / 2)?
            || table.sin.len != table.cos.len
            || fraction > 30
        {
            return Err(Error::Shape("rotary dimensions"));
        }
        let values = self.allocation(extent(n, 2)?, n, 1, None)?;
        self.record(
            "rotary",
            [input, table.cos, table.sin, values],
            &[heads as u32, width as u32, fraction],
            n,
            THREADS,
        )?;
        Ok(Projection {
            values,
            remainders: Tensor {
                offset: n as u32,
                kind: 1,
                ..values
            },
        })
    }
    /// A tile callback may persist witnesses and explicitly finish a streaming
    /// window. It receives no committed hidden-state boundary or CPU tensor.
    pub fn attention(
        &mut self,
        input: Tensor,
        rows: usize,
        fraction: u32,
        weights: &Attention,
        mut tile: impl FnMut(&mut Self, &AttentionTile) -> Result<()>,
    ) -> Result<AttentionForward> {
        let heads = weights.query_heads;
        let kv = weights.kv_heads;
        let d = weights.head_width;
        if rows > weights.tables.max_rows
            || heads == 0
            || kv == 0
            || !heads.is_multiple_of(kv)
            || d == 0
            || fraction > 30
            || weights.queries.output != extent(heads, d)?
            || weights.keys.output != extent(kv, d)?
            || weights.values.output != weights.keys.output
            || weights.output.input != weights.queries.output
            || weights.queries.input != weights.keys.input
            || weights.queries.input != weights.values.input
        {
            return Err(Error::Shape("attention dimensions"));
        }
        let queries = self.affine(input, rows, &weights.queries, fraction)?;
        let keys = self.affine(input, rows, &weights.keys, fraction)?;
        let values = self.affine(input, rows, &weights.values, fraction)?;
        let query_norm = weights
            .query_norm
            .as_ref()
            .map(|w| self.normalize(queries.values, rows * heads, d, fraction, w))
            .transpose()?;
        let key_norm = weights
            .key_norm
            .as_ref()
            .map(|w| self.normalize(keys.values, rows * kv, d, fraction, w))
            .transpose()?;
        let q = query_norm.as_ref().map_or(queries.values, |w| w.values);
        let k = key_norm.as_ref().map_or(keys.values, |w| w.values);
        let query_rotary = weights
            .rotary
            .as_ref()
            .map(|w| self.rotary(q, [rows, heads, d], fraction, w))
            .transpose()?;
        let key_rotary = weights
            .rotary
            .as_ref()
            .map(|w| self.rotary(k, [rows, kv, d], fraction, w))
            .transpose()?;
        let q = query_rotary.as_ref().map_or(q, |w| w.values);
        let k = key_rotary.as_ref().map_or(k, |w| w.values);
        let joined = self.output(extent(extent(rows, heads)?, d)?, 1)?;
        for first in (0..rows).step_by(32) {
            let count = 32.min(rows - first);
            let cells = extent(extent(count, heads)?, rows)?;
            let head_rows = extent(count, heads)?;
            let op = [
                rows as u32,
                first as u32,
                count as u32,
                heads as u32,
                kv as u32,
                d as u32,
                weights.scale as u32,
                fraction,
                weights.causal as u32,
            ];
            let scores = self.allocation(
                extent(cells, if fraction <= 15 { 2 } else { 3 })?,
                cells,
                1,
                None,
            )?;
            self.record("attention_scores", [q, k, k, scores], &op, cells, THREADS)?;
            let statistics = self.output(extent(head_rows, 6)?, 4)?;
            let mut soft = op;
            soft[6] = weights.tables.limit as u32;
            self.record(
                "softmax_rows",
                [scores, weights.tables.sums, weights.tables.sums, statistics],
                &soft,
                head_rows * THREADS,
                THREADS,
            )?;
            let probabilities = self.allocation(extent(cells, 4)?, cells, 1, None)?;
            self.record(
                "softmax_values",
                [
                    scores,
                    weights.tables.probabilities,
                    statistics,
                    probabilities,
                ],
                &soft,
                cells,
                THREADS,
            )?;
            let n = extent(head_rows, d)?;
            let product = self.allocation(extent(n, 2)?, n, 1, None)?;
            self.record(
                "attention_values",
                [probabilities, values.values, values.values, product],
                &op,
                n,
                THREADS,
            )?;
            let destination = Tensor {
                offset: (first * heads * d) as u32,
                len: n as u32,
                ..joined
            };
            self.record(
                "scatter",
                [product, product, product, destination],
                &[],
                n,
                THREADS,
            )?;
            let trace = AttentionTile {
                first,
                rows: count,
                scores: Projection {
                    values: scores,
                    remainders: Tensor {
                        offset: cells as u32,
                        kind: if fraction <= 15 { 1 } else { 6 },
                        ..scores
                    },
                },
                probabilities,
                addresses: Tensor {
                    offset: cells as u32,
                    ..probabilities
                },
                excess: Tensor {
                    offset: (2 * cells) as u32,
                    kind: 6,
                    ..probabilities
                },
                shifts: Tensor {
                    len: head_rows as u32,
                    kind: 5,
                    ..statistics
                },
                below: Tensor {
                    offset: (2 * head_rows) as u32,
                    len: head_rows as u32,
                    kind: 6,
                    ..statistics
                },
                above: Tensor {
                    offset: (4 * head_rows) as u32,
                    len: head_rows as u32,
                    kind: 6,
                    ..statistics
                },
                product: Projection {
                    values: product,
                    remainders: Tensor {
                        offset: n as u32,
                        kind: 1,
                        ..product
                    },
                },
            };
            tile(self, &trace)?;
        }
        let output = self.affine(joined, rows, &weights.output, fraction)?;
        Ok(AttentionForward {
            queries,
            keys,
            values,
            query_norm,
            key_norm,
            query_rotary,
            key_rotary,
            joined,
            output,
        })
    }
}

pub struct DecoderLayer {
    pub attention_norm: Normalization,
    pub attention: Attention,
    pub mlp_norm: Normalization,
    pub mlp: Mlp,
}
pub struct Qwen3 {
    pub embeddings: Tensor,
    pub layers: Vec<DecoderLayer>,
    pub final_norm: Normalization,
    pub width: usize,
    pub fraction: u32,
}
pub struct LayerForward {
    pub input: Tensor,
    pub attention_norm: Normalized,
    pub attention: AttentionForward,
    pub residual: Tensor,
    pub mlp_norm: Normalized,
    pub mlp: FeedForward,
    pub output: Tensor,
}
/// A recorder owns witness persistence and explicit streaming boundaries.
/// Calls follow the literal model order; there is no mutable evaluation registry.
pub trait Recorder {
    fn tile(&mut self, program: &mut Program<'_>, layer: usize, tile: &AttentionTile)
        -> Result<()>;
    fn layer(
        &mut self,
        program: &mut Program<'_>,
        layer: usize,
        trace: &LayerForward,
    ) -> Result<()>;
}
impl Program<'_> {
    pub fn embedding(&mut self, tokens: Tensor, table: Tensor, width: usize) -> Result<Tensor> {
        self.check(tokens, Some(1))?;
        self.check(table, Some(1))?;
        if width == 0 || !table.len().is_multiple_of(width) {
            return Err(Error::Shape("embedding dimensions"));
        }
        let output = self.output(extent(tokens.len(), width)?, 1)?;
        self.record(
            "embedding",
            [tokens, table, table, output],
            &[width as u32, (table.len() / width) as u32],
            output.len(),
            THREADS,
        )?;
        Ok(output)
    }
    /// Qwen3 decoder body through final RMSNorm. Output-head selection and
    /// the reverse proof are separate obligations, not implied by this call.
    pub fn qwen3_hidden(
        &mut self,
        tokens: Tensor,
        model: &Qwen3,
        recorder: &mut impl Recorder,
    ) -> Result<Normalized> {
        if model.layers.is_empty() || model.fraction > 30 || model.final_norm.centered {
            return Err(Error::Shape("Qwen3 parameters"));
        }
        let rows = tokens.len();
        let mut value = self.embedding(tokens, model.embeddings, model.width)?;
        for (index, layer) in model.layers.iter().enumerate() {
            if layer.attention_norm.centered
                || layer.mlp_norm.centered
                || !layer.attention.causal
                || layer.attention.rotary.is_none()
                || layer.attention.query_norm.is_none()
                || layer.attention.key_norm.is_none()
                || layer.mlp.gate.is_none()
            {
                return Err(Error::Shape("Qwen3 decoder structure"));
            }
            let norm = self.normalize(
                value,
                rows,
                model.width,
                model.fraction,
                &layer.attention_norm,
            )?;
            let attention = self.attention(
                norm.values,
                rows,
                model.fraction,
                &layer.attention,
                |p, t| recorder.tile(p, index, t),
            )?;
            let residual = self.add(value, attention.output.values)?;
            let mlp_norm =
                self.normalize(residual, rows, model.width, model.fraction, &layer.mlp_norm)?;
            let mlp = self.mlp(mlp_norm.values, rows, model.fraction, &layer.mlp)?;
            let output = self.add(residual, mlp.down.values)?;
            let trace = LayerForward {
                input: value,
                attention_norm: norm,
                attention,
                residual,
                mlp_norm,
                mlp,
                output,
            };
            recorder.layer(self, index, &trace)?;
            value = output;
        }
        self.normalize(value, rows, model.width, model.fraction, &model.final_norm)
    }
}

/// An evaluation obligation. Its producer relation or PCS must authenticate it.
#[derive(Clone, Copy)]
pub struct Evaluation {
    pub point: Tensor,
    pub value: Tensor,
}
pub struct PolynomialReduction {
    pub evaluation: Evaluation,
    pub claim: Tensor,
    pub messages: Vec<Wire>,
}
pub struct ProjectionReduction {
    pub input: Evaluation,
    pub weight: Evaluation,
    pub remainder: Evaluation,
    pub remainder_message: Wire,
    pub sumcheck: Reduction,
}
impl Program<'_> {
    fn coordinates(&self, point: Tensor, first: usize, len: usize) -> Result<Tensor> {
        self.check(point, Some(0))?;
        if first > point.len() || len > point.len() - first {
            return Err(Error::Shape("evaluation coordinates"));
        }
        Ok(Tensor {
            offset: point.offset + 4 * first as u32,
            len: len as u32,
            ..point
        })
    }
    // Two suffix tables reconstruct every equality weight without an N-entry table.
    fn split_equality(&mut self, point: Tensor, first: usize) -> Result<(Tensor, u32)> {
        self.check(point, Some(0))?;
        if first > point.len() || point.len() > 30 {
            return Err(Error::Shape("equality domain"));
        }
        let remaining = point.len() - first;
        let low = remaining / 2;
        let count = (1usize << low) + (1usize << (remaining - low));
        let table = self.output(count, 0)?;
        self.record(
            "eq_split",
            [point, point, point, table],
            &[first as u32, low as u32, remaining as u32],
            count,
            THREADS,
        )?;
        Ok((table, low as u32))
    }
    fn field_map(&mut self, source: Tensor, image: bool) -> Result<Tensor> {
        self.numeric(source)?;
        let result = self.output(source.len(), 0)?;
        self.record(
            "field_map",
            [source, source, source, result],
            &[image as u32],
            source.len(),
            THREADS,
        )?;
        Ok(result)
    }
    /// Normalized equality-factored Sumcheck for sum_x eq(anchor,x) P(source(x)).
    /// The caller must already bind P, anchor, degree and loss to its statement.
    /// The returned source evaluation remains an authentication obligation.
    pub fn polynomial_sumcheck(
        &mut self,
        transcript: &mut Transcript,
        mut source: Tensor,
        polynomial: Tensor,
        anchor: Tensor,
        claim: Tensor,
        loss: u64,
    ) -> Result<PolynomialReduction> {
        self.numeric(source)?;
        for t in [polynomial, anchor, claim] {
            self.check(t, Some(0))?;
        }
        self.check(transcript.state, Some(4))?;
        let degree = polynomial
            .len()
            .checked_sub(1)
            .ok_or(Error::Shape("polynomial degree"))?;
        if !(1..=4).contains(&degree)
            || source.len() < 2
            || !source.len().is_power_of_two()
            || anchor.len() != source.len().ilog2() as usize
            || claim.len() != 1
            || loss < degree as u64 + 1
        {
            return Err(Error::Shape("equality-factored statement"));
        }
        let rounds = anchor.len();
        let control = self.output(rounds + 1, 0)?;
        let dummy = self.output(12, 4)?;
        self.record(
            "sumcheck_start",
            [transcript.state, claim, control, dummy],
            &[],
            THREADS,
            THREADS,
        )?;
        let bits = work_bits(loss)?;
        let mut messages = Vec::with_capacity(rounds);
        for round in 0..rounds {
            let (equality, low) = self.split_equality(anchor, round + 1)?;
            let groups = (source.len() / 2).div_ceil(THREADS);
            let partials = self.output(groups * degree, 0)?;
            self.record(
                "eq_coefficients",
                [source, polynomial, equality, partials],
                &[degree as u32, low],
                groups * THREADS,
                THREADS,
            )?;
            let wire = self.output(4 * degree + 4, 4)?;
            self.record(
                "eq_round",
                [transcript.state, partials, control, wire],
                &[round as u32, bits, degree as u32, anchor.offset],
                THREADS,
                THREADS,
            )?;
            self.commands.last_mut().unwrap().auxiliary = Some(anchor);
            let challenge = Tensor {
                offset: 4 * (round + 1) as u32,
                len: 1,
                ..control
            };
            source = self.fold(source, challenge)?;
            messages.push(Wire {
                storage: wire,
                nonce_at: Some(16 * degree),
            });
        }
        self.record(
            "polynomial_end",
            [source, polynomial, control, dummy],
            &[degree as u32],
            1,
            1,
        )?;
        Ok(PolynomialReduction {
            evaluation: Evaluation {
                point: Tensor {
                    offset: 4,
                    len: rounds as u32,
                    ..control
                },
                value: source,
            },
            claim: Tensor { len: 1, ..control },
            messages,
        })
    }
    /// Akita basis-4/8 range leaf. This proves the virtual range image only;
    /// Stage 2 must link its final evaluation to the committed digit witness.
    pub fn digit_range_leaf(
        &mut self,
        transcript: &mut Transcript,
        digits: Tensor,
        anchor: Tensor,
        basis: u32,
    ) -> Result<PolynomialReduction> {
        let polynomial = match basis {
            4 => vec![F::zero(), F::from_i64(-2), F::one()],
            8 => vec![
                F::zero(),
                F::from_i64(-144),
                F::from_u64(108),
                F::from_i64(-20),
                F::one(),
            ],
            _ => return Err(Error::Shape("range leaf basis")),
        };
        let loss = polynomial.len() as u64;
        let coefficients = self.fields(&polynomial)?;
        let zero = self.fields(&[F::zero()])?;
        let image = self.field_map(digits, true)?;
        self.polynomial_sumcheck(transcript, image, coefficients, anchor, zero, loss)
    }
    /// Adjacent/least-significant coordinate first; all folding stays on GPU.
    pub fn evaluate(&mut self, mut source: Tensor, point: Tensor) -> Result<Tensor> {
        self.numeric(source)?;
        self.check(point, Some(0))?;
        if !source.len().is_power_of_two() || point.len() != source.len().ilog2() as usize {
            return Err(Error::Shape("evaluation domain"));
        }
        for j in 0..point.len() {
            source = self.fold(source, self.coordinates(point, j, 1)?)?;
        }
        if source.kind != 0 {
            source = self.field_map(source, false)?;
        }
        Ok(source)
    }
    /// Contract the row axis with public/challenge equality weights. Column
    /// padding is virtual and only the short contracted result is materialized.
    fn contract(
        &mut self,
        matrix: Tensor,
        rows: usize,
        cols: usize,
        point: Tensor,
    ) -> Result<Tensor> {
        self.numeric(matrix)?;
        self.check(point, Some(0))?;
        if matrix.len() != extent(rows, cols)?
            || point.len() != rows.next_power_of_two().ilog2() as usize
        {
            return Err(Error::Shape("matrix contraction"));
        }
        let padded = cols.next_power_of_two();
        let groups = rows.div_ceil(128);
        let (equality, low) = self.split_equality(point, 0)?;
        let partials = self.output(extent(groups, padded)?, 0)?;
        self.record(
            "contract_axis",
            [matrix, equality, equality, partials],
            &[rows as u32, cols as u32, padded as u32, low],
            partials.len(),
            THREADS,
        )?;
        if groups == 1 {
            return Ok(partials);
        }
        let result = self.output(padded, 0)?;
        self.record(
            "contract_finish",
            [partials, partials, partials, result],
            &[groups as u32, padded as u32],
            padded,
            THREADS,
        )?;
        Ok(result)
    }
    /// Row-major MLE with virtual zero padding of both axes, without a padded
    /// field tensor. Channel coordinates precede row coordinates.
    pub fn matrix_evaluation(
        &mut self,
        matrix: Tensor,
        shape: [usize; 2],
        point: Tensor,
    ) -> Result<Tensor> {
        let [rows, cols] = shape;
        let column_bits = cols
            .checked_next_power_of_two()
            .ok_or(Error::Shape("matrix width"))?
            .ilog2() as usize;
        let row_bits = rows
            .checked_next_power_of_two()
            .ok_or(Error::Shape("matrix height"))?
            .ilog2() as usize;
        if point.len() != column_bits + row_bits {
            return Err(Error::Shape("matrix point"));
        }
        let columns = self.coordinates(point, 0, column_bits)?;
        let rows_point = self.coordinates(point, column_bits, row_bits)?;
        let contracted = self.contract(matrix, rows, cols, rows_point)?;
        self.evaluate(contracted, columns)
    }
    fn join_points(&mut self, a: Tensor, b: Tensor) -> Result<Tensor> {
        self.check(a, Some(0))?;
        self.check(b, Some(0))?;
        let result = self.output(a.len() + b.len(), 0)?;
        self.record("claim_join", [a, b, b, result], &[0], result.len(), THREADS)?;
        Ok(result)
    }
    /// Reduce a fixed-point projection to input, public-weight and remainder
    /// evaluations. Commit/range-check the remainder before the output point is
    /// drawn; this routine adds no commitment for the hidden input/output.
    pub fn projection_reverse(
        &mut self,
        transcript: &mut Transcript,
        input: Tensor,
        weights: &Affine,
        trace: Projection,
        output: Evaluation,
        fraction: u32,
    ) -> Result<ProjectionReduction> {
        if weights.input == 0 {
            return Err(Error::Shape("projection input width"));
        }
        let rows = input.len() / weights.input;
        for t in [
            input,
            weights.weights,
            weights.bias,
            trace.values,
            trace.remainders,
        ] {
            self.check(t, Some(1))?;
        }
        self.check(output.value, Some(0))?;
        self.check(output.point, Some(0))?;
        let column_bits = weights
            .output
            .checked_next_power_of_two()
            .ok_or(Error::Shape("projection width"))?
            .ilog2() as usize;
        if !rows.is_power_of_two()
            || fraction > 30
            || output.value.len() != 1
            || input.len() != extent(rows, weights.input)?
            || weights.weights.len() != extent(weights.output, weights.input)?
            || weights.bias.len() != weights.output
            || trace.values.len() != extent(rows, weights.output)?
            || trace.remainders.len != trace.values.len
            || output.point.len() != column_bits + rows.ilog2() as usize
        {
            return Err(Error::Shape("projection reverse statement"));
        }
        let columns = self.coordinates(output.point, 0, column_bits)?;
        let row_point = self.coordinates(output.point, column_bits, rows.ilog2() as usize)?;
        let remainder =
            self.matrix_evaluation(trace.remainders, [rows, weights.output], output.point)?;
        let bias = self.contract(weights.bias, weights.output, 1, columns)?;
        let target = self.output(1, 0)?;
        self.record(
            "claim_join",
            [output.value, remainder, bias, target],
            &[1, fraction],
            1,
            1,
        )?;
        let remainder_message = self.send_fields(transcript, remainder)?;
        let left = self.contract(input, rows, weights.input, row_point)?;
        let right = self.contract(weights.weights, weights.output, weights.input, columns)?;
        let sumcheck = self.quadratic_sumcheck(transcript, left, right, target, 2)?;
        let input_point = self.join_points(sumcheck.point, row_point)?;
        let weight_point = self.join_points(sumcheck.point, columns)?;
        Ok(ProjectionReduction {
            input: Evaluation {
                point: input_point,
                value: sumcheck.left,
            },
            weight: Evaluation {
                point: weight_point,
                value: sumcheck.right,
            },
            remainder: Evaluation {
                point: output.point,
                value: remainder,
            },
            remainder_message,
            sumcheck,
        })
    }
}

pub struct RelationReduction {
    pub witness: Evaluation,
    pub linear: Evaluation,
    pub claim: Tensor,
    pub messages: Vec<Wire>,
}
/// GPU values already bound by the fold transcript. The zero-valued restricted
/// digit constraint is active only on the public, disjoint support intervals.
pub struct Relation {
    pub weights: Tensor,
    pub anchor: Tensor,
    pub range_image: Tensor,
    pub target: Tensor,
    pub gamma: Tensor,
    pub rho: Tensor,
    pub support: Vec<(usize, usize)>,
}
impl Program<'_> {
    /// Native fused Stage-2 algebra. The public fold planner must construct R,
    /// bind all inputs and authenticate the resulting successor-witness claim.
    /// Restricted equality weights remain analytic, even after prefix folding.
    pub fn relation_sumcheck(
        &mut self,
        transcript: &mut Transcript,
        mut witness: Tensor,
        relation: &Relation,
    ) -> Result<RelationReduction> {
        self.numeric(witness)?;
        self.numeric(relation.weights)?;
        for t in [
            relation.anchor,
            relation.range_image,
            relation.target,
            relation.gamma,
            relation.rho,
        ] {
            self.check(t, Some(0))?;
        }
        self.check(transcript.state, Some(4))?;
        if witness.len() < 2
            || !witness.len().is_power_of_two()
            || relation.weights.len != witness.len
            || relation.anchor.len() != witness.len().ilog2() as usize
            || relation.support.len() > 2
            || [
                relation.range_image,
                relation.target,
                relation.gamma,
                relation.rho,
            ]
            .iter()
            .any(|t| t.len() != 1)
        {
            return Err(Error::Shape("fused relation statement"));
        }
        let mut end = 0;
        let mut bounds = [0u32; 4];
        for (j, &(lo, hi)) in relation.support.iter().enumerate() {
            if lo < end || lo >= hi || hi > witness.len() {
                return Err(Error::Shape("compression digit support"));
            }
            bounds[2 * j] = lo as u32;
            bounds[2 * j + 1] = hi as u32;
            end = hi;
        }
        let rounds = relation.anchor.len();
        let target = self.output(1, 0)?;
        self.record(
            "claim_join",
            [
                relation.range_image,
                relation.target,
                relation.gamma,
                target,
            ],
            &[2],
            1,
            1,
        )?;
        let coefficients = self.join_points(relation.gamma, relation.rho)?;
        let head = self.join_points(target, coefficients)?;
        let statement = self.join_points(head, relation.anchor)?;
        let control = self.output(5 * rounds + 4, 0)?;
        let dummy = self.output(12, 4)?;
        self.record(
            "sumcheck_start",
            [transcript.state, statement, control, dummy],
            &[2, rounds as u32],
            THREADS,
            THREADS,
        )?;
        let mut linear = relation.weights;
        let mut messages = Vec::with_capacity(rounds);
        let mut workspace = [None; 2];
        let bits = work_bits(3)?;
        for round in 0..rounds {
            let (equality, low) = self.split_equality(relation.anchor, round + 1)?;
            let cells = witness.len() >> usize::from(round != 0);
            let groups = (cells / 2).div_ceil(THREADS);
            let partial_count = groups * 3;
            let storage = if round == 0 {
                self.output(partial_count, 0)?
            } else {
                let slot = &mut workspace[(round - 1) % 2];
                match *slot {
                    Some(storage) => storage,
                    None => {
                        let storage = self.output(partial_count + 2 * cells, 0)?;
                        *slot = Some(storage);
                        storage
                    }
                }
            };
            let partials = Tensor {
                len: partial_count as u32,
                ..storage
            };
            let params = [
                round as u32,
                rounds as u32,
                low,
                control.offset,
                relation.support.len() as u32,
                bounds[0],
                bounds[1],
                bounds[2],
                bounds[3],
                partial_count as u32,
            ];
            self.record(
                "relation_coefficients",
                [witness, linear, equality, storage],
                &params,
                groups * THREADS,
                THREADS,
            )?;
            self.commands.last_mut().unwrap().auxiliary = Some(control);
            if round > 0 {
                witness = Tensor {
                    offset: (4 * partial_count) as u32,
                    len: cells as u32,
                    ..storage
                };
                linear = Tensor {
                    offset: (4 * (partial_count + cells)) as u32,
                    ..witness
                };
            } else {
                self.retire(storage)?;
            }
            self.retire(equality)?;
            let wire = self.output(16, 4)?;
            self.record(
                "relation_round",
                [transcript.state, partials, control, wire],
                &[round as u32, bits, rounds as u32],
                THREADS,
                THREADS,
            )?;
            messages.push(Wire {
                storage: wire,
                nonce_at: Some(48),
            });
        }
        let terminal = self.output(2, 0)?;
        self.record(
            "relation_end",
            [witness, linear, control, terminal],
            &[
                rounds as u32,
                relation.support.len() as u32,
                bounds[0],
                bounds[1],
                bounds[2],
                bounds[3],
            ],
            1,
            1,
        )?;
        for storage in workspace.into_iter().flatten() {
            self.retire(storage)?;
        }
        let witness = Tensor { len: 1, ..terminal };
        let linear = Tensor {
            offset: 4,
            ..witness
        };
        let point = Tensor {
            offset: 4,
            len: rounds as u32,
            ..control
        };
        Ok(RelationReduction {
            witness: Evaluation {
                point,
                value: witness,
            },
            linear: Evaluation {
                point,
                value: linear,
            },
            claim: Tensor { len: 1, ..control },
            messages,
        })
    }
}

// This reader is used exclusively on the checked-in trusted parameter data.
// It does not admit arbitrary caller-supplied JSON or security parameters.
#[derive(Clone, Copy)]
struct Json<'a>(&'a str);
impl<'a> Json<'a> {
    fn take(input: &'a str) -> Result<(Self, &'a str)> {
        let input = input.trim_start();
        let bytes = input.as_bytes();
        if bytes.is_empty() {
            return Err(Error::Shape("catalog value"));
        }
        let mut depth = 0;
        let mut string = false;
        let mut escape = false;
        for (i, &b) in bytes.iter().enumerate() {
            if string {
                if escape {
                    escape = false;
                } else if b == b'\\' {
                    escape = true;
                } else if b == b'"' {
                    string = false;
                    if depth == 0 {
                        return Ok((Self(&input[..i + 1]), &input[i + 1..]));
                    }
                }
            } else {
                match b {
                    b'"' => string = true,
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' if depth > 0 => {
                        depth -= 1;
                        if depth == 0 {
                            return Ok((Self(&input[..i + 1]), &input[i + 1..]));
                        }
                    }
                    b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t' if depth == 0 => {
                        return Ok((Self(&input[..i]), &input[i..]))
                    }
                    _ => (),
                }
            }
        }
        if !string && depth == 0 {
            Ok((Self(input), ""))
        } else {
            Err(Error::Shape("catalog syntax"))
        }
    }
    fn get(self, name: &str) -> Result<Self> {
        let mut rest = self
            .0
            .strip_prefix('{')
            .ok_or(Error::Shape("catalog object"))?
            .trim_start();
        while !rest.starts_with('}') {
            let (key, tail) = Self::take(rest)?;
            let tail = tail
                .trim_start()
                .strip_prefix(':')
                .ok_or(Error::Shape("catalog separator"))?;
            let (value, tail) = Self::take(tail)?;
            if key.0.strip_prefix('"').and_then(|s| s.strip_suffix('"')) == Some(name) {
                return Ok(value);
            }
            rest = tail.trim_start();
            if let Some(tail) = rest.strip_prefix(',') {
                rest = tail.trim_start();
            } else if !rest.starts_with('}') {
                return Err(Error::Shape("catalog member"));
            }
        }
        Err(Error::Shape("catalog key"))
    }
    fn items(self) -> Result<Vec<Self>> {
        let mut rest = self
            .0
            .strip_prefix('[')
            .ok_or(Error::Shape("catalog array"))?
            .trim_start();
        let mut items = Vec::new();
        while !rest.starts_with(']') {
            let (item, tail) = Self::take(rest)?;
            items.push(item);
            rest = tail.trim_start();
            if let Some(tail) = rest.strip_prefix(',') {
                rest = tail.trim_start();
            } else if !rest.starts_with(']') {
                return Err(Error::Shape("catalog element"));
            }
        }
        Ok(items)
    }
    fn number(self) -> Result<usize> {
        self.0.parse().map_err(|_| Error::Shape("catalog integer"))
    }
    fn at(self, key: &str) -> Result<usize> {
        self.get(key)?.number()
    }
}
#[derive(Clone, Copy)]
struct MatrixShape {
    rows: usize,
    columns: usize,
    degree: usize,
}
impl MatrixShape {
    fn coefficients(self) -> Result<usize> {
        extent(extent(self.rows, self.columns)?, self.degree)
    }
}
#[derive(Clone, Copy)]
pub struct RootProfile {
    variables: usize,
    polynomials: usize,
    positions: usize,
    blocks: usize,
    inner: MatrixShape,
    outer: MatrixShape,
    outer_bits: u32,
    outer_depth: usize,
    slices: usize,
}
impl RootProfile {
    /// Select an existing trusted schedule. Security parameters cannot be edited
    /// through this API; unsupported sizes return an error rather than a fallback.
    pub fn catalog(variables: usize, polynomials: usize) -> Result<Self> {
        let catalog = Json(include_str!("../parameters/jolt-fp128-onehot-k16-w8r2.aks"));
        if catalog.at("version")? != 1 || catalog.at("protocol_epoch")? != 6 {
            return Err(Error::Shape("catalog epoch"));
        }
        for row in catalog.get("rows")?.items()? {
            let params = row.get("schedule")?.get("root")?.get("params")?;
            let groups = params.get("groups")?.get("entries")?.items()?;
            if groups.len() != 1 {
                continue;
            }
            let profile = groups[0].get("profile")?;
            let group = profile.get("group")?;
            if group.at("num_vars")? != variables || group.at("num_polynomials")? != polynomials {
                continue;
            }
            let block = profile.get("blocks")?;
            let inner = profile.get("inner")?;
            let matrix = inner.get("matrix")?;
            let route = matrix.get("security_route")?;
            let degree = match route.get("Linf") {
                Ok(route) => route.at("ring_dimension")?,
                Err(_) => route.get("L2")?.get("table_key")?.at("ring_dimension")?,
            };
            let outer = profile.get("outer")?;
            let b = outer.get("matrix")?;
            let digits = inner.get("digits")?;
            if digits.at("num_digits")? != 1 || !matches!(digits.at("log_basis")?, 1..=7) {
                return Err(Error::Shape("root input encoding"));
            }
            let result = Self {
                variables,
                polynomials,
                positions: block.at("positions_per_block")?,
                blocks: block.at("live_blocks")?,
                inner: MatrixShape {
                    rows: matrix.at("output_rank")?,
                    columns: matrix.at("input_width")?,
                    degree,
                },
                outer: MatrixShape {
                    rows: b.at("output_rank")?,
                    columns: b.at("input_width")?,
                    degree: b.get("sis_table_key")?.at("ring_dimension")?,
                },
                outer_bits: outer.get("digits")?.at("log_basis")? as u32,
                outer_depth: outer.get("digits")?.at("num_digits")?,
                slices: profile.at("outer_slice_count")?,
            };
            if variables >= usize::BITS as usize
                || result.inner.columns != result.positions
                || !result.inner.degree.is_multiple_of(result.outer.degree)
                || result.slices > result.blocks
            {
                return Err(Error::Shape("root geometry"));
            }
            return Ok(result);
        }
        Err(Error::Shape("no admitted root profile"))
    }
    pub fn shape(self) -> (usize, usize) {
        (self.variables, self.polynomials)
    }
}
pub struct RootKey {
    profile: RootProfile,
    inner: RingKey,
    outer: RingKey,
    compression: [RingKey; 2],
}
pub struct RootCommitment {
    pub payload: Tensor,
    compression_key: [Tensor; 2],
    inner: Tensor,
    outer: Tensor,
    outer_digits: Tensor,
    compression_digits: [Tensor; 2],
    first_image: Tensor,
}
impl RootCommitment {
    /// Private GPU witness handles, retained for the opening relation, not sent
    /// as public commitment payload. Exporting them is not an opening proof.
    pub fn hints(&self) -> [Tensor; 6] {
        [
            self.inner,
            self.outer,
            self.outer_digits,
            self.compression_digits[0],
            self.compression_digits[1],
            self.first_image,
        ]
    }
}
impl Program<'_> {
    pub fn root_key(&mut self, profile: RootProfile, seed: [u8; 32]) -> Result<RootKey> {
        let source = extent(profile.slices * profile.outer.rows, profile.outer.degree)?;
        if source > 512 || !source.is_multiple_of(32) {
            return Err(Error::Shape("compression source cap"));
        }
        let compression = [
            MatrixShape {
                rows: 1,
                columns: source * 4,
                degree: 32,
            },
            MatrixShape {
                rows: 1,
                columns: 256,
                degree: 16,
            },
        ];
        let shapes = [profile.inner, profile.outer, compression[0], compression[1]];
        let mut len = 0;
        for shape in shapes {
            len = len.max(shape.coefficients()?);
        }
        let setup = self.public_setup(seed, len)?;
        let mut keys = Vec::with_capacity(4);
        for shape in shapes {
            keys.push(self.ring_key(
                Tensor {
                    len: size(shape.coefficients()?)?,
                    ..setup
                },
                shape.rows,
                shape.columns,
                shape.degree,
            )?);
        }
        let mut keys = keys.into_iter();
        Ok(RootKey {
            profile,
            inner: keys.next().unwrap(),
            outer: keys.next().unwrap(),
            compression: [keys.next().unwrap(), keys.next().unwrap()],
        })
    }
    fn negative_binary(&mut self, source: Tensor) -> Result<Tensor> {
        self.check(source, Some(0))?;
        let len = extent(source.len(), 128)?;
        let digits = self.allocation(len.div_ceil(4), len, 3, None)?;
        self.record(
            "negative_binary",
            [source, source, source, digits],
            &[],
            len.div_ceil(4),
            THREADS,
        )?;
        Ok(digits)
    }
    /// Full two-tier root commitment plus the fixed q128 compression ladder.
    /// It binds the source; evaluation authentication still needs an opening.
    pub fn root_commit(&mut self, key: &RootKey, source: Tensor) -> Result<RootCommitment> {
        self.check(source, Some(2))?;
        let p = key.profile;
        let logical = 1usize << p.variables;
        if source.len() != extent(logical, p.polynomials)? {
            return Err(Error::Shape("root source count"));
        }
        let padded = extent(extent(p.blocks, p.positions)?, p.inner.degree)?;
        let total = extent(padded, p.polynomials)?;
        let slice_len = extent(p.outer.columns, p.outer.degree)?;
        let len = extent(p.slices, slice_len)?;
        let block_len = extent(extent(p.inner.rows, p.inner.degree)?, p.outer_depth)?;
        let segment = extent(p.blocks.div_ceil(p.slices), block_len)?;
        if logical > padded || extent(segment, p.polynomials)? != slice_len {
            return Err(Error::Shape("root slice layout"));
        }
        let input = self.allocation(total.div_ceil(64), total, 2, None)?;
        self.record(
            "root_addresses",
            [source, source, source, input],
            &[(logical / 16) as u32, (padded / 16) as u32],
            total.div_ceil(64),
            THREADS,
        )?;
        let inner = self.ring_commit(&key.inner, input)?;
        let digits = self.balanced_digits(inner, p.outer_bits, p.outer_depth, p.outer.degree)?;
        self.retire(input)?;
        let outer_digits = self.allocation(len.div_ceil(4), len, 3, None)?;
        self.record(
            "outer_slices",
            [digits, digits, digits, outer_digits],
            &[
                p.polynomials as u32,
                p.blocks as u32,
                p.slices as u32,
                slice_len as u32,
                block_len as u32,
            ],
            len.div_ceil(4),
            THREADS,
        )?;
        self.retire(digits)?;
        let outer = self.ring_commit(&key.outer, outer_digits)?;
        let first = self.negative_binary(outer)?;
        let first_image = self.ring_commit(&key.compression[0], first)?;
        let second = self.negative_binary(first_image)?;
        let payload = self.ring_commit(&key.compression[1], second)?;
        Ok(RootCommitment {
            payload,
            compression_key: key.compression.each_ref().map(|key| key.transformed),
            inner,
            outer,
            outer_digits,
            compression_digits: [first, second],
            first_image,
        })
    }
}

impl Program<'_> {
    /// Lift the two root compression equations to ordinary polynomial products.
    /// Each quotient stays on the GPU for decomposition into the fold witness.
    pub fn root_compression_quotients(
        &mut self,
        key: &RootKey,
        commitment: &RootCommitment,
    ) -> Result<[Tensor; 2]> {
        for (k, t) in key.compression.iter().zip(commitment.compression_key) {
            if (k.transformed.owner, k.transformed.allocation) != (t.owner, t.allocation) {
                return Err(Error::Shape("commitment key mismatch"));
            }
        }
        let mut quotients = Vec::with_capacity(2);
        for ((key, digits), image) in key
            .compression
            .iter()
            .zip(commitment.compression_digits)
            .zip([commitment.first_image, commitment.payload])
        {
            self.check(image, Some(0))?;
            let cyclic = self.ring_image(key, digits, true)?;
            let quotient = self.output(key.degree, 0)?;
            self.record(
                "ring_quotient",
                [cyclic, image, image, quotient],
                &[],
                key.degree,
                THREADS,
            )?;
            self.retire(cyclic)?;
            quotients.push(quotient);
        }
        Ok([quotients[0], quotients[1]])
    }
}
