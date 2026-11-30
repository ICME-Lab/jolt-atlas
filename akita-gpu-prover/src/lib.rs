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
const KERNELS: [&str; 10] = [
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
    params: [u32; 24],
    threads: usize,
    group: usize,
}
pub struct Program<'a> {
    gpu: &'a Gpu,
    owner: u64,
    buffers: Vec<Buffer>,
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
        if t.owner != self.owner
            || t.allocation >= self.buffers.len()
            || kind.is_some_and(|k| t.kind != k)
        {
            return Err(Error::Shape("tensor ownership or type"));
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
        size(words)?;
        let len = size(len)?;
        let b = match input {
            Some(data) if data.len() == words => Buffer::from_slice(&self.gpu.device, data)?,
            Some(_) => return Err(Error::Shape("input length")),
            None => Buffer::zeroed(&self.gpu.device, words)?,
        };
        let allocation = self.buffers.len();
        self.buffers.push(b);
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
        let values = self.allocation(extent(n, 5)?, n, 1, None)?;
        let remainders = Tensor {
            offset: size(n)?,
            kind: 0,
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
    /// Encode each nibble of a nonnegative integer as one K16 address byte.
    pub fn range_addresses(&mut self, x: Tensor, bits: u32) -> Result<Tensor> {
        self.check(x, Some(1))?;
        if bits == 0 || bits > 31 {
            return Err(Error::Shape("range width"));
        }
        let n = extent(x.len(), bits.div_ceil(4) as usize)?;
        let y = self.allocation(n.div_ceil(4), extent(n, 16)?, 2, None)?;
        self.record(
            "onehot",
            [x, x, x, y],
            &[bits, n as u32],
            n.div_ceil(4),
            THREADS,
        )?;
        Ok(y)
    }
    pub fn linear(&mut self, a: Tensor, b: Tensor, coefficient: Tensor) -> Result<Tensor> {
        self.check(a, None)?;
        self.check(b, None)?;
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
        self.check(a, None)?;
        self.check(b, None)?;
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
        self.check(x, None)?;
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
        let words = extent(coefficients.len(), 6)?;
        let transformed = self.output(words, 4)?;
        self.record(
            "key_transform",
            [coefficients, coefficients, parameters, transformed],
            &[degree as u32, coefficients.len() as u32],
            words / 2,
            degree / 2,
        )?;
        Ok(RingKey {
            owner: self.owner,
            transformed,
            parameters,
            rows,
            columns,
            degree,
        })
    }
    /// Exact negacyclic Ajtai image; successor operations consume its GPU handle.
    /// This does not claim to provide the recursive Akita opening protocol.
    pub fn ring_commit(&mut self, key: &RingKey, source: Tensor) -> Result<Tensor> {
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
        ];
        self.record(
            "ring_product",
            [source, key.transformed, key.parameters, residues],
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
        Ok(y)
    }
    /// The only submission/wait boundary. Outputs must be explicitly requested.
    pub fn execute(mut self, outputs: &[Tensor]) -> Result<Execution> {
        for &t in outputs {
            self.check(t, None)?;
        }
        let start = Instant::now();
        let mut batch = Batch::new(&self.gpu.device)?;
        for command in &self.commands {
            let t = command.tensors;
            let args = [
                Binding::buffer(&self.buffers[t[0].allocation]),
                Binding::buffer(&self.buffers[t[1].allocation]),
                Binding::buffer(&self.buffers[t[2].allocation]),
                Binding::buffer(&self.buffers[t[3].allocation]),
                Binding::value(&command.params),
                Binding::buffer(&self.status),
            ];
            // SAFETY: handles originate here; recording validates shapes and extents.
            // Every shader writes a fresh output and dispatch order binds dependencies.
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
            let words = match t.kind {
                0 => t.len() * 4,
                2 => t.len().div_ceil(64),
                3 => t.len().div_ceil(4),
                _ => t.len(),
            };
            let raw = self.buffers[t.allocation].read()?;
            let first = t.offset as usize;
            result.push(raw[first..first + words].to_vec());
        }
        Ok(Execution {
            outputs: result,
            gpu_time,
            wall_time: start.elapsed(),
            dispatches: self.commands.len(),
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
        fn allocate(&self, len: usize, input: Option<&[u32]>) -> Result<Buffer, MetalError> {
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
            if input.is_none() {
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
            device.allocate(len, None)
        }
        pub fn from_slice(device: &Device, data: &[u32]) -> Result<Self, MetalError> {
            device.allocate(data.len(), Some(data))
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
