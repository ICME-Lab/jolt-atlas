#![cfg(target_os = "macos")]

use std::{
    ffi::{c_char, c_void, CStr},
    fmt,
    ptr::NonNull,
    time::{Duration, Instant},
};

pub const MODULUS: u128 = u128::MAX - 0xffff_a7f6;
const LANES: usize = 128;

#[derive(Debug)]
pub struct Error(String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

type Result<T> = std::result::Result<T, Error>;
fn error(message: &str) -> Error {
    Error(message.into())
}

type Id = *mut c_void;
#[link(name = "objc")]
extern "C" {
    fn sel_registerName(name: *const c_char) -> Id;
    fn objc_getClass(name: *const c_char) -> Id;
    fn objc_msgSend();
    fn objc_autoreleasePoolPush() -> Id;
    fn objc_autoreleasePoolPop(pool: Id);
}
#[link(name = "Metal", kind = "framework")]
extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}
#[link(name = "Foundation", kind = "framework")]
extern "C" {}

macro_rules! send {
    ($object:expr, $name:literal, $ret:ty $(, $arg:expr => $ty:ty)*) => {{
        let selector = concat!($name, "\0").as_ptr().cast();
        // The receiver and method determine this ABI, including the return type.
        let call: unsafe extern "C" fn(Id, Id $(, $ty)*) -> $ret =
            std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        call($object, sel_registerName(selector) $(, $arg)*)
    }};
}

struct Pool(Id);
impl Pool {
    fn enter() -> Self {
        Self(unsafe { objc_autoreleasePoolPush() })
    }
}
impl Drop for Pool {
    fn drop(&mut self) {
        unsafe { objc_autoreleasePoolPop(self.0) }
    }
}
struct Object(NonNull<c_void>);
impl Object {
    fn owned(raw: Id, what: &str) -> Result<Self> {
        NonNull::new(raw).map(Self).ok_or_else(|| error(what))
    }
    fn id(&self) -> Id {
        self.0.as_ptr()
    }
}
impl Drop for Object {
    fn drop(&mut self) {
        unsafe { send!(self.id(), "release", ()) }
    }
}

fn metal_error(object: Id, fallback: &str) -> Error {
    if object.is_null() {
        return error(fallback);
    }
    unsafe {
        let description = send!(object, "localizedDescription", Id);
        let chars = send!(description, "UTF8String", *const c_char);
        if chars.is_null() {
            return error(fallback);
        }
        Error(CStr::from_ptr(chars).to_string_lossy().into_owned())
    }
}

struct Buffer {
    object: Object,
    words: usize,
}
impl Buffer {
    fn new(device: &Object, words: usize) -> Result<Self> {
        let bytes = words.checked_mul(4).ok_or_else(|| error("buffer length"))?;
        let raw = unsafe {
            send!(device.id(), "newBufferWithLength:options:", Id, bytes => usize, 0usize => usize)
        };
        Ok(Self {
            object: Object::owned(raw, "Metal allocation failed")?,
            words,
        })
    }
    fn upload(&mut self, data: &[u32]) {
        assert_eq!(data.len(), self.words);
        unsafe {
            let ptr = send!(self.object.id(), "contents", *mut u32);
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
        }
    }
    fn read(&self) -> Vec<u32> {
        unsafe {
            let ptr = send!(self.object.id(), "contents", *const u32);
            std::slice::from_raw_parts(ptr, self.words).to_vec()
        }
    }
}

#[repr(C)]
struct Size {
    x: usize,
    y: usize,
    z: usize,
}
impl Size {
    fn x(x: usize) -> Self {
        Self { x, y: 1, z: 1 }
    }
}

pub struct Metal {
    device: Object,
    queue: Object,
    kernels: [Object; 7],
}

/// Public data for one model relation. The enclosing verifier derives the
/// digest, equality point, weights and initial claim from its public statement
/// and transcript, including the commitments that bind the operands.
#[derive(Clone, Copy)]
pub struct Statement<'a> {
    pub digest: [u8; 32],
    pub anchor: &'a [u128],
    pub weights: &'a [u128],
    pub claim: u128,
}

impl Statement<'_> {
    fn shape(self) -> Result<(usize, usize)> {
        let rounds = self.anchor.len();
        let terms = self.weights.len();
        if !(1..=24).contains(&rounds)
            || !(1..=256).contains(&terms)
            || terms * (1usize << rounds) > 1 << 26
            || std::iter::once(&self.claim)
                .chain(self.anchor)
                .chain(self.weights)
                .any(|&x| x >= MODULUS)
        {
            return Err(error("invalid segment statement"));
        }
        Ok((rounds, terms))
    }
}

/// Terms of one segment over a common token domain. Buffers are term-major.
pub struct Segment<'a> {
    pub statement_digest: [u8; 32],
    pub anchor: &'a [u128],
    pub coefficients: &'a [u128],
    pub left: &'a [i32],
    pub right: &'a [i32],
    pub claim: u128,
}

impl<'a> Segment<'a> {
    pub fn statement(&self) -> Statement<'a> {
        Statement {
            digest: self.statement_digest,
            anchor: self.anchor,
            weights: self.coefficients,
            claim: self.claim,
        }
    }
}

pub struct SegmentProof {
    /// Per-round nonconstant coefficients, then the two vectors of folded term
    /// evaluations. The verifier derives the point from the transcript.
    pub coefficients: Vec<[u128; 2]>,
    pub evaluations: Vec<[u128; 2]>,
    pub elapsed: Duration,
    pub dispatches: usize,
}

fn scalar_words(x: u128) -> [u32; 4] {
    let b = x.to_le_bytes();
    std::array::from_fn(|i| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()))
}
fn scalar_from_words(words: &[u32]) -> u128 {
    words
        .iter()
        .rev()
        .fold(0, |n, &word| (n << 32) | word as u128)
}

impl Metal {
    pub fn new() -> Result<Self> {
        let _pool = Pool::enter();
        unsafe {
            let device = Object::owned(MTLCreateSystemDefaultDevice(), "Metal device unavailable")?;
            let queue = Object::owned(
                send!(device.id(), "newCommandQueue", Id),
                "Metal queue unavailable",
            )?;
            let string = |bytes: &[u8]| -> Result<Object> {
                let class = objc_getClass(c"NSString".as_ptr());
                let allocated = send!(class, "alloc", Id);
                Object::owned(
                    send!(allocated, "initWithBytes:length:encoding:", Id,
                    bytes.as_ptr() => *const u8, bytes.len() => usize, 4usize => usize),
                    "Metal source string",
                )
            };
            let source = string(include_bytes!("prover.metal"))?;
            let mut failure = std::ptr::null_mut();
            let raw = send!(device.id(), "newLibraryWithSource:options:error:", Id,
                source.id() => Id, std::ptr::null_mut() => Id, &mut failure => *mut Id);
            if raw.is_null() {
                return Err(metal_error(failure, "Metal compilation"));
            }
            let library = Object::owned(raw, "Metal library")?;
            let mut kernels = Vec::with_capacity(7);
            for name in [
                "begin_segment",
                "coefficients",
                "advance",
                "finish_segment",
                "equality_tables",
                "vocabulary_tiles",
                "greedy_tokens",
            ] {
                let name = string(name.as_bytes())?;
                let function = Object::owned(
                    send!(library.id(), "newFunctionWithName:", Id, name.id() => Id),
                    "Metal kernel",
                )?;
                failure = std::ptr::null_mut();
                let pipeline = send!(device.id(), "newComputePipelineStateWithFunction:error:", Id,
                    function.id() => Id, &mut failure => *mut Id);
                if pipeline.is_null() {
                    return Err(metal_error(failure, "Metal pipeline"));
                }
                let pipeline = Object::owned(pipeline, "Metal pipeline")?;
                let width = send!(pipeline.id(), "threadExecutionWidth", usize);
                if width != 32 {
                    return Err(error("Metal SIMD width must be 32"));
                }
                kernels.push(pipeline);
            }
            let kernels = kernels.try_into().map_err(|_| error("kernel count"))?;
            Ok(Self {
                device,
                queue,
                kernels,
            })
        }
    }

    /// Reduce all segment products jointly. Opening the returned evaluations is
    /// the enclosing protocol's responsibility.
    pub fn reduce(&self, segment: &Segment<'_>) -> Result<SegmentProof> {
        let _pool = Pool::enter();
        let start = Instant::now();
        let (rounds, terms) = segment.statement().shape()?;
        let tokens = 1usize << rounds;
        let entries = terms * tokens;
        if segment.left.len() != entries || segment.right.len() != entries {
            return Err(error("invalid operand dimensions"));
        }
        let mut constants: Vec<_> = segment
            .statement_digest
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        for value in std::iter::once(&segment.claim)
            .chain(segment.anchor)
            .chain(segment.coefficients)
        {
            constants.extend(scalar_words(*value));
        }
        let mut public = Buffer::new(&self.device, constants.len())?;
        public.upload(&constants);
        let mut witness = Buffer::new(&self.device, entries * 2)?;
        let encode: Vec<u32> = segment
            .left
            .iter()
            .chain(segment.right)
            .map(|&x| x as u32)
            .collect();
        witness.upload(&encode);
        let scratch = Buffer::new(&self.device, 4 * entries.max(2))?;
        let sums = Buffer::new(&self.device, 8 * (tokens / 2).div_ceil(LANES))?;
        let equality_entries: usize = (0..rounds)
            .map(|bits| (1usize << (bits / 2)) + (1usize << bits.div_ceil(2)))
            .sum();
        let equality = Buffer::new(&self.device, 4 * equality_entries)?;
        let state = Buffer::new(&self.device, 16)?;
        let proof = Buffer::new(&self.device, 8 * (rounds + terms))?;
        let mut status = Buffer::new(&self.device, 1)?;
        status.upload(&[0]);
        unsafe {
            let command = send!(self.queue.id(), "commandBuffer", Id);
            if command.is_null() {
                return Err(error("Metal command buffer"));
            }
            let encoder = send!(command, "computeCommandEncoder", Id);
            if encoder.is_null() {
                return Err(error("Metal compute encoder"));
            }
            for (i, buffer) in [
                &public, &witness, &scratch, &sums, &state, &proof, &status, &equality,
            ]
            .into_iter()
            .enumerate()
            {
                send!(encoder, "setBuffer:offset:atIndex:", (), buffer.object.id() => Id, 0usize => usize, if i == 7 { 8 } else { i } => usize);
            }
            let dispatch = |kernel: usize, round: usize, groups: usize, lanes: usize| {
                let shape = [
                    round as u32,
                    rounds as u32,
                    tokens as u32,
                    terms as u32,
                    groups as u32,
                ];
                send!(encoder, "setComputePipelineState:", (), self.kernels[kernel].id() => Id);
                send!(encoder, "setBytes:length:atIndex:", (), shape.as_ptr() => *const u32, 20usize => usize, 7usize => usize);
                send!(encoder, "dispatchThreadgroups:threadsPerThreadgroup:", (), Size::x(groups) => Size, Size::x(lanes) => Size);
            };
            dispatch(0, 0, 1, 1);
            dispatch(4, 0, equality_entries.div_ceil(LANES), LANES);
            for round in 0..rounds {
                let groups = (tokens >> (round + 1)).div_ceil(LANES);
                dispatch(1, round, groups, LANES);
                // The message kernel needs the number of partial sums, not that many groups.
                let shape = [
                    round as u32,
                    rounds as u32,
                    tokens as u32,
                    terms as u32,
                    groups as u32,
                ];
                send!(encoder, "setComputePipelineState:", (), self.kernels[2].id() => Id);
                send!(encoder, "setBytes:length:atIndex:", (), shape.as_ptr() => *const u32, 20usize => usize, 7usize => usize);
                send!(encoder, "dispatchThreadgroups:threadsPerThreadgroup:", (), Size::x(1) => Size, Size::x(LANES) => Size);
            }
            dispatch(3, rounds, 1, 1);
            send!(encoder, "endEncoding", ());
            send!(command, "commit", ());
            send!(command, "waitUntilCompleted", ());
            if send!(command, "status", usize) != 4 {
                return Err(metal_error(
                    send!(command, "error", Id),
                    "Metal command failed",
                ));
            }
        }
        if status.read()[0] != 0 {
            return Err(error(
                "segment claim does not match its terminal evaluation",
            ));
        }
        let result: Vec<_> = proof
            .read()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|x| [scalar_from_words(&x[..4]), scalar_from_words(&x[4..])])
            .collect();
        Ok(SegmentProof {
            coefficients: result[..rounds].to_vec(),
            evaluations: result[rounds..].to_vec(),
            elapsed: start.elapsed(),
            dispatches: 2 * rounds + 3,
        })
    }
}

impl SegmentProof {
    /// Fixed-width canonical encoding, with sizes determined by the statement.
    pub fn write(&self, mut output: impl std::io::Write) -> std::io::Result<()> {
        for pair in self.coefficients.iter().chain(&self.evaluations) {
            for value in pair {
                output.write_all(&value.to_le_bytes())?;
            }
        }
        Ok(())
    }
}

fn add(a: u128, b: u128) -> u128 {
    if a >= MODULUS - b {
        a - (MODULUS - b)
    } else {
        a + b
    }
}
fn sub(a: u128, b: u128) -> u128 {
    if a >= b {
        a - b
    } else {
        MODULUS - (b - a)
    }
}
// The verifier multiplies only scalar claims. Doubling keeps intermediate
// values canonical and is independent of the shader's limb arithmetic.
fn mul(mut a: u128, mut b: u128) -> u128 {
    let mut acc = 0;
    while b != 0 {
        if b & 1 != 0 {
            acc = add(acc, a);
        }
        a = add(a, a);
        b >>= 1;
    }
    acc
}

fn keccak(lanes: &mut [u64; 25]) {
    let mut lfsr = 1u8;
    for _ in 0..24 {
        let parity: [u64; 5] = std::array::from_fn(|x| (0..5).fold(0, |p, y| p ^ lanes[x + 5 * y]));
        for x in 0..5 {
            let delta = parity[(x + 4) % 5] ^ parity[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                lanes[x + 5 * y] ^= delta;
            }
        }
        let (mut x, mut y, mut previous) = (1, 0, lanes[1]);
        for t in 1..=24 {
            (x, y) = (y, (2 * x + 3 * y) % 5);
            previous =
                std::mem::replace(&mut lanes[x + 5 * y], previous.rotate_left(t * (t + 1) / 2));
        }
        for row in lanes.as_chunks_mut::<5>().0 {
            let before = *row;
            for x in 0..5 {
                row[x] ^= !before[(x + 1) % 5] & before[(x + 2) % 5];
            }
        }
        for j in 0..7 {
            if lfsr & 1 != 0 {
                lanes[0] ^= 1 << ((1 << j) - 1);
            }
            lfsr = (lfsr << 1) ^ if lfsr & 0x80 != 0 { 0x71 } else { 0 };
        }
    }
}

// SHAKE256 with a single squeeze block covers both transcript message types.
fn shake<const N: usize>(message: &[u8]) -> [u8; N] {
    const RATE: usize = 136;
    let (blocks, remainder) = message.as_chunks::<RATE>();
    let mut lanes = [0u64; 25];
    let mut absorb = |block: &[u8; RATE]| {
        for (lane, bytes) in lanes.iter_mut().zip(block.as_chunks::<8>().0) {
            *lane ^= u64::from_le_bytes(*bytes);
        }
        keccak(&mut lanes);
    };
    for block in blocks {
        absorb(block);
    }
    let mut last = [0u8; RATE];
    last[..remainder.len()].copy_from_slice(remainder);
    last[remainder.len()] = 0x1f;
    last[RATE - 1] |= 0x80;
    absorb(&last);
    std::array::from_fn(|i| (lanes[i / 8] >> (8 * (i % 8))) as u8)
}

/// Verify the model reduction and require the caller to authenticate every
/// terminal pair at the derived point. In a whole-model verifier, the caller
/// obtains these evaluations from public data, producer proofs or Akita.
pub fn verify_segment(
    statement: Statement<'_>,
    proof: &[u8],
    authenticate: impl FnOnce(&[u128], &[[u128; 2]]) -> bool,
) -> Result<()> {
    let (rounds, terms) = statement.shape()?;
    if proof.len() != 32 * (rounds + terms) {
        return Err(error("segment proof length"));
    }
    let mut pairs = Vec::with_capacity(rounds + terms);
    for pair in proof.as_chunks::<32>().0 {
        let lo = u128::from_le_bytes(pair[..16].try_into().unwrap());
        let hi = u128::from_le_bytes(pair[16..].try_into().unwrap());
        if lo >= MODULUS || hi >= MODULUS {
            return Err(error("noncanonical segment proof value"));
        }
        pairs.push([lo, hi]);
    }

    let mut initial = Vec::with_capacity(64 + 16 * (rounds + terms));
    initial.extend_from_slice(&0x5141544c41535431u64.to_le_bytes());
    initial.extend_from_slice(&((terms as u64) << 32 | rounds as u64).to_le_bytes());
    initial.extend_from_slice(&statement.digest);
    for &value in std::iter::once(&statement.claim)
        .chain(statement.anchor)
        .chain(statement.weights)
    {
        initial.extend_from_slice(&value.to_le_bytes());
    }

    let mut digest = shake::<32>(&initial);
    let mut claim = statement.claim;
    let mut point = Vec::with_capacity(rounds);
    let mut message = [0u8; 80];
    message[..8].copy_from_slice(&0x5141544c41535432u64.to_le_bytes());
    for (j, &[linear, quadratic]) in pairs[..rounds].iter().enumerate() {
        message[8..40].copy_from_slice(&digest);
        message[40..44].copy_from_slice(&(j as u32).to_le_bytes());
        message[48..64].copy_from_slice(&linear.to_le_bytes());
        message[64..80].copy_from_slice(&quadratic.to_le_bytes());
        let challenge = (0..256u32)
            .find_map(|attempt| {
                message[44..48].copy_from_slice(&attempt.to_le_bytes());
                let output = shake::<48>(&message);
                let r = u128::from_le_bytes(output[..16].try_into().unwrap());
                if r >= MODULUS {
                    return None;
                }
                digest.copy_from_slice(&output[16..]);
                Some(r)
            })
            .ok_or_else(|| error("segment challenge rejection limit"))?;
        let constant = sub(claim, mul(statement.anchor[j], add(linear, quadratic)));
        claim = add(
            constant,
            mul(challenge, add(linear, mul(challenge, quadratic))),
        );
        point.push(challenge);
    }
    let evaluations = &pairs[rounds..];
    let terminal = evaluations
        .iter()
        .zip(statement.weights)
        .fold(0, |sum, (&[left, right], &weight)| {
            add(sum, mul(weight, mul(left, right)))
        });
    if terminal != claim {
        return Err(error("segment terminal identity"));
    }
    if !authenticate(&point, evaluations) {
        return Err(error("segment operand authentication"));
    }
    Ok(())
}

/// Bias-free, fixed-point output head. Only the requested hidden rows are
/// supplied, and output scores tie in favor of the lowest vocabulary index.
pub struct OutputHead<'a> {
    pub hidden: &'a [i32],
    pub weights: &'a [i32],
    pub width: usize,
    pub fraction: u32,
}

impl Metal {
    pub fn greedy(&self, head: OutputHead<'_>) -> Result<Vec<u32>> {
        let _pool = Pool::enter();
        if head.width == 0
            || head.fraction > 62
            || head.hidden.is_empty()
            || head.weights.is_empty()
            || !head.hidden.len().is_multiple_of(head.width)
            || !head.weights.len().is_multiple_of(head.width)
            || head.hidden.len() > 1 << 28
            || head.weights.len() > 1 << 28
        {
            return Err(error("invalid output head dimensions"));
        }
        let rows = head.hidden.len() / head.width;
        let vocabulary = head.weights.len() / head.width;
        let tiles = vocabulary.div_ceil(32);
        let count = rows
            .checked_mul(tiles)
            .filter(|&n| n <= 1 << 24)
            .ok_or_else(|| error("output candidate buffer too large"))?;
        let upload = |values: &[i32]| -> Result<Buffer> {
            let buffer = Buffer::new(&self.device, values.len())?;
            unsafe {
                let destination = send!(buffer.object.id(), "contents", *mut i32);
                std::ptr::copy_nonoverlapping(values.as_ptr(), destination, values.len());
            }
            Ok(buffer)
        };
        let hidden = upload(head.hidden)?;
        let weight = upload(head.weights)?;
        let candidates = Buffer::new(&self.device, count * 5)?;
        let tokens = Buffer::new(&self.device, rows)?;
        let params = [
            head.width as u32,
            vocabulary as u32,
            tiles as u32,
            head.fraction,
        ];
        unsafe {
            let command = send!(self.queue.id(), "commandBuffer", Id);
            if command.is_null() {
                return Err(error("Metal command buffer"));
            }
            let encoder = send!(command, "computeCommandEncoder", Id);
            if encoder.is_null() {
                return Err(error("Metal compute encoder"));
            }
            for (slot, buffer) in [&hidden, &weight, &candidates, &tokens]
                .into_iter()
                .enumerate()
            {
                send!(encoder, "setBuffer:offset:atIndex:", (), buffer.object.id() => Id, 0usize => usize, slot => usize);
            }
            send!(encoder, "setBytes:length:atIndex:", (), params.as_ptr() => *const u32, 16usize => usize, 4usize => usize);
            for (kernel, groups) in [(5, count), (6, rows)] {
                send!(encoder, "setComputePipelineState:", (), self.kernels[kernel].id() => Id);
                send!(encoder, "dispatchThreadgroups:threadsPerThreadgroup:", (), Size::x(groups) => Size, Size::x(LANES) => Size);
            }
            send!(encoder, "endEncoding", ());
            send!(command, "commit", ());
            send!(command, "waitUntilCompleted", ());
            if send!(command, "status", usize) != 4 {
                return Err(metal_error(
                    send!(command, "error", Id),
                    "Metal output head failed",
                ));
            }
        }
        Ok(tokens.read())
    }
}
