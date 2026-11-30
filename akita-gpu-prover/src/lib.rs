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
    kernels: [Object; 55],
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
            let mut kernels = Vec::with_capacity(49);
            for name in [
                "begin_segment",
                "coefficients",
                "advance",
                "finish_segment",
                "equality_tables",
                "vocabulary_tiles",
                "greedy_tokens",
                "transform_key",
                "ring_products",
                "ring_image",
                "outer_digits",
                "compression_digits",
                "opening_partial",
                "opening_value",
                "fold_root_source",
                "packing_quotient",
                "native_fold_draw",
                "unrank_sparse",
                "relation_quotient",
                "inner_quotient",
                "clear_witness",
                "copy_witness",
                "gather_root_digits",
                "write_quotient_digits",
                "ring_switch_draw",
                "range_equalities",
                "range_coefficients",
                "range_advance",
                "range_finish",
                "evaluate_keys",
                "stage2_basis",
                "stage2_lanes",
                "stage2_coefficients",
                "stage2_advance",
                "stage2_bind",
                "stage2_finish",
                "recursive_equalities",
                "recursive_partials",
                "recursive_value",
                "recursive_draw",
                "recursive_coins",
                "recursive_spectra",
                "recursive_response",
                "recursive_packing_quotient",
                "range_product",
                "range_product_finish",
                "batch_range_leaves",
                "reduced_relation",
                "reduced_quadratic",
                "selective_candidates",
                "selective_coins",
                "norm_start",
                "norm_coefficients",
                "norm_advance",
                "terminal_binding",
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
    let lanes = sponge(message, 0x1f);
    std::array::from_fn(|i| (lanes[i / 8] >> (8 * (i % 8))) as u8)
}
fn sponge(message: &[u8], domain: u8) -> [u64; 25] {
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
    last[remainder.len()] = domain;
    last[RATE - 1] |= 0x80;
    absorb(&last);
    lanes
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

const PRIMES: [(u32, u32); 6] = [
    (1073707009, 110668061),
    (1073698817, 1001574163),
    (1073692673, 295993548),
    (1073682433, 799212603),
    (1073668097, 409813024),
    (1073655809, 114328893),
];

#[derive(Clone, Copy)]
struct Matrix {
    rows: usize,
    columns: usize,
    degree: usize,
}
impl Matrix {
    fn len(&self) -> usize {
        self.rows * self.columns * self.degree
    }
}
struct RootProfile {
    values: usize,
    polynomials: usize,
    blocks: usize,
    slices: usize,
    inner: Matrix,
    outer: Matrix,
}
impl RootProfile {
    // Exact root geometries from the local q128 K16 W8R2 catalog. Full
    // recursive schedule admission belongs to the opening verifier.
    fn catalog(variables: usize, polynomials: usize) -> Result<Self> {
        let (blocks, slices, rows, columns, degree, outer_cols) = match (variables, polynomials) {
            (13, 2) => (8, 4, 1, 2, 512, 688),
            (16, 47) => (2, 2, 3, 256, 128, 6063),
            _ => return Err(error("K16 commitment shape is not implemented")),
        };
        Ok(Self {
            values: 1 << variables,
            polynomials,
            blocks,
            slices,
            inner: Matrix {
                rows,
                columns,
                degree,
            },
            outer: Matrix {
                rows: 1,
                columns: outer_cols,
                degree: 128,
            },
        })
    }

    fn encode_commitment(&self, payload: &[u8; 256]) -> Vec<u8> {
        const TABLE: [u8; 32] = [
            131, 91, 64, 79, 1, 209, 225, 36, 172, 155, 108, 249, 193, 239, 196, 179, 254, 204,
            110, 242, 98, 34, 206, 190, 203, 186, 145, 120, 241, 167, 127, 204,
        ];
        let mut bytes = vec![4];
        for n in [
            self.values.ilog2() as usize,
            self.polynomials,
            self.inner.columns * self.blocks,
            self.inner.columns,
            self.blocks,
            self.slices,
        ] {
            bytes.extend((n as u64).to_le_bytes());
        }
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        let inner_bound = if self.inner.degree == 512 {
            38_836
        } else {
            507_780
        };
        for (role, matrix, bound) in [(1, self.inner, inner_bound), (2, self.outer, 7u128)] {
            bytes.extend([3, 2, role]);
            bytes.extend(TABLE);
            bytes.extend((matrix.degree as u32).to_le_bytes());
            bytes.extend((matrix.rows as u64).to_le_bytes());
            bytes.extend((matrix.columns as u64).to_le_bytes());
            bytes.extend(bound.to_le_bytes());
            if role == 1 {
                bytes.extend(3u32.to_le_bytes());
                bytes.extend(43u64.to_le_bytes());
            }
        }
        bytes.extend(payload);
        bytes
    }
}
struct SuccessorProfile {
    inner: Matrix,
    outer: Matrix,
    blocks: usize,
    slices: usize,
    live: usize,
    log_basis: u32,
    depth: u32,
    response_depth: u32,
    chunks: [u32; 9],
    opening: Matrix,
}
impl RootProfile {
    fn successor(&self) -> SuccessorProfile {
        let (degree, ranks, positions, blocks, outer_width, slices, live, log_basis, depth) =
            if self.inner.degree == 512 {
                (128, 3, 256, 30, 1980, 1, 952320, 6, 22)
            } else {
                (64, 6, 512, 92, 11868, 2, 2983680, 3, 43)
            };
        SuccessorProfile {
            inner: Matrix {
                degree,
                rows: ranks,
                columns: positions,
            },
            outer: Matrix {
                degree,
                rows: 1,
                columns: outer_width,
            },
            blocks,
            slices,
            live,
            log_basis,
            depth,
            response_depth: if degree == 128 { 2 } else { 4 },
            chunks: if degree == 128 {
                [0, 3, 6, 9, 12, 15, 18, 21, 30]
            } else {
                [0, 3, 6, 9, 44, 47, 50, 53, 92]
            },
            opening: Matrix {
                degree: 64,
                columns: blocks * depth as usize,
                rows: if degree == 128 { 2 } else { 1 },
            },
        }
    }
}

impl RootProfile {
    fn second_commitment(&self) -> (CommitGeometry, Matrix, Matrix) {
        let (inner_rows, outer_rows, outer_width, blocks, live, basis, depth) =
            if self.inner.degree == 512 {
                (8, 2, 3168, 18, 1172672, 6, 22)
            } else {
                (5, 1, 9890, 46, 3013568, 3, 43)
            };
        (
            CommitGeometry {
                inner_key: 10,
                outer_key: Some(11),
                compression: Some(9),
                blocks,
                slices: 1,
                live,
                basis,
                depth,
            },
            Matrix {
                degree: 64,
                rows: inner_rows,
                columns: 1024,
            },
            Matrix {
                degree: 64,
                rows: outer_rows,
                columns: outer_width,
            },
        )
    }
}

struct ReducedStep {
    blocks: usize,
    live: usize,
    rank_a: usize,
    rank_b: usize,
    fold_depth: u32,
    basis: u32,
    depth: u32,
    positions: usize,
    open_key: usize,
    norm_cap: Option<u64>,
    compression: Option<usize>,
    next: CommitGeometry,
}

impl RootProfile {
    fn reduced(&self) -> ReducedStep {
        let (blocks, live, rank_a, rank_b, fold_depth, basis, depth, blocks_next, live_next, b) =
            if self.inner.degree == 512 {
                (18, 1172672, 8, 2, 3, 6, 22, 7, 457472, 2)
            } else {
                (46, 3013568, 5, 1, 4, 3, 43, 16, 1046272, 1)
            };
        ReducedStep {
            blocks,
            live,
            rank_a,
            rank_b,
            fold_depth,
            basis,
            depth,
            positions: 1024,
            open_key: 12,
            norm_cap: None,
            compression: Some(13),
            next: CommitGeometry {
                inner_key: 14,
                outer_key: Some(15),
                compression: Some(if b == rank_b { 9 } else { 13 }),
                blocks: blocks_next,
                slices: 1,
                live: live_next,
                basis: if basis == 6 { 6 } else { 5 },
                depth: if basis == 6 { 22 } else { 26 },
            },
        }
    }
}

impl ReducedStep {
    fn suffix(columns: usize) -> [Self; 2] {
        if columns == 47 {
            return [
                (
                    16,
                    1046272,
                    1024,
                    1,
                    5,
                    26,
                    16,
                    Some(13),
                    402091717,
                    9,
                    288768,
                    18,
                ),
                (
                    9, 288768, 512, 2, 6, 22, 19, None, 1348418954, 4, 128896, 20,
                ),
            ]
            .map(
                |(
                    blocks,
                    live,
                    positions,
                    rank_b,
                    basis,
                    depth,
                    open_key,
                    compression,
                    cap,
                    next_blocks,
                    next_live,
                    b,
                )| Self {
                    blocks,
                    live,
                    rank_a: 4,
                    rank_b,
                    fold_depth: 2,
                    basis,
                    depth,
                    positions,
                    open_key,
                    norm_cap: Some(cap),
                    compression,
                    next: CommitGeometry {
                        inner_key: 17,
                        outer_key: Some(b),
                        compression: None,
                        blocks: next_blocks,
                        slices: 1,
                        live: next_live,
                        basis: 6,
                        depth: 22,
                    },
                },
            );
        }
        [
            (1024, 457472, Some(13), [17, 15], 7, 222976),
            (512, 222976, None, [18, 19], 4, 124672),
        ]
        .map(
            |(positions, live, compression, [a, b], blocks, next_live)| Self {
                blocks: 7,
                live,
                rank_a: 5,
                rank_b: 2,
                fold_depth: 2,
                basis: 6,
                depth: 22,
                positions,
                open_key: 16,
                norm_cap: None,
                compression,
                next: CommitGeometry {
                    inner_key: a,
                    outer_key: Some(b),
                    compression: None,
                    blocks,
                    slices: 1,
                    live: next_live,
                    basis: 6,
                    depth: 22,
                },
            },
        )
    }

    fn final_nonterminal(columns: usize) -> Self {
        let (live, cap, open_key) = if columns == 2 {
            (124672, 2489788259, 20)
        } else {
            (128896, 2562482807, 21)
        };
        Self {
            blocks: 4,
            live,
            positions: 512,
            rank_a: 4,
            rank_b: 1,
            fold_depth: 2,
            basis: 6,
            depth: 22,
            open_key,
            norm_cap: Some(cap),
            compression: None,
            next: CommitGeometry {
                inner_key: open_key + 1,
                outer_key: None,
                compression: None,
                blocks: 6,
                slices: 1,
                live: 93696,
                basis: 6,
                depth: 22,
            },
        }
    }

    fn opening_rows(&self) -> usize {
        self.rank_a + self.rank_b + if self.compression.is_some() { 7 } else { 3 }
    }
}

#[derive(Clone, Copy)]
struct CommitGeometry {
    inner_key: usize,
    outer_key: Option<usize>,
    compression: Option<usize>,
    blocks: usize,
    slices: usize,
    live: usize,
    basis: u32,
    depth: u32,
}

struct WitnessDigits<'a> {
    z: &'a Buffer,
    packing: &'a Buffer,
    a: &'a Buffer,
    quotients: &'a [Buffer],
    commit: &'a [RingProduct],
    open: &'a [RingProduct],
    chunks: [u32; 9],
    polynomials: usize,
    a_rows: usize,
    a_degree: usize,
    b_degree: usize,
    d_degree: usize,
    b_slices: usize,
    retained: usize,
    depth: u32,
    basis: u32,
    alignment: usize,
}

/// Akita v6 transcript descriptor for one K16 group in the Lagrange basis.
/// The schedule and grinding digests come from the checked-in w8r2 catalog.
/// The supplied seed identifies the public matrix and is hashed per instance.
pub fn akita_instance_descriptor(
    variables: usize,
    columns: usize,
    seed: [u8; 32],
) -> Result<Vec<u8>> {
    RootProfile::catalog(variables, columns)?;
    // Digests in order: catalog row, effective schedule, grinding plan,
    // and opening layout. Written as little-endian words.
    let (plan, layout): ([u64; 12], [u64; 4]) = if columns == 2 {
        (
            [
                0x8db8f2b2ba02ba51,
                0x33de7f529b47e157,
                0x573c6523888146b5,
                0xcb6f72c06faf2f4a,
                0xff3546fa0cc5cd0e,
                0xad75b3ed2e92559a,
                0x68860a533c16306e,
                0x324e39dd6b9ea510,
                0xd451c584491b2ff9,
                0xd39c2a37c4010b90,
                0x232ea5b3b7673437,
                0xbd788b3be90494a9,
            ],
            [
                0xd0941bce90afd580,
                0x08228a48a9a4a743,
                0xd8b999beea1a5e9f,
                0xa6f0e416aa5f0465,
            ],
        )
    } else {
        (
            [
                0x9423ec3071454401,
                0xf18e85a8cc6b591b,
                0x13d60a20e0dd3972,
                0x4a942f753cd1a26e,
                0xf144fe0e32a40d02,
                0x03c6e1b03eea94b0,
                0x76fa49b28411599d,
                0x3db60f3c6c6dec4a,
                0xe2adadcb42236bf1,
                0x150a8f7c36e592b8,
                0x65c6f5163e828678,
                0xd32d8261e05b48e2,
            ],
            [
                0x1314724b2631c276,
                0xd1cb8b6967e40b95,
                0x9d05a539ab33c12f,
                0x62579662e8eac511,
            ],
        )
    };
    let mut descriptor = Vec::with_capacity(320);
    descriptor.extend(6u64.to_le_bytes());
    descriptor.extend([0; 16]);
    descriptor.extend(MODULUS.to_be_bytes());
    // Base-field opening, decomposition, SIS family, compression policy.
    descriptor.extend(
        [1u64, 1, 3, 1, 1, 128, 2, 4]
            .into_iter()
            .flat_map(u64::to_le_bytes),
    );
    let mut setup = [1; 33];
    setup[1..].copy_from_slice(&seed);
    descriptor.extend(
        sponge(&setup, 0x06)[..4]
            .iter()
            .flat_map(|x| x.to_le_bytes()),
    );
    descriptor.extend(0u64.to_le_bytes()); // Transparent protocol.
    descriptor.extend(plan.into_iter().flat_map(u64::to_le_bytes));
    // One group, one arity, one polynomial count, Lagrange basis.
    descriptor.extend(
        [1, 1, variables as u64, 1, columns as u64, 0]
            .into_iter()
            .flat_map(u64::to_le_bytes),
    );
    descriptor.extend(layout.into_iter().flat_map(u64::to_le_bytes));
    Ok(descriptor)
}

struct RingKey {
    matrix: Matrix,
    tables: Buffer,
    spectrum: Buffer,
    cyclic: Option<Buffer>,
}

struct RingProduct {
    source: Buffer,
    image: Buffer,
    key: usize,
}

pub struct AkitaRoot<'a> {
    metal: &'a Metal,
    profile: RootProfile,
    keys: Vec<RingKey>,
    descriptor: Vec<u8>,
    setup: Buffer,
    combinations: Buffer,
    recursive_combinations: Buffer,
    recursive_bounds: Buffer,
}

fn public_setup(seed: [u8; 32], fields: usize) -> Vec<u32> {
    const PAGE: usize = 4096;
    let mut result = Vec::with_capacity(4 * fields);
    let mut modulus = [0u8; 32];
    modulus[16..].copy_from_slice(&MODULUS.to_be_bytes());
    for page in 0..fields.div_ceil(PAGE) {
        let mut message = Vec::new();
        for (label, value) in [
            (
                b"domain".as_slice(),
                b"akita/commitment/public-field-stream".as_slice(),
            ),
            (b"derivation", b"shake256-paged-v1"),
            (b"page_field_elements", &(PAGE as u64).to_le_bytes()),
            (b"seed", &seed),
            (b"field", &modulus),
            (b"page", &(page as u64).to_le_bytes()),
        ] {
            message.extend_from_slice(&(label.len() as u64).to_le_bytes());
            message.extend_from_slice(label);
            message.extend_from_slice(&(value.len() as u64).to_le_bytes());
            message.extend_from_slice(value);
        }
        let mut sponge = sponge(&message, 0x1f);
        let mut word = 0;
        let mut next = || {
            if word == 17 {
                keccak(&mut sponge);
                word = 0;
            }
            let value = sponge[word];
            word += 1;
            value
        };
        for _ in 0..(fields - page * PAGE).min(PAGE) {
            loop {
                let value = next() as u128 | ((next() as u128) << 64);
                if value < MODULUS {
                    result.extend(scalar_words(value));
                    break;
                }
            }
        }
    }
    result
}
fn mod_pow(mut x: u64, mut exponent: u64, p: u64) -> u32 {
    let mut out = 1;
    while exponent != 0 {
        if exponent & 1 == 1 {
            out = out * x % p;
        }
        x = x * x % p;
        exponent >>= 1;
    }
    out as u32
}
fn ring_tables(degree: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(6 * (8 + 4 * degree));
    for (i, (prime, root)) in PRIMES.into_iter().enumerate() {
        let p = prime as u64;
        let psi = mod_pow(root as u64, (1024 / degree) as u64, p) as u64;
        out.extend([prime, mod_pow(degree as u64, p - 2, p)]);
        for (j, (q, _)) in PRIMES.into_iter().enumerate() {
            out.push(if j < i {
                mod_pow(q as u64 % p, p - 2, p)
            } else {
                0
            });
        }
        for factor in [
            psi,
            psi * psi % p,
            mod_pow(psi * psi % p, p - 2, p) as u64,
            mod_pow(psi, p - 2, p) as u64,
        ] {
            let mut value = 1;
            for _ in 0..degree {
                out.push(value as u32);
                value = value * factor % p;
            }
        }
    }
    out
}

struct Batch<'a> {
    metal: &'a Metal,
    command: Id,
    encoder: Id,
    _pool: Pool,
}
impl<'a> Batch<'a> {
    fn new(metal: &'a Metal) -> Result<Self> {
        let pool = Pool::enter();
        unsafe {
            let command = send!(metal.queue.id(), "commandBuffer", Id);
            if command.is_null() {
                return Err(error("Metal command buffer"));
            }
            let encoder = send!(command, "computeCommandEncoder", Id);
            if encoder.is_null() {
                return Err(error("Metal compute encoder"));
            }
            Ok(Self {
                metal,
                command,
                encoder,
                _pool: pool,
            })
        }
    }
    fn dispatch<const N: usize>(
        &self,
        k: usize,
        inputs: &[&Buffer],
        params: [u32; N],
        groups: usize,
        lanes: usize,
    ) {
        unsafe {
            for (i, b) in inputs.iter().enumerate() {
                let binding = i + usize::from(i >= 4);
                send!(self.encoder,"setBuffer:offset:atIndex:",(),b.object.id()=>Id,0usize=>usize,binding=>usize);
            }
            send!(self.encoder,"setBytes:length:atIndex:",(),params.as_ptr()=>*const u32,4 * N=>usize,4usize=>usize);
            send!(self.encoder,"setComputePipelineState:",(),self.metal.kernels[k].id()=>Id);
            send!(self.encoder,"dispatchThreadgroups:threadsPerThreadgroup:",(),Size::x(groups)=>Size,Size::x(lanes)=>Size);
        }
    }
    fn finish(self) -> Result<()> {
        unsafe {
            send!(self.encoder, "endEncoding", ());
            send!(self.command, "commit", ());
            send!(self.command, "waitUntilCompleted", ());
            if send!(self.command, "status", usize) != 4 {
                return Err(metal_error(
                    send!(self.command, "error", Id),
                    "Metal ring work failed",
                ));
            }
        }
        Ok(())
    }
}

impl Metal {
    /// Prepare the shared seeded public matrices for an explicitly supported
    /// K16 root. Preparation is reusable for every commitment under this seed.
    pub fn prepare_akita_root(
        &self,
        variables: usize,
        polynomials: usize,
        seed: [u8; 32],
    ) -> Result<AkitaRoot<'_>> {
        let profile = RootProfile::catalog(variables, polynomials)?;
        let next = profile.successor();
        let (_, second_a, second_b) = profile.second_commitment();
        let reduced = profile.reduced();
        let mut dimensions = vec![
            Matrix { ..profile.inner },
            Matrix { ..profile.outer },
            Matrix {
                rows: 1,
                columns: profile.slices * profile.outer.degree * 4,
                degree: 32,
            },
            Matrix {
                rows: 1,
                columns: 256,
                degree: 16,
            },
            Matrix {
                rows: 1,
                columns: profile.blocks * profile.polynomials * (profile.inner.degree / 128) * 43,
                degree: 128,
            },
            Matrix {
                rows: 1,
                columns: 512,
                degree: 32,
            },
            next.inner,
            next.outer,
            next.opening,
            Matrix {
                rows: 1,
                columns: next.opening.rows * 256,
                degree: 32,
            },
            second_a,
            second_b,
        ];
        let (a, b, width) = if polynomials == 2 {
            (5, 2, 770)
        } else {
            (4, 1, 1664)
        };
        let matrix = |rows, columns, degree| Matrix {
            rows,
            columns,
            degree,
        };
        dimensions.extend([
            matrix(1, reduced.blocks * reduced.depth as usize, 64),
            matrix(1, 256, 32),
            matrix(a, 1024, 64),
            matrix(b, width, 64),
        ]);
        if polynomials == 2 {
            dimensions.extend([
                matrix(1, 154, 64),
                matrix(5, 512, 64),
                matrix(4, 512, 64),
                matrix(1, 352, 64),
            ]);
        } else {
            dimensions.extend([
                matrix(1, 416, 64),
                matrix(4, 512, 64),
                matrix(2, 792, 64),
                matrix(1, 198, 64),
                matrix(1, 352, 64),
            ]);
        }
        dimensions.extend([matrix(1, 88, 64), matrix(4, 256, 64)]);
        let values = public_setup(seed, dimensions.iter().map(Matrix::len).max().unwrap());
        let mut setup = Buffer::new(&self.device, values.len())?;
        setup.upload(&values);
        let batch = Batch::new(self)?;
        let mut keys = Vec::with_capacity(dimensions.len());
        for (index, matrix) in dimensions.into_iter().enumerate() {
            let data = ring_tables(matrix.degree);
            let mut tables = Buffer::new(&self.device, data.len())?;
            tables.upload(&data);
            let spectrum = Buffer::new(&self.device, 6 * matrix.len())?;
            let rings = matrix.rows * matrix.columns;
            batch.dispatch(
                7,
                &[&setup, &tables, &spectrum],
                [matrix.degree as u32, rings as u32, 0, 0, 0, 0, 0, 0],
                6 * rings,
                matrix.degree / 2,
            );
            let cyclic = if index < 10 {
                let cyclic = Buffer::new(&self.device, 6 * matrix.len())?;
                batch.dispatch(
                    7,
                    &[&setup, &tables, &cyclic],
                    [matrix.degree as u32, rings as u32, 0, 0, 0, 0, 1, 0],
                    6 * rings,
                    matrix.degree / 2,
                );
                Some(cyclic)
            } else {
                None
            };
            keys.push(RingKey {
                matrix,
                tables,
                spectrum,
                cyclic,
            });
        }
        let degree = profile.inner.degree;
        let combinations_table = binomials(degree, if degree == 512 { 19 } else { 31 });
        let mut combinations = Buffer::new(&self.device, combinations_table.len())?;
        combinations.upload(&combinations_table);
        let table = binomials(64, 31);
        let mut recursive_combinations = Buffer::new(&self.device, table.len())?;
        recursive_combinations.upload(&table);
        let mut recursive_bounds = Buffer::new(&self.device, next.chunks.len())?;
        recursive_bounds.upload(&next.chunks);
        batch.finish()?;
        Ok(AkitaRoot {
            metal: self,
            profile,
            descriptor: akita_instance_descriptor(variables, polynomials, seed)?,
            keys,
            setup,
            combinations,
            recursive_combinations,
            recursive_bounds,
        })
    }
}

impl AkitaRoot<'_> {
    fn image(
        &self,
        batch: &Batch<'_>,
        source: &Buffer,
        key: &RingKey,
        count: usize,
        source_kind: u32,
        cyclic: bool,
    ) -> Result<Buffer> {
        let Matrix {
            rows,
            columns,
            degree,
        } = key.matrix;
        let tiles = columns.div_ceil(16);
        let products = Buffer::new(&self.metal.device, 6 * count * rows * degree * tiles)?;
        let result = Buffer::new(&self.metal.device, 4 * count * rows * degree)?;
        let params = [
            degree as u32,
            rows as u32,
            columns as u32,
            count as u32,
            tiles as u32,
            source_kind,
            cyclic as u32,
            0,
        ];
        let spectrum = if cyclic {
            key.cyclic
                .as_ref()
                .ok_or_else(|| error("missing cyclic Akita key"))?
        } else {
            &key.spectrum
        };
        batch.dispatch(
            8,
            &[source, &key.tables, spectrum, &products],
            params,
            6 * count * tiles,
            degree / 2,
        );
        batch.dispatch(
            9,
            &[&products, &key.tables, &result],
            params,
            count * rows,
            degree / 2,
        );
        Ok(result)
    }

    fn record_product(
        &self,
        batch: &Batch<'_>,
        source: Buffer,
        index: usize,
        count: usize,
    ) -> Result<RingProduct> {
        let image = self.image(batch, &source, &self.keys[index], count, 0, false)?;
        Ok(RingProduct {
            source,
            image,
            key: index,
        })
    }

    fn compression_step(
        &self,
        batch: &Batch<'_>,
        current: &Buffer,
        index: usize,
    ) -> Result<RingProduct> {
        let fields = current.words / 4;
        let digits = Buffer::new(&self.metal.device, fields * 32)?;
        batch.dispatch(
            11,
            &[current, &digits],
            [fields as u32, 0, 0, 0, 0, 0, 0, 0],
            (fields * 32).div_ceil(LANES),
            LANES,
        );
        self.record_product(batch, digits, index, 1)
    }

    fn compress(
        &self,
        batch: &Batch<'_>,
        initial: RingProduct,
        first_key: usize,
    ) -> Result<[RingProduct; 3]> {
        let first = self.compression_step(batch, &initial.image, first_key)?;
        let last = self.compression_step(batch, &first.image, 3)?;
        Ok([initial, first, last])
    }

    fn record_quotient(&self, batch: &Batch<'_>, product: &RingProduct) -> Result<Buffer> {
        let key = &self.keys[product.key];
        let fields = product.image.words / 4;
        let count = fields / (key.matrix.rows * key.matrix.degree);
        let cyclic = self.image(batch, &product.source, key, count, 0, true)?;
        batch.dispatch(
            18,
            &[&cyclic, &product.image],
            [fields as u32, 0, 0, 0, 0, 0, 0, 0],
            fields.div_ceil(LANES),
            LANES,
        );
        Ok(cyclic)
    }

    fn record_witness_commitment(
        &self,
        batch: &Batch<'_>,
        w: WitnessDigits<'_>,
        next: CommitGeometry,
    ) -> Result<SuccessorCommitment> {
        let a = &self.keys[next.inner_key];
        let device = &self.metal.device;
        let digits = Buffer::new(device, next.blocks * a.matrix.columns * a.matrix.degree / 4)?;
        batch.dispatch(
            20,
            &[&digits],
            [digits.words as u32, 0, 0, 0, 0, 0, 0, 0],
            digits.words.div_ceil(LANES),
            LANES,
        );
        let mut offset = 0;
        let copy = |input: &Buffer, start: usize, size: usize, offset: &mut usize| {
            batch.dispatch(
                21,
                &[input, &digits],
                [start as u32, *offset as u32, size as u32, 0, 0, 0, 0, 0],
                size.div_ceil(LANES),
                LANES,
            );
            *offset += size;
        };
        let total_blocks = w.chunks[8] as usize;
        let lifted = !w.quotients.is_empty();
        let units = if lifted { 8 } else { 1 };
        let z_words = w.z.words / units;
        for (chunk, span) in w.chunks.windows(2).take(units).enumerate() {
            copy(w.z, chunk * z_words, z_words, &mut offset);
            let first = span[0];
            let owned = span[1] - first;
            for (product, width, slices) in [
                (&w.open[0], w.retained, 1),
                (&w.commit[0], w.a_degree * w.a_rows, w.b_slices),
            ] {
                let block_words = width * w.depth as usize / 4;
                let size = owned as usize * w.polynomials * block_words;
                if product.source.words != total_blocks * w.polynomials * block_words {
                    return Err(error("Akita successor digit source geometry mismatch"));
                }
                if size != 0 {
                    batch.dispatch(
                        22,
                        &[&product.source, &digits],
                        [
                            offset as u32,
                            size as u32,
                            block_words as u32,
                            first,
                            owned,
                            (total_blocks / slices) as u32,
                            w.polynomials as u32,
                            0,
                        ],
                        size.div_ceil(LANES),
                        LANES,
                    );
                    offset += size;
                }
            }
            offset = offset.next_multiple_of(w.alignment / 4);
        }
        let write = |input: &Buffer, degree: usize, offset: &mut usize| {
            let coefficients = input.words / 4;
            batch.dispatch(
                23,
                &[input, &digits],
                [
                    *offset as u32,
                    coefficients as u32,
                    degree as u32,
                    w.depth,
                    w.basis,
                    0,
                    0,
                    0,
                ],
                (coefficients / 4).div_ceil(LANES),
                LANES,
            );
            *offset += w.depth as usize * coefficients / 4;
        };
        if lifted {
            for (q, degree) in [
                (w.packing, w.retained),
                (w.a, w.a_degree),
                (&w.quotients[0], w.b_degree),
                (&w.quotients[3], w.d_degree),
            ] {
                write(q, degree, &mut offset);
            }
        }
        let block_alignment = w.retained.min(w.b_degree).min(w.d_degree) / 4;
        offset = offset.next_multiple_of(block_alignment);
        for (layer, degree) in [(1, 32), (2, 16)].into_iter().take(w.commit.len() - 1) {
            offset = offset.next_multiple_of(degree / 4);
            for product in [&w.commit[layer], &w.open[layer]] {
                copy(&product.source, 0, product.source.words, &mut offset);
            }
            if lifted {
                write(&w.quotients[layer], degree, &mut offset);
                write(&w.quotients[3 + layer], degree, &mut offset);
            }
        }
        if offset.next_multiple_of(block_alignment) * 4 != next.live {
            return Err(error("Akita successor witness layout mismatch"));
        }

        let inner = self.image(batch, &digits, a, next.blocks, 0, false)?;
        let mut successor = SuccessorCommitment {
            digits,
            inner,
            products: Vec::new(),
            live: next.live,
            payload: Vec::new(),
            terminal: None,
        };
        let Some(outer_key) = next.outer_key else {
            successor.terminal =
                Some(self.record_terminal_binding(batch, &successor.inner, 256)?);
            return Ok(successor);
        };
        let b = &self.keys[outer_key];
        let words = next.slices * b.matrix.columns * b.matrix.degree / 4;
        let outer = Buffer::new(device, words)?;
        batch.dispatch(
            10,
            &[&successor.inner, &outer],
            [
                a.matrix.degree as u32,
                b.matrix.degree as u32,
                a.matrix.rows as u32,
                next.blocks as u32,
                1,
                next.slices as u32,
                next.depth,
                next.basis,
            ],
            (words / next.depth as usize).div_ceil(LANES),
            LANES,
        );
        let outer = self.record_product(batch, outer, outer_key, next.slices)?;
        successor.products = match next.compression {
            Some(key) => self.compress(batch, outer, key)?.into(),
            None => vec![outer],
        };
        Ok(successor)
    }

    fn record_terminal_binding(
        &self,
        batch: &Batch<'_>,
        fields: &Buffer,
        last: usize,
    ) -> Result<Buffer> {
        let prefix = fields.words - last * 4;
        let out = Buffer::new(&self.metal.device, prefix + 8)?;
        batch.dispatch(
            54,
            &[fields, &out],
            [prefix as u32, fields.words as u32],
            (prefix + 1).div_ceil(LANES),
            LANES,
        );
        Ok(out)
    }

    /// Canonical 256-byte root payload. Address 16 denotes a zero K16 row.
    /// Polynomials are supplied in catalog order.
    pub fn commit(&self, addresses: &[u8]) -> Result<[u8; 256]> {
        Ok(self.commit_resident(addresses)?.payload)
    }

    pub fn commit_resident(&self, addresses: &[u8]) -> Result<CommittedRoot<'_, '_>> {
        let p = &self.profile;
        if addresses.len() != p.values / 16 * p.polynomials || addresses.iter().any(|&x| x > 16) {
            return Err(error("invalid K16 address table"));
        }
        let mut packed = Buffer::new(&self.metal.device, addresses.len() / 4)?;
        let words: Vec<_> = addresses
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&x| u32::from_le_bytes(x))
            .collect();
        packed.upload(&words);
        let batch = Batch::new(self.metal)?;
        let inner = self.image(
            &batch,
            &packed,
            &self.keys[0],
            p.blocks * p.polynomials,
            1,
            false,
        )?;
        let outer_words = p.slices * p.outer.len() / 4;
        let outer = Buffer::new(&self.metal.device, outer_words)?;
        batch.dispatch(
            10,
            &[&inner, &outer],
            [
                p.inner.degree as u32,
                p.outer.degree as u32,
                p.inner.rows as u32,
                p.blocks as u32,
                p.polynomials as u32,
                p.slices as u32,
                43,
                3,
            ],
            (outer_words / 43).div_ceil(LANES),
            LANES,
        );
        let outer = self.record_product(&batch, outer, 1, p.slices)?;
        let products = self.compress(&batch, outer, 2)?;
        batch.finish()?;
        let payload = payload(&products[2].image);
        Ok(CommittedRoot {
            root: self,
            packed,
            inner,
            payload,
            products,
        })
    }
}

fn payload(buffer: &Buffer) -> [u8; 256] {
    let mut bytes = [0u8; 256];
    for (dst, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(buffer.read()) {
        *dst = word.to_le_bytes();
    }
    bytes
}

pub struct CommittedRoot<'key, 'metal> {
    root: &'key AkitaRoot<'metal>,
    packed: Buffer,
    inner: Buffer,
    payload: [u8; 256],
    products: [RingProduct; 3],
}

pub struct OpeningPreparation<'a, 'key, 'metal> {
    source: &'a CommittedRoot<'key, 'metal>,
    point: Vec<u128>,
    query: Buffer,
    partial: Buffer,
    products: [RingProduct; 3],
    pub values: Vec<u128>,
    pub payload: [u8; 256],
}

impl<'key, 'metal> CommittedRoot<'key, 'metal> {
    pub fn payload(&self) -> [u8; 256] {
        self.payload
    }

    pub fn canonical_bytes(&self) -> Vec<u8> {
        self.root.profile.encode_commitment(&self.payload)
    }

    pub fn digest(&self) -> [u8; 32] {
        let mut message = b"akita-pcs/commitment-digest/v8".to_vec();
        message.resize(32, 0);
        message.extend(self.canonical_bytes());
        let lanes = sponge(&message, 0x06);
        std::array::from_fn(|i| (lanes[i / 8] >> (8 * (i % 8))) as u8)
    }

    /// Produce the packed root opening partial for the two supported q128 profiles.
    /// Both profiles retain the entire coefficient axis in their challenge subring.
    /// The returned H payload precedes the sparse-fold challenge. It is not an opening proof.
    pub fn prepare_opening(&self, point: &[u128]) -> Result<OpeningPreparation<'_, 'key, 'metal>> {
        let p = &self.root.profile;
        if point.len() != p.values.ilog2() as usize || point.iter().any(|&x| x >= MODULUS) {
            return Err(error("invalid Akita opening point"));
        }
        let device = &self.root.metal.device;
        let mut query = Buffer::new(device, 4 * point.len())?;
        query.upload(
            &point
                .iter()
                .flat_map(|&x| scalar_words(x))
                .collect::<Vec<_>>(),
        );
        let coefficients = p.polynomials * p.blocks * p.inner.degree;
        let partial = Buffer::new(device, 4 * coefficients)?;
        debug_assert_eq!(self.inner.words, 4 * coefficients * p.inner.rows);
        let values = Buffer::new(device, 4 * p.polynomials)?;
        let batch = Batch::new(self.root.metal)?;
        let params = [
            p.inner.degree as u32,
            p.inner.columns as u32,
            p.blocks as u32,
            p.polynomials as u32,
            coefficients as u32,
            0,
            0,
            0,
        ];
        batch.dispatch(
            12,
            &[&self.packed, &query, &partial],
            params,
            coefficients.div_ceil(LANES),
            LANES,
        );
        batch.dispatch(
            13,
            &[&partial, &query, &values],
            params,
            p.polynomials,
            LANES,
        );
        let digits = Buffer::new(device, 43 * coefficients / 4)?;
        batch.dispatch(
            10,
            &[&partial, &digits],
            [
                p.inner.degree as u32,
                128,
                1,
                p.blocks as u32,
                p.polynomials as u32,
                1,
                43,
                3,
            ],
            (coefficients / 4).div_ceil(LANES),
            LANES,
        );
        let commitment = self.root.record_product(&batch, digits, 4, 1)?;
        let products = self.root.compress(&batch, commitment, 5)?;
        batch.finish()?;
        let payload = payload(&products[2].image);
        Ok(OpeningPreparation {
            source: self,
            point: point.to_vec(),
            query,
            partial,
            products,
            values: values
                .read()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|x| scalar_from_words(x))
                .collect(),
            payload,
        })
    }
}

pub struct RootFold {
    response: Buffer,
    quotient: Buffer,
}

impl RootFold {
    pub fn resident_bytes(&self) -> usize {
        4 * (self.response.words + self.quotient.words)
    }
}

impl OpeningPreparation<'_, '_, '_> {
    pub fn resident_bytes(&self) -> usize {
        4 * (self.partial.words
            + self
                .products
                .iter()
                .map(|product| product.source.words + product.image.words)
                .sum::<usize>())
    }

    /// Apply the signed support of each sparse challenge after binding H.
    /// Each block has one sorted list, in polynomial-major, block-major order.
    /// Its entries are signed one-based coefficient indices.
    pub fn fold(&self, challenges: &[i16]) -> Result<RootFold> {
        let root = self.source.root;
        let p = &root.profile;
        let degree = p.inner.degree;
        let (terms, depth) = if degree == 512 { (19, 2) } else { (31, 3) };
        if challenges.len() != p.polynomials * p.blocks * terms
            || challenges.chunks_exact(terms).any(|entries| {
                entries
                    .iter()
                    .any(|&i| i == 0 || i.unsigned_abs() as usize > degree)
                    || entries
                        .windows(2)
                        .any(|w| w[0].unsigned_abs() >= w[1].unsigned_abs())
            })
        {
            return Err(error("invalid Akita sparse fold challenge"));
        }
        let device = &root.metal.device;
        let mut coins = Buffer::new(device, challenges.len())?;
        coins.upload(
            &challenges
                .iter()
                .map(|&i| i as i32 as u32)
                .collect::<Vec<_>>(),
        );
        let batch = Batch::new(root.metal)?;
        let (folded, overflow) = self.record_fold(&batch, &coins, terms, depth)?;
        batch.finish()?;
        check_fold_capacity(&overflow)?;
        Ok(folded)
    }

    fn record_fold(
        &self,
        batch: &Batch<'_>,
        coins: &Buffer,
        terms: usize,
        depth: usize,
    ) -> Result<(RootFold, Buffer)> {
        let p = &self.source.root.profile;
        let device = &self.source.root.metal.device;
        let degree = p.inner.degree;
        let width = p.inner.columns * degree;
        let response = Buffer::new(device, 8 * width * depth / 4)?;
        let mut overflow = Buffer::new(device, 1)?;
        overflow.upload(&[0]);
        let quotient = Buffer::new(device, 4 * degree)?;
        let knobs = [
            degree as u32,
            p.inner.columns as u32,
            p.blocks as u32,
            p.polynomials as u32,
            terms as u32,
            depth as u32,
            0,
            0,
        ];
        batch.dispatch(
            14,
            &[&self.source.packed, coins, &response, &overflow],
            knobs,
            (8 * width / 4).div_ceil(LANES),
            LANES,
        );
        batch.dispatch(
            15,
            &[&self.partial, coins, &quotient],
            knobs,
            degree.div_ceil(LANES),
            LANES,
        );
        Ok((RootFold { response, quotient }, overflow))
    }
}

fn check_fold_capacity(overflow: &Buffer) -> Result<()> {
    if overflow.read()[0] == 0 {
        Ok(())
    } else {
        Err(error("Akita sparse response exceeds scheduled digit depth"))
    }
}

/// The first recursive commitment. Its input remains packed on Metal.
pub struct SuccessorCommitment {
    digits: Buffer,
    inner: Buffer,
    products: Vec<RingProduct>,
    live: usize,
    payload: Vec<u8>,
    terminal: Option<Buffer>,
}

impl SuccessorCommitment {
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }

    fn image(&self) -> &Buffer {
        self.products
            .last()
            .map(|p| &p.image)
            .or(self.terminal.as_ref())
            .expect("successor commitment image")
    }

    fn read_payload(&mut self) {
        self.payload = self
            .image()
            .read()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
    }

    pub fn live_coefficients(&self) -> usize {
        self.live
    }

    fn resident_bytes(&self) -> usize {
        4 * (self.digits.words
            + self.inner.words
            + self.terminal.as_ref().map_or(0, |b| b.words)
            + self
                .products
                .iter()
                .map(|p| p.source.words + p.image.words)
                .sum::<usize>())
    }
}

struct RangeProductProof {
    rounds: Buffer,
    terminal: Buffer,
    children: usize,
}

#[derive(Clone, Copy)]
struct NormGeometry {
    coefficients: u32,
    depth: u32,
    basis: u32,
    cap: u64,
}

struct NormProof {
    records: Buffer,
    header: Buffer,
    virtuals: Buffer,
}

struct RangeProof {
    products: Vec<RangeProductProof>,
    rounds: Buffer,
    terminal: Buffer,
    compressed: bool,
    norm: Option<NormProof>,
}

impl RangeProof {
    fn append(&self, prefix: &mut Vec<u8>) {
        let emit_rounds = |buffer: &Buffer, arity, prefix: &mut Vec<u8>| {
            for round in buffer.read().as_chunks::<21>().0 {
                for word in &round[..4 * arity] {
                    prefix.extend(word.to_le_bytes());
                }
                leb128(round[16], prefix);
            }
        };
        for proof in &self.products {
            emit_rounds(&proof.rounds, proof.children.min(4), prefix);
            let terminal = proof.terminal.read();
            for word in &terminal[..4 * proof.children] {
                prefix.extend(word.to_le_bytes());
            }
            leb128(terminal[32], prefix);
        }
        if let Some(norm) = &self.norm {
            let header = norm.header.read();
            for word in &header[..4] {
                prefix.extend(word.to_le_bytes());
            }
            leb128(header[4], prefix);
            for round in norm.records.read().as_chunks::<21>().0 {
                for word in &round[..20] {
                    prefix.extend(word.to_le_bytes());
                }
                leb128(round[20], prefix);
            }
            for word in &norm.virtuals.read() {
                prefix.extend(word.to_le_bytes());
            }
        } else {
            emit_rounds(&self.rounds, 4, prefix);
        }
        let terminal = self.terminal.read();
        for word in &terminal[..4] {
            prefix.extend(word.to_le_bytes());
        }
        if self.norm.is_some() {
            leb128(terminal[20], prefix);
        }
        for &nonce in &terminal[5 - usize::from(self.compressed)..6] {
            leb128(nonce, prefix);
        }
    }

    fn words(&self) -> usize {
        self.rounds.words
            + self.terminal.words
            + self
                .norm
                .as_ref()
                .map_or(0, |p| p.records.words + p.header.words + p.virtuals.words)
            + self
                .products
                .iter()
                .map(|p| p.rounds.words + p.terminal.words)
                .sum::<usize>()
    }
}

// Field counts in the Metal Stage2Basis structure, ending with 16 groups of four.
const STAGE2_BASIS_LOW: usize = 513 + 43 + 128 + 32 + 32 + 1024 + 128;
const STAGE2_BASIS_FIELDS: usize = STAGE2_BASIS_LOW + 4 * 16;

struct RelationProfile {
    keys: [usize; 6],
    chunks: [u32; 9],
    polynomials: usize,
    slices: usize,
    response_depth: usize,
    depth: u32,
    basis: u32,
    terms: usize,
    retained: usize,
    alignment: usize,
}

struct FoldSumcheck {
    rounds: Buffer,
    value: Buffer,
    #[cfg(test)]
    weight_basis: Buffer,
    #[cfg(test)]
    weight_lanes: Buffer,
    #[cfg(test)]
    reduced_linear: Option<Buffer>,
}

impl FoldSumcheck {
    fn evaluation(&self) -> (Vec<u128>, u128) {
        let point = self
            .rounds
            .read()
            .as_chunks::<17>()
            .0
            .iter()
            .map(|row| scalar_from_words(&row[13..17]))
            .collect();
        (point, scalar_from_words(&self.value.read()))
    }

    fn append(&self, prefix: &mut Vec<u8>) {
        for row in self.rounds.read().as_chunks::<17>().0 {
            for field in &row[..12] {
                prefix.extend(field.to_le_bytes());
            }
            leb128(row[12], prefix);
        }
        for word in self.value.read() {
            prefix.extend(word.to_le_bytes());
        }
    }
}

struct SumcheckScratch {
    first: Buffer,
    second: Buffer,
    partials: Buffer,
}

impl SumcheckScratch {
    fn new(device: &Object, size: usize) -> Result<Self> {
        Ok(Self {
            first: Buffer::new(device, 2 * size)?,
            second: Buffer::new(device, size)?,
            partials: Buffer::new(device, 16 * (size / 2).div_ceil(LANES))?,
        })
    }
}

/// The opening payload and folded digit response of the first recursive level.
pub struct RecursiveFold {
    pub successor: SuccessorCommitment,
    ring_challenges: Buffer,
    range: RangeProof,
    sumcheck: FoldSumcheck,
    products: [RingProduct; 3],
    partials: Buffer,
    duplex: Buffer,
    coins: Buffer,
    response: Buffer,
    quotient: Buffer,
    inner_quotient: Buffer,
    other_quotients: Vec<Buffer>,
}

impl RecursiveFold {
    /// Evaluation claim carried to the second recursive level.
    pub fn successor_evaluation(&self) -> (Vec<u128>, u128) {
        self.sumcheck.evaluation()
    }

    pub fn resident_bytes(&self) -> usize {
        self.successor.resident_bytes()
            + 4 * (self.ring_challenges.words
                + self.range.words()
                + self.sumcheck.rounds.words
                + self.sumcheck.value.words
                + self.partials.words
                + self.duplex.words
                + self.coins.words
                + self.response.words
                + self.quotient.words
                + self.inner_quotient.words
                + self.other_quotients.iter().map(|b| b.words).sum::<usize>()
                + self
                    .products
                    .iter()
                    .map(|p| p.source.words + p.image.words)
                    .sum::<usize>())
    }
}

pub struct ReducedFold {
    pub successor: SuccessorCommitment,
    message_words: usize,
    duplex: Buffer,
    range: RangeProof,
    sumcheck: FoldSumcheck,
    h: Vec<u8>,
    challenges: Buffer,
}

impl ReducedFold {
    pub fn successor_evaluation(&self) -> (Vec<u128>, u128) {
        self.sumcheck.evaluation()
    }

    pub fn opening_payload(&self) -> &[u8] {
        &self.h
    }

    pub fn resident_bytes(&self) -> usize {
        self.successor.resident_bytes()
            + 4 * (self.duplex.words
                + self.range.words()
                + self.sumcheck.rounds.words
                + self.sumcheck.value.words
                + self.challenges.words)
    }
}

pub struct NativeRootFold {
    pub witness: RootFold,
    pub successor: SuccessorCommitment,
    pub recursive: RecursiveFold,
    pub reduced: ReducedFold,
    pub suffix: [ReducedFold; 3],
    /// Canonical native proof bytes for the admitted schedule.
    pub proof: Vec<u8>,
    weights: Buffer,
    duplex: Buffer,
    relation_quotients: Vec<Buffer>,
    inner_quotient: Buffer,
    ring_challenges: Buffer,
    range: RangeProof,
    sumcheck: FoldSumcheck,
}

impl NativeRootFold {
    /// Evaluation claim for the first recursive witness, with coordinates
    /// ordered from the least significant address bit.
    pub fn successor_evaluation(&self) -> (Vec<u128>, u128) {
        self.sumcheck.evaluation()
    }

    pub fn resident_bytes(&self) -> usize {
        self.witness.resident_bytes()
            + self.successor.resident_bytes()
            + self.recursive.resident_bytes()
            + self.reduced.resident_bytes()
            + self
                .suffix
                .iter()
                .map(ReducedFold::resident_bytes)
                .sum::<usize>()
            + 4 * (self.weights.words
                + self.duplex.words
                + self.inner_quotient.words
                + self.ring_challenges.words
                + self.range.words()
                + self.sumcheck.rounds.words
                + self.sumcheck.value.words
                + self
                    .relation_quotients
                    .iter()
                    .map(|q| q.words)
                    .sum::<usize>())
    }
}

fn framed(bytes: &[u8], output: &mut Vec<u8>) {
    output.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    output.extend_from_slice(bytes);
    output.resize(output.len().next_multiple_of(8), 0);
}

fn leb128(mut n: u32, output: &mut Vec<u8>) {
    while n >= 128 {
        output.push((n as u8 & 127) | 128);
        n >>= 7;
    }
    output.push(n as u8);
}

fn binomials(degree: usize, terms: usize) -> Vec<u32> {
    let mut table = vec![0u128; (degree + 1) * (terms + 1)];
    table[..=degree].fill(1);
    for k in 1..=terms {
        for n in k..=degree {
            let idx = k * (degree + 1) + n;
            table[idx] = table[idx - 1] + table[(k - 1) * (degree + 1) + n - 1];
        }
    }
    table.into_iter().flat_map(scalar_words).collect()
}

impl OpeningPreparation<'_, '_, '_> {
    fn record_successor(
        &self,
        batch: &Batch<'_>,
        fold: &RootFold,
        inner_quotient: &Buffer,
        quotients: &[Buffer],
    ) -> Result<SuccessorCommitment> {
        let root = self.source.root;
        let p = &root.profile;
        let n = p.successor();
        root.record_witness_commitment(
            batch,
            WitnessDigits {
                z: &fold.response,
                packing: &fold.quotient,
                a: inner_quotient,
                quotients,
                commit: &self.source.products,
                open: &self.products,
                chunks: std::array::from_fn(|i| (i * p.blocks / 8) as u32),
                polynomials: p.polynomials,
                a_rows: p.inner.rows,
                a_degree: p.inner.degree,
                b_degree: 128,
                d_degree: 128,
                b_slices: p.slices,
                retained: p.inner.degree,
                depth: 43,
                basis: 3,
                alignment: 32768,
            },
            CommitGeometry {
                inner_key: 6,
                outer_key: Some(7),
                compression: Some(5),
                blocks: n.blocks,
                slices: n.slices,
                live: n.live,
                basis: n.log_basis,
                depth: n.depth,
            },
        )
    }

    fn wide_range_tables(device: &Object, basis: u32) -> Result<[Buffer; 3]> {
        let half = 1usize << (basis - 1);
        let mut leaves = vec![[0u128; 5]; half / 4];
        for (i, coeff) in leaves.iter_mut().enumerate() {
            coeff[0] = 1;
            for j in 0..4 {
                let k = (4 * i + j) as u128;
                let root = k * (k + 1);
                for degree in (1..=j + 1).rev() {
                    coeff[degree] = sub(coeff[degree - 1], mul(coeff[degree], root));
                }
                coeff[0] = sub(0, mul(coeff[0], root));
            }
        }
        let upload = |values: Vec<u32>| -> Result<Buffer> {
            let mut buffer = Buffer::new(device, values.len())?;
            buffer.upload(&values);
            Ok(buffer)
        };
        let leaf_table: Vec<_> = leaves
            .iter()
            .map(|coeff| {
                (0..half as u128)
                    .map(|d| {
                        let image = d * (d + 1);
                        coeff.iter().rev().fold(0, |v, &c| add(mul(v, image), c))
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        Ok([
            upload(
                leaf_table
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|group| {
                        (0..half).map(move |i| group.iter().fold(1, |v, column| mul(v, column[i])))
                    })
                    .flat_map(scalar_words)
                    .collect(),
            )?,
            upload(
                leaf_table
                    .into_iter()
                    .flatten()
                    .flat_map(scalar_words)
                    .collect(),
            )?,
            upload(
                leaves
                    .into_iter()
                    .flatten()
                    .flat_map(scalar_words)
                    .collect(),
            )?,
        ])
    }

    #[allow(clippy::too_many_arguments)]
    fn record_range(
        &self,
        batch: &Batch<'_>,
        successor: &SuccessorCommitment,
        transcript: &Buffer,
        challenges: &Buffer,
        control: &Buffer,
        message_words: usize,
        scratch: &SumcheckScratch,
        ring: u32,
        basis: u32,
        compressed: bool,
        norm: Option<NormGeometry>,
    ) -> Result<RangeProof> {
        let live = successor.live;
        let size = live.next_power_of_two();
        let n = size.ilog2() as usize;
        let device = &self.source.root.metal.device;
        let equality_count: usize = (0..n)
            .map(|bits| (1 << (bits / 2)) + (1 << bits.div_ceil(2)))
            .sum();
        let equality = Buffer::new(device, 4 * equality_count)?;
        let SumcheckScratch {
            first,
            second,
            partials,
        } = scratch;
        let rounds = Buffer::new(device, 21 * n)?;
        let terminal = Buffer::new(device, if norm.is_some() { 21 } else { 16 })?;
        let wide = basis >= 5;
        let mut products: Vec<RangeProductProof> = Vec::with_capacity(2);
        let leaf = Buffer::new(device, 20)?;
        if wide {
            let tables = Self::wide_range_tables(device, basis)?;
            let folded = Buffer::new(device, 8 * size)?;
            let stages: &[(u32, u32, u32, usize)] = if basis == 6 {
                &[(2, 2, 1, 0), (4, 8, 3, 1)]
            } else {
                &[(4, 4, 2, 1)]
            };
            for (stage, &(degree, children, work, table)) in stages.iter().enumerate() {
                let (point, batching) = match products.last() {
                    Some(previous) => (&previous.rounds, &previous.terminal),
                    None => (challenges, challenges),
                };
                batch.dispatch(
                    25,
                    &[point, &equality],
                    [
                        n as u32,
                        equality_count as u32,
                        ring,
                        stage as u32,
                        0,
                        0,
                        0,
                        0,
                    ],
                    equality_count.div_ceil(LANES),
                    LANES,
                );
                let rounds = Buffer::new(device, 21 * n)?;
                let terminal = Buffer::new(device, 40)?;
                for round in 0..n {
                    let count = size >> (round + 1);
                    let groups = count.div_ceil(LANES);
                    let dims = [
                        round as u32,
                        n as u32,
                        live as u32,
                        count as u32,
                        groups as u32,
                        message_words as u32,
                        degree,
                        children | ((1 << (basis - 1)) << 8),
                    ];
                    batch.dispatch(
                        44,
                        &[
                            &successor.digits,
                            &folded,
                            &tables[table],
                            partials,
                            &equality,
                            &rounds,
                            batching,
                        ],
                        dims,
                        groups,
                        LANES,
                    );
                    batch.dispatch(
                        27,
                        &[partials, &rounds, transcript, control],
                        dims,
                        1,
                        LANES,
                    );
                }
                batch.dispatch(
                    45,
                    &[&folded, &rounds, transcript, control, &terminal],
                    [n as u32, message_words as u32, children, work, 0, 0, 0, 0],
                    1,
                    LANES,
                );
                products.push(RangeProductProof {
                    rounds,
                    terminal,
                    children: children as usize,
                });
            }
            batch.dispatch(
                46,
                &[&tables[2], &products.last().unwrap().terminal, &leaf],
                [1 << (basis - 3), 0, 0, 0, 0, 0, 0, 0],
                1,
                5,
            );
        }
        let anchor = products.last().map_or(challenges, |p| &p.rounds);
        batch.dispatch(
            25,
            &[anchor, &equality],
            [
                n as u32,
                equality_count as u32,
                ring,
                wide as u32,
                0,
                0,
                0,
                0,
            ],
            equality_count.div_ceil(LANES),
            LANES,
        );
        let norm = if let Some(norm) = norm {
            let header = Buffer::new(device, 13)?;
            let virtuals = Buffer::new(device, 4)?;
            let records = Buffer::new(device, 21 * n)?;
            if basis < 5
                || norm.basis > 6
                || norm.depth != 2
                || !norm.coefficients.is_power_of_two()
                || norm.coefficients < 4
                || norm.coefficients as usize > size / 2
            {
                return Err(error("invalid direct norm geometry"));
            }
            let z = Buffer::new(device, 2 * norm.coefficients as usize)?;
            batch.dispatch(
                51,
                &[&successor.digits, transcript, control, &header],
                [
                    norm.coefficients,
                    norm.depth,
                    norm.basis,
                    message_words as u32,
                    norm.cap as u32,
                    (norm.cap >> 32) as u32,
                    0,
                    0,
                ],
                1,
                LANES,
            );
            let partial = Buffer::new(device, 20 * (size / 2).div_ceil(LANES))?;
            for round in 0..n {
                let count = size >> (round + 1);
                let groups = count.div_ceil(LANES);
                let dims = [
                    round as u32,
                    n as u32,
                    live as u32,
                    count as u32,
                    groups as u32,
                    message_words as u32,
                    norm.coefficients,
                    norm.depth,
                    norm.basis,
                    ring,
                    u32::from(wide),
                ];
                batch.dispatch(
                    52,
                    &[
                        &successor.digits,
                        first,
                        &z,
                        &partial,
                        &equality,
                        &rounds,
                        &leaf,
                        anchor,
                        &header,
                    ],
                    dims,
                    groups,
                    LANES,
                );
                batch.dispatch(
                    53,
                    &[
                        &partial, &rounds, transcript, control, &records, anchor, &header,
                    ],
                    dims,
                    1,
                    LANES,
                );
            }
            batch.dispatch(
                28,
                &[
                    first, &rounds, transcript, control, &terminal, &z, &virtuals,
                ],
                [
                    n as u32,
                    message_words as u32,
                    compressed as u32,
                    1,
                    0,
                    0,
                    0,
                    0,
                ],
                1,
                LANES,
            );
            Some(NormProof {
                records,
                header,
                virtuals,
            })
        } else {
            for round in 0..n {
                let count = size >> (round + 1);
                let groups = count.div_ceil(LANES);
                let (previous, next) = if round % 2 == 0 {
                    (first, second)
                } else {
                    (second, first)
                };
                batch.dispatch(
                    26,
                    &[
                        &successor.digits,
                        previous,
                        next,
                        partials,
                        &equality,
                        &rounds,
                        &leaf,
                    ],
                    [
                        round as u32,
                        n as u32,
                        live as u32,
                        count as u32,
                        groups as u32,
                        message_words as u32,
                        4,
                        wide as u32,
                    ],
                    groups,
                    LANES,
                );
                batch.dispatch(
                    27,
                    &[partials, &rounds, transcript, control],
                    [
                        round as u32,
                        n as u32,
                        live as u32,
                        count as u32,
                        groups as u32,
                        message_words as u32,
                        4,
                        wide as u32,
                    ],
                    1,
                    LANES,
                );
            }
            let final_table = if (n - 1).is_multiple_of(2) {
                second
            } else {
                first
            };
            batch.dispatch(
                28,
                &[
                    final_table,
                    &rounds,
                    transcript,
                    control,
                    &terminal,
                    final_table,
                    &terminal,
                ],
                [
                    n as u32,
                    message_words as u32,
                    compressed as u32,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
                1,
                LANES,
            );
            None
        };
        Ok(RangeProof {
            products,
            rounds,
            terminal,
            compressed,
            norm,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn record_relation(
        &self,
        batch: &Batch<'_>,
        successor: &SuccessorCommitment,
        range: &RangeProof,
        transcript: &Buffer,
        challenges: &Buffer,
        gamma: &Buffer,
        coins: &Buffer,
        control: &Buffer,
        message_words: usize,
        scratch: &SumcheckScratch,
        query: &Buffer,
        profile: RelationProfile,
    ) -> Result<FoldSumcheck> {
        let root = self.source.root;
        let matrices = profile.keys.map(|k| root.keys[k].matrix);
        let [a, b, _, _, d, _] = matrices;
        let device = &root.metal.device;
        let size = successor.live.next_power_of_two();
        let lanes = size / 16;
        let mut geometry = [0u32; 25];
        geometry[..16].copy_from_slice(&[
            a.degree as u32,
            a.columns as u32,
            a.rows as u32,
            profile.chunks[8],
            profile.polynomials as u32,
            profile.slices as u32,
            profile.response_depth as u32,
            lanes as u32,
            b.degree as u32,
            d.degree as u32,
            d.rows as u32,
            profile.depth,
            profile.basis,
            profile.terms as u32,
            profile.retained as u32,
            (profile.alignment / 16) as u32,
        ]);
        geometry[16..].copy_from_slice(&profile.chunks);
        let key_count = matrices.iter().map(|m| m.rows * m.columns).sum::<usize>();
        let key_values = Buffer::new(device, 4 * key_count)?;
        batch.dispatch(
            29,
            &[&root.setup, challenges, &key_values],
            geometry,
            key_count.div_ceil(LANES),
            LANES,
        );
        let basis = Buffer::new(device, 4 * STAGE2_BASIS_FIELDS)?;
        batch.dispatch(
            30,
            &[challenges, query, &range.rounds, &basis],
            geometry,
            513usize.div_ceil(LANES),
            LANES,
        );
        let high = Buffer::new(device, 16 * lanes)?;
        batch.dispatch(
            31,
            &[
                &key_values,
                &basis,
                gamma,
                coins,
                &range.rounds,
                &range.terminal,
                &high,
            ],
            geometry,
            lanes.div_ceil(LANES),
            LANES,
        );
        let low = Buffer::new(device, 16 * 16)?;
        batch.dispatch(
            21,
            &[&basis, &low],
            [4 * STAGE2_BASIS_LOW as u32, 0, 16 * 16, 0, 0, 0, 0, 0],
            (16usize * 16).div_ceil(LANES),
            LANES,
        );
        self.record_stage2(
            batch,
            successor,
            transcript,
            control,
            message_words,
            scratch,
            &low,
            high,
            basis,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_stage2(
        &self,
        batch: &Batch<'_>,
        successor: &SuccessorCommitment,
        transcript: &Buffer,
        control: &Buffer,
        message_words: usize,
        scratch: &SumcheckScratch,
        low: &Buffer,
        high: Buffer,
        basis: Buffer,
        linear: Option<Buffer>,
    ) -> Result<FoldSumcheck> {
        let device = &self.source.root.metal.device;
        let low_scratch = [Buffer::new(device, 16 * 8)?, Buffer::new(device, 16 * 4)?];
        let size = successor.live.next_power_of_two();
        let n = size.ilog2() as usize;
        let lanes = size / 16;
        let high_scratch = [
            Buffer::new(device, 16 * lanes / 2)?,
            Buffer::new(device, 16 * lanes / 4)?,
        ];
        let SumcheckScratch {
            first,
            second,
            partials,
        } = scratch;
        let rounds = Buffer::new(device, 17 * n)?;
        let value = Buffer::new(device, 4)?;
        let mut lo = low;
        let mut hi = &high;
        for round in 0..n {
            let count = size >> (round + 1);
            let groups = count.div_ceil(LANES);
            let low_width = 16 >> round.min(4);
            let knobs = [
                round as u32,
                count as u32,
                successor.live as u32,
                low_width as u32,
                groups as u32,
                message_words as u32,
                u32::from(linear.is_some()),
                0,
            ];
            let (current, next) = if round.is_multiple_of(2) {
                (second, first)
            } else {
                (first, second)
            };
            batch.dispatch(
                32,
                &[
                    &successor.digits,
                    current,
                    lo,
                    hi,
                    partials,
                    linear.as_ref().unwrap_or(&basis),
                ],
                knobs,
                groups,
                LANES,
            );
            batch.dispatch(
                33,
                &[partials, &rounds, transcript, control],
                knobs,
                1,
                LANES,
            );
            let (source, target) = if round < 4 {
                let next = &low_scratch[round % 2];
                let previous = lo;
                lo = next;
                (previous, next)
            } else {
                let next = &high_scratch[round % 2];
                let previous = hi;
                hi = next;
                (previous, next)
            };
            batch.dispatch(
                34,
                &[
                    &successor.digits,
                    current,
                    next,
                    &rounds,
                    source,
                    target,
                    linear.as_ref().unwrap_or(&basis),
                ],
                knobs,
                groups,
                LANES,
            );
        }
        let last = if n.is_multiple_of(2) { second } else { first };
        batch.dispatch(
            35,
            &[last, transcript, &value],
            [message_words as u32, 0, 0, 0, 0, 0, 0, 0],
            1,
            1,
        );
        Ok(FoldSumcheck {
            rounds,
            value,
            #[cfg(test)]
            weight_basis: basis,
            #[cfg(test)]
            weight_lanes: high,
            #[cfg(test)]
            reduced_linear: linear,
        })
    }

    fn first_recursive_fold(
        &self,
        successor: &SuccessorCommitment,
        claim: &FoldSumcheck,
        previous: &Buffer,
        previous_words: usize,
        prefix: &mut Vec<u8>,
    ) -> Result<RecursiveFold> {
        let root = self.source.root;
        let p = root.profile.successor();
        let device = &root.metal.device;
        let degree = p.inner.degree;
        let side = p.inner.columns;
        let rounds = (degree * side * p.blocks.next_power_of_two()).ilog2();
        let geometry = [
            degree as u32,
            side as u32,
            p.blocks as u32,
            p.live as u32,
            p.log_basis,
            p.response_depth,
            0,
            0,
        ];
        let block_count = p.blocks as u32;
        let point = Buffer::new(device, 4 * rounds as usize)?;
        let weight_count = degree + side + p.blocks.next_power_of_two() + 66;
        let eq = Buffer::new(device, 4 * weight_count)?;
        let partials = Buffer::new(device, 4 * 64 * p.blocks)?;
        let values = Buffer::new(device, 8)?;
        let mut digits = Some(Buffer::new(device, 16 * p.depth as usize * p.blocks)?);
        let message_words = p.blocks * 2;
        let duplex = Buffer::new(device, 2 * (message_words + 27))?;
        let control = Buffer::new(device, 6)?;
        let next_rounds = root
            .profile
            .second_commitment()
            .0
            .live
            .next_power_of_two()
            .ilog2();
        let row_bits = (p.inner.rows + p.slices + p.opening.rows + 6)
            .next_power_of_two()
            .ilog2();
        let ring_challenges = Buffer::new(device, 4 * (1 + next_rounds + row_bits) as usize)?;
        let coins = Buffer::new(device, p.blocks * 41)?;
        let spectra = Buffer::new(device, p.blocks * degree)?;
        let response = Buffer::new(device, 8 * side * degree * p.response_depth as usize / 4)?;
        let quotient = Buffer::new(device, 4 * 64)?;
        let mut overflow = Buffer::new(device, 1)?;
        let mut products = None;
        let mut other_quotients = Vec::with_capacity(6);
        for nonce in 0..4096 {
            overflow.upload(&[0]);
            let batch = Batch::new(root.metal)?;
            if nonce == 0 {
                batch.dispatch(
                    36,
                    &[&claim.rounds, &point, &eq],
                    geometry,
                    weight_count.div_ceil(LANES),
                    LANES,
                );
                batch.dispatch(
                    37,
                    &[&successor.digits, &eq, &partials],
                    geometry,
                    (64 * p.blocks).div_ceil(LANES),
                    LANES,
                );
                batch.dispatch(
                    38,
                    &[&partials, &eq, &values, &claim.value],
                    geometry,
                    1,
                    LANES,
                );
                let digits = digits
                    .take()
                    .ok_or_else(|| error("missing opening digits"))?;
                batch.dispatch(
                    10,
                    &[&partials, &digits],
                    [64, 64, 1, block_count, 1, 1, p.depth, p.log_basis],
                    (16 * p.blocks).div_ceil(LANES),
                    LANES,
                );
                let opening = root.record_product(&batch, digits, 8, 1)?;
                products = Some(root.compress(&batch, opening, 9)?);
            }
            let material = products
                .as_ref()
                .ok_or_else(|| error("missing recursive opening"))?;
            if nonce == 0 {
                for product in successor.products.iter().chain(material) {
                    other_quotients.push(root.record_quotient(&batch, product)?);
                }
            }
            batch.dispatch(
                39,
                &[
                    previous,
                    &point,
                    &values,
                    &material[2].image,
                    &duplex,
                    &control,
                ],
                [
                    previous_words as u32,
                    message_words as u32,
                    rounds,
                    nonce,
                    block_count.next_power_of_two().ilog2(),
                    0,
                    0,
                    0,
                ],
                1,
                LANES,
            );
            let count = [block_count, 0, 0, 0, 0, 0, 0, 0];
            batch.dispatch(
                40,
                &[&duplex, &root.recursive_combinations, &coins, &control],
                count,
                p.blocks.div_ceil(LANES),
                LANES,
            );
            let tables = &root.keys[6].tables;
            batch.dispatch(
                41,
                &[&coins, tables, &spectra],
                [degree as u32, 0, 0, 0, 0, 0, 0, 0],
                p.blocks,
                degree / 2,
            );
            batch.dispatch(
                42,
                &[
                    &successor.digits,
                    &spectra,
                    tables,
                    &response,
                    &root.recursive_bounds,
                    &overflow,
                ],
                geometry,
                8 * side,
                degree / 2,
            );
            batch.dispatch(43, &[&partials, &coins, &quotient], count, 1, LANES);
            let mode = (p.log_basis << 4) | p.response_depth;
            let a = &root.keys[6];
            let inner_quotient = root.image(&batch, &response, a, 1, mode, true)?;
            let negative = root.image(&batch, &response, a, 1, mode, false)?;
            batch.dispatch(
                19,
                &[&inner_quotient, &negative, &successor.inner, &coins],
                [
                    degree as u32,
                    p.inner.rows as u32,
                    block_count,
                    41,
                    degree as u32 / 64,
                    0,
                    0,
                    0,
                ],
                (degree * p.inner.rows).div_ceil(LANES),
                LANES,
            );
            let mut next = root.record_witness_commitment(
                &batch,
                WitnessDigits {
                    z: &response,
                    packing: &quotient,
                    a: &inner_quotient,
                    quotients: &other_quotients,
                    commit: &successor.products,
                    open: material,
                    chunks: p.chunks,
                    polynomials: 1,
                    a_rows: p.inner.rows,
                    a_degree: degree,
                    b_degree: p.outer.degree,
                    d_degree: 64,
                    b_slices: p.slices,
                    retained: 64,
                    depth: p.depth,
                    basis: p.log_basis,
                    alignment: 65536,
                },
                root.profile.second_commitment().0,
            )?;
            batch.dispatch(
                24,
                &[&next.products[2].image, &duplex, &ring_challenges, &control],
                [
                    message_words as u32,
                    degree.ilog2() + 1,
                    next_rounds,
                    next_rounds.ilog2() + 1,
                    row_bits,
                    row_bits.ilog2() + 1,
                    0,
                    0,
                ],
                1,
                LANES,
            );
            let scratch = SumcheckScratch::new(device, next.live.next_power_of_two())?;
            let range = self.record_range(
                &batch,
                &next,
                &duplex,
                &ring_challenges,
                &control,
                message_words,
                &scratch,
                6,
                p.log_basis,
                true,
                None,
            )?;
            let sumcheck = self.record_relation(
                &batch,
                &next,
                &range,
                &duplex,
                &ring_challenges,
                &values,
                &coins,
                &control,
                message_words,
                &scratch,
                &point,
                RelationProfile {
                    keys: [
                        6,
                        successor.products[0].key,
                        successor.products[1].key,
                        successor.products[2].key,
                        material[0].key,
                        material[1].key,
                    ],
                    chunks: p.chunks,
                    polynomials: 1,
                    slices: p.slices,
                    response_depth: p.response_depth as usize,
                    depth: p.depth,
                    basis: p.log_basis,
                    terms: 41,
                    retained: 64,
                    alignment: 65536,
                },
            )?;
            batch.finish()?;
            let status = control.read();
            if status[0] == 2 {
                return Err(error("recursive opening differs from the Stage 2 claim"));
            }
            if status[0] == 3 && overflow.read()[0] == 0 {
                return Err(error("Akita recursive ring-switch challenge exhausted"));
            }
            if status[0] == 4 && overflow.read()[0] == 0 {
                return Err(error("Akita recursive digit-range challenge exhausted"));
            }
            if status[0] == 5 && overflow.read()[0] == 0 {
                return Err(error("Akita recursive relation challenge exhausted"));
            }
            if status[0] != 0 || overflow.read()[0] != 0 {
                continue;
            }
            prefix.extend(payload(&material[2].image));
            leb128(nonce, prefix);
            leb128(status[1], prefix);
            next.read_payload();
            prefix.extend(next.payload());
            for &work in &status[3..6] {
                leb128(work, prefix);
            }
            range.append(prefix);
            sumcheck.append(prefix);
            return Ok(RecursiveFold {
                successor: next,
                ring_challenges,
                range,
                sumcheck,
                products: products.unwrap(),
                partials,
                duplex,
                coins,
                response,
                quotient,
                inner_quotient,
                other_quotients,
            });
        }
        Err(error("Akita recursive response search exhausted"))
    }

    fn reduced_fold(
        &self,
        incoming: (&SuccessorCommitment, &FoldSumcheck, &Buffer, usize),
        p: &ReducedStep,
        prefix: &mut Vec<u8>,
    ) -> Result<ReducedFold> {
        let root = self.source.root;
        let (incoming, claim, previous_duplex, previous_words) = incoming;
        if incoming.live != p.live || (incoming.products.len() == 3) != p.compression.is_some() {
            return Err(error("Akita reduced fold input geometry mismatch"));
        }
        let device = &root.metal.device;
        let batches = p.blocks.next_power_of_two();
        let rounds = ((64 * p.positions) * batches).ilog2();
        let geometry = [
            64,
            p.positions as u32,
            p.blocks as u32,
            p.live as u32,
            p.basis,
            p.fold_depth,
            0,
            0,
        ];
        let weight_count = 64 + p.positions + batches + 66;
        let point = Buffer::new(device, 4 * rounds as usize)?;
        let eq = Buffer::new(device, 4 * weight_count)?;
        let partials = Buffer::new(device, 4 * 64 * p.blocks)?;
        let values = Buffer::new(device, 8)?;
        let mut digits = Some(Buffer::new(device, 16 * p.depth as usize * p.blocks)?);
        let candidates: usize = match (p.norm_cap, p.blocks) {
            (None, _) => 0,
            (Some(_), 16) => 478,
            (Some(_), 9) => 373,
            (Some(_), 4) => 297,
            _ => return Err(error("unsupported selective L2 pool size")),
        };
        let terms = if candidates == 0 { 41 } else { 42 };
        let message_words = if candidates == 0 {
            p.blocks * 2
        } else {
            (131 * candidates).div_ceil(64)
        };
        let duplex = Buffer::new(device, 2 * (message_words + 27))?;
        let control = Buffer::new(device, 6)?;
        let coins = Buffer::new(device, p.blocks * terms)?;
        let pool = if candidates != 0 {
            Some((
                Buffer::new(device, 42 * candidates)?,
                Buffer::new(device, candidates)?,
            ))
        } else {
            None
        };
        let spectra = Buffer::new(device, p.blocks * 64)?;
        let response = Buffer::new(device, 16 * p.positions * p.fold_depth as usize)?;
        let mut bounds = Buffer::new(device, 2)?;
        bounds.upload(&[0, p.blocks as u32]);
        let mut overflow = Buffer::new(device, 1)?;
        let mut products: Option<Vec<RingProduct>> = None;
        let next_rounds = p.next.live.next_power_of_two().ilog2();
        let row_bits = p.opening_rows().next_power_of_two().ilog2();
        let challenges = Buffer::new(device, 4 * (1 + next_rounds + row_bits) as usize)?;
        for nonce in 0..4096 {
            overflow.upload(&[0]);
            let batch = Batch::new(root.metal)?;
            if nonce == 0 {
                batch.dispatch(
                    36,
                    &[&claim.rounds, &point, &eq],
                    geometry,
                    weight_count.div_ceil(LANES),
                    LANES,
                );
                batch.dispatch(
                    37,
                    &[&incoming.digits, &eq, &partials],
                    geometry,
                    (64 * p.blocks).div_ceil(LANES),
                    LANES,
                );
                batch.dispatch(
                    38,
                    &[&partials, &eq, &values, &claim.value],
                    geometry,
                    1,
                    LANES,
                );
                let digits = digits
                    .take()
                    .ok_or_else(|| error("missing reduced opening digits"))?;
                batch.dispatch(
                    10,
                    &[&partials, &digits],
                    [64, 64, 1, p.blocks as u32, 1, 1, p.depth, p.basis],
                    (16 * p.blocks).div_ceil(LANES),
                    LANES,
                );
                let opening = root.record_product(&batch, digits, p.open_key, 1)?;
                products = Some(match p.compression {
                    Some(key) => root.compress(&batch, opening, key)?.into(),
                    None => vec![opening],
                });
            }
            let open = products
                .as_ref()
                .ok_or_else(|| error("missing reduced opening material"))?;
            let h = &open.last().expect("recursive opening image").image;
            batch.dispatch(
                39,
                &[previous_duplex, &point, &values, h, &duplex, &control],
                [
                    previous_words as u32,
                    message_words as u32,
                    rounds,
                    nonce,
                    batches.ilog2(),
                    (h.words / 4) as u32,
                    0,
                    0,
                ],
                1,
                LANES,
            );
            let count = [p.blocks as u32, 0, 0, 0, 0, 0, 0, 0];
            if let Some((decoded, admitted)) = &pool {
                batch.dispatch(
                    49,
                    &[&duplex, &root.recursive_combinations, decoded, admitted],
                    [0; 8],
                    candidates,
                    32,
                );
                batch.dispatch(
                    50,
                    &[decoded, admitted, &coins, &control],
                    [candidates as u32, p.blocks as u32],
                    1,
                    32,
                );
            } else {
                batch.dispatch(
                    40,
                    &[&duplex, &root.recursive_combinations, &coins, &control],
                    count,
                    p.blocks.div_ceil(LANES),
                    LANES,
                );
            }
            let tables = &root.keys[10].tables;
            batch.dispatch(
                41,
                &[&coins, tables, &spectra],
                [64, terms as u32, 0, 0, 0, 0, 0, 0],
                p.blocks,
                32,
            );
            batch.dispatch(
                42,
                &[
                    &incoming.digits,
                    &spectra,
                    tables,
                    &response,
                    &bounds,
                    &overflow,
                ],
                geometry,
                p.positions,
                32,
            );
            let mut next = root.record_witness_commitment(
                &batch,
                WitnessDigits {
                    z: &response,
                    packing: &response,
                    a: &response,
                    quotients: &[],
                    commit: &incoming.products,
                    open,
                    chunks: std::array::from_fn(|i| if i == 0 { 0 } else { p.blocks as u32 }),
                    polynomials: 1,
                    a_rows: p.rank_a,
                    a_degree: 64,
                    b_degree: 64,
                    d_degree: 64,
                    b_slices: 1,
                    retained: 64,
                    depth: p.depth,
                    basis: p.basis,
                    alignment: 64,
                },
                p.next,
            )?;
            // The native ring-switch work price is based on the A ring's degree,
            // even though this level checks reduced rather than lifted products.
            batch.dispatch(
                24,
                &[next.image(), &duplex, &challenges, &control],
                [
                    message_words as u32,
                    7,
                    next_rounds,
                    next_rounds.ilog2() + 1,
                    row_bits,
                    row_bits.ilog2() + 1,
                    (next.image().words / 2) as u32,
                    0,
                ],
                1,
                LANES,
            );
            let size = next.live.next_power_of_two();
            let scratch = SumcheckScratch::new(device, size)?;
            let range = self.record_range(
                &batch,
                &next,
                &duplex,
                &challenges,
                &control,
                message_words,
                &scratch,
                6,
                p.basis,
                p.compression.is_some(),
                p.norm_cap.map(|cap| NormGeometry {
                    coefficients: (64 * p.positions) as u32,
                    depth: p.fold_depth,
                    basis: p.basis,
                    cap,
                }),
            )?;
            let lanes = size / 16;
            let mut dims = [0u32; 25];
            dims[..16].copy_from_slice(&[
                64,
                p.positions as u32,
                p.rank_a as u32,
                p.blocks as u32,
                1,
                p.rank_b as u32,
                p.fold_depth,
                lanes as u32,
                64,
                64,
                1,
                p.depth,
                p.basis,
                41,
                64,
                4,
            ]);
            dims[16] = p.compression.is_none() as u32;
            let basis = Buffer::new(device, 4 * STAGE2_BASIS_FIELDS)?;
            batch.dispatch(
                30,
                &[&challenges, &point, &range.rounds, &basis],
                dims,
                8,
                LANES,
            );
            let high = Buffer::new(device, 16 * lanes)?;
            let residues = [
                p.positions as u32,
                p.rank_a as u32,
                p.rank_b as u32,
                p.blocks as u32,
                p.depth,
                p.fold_depth,
                p.basis,
                next.live as u32,
                next_rounds,
                p.compression.is_some() as u32,
                terms as u32,
                u32::from(p.norm_cap.is_some()),
            ];
            let linear = Buffer::new(device, 4 * size)?;
            batch.dispatch(
                47,
                &[
                    &root.setup,
                    &point,
                    &challenges,
                    &coins,
                    &linear,
                    &basis,
                    &range.rounds,
                    &range.terminal,
                ],
                residues,
                (size / 64).div_ceil(LANES),
                LANES,
            );
            batch.dispatch(
                48,
                &[&range.rounds, &range.terminal, &high],
                residues,
                lanes.div_ceil(LANES),
                LANES,
            );
            let low = Buffer::new(device, 16 * 16)?;
            batch.dispatch(
                21,
                &[&basis, &low],
                [4 * STAGE2_BASIS_LOW as u32, 0, 16 * 16, 0, 0, 0, 0, 0],
                2,
                LANES,
            );
            let sumcheck = self.record_stage2(
                &batch,
                &next,
                &duplex,
                &control,
                message_words,
                &scratch,
                &low,
                high,
                basis,
                Some(linear),
            )?;
            batch.finish()?;
            let status = control.read();
            if status[0] == 2 {
                return Err(error("reduced opening differs from incoming claim"));
            }
            if matches!(status[0], 1 | 6) || overflow.read()[0] != 0 {
                continue;
            }
            if status[0] != 0 {
                return Err(error("Akita reduced transcript challenge exhausted"));
            }
            let h: Vec<_> = h.read().into_iter().flat_map(u32::to_le_bytes).collect();
            prefix.extend(&h);
            leb128(nonce, prefix);
            leb128(status[1], prefix);
            next.read_payload();
            prefix.extend(next.payload());
            for &work in &status[3..6] {
                leb128(work, prefix);
            }
            range.append(prefix);
            sumcheck.append(prefix);
            return Ok(ReducedFold {
                successor: next,
                duplex,
                range,
                sumcheck,
                h,
                message_words,
                challenges,
            });
        }
        Err(error("Akita reduced response search exhausted"))
    }

    fn terminal_response(&self, incoming: &ReducedFold, proof: &mut Vec<u8>) -> Result<()> {
        const POSITIONS: usize = 256;
        const BLOCKS: usize = 6;
        const COEFFICIENTS: usize = 64 * POSITIONS;
        const CANDIDATES: usize = 327;
        const WORDS: usize = 670;
        let root = self.source.root;
        let device = &root.metal.device;
        let point = Buffer::new(device, 4 * 17)?;
        let count: usize = 64 + POSITIONS + 8 + 66;
        let eq = Buffer::new(device, 4 * count)?;
        let partials = Buffer::new(device, 4 * 64 * BLOCKS)?;
        let values = Buffer::new(device, 8)?;
        let mut bounds = Buffer::new(device, 2)?;
        bounds.upload(&[0, BLOCKS as u32]);
        let geometry = [
            64,
            POSITIONS as u32,
            BLOCKS as u32,
            incoming.successor.live as u32,
            6,
            2,
            1,
            0,
        ];
        let batch = Batch::new(root.metal)?;
        batch.dispatch(
            36,
            &[&incoming.sumcheck.rounds, &point, &eq],
            geometry,
            count.div_ceil(LANES),
            LANES,
        );
        batch.dispatch(
            37,
            &[&incoming.successor.digits, &eq, &partials],
            geometry,
            (64 * BLOCKS).div_ceil(LANES),
            LANES,
        );
        batch.dispatch(
            38,
            &[&partials, &eq, &values, &incoming.sumcheck.value],
            geometry,
            1,
            LANES,
        );
        let bound = root.record_terminal_binding(&batch, &partials, 64)?;
        batch.finish()?;
        let duplex = Buffer::new(device, 2 * (WORDS + 27))?;
        let decoded = Buffer::new(device, 42 * CANDIDATES)?;
        let admitted = Buffer::new(device, CANDIDATES)?;
        let coins = Buffer::new(device, 42 * BLOCKS)?;
        let spectra = Buffer::new(device, 64 * BLOCKS)?;
        let response = Buffer::new(device, COEFFICIENTS)?;
        let control = Buffer::new(device, 6)?;
        let overflow = Buffer::new(device, 1)?;
        let tables = &root.keys[10].tables;
        for nonce in 0..4096 {
            let batch = Batch::new(root.metal)?;
            batch.dispatch(
                39,
                &[&incoming.duplex, &point, &values, &bound, &duplex, &control],
                [
                    incoming.message_words as u32,
                    WORDS as u32,
                    17,
                    nonce,
                    3,
                    (bound.words / 4) as u32,
                ],
                1,
                LANES,
            );
            batch.dispatch(
                49,
                &[&duplex, &root.recursive_combinations, &decoded, &admitted],
                [0; 8],
                CANDIDATES,
                32,
            );
            batch.dispatch(
                50,
                &[&decoded, &admitted, &coins, &control],
                [CANDIDATES as u32, BLOCKS as u32],
                1,
                32,
            );
            batch.dispatch(41, &[&coins, tables, &spectra], [64, 42], BLOCKS, 32);
            batch.dispatch(
                42,
                &[
                    &incoming.successor.digits,
                    &spectra,
                    tables,
                    &response,
                    &bounds,
                    &overflow,
                ],
                geometry,
                POSITIONS,
                32,
            );
            batch.finish()?;
            let status = control.read();
            if status[0] == 2 {
                return Err(error("terminal opening differs from incoming claim"));
            }
            if status[0] != 0 {
                continue;
            }
            let Some(encoded) = terminal_encode(&response.read()) else {
                continue;
            };
            proof.extend(bound.read().into_iter().flat_map(u32::to_le_bytes));
            leb128(nonce, proof);
            leb128(status[1], proof);
            proof.extend((encoded.len() as u32).to_le_bytes());
            proof.extend(encoded);
            return Ok(());
        }
        Err(error("Akita terminal response search exhausted"))
    }

    /// Produce the full admitted opening proof with the setup's canonical descriptor.
    /// Digit overflow advances the response nonce within the native 12-bit range.
    pub fn fold_native(&self, session: &[u8]) -> Result<NativeRootFold> {
        const SESSION_ID: [u8; 32] = [
            252, 53, 11, 200, 45, 234, 72, 91, 58, 24, 179, 26, 120, 69, 232, 160, 45, 134, 49,
            237, 138, 221, 1, 52, 30, 69, 136, 30, 170, 195, 117, 126,
        ];
        let root = self.source.root;
        let p = &root.profile;
        if session.len() > 1 << 20 {
            return Err(error("invalid Akita transcript input"));
        }
        let degree = p.inner.degree;
        let (terms, depth, bits, fold_work) = if degree == 512 {
            (19, 2, 132, 0)
        } else {
            (31, 3, 129, 6)
        };
        let count = p.polynomials * p.blocks;
        let message_words = (count * bits).div_ceil(64);
        let device = &root.metal.device;
        let mut public = SESSION_ID.to_vec();
        framed(session, &mut public);
        let mut version = [0u8; 32];
        let tag = b"akita-pcs/transcript/v8/sha3";
        version[..tag.len()].copy_from_slice(tag);
        public.extend(version);
        framed(&root.descriptor, &mut public);
        public.extend(self.source.digest());
        for &v in self.point.iter().chain(&self.values) {
            public.extend(v.to_le_bytes());
        }
        public.extend(self.payload);
        let mut input = Buffer::new(device, public.len() / 4)?;
        input.upload(
            &public
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| u32::from_le_bytes(b))
                .collect::<Vec<_>>(),
        );
        let message = Buffer::new(device, 2 * (message_words + 25 + 2))?;
        let weights = Buffer::new(device, 4 * p.polynomials)?;
        let control = Buffer::new(device, 6)?;
        let tau0 = p.successor().live.next_power_of_two().ilog2();
        // A and B rows plus consistency, D, four compression rows,
        // and the virtual row for the public evaluation.
        let tau1 = (p.inner.rows + p.slices + 7).next_power_of_two().ilog2();
        let ring_challenges = Buffer::new(device, 4 * (1 + tau0 + tau1) as usize)?;
        let coins = Buffer::new(device, count * terms)?;
        let mut relation_quotients = Vec::with_capacity(6);
        for nonce in 0..4096 {
            let batch = Batch::new(root.metal)?;
            if nonce == 0 {
                for product in self.source.products.iter().chain(&self.products) {
                    relation_quotients.push(root.record_quotient(&batch, product)?);
                }
            }
            batch.dispatch(
                16,
                &[&input, &message, &weights, &control],
                [
                    (public.len() / 8) as u32,
                    p.polynomials as u32,
                    p.polynomials.ilog2() + 1,
                    fold_work,
                    nonce,
                    message_words as u32,
                    0,
                    0,
                ],
                1,
                LANES,
            );
            batch.dispatch(
                17,
                &[&message, &root.combinations, &coins, &control],
                [
                    degree as u32,
                    terms as u32,
                    bits as u32,
                    count as u32,
                    0,
                    0,
                    0,
                    0,
                ],
                count.div_ceil(LANES),
                LANES,
            );
            let (witness, overflow) = self.record_fold(&batch, &coins, terms, depth)?;
            let a = &root.keys[0];
            let cyclic = root.image(&batch, &witness.response, a, 1, depth as u32, true)?;
            let negacyclic = root.image(&batch, &witness.response, a, 1, depth as u32, false)?;
            let fields = p.inner.rows * degree;
            batch.dispatch(
                19,
                &[&cyclic, &negacyclic, &self.source.inner, &coins],
                [
                    degree as u32,
                    p.inner.rows as u32,
                    count as u32,
                    terms as u32,
                    0,
                    0,
                    0,
                    0,
                ],
                fields.div_ceil(LANES),
                LANES,
            );
            let mut successor =
                self.record_successor(&batch, &witness, &cyclic, &relation_quotients)?;
            batch.dispatch(
                24,
                &[
                    &successor.products[2].image,
                    &message,
                    &ring_challenges,
                    &control,
                ],
                [
                    message_words as u32,
                    degree.ilog2() + 1,
                    tau0,
                    tau0.ilog2() + 1,
                    tau1,
                    tau1.ilog2() + 1,
                    0,
                    0,
                ],
                1,
                LANES,
            );
            let scratch = SumcheckScratch::new(device, successor.live.next_power_of_two())?;
            let range = self.record_range(
                &batch,
                &successor,
                &message,
                &ring_challenges,
                &control,
                message_words,
                &scratch,
                7,
                3,
                true,
                None,
            )?;
            let sumcheck = self.record_relation(
                &batch,
                &successor,
                &range,
                &message,
                &ring_challenges,
                &weights,
                &coins,
                &control,
                message_words,
                &scratch,
                &self.query,
                RelationProfile {
                    keys: [
                        0,
                        self.source.products[0].key,
                        self.source.products[1].key,
                        self.source.products[2].key,
                        self.products[0].key,
                        self.products[1].key,
                    ],
                    chunks: std::array::from_fn(|i| (i * p.blocks / 8) as u32),
                    polynomials: p.polynomials,
                    slices: p.slices,
                    response_depth: depth,
                    depth: 43,
                    basis: 3,
                    terms,
                    retained: degree,
                    alignment: 32768,
                },
            )?;
            batch.finish()?;
            let status = control.read();
            if status[0] == 1 {
                return Err(error("Akita application batching challenge exhausted"));
            }
            if status[0] == 2 || overflow.read()[0] != 0 {
                continue;
            }
            if status[0] == 3 {
                return Err(error("Akita ring-switch challenge exhausted"));
            }
            if status[0] == 4 {
                return Err(error("Akita digit-range challenge exhausted"));
            }
            if status[0] == 5 {
                return Err(error("Akita fold relation challenge exhausted"));
            }
            successor.read_payload();
            let mut prefix = self.payload.to_vec();
            leb128(status[1], &mut prefix);
            leb128(nonce, &mut prefix);
            if fold_work != 0 {
                leb128(status[2], &mut prefix);
            }
            prefix.extend(successor.payload());
            for &nonce in &status[3..6] {
                leb128(nonce, &mut prefix);
            }
            range.append(&mut prefix);
            sumcheck.append(&mut prefix);
            let recursive = self.first_recursive_fold(
                &successor,
                &sumcheck,
                &message,
                message_words,
                &mut prefix,
            )?;
            let reduced = self.reduced_fold(
                (
                    &recursive.successor,
                    &recursive.sumcheck,
                    &recursive.duplex,
                    2 * p.successor().blocks,
                ),
                &p.reduced(),
                &mut prefix,
            )?;
            let [third_plan, fourth_plan] = ReducedStep::suffix(p.polynomials);
            let third = self.reduced_fold(
                (
                    &reduced.successor,
                    &reduced.sumcheck,
                    &reduced.duplex,
                    reduced.message_words,
                ),
                &third_plan,
                &mut prefix,
            )?;
            let fourth = self.reduced_fold(
                (
                    &third.successor,
                    &third.sumcheck,
                    &third.duplex,
                    third.message_words,
                ),
                &fourth_plan,
                &mut prefix,
            )?;
            let fifth = self.reduced_fold(
                (
                    &fourth.successor,
                    &fourth.sumcheck,
                    &fourth.duplex,
                    fourth.message_words,
                ),
                &ReducedStep::final_nonterminal(p.polynomials),
                &mut prefix,
            )?;
            self.terminal_response(&fifth, &mut prefix)?;
            return Ok(NativeRootFold {
                witness,
                successor,
                recursive,
                reduced,
                suffix: [third, fourth, fifth],
                proof: prefix,
                weights,
                duplex: message,
                relation_quotients,
                inner_quotient: cyclic,
                ring_challenges,
                range,
                sumcheck,
            });
        }
        Err(error("Akita root fold response search exhausted"))
    }
}

fn terminal_encode(words: &[u32]) -> Option<Vec<u8>> {
    let mut encoded = Vec::with_capacity(18_432);
    let mut packed = 0u32;
    let mut bits = 0;
    let mut norm = 0u64;
    for &word in words {
        let z = i16::try_from(word as i32).ok()?;
        norm += u64::from(z.unsigned_abs()).pow(2);
        if norm > 1_668_080_247 {
            return None;
        }
        let value = (i32::from(z) << 1 ^ (i32::from(z) >> 15)) as u32;
        let quotient = value >> 8;
        for _ in 0..quotient {
            packed |= 1 << bits;
            bits += 1;
            if bits == 8 {
                encoded.push(packed as u8);
                packed = 0;
                bits = 0;
            }
        }
        packed |= (value & 255) << (bits + 1);
        encoded.push(packed as u8);
        packed >>= 8;
        bits += 1;
        if bits == 8 {
            encoded.push(packed as u8);
            packed = 0;
            bits = 0;
        }
        if encoded.len() > 24_576 {
            return None;
        }
    }
    if bits != 0 {
        encoded.push(packed as u8);
    }
    (encoded.len() <= 24_576).then_some(encoded)
}

#[cfg(test)]
#[path = "../tests/root_fold.rs"]
mod root_fold;
