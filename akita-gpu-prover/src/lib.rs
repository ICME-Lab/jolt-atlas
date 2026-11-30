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
        self.read_prefix(self.words)
    }
    fn read_prefix(&self, words: usize) -> Vec<u32> {
        assert!(words <= self.words);
        unsafe {
            let ptr = send!(self.object.id(), "contents", *const u32);
            std::slice::from_raw_parts(ptr, words).to_vec()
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
    kernels: [Object; 105],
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
            let mut kernels = Vec::with_capacity(105);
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
                "qwen_embedding",
                "qwen_project",
                "qwen_rms",
                "qwen_rope",
                "qwen_scores",
                "qwen_attention",
                "qwen_residual",
                "qwen_mlp",
                "qwen_head",
                "projection_axis",
                "projection_claims",
                "projection_mix",
                "projection_round",
                "projection_challenge",
                "projection_bind",
                "projection_begin",
                "pack_qkv_remainders",
                "remainder_operands",
                "head_contract",
                "head_claims",
                "norm_claims",
                "residual_claims",
                "mlp_operands",
                "mlp_round",
                "mlp_bind",
                "mlp_equality",
                "mlp_transition",
                "model_continue",
                "attention_scales",
                "attention_operands",
                "attention_initial",
                "attention_endpoint",
                "score_operands",
                "score_transition",
                "rope_operands",
                "rope_claims",
                "attention_denominator",
                "boolean_copy",
                "boolean_weights",
                "boolean_round",
                "boolean_challenge",
                "boolean_fold",
                "head_norm_rows",
                "head_norm_claims",
                "head_norm_operands",
                "cubic_challenge_parallel",
                "cubic_fold_parallel",
                "head_norm_inverses",
                "qkv_claims",
                "qkv_operands",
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
        self.dispatch_at(k, inputs, params, groups, lanes, &[]);
    }

    fn dispatch_at<const N: usize>(
        &self,
        k: usize,
        inputs: &[&Buffer],
        params: [u32; N],
        groups: usize,
        lanes: usize,
        word_offsets: &[usize],
    ) {
        unsafe {
            for (i, b) in inputs.iter().enumerate() {
                let binding = i + usize::from(i >= 4);
                let offset = 4 * word_offsets.get(i).copied().unwrap_or(0);
                send!(self.encoder,"setBuffer:offset:atIndex:",(),b.object.id()=>Id,offset=>usize,binding=>usize);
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

fn akita_matrices(profile: &RootProfile) -> Vec<Matrix> {
    let polynomials = profile.polynomials;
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
    dimensions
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
        let dimensions = akita_matrices(&profile);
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

impl<'metal> AkitaRoot<'metal> {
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
        let (inner, products) = self.record_commit(&batch, &packed)?;
        batch.finish()?;
        Ok(self.committed(packed, inner, products))
    }

    fn record_commit(
        &self,
        batch: &Batch<'_>,
        packed: &Buffer,
    ) -> Result<(Buffer, [RingProduct; 3])> {
        let p = &self.profile;
        let inner = self.image(
            batch,
            packed,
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
        let outer = self.record_product(batch, outer, 1, p.slices)?;
        let products = self.compress(batch, outer, 2)?;
        Ok((inner, products))
    }

    fn committed(
        &self,
        packed: Buffer,
        inner: Buffer,
        products: [RingProduct; 3],
    ) -> CommittedRoot<'_, 'metal> {
        let payload = payload(&products[2].image);
        CommittedRoot {
            root: self,
            packed,
            inner,
            payload,
            products,
        }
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
        commitment_digest(&self.root.profile, &self.payload)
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
        Ok(FoldSumcheck { rounds, value })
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
            (Some(_), count) => selective_pool(count)?,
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
        let mut public = akita_public(
            session,
            &root.descriptor,
            self.source.digest(),
            &self.point,
            &self.values,
        );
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

struct RangeState {
    point: Vec<VerifyField>,
    image: VerifyField,
    virtual_claim: VerifyField,
    eta: VerifyField,
    rho: VerifyField,
    mix: VerifyField,
}

fn verify_eq(point: &[VerifyField]) -> Vec<VerifyField> {
    let mut weights = vec![VerifyField(1)];
    for &coordinate in point {
        let size = weights.len();
        weights.resize(2 * size, VerifyField(0));
        for index in 0..size {
            let upper = weights[index] * coordinate;
            weights[index + size] = upper;
            weights[index] -= upper;
        }
    }
    weights
}

fn verify_dot(a: &[VerifyField], b: &[VerifyField]) -> VerifyField {
    a.iter()
        .zip(b)
        .fold(VerifyField(0), |sum, (&x, &y)| sum + x * y)
}

#[allow(clippy::too_many_arguments)]
fn reduced_oracle(
    step: &ReducedStep,
    setup: &[VerifyField],
    query: &[VerifyField],
    switch: &[VerifyField],
    coins: &[Vec<(usize, i8)>],
    range: &RangeState,
    target: &[VerifyField],
) -> (VerifyField, VerifyField) {
    let zero = VerifyField(0);
    let one = VerifyField(1);
    let beta = verify_eq(&switch[1 + target.len()..]);
    let powers: Vec<_> = std::iter::successors(Some(one), |&a| Some(a * switch[0]))
        .take(64)
        .collect();
    // Pair the evaluation weights of one witness ring with the projected
    // multiplication by X^j. A wrapped coefficient changes sign.
    let projection = |degree: usize| {
        let local = verify_eq(&target[..degree.ilog2() as usize]);
        (0..degree)
            .map(|j| {
                local.iter().enumerate().fold(zero, |out, (k, &weight)| {
                    let slot = j + k;
                    if slot < degree {
                        out + weight * powers[slot]
                    } else {
                        out - weight * powers[slot - degree]
                    }
                })
            })
            .collect::<Vec<_>>()
    };
    let project = projection(64);
    let local = verify_eq(&target[..6]);
    let high = verify_eq(&target[6..]);
    let opening_lanes = verify_eq(&query[..6]);
    let position_bits = step.positions.ilog2() as usize;
    let positions = verify_eq(&query[6..6 + position_bits]);
    let blocks = verify_eq(&query[6 + position_bits..]);
    let r = verify_eq(&range.point[..6]);
    let virtual_high = verify_eq(&range.point[6..]);
    let same_local = verify_dot(&local, &opening_lanes);
    let virtual_local = verify_dot(&local, &r);
    let scalar = verify_dot(&local, &powers);
    let gadget: Vec<_> =
        std::iter::successors(Some(one), |&a| Some(a * VerifyField(1 << step.basis)))
            .take(step.depth as usize)
            .collect();
    let a = step.rank_a;
    let b = 1 + a;
    let d = b + step.rank_b;
    let opening_row = d + if step.compression.is_some() { 5 } else { 1 };
    let fold_depth = step.fold_depth as usize;
    let depth = step.depth as usize;
    let mut linear = zero;
    let mut weights = high.iter().copied();
    let key =
        |degree: usize, slot: usize, width: usize, rows: &[VerifyField], proj: &[VerifyField]| {
            rows.iter().enumerate().fold(zero, |sum, (row, &weight)| {
                let base = (row * width + slot) * degree;
                sum + weight * verify_dot(&setup[base..base + degree], proj)
            })
        };
    for (slot, &position) in positions.iter().take(step.positions).enumerate() {
        let ring = key(64, slot, step.positions, &beta[1..b], &project);
        let relation =
            range.eta * virtual_high[slot] * virtual_local - ring - beta[0] * position * scalar;
        for &digit in &gadget[..fold_depth] {
            linear += weights.next().unwrap() * digit * relation;
        }
    }
    let coin_values: Vec<_> = coins
        .iter()
        .map(|c| {
            c.iter().fold(zero, |sum, &(pos, value)| {
                let product = project[pos] * VerifyField(value.unsigned_abs() as u128);
                if value < 0 {
                    sum - product
                } else {
                    sum + product
                }
            })
        })
        .collect();
    for (rank, row, row_weights) in [(1, 0, &beta[d..d + 1]), (a, 1, &beta[b..d])] {
        let width = step.blocks * rank * depth;
        for (block, &coin) in coin_values.iter().enumerate() {
            for r in 0..rank {
                let term = if row == 0 {
                    beta[0] * coin + beta[opening_row] * blocks[block] * same_local
                } else {
                    beta[row + r] * coin
                };
                for (power, &digit) in gadget.iter().enumerate() {
                    let slot = (block * rank + r) * depth + power;
                    linear += weights.next().unwrap()
                        * (digit * term + key(64, slot, width, row_weights, &project));
                }
            }
        }
    }
    let body = 64 * (step.positions * fold_depth + step.blocks * depth * (1 + a));
    if step.compression.is_some() {
        let mut offset = body;
        for (layer, degree) in [32usize, 16].into_iter().enumerate() {
            let project = projection(degree);
            let split = degree.ilog2() as usize;
            let high = verify_eq(&target[split..]);
            let low = verify_eq(&target[..split]);
            for side in 0..2 {
                let (source_degree, source_rank, row) = match (layer, side) {
                    (0, 0) => (64, step.rank_b, b),
                    (0, 1) => (64, 1, d),
                    (_, _) => (32, 1, d + 1 + side),
                };
                let image = source_degree * source_rank;
                let output_row = d + 1 + 2 * layer + side;
                let mut binary = one;
                for digit in 0..128 {
                    for j in (0..image).step_by(degree) {
                        let slot = (digit * image + j) / degree;
                        let image_term = verify_dot(&low, &powers[j % source_degree..])
                            * beta[row + j / source_degree]
                            * binary;
                        let projected = key(
                            degree,
                            slot,
                            128 * image / degree,
                            &beta[output_row..output_row + 1],
                            &project,
                        );
                        linear +=
                            high[(offset + slot * degree) / degree] * (projected - image_term);
                    }
                    binary += binary;
                }
                offset += 128 * image;
            }
        }
        assert_eq!(offset, step.next.live);
    } else {
        assert_eq!(body, step.next.live);
    }
    let both = |from: usize, to: usize| {
        let local = verify_dot(&local, &r);
        high[from / 64..to / 64]
            .iter()
            .zip(&virtual_high[from / 64..to / 64])
            .fold(zero, |s, (&a, &b)| s + a * b)
            * local
    };
    let quadratic = range.mix * both(0, 1 << target.len()) + range.rho * both(body, step.next.live);
    (linear, quadratic)
}

struct LiftPlan {
    a: Matrix,
    b: Matrix,
    d: Matrix,
    slices: usize,
    polys: usize,
    retained: usize,
    basis: u32,
    depth: usize,
    fold_depth: usize,
    chunk_ends: [u32; 9],
    alignment: usize,
}

#[allow(clippy::too_many_arguments)]
fn lifted_oracle(
    p: &LiftPlan,
    setup: &[VerifyField],
    query: &[VerifyField],
    switch: &[VerifyField],
    coins: &[Vec<(usize, i8)>],
    gamma: &[VerifyField],
    range: &RangeState,
    target: &[VerifyField],
) -> (VerifyField, VerifyField) {
    let zero = VerifyField(0);
    let one = VerifyField(1);
    let alpha: Vec<_> = std::iter::successors(Some(one), |&a| Some(a * switch[0]))
        .take(2 * p.a.degree + 1)
        .collect();
    let gadget: Vec<_> = std::iter::successors(Some(one), |&a| Some(a * VerifyField(1 << p.basis)))
        .take(p.depth)
        .collect();
    let beta = verify_eq(&switch[1 + target.len()..]);
    let target_low = verify_eq(&target[..4]);
    let target_high = verify_eq(&target[4..]);
    let range_low = verify_eq(&range.point[..4]);
    let range_high = verify_eq(&range.point[4..]);
    let codegree = p.a.degree.ilog2() as usize;
    let pos_bits = p.a.columns.ilog2() as usize;
    let pos = verify_eq(&query[codegree..codegree + pos_bits]);
    let blocks = verify_eq(&query[codegree + pos_bits..]);
    let embedding = p.a.degree / p.retained;
    let lower_bits = embedding.ilog2() as usize;
    let pack = verify_eq(&query[..lower_bits]);
    let open = verify_eq(&query[lower_bits..codegree]);
    let block_count = p.chunk_ends[8] as usize;
    let slice_blocks = block_count / p.slices;
    let b_row = 1 + p.a.rows;
    let d_row = b_row + p.slices;
    let f_row = d_row + p.d.rows;
    let j_row = f_row + 3;
    let mut linear = zero;
    let mut binary = zero;
    let mut offset = 0;
    let pair = |offset: usize, n: usize, value: &dyn Fn(usize) -> VerifyField| {
        let mut result = zero;
        for j in (0..n).step_by(16) {
            let local = (0..16).fold(zero, |sum, k| sum + target_low[k] * value(j + k));
            result += target_high[(offset + j) / 16] * local;
        }
        result
    };
    let mut key_values = std::collections::HashMap::new();
    let mut key = |degree: usize, slot: usize| {
        *key_values
            .entry((degree, slot))
            .or_insert_with(|| verify_dot(&setup[degree * slot..degree * (slot + 1)], &alpha))
    };
    for owned in p.chunk_ends.windows(2) {
        for (position, &pw) in pos.iter().take(p.a.columns).enumerate() {
            let ax = (0..p.a.rows).fold(zero, |sum, row| {
                sum + beta[1 + row] * key(p.a.degree, row * p.a.columns + position)
            });
            for &digit in &gadget[..p.fold_depth] {
                linear -= digit
                    * pair(offset, p.a.degree, &|k| {
                        ax * alpha[k] + pw * beta[0] * pack[k % embedding] * alpha[k / embedding]
                    });
                offset += p.a.degree;
            }
        }
        for is_t in [false, true] {
            let (rank, source_degree, role, per_slice) = if is_t {
                (p.a.rows, p.a.degree, p.b.degree, slice_blocks)
            } else {
                (1, p.retained, p.d.degree, block_count)
            };
            for (poly, &weight) in gamma.iter().take(p.polys).enumerate() {
                for block in owned[0] as usize..owned[1] as usize {
                    let c = coins[poly * block_count + block].iter().fold(
                        zero,
                        |sum, &(where_, coeff)| {
                            let v = alpha[where_ * if is_t { embedding } else { 1 }]
                                * VerifyField(coeff.unsigned_abs() as u128);
                            if coeff < 0 {
                                sum - v
                            } else {
                                sum + v
                            }
                        },
                    );
                    let source = (poly * per_slice + block % per_slice)
                        * rank
                        * (source_degree / role)
                        * p.depth;
                    for row in 0..rank {
                        for piece in 0..source_degree / role {
                            for (index, &digit) in gadget.iter().enumerate() {
                                let slot = source
                                    + (row * (source_degree / role) + piece) * p.depth
                                    + index;
                                let key = if is_t {
                                    beta[b_row + block / slice_blocks] * key(role, slot)
                                } else {
                                    (0..p.d.rows).fold(zero, |sum, row| {
                                        sum + beta[d_row + row]
                                            * key(role, row * p.d.columns + slot)
                                    })
                                };
                                let fold = c * beta[if is_t { 1 + row } else { 0 }] * digit;
                                let open_weight = if is_t {
                                    zero
                                } else {
                                    beta[j_row + 1] * weight * blocks[block] * digit
                                };
                                linear += pair(offset, role, &|k| {
                                    let j = piece * role + k;
                                    key * alpha[k]
                                        + fold * alpha[j]
                                        + open_weight * if is_t { zero } else { open[j] }
                                });
                                offset += role;
                            }
                        }
                    }
                }
            }
        }
        offset = offset.next_multiple_of(p.alignment);
    }
    for row in 0..=j_row {
        let degree = match row {
            0 => p.retained,
            r if r < b_row => p.a.degree,
            r if r < d_row => p.b.degree,
            r if r < f_row => p.d.degree,
            r if r <= f_row + 1 => 32,
            _ => 16,
        };
        if row == f_row || row == f_row + 2 {
            let first = row == f_row;
            if first {
                offset = offset.next_multiple_of(p.retained.min(p.b.degree).min(p.d.degree));
            }
            for side in 0..2 {
                let (source_degree, source_rows, source_row) = match (first, side) {
                    (true, 0) => (p.b.degree, p.slices, b_row),
                    (true, 1) => (p.d.degree, p.d.rows, d_row),
                    (_, _) => (32, 1, f_row + side),
                };
                let image = source_degree * source_rows;
                let mut binary_power = one;
                for bit in 0..128 {
                    for j in (0..image).step_by(degree) {
                        let projected = beta[row + side] * key(degree, (bit * image + j) / degree);
                        linear += pair(offset, degree, &|k| {
                            let prev = j + k;
                            projected * alpha[k]
                                - beta[source_row + prev / source_degree]
                                    * binary_power
                                    * alpha[prev % source_degree]
                        });
                        offset += degree;
                    }
                    binary_power += binary_power;
                }
                for i in offset / 16 - 128 * image / 16..offset / 16 {
                    binary += target_high[i] * range_high[i];
                }
            }
        }
        for &digit in &gadget {
            linear -=
                beta[row] * digit * (one + alpha[degree]) * pair(offset, degree, &|i| alpha[i]);
            offset += degree;
        }
    }
    let high = verify_dot(&target_high, &range_high);
    let low = verify_dot(&target_low, &range_low);
    (linear, low * (range.mix * high + range.rho * binary))
}

#[cfg(test)]
#[path = "../tests/root_fold.rs"]
mod root_fold;
#[derive(Clone, Copy, Default, Eq, PartialEq, Debug)]
struct VerifyField(u128);

impl std::ops::Add for VerifyField {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self(add(self.0, rhs.0))
    }
}
impl std::ops::Sub for VerifyField {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self(sub(self.0, rhs.0))
    }
}
impl std::ops::Mul for VerifyField {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let (a, b) = (self.0, rhs.0);
        let (a0, a1, b0, b1) = (a as u64 as u128, a >> 64, b as u64 as u128, b >> 64);
        let ll = a0 * b0;
        let lh = a0 * b1;
        let hl = a1 * b0;
        let mid = (ll >> 64) + lh as u64 as u128 + hl as u64 as u128;
        let lo = (mid << 64) | ll as u64 as u128;
        let hi = a1 * b1 + (lh >> 64) + (hl >> 64) + (mid >> 64);
        const C: u128 = u128::MAX - MODULUS + 1;
        let top = (hi >> 64) * C;
        let (low, carry) = (top << 64).overflowing_add((hi as u64 as u128) * C);
        let (low, carry2) = low.overflowing_add(lo);
        let excess = (top >> 64) + u128::from(carry) + u128::from(carry2);
        let (low, carry) = low.overflowing_add(excess * C);
        let v = if carry { low + C } else { low };
        Self(if v >= MODULUS { v - MODULUS } else { v })
    }
}
impl std::ops::AddAssign for VerifyField {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}
impl std::ops::SubAssign for VerifyField {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}
impl std::ops::MulAssign for VerifyField {
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

struct AkitaReader<'a> {
    proof: &'a [u8],
    lanes: [u64; 25],
    absorb: usize,
    squeeze: usize,
}

fn invalid_opening() -> Error {
    error("invalid Akita opening proof")
}

impl<'a> AkitaReader<'a> {
    fn new(proof: &'a [u8]) -> Self {
        Self {
            proof,
            lanes: [0; 25],
            absorb: 0,
            squeeze: 17,
        }
    }

    fn input<const N: usize>(&mut self) -> Result<[u8; N]> {
        let (head, tail) = self.proof.split_first_chunk().ok_or_else(invalid_opening)?;
        self.proof = tail;
        Ok(*head)
    }

    fn put(&mut self, word: u64) {
        if self.absorb == 17 {
            keccak(&mut self.lanes);
            self.absorb = 0;
        }
        self.lanes[self.absorb] = word;
        self.absorb += 1;
        self.squeeze = 17;
    }

    fn take(&mut self) -> u64 {
        self.absorb = 0;
        if self.squeeze == 17 {
            keccak(&mut self.lanes);
            self.squeeze = 0;
        }
        let word = self.lanes[self.squeeze];
        self.squeeze += 1;
        word
    }

    fn bytes(&mut self, bytes: &[u8]) {
        let (words, remainder) = bytes.as_chunks::<8>();
        for &word in words {
            self.put(u64::from_le_bytes(word));
        }
        if !remainder.is_empty() {
            let mut tail = [0; 8];
            tail[..remainder.len()].copy_from_slice(remainder);
            self.put(u64::from_le_bytes(tail));
        }
    }

    fn value(&mut self) -> Result<VerifyField> {
        let raw = self.input::<16>()?;
        let field = u128::from_le_bytes(raw);
        if field >= MODULUS {
            return Err(invalid_opening());
        }
        self.bytes(&raw);
        Ok(VerifyField(field))
    }

    fn values(&mut self, count: usize) -> Result<Vec<VerifyField>> {
        (0..count).map(|_| self.value()).collect()
    }

    fn challenges(&mut self, count: usize) -> Result<Vec<VerifyField>> {
        let mut out = Vec::with_capacity(count);
        for _ in 0..=count {
            let field = self.take() as u128 | ((self.take() as u128) << 64);
            if field < MODULUS && out.len() < count {
                out.push(VerifyField(field));
            }
        }
        if out.len() != count {
            return Err(invalid_opening());
        }
        Ok(out)
    }

    fn nonce(&mut self) -> Result<u32> {
        let mut nonce = 0u32;
        for shift in (0..=28).step_by(7) {
            let [byte] = self.input()?;
            if shift == 28 && byte > 15 {
                return Err(invalid_opening());
            }
            nonce |= ((byte & 127) as u32) << shift;
            if byte < 128 {
                if byte == 0 && shift != 0 {
                    return Err(invalid_opening());
                }
                self.put(nonce.into());
                return Ok(nonce);
            }
        }
        Err(invalid_opening())
    }

    fn grind(&mut self, bits: u32) -> Result<()> {
        if bits != 0 {
            self.nonce()?;
            if self.take() & ((1u64 << bits) - 1) != 0 {
                return Err(invalid_opening());
            }
        }
        Ok(())
    }

    fn sampled(&mut self, count: usize, bits: u32) -> Result<Vec<VerifyField>> {
        self.grind(bits)?;
        self.challenges(count)
    }

    fn digest(&mut self) -> Result<[u8; 32]> {
        let digest = self.input()?;
        self.bytes(&digest);
        Ok(digest)
    }

    fn sumcheck(
        &mut self,
        mut claim: VerifyField,
        width: usize,
        degree: usize,
        anchor: Option<&[VerifyField]>,
    ) -> Result<(Vec<VerifyField>, VerifyField)> {
        let mut point = Vec::with_capacity(width);
        for index in 0..width {
            let coeff = self.values(degree)?;
            let r = self.sampled(1, degree.ilog2() + 1)?[0];
            let (constant, linear, higher) = if let Some(anchor) = anchor {
                let sum = coeff.iter().fold(VerifyField(0), |sum, &v| sum + v);
                (claim - anchor[index] * sum, coeff[0], &coeff[1..])
            } else {
                let sum = coeff[1..].iter().fold(VerifyField(0), |sum, &v| sum + v);
                (coeff[0], claim - coeff[0] - coeff[0] - sum, &coeff[1..])
            };
            claim = constant + r * (linear + r * verify_poly(higher, r));
            point.push(r);
        }
        Ok((point, claim))
    }
}

fn verify_poly(coeff: &[VerifyField], point: VerifyField) -> VerifyField {
    coeff
        .iter()
        .rev()
        .fold(VerifyField(0), |v, &c| v * point + c)
}

type SparseCoins = Vec<Vec<(usize, i8)>>;

fn selective_pool(blocks: usize) -> Result<usize> {
    match blocks {
        4 => Ok(297),
        6 => Ok(327),
        9 => Ok(373),
        16 => Ok(478),
        _ => Err(invalid_opening()),
    }
}

fn verify_coins(
    reader: &mut AkitaReader<'_>,
    degree: usize,
    ones: usize,
    twos: usize,
    rank_bits: usize,
    blocks: usize,
    selective: bool,
) -> Result<SparseCoins> {
    let candidates = if selective {
        selective_pool(blocks)?
    } else {
        blocks
    };
    let bits = ones + twos + rank_bits;
    let words: Vec<_> = (0..(candidates * bits).div_ceil(64))
        .map(|_| reader.take())
        .collect();
    let read_bits = |start: usize, len: usize| {
        (0..len).fold(0u128, |v, bit| {
            let offset = start + bit;
            v | (u128::from(words[offset / 64] >> (offset % 64) & 1) << bit)
        })
    };
    let mut table = vec![vec![0u128; degree + 1]; ones + 1];
    table[0].fill(1);
    for k in 1..=ones {
        for n in 1..=degree {
            table[k][n] = table[k][n - 1].saturating_add(table[k - 1][n - 1]);
        }
    }
    let unrank = |mut rank: u128, terms: usize, mut limit: usize| {
        let mut positions = vec![0; terms];
        for k in (1..=terms).rev() {
            let position = table[k][..limit].partition_point(|&x| x <= rank) - 1;
            positions[k - 1] = position;
            rank -= table[k][position];
            limit = position;
        }
        positions
    };
    let mut out = Vec::with_capacity(blocks);
    for candidate in 0..candidates {
        let start = bits * candidate;
        let mut signs = read_bits(start, ones + twos);
        let rank = read_bits(start + ones + twos, rank_bits);
        let space = table[ones][degree];
        let upper = rank / space;
        if upper >= table[twos][degree - ones] {
            continue;
        }
        let primary = unrank(rank % space, ones, degree);
        let secondary = unrank(upper, twos, degree - ones);
        let mut available = (0..degree).filter(|p| primary.binary_search(p).is_err());
        let mut previous = 0;
        let complement: Vec<_> = secondary
            .into_iter()
            .map(|i| {
                let position = available
                    .nth(i - previous)
                    .expect("validated complement rank");
                previous = i + 1;
                position
            })
            .collect();
        let coins: Vec<_> = primary
            .into_iter()
            .chain(complement)
            .enumerate()
            .map(|(i, position)| {
                let magnitude = if i < ones { 1 } else { 2 };
                let coeff = if signs & 1 == 0 {
                    magnitude
                } else {
                    -magnitude
                };
                signs >>= 1;
                (position, coeff)
            })
            .collect();
        if !selective || bounded_operator(&coins) {
            out.push(coins);
            if out.len() == blocks {
                return Ok(out);
            }
        }
    }
    Err(invalid_opening())
}

fn bounded_operator(coins: &[(usize, i8)]) -> bool {
    // cos(pi*k/64), rounded to the nearest integer at scale 2^48.
    const COS: [i128; 33] = [
        281474976710656,
        281135927774060,
        280119597762857,
        278428435105065,
        276066513959654,
        273039524401543,
        269354758713711,
        265021093819447,
        260048969897066,
        254450365228604,
        248238767343086,
        241429140523890,
        234037889758477,
        226082821217338,
        217583099357370,
        208559200753021,
        199032864766430,
        189027041175397,
        178565834885359,
        167674447858562,
        156379118400326,
        144707057948671,
        132686385519577,
        120346059965811,
        107715810212518,
        94826063637631,
        81707872769660,
        68392840479422,
        54913043845964,
        41300956880066,
        27589372291508,
        13811322488556,
        0,
    ];
    let cos = |index: usize| {
        let r = index & 127;
        let k = r.min(128 - r);
        if k <= 32 {
            COS[k]
        } else {
            -COS[64 - k]
        }
    };
    (0..32).all(|k| {
        let (re, im) = coins.iter().fold((0, 0), |(re, im), &(position, coeff)| {
            let angle = (2 * k + 1) * position % 128;
            (
                re + i128::from(coeff) * cos(angle),
                im + i128::from(coeff) * cos(160 - angle),
            )
        });
        // Each coordinate has at most one unit of rounding error per unit
        // of coefficient mass. This shell has exact L1 mass 31 + 2*11.
        (re.abs() + 53).pow(2) + (im.abs() + 53).pow(2) <= 324i128 << 96
    })
}

fn verify_range(
    reader: &mut AkitaReader<'_>,
    switch: &[VerifyField],
    width: usize,
    ring: usize,
    basis: u32,
    compressed: bool,
    cap: Option<u64>,
) -> Result<RangeState> {
    let mut point = switch[1..1 + width].to_vec();
    point.rotate_right(ring);
    let zero = VerifyField(0);
    let one = VerifyField(1);
    let mut claim = zero;
    let mut weights = vec![one];
    let stages: &[(usize, usize)] = match basis {
        6 => &[(2, 2), (4, 8)],
        5 => &[(4, 4)],
        _ => &[],
    };
    for &(degree, children) in stages {
        let (next, actual) = reader.sumcheck(claim, width, degree, Some(&point))?;
        let leaf = reader.values(children)?;
        let expected = weights
            .iter()
            .zip(leaf.chunks_exact(degree))
            .fold(zero, |sum, (&w, values)| {
                sum + w * values.iter().copied().fold(one, |p, x| p * x)
            });
        if expected != actual {
            return Err(invalid_opening());
        }
        let mix = reader.sampled(1, children.ilog2())?[0];
        weights = std::iter::successors(Some(one), |&x| Some(x * mix))
            .take(children)
            .collect();
        claim = verify_dot(&weights, &leaf);
        point = next;
    }
    let leaf = |image: VerifyField| {
        weights.iter().enumerate().fold(zero, |sum, (index, &w)| {
            let product = (4 * index..4 * index + 4).fold(one, |acc, k| {
                acc * (image - VerifyField((k * (k + 1)) as u128))
            });
            sum + w * product
        })
    };
    let (point, image, eta, virtual_claim) = if let Some(cap) = cap {
        let sum = reader.value()?;
        if sum.0 > cap as u128 {
            return Err(invalid_opening());
        }
        let merge = reader.sampled(1, 1)?[0];
        let (next, actual) = reader.sumcheck(claim + merge * sum, width, 5, None)?;
        let response = reader.value()?;
        let image = reader.value()?;
        let eq = point
            .iter()
            .zip(&next)
            .fold(one, |acc, (&a, &r)| acc * ((one - a) * (one - r) + a * r));
        if actual != eq * leaf(image) + merge * response * response {
            return Err(invalid_opening());
        }
        let eta = reader.sampled(1, 1)?[0];
        (next, image, eta, eta * response)
    } else {
        let (next, actual) = reader.sumcheck(claim, width, 4, Some(&point))?;
        let image = reader.value()?;
        if actual != leaf(image) {
            return Err(invalid_opening());
        }
        (next, image, zero, zero)
    };
    let rho = if compressed {
        reader.sampled(1, 1)?[0]
    } else {
        zero
    };
    let mix = reader.sampled(1, 1)?[0];
    Ok(RangeState {
        point,
        image,
        virtual_claim,
        eta,
        rho,
        mix,
    })
}

fn verify_field_digest(fields: &[VerifyField]) -> [u8; 32] {
    let mut bytes = b"akita-pcs/field-digest/v8".to_vec();
    bytes.resize(32, 0);
    bytes.extend(fields.iter().flat_map(|x| x.0.to_le_bytes()));
    sha3_digest(&bytes)
}

fn sha3_digest(bytes: &[u8]) -> [u8; 32] {
    let lanes = sponge(bytes, 6);
    std::array::from_fn(|i| (lanes[i / 8] >> (8 * (i % 8))) as u8)
}

fn terminal_decode(bytes: &[u8]) -> Result<Vec<i64>> {
    let mut index = 0;
    let mut get = || {
        let bit = bytes
            .get(index / 8)
            .map(|value| (value >> (index % 8)) & 1)
            .ok_or_else(invalid_opening)?;
        index += 1;
        Ok::<_, Error>(bit)
    };
    let mut norm = 0u64;
    let values = (0..16_384)
        .map(|_| {
            let mut upper = 0i64;
            while get()? != 0 {
                upper += 1;
                if upper > 255 {
                    return Err(invalid_opening());
                }
            }
            let mut low = 0;
            for shift in 0..8 {
                low |= i64::from(get()?) << shift;
            }
            let value = (upper << 8) | low;
            let signed = (value >> 1) ^ -(value & 1);
            norm += signed.unsigned_abs().pow(2);
            if norm > 1_668_080_247 {
                return Err(invalid_opening());
            }
            Ok(signed)
        })
        .collect::<Result<Vec<_>>>()?;
    if index.div_ceil(8) != bytes.len()
        || (index..bytes.len() * 8).any(|i| bytes[i / 8] >> (i % 8) & 1 != 0)
    {
        return Err(invalid_opening());
    }
    Ok(values)
}

fn verify_terminal(
    reader: &mut AkitaReader<'_>,
    point: &[VerifyField],
    opening: VerifyField,
    t: &[VerifyField],
    t_digest: [u8; 32],
    key: &[VerifyField],
) -> Result<()> {
    let zero = VerifyField(0);
    let one = VerifyField(1);
    let signed = |v: i64| {
        if v < 0 {
            zero - VerifyField(v.unsigned_abs() as u128)
        } else {
            VerifyField(v as u128)
        }
    };
    absorb_opening(reader, point, opening);
    let e = reader.values(320)?;
    let e_digest = reader.digest()?;
    if reader.nonce()? >= 4096 {
        return Err(invalid_opening());
    }
    reader.grind(3)?;
    let challenges = verify_coins(reader, 64, 31, 11, 89, 6, true)?;
    let len = u32::from_le_bytes(reader.input()?) as usize;
    if len > 24_576 {
        return Err(invalid_opening());
    }
    let (body, tail) = reader
        .proof
        .split_at_checked(len)
        .ok_or_else(invalid_opening)?;
    if !tail.is_empty() {
        return Err(invalid_opening());
    }
    let z: Vec<_> = terminal_decode(body)?.into_iter().map(signed).collect();
    let eq = |coordinates: &[VerifyField], index: usize| {
        coordinates.iter().enumerate().fold(one, |v, (bit, &x)| {
            v * if index >> bit & 1 == 1 { x } else { one - x }
        })
    };
    let mut residual = [[zero; 64]; 5];
    // A*z, reusing each response coefficient for all four public matrix rows.
    for (column, coeffs) in z.as_chunks::<64>().0.iter().enumerate() {
        let q = eq(&point[6..14], column);
        for (coefficient, &v) in coeffs.iter().enumerate() {
            residual[0][coefficient] += q * v;
            for row in 0..4 {
                let key = &key[(row * 256 + column) * 64..][..64];
                for (j, &a) in key.iter().enumerate() {
                    let k = j + coefficient;
                    if k < 64 {
                        residual[1 + row][k] += a * v;
                    } else {
                        residual[1 + row][k - 64] -= a * v;
                    }
                }
            }
        }
    }
    for (block, coin) in challenges.iter().take(5).enumerate() {
        for (row, column) in residual.iter_mut().enumerate() {
            let input = if row == 0 {
                &e[64 * block..][..64]
            } else {
                &t[64 * (4 * block + row - 1)..][..64]
            };
            for &(shift, coefficient) in coin {
                let c = signed(coefficient.into());
                for (i, &v) in input.iter().enumerate() {
                    let k = shift + i;
                    if k < 64 {
                        column[k] -= c * v;
                    } else {
                        column[k - 64] += c * v;
                    }
                }
            }
        }
    }
    // Invert multiplication by the last sparse challenge using one independent
    // negacyclic linear system for both the opening and all four A images.
    let mut system = [[zero; 69]; 64];
    let coin = &challenges[5];
    for &(shift, coefficient) in coin {
        for (col, value) in (0..64).map(|col| (col, col + shift)) {
            system[value % 64][col] = signed(if value < 64 {
                coefficient.into()
            } else {
                -i64::from(coefficient)
            });
        }
    }
    for (i, row) in system.iter_mut().enumerate() {
        for (j, rhs) in residual.iter().enumerate() {
            row[64 + j] = rhs[i];
        }
    }
    for i in 0..64 {
        let pivot = (i..64)
            .find(|&j| system[j][i] != zero)
            .ok_or_else(invalid_opening)?;
        system.swap(i, pivot);
        let mut inv = one;
        for bit in (0..128).rev() {
            inv *= inv;
            if (MODULUS - 2) >> bit & 1 == 1 {
                inv *= system[i][i];
            }
        }
        for x in &mut system[i][i..] {
            *x *= inv;
        }
        let normalized = system[i];
        for (j, row) in system.iter_mut().enumerate() {
            if i == j {
                continue;
            }
            let scale = row[i];
            for (x, &p) in row[i..].iter_mut().zip(&normalized[i..]) {
                *x -= scale * p;
            }
        }
    }
    let last_e: Vec<_> = system.iter().map(|row| row[64]).collect();
    let last_t: Vec<_> = (65..69)
        .flat_map(|j| system.iter().map(move |row| row[j]))
        .collect();
    if verify_field_digest(&last_e) != e_digest || verify_field_digest(&last_t) != t_digest {
        return Err(invalid_opening());
    }
    let evaluation = e
        .as_chunks::<64>()
        .0
        .iter()
        .map(|v| v.as_slice())
        .chain([last_e.as_slice()])
        .enumerate()
        .fold(zero, |sum, (block, values)| {
            let dot = values
                .iter()
                .enumerate()
                .fold(zero, |acc, (i, &v)| acc + v * eq(&point[..6], i));
            sum + dot * eq(&point[14..], block)
        });
    if evaluation != opening {
        return Err(invalid_opening());
    }
    Ok(())
}

fn absorb_opening(reader: &mut AkitaReader<'_>, point: &[VerifyField], value: VerifyField) {
    for field in point.iter().chain([&value]) {
        reader.bytes(&field.0.to_le_bytes());
    }
}

fn verify_switch(
    reader: &mut AkitaReader<'_>,
    degree: usize,
    width: usize,
    rows: usize,
) -> Result<Vec<VerifyField>> {
    let row_bits = rows.next_power_of_two().ilog2() as usize;
    let mut switch = reader.sampled(1, degree.ilog2() + 1)?;
    switch.extend(reader.sampled(width, width.ilog2() + 1)?);
    switch.extend(reader.sampled(row_bits, row_bits.ilog2() + 1)?);
    Ok(switch)
}

fn verify_stage2(
    reader: &mut AkitaReader<'_>,
    joint: VerifyField,
    width: usize,
    oracle: impl FnOnce(&[VerifyField]) -> (VerifyField, VerifyField),
) -> Result<(Vec<VerifyField>, VerifyField)> {
    let (point, actual) = reader.sumcheck(joint, width, 3, None)?;
    let value = reader.value()?;
    let (linear, quadratic) = oracle(&point);
    if actual != value * linear + value * (value + VerifyField(1)) * quadratic {
        return Err(invalid_opening());
    }
    Ok((point, value))
}

fn verify_joint(
    switch: &[VerifyField],
    rows: usize,
    raw_ranks: Option<(usize, usize)>,
    commitment: &[VerifyField],
    h: &[VerifyField],
    opening: VerifyField,
    range: &RangeState,
) -> VerifyField {
    let beta = verify_eq(&switch[1 + range.point.len()..]);
    let alpha = switch[0];
    let bound = if let Some((rank_a, rank_b)) = raw_ranks {
        let b = commitment
            .as_chunks::<64>()
            .0
            .iter()
            .enumerate()
            .fold(VerifyField(0), |sum, (i, row)| {
                sum + beta[1 + rank_a + i] * verify_poly(row, alpha)
            });
        b + beta[1 + rank_a + rank_b] * verify_poly(h, alpha)
    } else {
        beta[rows - 3] * verify_poly(commitment, alpha) + beta[rows - 2] * verify_poly(h, alpha)
    };
    bound + beta[rows - 1] * opening + range.mix * range.image + range.virtual_claim
}

/// Public inputs to one catalog-admitted Akita batch opening, ordered as in the commitment.
pub struct AkitaOpening<'a> {
    pub session: &'a [u8],
    pub commitment: &'a [u8; 256],
    pub point: &'a [u128],
    pub values: &'a [u128],
}

/// CPU verifier for a single public Akita setup and admitted commitment shape.
pub struct AkitaVerifier {
    profile: RootProfile,
    descriptor: Vec<u8>,
    setup: Vec<VerifyField>,
}

impl AkitaVerifier {
    pub fn new(variables: usize, columns: usize, seed: [u8; 32]) -> Result<Self> {
        let profile = RootProfile::catalog(variables, columns)?;
        let fields = akita_matrices(&profile)
            .into_iter()
            .map(|m| m.len())
            .max()
            .unwrap();
        let setup = public_setup(seed, fields)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| VerifyField(scalar_from_words(x)))
            .collect();
        Ok(Self {
            profile,
            setup,
            descriptor: akita_instance_descriptor(variables, columns, seed)?,
        })
    }

    /// Verify every stage of the opening, including the terminal response.
    pub fn verify(&self, statement: AkitaOpening<'_>, proof: &[u8]) -> Result<()> {
        let AkitaOpening {
            session,
            commitment,
            point,
            values,
        } = statement;
        let p = &self.profile;
        let cols = p.polynomials;
        let setup = self.setup.as_slice();
        if session.len() > 1 << 20
            || point.len() != p.values.ilog2() as usize
            || values.len() != cols
            || point.iter().chain(values).any(|&x| x >= MODULUS)
            || commitment
                .as_chunks::<16>()
                .0
                .iter()
                .any(|&f| u128::from_le_bytes(f) >= MODULUS)
        {
            return Err(invalid_opening());
        }
        let root_point: Vec<_> = point.iter().copied().map(VerifyField).collect();
        let root_values: Vec<_> = values.iter().copied().map(VerifyField).collect();
        let root_commitment: Vec<_> = commitment
            .as_chunks::<16>()
            .0
            .iter()
            .map(|&v| VerifyField(u128::from_le_bytes(v)))
            .collect();
        let mut reader = AkitaReader::new(proof);
        reader.bytes(&akita_public(
            session,
            &self.descriptor,
            commitment_digest(p, commitment),
            point,
            values,
        ));
        let h = reader.values(16)?;
        let gamma = reader.sampled(cols, cols.ilog2() + 1)?;
        if reader.nonce()? >= 4096 {
            return Err(invalid_opening());
        }
        let (terms, depth, rank_bits, work) = if p.inner.degree == 512 {
            (19, 2, 113, 0)
        } else {
            (31, 3, 98, 6)
        };
        reader.grind(work)?;
        let coins = verify_coins(
            &mut reader,
            p.inner.degree,
            terms,
            0,
            rank_bits,
            p.blocks * cols,
            false,
        )?;
        let first = p.successor();
        let payload = reader.values(16)?;
        let width = first.live.next_power_of_two().ilog2() as usize;
        let rows = p.inner.rows + p.slices + 7;
        let switch = verify_switch(&mut reader, p.inner.degree, width, rows)?;
        let range = verify_range(&mut reader, &switch, width, 7, 3, true, None)?;
        let joint = verify_joint(
            &switch,
            rows,
            None,
            &root_commitment,
            &h,
            verify_dot(&gamma, &root_values),
            &range,
        );
        let lift = LiftPlan {
            a: p.inner,
            b: p.outer,
            d: Matrix {
                rows: 1,
                columns: cols * p.blocks * p.inner.degree / 128 * 43,
                degree: 128,
            },
            slices: p.slices,
            polys: cols,
            retained: p.inner.degree,
            basis: 3,
            depth: 43,
            fold_depth: depth,
            chunk_ends: std::array::from_fn(|i| (i * p.blocks / 8) as u32),
            alignment: 32768,
        };
        let (query, claim) = verify_stage2(&mut reader, joint, width, |target| {
            lifted_oracle(
                &lift,
                setup,
                &root_point,
                &switch,
                &coins,
                &gamma,
                &range,
                target,
            )
        })?;
        absorb_opening(&mut reader, &query, claim);
        let h = reader.values(16)?;
        if reader.nonce()? >= 4096 {
            return Err(invalid_opening());
        }
        reader.grind(first.blocks.next_power_of_two().ilog2())?;
        let coins = verify_coins(&mut reader, 64, 31, 10, 87, first.blocks, false)?;
        let mut incoming = reader.values(16)?;
        let initial = p.reduced();
        let width = initial.live.next_power_of_two().ilog2() as usize;
        let rows = first.inner.rows + first.slices + first.opening.rows + 6;
        let switch = verify_switch(&mut reader, first.inner.degree, width, rows)?;
        let range = verify_range(&mut reader, &switch, width, 6, first.log_basis, true, None)?;
        let joint = verify_joint(&switch, rows, None, &payload, &h, claim, &range);
        let lift = LiftPlan {
            a: first.inner,
            b: first.outer,
            d: first.opening,
            slices: first.slices,
            polys: 1,
            retained: 64,
            basis: first.log_basis,
            depth: first.depth as usize,
            fold_depth: first.response_depth as usize,
            chunk_ends: first.chunks,
            alignment: 65536,
        };
        let (mut query, mut claim) = verify_stage2(&mut reader, joint, width, |target| {
            lifted_oracle(
                &lift,
                setup,
                &query,
                &switch,
                &coins,
                &[VerifyField(1)],
                &range,
                target,
            )
        })?;

        let steps = [initial]
            .into_iter()
            .chain(ReducedStep::suffix(cols))
            .chain([ReducedStep::final_nonterminal(cols)]);
        let mut steps = steps.peekable();
        while let Some(step) = steps.next() {
            let compressed = step.compression.is_some();
            absorb_opening(&mut reader, &query, claim);
            let h = reader.values(if compressed { 16 } else { 64 })?;
            if reader.nonce()? >= 4096 {
                return Err(invalid_opening());
            }
            reader.grind(step.blocks.next_power_of_two().ilog2())?;
            let selective = step.norm_cap.is_some();
            let coins = verify_coins(
                &mut reader,
                64,
                31,
                if selective { 11 } else { 10 },
                if selective { 89 } else { 87 },
                step.blocks,
                selective,
            )?;
            let terminal = step.next.outer_key.is_none();
            let outgoing = reader.values(if terminal {
                1280
            } else if step.next.compression.is_some() {
                16
            } else {
                64 * steps.peek().ok_or_else(invalid_opening)?.rank_b
            })?;
            let digest = if terminal {
                Some(reader.digest()?)
            } else {
                None
            };
            let width = step.next.live.next_power_of_two().ilog2() as usize;
            let rows = step.opening_rows();
            let switch = verify_switch(&mut reader, 64, width, rows)?;
            let range = verify_range(
                &mut reader,
                &switch,
                width,
                6,
                step.basis,
                compressed,
                step.norm_cap,
            )?;
            let joint = verify_joint(
                &switch,
                rows,
                (!compressed).then_some((step.rank_a, step.rank_b)),
                &incoming,
                &h,
                claim,
                &range,
            );
            (query, claim) = verify_stage2(&mut reader, joint, width, |target| {
                reduced_oracle(&step, setup, &query, &switch, &coins, &range, target)
            })?;
            if let Some(digest) = digest {
                return verify_terminal(&mut reader, &query, claim, &outgoing, digest, setup);
            }
            incoming = outgoing;
        }
        Err(invalid_opening())
    }
}

fn akita_public(
    session: &[u8],
    descriptor: &[u8],
    digest: [u8; 32],
    point: &[u128],
    values: &[u128],
) -> Vec<u8> {
    const SESSION_ID: [u8; 32] = [
        252, 53, 11, 200, 45, 234, 72, 91, 58, 24, 179, 26, 120, 69, 232, 160, 45, 134, 49, 237,
        138, 221, 1, 52, 30, 69, 136, 30, 170, 195, 117, 126,
    ];
    let mut public = SESSION_ID.to_vec();
    framed(session, &mut public);
    let mut version = [0u8; 32];
    let tag = b"akita-pcs/transcript/v8/sha3";
    version[..tag.len()].copy_from_slice(tag);
    public.extend(version);
    framed(descriptor, &mut public);
    public.extend(digest);
    for &v in point.iter().chain(values) {
        public.extend(v.to_le_bytes());
    }
    public
}

fn commitment_digest(profile: &RootProfile, payload: &[u8; 256]) -> [u8; 32] {
    let mut message = b"akita-pcs/commitment-digest/v8".to_vec();
    message.resize(32, 0);
    message.extend(profile.encode_commitment(payload));
    sha3_digest(&message)
}

const QWEN_WIDTH: usize = 1024;
const QWEN_MLP: usize = 3072;
const QWEN_VOCAB: usize = 151936;
const QWEN_LAYERS: usize = 28;
const QWEN_Q: f64 = 16384.0;

struct TensorIndex<'a>(&'a [u8]);

impl<'a> TensorIndex<'a> {
    fn ws(&mut self) {
        self.0 = self.0.trim_ascii_start();
    }

    fn eat(&mut self, byte: u8) -> bool {
        self.ws();
        if let Some(rest) = self.0.strip_prefix(&[byte]) {
            self.0 = rest;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, byte: u8) -> Result<()> {
        self.eat(byte)
            .then_some(())
            .ok_or_else(|| error("invalid safetensors header"))
    }

    fn name(&mut self) -> Result<&'a [u8]> {
        self.expect(b'"')?;
        let len = self
            .0
            .iter()
            .position(|&b| b == b'"' || b == b'\\' || b < 32)
            .ok_or_else(|| error("unterminated safetensors name"))?;
        if self.0[len] != b'"' {
            return Err(error("unsupported safetensors name"));
        }
        let value = &self.0[..len];
        self.0 = &self.0[len + 1..];
        Ok(value)
    }

    fn numbers(&mut self) -> Result<Vec<usize>> {
        self.expect(b'[')?;
        let mut values = Vec::with_capacity(2);
        loop {
            self.ws();
            let n = self.0.iter().take_while(|b| b.is_ascii_digit()).count();
            let value = std::str::from_utf8(&self.0[..n])
                .ok()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| error("invalid tensor dimension or offset"))?;
            values.push(value);
            self.0 = &self.0[n..];
            if self.eat(b']') {
                return Ok(values);
            }
            if values.len() == 2 {
                return Err(error("unexpected tensor rank"));
            }
            self.expect(b',')?;
        }
    }

    fn object(&mut self, mut value: impl FnMut(&[u8], &mut Self) -> Result<()>) -> Result<()> {
        self.expect(b'{')?;
        if self.eat(b'}') {
            return Ok(());
        }
        loop {
            let key = self.name()?;
            self.expect(b':')?;
            value(key, self)?;
            if self.eat(b'}') {
                return Ok(());
            }
            self.expect(b',')?;
        }
    }
}

struct WeightFile {
    file: std::fs::File,
    body: usize,
    tensors: std::collections::HashMap<Vec<u8>, (Vec<usize>, usize)>,
}

impl WeightFile {
    fn open(path: &std::path::Path) -> Result<Self> {
        use std::io::Read;
        let mut file = std::fs::File::open(path).map_err(|e| error(&e.to_string()))?;
        let mut header_bytes = [0; 8];
        file.read_exact(&mut header_bytes)
            .map_err(|e| error(&e.to_string()))?;
        let len = usize::try_from(u64::from_le_bytes(header_bytes))
            .ok()
            .filter(|&n| n <= 1 << 20)
            .ok_or_else(|| error("safetensors header exceeds limit"))?;
        let mut header = vec![0; len];
        file.read_exact(&mut header)
            .map_err(|e| error(&e.to_string()))?;
        let body = len + 8;
        let file_size = file.metadata().map_err(|e| error(&e.to_string()))?.len();
        let mut index = TensorIndex(&header);
        let mut tensors = std::collections::HashMap::new();
        let mut spans = Vec::new();
        index.object(|name, record| {
            if name == b"__metadata__" {
                return record.object(|_, value| value.name().map(|_| ()));
            }
            let (mut shape, mut offsets, mut dtype) = (None, None, None);
            record.object(|key, value| {
                match key {
                    b"dtype" if dtype.is_none() => dtype = Some(value.name()?),
                    b"shape" if shape.is_none() => shape = Some(value.numbers()?),
                    b"data_offsets" if offsets.is_none() => offsets = Some(value.numbers()?),
                    _ => return Err(error("unsupported tensor metadata")),
                }
                Ok(())
            })?;
            let shape = shape.ok_or_else(|| error("missing tensor dimensions"))?;
            let offsets = offsets.ok_or_else(|| error("missing tensor offsets"))?;
            let length = shape
                .iter()
                .try_fold(2usize, |size, &n| size.checked_mul(n));
            let [start, end] = offsets.as_slice() else {
                return Err(error("wrong tensor offset count"));
            };
            if dtype != Some(b"BF16".as_slice())
                || *end <= *start
                || end.checked_sub(*start) != length
                || tensors.insert(name.to_vec(), (shape, *start)).is_some()
            {
                return Err(error("invalid BF16 tensor"));
            }
            spans.push((*start, *end));
            Ok(())
        })?;
        spans.sort_unstable();
        let mut offset = body as u64;
        for (start, end) in spans {
            if (body as u64).checked_add(start as u64) != Some(offset) {
                return Err(error("noncontiguous tensor data"));
            }
            offset = (body as u64)
                .checked_add(end as u64)
                .ok_or_else(|| error("tensor offset overflow"))?;
        }
        if offset != file_size || !index.0.trim_ascii().is_empty() {
            return Err(error("invalid safetensors file length"));
        }
        Ok(Self {
            file,
            body,
            tensors,
        })
    }

    fn check_qwen_head(&self) -> Result<()> {
        use std::os::unix::fs::FileExt;
        let separate = self.tensors.get(b"lm_head.weight".as_slice());
        if self.tensors.len() != 2 + 11 * QWEN_LAYERS + usize::from(separate.is_some()) {
            return Err(error("unexpected Qwen3 tensor count"));
        }
        let Some((shape, start)) = separate else {
            return Ok(());
        };
        let embed = self
            .tensors
            .get(b"model.embed_tokens.weight".as_slice())
            .ok_or_else(|| error("missing Qwen3 token embedding"))?;
        if shape != &embed.0 || shape != &[QWEN_VOCAB, QWEN_WIDTH] {
            return Err(error("wrong Qwen3 output head dimensions"));
        }
        let size = 2 * QWEN_VOCAB * QWEN_WIDTH;
        let mut left = vec![0; 1 << 20];
        let mut right = vec![0; left.len()];
        for i in (0..size).step_by(left.len()) {
            let count = left.len().min(size - i);
            self.file
                .read_exact_at(&mut left[..count], (self.body + embed.1 + i) as u64)
                .and_then(|()| {
                    self.file
                        .read_exact_at(&mut right[..count], (self.body + start + i) as u64)
                })
                .map_err(|e| error(&e.to_string()))?;
            if left[..count] != right[..count] {
                return Err(error("Qwen3 output head does not share embedding weights"));
            }
        }
        Ok(())
    }

    fn quantized(
        &self,
        name: &str,
        shape: &[usize],
        store: impl FnMut(usize, i32) -> Result<()>,
    ) -> Result<()> {
        self.quantized_range(name, shape, 0..shape.iter().product(), store)
    }

    fn quantized_range(
        &self,
        name: &str,
        shape: &[usize],
        range: std::ops::Range<usize>,
        mut store: impl FnMut(usize, i32) -> Result<()>,
    ) -> Result<()> {
        use std::os::unix::fs::FileExt;
        let (dims, offset) = self
            .tensors
            .get(name.as_bytes())
            .ok_or_else(|| error(&format!("missing tensor {name}")))?;
        if dims != shape {
            return Err(error(&format!("wrong dimensions for {name}")));
        }
        if range.is_empty() || range.end > shape.iter().product() {
            return Err(error("invalid public weight range"));
        }
        let mut raw = vec![0u8; (range.len() * 2).min(1 << 20)];
        for begin in range.clone().step_by(raw.len() / 2) {
            let len = (range.end - begin).min(raw.len() / 2);
            let bytes = &mut raw[..2 * len];
            self.file
                .read_exact_at(bytes, (self.body + offset + 2 * begin) as u64)
                .map_err(|e| error(&e.to_string()))?;
            for (index, &pair) in bytes.as_chunks::<2>().0.iter().enumerate() {
                let bits = u32::from(u16::from_le_bytes(pair)) << 16;
                let scaled = (f64::from(f32::from_bits(bits)) * QWEN_Q).round();
                if !scaled.is_finite() || scaled.abs() > 4_194_303.0 {
                    return Err(error("Qwen3 weight exceeds fixed-point range"));
                }
                store(begin + index, scaled as i32)?;
            }
        }
        Ok(())
    }

    fn upload(&self, device: &Object, name: &str, shape: &[usize], narrow: bool) -> Result<Buffer> {
        let count = shape.iter().product::<usize>();
        let buffer = Buffer::new(device, if narrow { count.div_ceil(2) } else { count })?;
        let base = unsafe { send!(buffer.object.id(), "contents", *mut u32) };
        self.quantized(name, shape, |index, value| {
            unsafe {
                if narrow {
                    base.cast::<i16>().add(index).write(qwen_weight(value)?);
                } else {
                    base.cast::<i32>().add(index).write(value);
                }
            }
            Ok(())
        })?;
        Ok(buffer)
    }
}

fn qwen_weight(value: i32) -> Result<i16> {
    i16::try_from(value).map_err(|_| error("Qwen3 matrix weight exceeds i16"))
}

struct QwenLayer {
    attention_norm: Buffer,
    mlp_norm: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    q_norm: Buffer,
    k_norm: Buffer,
    attention_out: Buffer,
    gate: Buffer,
    up: Buffer,
    down: Buffer,
}

/// Q14 execution of the Qwen3-0.6B architecture. Weight matrices and all
/// residuals stay on Metal across the full forward pass.
pub struct Qwen3<'a> {
    metal: &'a Metal,
    embed: Buffer,
    layers: Vec<QwenLayer>,
    norm: Buffer,
    exp: Buffer,
    silu: Buffer,
}

pub struct QwenTrace {
    pub selected: Vec<u32>,
    residuals: Vec<Buffer>,
    positions: Vec<u32>,
    head: Buffer,
}

impl QwenTrace {
    /// Metal storage reserved for layer-boundary residuals, in bytes.
    pub fn residual_bytes(&self) -> usize {
        self.residuals.iter().map(|b| b.words * 4).sum::<usize>()
    }
}

impl<'a> Qwen3<'a> {
    /// Load the single-file BF16 checkpoint for the public Qwen3-0.6B geometry.
    pub fn load(metal: &'a Metal, path: &std::path::Path) -> Result<Self> {
        let _pool = Pool::enter();
        let file = WeightFile::open(path)?;
        file.check_qwen_head()?;
        let embed = file.upload(
            &metal.device,
            "model.embed_tokens.weight",
            &[QWEN_VOCAB, QWEN_WIDTH],
            true,
        )?;
        let norm = file.upload(&metal.device, "model.norm.weight", &[QWEN_WIDTH], false)?;
        let layers = (0..QWEN_LAYERS)
            .map(|index| {
                let prefix = format!("model.layers.{index}.");
                let weight = |name, shape: &[usize]| {
                    file.upload(
                        &metal.device,
                        &format!("{prefix}{name}.weight"),
                        shape,
                        shape.len() == 2,
                    )
                };
                Ok(QwenLayer {
                    attention_norm: weight("input_layernorm", &[QWEN_WIDTH])?,
                    mlp_norm: weight("post_attention_layernorm", &[QWEN_WIDTH])?,
                    q: weight("self_attn.q_proj", &[2048, QWEN_WIDTH])?,
                    k: weight("self_attn.k_proj", &[1024, QWEN_WIDTH])?,
                    v: weight("self_attn.v_proj", &[1024, QWEN_WIDTH])?,
                    q_norm: weight("self_attn.q_norm", &[128])?,
                    k_norm: weight("self_attn.k_norm", &[128])?,
                    attention_out: weight("self_attn.o_proj", &[QWEN_WIDTH, 2048])?,
                    gate: weight("mlp.gate_proj", &[QWEN_MLP, QWEN_WIDTH])?,
                    up: weight("mlp.up_proj", &[QWEN_MLP, QWEN_WIDTH])?,
                    down: weight("mlp.down_proj", &[QWEN_WIDTH, QWEN_MLP])?,
                })
            })
            .collect::<Result<_>>()?;
        let exp = qwen_table(
            metal,
            (0..4096).map(|j| ((-f64::from(j) / 256.0).exp() * (1 << 24) as f64).round() as i32),
        )?;
        let silu = qwen_table(
            metal,
            (-4096..=4096).map(|j| {
                let x = f64::from(j) / 256.0;
                (QWEN_Q * x / (1.0 + (-x).exp())).round() as i32
            }),
        )?;
        Ok(Self {
            metal,
            embed,
            layers,
            norm,
            exp,
            silu,
        })
    }

    /// Trace the complete causal forward pass. `positions` names the hidden
    /// rows whose full-vocabulary greedy selections are required.
    pub fn trace(&self, tokens: &[u32], positions: &[u32]) -> Result<QwenTrace> {
        let n = tokens.len();
        if n == 0
            || n > 2048
            || positions.is_empty()
            || positions.len() > n
            || tokens.iter().any(|&t| t as usize >= QWEN_VOCAB)
            || positions.iter().any(|&p| p as usize >= n)
        {
            return Err(error("invalid Qwen3 token sequence or output positions"));
        }
        let device = &self.metal.device;
        let alloc = |m| Buffer::new(device, m);
        let mut ids = alloc(n)?;
        ids.upload(tokens);
        let mut requested = alloc(positions.len())?;
        requested.upload(positions);
        let residuals: Vec<_> = (0..=QWEN_LAYERS)
            .map(|_| alloc(n * QWEN_WIDTH))
            .collect::<Result<_>>()?;
        let work = LayerBuffers::new(self.metal, n, false)?;
        let batch = Batch::new(self.metal)?;
        batch.dispatch(
            55,
            &[&self.embed, &ids, &residuals[0]],
            [n as u32],
            (n * QWEN_WIDTH).div_ceil(LANES),
            LANES,
        );
        for (layer, boundary) in self.layers.iter().zip(residuals.windows(2)) {
            work.record(
                &batch,
                self,
                layer,
                [&boundary[0], &boundary[1], &boundary[1]],
                None,
            );
        }
        batch.dispatch(
            57,
            &[
                &residuals[QWEN_LAYERS],
                &self.norm,
                &work.projection.hidden,
                &work.projection.status,
            ],
            [1024],
            n,
            LANES,
        );
        let tiles = QWEN_VOCAB.div_ceil(32);
        let candidates = alloc(positions.len() * tiles * 5)?;
        let selected = alloc(positions.len())?;
        batch.dispatch(
            63,
            &[
                &work.projection.hidden,
                &self.embed,
                &candidates,
                &requested,
            ],
            [1024, QWEN_VOCAB as u32, tiles as u32, 14],
            positions.len() * tiles,
            LANES,
        );
        // The greedy reduction shares the candidate format with the existing head.
        batch.dispatch(
            6,
            &[&work.projection.hidden, &self.embed, &candidates, &selected],
            [1024, QWEN_VOCAB as u32, tiles as u32, 14],
            positions.len(),
            LANES,
        );
        batch.finish()?;
        if work.projection.status.read()[0] != 0 {
            return Err(error("Qwen3 activation exceeds fixed-point range"));
        }
        Ok(QwenTrace {
            selected: selected.read(),
            residuals,
            positions: positions.to_vec(),
            head: work.projection.hidden,
        })
    }
}

struct ProjectionBuffers {
    rows: usize,
    rope: Buffer,
    hidden: Buffer,
    q: Buffer,
    k: Buffer,
    status: Buffer,
}

impl ProjectionBuffers {
    fn new(metal: &Metal, rows: usize, queries: usize) -> Result<Self> {
        let alloc = |words| Buffer::new(&metal.device, words);
        let rope = qwen_table(
            metal,
            (0..rows).flat_map(|position| (0..64).flat_map(move |i| qwen_rotation(position, i))),
        )?;
        let mut status = alloc(1)?;
        status.upload(&[0]);
        Ok(Self {
            rows,
            rope,
            hidden: alloc(rows * 1024)?,
            q: alloc(queries * 2048)?,
            k: alloc(rows * 1024)?,
            status,
        })
    }

    fn normalize(
        &self,
        batch: &Batch<'_>,
        input: &Buffer,
        weight: &Buffer,
        out: &Buffer,
        width: usize,
        rows: usize,
    ) {
        batch.dispatch(
            57,
            &[input, weight, out, &self.status],
            [width as u32],
            rows,
            LANES,
        );
    }
}

fn record_projection(
    batch: &Batch<'_>,
    buffers: [&Buffer; 4],
    shape: [usize; 3],
    input_offset: usize,
) {
    let [input, weight, output, status] = buffers;
    batch.dispatch_at(
        56,
        &[input, weight, output, status, output],
        [shape[0] as u32, shape[1] as u32, shape[2] as u32, 0],
        shape[0].div_ceil(8) * shape[2].div_ceil(16),
        LANES,
        &[input_offset],
    );
}

struct LayerBuffers {
    projection: ProjectionBuffers,
    queries: usize,
    v: Buffer,
    scores: Buffer,
    attention: Buffer,
    gate: Buffer,
    up: Buffer,
    product: Buffer,
}

impl LayerBuffers {
    fn new(metal: &Metal, rows: usize, selected_row: bool) -> Result<Self> {
        let alloc = |words| Buffer::new(&metal.device, words);
        let queries = if selected_row { 1 } else { rows };
        let cells = if selected_row {
            rows
        } else {
            rows * (rows + 1) / 2
        };
        Ok(Self {
            projection: ProjectionBuffers::new(metal, rows, queries)?,
            queries,
            v: alloc(rows * 1024)?,
            scores: alloc(cells * 16)?,
            attention: alloc(queries * 2048)?,
            gate: alloc(queries * QWEN_MLP)?,
            up: alloc(queries * QWEN_MLP)?,
            product: alloc(queries * 1024)?,
        })
    }

    fn record(
        &self,
        batch: &Batch<'_>,
        model: &Qwen3<'_>,
        layer: &QwenLayer,
        boundary: [&Buffer; 3],
        keep: Option<&ReplayColumns>,
    ) {
        let [before, mid, after] = boundary;
        let p = &self.projection;
        let rows = p.rows;
        let queries = self.queries;
        let query_start = rows - queries;
        let selected = u32::from(keep.is_some());
        let project = |input, weight, output, shape, offset| {
            record_projection(batch, [input, weight, output, &p.status], shape, offset);
        };
        p.normalize(batch, before, &layer.attention_norm, &p.hidden, 1024, rows);
        project(&p.hidden, &layer.v, &self.v, [rows, 1024, 1024], 0);
        for (i, (dst, weight, norm, n, start, heads)) in [
            (&p.q, &layer.q, &layer.q_norm, queries, query_start, 16usize),
            (&p.k, &layer.k, &layer.k_norm, rows, 0, 8),
        ]
        .into_iter()
        .enumerate()
        {
            project(&p.hidden, weight, dst, [n, 1024, heads * 128], start * 1024);
            if let Some(columns) = keep {
                let words = n * heads * 128;
                batch.dispatch(
                    92,
                    &[dst, &columns.raw_qk[i]],
                    [words as u32, 0],
                    words.div_ceil(LANES),
                    LANES,
                );
            }
            p.normalize(batch, dst, norm, dst, 128, n * heads);
            let snapshot = keep.map_or(dst, |columns| &columns.rotary[i]);
            batch.dispatch(
                58,
                &[dst, &p.rope, &p.status, snapshot],
                [n as u32, heads as u32, selected, start as u32],
                (n * heads * 64).div_ceil(LANES),
                LANES,
            );
        }
        batch.dispatch(
            59,
            &[&p.q, &p.k, &self.scores, &p.status],
            [rows as u32, selected],
            (16 * queries * rows).div_ceil(4),
            LANES,
        );
        batch.dispatch(
            60,
            &[
                &self.scores,
                &self.v,
                &model.exp,
                &self.attention,
                &p.status,
            ],
            [rows as u32, selected],
            queries * 16,
            LANES,
        );
        project(
            &self.attention,
            &layer.attention_out,
            &self.product,
            [queries, 2048, 1024],
            0,
        );
        let hidden_words = queries * 1024;
        batch.dispatch_at(
            61,
            &[before, &self.product, mid, &p.status],
            [hidden_words as u32],
            hidden_words.div_ceil(LANES),
            LANES,
            &[query_start * 1024],
        );
        let mlp_hidden = keep.map_or(&p.hidden, |columns| &columns.mlp_hidden);
        p.normalize(batch, mid, &layer.mlp_norm, mlp_hidden, 1024, queries);
        project(
            mlp_hidden,
            &layer.gate,
            &self.gate,
            [queries, 1024, 3072],
            0,
        );
        project(mlp_hidden, &layer.up, &self.up, [queries, 1024, 3072], 0);
        let [raw, mapped] = keep.map_or([&self.gate, &self.gate], |cells| {
            [&cells.mlp[0], &cells.mlp[1]]
        });
        batch.dispatch(
            62,
            &[&self.gate, &self.up, &model.silu, &p.status, raw, mapped],
            [(queries * QWEN_MLP) as u32, 0, selected],
            (queries * QWEN_MLP).div_ceil(LANES),
            LANES,
        );
        if keep.is_none() {
            project(
                &self.gate,
                &layer.down,
                &self.product,
                [queries, 3072, 1024],
                0,
            );
            batch.dispatch(
                61,
                &[mid, &self.product, after, &p.status],
                [hidden_words as u32],
                hidden_words.div_ceil(LANES),
                LANES,
            );
        }
    }
}

struct ReplayColumns {
    mlp_hidden: Buffer,
    mlp: [Buffer; 2],
    rotary: [Buffer; 2],
    raw_qk: [Buffer; 2],
}

/// Scratch for one causal layer prefix. Drop it after proving that layer.
pub struct LayerReplay<'trace> {
    owner: &'trace Object,
    layer: usize,
    position: u32,
    before: &'trace Buffer,
    mid: Buffer,
    after: &'trace Buffer,
    work: LayerBuffers,
    columns: ReplayColumns,
}

impl LayerReplay<'_> {
    fn ensure(&self, owner: &Object, layer: usize, position: u32) -> Result<()> {
        if !std::ptr::eq(self.owner, owner) || self.layer != layer || self.position != position {
            return Err(error("Qwen3 layer replay does not match proof statement"));
        }
        Ok(())
    }
}

impl Qwen3<'_> {
    pub fn replay_layer<'trace>(
        &'trace self,
        trace: &'trace QwenTrace,
        layer: usize,
        position: u32,
    ) -> Result<LayerReplay<'trace>> {
        let _pool = Pool::enter();
        let weights = self
            .layers
            .get(layer)
            .ok_or_else(|| error("invalid Qwen3 layer"))?;
        let before = &trace.residuals[layer];
        let rows = position as usize + 1;
        if rows > before.words / QWEN_WIDTH {
            return Err(error("invalid Qwen3 layer replay position"));
        }
        let alloc = |words| Buffer::new(&self.metal.device, words);
        let replay = LayerReplay {
            owner: &self.embed.object,
            layer,
            position,
            before,
            mid: alloc(QWEN_WIDTH)?,
            after: &trace.residuals[layer + 1],
            work: LayerBuffers::new(self.metal, rows, true)?,
            columns: ReplayColumns {
                mlp_hidden: alloc(1024)?,
                mlp: [alloc(QWEN_MLP)?, alloc(QWEN_MLP)?],
                rotary: [alloc(2048)?, alloc(rows * 1024)?],
                raw_qk: [alloc(2048)?, alloc(rows * 1024)?],
            },
        };
        let batch = Batch::new(self.metal)?;
        replay.work.record(
            &batch,
            self,
            weights,
            [before, &replay.mid, replay.after],
            Some(&replay.columns),
        );
        batch.finish()?;
        if replay.work.projection.status.read()[0] != 0 {
            return Err(error("Qwen3 layer replay exceeds fixed-point bounds"));
        }
        Ok(replay)
    }
}

fn qwen_rotation(position: usize, feature: usize) -> [i32; 2] {
    let theta = position as f64 * 1_000_000f64.powf(-(feature as f64) / 64.0);
    let (sin, cos) = theta.sin_cos();
    [(cos * QWEN_Q).round() as i32, (sin * QWEN_Q).round() as i32]
}

fn qwen_table(metal: &Metal, values: impl Iterator<Item = i32>) -> Result<Buffer> {
    let words: Vec<_> = values.map(|x| x as u32).collect();
    let mut b = Buffer::new(&metal.device, words.len())?;
    b.upload(&words);
    Ok(b)
}

#[cfg(test)]
#[path = "../tests/qwen3.rs"]
mod qwen3_tests;

/// Evaluation claims for the three rounded Q, K and V projections of one layer.
/// Further reductions must authenticate the rounded and remainder evaluations.
pub struct QkvStatement<'a> {
    pub layer: usize,
    pub session: &'a [u8],
    pub position: u32,
    pub tokens: [&'a [u128]; 3],
    pub channels: [&'a [u128]; 3],
    pub rounded: [u128; 3],
    pub remainder: [u128; 3],
}

pub struct QkvReduction {
    pub proof: Vec<u8>,
    pub rounded: [u128; 3],
    pub remainder: [u128; 3],
}

pub struct ActivationClaim {
    pub channels: Vec<u128>,
    pub value: u128,
}

fn projection_preamble(statement: &QkvStatement<'_>) -> Result<Vec<u8>> {
    if statement.layer >= QWEN_LAYERS
        || statement.session.len() > 1 << 20
        || statement.position >= 2048
        || statement
            .tokens
            .iter()
            .any(|p| p.len() != qkv_token_bits(statement.position))
        || statement.tokens[0]
            .iter()
            .enumerate()
            .any(|(bit, &x)| x != u128::from((statement.position >> bit) & 1))
        || statement.channels.iter().map(|p| p.len()).ne([11, 10, 10])
        || statement
            .tokens
            .into_iter()
            .flatten()
            .chain(statement.channels.into_iter().flatten())
            .chain(&statement.rounded)
            .chain(&statement.remainder)
            .any(|&v| v >= MODULUS)
    {
        return Err(error("invalid Qwen3 projection statement"));
    }
    let mut preamble = b"qwen3/qkv/projection/v2".to_vec();
    preamble.resize(32, 0);
    framed(statement.session, &mut preamble);
    preamble.extend((statement.layer as u64).to_le_bytes());
    preamble.extend(u64::from(statement.position).to_le_bytes());
    for &value in statement
        .tokens
        .into_iter()
        .flatten()
        .chain(statement.channels.into_iter().flatten())
        .chain(&statement.rounded)
        .chain(&statement.remainder)
    {
        preamble.extend(value.to_le_bytes());
    }
    Ok(preamble)
}

fn qkv_token_bits(position: u32) -> usize {
    (position as usize + 1).next_power_of_two().ilog2() as usize
}

const QKV_WIDTHS: [usize; 3] = [2048, 1024, 1024];
const REMAINDER_ROWS: usize = 4096;
const REMAINDER_TILES: usize = 47 / 4;

/// Signed Q14 projection remainders resident on Metal for one Qwen3 layer.
pub struct QkvRemainders<'metal> {
    metal: &'metal Metal,
    columns: [Buffer; 3],
}

impl QkvRemainders<'_> {
    pub fn groups(&self) -> usize {
        self.columns
            .iter()
            .map(|x| x.words.div_ceil(REMAINDER_ROWS))
            .sum::<usize>()
            .div_ceil(REMAINDER_TILES)
    }

    /// Four consecutive K16 columns encode each 4,096-element tile, least
    /// significant nibble first. The highest address holds two radix bits and
    /// a unit increment, so the biased integer is in 0..=16,384. Columns are
    /// ordered Q, K, V, each in row-major order. Inactive rows encode zero
    /// vectors. Akita authenticates the resulting digit polynomials.
    pub fn commit<'key, 'device>(
        &self,
        root: &'key AkitaRoot<'device>,
        group: usize,
    ) -> Result<CommittedRoot<'key, 'device>> {
        if !std::ptr::eq(root.metal, self.metal)
            || root.profile.values != REMAINDER_ROWS * 16
            || root.profile.polynomials != 47
            || group >= self.groups()
        {
            return Err(error("invalid QKV remainder group or Akita setup"));
        }
        let _pool = Pool::enter();
        let words = REMAINDER_ROWS * 47 / 4;
        let packed = Buffer::new(&self.metal.device, words)?;
        let batch = Batch::new(self.metal)?;
        batch.dispatch(
            71,
            &[
                &self.columns[0],
                &self.columns[1],
                &self.columns[2],
                &packed,
            ],
            [
                self.columns[0].words as u32,
                self.columns[1].words as u32,
                group as u32,
            ],
            words.div_ceil(LANES),
            LANES,
        );
        let (inner, products) = root.record_commit(&batch, &packed)?;
        batch.finish()?;
        Ok(root.committed(packed, inner, products))
    }
}

/// Akita openings at the single evaluation point produced by the remainder
/// Sumcheck. Entries follow the public commitment order.
pub struct QkvRemainderProof {
    pub sumcheck: Vec<u8>,
    pub openings: Vec<(Vec<u128>, Vec<u8>)>,
}

struct RemainderMass {
    row: Vec<VerifyField>,
    coefficients: Vec<VerifyField>,
    expected: VerifyField,
}

impl RemainderMass {
    fn new(preamble: &[u8], tokens: usize, groups: usize) -> Result<Self> {
        let mut reader = AkitaReader::new(&[]);
        reader.bytes(preamble);
        reader.bytes(b"row-mass");
        let draw = reader.challenges(14)?;
        let row = draw[..12].to_vec();
        let mut power = draw[12];
        let coefficients: Vec<_> = (0..groups * 47)
            .map(|_| {
                let coefficient = power;
                power *= draw[13];
                coefficient
            })
            .collect();
        let equality = verify_eq(&row);
        let mut prefix = vec![VerifyField(0)];
        for weight in equality {
            prefix.push(prefix.last().copied().unwrap() + weight);
        }
        let mut expected = VerifyField(0);
        let live = QKV_WIDTHS.into_iter().flat_map(|width| {
            (0..width * tokens)
                .step_by(REMAINDER_ROWS)
                .map(move |start| (width * tokens - start).min(REMAINDER_ROWS))
        });
        for (tile, rows) in live.enumerate() {
            let offset = (tile / REMAINDER_TILES) * 47 + 4 * (tile % REMAINDER_TILES);
            for &coefficient in &coefficients[offset..offset + 4] {
                expected += coefficient * prefix[rows];
            }
        }
        Ok(Self {
            row,
            coefficients,
            expected,
        })
    }
}

struct RemainderBoolean {
    point: Vec<VerifyField>,
    coefficients: Vec<VerifyField>,
    upper: VerifyField,
}

impl RemainderBoolean {
    fn new(preamble: &[u8], columns: usize) -> Result<Self> {
        let mut reader = AkitaReader::new(&[]);
        reader.bytes(preamble);
        reader.bytes(b"digit-boolean");
        let draw = reader.challenges(19)?;
        let mut power = draw[16];
        let coefficients = (0..columns)
            .map(|_| {
                let coefficient = power;
                power *= draw[17];
                coefficient
            })
            .collect();
        Ok(Self {
            point: draw[..16].to_vec(),
            coefficients,
            upper: draw[18],
        })
    }

    fn terminal(&self, point: &[VerifyField]) -> VerifyField {
        self.point
            .iter()
            .zip(point)
            .fold(VerifyField(1), |sum, (&a, &b)| {
                let product = a * b;
                sum * (VerifyField(1) - a - b + product + product)
            })
    }
}

struct RemainderQuery {
    preamble: Vec<u8>,
    rows: [Vec<VerifyField>; 3],
    tiles: [Vec<VerifyField>; 3],
    encoded: [VerifyField; 3],
    mass: RemainderMass,
    binary: RemainderBoolean,
}

impl RemainderQuery {
    fn new(statement: &QkvStatement<'_>, rows: usize, commitments: &[[u8; 256]]) -> Result<Self> {
        let projection = projection_preamble(statement)?;
        if rows == 0
            || rows > 2048
            || rows != statement.position as usize + 1
            || QKV_WIDTHS
                .map(|width| (width * rows).div_ceil(REMAINDER_ROWS))
                .into_iter()
                .sum::<usize>()
                .div_ceil(REMAINDER_TILES)
                != commitments.len()
        {
            return Err(error("invalid QKV remainder geometry"));
        }
        let mut preamble = b"qwen3/qkv/remainders/v4".to_vec();
        preamble.resize(32, 0);
        framed(&projection, &mut preamble);
        preamble.extend((rows as u64).to_le_bytes());
        for root in commitments {
            preamble.extend(root);
        }
        let tokens = statement
            .tokens
            .map(|p| p.iter().copied().map(VerifyField).collect::<Vec<_>>());
        // Flattening each projection puts channel bits first, then the token
        // bits. Each 4,096-row tile fixes the high token bits.
        let anchors = std::array::from_fn(|i| {
            let mut anchor: Vec<_> = statement.channels[i]
                .iter()
                .copied()
                .map(VerifyField)
                .collect();
            anchor.extend(tokens[i].iter().copied());
            anchor.truncate(12);
            anchor.resize(12, VerifyField(0));
            anchor
        });
        let tiles = std::array::from_fn(|i| {
            let low = 12 - statement.channels[i].len();
            let n = (QKV_WIDTHS[i] * rows).div_ceil(REMAINDER_ROWS);
            let mut weights = verify_eq(&tokens[i][low.min(tokens[i].len())..]);
            weights.truncate(n);
            weights
        });
        let encoded = std::array::from_fn(|i| {
            let live_mass = verify_eq(&tokens[i])[..rows]
                .iter()
                .copied()
                .fold(VerifyField(0), |sum, value| sum + value);
            VerifyField(statement.remainder[i]) + VerifyField(8192) * live_mass
        });
        let mass = RemainderMass::new(&preamble, rows, commitments.len())?;
        let binary = RemainderBoolean::new(&preamble, commitments.len() * 47)?;
        Ok(Self {
            preamble,
            mass,
            binary,
            rows: anchors,
            tiles,
            encoded,
        })
    }

    fn endpoint(&self, proof: &[u8]) -> Result<([VerifyField; 3], Vec<VerifyField>, VerifyField)> {
        if proof.len() != 16 * 48 {
            return Err(error("QKV remainder Sumcheck length"));
        }
        let mut reader = AkitaReader::new(proof);
        reader.bytes(&self.preamble);
        let beta: [VerifyField; 3] = reader.challenges(3)?.try_into().unwrap();
        let initial = (0..3).fold(self.mass.expected, |sum, i| sum + beta[i] * self.encoded[i]);
        let (claim, point) = read_cubic_sumcheck(&mut reader, initial, 16)?;
        Ok((beta, point, claim))
    }

    fn opening_session(&self, proof: &[u8]) -> [u8; 32] {
        let mut transcript = self.preamble.clone();
        transcript.extend(proof);
        sha3_digest(&transcript)
    }
}

impl QkvRemainders<'_> {
    /// Reduce the three actual remainder evaluations and open every group at
    /// the same point. The caller binds the ordered commitments before
    /// sampling the input evaluation points.
    pub fn prove_evaluations(
        &self,
        statement: &QkvStatement<'_>,
        groups: &[CommittedRoot<'_, '_>],
    ) -> Result<QkvRemainderProof> {
        let _pool = Pool::enter();
        let rows = self.columns[0].words / QKV_WIDTHS[0];
        if groups.iter().any(|g| {
            !std::ptr::eq(g.root.metal, self.metal)
                || g.root.profile.values != 16 * REMAINDER_ROWS
                || g.root.profile.polynomials != 47
        }) {
            return Err(error("invalid QKV remainder commitment profile"));
        }
        let roots: Vec<_> = groups.iter().map(CommittedRoot::payload).collect();
        let query = RemainderQuery::new(statement, rows, &roots)?;
        let upload = |words: &[u32]| -> Result<Buffer> {
            let mut buffer = Buffer::new(&self.metal.device, words.len())?;
            buffer.upload(words);
            Ok(buffer)
        };
        let public = upload(
            &query
                .preamble
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&word| u32::from_le_bytes(word))
                .collect::<Vec<_>>(),
        )?;
        let mut factors = Vec::new();
        for anchor in &query.rows {
            factors.extend(
                verify_eq(anchor)
                    .into_iter()
                    .flat_map(|a| scalar_words(a.0)),
            );
        }
        for weights in &query.tiles {
            factors.extend(weights.iter().flat_map(|a| scalar_words(a.0)));
        }
        factors.extend(
            verify_eq(&query.mass.row)
                .into_iter()
                .flat_map(|x| scalar_words(x.0)),
        );
        factors.extend(
            query
                .mass
                .coefficients
                .iter()
                .flat_map(|x| scalar_words(x.0)),
        );
        let factors = upload(&factors)?;
        let device = &self.metal.device;
        let status = upload(&[0])?;
        let duplex = Buffer::new(device, 58)?;
        let mixing = Buffer::new(device, 12)?;
        let domain = 16 * REMAINDER_ROWS;
        let digits = Buffer::new(device, 28 * domain)?;
        let weights = Buffer::new(device, 28 * domain)?;
        let partials = Buffer::new(device, 8 * (domain / 2).div_ceil(LANES))?;
        let proof = Buffer::new(device, 12 * 16)?;
        let columns = groups.len() * 47;
        let packed = Buffer::new(device, columns * REMAINDER_ROWS / 4)?;
        let dense = [
            Buffer::new(device, 4 * columns * (REMAINDER_ROWS / 2))?,
            Buffer::new(device, 4 * columns * (REMAINDER_ROWS / 4))?,
        ];
        let points = Buffer::new(device, 16 * 4)?;
        let equality = Buffer::new(device, 4 * (17 + domain / 2))?;
        let binary_partials = Buffer::new(device, 12 * (columns * REMAINDER_ROWS).div_ceil(LANES))?;
        let binary = upload(
            &query
                .binary
                .point
                .iter()
                .chain([&query.binary.upper])
                .chain(&query.binary.coefficients)
                .flat_map(|a| scalar_words(a.0))
                .collect::<Vec<_>>(),
        )?;
        let batch = Batch::new(self.metal)?;
        batch.dispatch(
            70,
            &[&public, &public, &mixing, &duplex, &status],
            [(query.preamble.len() / 8) as u32, 0],
            1,
            1,
        );
        batch.dispatch(
            72,
            &[
                &self.columns[0],
                &self.columns[1],
                &self.columns[2],
                &factors,
                &mixing,
                &digits,
                &weights,
            ],
            [rows as u32],
            (4 * REMAINDER_ROWS).div_ceil(LANES),
            LANES,
        );
        let group_words = 47 * REMAINDER_ROWS / 4;
        for (index, group) in groups.iter().enumerate() {
            batch.dispatch(
                92,
                &[&group.packed, &packed],
                [group_words as u32, index as u32],
                group_words.div_ceil(LANES),
                LANES,
            );
        }
        for round in 0..16 {
            let pairs = domain >> (round + 1);
            let spatial = pairs.div_ceil(LANES);
            let items = columns * if round < 4 { REMAINDER_ROWS } else { pairs };
            let binary_groups = items.div_ceil(LANES);
            let inputs = [round, pairs as u32, spatial as u32, 7];
            batch.dispatch(67, &[&digits, &weights, &partials], inputs, spatial, LANES);
            batch.dispatch(
                93,
                &[&binary, &points, &equality],
                [round, pairs as u32],
                pairs.max(16).div_ceil(LANES),
                LANES,
            );
            let previous = &dense[((round + 1) % 2) as usize];
            let next = &dense[(round % 2) as usize];
            batch.dispatch(
                94,
                &[&packed, previous, &binary, &equality, &binary_partials],
                [round, pairs as u32, items as u32],
                binary_groups,
                LANES,
            );
            batch.dispatch(
                95,
                &[
                    &partials,
                    &binary_partials,
                    &duplex,
                    &proof,
                    &points,
                    &status,
                ],
                [round, spatial as u32, binary_groups as u32],
                1,
                LANES,
            );
            batch.dispatch(69, &[&digits, &weights, &duplex], inputs, spatial, LANES);
            if (4..15).contains(&round) {
                batch.dispatch(
                    96,
                    &[&packed, previous, &equality, &points, next],
                    [round, pairs as u32, items as u32],
                    binary_groups,
                    LANES,
                );
            }
        }
        batch.finish()?;
        if status.read()[0] != 0 {
            return Err(error("QKV remainder challenge rejection"));
        }
        let sumcheck: Vec<_> = proof
            .read()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let (_, point, _) = query.endpoint(&sumcheck)?;
        let point: Vec<_> = point.into_iter().map(|r| r.0).collect();
        let session = query.opening_session(&sumcheck);
        let openings = groups
            .iter()
            .map(|group| {
                let open = group.prepare_opening(&point)?;
                let proof = open.fold_native(&session)?.proof;
                Ok((open.values, proof))
            })
            .collect::<Result<_>>()?;
        Ok(QkvRemainderProof { sumcheck, openings })
    }
}

impl AkitaVerifier {
    /// Authenticate the three signed remainder evaluations in the projection
    /// statement and check live and padded row sums for the digit columns.
    /// The same opening checks Boolean coefficients and the remainder bound.
    /// The sign rules at the endpoints require an additional relation.
    pub fn verify_qkv_remainders(
        &self,
        statement: &QkvStatement<'_>,
        rows: usize,
        commitments: &[[u8; 256]],
        proof: &QkvRemainderProof,
    ) -> Result<()> {
        if self.profile.values != 16 * REMAINDER_ROWS
            || self.profile.polynomials != 47
            || proof.openings.len() != commitments.len()
        {
            return Err(error("invalid QKV remainder commitment profile"));
        }
        let query = RemainderQuery::new(statement, rows, commitments)?;
        let (beta, point, claim) = query.endpoint(&proof.sumcheck)?;
        // The multilinear extension of the address is linear in its bits.
        let address = (0..4).fold(VerifyField(0), |sum, i| {
            sum + point[i] * VerifyField(1 << i)
        });
        let top = VerifyField(4096) * (point[0] + VerifyField(2) * point[1]) + point[2];
        let forbidden_bit = point[3];
        let mut tiles = query.tiles.iter().enumerate().flat_map(|(i, high)| {
            let row = query.rows[i]
                .iter()
                .zip(&point[4..])
                .fold(beta[i], |w, (&a, &r)| {
                    let ar = a * r;
                    w * (VerifyField(1) - a - r + ar + ar)
                });
            high.iter().map(move |&h| row * h)
        });
        let mass_weight =
            query
                .mass
                .row
                .iter()
                .zip(&point[4..])
                .fold(VerifyField(1), |w, (&a, &r)| {
                    let ar = a * r;
                    w * (VerifyField(1) - a - r + ar + ar)
                });
        let session = query.opening_session(&proof.sumcheck);
        let binary_weight = query.binary.terminal(&point);
        let point: Vec<_> = point.iter().map(|r| r.0).collect();
        let mut actual = VerifyField(0);
        let mut mass = VerifyField(0);
        let mut binary = VerifyField(0);
        let mut forbidden = VerifyField(0);
        let mut coefficients = query.mass.coefficients.into_iter();
        let mut binary_coefficients = query.binary.coefficients.into_iter();
        for (commitment, (values, opening)) in commitments.iter().zip(&proof.openings) {
            self.verify(
                AkitaOpening {
                    session: &session,
                    commitment,
                    point: &point,
                    values,
                },
                opening,
            )?;
            for (&value, coefficient) in values.iter().zip(coefficients.by_ref()) {
                mass += coefficient * VerifyField(value);
            }
            for (column, (&value, coefficient)) in
                values.iter().zip(binary_coefficients.by_ref()).enumerate()
            {
                let bit = VerifyField(value);
                binary += coefficient * bit * (bit - VerifyField(1));
                if column < 4 * REMAINDER_TILES && column % 4 == 3 {
                    forbidden += coefficient * bit;
                }
            }
            for (digits, weight) in values
                .as_chunks::<4>()
                .0
                .iter()
                .zip(tiles.by_ref().take(REMAINDER_TILES))
            {
                let low = (0..3).fold(VerifyField(0), |sum, d| {
                    sum + VerifyField(digits[d]) * VerifyField(1 << (4 * d))
                });
                actual += weight * (address * low + top * VerifyField(digits[3]));
            }
        }
        if tiles.next().is_some()
            || actual
                + mass_weight * mass
                + binary_weight * (binary + query.binary.upper * forbidden_bit * forbidden)
                != claim
        {
            return Err(error("QKV remainder terminal identity"));
        }
        Ok(())
    }
}

impl<'metal> Qwen3<'metal> {
    pub fn qkv_remainders(
        &self,
        trace: &QwenTrace,
        layer: usize,
        position: u32,
    ) -> Result<QkvRemainders<'metal>> {
        let _pool = Pool::enter();
        let weights = self
            .layers
            .get(layer)
            .ok_or_else(|| error("invalid Qwen3 layer"))?;
        let residual = &trace.residuals[layer];
        let rows = position as usize + 1;
        if rows > residual.words / QWEN_WIDTH {
            return Err(error("invalid QKV remainder position"));
        }
        let device = &self.metal.device;
        let mut status = Buffer::new(device, 1)?;
        status.upload(&[0]);
        let hidden = Buffer::new(device, rows * QWEN_WIDTH)?;
        let columns = [
            Buffer::new(device, rows * QKV_WIDTHS[0])?,
            Buffer::new(device, rows * QKV_WIDTHS[1])?,
            Buffer::new(device, rows * QKV_WIDTHS[2])?,
        ];
        let batch = Batch::new(self.metal)?;
        batch.dispatch(
            57,
            &[residual, &weights.attention_norm, &hidden, &status],
            [1024],
            rows,
            LANES,
        );
        for ((weights, &width), column) in [&weights.q, &weights.k, &weights.v]
            .into_iter()
            .zip(&QKV_WIDTHS)
            .zip(&columns)
        {
            batch.dispatch(
                56,
                &[&hidden, weights, column, &status, column],
                [rows as u32, 1024, width as u32, 2],
                rows.div_ceil(8) * width / 16,
                LANES,
            );
        }
        batch.finish()?;
        if status.read()[0] != 0 {
            return Err(error("QKV activation exceeds fixed-point bounds"));
        }
        Ok(QkvRemainders {
            metal: self.metal,
            columns,
        })
    }
}

impl Qwen3<'_> {
    /// Reduce Q, K and V at distinct token points to one normalized input.
    /// The Q point is the selected query row. K and V cover the causal prefix.
    pub fn reduce_qkv(
        &self,
        replay: &LayerReplay<'_>,
        session: &[u8],
        tokens: [&[u128]; 3],
        channels: [&[u128]; 3],
    ) -> Result<QkvReduction> {
        let _pool = Pool::enter();
        let layer = replay.layer;
        let position = replay.position;
        replay.ensure(&self.embed.object, layer, position)?;
        let row_count = position as usize + 1;
        let mut statement = QkvStatement {
            layer,
            position,
            session,
            tokens,
            channels,
            rounded: [0; 3],
            remainder: [0; 3],
        };
        let mut preamble = projection_preamble(&statement)?;
        preamble.truncate(preamble.len() - 6 * 16);
        let weights = &self.layers[layer];
        let work = &replay.work;
        let hidden = &work.projection.hidden;
        let status = &work.projection.status;
        let alloc = |words| Buffer::new(&self.metal.device, words);
        let eq = |p: &[u128]| verify_eq(&p.iter().copied().map(VerifyField).collect::<Vec<_>>());
        let mut token_eq = alloc(12 * row_count.next_power_of_two())?;
        token_eq.upload(
            &tokens
                .into_iter()
                .flat_map(eq)
                .flat_map(|a| scalar_words(a.0))
                .collect::<Vec<_>>(),
        );
        let channel_eq = channels
            .into_iter()
            .map(|p| -> Result<_> {
                let values = eq(p);
                let mut b = alloc(4 * values.len())?;
                b.upload(
                    &values
                        .into_iter()
                        .flat_map(|a| scalar_words(a.0))
                        .collect::<Vec<_>>(),
                );
                Ok(b)
            })
            .collect::<Result<Vec<_>>>()?;
        let rounds = 10 + qkv_token_bits(position);
        let domain = 1usize << rounds;
        let claims = alloc(24)?;
        let input = alloc(4 * domain)?;
        let matrices = alloc(12 * QWEN_WIDTH)?;
        let mut public = alloc(preamble.len() / 4)?;
        public.upload(
            &preamble
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&word| u32::from_le_bytes(word))
                .collect::<Vec<_>>(),
        );
        let duplex = alloc(58)?;
        let mixing = alloc(12)?;
        let scratch = alloc(4 * domain)?;
        let groups = (QWEN_WIDTH * row_count).max(QKV_WIDTHS[0]).div_ceil(LANES);
        let initial = alloc(3 * 8 * groups)?;
        let partials = alloc(8 * (domain / 2).div_ceil(LANES))?;
        let records = alloc(8 * rounds)?;
        let batch = Batch::new(self.metal)?;
        let rounded = [
            &replay.columns.raw_qk[0],
            &replay.columns.raw_qk[1],
            &work.v,
        ];
        for (i, weight) in [&weights.q, &weights.k, &weights.v].into_iter().enumerate() {
            let width = QKV_WIDTHS[i] as u32;
            batch.dispatch(
                64,
                &[weight, &channel_eq[i], &matrices],
                [1024, width, i as u32, 1],
                8,
                LANES,
            );
            batch.dispatch(
                65,
                &[
                    rounded[i],
                    hidden,
                    &token_eq,
                    &channel_eq[i],
                    &matrices,
                    &initial,
                ],
                [row_count as u32, width, i as u32, groups as u32],
                groups,
                LANES,
            );
        }
        batch.dispatch(103, &[&initial, &claims], [groups as u32], 3, LANES);
        batch.dispatch(
            70,
            &[&public, &claims, &mixing, &duplex, status],
            [(preamble.len() / 8) as u32, 1],
            1,
            1,
        );
        batch.dispatch(
            104,
            &[hidden, &token_eq, &matrices, &mixing, &input, &scratch],
            [row_count as u32, row_count.next_power_of_two() as u32],
            domain.div_ceil(LANES),
            LANES,
        );
        record_model_sumcheck(
            &batch,
            [&input, &scratch],
            [&partials, &duplex, &records, status],
            domain,
            1,
        );
        batch.finish()?;
        if status.read()[0] != 0 {
            return Err(error("QKV sumcheck challenge rejection"));
        }
        let claims = claims.read();
        for i in 0..3 {
            statement.rounded[i] = scalar_from_words(&claims[i * 8..i * 8 + 4]);
            statement.remainder[i] = scalar_from_words(&claims[i * 8 + 4..i * 8 + 8]);
        }
        let mut proof: Vec<_> = records
            .read()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        proof.extend(input.read_prefix(4).iter().flat_map(|x| x.to_le_bytes()));
        Ok(QkvReduction {
            proof,
            rounded: statement.rounded,
            remainder: statement.remainder,
        })
    }
}

/// One requested output row. The vocabulary point must be bound by the
/// enclosing proof after any commitments used to prove greedy selection.
pub struct HeadStatement<'a> {
    pub session: &'a [u8],
    pub position: u32,
    pub winner: u32,
    pub vocabulary: &'a [u128],
    /// Field encoding of the exact unrounded dot product at the winner.
    pub dot: u128,
    /// Multilinear evaluation of the unrounded logits, padded with zeros.
    pub evaluation: u128,
}

pub struct HeadReduction {
    pub position: u32,
    pub winner: u32,
    pub dot: u128,
    pub evaluation: u128,
    pub proof: Vec<u8>,
    pub input: ActivationClaim,
}

pub struct HeadClaim {
    pub input: ActivationClaim,
    /// Evaluation of the signed differences from the upper rounding limit.
    /// A greedy proof must establish that each difference is nonnegative.
    pub slack: u128,
    pub score: i64,
}

const LOG_VOCAB: usize = QWEN_VOCAB.next_power_of_two().ilog2() as usize;

fn head_preamble(s: &HeadStatement<'_>) -> Result<Vec<u8>> {
    if s.session.len() > 1 << 20
        || s.position >= 2048
        || s.winner as usize >= QWEN_VOCAB
        || s.vocabulary.len() != LOG_VOCAB
        || s.vocabulary
            .iter()
            .chain([&s.dot, &s.evaluation])
            .any(|&x| x >= MODULUS)
    {
        return Err(error("invalid Qwen3 output statement"));
    }
    let mut bytes = b"qwen3/head/projection/v1".to_vec();
    bytes.resize(32, 0);
    framed(s.session, &mut bytes);
    bytes.extend(s.position.to_le_bytes());
    bytes.extend(s.winner.to_le_bytes());
    for &x in s.vocabulary {
        bytes.extend(x.to_le_bytes());
    }
    Ok(bytes)
}

fn rounded_dot(dot: u128) -> Result<i64> {
    let negative = dot > MODULUS / 2;
    let magnitude = if negative { MODULUS - dot } else { dot };
    // 1024 products of a signed Q14 activation below 2^28 and an i16 weight.
    if magnitude >= 1 << 53 {
        return Err(error("Qwen3 output dot product outside integer bounds"));
    }
    let rounded = ((magnitude + 8192) / 16384) as i64;
    Ok(if negative { -rounded } else { rounded })
}

fn upper_logit(score: i64) -> i64 {
    16384 * score + 8192 - i64::from(score >= 0)
}

fn signed_field(x: i64) -> VerifyField {
    let magnitude = VerifyField(x.unsigned_abs().into());
    if x < 0 {
        VerifyField(0) - magnitude
    } else {
        magnitude
    }
}

impl Qwen3<'_> {
    /// Batch the chosen dot product and an evaluation over the full vocabulary.
    /// The remaining claim is an evaluation of the final normalized hidden row.
    pub fn reduce_head(
        &self,
        trace: &QwenTrace,
        output: usize,
        session: &[u8],
        vocabulary: &[u128],
    ) -> Result<HeadReduction> {
        let _pool = Pool::enter();
        let position = *trace
            .positions
            .get(output)
            .ok_or_else(|| error("invalid Qwen3 output position"))?;
        let winner = *trace
            .selected
            .get(output)
            .ok_or_else(|| error("invalid Qwen3 selected token"))?;
        let preamble = head_preamble(&HeadStatement {
            session,
            position,
            winner,
            vocabulary,
            dot: 0,
            evaluation: 0,
        })?;
        let device = &self.metal.device;
        let alloc = |words| Buffer::new(device, words);
        let mut public = alloc(preamble.len() / 4)?;
        public.upload(
            &preamble
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&word| u32::from_le_bytes(word))
                .collect::<Vec<_>>(),
        );
        let eql = verify_eq(
            &vocabulary
                .iter()
                .copied()
                .map(VerifyField)
                .collect::<Vec<_>>(),
        );
        let mut vocab_eq = alloc(4 * QWEN_VOCAB)?;
        vocab_eq.upload(
            &eql[..QWEN_VOCAB]
                .iter()
                .flat_map(|a| scalar_words(a.0))
                .collect::<Vec<_>>(),
        );
        let tiles = QWEN_VOCAB.div_ceil(256);
        let contractions = alloc(4 * QWEN_WIDTH * tiles)?;
        let inputs = alloc(4 * QWEN_WIDTH)?;
        let matrices = alloc(8 * QWEN_WIDTH)?;
        let claims = alloc(8)?;
        let duplex = alloc(58)?;
        let mixing = alloc(12)?;
        let scratch = alloc(4 * QWEN_WIDTH)?;
        let partials = alloc(8 * (QWEN_WIDTH / 2).div_ceil(LANES))?;
        let records = alloc(8 * 10)?;
        let mut status = alloc(1)?;
        status.upload(&[0]);
        let batch = Batch::new(self.metal)?;
        batch.dispatch(
            73,
            &[&self.embed, &vocab_eq, &contractions],
            [QWEN_VOCAB as u32],
            8 * tiles,
            LANES,
        );
        batch.dispatch(
            74,
            &[
                &trace.head,
                &self.embed,
                &contractions,
                &matrices,
                &inputs,
                &claims,
            ],
            [tiles as u32, position, winner],
            1,
            LANES,
        );
        batch.dispatch(
            70,
            &[&public, &claims, &mixing, &duplex, &status],
            [(preamble.len() / 8) as u32, 2],
            1,
            1,
        );
        batch.dispatch(66, &[&matrices, &mixing, &scratch], [1024, 2], 8, LANES);
        record_model_sumcheck(
            &batch,
            [&inputs, &scratch],
            [&partials, &duplex, &records, &status],
            QWEN_WIDTH,
            1,
        );
        batch.finish()?;
        if status.read()[0] != 0 {
            return Err(error("Qwen3 output challenge rejection"));
        }
        let claims = claims.read();
        let evaluation = scalar_from_words(&claims[..4]);
        let dot = scalar_from_words(&claims[4..]);
        let mut proof: Vec<_> = records
            .read()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        proof.extend(
            inputs
                .read_prefix(4)
                .iter()
                .flat_map(|word| word.to_le_bytes()),
        );
        let mut reader = head_transcript(&preamble, evaluation, dot, &proof);
        reader.challenges(3)?;
        let (_, point) = read_model_sumcheck(&mut reader, VerifyField(0), 10)?;
        let input = ActivationClaim {
            channels: point.into_iter().map(|r| r.0).collect(),
            value: reader.value()?.0,
        };
        Ok(HeadReduction {
            position,
            winner,
            dot,
            evaluation,
            proof,
            input,
        })
    }
}

fn head_transcript<'a>(
    preamble: &[u8],
    evaluation: u128,
    dot: u128,
    proof: &'a [u8],
) -> AkitaReader<'a> {
    let mut reader = AkitaReader::new(proof);
    reader.bytes(preamble);
    reader.bytes(&evaluation.to_le_bytes());
    reader.bytes(&dot.to_le_bytes());
    reader
}

fn read_model_sumcheck(
    reader: &mut AkitaReader<'_>,
    mut claim: VerifyField,
    rounds: usize,
) -> Result<(VerifyField, Vec<VerifyField>)> {
    let mut point = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let c = reader.value()?;
        let q = reader.value()?;
        let r = reader.challenges(1)?[0];
        claim = c + r * (claim - c - c - q + r * q);
        point.push(r);
    }
    Ok((claim, point))
}

fn read_cubic_sumcheck(
    reader: &mut AkitaReader<'_>,
    mut claim: VerifyField,
    rounds: usize,
) -> Result<(VerifyField, Vec<VerifyField>)> {
    let mut point = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let c = reader.value()?;
        let q = reader.value()?;
        let cubic = reader.value()?;
        let r = reader.challenges(1)?[0];
        claim = c + r * (claim - c - c - q - cubic + r * (q + r * cubic));
        point.push(r);
    }
    Ok((claim, point))
}

fn record_cubic_sumcheck(
    batch: &Batch<'_>,
    product: &Buffer,
    work: [&Buffer; 5],
    domain: usize,
    terms: u32,
) {
    let [partials, duplex, proof, points, status] = work;
    for round in 0..domain.ilog2() {
        let count = domain >> (round + 1);
        let groups = count.div_ceil(LANES);
        let dims = [round, count as u32, groups as u32, terms];
        batch.dispatch(78, &[product, partials], dims, groups, LANES);
        if count > 2048 {
            batch.dispatch(
                100,
                &[partials, duplex, proof, points, status],
                dims,
                1,
                LANES,
            );
            batch.dispatch(101, &[product, points], dims, groups, LANES);
        } else {
            batch.dispatch(
                79,
                &[product, partials, duplex, proof, points, status],
                dims,
                1,
                LANES,
            );
        }
    }
}

fn record_model_sumcheck(
    batch: &Batch<'_>,
    operands: [&Buffer; 2],
    work: [&Buffer; 4],
    domain: usize,
    terms: u32,
) {
    let [x, y] = operands;
    let [partials, duplex, proof, status] = work;
    for round in 0..domain.ilog2() {
        let count = domain >> (round + 1);
        let groups = count.div_ceil(LANES);
        let dims = [round, count as u32, groups as u32, terms];
        batch.dispatch(67, &[x, y, partials], dims, groups, LANES);
        batch.dispatch(68, &[partials, duplex, proof, status], dims, 1, LANES);
        batch.dispatch(69, &[x, y, duplex], dims, groups, LANES);
    }
}

/// One 1024-channel RMSNorm, with an optional claim from another consumer
/// of its input row. The output claim comes from an already bound proof.
pub struct NormStatement<'a> {
    pub session: &'a [u8],
    pub position: u32,
    /// None selects the model's final RMSNorm. Some selects the RMSNorm
    /// immediately before that layer's MLP.
    pub layer: Option<usize>,
    pub output: &'a ActivationClaim,
    pub input_claim: Option<&'a ActivationClaim>,
}

pub struct NormReduction {
    pub remainder: u128,
    pub squares: u128,
    pub proof: Vec<u8>,
}

fn norm_preamble(s: &NormStatement<'_>) -> Result<Vec<u8>> {
    if s.session.len() > 1 << 20
        || s.position >= 2048
        || s.layer.is_some_and(|layer| layer >= QWEN_LAYERS)
        || std::iter::once(s.output).chain(s.input_claim).any(|a| {
            a.channels.len() != 10 || a.channels.iter().chain([&a.value]).any(|&x| x >= MODULUS)
        })
    {
        return Err(error("invalid Qwen3 normalization statement"));
    }
    let mut bytes = b"qwen3/rms-norm/v2".to_vec();
    bytes.resize(32, 0);
    framed(s.session, &mut bytes);
    bytes.extend(u64::from(s.position).to_le_bytes());
    bytes.extend((s.layer.map_or(0, |layer| layer + 1) as u64).to_le_bytes());
    bytes.extend(u64::from(s.input_claim.is_some()).to_le_bytes());
    for &x in s
        .output
        .channels
        .iter()
        .chain(s.input_claim.into_iter().flat_map(|a| &a.channels))
    {
        bytes.extend(x.to_le_bytes());
    }
    Ok(bytes)
}

fn final_norm_denominator(squares: u128) -> u128 {
    (((squares + 512) / 1024) + 268).isqrt()
}

impl Qwen3<'_> {
    /// Combine the normalization relation, its squared norm, and a
    /// second evaluation of the same input row in one Sumcheck.
    pub fn reduce_final_norm(
        &self,
        trace: &QwenTrace,
        s: &NormStatement<'_>,
    ) -> Result<NormReduction> {
        let last = &trace.residuals[QWEN_LAYERS];
        if s.layer.is_some() || s.position as usize >= last.words / QWEN_WIDTH {
            return Err(error("invalid Qwen3 final normalization position"));
        }
        self.reduce_norm_row(s, [last, &trace.head, &self.norm], s.position)
    }

    pub fn reduce_norm(
        &self,
        replay: &LayerReplay<'_>,
        s: &NormStatement<'_>,
    ) -> Result<NormReduction> {
        let layer = s
            .layer
            .ok_or_else(|| error("missing Qwen3 normalization layer"))?;
        replay.ensure(&self.embed.object, layer, s.position)?;
        self.reduce_norm_row(
            s,
            [
                &replay.mid,
                &replay.columns.mlp_hidden,
                &self.layers[layer].mlp_norm,
            ],
            0,
        )
    }

    fn reduce_norm_row(
        &self,
        s: &NormStatement<'_>,
        row: [&Buffer; 3],
        row_offset: u32,
    ) -> Result<NormReduction> {
        let _pool = Pool::enter();
        let preamble = norm_preamble(s)?;
        let [residual, normalized, weights] = row;
        let device = &self.metal.device;
        let alloc = |words| Buffer::new(device, words);
        let mut public = alloc(preamble.len() / 4)?;
        public.upload(
            &preamble
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&word| u32::from_le_bytes(word))
                .collect::<Vec<_>>(),
        );
        let eq = |claim: &ActivationClaim| {
            verify_eq(
                &claim
                    .channels
                    .iter()
                    .copied()
                    .map(VerifyField)
                    .collect::<Vec<_>>(),
            )
        };
        let mut factors = eq(s.output);
        match s.input_claim {
            Some(known) => factors.extend(eq(known)),
            None => factors.resize(2 * QWEN_WIDTH, VerifyField(0)),
        }
        let mut anchor = alloc(8 * QWEN_WIDTH)?;
        anchor.upload(
            &factors
                .into_iter()
                .flat_map(|x| scalar_words(x.0))
                .collect::<Vec<_>>(),
        );
        let inputs = alloc(4 * QWEN_WIDTH)?;
        let matrices = alloc(12 * QWEN_WIDTH)?;
        let claims = alloc(16)?;
        let duplex = alloc(58)?;
        let mixing = alloc(12)?;
        let scratch = alloc(4 * QWEN_WIDTH)?;
        let partials = alloc(8 * (QWEN_WIDTH / 2).div_ceil(LANES))?;
        let records = alloc(8 * 10)?;
        let mut status = alloc(1)?;
        status.upload(&[0]);
        let batch = Batch::new(self.metal)?;
        let status = &status;
        batch.dispatch(
            75,
            &[
                residual, normalized, weights, &anchor, &inputs, &matrices, &claims,
            ],
            [row_offset],
            1,
            LANES,
        );
        batch.dispatch(
            70,
            &[&public, &claims, &mixing, &duplex, status],
            [(preamble.len() / 8) as u32, 4],
            1,
            1,
        );
        batch.dispatch(66, &[&matrices, &mixing, &scratch], [1024, 3], 8, LANES);
        record_model_sumcheck(
            &batch,
            [&inputs, &scratch],
            [&partials, &duplex, &records, status],
            QWEN_WIDTH,
            1,
        );
        batch.finish()?;
        let claims = claims.read();
        if status.read()[0] != 0
            || scalar_from_words(&claims[..4]) != s.output.value
            || scalar_from_words(&claims[12..]) != s.input_claim.map_or(0, |a| a.value)
        {
            return Err(error("Qwen3 normalization replay or evaluation mismatch"));
        }
        let mut proof: Vec<_> = records
            .read()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        proof.extend(
            inputs
                .read_prefix(4)
                .iter()
                .flat_map(|word| word.to_le_bytes()),
        );
        Ok(NormReduction {
            remainder: scalar_from_words(&claims[4..8]),
            squares: scalar_from_words(&claims[8..12]),
            proof,
        })
    }
}

/// One of the two residual producers in a Transformer layer.
#[derive(Clone, Copy)]
pub enum ResidualBranch {
    Mlp,
    Attention,
}

impl ResidualBranch {
    fn width(self) -> usize {
        match self {
            Self::Mlp => QWEN_MLP,
            Self::Attention => 2048,
        }
    }

    fn tensor(self) -> &'static str {
        match self {
            Self::Mlp => "mlp.down_proj",
            Self::Attention => "self_attn.o_proj",
        }
    }
}

/// Output evaluation supplied by the consumer of the given residual row.
pub struct LayerStatement<'a> {
    pub session: &'a [u8],
    pub layer: usize,
    pub position: u32,
    pub branch: ResidualBranch,
    pub output: &'a ActivationClaim,
}

pub struct LayerReduction {
    pub residual: u128,
    pub remainder: u128,
    pub proof: Vec<u8>,
}

pub struct LayerClaims {
    pub residual: ActivationClaim,
    pub input: ActivationClaim,
}

const LAYER_DOMAIN: usize = 4096;
const LAYER_ROUNDS: usize = LAYER_DOMAIN.ilog2() as usize;

fn layer_preamble(s: &LayerStatement<'_>) -> Result<Vec<u8>> {
    if s.layer >= QWEN_LAYERS
        || s.position >= 2048
        || s.session.len() > 1 << 20
        || s.output.channels.len() != 10
        || s.output
            .channels
            .iter()
            .chain([&s.output.value])
            .any(|&x| x >= MODULUS)
    {
        return Err(error("invalid Qwen3 residual statement"));
    }
    let mut bytes = b"qwen3/layer/residual/v2".to_vec();
    bytes.resize(32, 0);
    framed(s.session, &mut bytes);
    for v in [
        s.layer as u64,
        u64::from(s.position),
        s.branch.width() as u64,
    ] {
        bytes.extend(v.to_le_bytes());
    }
    for &coordinate in &s.output.channels {
        bytes.extend(coordinate.to_le_bytes());
    }
    Ok(bytes)
}

impl Qwen3<'_> {
    /// Consume either the model-layer output or the post-attention residual.
    pub fn reduce_layer(
        &self,
        replay: &LayerReplay<'_>,
        s: &LayerStatement<'_>,
    ) -> Result<LayerReduction> {
        let _pool = Pool::enter();
        let preamble = layer_preamble(s)?;
        replay.ensure(&self.embed.object, s.layer, s.position)?;
        let work = &replay.work;
        let layer = &self.layers[s.layer];
        let alloc = |words| Buffer::new(&self.metal.device, words);
        let mut public = alloc(preamble.len() / 4)?;
        public.upload(
            &preamble
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&word| u32::from_le_bytes(word))
                .collect::<Vec<_>>(),
        );
        let mut anchor = alloc(4 * QWEN_WIDTH)?;
        anchor.upload(
            &verify_eq(
                &s.output
                    .channels
                    .iter()
                    .copied()
                    .map(VerifyField)
                    .collect::<Vec<_>>(),
            )
            .into_iter()
            .flat_map(|x| scalar_words(x.0))
            .collect::<Vec<_>>(),
        );
        let width = s.branch.width();
        let domain = width.next_power_of_two();
        let inputs = alloc(4 * domain)?;
        let matrix = alloc(4 * domain)?;
        let claims = alloc(12)?;
        let duplex = alloc(58)?;
        let mixing = alloc(12)?;
        let partials = alloc(8 * (domain / 2).div_ceil(LANES))?;
        let records = alloc(8 * domain.ilog2() as usize)?;
        let status = &work.projection.status;
        let batch = Batch::new(self.metal)?;
        let start = s.position as usize * QWEN_WIDTH;
        let (operands, offsets) = match s.branch {
            ResidualBranch::Mlp => (
                [&replay.mid, replay.after, &work.gate, &layer.down],
                [0, start],
            ),
            ResidualBranch::Attention => (
                [
                    replay.before,
                    &replay.mid,
                    &work.attention,
                    &layer.attention_out,
                ],
                [start, 0],
            ),
        };
        let [parent, output, projection, weights] = operands;
        batch.dispatch(
            64,
            &[weights, &anchor, &matrix],
            [width as u32, 1024, 0, 1],
            width.div_ceil(LANES),
            LANES,
        );
        batch.dispatch_at(
            76,
            &[
                parent, output, projection, &anchor, &inputs, &matrix, &claims,
            ],
            [0, width as u32, domain as u32],
            1,
            LANES,
            &offsets,
        );
        batch.dispatch(
            70,
            &[&public, &claims, &mixing, &duplex, status],
            [(preamble.len() / 8) as u32, 3],
            1,
            1,
        );
        record_model_sumcheck(
            &batch,
            [&inputs, &matrix],
            [&partials, &duplex, &records, status],
            domain,
            1,
        );
        batch.finish()?;
        let claims = claims.read();
        if status.read()[0] != 0 || scalar_from_words(&claims[..4]) != s.output.value {
            return Err(error("Qwen3 residual replay or output mismatch"));
        }
        let mut proof: Vec<_> = records
            .read()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        proof.extend(
            inputs
                .read_prefix(4)
                .iter()
                .flat_map(|word| word.to_le_bytes()),
        );
        Ok(LayerReduction {
            residual: scalar_from_words(&claims[4..8]),
            remainder: scalar_from_words(&claims[8..]),
            proof,
        })
    }
}

/// Evaluation of the gated product carried by the layer's down projection.
pub struct MlpStatement<'a> {
    pub layer: usize,
    pub position: u32,
    pub session: &'a [u8],
    pub output: &'a ActivationClaim,
}

pub struct MlpReduction {
    pub remainder: u128,
    pub proof: Vec<u8>,
}

pub struct MlpClaims {
    pub normalized: ActivationClaim,
    pub gate: ActivationClaim,
    pub silu: ActivationClaim,
    pub projection_remainders: [u128; 2],
}

fn mlp_preamble(s: &MlpStatement<'_>) -> Result<Vec<u8>> {
    if s.layer >= QWEN_LAYERS
        || s.position >= 2048
        || s.session.len() > 1 << 20
        || s.output.channels.len() != LAYER_ROUNDS
        || s.output
            .channels
            .iter()
            .chain([&s.output.value])
            .any(|&x| x >= MODULUS)
    {
        return Err(error("invalid Qwen3 MLP statement"));
    }
    let mut preamble = b"qwen3/mlp/gated-product/v1".to_vec();
    preamble.resize(32, 0);
    framed(s.session, &mut preamble);
    preamble.extend((s.layer as u64).to_le_bytes());
    preamble.extend(u64::from(s.position).to_le_bytes());
    for &coordinate in &s.output.channels {
        preamble.extend(coordinate.to_le_bytes());
    }
    Ok(preamble)
}

impl Qwen3<'_> {
    /// Reduce the product and both input projections in one Metal submission.
    pub fn reduce_mlp(
        &self,
        replay: &LayerReplay<'_>,
        s: &MlpStatement<'_>,
    ) -> Result<MlpReduction> {
        let _pool = Pool::enter();
        let preamble = mlp_preamble(s)?;
        replay.ensure(&self.embed.object, s.layer, s.position)?;
        let work = &replay.work;
        let layer = &self.layers[s.layer];
        let [raw, mapped] = &replay.columns.mlp;
        let alloc = |words| Buffer::new(&self.metal.device, words);
        let mut public = alloc(preamble.len() / 4)?;
        public.upload(
            &preamble
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&word| u32::from_le_bytes(word))
                .collect::<Vec<_>>(),
        );
        let mut anchor = alloc(4 * LAYER_DOMAIN)?;
        anchor.upload(
            &verify_eq(
                &s.output
                    .channels
                    .iter()
                    .copied()
                    .map(VerifyField)
                    .collect::<Vec<_>>(),
            )
            .into_iter()
            .flat_map(|x| scalar_words(x.0))
            .collect::<Vec<_>>(),
        );
        let product = alloc(12 * LAYER_DOMAIN)?;
        let initial = alloc(8)?;
        let transition = alloc(20)?;
        let duplex = alloc(58)?;
        let mixing = alloc(12)?;
        let partials = alloc(12 * (LAYER_DOMAIN / 2).div_ceil(LANES))?;
        let challenges = alloc(4 * LAYER_ROUNDS)?;
        let cubic = alloc(12 * LAYER_ROUNDS)?;
        let eq = alloc(4 * LAYER_DOMAIN)?;
        let input = alloc(4 * QWEN_WIDTH)?;
        let matrices = alloc(8 * QWEN_WIDTH)?;
        let scratch = alloc(4 * QWEN_WIDTH)?;
        let quadratic = alloc(8 * 10)?;
        let batch = Batch::new(self.metal)?;
        batch.dispatch(
            77,
            &[&work.gate, &work.up, mapped, &anchor, &product, &initial],
            [0],
            1,
            LANES,
        );
        batch.dispatch(
            70,
            &[&public, &initial, &mixing, &duplex, &work.projection.status],
            [(preamble.len() / 8) as u32, 2],
            1,
            1,
        );
        record_cubic_sumcheck(
            &batch,
            &product,
            [
                &partials,
                &duplex,
                &cubic,
                &challenges,
                &work.projection.status,
            ],
            LAYER_DOMAIN,
            3,
        );
        batch.dispatch(
            80,
            &[&challenges, &eq],
            [LAYER_DOMAIN as u32],
            LAYER_DOMAIN.div_ceil(LANES),
            LANES,
        );
        for (i, weight) in [&layer.gate, &layer.up].into_iter().enumerate() {
            batch.dispatch(
                64,
                &[weight, &eq, &matrices],
                [1024, 3072, i as u32, 1],
                8,
                LANES,
            );
        }
        batch.dispatch(
            81,
            &[
                &replay.columns.mlp_hidden,
                raw,
                &eq,
                &product,
                &matrices,
                &input,
                &transition,
            ],
            [0],
            1,
            LANES,
        );
        batch.dispatch(
            82,
            &[&transition, &duplex, &mixing, &work.projection.status],
            [5],
            1,
            1,
        );
        batch.dispatch(66, &[&matrices, &mixing, &scratch], [1024, 2], 8, LANES);
        record_model_sumcheck(
            &batch,
            [&input, &scratch],
            [&partials, &duplex, &quadratic, &work.projection.status],
            QWEN_WIDTH,
            1,
        );
        batch.finish()?;
        let initial = initial.read();
        if work.projection.status.read()[0] != 0
            || scalar_from_words(&initial[..4]) != s.output.value
        {
            return Err(error("Qwen3 MLP replay or output mismatch"));
        }
        let mut proof: Vec<_> = [cubic, transition, quadratic]
            .into_iter()
            .flat_map(|b| b.read().into_iter().flat_map(u32::to_le_bytes))
            .collect();
        proof.extend(input.read_prefix(4).iter().flat_map(|w| w.to_le_bytes()));
        Ok(MlpReduction {
            remainder: scalar_from_words(&initial[4..]),
            proof,
        })
    }
}

/// Evaluation of one causal row before its attention output projection.
pub struct AttentionStatement<'a> {
    pub layer: usize,
    pub position: u32,
    pub session: &'a [u8],
    pub output: &'a ActivationClaim,
}

pub struct AttentionReduction {
    pub denominators: [u128; 16],
    pub remainder: u128,
    pub proof: Vec<u8>,
}

pub struct AttentionClaims {
    pub values: ActivationClaim,
    pub exponential: ActivationClaim,
    /// Scores use the same key/head evaluation point as exponential.
    pub scores: u128,
    pub score_remainder: u128,
    pub query: ActivationClaim,
    pub key: ActivationClaim,
}

fn inverse(value: VerifyField) -> VerifyField {
    (0..128).rev().fold(VerifyField(1), |power, bit| {
        let square = power * power;
        if (MODULUS - 2) >> bit & 1 == 1 {
            square * value
        } else {
            square
        }
    })
}

fn attention_preamble(s: &AttentionStatement<'_>) -> Result<Vec<u8>> {
    if s.layer >= QWEN_LAYERS
        || s.position >= 2048
        || s.session.len() > 1 << 20
        || s.output.channels.len() != 11
        || s.output
            .channels
            .iter()
            .chain([&s.output.value])
            .any(|&x| x >= MODULUS)
    {
        return Err(error("invalid Qwen3 attention statement"));
    }
    let mut bytes = b"qwen3/attention/value/v2".to_vec();
    bytes.resize(32, 0);
    framed(s.session, &mut bytes);
    bytes.extend((s.layer as u64).to_le_bytes());
    bytes.extend(u64::from(s.position).to_le_bytes());
    for &coordinate in &s.output.channels {
        bytes.extend(coordinate.to_le_bytes());
    }
    Ok(bytes)
}

impl Qwen3<'_> {
    /// Reduce the rounded weighted value at one query row. The verifier
    /// receives claims for the exponential table outputs, scores and V.
    pub fn reduce_attention(
        &self,
        replay: &LayerReplay<'_>,
        s: &AttentionStatement<'_>,
    ) -> Result<AttentionReduction> {
        let _pool = Pool::enter();
        let preamble = attention_preamble(s)?;
        replay.ensure(&self.embed.object, s.layer, s.position)?;
        let work = &replay.work;
        let rows = work.projection.rows;
        let alloc = |words| Buffer::new(&self.metal.device, words);
        let mut public = alloc(preamble.len() / 4)?;
        public.upload(
            &preamble
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&word| u32::from_le_bytes(word))
                .collect::<Vec<_>>(),
        );
        let mut factors = alloc(4 * (128 + 16))?;
        let point: Vec<_> = s.output.channels.iter().copied().map(VerifyField).collect();
        factors.upload(
            &verify_eq(&point[..7])
                .into_iter()
                .chain(verify_eq(&point[7..]))
                .flat_map(|x| scalar_words(x.0))
                .collect::<Vec<_>>(),
        );
        let keys = rows.next_power_of_two();
        let domain = keys * 16;
        let rounds = domain.ilog2() as usize;
        let product = alloc(16 * domain)?;
        let partials = alloc(12 * (domain.max(2048) / 2).div_ceil(LANES))?;
        let initial = alloc(4 * 18)?;
        let raw = alloc(domain)?;
        let scales = alloc(4 * 16)?;
        let duplex = alloc(58)?;
        let mixing = alloc(12)?;
        let proof = alloc(12 * rounds)?;
        let challenges = alloc(4 * rounds)?;
        let score = alloc(4)?;
        let key_eq = alloc(4 * keys)?;
        let score_product = alloc(12 * 2048)?;
        let transition = alloc(16)?;
        let score_rounds = alloc(12 * 11)?;
        let score_point = alloc(4 * 11)?;
        let batch = Batch::new(self.metal)?;
        batch.dispatch(
            83,
            &[&work.scores, &self.exp, &factors, &raw, &scales, &initial],
            [s.position, keys as u32],
            16,
            LANES,
        );
        batch.dispatch(
            84,
            &[&raw, &work.v, &factors, &scales, &product],
            [rows as u32, keys as u32],
            domain.div_ceil(LANES),
            LANES,
        );
        batch.dispatch(
            85,
            &[&work.attention, &product, &factors, &initial],
            [s.position, domain as u32],
            1,
            LANES,
        );
        batch.dispatch(
            70,
            &[&public, &initial, &mixing, &duplex, &work.projection.status],
            [(preamble.len() / 8) as u32, 18],
            1,
            1,
        );
        batch.dispatch(
            91,
            &[&mixing, &duplex, &product, &work.projection.status],
            [keys as u32],
            1,
            LANES,
        );
        record_cubic_sumcheck(
            &batch,
            &product,
            [
                &partials,
                &duplex,
                &proof,
                &challenges,
                &work.projection.status,
            ],
            domain,
            4,
        );
        batch.dispatch(
            86,
            &[&work.scores, &challenges, &score],
            [rows as u32, domain as u32],
            1,
            LANES,
        );
        batch.dispatch(
            80,
            &[&challenges, &key_eq],
            [keys as u32],
            keys.div_ceil(LANES),
            LANES,
        );
        batch.dispatch(
            87,
            &[
                &work.projection.q,
                &work.projection.k,
                &challenges,
                &key_eq,
                &score_product,
            ],
            [s.position, keys.ilog2()],
            2048 / LANES,
            LANES,
        );
        batch.dispatch(
            88,
            &[&score_product, &product, &score, &transition],
            [2048],
            1,
            LANES,
        );
        batch.dispatch(
            82,
            &[&transition, &duplex, &mixing, &work.projection.status],
            [4],
            1,
            1,
        );
        record_cubic_sumcheck(
            &batch,
            &score_product,
            [
                &partials,
                &duplex,
                &score_rounds,
                &score_point,
                &work.projection.status,
            ],
            2048,
            3,
        );
        batch.finish()?;
        let claims = initial.read();
        if work.projection.status.read()[0] != 0
            || scalar_from_words(&claims[..4]) != s.output.value
        {
            return Err(error("Qwen3 attention replay or output mismatch"));
        }
        let remainder = scalar_from_words(&claims[4..8]);
        let denominators =
            std::array::from_fn(|i| scalar_from_words(&claims[8 + 4 * i..12 + 4 * i]));
        let mut proof: Vec<_> = [proof, transition, score_rounds]
            .into_iter()
            .flat_map(|buffer| buffer.read().into_iter().flat_map(u32::to_le_bytes))
            .collect();
        proof.extend(
            score_product
                .read_prefix(8)
                .iter()
                .flat_map(|word| word.to_le_bytes()),
        );
        Ok(AttentionReduction {
            denominators,
            remainder,
            proof,
        })
    }
}

/// Two Q/K claims at the same causal prefix, with their own feature and head points.
pub struct QkStatement<'a> {
    pub layer: usize,
    pub position: u32,
    pub session: &'a [u8],
    pub query: &'a ActivationClaim,
    pub key: &'a ActivationClaim,
}

pub struct RotaryReduction {
    pub remainder: [u128; 2],
    pub proof: [Vec<u8>; 2],
}

fn qk_preamble(s: &QkStatement<'_>, key: bool, domain: &[u8]) -> Result<Vec<u8>> {
    if s.layer >= QWEN_LAYERS
        || s.position >= 2048
        || s.session.len() > 1 << 20
        || s.query.channels.len() != 11
        || s.key.channels.len() != rotary_shape(s.position, true).ilog2() as usize
    {
        return Err(error("invalid Qwen3 query and key statement shape"));
    }
    let claim = if key { s.key } else { s.query };
    if claim
        .channels
        .iter()
        .chain([&claim.value])
        .any(|&x| x >= MODULUS)
    {
        return Err(error("noncanonical Qwen3 query and key claim"));
    }
    let mut bytes = domain.to_vec();
    bytes.resize(32, 0);
    framed(s.session, &mut bytes);
    for x in [s.layer as u64, u64::from(s.position), u64::from(key)] {
        bytes.extend(x.to_le_bytes());
    }
    for &x in &claim.channels {
        bytes.extend(x.to_le_bytes());
    }
    Ok(bytes)
}

fn rotary_shape(position: u32, key: bool) -> usize {
    if key {
        (position as usize + 1).next_power_of_two() * 1024
    } else {
        2048
    }
}

struct RotaryWork {
    preamble: Buffer,
    factors: Buffer,
    domain: usize,
    keys: usize,
    operands: [Buffer; 2],
    partials: Buffer,
    claims: Buffer,
    duplex: Buffer,
    mixing: Buffer,
    proof: Buffer,
}

impl RotaryWork {
    fn new(metal: &Metal, s: &QkStatement<'_>, key: bool) -> Result<Self> {
        let preamble = qk_preamble(s, key, b"qwen3/rotary/v1")?;
        let alloc = |words| Buffer::new(&metal.device, words);
        let mut public = alloc(preamble.len() / 4)?;
        public.upload(
            &preamble
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&word| u32::from_le_bytes(word))
                .collect::<Vec<_>>(),
        );
        let domain = rotary_shape(s.position, key);
        let keys = if key { domain / 1024 } else { 1 };
        let point = if key { s.key } else { s.query };
        let point = point
            .channels
            .iter()
            .copied()
            .map(VerifyField)
            .collect::<Vec<_>>();
        let split = 7 + keys.ilog2() as usize;
        let weights: Vec<_> = [&point[..7], &point[7..split], &point[split..]]
            .into_iter()
            .flat_map(verify_eq)
            .flat_map(|w| scalar_words(w.0))
            .collect();
        let mut factors = alloc(weights.len())?;
        factors.upload(&weights);
        if factors.words != 4 * (128 + keys + if key { 8 } else { 16 }) {
            return Err(error("invalid Qwen3 rotary factors"));
        }
        Ok(Self {
            preamble: public,
            factors,
            domain,
            keys,
            operands: [alloc(4 * domain)?, alloc(4 * domain)?],
            partials: alloc(8 * domain.div_ceil(LANES))?,
            claims: alloc(8)?,
            duplex: alloc(58)?,
            mixing: alloc(12)?,
            proof: alloc(8 * domain.ilog2() as usize)?,
        })
    }

    fn record(&self, batch: &Batch<'_>, replay: &LayerReplay<'_>, key: bool) {
        let work = &replay.work.projection;
        let source = &replay.columns.rotary[usize::from(key)];
        let groups = self.domain.div_ceil(LANES);
        let [x, w] = &self.operands;
        batch.dispatch(
            89,
            &[source, &work.rope, &self.factors, x, w, &self.partials],
            [replay.position, self.keys as u32, u32::from(key)],
            groups,
            LANES,
        );
        batch.dispatch(
            90,
            &[&self.partials, &self.claims],
            [groups as u32],
            1,
            LANES,
        );
        batch.dispatch(
            70,
            &[
                &self.preamble,
                &self.claims,
                &self.mixing,
                &self.duplex,
                &work.status,
            ],
            [(self.preamble.words / 2) as u32, 2],
            1,
            1,
        );
        record_model_sumcheck(
            batch,
            [x, w],
            [&self.partials, &self.duplex, &self.proof, &work.status],
            self.domain,
            1,
        );
    }

    fn finish(self, output: &ActivationClaim) -> Result<(u128, Vec<u8>)> {
        let claims = self.claims.read();
        if scalar_from_words(&claims[..4]) != output.value {
            return Err(error("Qwen3 rotary output evaluation mismatch"));
        }
        let mut proof: Vec<_> = self
            .proof
            .read()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        proof.extend(
            self.operands[0]
                .read_prefix(4)
                .iter()
                .flat_map(|w| w.to_le_bytes()),
        );
        Ok((scalar_from_words(&claims[4..]), proof))
    }
}

impl Qwen3<'_> {
    /// Share one Q/K replay, then close both linear rotary reductions on Metal.
    pub fn reduce_rope(
        &self,
        replay: &LayerReplay<'_>,
        s: &QkStatement<'_>,
    ) -> Result<RotaryReduction> {
        let _pool = Pool::enter();
        let query = RotaryWork::new(self.metal, s, false)?;
        let key = RotaryWork::new(self.metal, s, true)?;
        replay.ensure(&self.embed.object, s.layer, s.position)?;
        let work = &replay.work.projection;
        let batch = Batch::new(self.metal)?;
        query.record(&batch, replay, false);
        key.record(&batch, replay, true);
        batch.finish()?;
        if work.status.read()[0] != 0 {
            return Err(error("Qwen3 rotary replay or challenge rejection"));
        }
        let (a, ap) = query.finish(s.query)?;
        let (b, bp) = key.finish(s.key)?;
        Ok(RotaryReduction {
            remainder: [a, b],
            proof: [ap, bp],
        })
    }
}

pub struct HeadNormReduction {
    pub remainder: [u128; 2],
    pub squares: [Vec<u64>; 2],
    pub proof: [Vec<u8>; 2],
}

pub struct AttentionNormStatement<'a> {
    pub layer: usize,
    pub position: u32,
    pub session: &'a [u8],
    pub normalized: &'a ActivationClaim,
    pub residual: &'a ActivationClaim,
}

pub struct PrefixNormReduction {
    pub remainder: u128,
    pub squares: Vec<u128>,
    pub proof: Vec<u8>,
}

impl AttentionNormStatement<'_> {
    fn preamble(&self) -> Result<Vec<u8>> {
        if self.position >= 2048 || self.layer >= QWEN_LAYERS || self.session.len() > 1 << 20 {
            return Err(error("invalid Qwen3 attention normalization dimensions"));
        }
        let bits = (self.position + 1).next_power_of_two().ilog2() as usize;
        let mut public = b"qwen3/attention-rms/v1".to_vec();
        public.resize(32, 0);
        framed(self.session, &mut public);
        public.extend((self.layer as u64).to_le_bytes());
        public.extend(u64::from(self.position).to_le_bytes());
        for (claim, dim) in [(self.normalized, 10 + bits), (self.residual, 10)] {
            if claim.channels.len() != dim
                || claim
                    .channels
                    .iter()
                    .chain([&claim.value])
                    .any(|&v| v >= MODULUS)
            {
                return Err(error("invalid Qwen3 attention normalization claim"));
            }
            for &r in &claim.channels {
                public.extend(r.to_le_bytes());
            }
        }
        Ok(public)
    }
}

struct GroupedNormWork {
    shape: [u32; 4],
    preamble: Buffer,
    anchor: Buffer,
    claims: Buffer,
    divisors: Buffer,
    denominators: Buffer,
    row_claims: Buffer,
    duplex: Buffer,
    mixing: Buffer,
    operands: Buffer,
    partials: Buffer,
    points: Buffer,
    proof: Buffer,
}

impl GroupedNormWork {
    fn head(metal: &Metal, statement: &QkStatement<'_>, key: bool) -> Result<Self> {
        let preamble = qk_preamble(statement, key, b"qwen3/head-rms/v1")?;
        let (rows, heads, point) = if key {
            (statement.position as usize + 1, 8, statement.key)
        } else {
            (1, 16, statement.query)
        };
        Self::new(metal, &preamble, [rows, heads, 128], point, None)
    }

    fn new(
        metal: &Metal,
        preamble: &[u8],
        [rows, heads, width]: [usize; 3],
        point: &ActivationClaim,
        skip: Option<&ActivationClaim>,
    ) -> Result<Self> {
        let alloc = |words| Buffer::new(&metal.device, words);
        let mut public = alloc(preamble.len() / 4)?;
        public.upload(
            &preamble
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&x| u32::from_le_bytes(x))
                .collect::<Vec<_>>(),
        );
        let padded = rows.next_power_of_two();
        let blocks = padded * heads;
        let bits = width.ilog2() as usize;
        let coordinates = point
            .channels
            .iter()
            .copied()
            .map(VerifyField)
            .collect::<Vec<_>>();
        let mut initial = vec![0; 4 * (2 + usize::from(skip.is_some()) + blocks)];
        let mut skip_eq = Vec::new();
        if let Some(skip) = skip {
            initial[8..12].copy_from_slice(&scalar_words(skip.value));
            skip_eq = verify_eq(
                &skip
                    .channels
                    .iter()
                    .copied()
                    .map(VerifyField)
                    .collect::<Vec<_>>(),
            );
        }
        let mut claims = alloc(initial.len())?;
        claims.upload(&initial);
        let mut anchor = alloc(4 * (width + blocks + skip_eq.len()))?;
        anchor.upload(
            &verify_eq(&coordinates[..bits])
                .into_iter()
                .chain(verify_eq(&coordinates[bits..]))
                .chain(skip_eq)
                .flat_map(|a| scalar_words(a.0))
                .collect::<Vec<_>>(),
        );
        let domain = width * blocks;
        let rounds = domain.ilog2() as usize;
        Ok(Self {
            shape: [rows as u32, padded as u32, heads as u32, width as u32],
            preamble: public,
            anchor,
            claims,
            divisors: alloc(blocks)?,
            denominators: alloc(4 * blocks)?,
            row_claims: alloc(8 * blocks)?,
            duplex: alloc(58)?,
            mixing: alloc(12)?,
            operands: alloc(16 * domain)?,
            partials: alloc(12 * (domain / 2).div_ceil(LANES))?,
            points: alloc(4 * rounds)?,
            proof: alloc(12 * rounds)?,
        })
    }

    fn record(
        &self,
        batch: &Batch<'_>,
        status: &Buffer,
        raw: &Buffer,
        norm: &Buffer,
        weights: &Buffer,
    ) {
        let blocks = (self.shape[1] * self.shape[2]) as usize;

        batch.dispatch(
            97,
            &[
                raw,
                norm,
                weights,
                &self.anchor,
                &self.claims,
                &self.divisors,
                &self.row_claims,
            ],
            self.shape,
            blocks,
            LANES,
        );
        batch.dispatch(
            102,
            &[&self.divisors, &self.denominators],
            [blocks as u32],
            blocks.div_ceil(LANES),
            LANES,
        );
        batch.dispatch(
            98,
            &[&self.row_claims, &self.denominators, &self.claims],
            [blocks as u32],
            1,
            LANES,
        );
        batch.dispatch(
            70,
            &[
                &self.preamble,
                &self.claims,
                &self.mixing,
                &self.duplex,
                status,
            ],
            [
                (self.preamble.words / 2) as u32,
                (self.claims.words / 4) as u32,
            ],
            1,
            1,
        );
        batch.dispatch(
            99,
            &[
                raw,
                weights,
                &self.anchor,
                &self.denominators,
                &self.mixing,
                &self.operands,
            ],
            self.shape,
            blocks,
            LANES,
        );
        record_cubic_sumcheck(
            batch,
            &self.operands,
            [
                &self.partials,
                &self.duplex,
                &self.proof,
                &self.points,
                status,
            ],
            blocks * self.shape[3] as usize,
            4,
        );
    }

    fn finish(self, output: &ActivationClaim) -> Result<PrefixNormReduction> {
        let claims = self.claims.read();
        if scalar_from_words(&claims[..4]) != output.value {
            return Err(error("Qwen3 head normalization output mismatch"));
        }
        let offset = if self.shape[3] == 1024 { 12 } else { 8 };
        let squares = claims[offset..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| scalar_from_words(x))
            .collect();
        let mut proof: Vec<_> = self
            .proof
            .read()
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        proof.extend(
            self.operands
                .read_prefix(4)
                .iter()
                .flat_map(|word| word.to_le_bytes()),
        );
        Ok(PrefixNormReduction {
            remainder: scalar_from_words(&claims[4..8]),
            squares,
            proof,
        })
    }
}

impl Qwen3<'_> {
    pub fn reduce_attention_norm(
        &self,
        replay: &LayerReplay<'_>,
        s: &AttentionNormStatement<'_>,
    ) -> Result<PrefixNormReduction> {
        let _pool = Pool::enter();
        replay.ensure(&self.embed.object, s.layer, s.position)?;
        let work = GroupedNormWork::new(
            self.metal,
            &s.preamble()?,
            [s.position as usize + 1, 1, QWEN_WIDTH],
            s.normalized,
            Some(s.residual),
        )?;
        let batch = Batch::new(self.metal)?;
        let scratch = &replay.work.projection;
        work.record(
            &batch,
            &scratch.status,
            replay.before,
            &scratch.hidden,
            &self.layers[s.layer].attention_norm,
        );
        batch.finish()?;
        if scratch.status.read()[0] != 0 {
            return Err(error("Qwen3 attention normalization challenge rejection"));
        }
        work.finish(s.normalized)
    }

    pub fn reduce_head_norm(
        &self,
        replay: &LayerReplay<'_>,
        s: &QkStatement<'_>,
    ) -> Result<HeadNormReduction> {
        let _pool = Pool::enter();
        replay.ensure(&self.embed.object, s.layer, s.position)?;
        let query = GroupedNormWork::head(self.metal, s, false)?;
        let key = GroupedNormWork::head(self.metal, s, true)?;
        let layer = &self.layers[s.layer];
        let batch = Batch::new(self.metal)?;
        query.record(
            &batch,
            &replay.work.projection.status,
            &replay.columns.raw_qk[0],
            &replay.columns.rotary[0],
            &layer.q_norm,
        );
        key.record(
            &batch,
            &replay.work.projection.status,
            &replay.columns.raw_qk[1],
            &replay.columns.rotary[1],
            &layer.k_norm,
        );
        batch.finish()?;
        if replay.work.projection.status.read()[0] != 0 {
            return Err(error("Qwen3 head normalization challenge rejection"));
        }
        let q = query.finish(s.query)?;
        let k = key.finish(s.key)?;
        Ok(HeadNormReduction {
            remainder: [q.remainder, k.remainder],
            squares: [
                q.squares.into_iter().map(|v| v as u64).collect(),
                k.squares.into_iter().map(|v| v as u64).collect(),
            ],
            proof: [q.proof, k.proof],
        })
    }
}

fn norm_inverses(squares: &[u128], width: u128) -> Vec<VerifyField> {
    let divisors = squares
        .iter()
        .map(|&s| VerifyField(((s + width / 2) / width + 268).isqrt()))
        .collect::<Vec<_>>();
    let mut products = Vec::with_capacity(divisors.len());
    let mut total = VerifyField(1);
    for &d in &divisors {
        products.push(total);
        total *= d;
    }
    let mut reciprocal = inverse(total);
    for (p, d) in products.iter_mut().zip(divisors).rev() {
        *p *= reciprocal;
        reciprocal *= d;
    }
    products
}

/// CPU access to the public Qwen3 checkpoint for proof reductions.
pub struct QwenVerifier {
    file: WeightFile,
}

impl QwenVerifier {
    pub fn new(path: &std::path::Path) -> Result<Self> {
        let file = WeightFile::open(path)?;
        file.check_qwen_head()?;
        Ok(Self { file })
    }

    /// Verify the full-vocabulary linear reduction against the public weights.
    /// The returned input and slack are consumed by the normalization and
    /// greedy comparison proofs respectively.
    pub fn verify_head(&self, s: &HeadStatement<'_>, proof: &[u8]) -> Result<HeadClaim> {
        let preamble = head_preamble(s)?;
        let score = rounded_dot(s.dot)?;
        if proof.len() != 21 * 16 {
            return Err(error("Qwen3 output proof length"));
        }
        let mut reader = head_transcript(&preamble, s.evaluation, s.dot, proof);
        let beta = reader.challenges(3)?;
        let initial = beta[0] * VerifyField(s.evaluation) + beta[1] * VerifyField(s.dot);
        let (claim, point) = read_model_sumcheck(&mut reader, initial, 10)?;
        let activation = reader.value()?;
        let features = verify_eq(&point);
        let vocabulary = verify_eq(
            &s.vocabulary
                .iter()
                .copied()
                .map(VerifyField)
                .collect::<Vec<_>>(),
        );
        let winner = s.winner as usize;
        let mut row = VerifyField(0);
        let mut dot = VerifyField(0);
        self.file.quantized(
            "model.embed_tokens.weight",
            &[QWEN_VOCAB, QWEN_WIDTH],
            |index, w| {
                let feature = index % QWEN_WIDTH;
                row += features[feature] * signed_field(i64::from(qwen_weight(w)?));
                if feature == QWEN_WIDTH - 1 {
                    let token = index / QWEN_WIDTH;
                    let coefficient = beta[0] * vocabulary[token]
                        + if token == winner {
                            beta[1]
                        } else {
                            VerifyField(0)
                        };
                    dot += coefficient * row;
                    row = VerifyField(0);
                }
                Ok(())
            },
        )?;
        if claim != activation * dot {
            return Err(error("Qwen3 output terminal identity"));
        }
        let (earlier, rest) = vocabulary[..QWEN_VOCAB].split_at(winner);
        let mass = |weights: &[VerifyField]| {
            weights
                .iter()
                .copied()
                .fold(VerifyField(0), |sum, value| sum + value)
        };
        let slack = signed_field(upper_logit(score - 1)) * mass(earlier)
            + signed_field(upper_logit(score)) * mass(rest)
            - VerifyField(s.evaluation);
        Ok(HeadClaim {
            input: ActivationClaim {
                channels: point.into_iter().map(|r| r.0).collect(),
                value: activation.0,
            },
            slack: slack.0,
            score,
        })
    }

    pub fn verify_norm(&self, s: &NormStatement<'_>, p: &NormReduction) -> Result<ActivationClaim> {
        let preamble = norm_preamble(s)?;
        if p.proof.len() != 21 * 16 || p.remainder >= MODULUS || p.squares >= 1 << 66 {
            return Err(error("invalid Qwen3 normalization proof shape"));
        }
        let mut reader = AkitaReader::new(&p.proof);
        reader.bytes(&preamble);
        let known = s.input_claim.map_or(0, |x| x.value);
        for claim in [s.output.value, p.remainder, p.squares, known] {
            reader.bytes(&claim.to_le_bytes());
        }
        let beta = reader.challenges(3)?;
        let denominator = VerifyField(final_norm_denominator(p.squares));
        let initial = beta[0]
            * (denominator * VerifyField(s.output.value) + VerifyField(p.remainder))
            + beta[1] * VerifyField(p.squares)
            + beta[2] * VerifyField(known);
        let (claim, point) = read_model_sumcheck(&mut reader, initial, 10)?;
        let residual = reader.value()?;
        let eq = |a: &ActivationClaim| {
            verify_eq(
                &a.channels
                    .iter()
                    .copied()
                    .map(VerifyField)
                    .collect::<Vec<_>>(),
            )
        };
        let query = eq(s.output);
        let point_eq = verify_eq(&point);
        let mut weight = VerifyField(0);
        let tensor = s.layer.map_or_else(
            || "model.norm.weight".to_owned(),
            |n| format!("model.layers.{n}.post_attention_layernorm.weight"),
        );
        self.file.quantized(&tensor, &[QWEN_WIDTH], |i, w| {
            weight += signed_field(i64::from(w)) * query[i] * point_eq[i];
            Ok(())
        })?;
        let shared = s
            .input_claim
            .map_or(VerifyField(0), |a| verify_dot(&eq(a), &point_eq));
        if claim != residual * (beta[0] * weight + beta[1] * residual + beta[2] * shared) {
            return Err(error("Qwen3 normalization terminal identity"));
        }
        Ok(ActivationClaim {
            channels: point.into_iter().map(|x| x.0).collect(),
            value: residual.0,
        })
    }

    /// Close a layer-zero residual claim against the public input token.
    pub fn verify_embedding(&self, token: u32, claim: &ActivationClaim) -> Result<()> {
        self.verify_embeddings(&[token], claim)
    }

    pub fn verify_embeddings(&self, tokens: &[u32], claim: &ActivationClaim) -> Result<()> {
        if tokens.is_empty()
            || tokens.len() > 2048
            || tokens.iter().any(|&t| t as usize >= QWEN_VOCAB)
            || claim.channels.len() != 10 + tokens.len().next_power_of_two().ilog2() as usize
            || claim
                .channels
                .iter()
                .chain([&claim.value])
                .any(|&v| v >= MODULUS)
        {
            return Err(error("invalid Qwen3 embedding claim"));
        }
        let point: Vec<_> = claim.channels.iter().copied().map(VerifyField).collect();
        let weights = verify_eq(&point[..10]);
        let rows = verify_eq(&point[10..]);
        let mut expected = VerifyField(0);
        for (&token, scale) in tokens.iter().zip(rows) {
            let first = token as usize * QWEN_WIDTH;
            let mut row = VerifyField(0);
            self.file.quantized_range(
                "model.embed_tokens.weight",
                &[QWEN_VOCAB, QWEN_WIDTH],
                first..first + QWEN_WIDTH,
                |i, weight| {
                    row += weights[i - first] * signed_field(i64::from(qwen_weight(weight)?));
                    Ok(())
                },
            )?;
            expected += row * scale;
        }
        if expected.0 != claim.value {
            return Err(error("Qwen3 public embedding mismatch"));
        }
        Ok(())
    }

    /// Verify the public rotations and return Q and K evaluations before RoPE.
    /// Verify all grouped squared norms and reduce to the raw Q/K projection claims.
    pub fn verify_head_norm(
        &self,
        s: &QkStatement<'_>,
        p: &HeadNormReduction,
    ) -> Result<[ActivationClaim; 2]> {
        let verify = |key: bool| -> Result<ActivationClaim> {
            let public = qk_preamble(s, key, b"qwen3/head-rms/v1")?;
            let index = usize::from(key);
            let heads = if key { 8 } else { 16 };
            let rows = if key { s.position as usize + 1 } else { 1 };
            let parameter = if key { "k_norm" } else { "q_norm" };
            let tensor = format!("model.layers.{}.self_attn.{parameter}.weight", s.layer);
            self.verify_grouped_norm(
                &public,
                [rows, heads, 128],
                if key { s.key } else { s.query },
                None,
                &tensor,
                p.remainder[index],
                &p.squares[index]
                    .iter()
                    .copied()
                    .map(u128::from)
                    .collect::<Vec<_>>(),
                &p.proof[index],
            )
        };
        Ok([verify(false)?, verify(true)?])
    }

    pub fn verify_attention_norm(
        &self,
        s: &AttentionNormStatement<'_>,
        p: &PrefixNormReduction,
    ) -> Result<ActivationClaim> {
        self.verify_grouped_norm(
            &s.preamble()?,
            [s.position as usize + 1, 1, QWEN_WIDTH],
            s.normalized,
            Some(s.residual),
            &format!("model.layers.{}.input_layernorm.weight", s.layer),
            p.remainder,
            &p.squares,
            &p.proof,
        )
    }

    fn verify_grouped_norm(
        &self,
        public: &[u8],
        [rows, heads, width]: [usize; 3],
        claim: &ActivationClaim,
        skip: Option<&ActivationClaim>,
        tensor: &str,
        remainder: u128,
        squares: &[u128],
        proof: &[u8],
    ) -> Result<ActivationClaim> {
        let padded = rows.next_power_of_two();
        let blocks = padded * heads;
        let bits = width.ilog2() as usize;
        let rounds = (blocks * width).ilog2() as usize;
        if squares.len() != blocks
            || remainder >= MODULUS
            || proof.len() != 48 * rounds + 16
            || squares
                .iter()
                .enumerate()
                .any(|(i, &v)| v >= 1 << (56 + bits) || (i % padded >= rows && v != 0))
        {
            return Err(error("invalid Qwen3 head normalization proof shape"));
        }
        let mut reader = head_transcript(&public, claim.value, remainder, proof);
        if let Some(skip) = skip {
            reader.bytes(&skip.value.to_le_bytes());
        }
        for &sum in squares {
            reader.bytes(&u128::from(sum).to_le_bytes());
        }
        let beta = reader.challenges(3)?;
        let (rho, gamma) = (beta[0], beta[1]);
        let mut power = rho;
        let mut total = VerifyField(claim.value) + VerifyField(remainder);
        if let Some(skip) = skip {
            total += beta[2] * VerifyField(skip.value);
        }
        for &sum in squares {
            total += power * VerifyField(u128::from(sum));
            power *= gamma;
        }
        let (expected, point) = read_cubic_sumcheck(&mut reader, total, rounds)?;
        let input = reader.value()?;
        let anchor: Vec<_> = claim.channels.iter().copied().map(VerifyField).collect();
        let feat_a = verify_eq(&anchor[..bits]);
        let feat_b = verify_eq(&point[..bits]);
        let mut features = VerifyField(0);
        self.file.quantized(tensor, &[width], |i, w| {
            features += feat_a[i] * feat_b[i] * signed_field(i64::from(w));
            Ok(())
        })?;
        let row_a = verify_eq(&anchor[bits..]);
        let row_b = verify_eq(&point[bits..]);
        let inverses = norm_inverses(squares, width as u128);
        let mut linear = row_a.iter().zip(&row_b).zip(inverses).enumerate().fold(
            VerifyField(0),
            |sum, (i, ((a, b), inverse))| {
                sum + if i % padded < rows {
                    *a * *b * inverse
                } else {
                    VerifyField(0)
                }
            },
        ) * features;
        if let Some(skip) = skip {
            let anchor = skip
                .channels
                .iter()
                .copied()
                .map(VerifyField)
                .collect::<Vec<_>>();
            linear += beta[2] * row_b[rows - 1] * verify_dot(&verify_eq(&anchor), &feat_b);
        }
        let mut gamma_power = gamma;
        let variance = point[bits..].iter().fold(rho, |value, &r| {
            let term = VerifyField(1) - r + r * gamma_power;
            gamma_power *= gamma_power;
            value * term
        });
        if expected != input * (input * variance + linear) {
            return Err(error("Qwen3 head normalization terminal identity"));
        }
        Ok(ActivationClaim {
            channels: point.into_iter().map(|r| r.0).collect(),
            value: input.0,
        })
    }

    pub fn verify_rope(
        &self,
        s: &QkStatement<'_>,
        reduction: &RotaryReduction,
    ) -> Result<[ActivationClaim; 2]> {
        let verify = |key: bool| -> Result<ActivationClaim> {
            let preamble = qk_preamble(s, key, b"qwen3/rotary/v1")?;
            let i = usize::from(key);
            let remainder = reduction.remainder[i];
            let proof = &reduction.proof[i];
            let old = if key { s.key } else { s.query };
            let domain = rotary_shape(s.position, key);
            let rounds = domain.ilog2() as usize;
            if remainder >= MODULUS || proof.len() != 32 * rounds + 16 {
                return Err(error("invalid Qwen3 rotary proof shape"));
            }
            let mut reader = head_transcript(&preamble, old.value, remainder, proof);
            reader.challenges(3)?;
            let initial = VerifyField(16384) * VerifyField(old.value) + VerifyField(remainder);
            let (claim, point) = read_model_sumcheck(&mut reader, initial, rounds)?;
            let input = reader.value()?;
            let old: Vec<_> = old.channels.iter().copied().map(VerifyField).collect();
            let key_bits = if key { rounds - 10 } else { 0 };
            let split = 7 + key_bits;
            let head = verify_dot(&verify_eq(&old[split..]), &verify_eq(&point[split..]));
            let a = verify_eq(&old[..7]);
            let b = verify_eq(&point[..7]);
            let token_a = verify_eq(&old[7..split]);
            let token_b = verify_eq(&point[7..split]);
            let mut weight = VerifyField(0);
            let positions = if key {
                0..s.position as usize + 1
            } else {
                s.position as usize..s.position as usize + 1
            };
            for (j, pos) in positions.enumerate() {
                let mut sub = VerifyField(0);
                for c in 0..64 {
                    let [cos, sin] = qwen_rotation(pos, c).map(|x| signed_field(i64::from(x)));
                    let lo = a[c] * cos + a[c + 64] * sin;
                    let hi = a[c + 64] * cos - a[c] * sin;
                    sub += b[c] * lo + b[c + 64] * hi;
                }
                weight += token_a[j] * token_b[j] * sub;
            }
            if claim != input * weight * head {
                return Err(error("Qwen3 rotary terminal identity"));
            }
            Ok(ActivationClaim {
                channels: point.into_iter().map(|r| r.0).collect(),
                value: input.0,
            })
        };
        Ok([verify(false)?, verify(true)?])
    }

    pub fn verify_attention(
        &self,
        s: &AttentionStatement<'_>,
        p: &AttentionReduction,
    ) -> Result<AttentionClaims> {
        let public = attention_preamble(s)?;
        let rows = s.position as usize + 1;
        let key_bits = rows.next_power_of_two().ilog2() as usize;
        let rounds = key_bits + 4;
        if p.remainder >= MODULUS
            || p.proof.len() != 48 * (rounds + 11) + 96
            || p.denominators
                .iter()
                .any(|&d| d < 1 << 24 || d > (rows as u128) << 24)
        {
            return Err(error("invalid Qwen3 attention proof shape"));
        }
        let mut reader = AkitaReader::new(&p.proof);
        reader.bytes(&public);
        for v in [s.output.value, p.remainder]
            .into_iter()
            .chain(p.denominators)
        {
            reader.bytes(&v.to_le_bytes());
        }
        let rho = reader.challenges(3)?[0];
        let random_heads: Vec<_> = (0..4)
            .map(|_| reader.challenges(1).map(|r| r[0]))
            .collect::<Result<_>>()?;
        let denominator_eq = verify_eq(&random_heads);
        let denominator_claim = denominator_eq
            .iter()
            .zip(p.denominators)
            .fold(VerifyField(0), |sum, (&w, d)| sum + w * VerifyField(d));
        let (claim, point) = read_cubic_sumcheck(
            &mut reader,
            VerifyField(s.output.value) + VerifyField(p.remainder) + rho * denominator_claim,
            rounds,
        )?;
        let exponential = reader.value()?;
        let values = reader.value()?;
        let scores = reader.value()?;
        let score_remainder = reader.value()?;
        reader.challenges(3)?;
        let (qk, qk_point) = read_cubic_sumcheck(
            &mut reader,
            VerifyField(16384 * 16384) * scores + score_remainder,
            11,
        )?;
        let query = reader.value()?;
        let key = reader.value()?;
        let qk_scale =
            point[key_bits..]
                .iter()
                .zip(&qk_point[7..])
                .fold(VerifyField(1448), |w, (&a, &r)| {
                    let ar = a * r;
                    w * (VerifyField(1) - a - r + ar + ar)
                });
        if qk != query * key * qk_scale {
            return Err(error("Qwen3 attention score terminal identity"));
        }

        let public_heads = s.output.channels[7..]
            .iter()
            .copied()
            .map(VerifyField)
            .collect::<Vec<_>>();
        let chosen = verify_eq(&public_heads);
        let head_eq = verify_eq(&point[key_bits..]);
        let denominator_weight = verify_dot(&denominator_eq, &head_eq);
        let scale = chosen
            .into_iter()
            .zip(head_eq)
            .zip(p.denominators)
            .fold(VerifyField(0), |sum, ((a, w), d)| {
                sum + a * w * inverse(VerifyField(d))
            });
        if claim != exponential * (values * scale + rho * denominator_weight) {
            return Err(error("Qwen3 attention value terminal identity"));
        }
        let channels = point.iter().map(|x| x.0).collect();
        let value_point = s.output.channels[..7]
            .iter()
            .copied()
            .chain(
                point[..key_bits]
                    .iter()
                    .chain(&point[key_bits + 1..])
                    .map(|x| x.0),
            )
            .collect();
        Ok(AttentionClaims {
            exponential: ActivationClaim {
                channels,
                value: exponential.0,
            },
            values: ActivationClaim {
                channels: value_point,
                value: values.0,
            },
            scores: scores.0,
            score_remainder: score_remainder.0,
            query: ActivationClaim {
                channels: qk_point.iter().map(|r| r.0).collect(),
                value: query.0,
            },
            key: ActivationClaim {
                channels: qk_point[..7]
                    .iter()
                    .chain(&point[..key_bits])
                    .chain(&qk_point[8..])
                    .map(|r| r.0)
                    .collect(),
                value: key.0,
            },
        })
    }

    pub fn verify_mlp(&self, s: &MlpStatement<'_>, p: &MlpReduction) -> Result<MlpClaims> {
        let public = mlp_preamble(s)?;
        if p.remainder >= MODULUS || p.proof.len() != 48 * LAYER_ROUNDS + 16 * 5 + 32 * 10 + 16 {
            return Err(error("invalid Qwen3 MLP proof shape"));
        }
        let mut reader = AkitaReader::new(&p.proof);
        reader.bytes(&public);
        reader.bytes(&s.output.value.to_le_bytes());
        reader.bytes(&p.remainder.to_le_bytes());
        reader.challenges(3)?;
        let scale = VerifyField(16384);
        let initial = scale * VerifyField(s.output.value) + VerifyField(p.remainder);
        let (claim, product_point) = read_cubic_sumcheck(&mut reader, initial, LAYER_ROUNDS)?;
        let gate = reader.value()?;
        let up = reader.value()?;
        let silu = reader.value()?;
        let gate_remainder = reader.value()?;
        let up_remainder = reader.value()?;
        let eq =
            s.output
                .channels
                .iter()
                .zip(&product_point)
                .fold(VerifyField(1), |value, (&a, &r)| {
                    let a = VerifyField(a);
                    let ar = a * r;
                    value * (VerifyField(1) - a - r + ar + ar)
                });
        if claim != eq * up * silu {
            return Err(error("Qwen3 gated product terminal identity"));
        }
        let beta = reader.challenges(3)?;
        let claim =
            beta[0] * (scale * gate + gate_remainder) + beta[1] * (scale * up + up_remainder);
        let (claim, hidden_point) = read_model_sumcheck(&mut reader, claim, 10)?;
        let hidden = reader.value()?;
        let left = verify_eq(&hidden_point);
        let right = verify_eq(&product_point);
        let mut weight = VerifyField(0);
        for (i, name) in ["gate_proj", "up_proj"].into_iter().enumerate() {
            let name = format!("model.layers.{}.mlp.{name}.weight", s.layer);
            let mut row = VerifyField(0);
            self.file
                .quantized(&name, &[QWEN_MLP, QWEN_WIDTH], |j, x| {
                    let c = j % QWEN_WIDTH;
                    row += signed_field(i64::from(qwen_weight(x)?)) * left[c];
                    if c == QWEN_WIDTH - 1 {
                        weight += beta[i] * right[j / QWEN_WIDTH] * row;
                        row = VerifyField(0);
                    }
                    Ok(())
                })?;
        }
        if claim != hidden * weight {
            return Err(error("Qwen3 MLP input projection terminal identity"));
        }
        let channels: Vec<_> = product_point.into_iter().map(|r| r.0).collect();
        Ok(MlpClaims {
            normalized: ActivationClaim {
                channels: hidden_point.into_iter().map(|r| r.0).collect(),
                value: hidden.0,
            },
            gate: ActivationClaim {
                channels: channels.clone(),
                value: gate.0,
            },
            silu: ActivationClaim {
                channels,
                value: silu.0,
            },
            projection_remainders: [gate_remainder.0, up_remainder.0],
        })
    }

    pub fn verify_layer(&self, s: &LayerStatement<'_>, p: &LayerReduction) -> Result<LayerClaims> {
        let preamble = layer_preamble(s)?;
        let width = s.branch.width();
        let rounds = width.next_power_of_two().ilog2() as usize;
        let scalars = [s.output.value, p.residual, p.remainder];
        if p.proof.len() != 32 * rounds + 16 || scalars.iter().any(|&x| x >= MODULUS) {
            return Err(error("invalid Qwen3 residual proof shape"));
        }
        let mut reader = AkitaReader::new(&p.proof);
        reader.bytes(&preamble);
        for x in scalars {
            reader.bytes(&x.to_le_bytes());
        }
        reader.challenges(3)?;
        let [output, residual, remainder] = scalars.map(VerifyField);
        let initial = VerifyField(16384) * (output - residual) + remainder;
        let (claim, point) = read_model_sumcheck(&mut reader, initial, rounds)?;
        let input = reader.value()?;
        let rows = verify_eq(
            &s.output
                .channels
                .iter()
                .copied()
                .map(VerifyField)
                .collect::<Vec<_>>(),
        );
        let cols = verify_eq(&point);
        let tensor = format!("model.layers.{}.{}.weight", s.layer, s.branch.tensor());
        let mut weight = VerifyField(0);
        let mut row = VerifyField(0);
        self.file.quantized(&tensor, &[QWEN_WIDTH, width], |i, w| {
            row += cols[i % width] * signed_field(i64::from(qwen_weight(w)?));
            if i % width == width - 1 {
                weight += rows[i / width] * row;
                row = VerifyField(0);
            }
            Ok(())
        })?;
        if claim != weight * input {
            return Err(error("Qwen3 residual terminal identity"));
        }
        Ok(LayerClaims {
            residual: ActivationClaim {
                channels: s.output.channels.clone(),
                value: p.residual,
            },
            input: ActivationClaim {
                channels: point.into_iter().map(|r| r.0).collect(),
                value: input.0,
            },
        })
    }

    /// Check the QKV product reduction and return its one remaining activation
    /// evaluation. The remainder, rounded output and returned activation
    /// are claims of the enclosing protocol.
    pub fn verify_qkv(
        &self,
        statement: &QkvStatement<'_>,
        proof: &[u8],
    ) -> Result<ActivationClaim> {
        let preamble = projection_preamble(statement)?;
        let rounds = 10 + qkv_token_bits(statement.position);
        if proof.len() != rounds * 32 + 16 {
            return Err(error("invalid QKV projection proof length"));
        }
        let mut reader = AkitaReader::new(proof);
        reader.bytes(&preamble);
        let beta = reader.challenges(3)?;
        let q = VerifyField(16384);
        let initial = (0..3).fold(VerifyField(0), |sum, i| {
            sum + beta[i]
                * (q * VerifyField(statement.rounded[i]) + VerifyField(statement.remainder[i]))
        });
        let (claim, point) = read_model_sumcheck(&mut reader, initial, rounds)?;
        let activation = reader.value()?;
        let inner = verify_eq(&point[..10]);
        let tokens = verify_eq(&point[10..]);
        let mut weights = VerifyField(0);
        for (i, (tensor, width)) in [("q_proj", 2048), ("k_proj", 1024), ("v_proj", 1024)]
            .into_iter()
            .enumerate()
        {
            let channels: Vec<_> = statement.channels[i]
                .iter()
                .copied()
                .map(VerifyField)
                .collect();
            let channels = verify_eq(&channels);
            let old = verify_eq(
                &statement.tokens[i]
                    .iter()
                    .copied()
                    .map(VerifyField)
                    .collect::<Vec<_>>(),
            );
            let factor = beta[i] * verify_dot(&old, &tokens);
            let name = format!("model.layers.{}.self_attn.{tensor}.weight", statement.layer);
            let mut row = VerifyField(0);
            self.file
                .quantized(&name, &[width, QWEN_WIDTH], |index, x| {
                    let x = qwen_weight(x)?;
                    let coefficient = index % QWEN_WIDTH;
                    let term = VerifyField(u128::from(x.unsigned_abs())) * inner[coefficient];
                    if x < 0 {
                        row -= term;
                    } else {
                        row += term;
                    }
                    if coefficient == QWEN_WIDTH - 1 {
                        weights += factor * channels[index / QWEN_WIDTH] * row;
                        row = VerifyField(0);
                    }
                    Ok(())
                })?;
        }
        if !reader.proof.is_empty() || claim != activation * weights {
            return Err(error("invalid QKV projection proof"));
        }
        Ok(ActivationClaim {
            channels: point.into_iter().map(|x| x.0).collect(),
            value: activation.0,
        })
    }
}
