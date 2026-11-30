//! Token-axis Sumcheck for Qwen3 model relations on Apple GPUs.
use std::{
    ffi::{c_char, c_void, CString},
    ptr,
};

pub const MODULUS: u128 = u128::MAX - 0xffffa7f6;
fn add(x: u128, y: u128) -> u128 {
    if x >= MODULUS - y {
        x - (MODULUS - y)
    } else {
        x + y
    }
}
fn sub(x: u128, y: u128) -> u128 {
    if x >= y {
        x - y
    } else {
        MODULUS - (y - x)
    }
}
fn mul(mut x: u128, mut y: u128) -> u128 {
    let mut sum = 0;
    while y != 0 {
        if y & 1 != 0 {
            sum = add(sum, x)
        }
        x = add(x, x);
        y >>= 1;
    }
    sum
}

type Id = *mut c_void;
#[link(name = "Metal", kind = "framework")]
extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}
#[link(name = "Foundation", kind = "framework")]
extern "C" {}
#[link(name = "objc")]
extern "C" {
    fn objc_msgSend();
    fn sel_registerName(name: *const c_char) -> Id;
    fn objc_getClass(name: *const c_char) -> Id;
    fn objc_autoreleasePoolPush() -> Id;
    fn objc_autoreleasePoolPop(pool: Id);
    fn objc_release(obj: Id);
    fn CC_SHA256(data: *const u8, len: u32, out: *mut u8) -> *mut u8;
}
macro_rules! msg { ($obj:expr,$name:literal,$ret:ty $(,$v:expr=>$t:ty)*) => {{
    let f:unsafe extern "C" fn(Id,Id $(,$t)*)->$ret=std::mem::transmute(objc_msgSend as *const ());
    f($obj,sel_registerName(concat!($name,"\0").as_ptr().cast()) $(,$v)*)
}}}
struct Owned(Id);
impl Owned {
    fn new(id: Id) -> Result<Self, String> {
        if id.is_null() {
            Err("Metal object creation failed".into())
        } else {
            Ok(Self(id))
        }
    }
}
impl Drop for Owned {
    fn drop(&mut self) {
        unsafe { objc_release(self.0) }
    }
}
struct Pool(Id);
impl Pool {
    fn new() -> Self {
        Self(unsafe { objc_autoreleasePoolPush() })
    }
}
impl Drop for Pool {
    fn drop(&mut self) {
        unsafe { objc_autoreleasePoolPop(self.0) }
    }
}
unsafe fn string(text: &str) -> Id {
    let c = CString::new(text).unwrap();
    msg!(objc_getClass(c"NSString".as_ptr()),"stringWithUTF8String:",Id,c.as_ptr()=>*const c_char)
}
unsafe fn metal_result(id: Id, err: Id) -> Result<Owned, String> {
    if id.is_null() && !err.is_null() {
        let s = msg!(err, "localizedDescription", Id);
        return Err(
            std::ffi::CStr::from_ptr(msg!(s, "UTF8String", *const c_char))
                .to_string_lossy()
                .into_owned(),
        );
    }
    Owned::new(id)
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Grid(usize, usize, usize);
pub struct Metal {
    device: Owned,
    queue: Owned,
    kernels: [Owned; 37],
}
impl Metal {
    pub fn new() -> Result<Self, String> {
        let _pool = Pool::new();
        unsafe {
            let device = Owned::new(MTLCreateSystemDefaultDevice())?;
            let queue = Owned::new(msg!(device.0, "newCommandQueue", Id))?;
            let mut err: Id = ptr::null_mut();
            let lib = metal_result(
                msg!(device.0,"newLibraryWithSource:options:error:",Id,
                string(include_str!("prover.metal"))=>Id,ptr::null_mut()=>Id,&mut err=>*mut Id),
                err,
            )?;
            let kernel = |name| {
                let f = Owned::new(msg!(lib.0,"newFunctionWithName:",Id,string(name)=>Id))?;
                let mut err: Id = ptr::null_mut();
                metal_result(
                    msg!(device.0,"newComputePipelineStateWithFunction:error:",Id,f.0=>Id,&mut err=>*mut Id),
                    err,
                )
            };
            Ok(Self {
                kernels: [
                    kernel("token_weights")?,
                    kernel("token_sum")?,
                    kernel("token_challenge")?,
                    kernel("token_fold")?,
                    kernel("projection_maps")?,
                    kernel("evaluation_weights")?,
                    kernel("quantize")?,
                    kernel("embed_rows")?,
                    kernel("rms")?,
                    kernel("project_q14")?,
                    kernel("rotate_pair")?,
                    kernel("causal_scores")?,
                    kernel("attend")?,
                    kernel("gated")?,
                    kernel("residual")?,
                    kernel("winner")?,
                    kernel("select_id")?,
                    kernel("head_tile")?,
                    kernel("head_columns")?,
                    kernel("head_bind")?,
                    kernel("head_mix")?,
                    kernel("norm_products")?,
                    kernel("norm_mix")?,
                    kernel("akita_page")?,
                    kernel("akita_inner")?,
                    kernel("akita_digits")?,
                    kernel("akita_outer")?,
                    kernel("akita_compress")?,
                    kernel("akita_open_block")?,
                    kernel("akita_evaluation")?,
                    kernel("greedy_distances")?,
                    kernel("greedy_addresses")?,
                    kernel("digit_histogram")?,
                    kernel("digit_maps")?,
                    kernel("greedy_ring_axis")?,
                    kernel("root_response")?,
                    kernel("root_quotients")?,
                ],
                device,
                queue,
            })
        }
    }
    fn buffer(&self, length: usize) -> Result<Owned, String> {
        unsafe {
            Owned::new(msg!(self.device.0,"newBufferWithLength:options:",Id,length=>usize,0=>usize))
        }
    }
}
impl Owned {
    fn contents(&self) -> *mut u8 {
        unsafe { msg!(self.0, "contents", *mut u8) }
    }
    unsafe fn put<T: Copy>(&self, values: &[T]) {
        ptr::copy_nonoverlapping(
            values.as_ptr().cast(),
            self.contents(),
            std::mem::size_of_val(values),
        );
    }
}
fn hash(bytes: &[u8]) -> [u8; 32] {
    let mut digest = [0; 32];
    unsafe {
        CC_SHA256(
            bytes.as_ptr(),
            bytes.len().try_into().unwrap(),
            digest.as_mut_ptr(),
        );
    }
    digest
}
/// The enclosing protocol supplies a digest binding the public statement and witness commitments.
/// Coordinates are ordered from most to least significant token bit.
pub struct TokenStatement<'a> {
    pub transcript: [u8; 32],
    pub point: &'a [u128],
    pub coefficients: &'a [u128],
    pub value: u128,
}
impl TokenStatement<'_> {
    fn seed(&self) -> Result<[u8; 32], String> {
        if !(1..=12).contains(&self.point.len())
            || self.coefficients.is_empty()
            || self.coefficients.len() > 1024
            || self
                .point
                .iter()
                .chain(self.coefficients)
                .chain([&self.value])
                .any(|&v| v >= MODULUS)
        {
            return Err("invalid token Sumcheck statement".into());
        }
        let mut bytes = b"qwen3/akita/token-product/v1".to_vec();
        bytes.extend(self.transcript);
        for n in [self.point.len(), self.coefficients.len()] {
            bytes.extend((n as u32).to_le_bytes());
        }
        for v in self
            .point
            .iter()
            .chain(self.coefficients)
            .chain([&self.value])
        {
            bytes.extend(v.to_le_bytes());
        }
        Ok(hash(&bytes))
    }
}
pub struct TokenReduction {
    pub rounds: Vec<[u128; 3]>,
    pub evaluations: Vec<u128>,
}
impl Metal {
    unsafe fn dispatch(&self, enc: Id, kernel: usize, bufs: &[&Owned], args: &[u32], grid: Grid) {
        msg!(enc,"setComputePipelineState:",(),self.kernels[kernel].0=>Id);
        for (i, b) in bufs.iter().enumerate() {
            msg!(enc,"setBuffer:offset:atIndex:",(),b.0=>Id,0=>usize,i=>usize);
        }
        msg!(enc,"setBytes:length:atIndex:",(),args.as_ptr()=>*const u32,std::mem::size_of_val(args)=>usize,bufs.len()=>usize);
        msg!(enc,"dispatchThreadgroups:threadsPerThreadgroup:",(),grid=>Grid,Grid(128,1,1)=>Grid);
    }
    // The next reduction can consume random and the folded maps in this encoder.
    unsafe fn record_tokens(
        &self,
        enc: Id,
        [bits, terms]: [usize; 2],
        [data, point, co, digest, proof, random]: [&Owned; 6],
    ) -> Result<(), String> {
        let n = 1usize << bits;
        let eq = self.buffer(16 * (n - 1))?;
        let partial = self.buffer(48 * n / 2)?;
        let dispatch = |k, bufs: &[&Owned], args: &[u32], g| self.dispatch(enc, k, bufs, args, g);
        dispatch(
            0,
            &[point, &eq],
            &[bits as u32],
            Grid((n - 1).div_ceil(128), 1, 1),
        );
        for round in 0..bits {
            let half = n >> (round + 1);
            let dims = [half as u32, n as u32, terms as u32, round as u32];
            dispatch(
                1,
                &[data, co, &eq, &partial],
                &dims,
                Grid(half.div_ceil(128), 1, 1),
            );
            dispatch(2, &[&partial, digest, proof, random], &dims, Grid(1, 1, 1));
            dispatch(
                3,
                &[data, random],
                &dims,
                Grid(half.div_ceil(128), 2 * terms, 1),
            );
        }
        Ok(())
    }
    /// Each product uses two consecutive token maps, padded to the public domain.
    pub fn reduce_tokens(
        &self,
        s: &TokenStatement<'_>,
        maps: &[u128],
    ) -> Result<TokenReduction, String> {
        let seed = s.seed()?;
        let bits = s.point.len();
        let n = 1usize << bits;
        let terms = s.coefficients.len();
        if maps.len() != 2 * terms * n || maps.iter().any(|&v| v >= MODULUS) {
            return Err("invalid token maps".into());
        }
        self.product_sumcheck(s, seed, |_, data| {
            unsafe { data.put(maps) }
            Ok(())
        })
    }
    fn product_sumcheck(
        &self,
        s: &TokenStatement<'_>,
        seed: [u8; 32],
        prepare: impl FnOnce(Id, &Owned) -> Result<(), String>,
    ) -> Result<TokenReduction, String> {
        let bits = s.point.len();
        let terms = s.coefficients.len();
        let n = 1 << bits;
        let _pool = Pool::new();
        let data = self.buffer(32 * terms * n)?;
        let point = self.buffer(16 * bits)?;
        let co = self.buffer(16 * terms)?;
        let digest = self.buffer(32)?;
        let proof = self.buffer(48 * bits)?;
        let random = self.buffer(16 * bits)?;
        unsafe {
            point.put(s.point);
            co.put(s.coefficients);
            digest.put(&seed);
            self.commands(|enc| {
                prepare(enc, &data)?;
                self.record_tokens(
                    enc,
                    [bits, terms],
                    [&data, &point, &co, &digest, &proof, &random],
                )
            })?;
            let rounds = std::slice::from_raw_parts(proof.contents().cast(), bits).to_vec();
            let evaluations = (0..2 * terms)
                .map(|i| data.contents().cast::<u128>().add(i * n).read())
                .collect();
            Ok(TokenReduction {
                rounds,
                evaluations,
            })
        }
    }
}
impl TokenReduction {
    /// Returns the point at which the enclosing protocol must authenticate the maps.
    pub fn verify(&self, s: &TokenStatement<'_>) -> Result<Vec<u128>, String> {
        Ok(self.verify_seed(s, s.seed()?)?.0)
    }
    fn verify_seed(
        &self,
        s: &TokenStatement,
        mut seed: [u8; 32],
    ) -> Result<(Vec<u128>, [u8; 32]), String> {
        let mut claim = s.value;
        let mut point = Vec::with_capacity(s.point.len());
        if self.rounds.len() != s.point.len()
            || self.evaluations.len() != 2 * s.coefficients.len()
            || self
                .rounds
                .iter()
                .flatten()
                .chain(&self.evaluations)
                .any(|&x| x >= MODULUS)
        {
            return Err("invalid token proof shape".into());
        }
        for (&[a, b, c], &p) in self.rounds.iter().zip(s.point) {
            if add(a, mul(p, sub(b, a))) != claim {
                return Err("token round identity".into());
            }
            let mut bytes = [0; 80];
            bytes[..32].copy_from_slice(&seed);
            for (dst, v) in bytes[32..].chunks_exact_mut(16).zip([a, b, c]) {
                dst.copy_from_slice(&v.to_le_bytes())
            }
            seed = hash(&bytes);
            let r = u128::from_le_bytes(seed[..16].try_into().unwrap()) % MODULUS;
            claim = add(a, mul(r, add(sub(b, a), mul(sub(r, 1), c))));
            point.push(r);
        }
        let end = self
            .evaluations
            .chunks_exact(2)
            .zip(s.coefficients)
            .fold(0, |v, (xy, &w)| add(v, mul(w, mul(xy[0], xy[1]))));
        if claim != end {
            return Err("token terminal identity".into());
        }
        Ok((point, seed))
    }
}

#[cfg(test)]
#[path = "../tests/token.rs"]
mod token_tests;

/// Raw dot-product evaluation. For a rounded Q14 output the enclosing
/// relation binds value to 16384 * output + its authenticated remainder.
pub struct Projection<'a> {
    pub transcript: [u8; 32],
    pub tokens: &'a [u128],
    pub outputs: &'a [u128],
    pub rows: usize,
    pub width: usize,
    pub weights: &'a [i16],
    pub value: u128,
}
impl Projection<'_> {
    fn dimensions(&self) -> Result<[usize; 4], String> {
        if !(1..=2048).contains(&self.rows)
            || !(2..=4096).contains(&self.width)
            || self.weights.len() % self.width != 0
        {
            return Err("invalid projection shape".into());
        }
        let outputs = self.weights.len() / self.width;
        if !(1..=151936).contains(&outputs)
            || self.tokens.len() != self.rows.next_power_of_two().ilog2() as usize
            || self.outputs.len() != outputs.next_power_of_two().ilog2() as usize
            || self
                .tokens
                .iter()
                .chain(self.outputs)
                .any(|&v| v >= MODULUS)
        {
            return Err("invalid projection point".into());
        }
        Ok([
            self.rows,
            outputs,
            self.width,
            self.width.next_power_of_two(),
        ])
    }
    fn digest(&self) -> [u8; 32] {
        let mut buf = b"qwen3/akita/projection/v1".to_vec();
        buf.extend(self.transcript);
        for v in [self.rows, self.width, self.weights.len()] {
            buf.extend((v as u64).to_le_bytes())
        }
        for x in self.tokens.iter().chain(self.outputs) {
            buf.extend(x.to_le_bytes())
        }
        hash(&buf)
    }
}
fn weights(point: &[u128]) -> Vec<u128> {
    let mut v = vec![1];
    for &p in point.iter().rev() {
        let n = v.len();
        v.resize(2 * n, 0);
        for j in 0..n {
            let hi = mul(v[j], p);
            v[n + j] = hi;
            v[j] = sub(v[j], hi)
        }
    }
    v
}
impl Metal {
    pub fn reduce_projection(
        &self,
        s: &Projection<'_>,
        input: &[i32],
    ) -> Result<TokenReduction, String> {
        let [rows, outs, width, n] = s.dimensions()?;
        if input.len() != rows * width {
            return Err("invalid projection inputs".into());
        }
        let half = vec![MODULUS / 2 + 1; n.ilog2() as usize];
        let st = TokenStatement {
            transcript: s.digest(),
            point: &half,
            coefficients: &[n as u128],
            value: s.value,
        };
        self.product_sumcheck(&st, st.seed()?, |enc, data| unsafe {
            let x = self.buffer(std::mem::size_of_val(input))?;
            x.put(input);
            let w = self.buffer(std::mem::size_of_val(s.weights))?;
            w.put(s.weights);
            let axis = |p: &[u128], len: usize| -> Result<Owned, String> {
                let point = self.buffer(16 * p.len().max(1))?;
                point.put(p);
                let out = self.buffer(16 * len)?;
                self.dispatch(
                    enc,
                    5,
                    &[&point, &out],
                    &[len as u32, p.len() as u32],
                    Grid(len.div_ceil(128), 1, 1),
                );
                Ok(out)
            };
            let a = axis(s.tokens, rows)?;
            let b = axis(s.outputs, outs)?;
            self.dispatch(
                enc,
                4,
                &[&x, &w, &a, &b, data],
                &[rows as u32, outs as u32, width as u32, n as u32],
                Grid(n.div_ceil(128), 2, 1),
            );
            Ok(())
        })
    }
}
// Evaluate every public i16 row at the same field point. A signed high
// byte contributes -128..127 multiples of 256*r, the low byte 0..255 of r.
fn matrix_evaluations(matrix: &[i16], axis: &[u128]) -> Vec<u128> {
    let width = axis.len();
    let mut rows = vec![0; matrix.len() / width];
    for (j, &r) in axis.iter().enumerate() {
        let mut low = [0u128; 256];
        let mut high = [0u128; 256];
        for i in 1..256 {
            low[i] = add(low[i - 1], r)
        }
        let step = add(low[255], r);
        high[128] = sub(0, mul(step, 128));
        for i in 1..128 {
            high[i] = add(high[i - 1], step);
            high[i + 128] = add(high[i + 127], step)
        }
        for (k, out) in rows.iter_mut().enumerate() {
            let [a, b] = matrix[k * width + j].to_le_bytes();
            *out = add(*out, add(low[a as usize], high[b as usize]));
        }
    }
    rows
}
impl TokenReduction {
    /// Check the public weight evaluation and return the input-channel
    /// point and value. The input token point is exactly s.tokens.
    pub fn verify_projection(&self, s: &Projection<'_>) -> Result<(Vec<u128>, u128), String> {
        let [_, _, width, n] = s.dimensions()?;
        let half = vec![MODULUS / 2 + 1; n.ilog2() as usize];
        let point = self.verify(&TokenStatement {
            transcript: s.digest(),
            point: &half,
            coefficients: &[n as u128],
            value: s.value,
        })?;
        let inputs = weights(&point);
        let mut total = 0;
        for (v, scale) in matrix_evaluations(s.weights, &inputs[..width])
            .into_iter()
            .zip(weights(s.outputs))
        {
            total = add(total, mul(scale, v));
        }
        if self.evaluations[1] != total {
            return Err("projection weight evaluation".into());
        }
        Ok((point, self.evaluations[0]))
    }
}

const WIDTH: usize = 1024;
const VOCAB: usize = 151936;
const LAYERS: usize = 28;

impl Metal {
    fn upload<T: Copy>(&self, v: &[T]) -> Result<Owned, String> {
        let b = self.buffer(std::mem::size_of_val(v))?;
        unsafe { b.put(v) }
        Ok(b)
    }
    fn commands<R>(&self, encode: impl FnOnce(Id) -> Result<R, String>) -> Result<R, String> {
        let _pool = Pool::new();
        unsafe {
            let cb = msg!(self.queue.0, "commandBuffer", Id);
            let enc = msg!(cb, "computeCommandEncoder", Id);
            if enc.is_null() {
                return Err("Metal encoder unavailable".into());
            }
            let result = encode(enc)?;
            msg!(enc, "endEncoding", ());
            msg!(cb, "commit", ());
            msg!(cb, "waitUntilCompleted", ());
            if msg!(cb, "status", usize) != 4 {
                return Err("Metal command failed".into());
            }
            Ok(result)
        }
    }
}

pub struct Qwen3<'a> {
    gpu: &'a Metal,
    embed: Owned,
    last: Owned,
    layers: Vec<Vec<Owned>>,
    exp: Owned,
    silu: Owned,
}
pub struct QwenTrace {
    normalized: Owned,
    positions: Vec<u32>,
    pub selected: Vec<u32>,
    residuals: Vec<Owned>,
    rows: usize,
}
impl QwenTrace {
    pub fn residual_bytes(&self) -> usize {
        self.rows * WIDTH * 4 * self.residuals.len()
    }
}
impl<'a> Qwen3<'a> {
    pub fn load(gpu: &'a Metal, path: &std::path::Path) -> Result<Self, String> {
        use std::io::{Read, Seek, SeekFrom};
        let _pool = Pool::new();
        let mut f = std::fs::File::open(path).map_err(|e| e.to_string())?;
        let mut len = [0; 8];
        f.read_exact(&mut len).map_err(|e| e.to_string())?;
        let len = u64::from_le_bytes(len);
        if len > 16 << 20 {
            return Err("invalid safetensors header length".into());
        }
        let mut header = vec![0; len as usize];
        f.read_exact(&mut header).map_err(|e| e.to_string())?;
        let dict = unsafe {
            let data = msg!(objc_getClass(c"NSData".as_ptr()),"dataWithBytes:length:",Id,header.as_ptr()=>*const u8,header.len()=>usize);
            let obj = msg!(objc_getClass(c"NSJSONSerialization".as_ptr()),"JSONObjectWithData:options:error:",Id,data=>Id,0=>usize,ptr::null_mut()=>*mut Id);
            if !kind(obj, c"NSDictionary") {
                return Err("invalid safetensors dictionary".into());
            }
            obj
        };
        let status = gpu.upload(&[0u32])?;
        let (embed, last, layers) = gpu.commands(|enc| unsafe {
            let mut tensor = |name: &str, shape: &[usize]| -> Result<Owned, String> {
                let entry = msg!(dict,"objectForKey:",Id,string(name)=>Id);
                if !kind(entry, c"NSDictionary") {
                    return Err(format!("missing tensor {name}"));
                }
                let get = |key| msg!(entry,"objectForKey:",Id,string(key)=>Id);
                let dt = get("dtype");
                let dims = get("shape");
                let offsets = get("data_offsets");
                if !kind(dt, c"NSString")
                    || !msg!(dt,"isEqual:",bool,string("BF16")=>Id)
                    || !kind(dims, c"NSArray")
                    || msg!(dims, "count", usize) != shape.len()
                    || !kind(offsets, c"NSArray")
                    || msg!(offsets, "count", usize) != 2
                {
                    return Err(format!("invalid descriptor {name}"));
                }
                let num = |arr, i| -> Result<u64, String> {
                    let v = msg!(arr,"objectAtIndex:",Id,i=>usize);
                    if !kind(v, c"NSNumber") {
                        return Err(format!("invalid integer {name}"));
                    }
                    Ok(msg!(v, "unsignedLongLongValue", u64))
                };
                for (i, &d) in shape.iter().enumerate() {
                    if num(dims, i)? != d as u64 {
                        return Err(format!("invalid shape {name}"));
                    }
                }
                let n = shape.iter().product::<usize>();
                let start = num(offsets, 0)?;
                if num(offsets, 1)?.checked_sub(start) != Some(2 * n as u64) {
                    return Err(format!("invalid tensor length {name}"));
                }
                let offset = start.checked_add(8 + len).ok_or("invalid tensor offset")?;
                let b = gpu.buffer(2 * n)?;
                f.seek(SeekFrom::Start(offset))
                    .and_then(|_| f.read_exact(std::slice::from_raw_parts_mut(b.contents(), 2 * n)))
                    .map_err(|e| e.to_string())?;
                if shape.len() == 2 {
                    gpu.dispatch(
                        enc,
                        6,
                        &[&b, &status],
                        &[n as u32],
                        Grid(n.div_ceil(128), 1, 1),
                    )
                }
                Ok(b)
            };
            let embed = tensor("model.embed_tokens.weight", &[VOCAB, WIDTH])?;
            let last = tensor("model.norm.weight", &[WIDTH])?;
            let mut layers = Vec::with_capacity(LAYERS);
            for l in 0..LAYERS {
                let mut w = Vec::new();
                for (key, out, inp) in [
                    ("input_layernorm", 1024, 0),
                    ("self_attn.q_proj", 2048, 1024),
                    ("self_attn.k_proj", 1024, 1024),
                    ("self_attn.v_proj", 1024, 1024),
                    ("self_attn.q_norm", 128, 0),
                    ("self_attn.k_norm", 128, 0),
                    ("self_attn.o_proj", 1024, 2048),
                    ("post_attention_layernorm", 1024, 0),
                    ("mlp.gate_proj", 3072, 1024),
                    ("mlp.up_proj", 3072, 1024),
                    ("mlp.down_proj", 1024, 3072),
                ] {
                    let dims = [out, inp];
                    w.push(tensor(
                        &format!("model.layers.{l}.{key}.weight"),
                        &dims[..if inp == 0 { 1 } else { 2 }],
                    )?);
                }
                layers.push(w);
            }
            Ok((embed, last, layers))
        })?;
        if unsafe { status.contents().cast::<u32>().read() } != 0 {
            return Err("matrix exceeds Q14 i16".into());
        }
        let exp = gpu.upload(
            &(0..4096)
                .map(|i| ((-f64::from(i) / 256.).exp() * 16777216.).round() as i32)
                .collect::<Vec<_>>(),
        )?;
        let silu = gpu.upload(
            &(-4096..=4096)
                .map(|i| {
                    let x = f64::from(i) / 256.;
                    (16384. * x / (1. + (-x).exp())).round() as i32
                })
                .collect::<Vec<_>>(),
        )?;
        Ok(Self {
            gpu,
            embed,
            last,
            layers,
            exp,
            silu,
        })
    }
    pub fn trace(&self, tokens: &[u32], positions: &[u32]) -> Result<QwenTrace, String> {
        let n = tokens.len();
        if !(1..=2048).contains(&n)
            || positions.is_empty()
            || positions.len() > n
            || tokens.iter().any(|&id| id as usize >= VOCAB)
            || positions.iter().any(|&id| id as usize >= n)
        {
            return Err("invalid Qwen3 tokens or output positions".into());
        }
        let g = self.gpu;
        let buf = |count| g.buffer(4 * count);
        let boundaries = (0..=LAYERS)
            .map(|_| buf(n * WIDTH))
            .collect::<Result<Vec<_>, _>>()?;
        let [hidden, k, v, mid, tmp] = [(); 5].map(|_| buf(n * 1024));
        let (hidden, k, v, mid, tmp) = (hidden?, k?, v?, mid?, tmp?);
        let q = buf(n * 2048)?;
        let att = buf(n * 2048)?;
        let gate = buf(n * 3072)?;
        let up = buf(n * 3072)?;
        let scores = buf(n * (n + 1) / 2 * 16)?;
        let ids = g.upload(tokens)?;
        let pos = g.upload(positions)?;
        let rope = g.upload(
            &(0..n)
                .flat_map(|t| {
                    (0..64).map(move |j| {
                        let (s, c) = (t as f64 * 1e6f64.powf(-(j as f64) / 64.)).sin_cos();
                        [(c * 16384.).round() as i32, (s * 16384.).round() as i32]
                    })
                })
                .collect::<Vec<_>>(),
        )?;
        let groups = VOCAB.div_ceil(128);
        let tiles = g.buffer(16 * groups * positions.len())?;
        let out = buf(positions.len())?;
        let status = g.upload(&[0u32])?;
        g.commands(|enc| unsafe {
            let run = |kernel, b: &[&Owned], p: &[u32], x, y| {
                g.dispatch(enc, kernel, b, p, Grid(x, y, 1))
            };
            let norm = |x, w, out, width, count| run(8, &[x, w, out, &status], &[width], count, 1);
            let proj = |x, w, out, a, b| {
                run(
                    9,
                    &[x, w, out, &status],
                    &[n as u32, a, b],
                    b as usize / 16,
                    n.div_ceil(8),
                )
            };
            let residual =
                |a, b, out| run(14, &[a, b, out, &status], &[(n * 1024) as u32], n * 8, 1);
            run(
                7,
                &[&self.embed, &ids, &boundaries[0]],
                &[n as u32],
                n * 8,
                1,
            );
            for (l, w) in self.layers.iter().enumerate() {
                norm(&boundaries[l], &w[0], &hidden, 1024, n);
                for (dst, m, h) in [(&q, 1, 16), (&k, 2, 8)] {
                    proj(&hidden, &w[m], dst, 1024, 128 * h);
                    norm(dst, &w[m + 3], dst, 128, n * h as usize);
                    run(
                        10,
                        &[dst, &rope, &status],
                        &[n as u32, h],
                        (n * h as usize * 64).div_ceil(128),
                        1,
                    );
                }
                proj(&hidden, &w[3], &v, 1024, 1024);
                run(
                    11,
                    &[&q, &k, &scores, &status],
                    &[n as u32],
                    (16 * n * n).div_ceil(128),
                    1,
                );
                run(12, &[&scores, &v, &self.exp, &att], &[n as u32], 16, n);
                proj(&att, &w[6], &tmp, 2048, 1024);
                residual(&boundaries[l], &tmp, &mid);
                norm(&mid, &w[7], &hidden, 1024, n);
                proj(&hidden, &w[8], &gate, 1024, 3072);
                proj(&hidden, &w[9], &up, 1024, 3072);
                run(
                    13,
                    &[&gate, &up, &self.silu, &status],
                    &[(n * 3072) as u32],
                    n * 24,
                    1,
                );
                proj(&gate, &w[10], &tmp, 3072, 1024);
                residual(&mid, &tmp, &boundaries[l + 1]);
            }
            norm(&boundaries[LAYERS], &self.last, &hidden, 1024, n);
            run(
                15,
                &[&hidden, &self.embed, &pos, &tiles],
                &[VOCAB as u32],
                groups,
                positions.len(),
            );
            run(
                16,
                &[&tiles, &out],
                &[groups as u32, positions.len() as u32],
                positions.len().div_ceil(128),
                1,
            );
            Ok(())
        })?;
        if unsafe { status.contents().cast::<u32>().read() } != 0 {
            return Err("Qwen3 activation outside Q14 range".into());
        }
        Ok(QwenTrace {
            selected: unsafe { std::slice::from_raw_parts(out.contents().cast(), positions.len()) }
                .to_vec(),
            residuals: boundaries,
            normalized: hidden,
            positions: positions.to_vec(),
            rows: n,
        })
    }
}
unsafe fn kind(obj: Id, class: &std::ffi::CStr) -> bool {
    !obj.is_null() && msg!(obj,"isKindOfClass:",bool,objc_getClass(class.as_ptr())=>Id)
}

pub struct HeadStatement<'a> {
    /// Must bind the checkpoint, public request and the greedy witness commitments.
    pub transcript: [u8; 32],
    pub position: u32,
    pub token: u32,
    pub vocabulary: &'a [u128],
}
impl HeadStatement<'_> {
    fn seed(&self) -> Result<[u8; 32], String> {
        if self.position >= 2048
            || self.token as usize >= VOCAB
            || self.vocabulary.len() != 18
            || self.vocabulary.iter().any(|&v| v >= MODULUS)
        {
            return Err("invalid output head statement".into());
        }
        let mut b = b"qwen3/akita/greedy-head/v1".to_vec();
        b.extend(self.transcript);
        b.extend(self.position.to_le_bytes());
        b.extend(self.token.to_le_bytes());
        for v in self.vocabulary {
            b.extend(v.to_le_bytes())
        }
        Ok(hash(&b))
    }
}
pub struct HeadReduction {
    pub dot: u128,
    pub vocabulary_dot: u128,
    pub product: TokenReduction,
    pub norm: NormReduction,
}
pub struct NormReduction {
    pub weighted_product: u128,
    pub squares: u128,
    pub product: TokenReduction,
}
pub struct HeadClaims {
    pub channels: Vec<u128>,
    pub residual: u128,
    pub rounding_error: u128,
    /// MLE of the nonnegative distances below the tie-aware winning threshold.
    pub slack: u128,
}
impl Qwen3<'_> {
    pub fn reduce_head(
        &self,
        trace: &QwenTrace,
        s: &HeadStatement,
    ) -> Result<HeadReduction, String> {
        let seed = s.seed()?;
        if !trace
            .positions
            .iter()
            .zip(&trace.selected)
            .any(|(&p, &id)| p == s.position && id == s.token)
        {
            return Err("selection missing from trace".into());
        }
        let g = self.gpu;
        let groups = VOCAB.div_ceil(128);
        let digest = g.upload(&seed)?;
        let data = g.buffer(32 * WIDTH)?;
        let claims = g.buffer(48)?;
        let random = g.buffer(160)?;
        let proof = g.buffer(480)?;
        let norm_data = g.buffer(32 * WIDTH)?;
        let norm_claim = g.buffer(48)?;
        let norm_proof = g.buffer(480)?;
        let half = g.upload(&[MODULUS / 2 + 1; 10])?;
        let coefficient = g.upload(&[1024u128])?;
        g.commands(|enc| unsafe {
            let p = g.upload(s.vocabulary)?;
            let eq = g.buffer(16 * VOCAB)?;
            let parts = g.buffer(16 * groups * WIDTH)?;
            let dots = g.buffer(32 * WIDTH)?;
            g.dispatch(enc, 5, &[&p, &eq], &[VOCAB as u32, 18], Grid(groups, 1, 1));
            g.dispatch(
                enc,
                17,
                &[&self.embed, &eq, &parts],
                &[VOCAB as u32],
                Grid(8, groups, 1),
            );
            g.dispatch(
                enc,
                18,
                &[&parts, &trace.normalized, &self.embed, &data, &dots],
                &[groups as u32, s.position, s.token],
                Grid(8, 1, 1),
            );
            g.dispatch(enc, 19, &[&dots, &claims, &digest], &[1024], Grid(1, 1, 1));
            g.dispatch(
                enc,
                20,
                &[&data, &claims, &self.embed],
                &[s.token],
                Grid(8, 1, 1),
            );
            g.record_tokens(
                enc,
                [10, 1],
                [&data, &half, &coefficient, &digest, &proof, &random],
            )?;
            let axis = g.buffer(16 * WIDTH)?;
            g.dispatch(enc, 5, &[&random, &axis], &[1024, 10], Grid(8, 1, 1));
            g.dispatch(
                enc,
                21,
                &[
                    &trace.residuals[LAYERS],
                    &self.last,
                    &axis,
                    &norm_data,
                    &dots,
                    &data,
                    &digest,
                ],
                &[s.position],
                Grid(8, 1, 1),
            );
            g.dispatch(
                enc,
                19,
                &[&dots, &norm_claim, &digest],
                &[1024],
                Grid(1, 1, 1),
            );
            g.dispatch(enc, 22, &[&norm_data, &norm_claim], &[1024], Grid(8, 1, 1));
            g.record_tokens(
                enc,
                [10, 1],
                [
                    &norm_data,
                    &half,
                    &coefficient,
                    &digest,
                    &norm_proof,
                    &random,
                ],
            )
        })?;
        unsafe {
            let read = |maps: &Owned, proof: &Owned| {
                let x = maps.contents().cast::<u128>();
                TokenReduction {
                    rounds: std::slice::from_raw_parts(proof.contents().cast(), 10).to_vec(),
                    evaluations: vec![x.read(), x.add(WIDTH).read()],
                }
            };
            let c = claims.contents().cast::<u128>();
            let nc = norm_claim.contents().cast::<u128>();
            Ok(HeadReduction {
                dot: c.read(),
                vocabulary_dot: c.add(1).read(),
                product: read(&data, &proof),
                norm: NormReduction {
                    weighted_product: nc.read(),
                    squares: nc.add(1).read(),
                    product: read(&norm_data, &norm_proof),
                },
            })
        }
    }
}
impl HeadReduction {
    /// Reduce both output dots and final RMSNorm to the last layer's residual.
    /// The caller must authenticate the rounding error and nonnegative greedy slack.
    pub fn verify(
        &self,
        s: &HeadStatement,
        embeddings: &[i16],
        norm_weights: &[i32],
    ) -> Result<HeadClaims, String> {
        let mut bytes = s.seed()?.to_vec();
        if embeddings.len() != VOCAB * WIDTH
            || self.dot >= MODULUS
            || self.vocabulary_dot >= MODULUS
        {
            return Err("invalid head evaluations".into());
        }
        bytes.extend(self.dot.to_le_bytes());
        bytes.extend(self.vocabulary_dot.to_le_bytes());
        let seed = hash(&bytes);
        let beta = u128::from_le_bytes(seed[..16].try_into().unwrap()) % MODULUS;
        let value = add(self.vocabulary_dot, mul(beta, self.dot));
        let (channels, end_seed) = self.product.verify_seed(
            &TokenStatement {
                transcript: s.transcript,
                point: &[MODULUS / 2 + 1; 10],
                coefficients: &[1024],
                value,
            },
            seed,
        )?;
        let vocab = weights(s.vocabulary);
        let axis = weights(&channels);
        let mut expected = 0;
        let mut bounds = 0;
        let negative = self.dot > MODULUS / 2;
        let magnitude = if negative {
            MODULUS - self.dot
        } else {
            self.dot
        };
        if magnitude >= 1u128 << 53 {
            return Err("invalid logit dot".into());
        }
        let score = ((magnitude + 8192) / 16384) as i64 * if negative { -1 } else { 1 };
        for (id, (weight, &eq)) in matrix_evaluations(embeddings, &axis)
            .into_iter()
            .zip(&vocab)
            .enumerate()
        {
            expected = add(
                expected,
                mul(
                    weight,
                    if id == s.token as usize {
                        add(eq, beta)
                    } else {
                        eq
                    },
                ),
            );
            let limit = score - i64::from(id < s.token as usize);
            let max = limit * 16384 + 8192 - i64::from(limit >= 0);
            let term = mul(eq, u128::from(max.unsigned_abs()));
            bounds = if max < 0 {
                sub(bounds, term)
            } else {
                add(bounds, term)
            };
        }
        if expected != self.product.evaluations[1] {
            return Err("invalid public head evaluation".into());
        }
        if norm_weights.len() != WIDTH
            || self.norm.squares >= (1u128 << 66)
            || self.norm.weighted_product >= MODULUS
        {
            return Err("invalid RMSNorm reduction".into());
        }
        let pair = |digest: [u8; 32], a: u128, b: u128| {
            let mut bytes = [0; 64];
            bytes[..32].copy_from_slice(&digest);
            bytes[32..48].copy_from_slice(&a.to_le_bytes());
            bytes[48..].copy_from_slice(&b.to_le_bytes());
            hash(&bytes)
        };
        let end = pair(
            end_seed,
            self.product.evaluations[0],
            self.product.evaluations[1],
        );
        let norm_seed = pair(end, self.norm.weighted_product, self.norm.squares);
        let beta = u128::from_le_bytes(norm_seed[..16].try_into().unwrap()) % MODULUS;
        let (next, _) = self.norm.product.verify_seed(
            &TokenStatement {
                transcript: s.transcript,
                point: &[MODULUS / 2 + 1; 10],
                coefficients: &[1024],
                value: add(self.norm.weighted_product, mul(beta, self.norm.squares)),
            },
            norm_seed,
        )?;
        let mut factor = 0;
        for ((&old, new), &w) in axis.iter().zip(weights(&next)).zip(norm_weights) {
            let term = mul(mul(old, new), u128::from(w.unsigned_abs()));
            factor = if w < 0 {
                sub(factor, term)
            } else {
                add(factor, term)
            }
        }
        let residual = self.norm.product.evaluations[0];
        if add(factor, mul(beta, residual)) != self.norm.product.evaluations[1] {
            return Err("invalid RMSNorm terminal weight".into());
        }
        let den = ((self.norm.squares + 512) / 1024 + 268).isqrt();
        Ok(HeadClaims {
            channels: next,
            residual,
            rounding_error: sub(
                self.norm.weighted_product,
                mul(den, self.product.evaluations[0]),
            ),
            slack: sub(bounds, self.vocabulary_dot),
        })
    }
}

pub struct AkitaRoot<'a> {
    gpu: &'a Metal,
    key: Owned,
    degree: usize,
    columns: usize,
    ranks: usize,
    blocks: usize,
    slices: usize,
    polynomials: usize,
}
impl Metal {
    pub fn prepare_akita_root(
        &self,
        variables: usize,
        polynomials: usize,
        seed: [u8; 32],
    ) -> Result<AkitaRoot<'_>, String> {
        let (degree, columns, ranks, blocks, slices, outer) = match (variables, polynomials) {
            (13, 2) => (512, 2, 1, 8, 4, 688),
            (16, 47) => (128, 256, 3, 2, 2, 6063),
            _ => return Err("no admitted Akita root schedule for this shape".into()),
        };
        let mut modulus = [0; 32];
        modulus[16..].copy_from_slice(&MODULUS.to_be_bytes());
        let mut frame = Vec::new();
        for (label, value) in [
            (
                b"domain".as_slice(),
                b"akita/commitment/public-field-stream".as_slice(),
            ),
            (b"derivation", b"shake256-paged-v1"),
            (b"page_field_elements", &4096u64.to_le_bytes()),
            (b"seed", &seed),
            (b"field", &modulus),
            (b"page", &[0; 8]),
        ] {
            frame.extend((label.len() as u64).to_le_bytes());
            frame.extend(label);
            frame.extend((value.len() as u64).to_le_bytes());
            frame.extend(value);
        }
        frame.truncate(frame.len() - 8);
        let count = (outer * 128usize)
            .max(polynomials * blocks * degree * 43)
            .max(columns * degree * ranks);
        let key = self.buffer(16 * count)?;
        self.commands(|enc| unsafe {
            self.dispatch(
                enc,
                23,
                &[&self.upload(&frame)?, &key],
                &[count as u32, frame.len() as u32],
                Grid(count.div_ceil(4096).div_ceil(128), 1, 1),
            );
            Ok(())
        })?;
        Ok(AkitaRoot {
            gpu: self,
            key,
            degree,
            columns,
            ranks,
            blocks,
            slices,
            polynomials,
        })
    }
}
pub struct CommittedRoot<'a, 'm> {
    key: &'a AkitaRoot<'m>,
    addresses: Owned,
    root: Owned,
    image: Owned,
}
pub struct OpeningPreparation {
    pub values: Vec<u128>,
    pub payload: [u8; 256],
    _digits: Owned,
}
impl<'m> AkitaRoot<'m> {
    fn compress(
        &self,
        enc: Id,
        images: &Owned,
        per_poly: usize,
        slices: usize,
    ) -> Result<(Owned, Owned), String> {
        let g = self.gpu;
        let count = self.polynomials * per_poly;
        let digits = g.buffer(count * 43)?;
        let outer = g.buffer(slices * 128 * 16)?;
        let ring = g.buffer(32 * 16)?;
        let root = g.buffer(256)?;
        unsafe {
            g.dispatch(
                enc,
                25,
                &[images, &digits],
                &[count as u32],
                Grid(count.div_ceil(128), 1, 1),
            );
            g.dispatch(
                enc,
                26,
                &[&digits, &self.key, &outer],
                &[
                    (per_poly * 43) as u32,
                    slices as u32,
                    self.polynomials as u32,
                ],
                Grid(128, slices, 1),
            );
            for (src, dst, n, d) in [(&outer, &ring, slices * 128, 32), (&ring, &root, 32, 16)] {
                g.dispatch(
                    enc,
                    27,
                    &[src, &self.key, dst],
                    &[n as u32, d as u32],
                    Grid(d, 1, 1),
                );
            }
        }
        Ok((root, digits))
    }
    pub fn commit_resident(&self, addresses: &[u8]) -> Result<CommittedRoot<'_, 'm>, String> {
        if addresses.len() != self.polynomials * self.blocks * self.columns * self.degree / 16
            || addresses.iter().any(|&a| a > 16)
        {
            return Err("invalid Akita addresses".into());
        }
        let addresses = self.gpu.upload(addresses)?;
        let (root, image) = self
            .gpu
            .commands(|enc| self.record_commit(enc, &addresses))?;
        Ok(CommittedRoot {
            key: self,
            addresses,
            image,
            root,
        })
    }
    fn record_commit(&self, enc: Id, addresses: &Owned) -> Result<(Owned, Owned), String> {
        let per = self.blocks * self.ranks * self.degree;
        let image = self.gpu.buffer(16 * self.polynomials * per)?;
        unsafe {
            self.gpu.dispatch(
                enc,
                24,
                &[addresses, &self.key, &image],
                &[self.degree as u32, self.columns as u32, self.ranks as u32],
                Grid(self.degree, self.polynomials * self.blocks * self.ranks, 1),
            )
        }
        Ok((self.compress(enc, &image, per, self.slices)?.0, image))
    }
    pub fn commit(&self, addresses: &[u8]) -> Result<[u8; 256], String> {
        Ok(self.commit_resident(addresses)?.payload())
    }
}
impl CommittedRoot<'_, '_> {
    pub fn payload(&self) -> [u8; 256] {
        unsafe { self.root.contents().cast::<[u8; 256]>().read() }
    }
    pub fn prepare_opening(&self, point: &[u128]) -> Result<OpeningPreparation, String> {
        let k = self.key;
        let g = k.gpu;
        let a = k.degree.ilog2() as usize;
        let b = k.columns.ilog2() as usize;
        if point.len() != a + b + k.blocks.ilog2() as usize || point.iter().any(|&v| v >= MODULUS) {
            return Err("invalid Akita opening point".into());
        }
        let buffers = g.commands(|enc| unsafe {
            let eq = |p: &[u128]| -> Result<Owned, String> {
                let n = 1usize << p.len();
                let table = g.buffer(16 * n)?;
                g.dispatch(
                    enc,
                    5,
                    &[
                        &g.upload(&p.iter().rev().copied().collect::<Vec<_>>())?,
                        &table,
                    ],
                    &[n as u32, p.len() as u32],
                    Grid(n.div_ceil(128), 1, 1),
                );
                Ok(table)
            };
            let cols = eq(&point[a..a + b])?;
            let channels = eq(&point[..a])?;
            let rows = eq(&point[a + b..])?;
            self.record_opening(enc, &cols, &channels, &rows)
        })?;
        Ok(self.opening_message(buffers))
    }
    unsafe fn record_opening(
        &self,
        enc: Id,
        cols: &Owned,
        channels: &Owned,
        rows: &Owned,
    ) -> Result<(Owned, Owned, Owned), String> {
        let k = self.key;
        let g = k.gpu;
        let partial = g.buffer(16 * k.polynomials * k.blocks * k.degree)?;
        let values = g.buffer(16 * k.polynomials)?;
        g.dispatch(
            enc,
            28,
            &[&self.addresses, cols, &partial],
            &[k.degree as u32, k.columns as u32],
            Grid(k.degree / 128, k.blocks * k.polynomials, 1),
        );
        g.dispatch(
            enc,
            29,
            &[&partial, channels, rows, &values],
            &[k.degree as u32, k.blocks as u32],
            Grid(k.polynomials, 1, 1),
        );
        let (root, digits) = k.compress(enc, &partial, k.blocks * k.degree, 1)?;
        Ok((root, digits, values))
    }
    fn opening_message(&self, (root, digits, values): (Owned, Owned, Owned)) -> OpeningPreparation {
        OpeningPreparation {
            values: unsafe {
                std::slice::from_raw_parts(values.contents().cast(), self.key.polynomials)
            }
            .to_vec(),
            payload: unsafe { root.contents().cast::<[u8; 256]>().read() },
            _digits: digits,
        }
    }
}

const GREEDY_GROUPS: usize = (14 * VOCAB.div_ceil(4096)).div_ceil(47);
pub struct GreedyWitness<'k, 'm> {
    groups: Vec<CommittedRoot<'k, 'm>>,
    position: u32,
    token: u32,
}
pub struct GreedyStatement {
    binding: [u8; 32],
    vocabulary: [u128; 18],
    position: u32,
    token: u32,
}
impl GreedyStatement {
    /// Derive the evaluation point after binding every root in digit-major order.
    pub fn new(
        request: [u8; 32],
        position: u32,
        token: u32,
        roots: &[[u8; 256]],
    ) -> Result<Self, String> {
        if roots.len() != GREEDY_GROUPS || position >= 2048 || token as usize >= VOCAB {
            return Err("invalid greedy commitments".into());
        }
        let mut b = b"qwen3/akita/greedy-distance/k16/v1".to_vec();
        b.extend(request);
        b.extend(position.to_le_bytes());
        b.extend(token.to_le_bytes());
        for root in roots {
            b.extend(root)
        }
        let binding = hash(&b);
        let vocabulary = std::array::from_fn(|i| {
            let mut b = [0; 33];
            b[..32].copy_from_slice(&binding);
            b[32] = i as u8;
            u128::from_le_bytes(hash(&b)[..16].try_into().unwrap()) % MODULUS
        });
        Ok(Self {
            binding,
            vocabulary,
            position,
            token,
        })
    }
    pub fn head(&self) -> HeadStatement<'_> {
        HeadStatement {
            transcript: self.binding,
            position: self.position,
            token: self.token,
            vocabulary: &self.vocabulary,
        }
    }
}
impl GreedyWitness<'_, '_> {
    pub fn commitments(&self) -> Vec<[u8; 256]> {
        self.groups.iter().map(CommittedRoot::payload).collect()
    }
    pub fn statement(&self, request: [u8; 32]) -> Result<GreedyStatement, String> {
        GreedyStatement::new(request, self.position, self.token, &self.commitments())
    }
}
impl<'m> Qwen3<'m> {
    pub fn commit_greedy<'k>(
        &self,
        trace: &QwenTrace,
        selection: usize,
        key: &'k AkitaRoot<'m>,
    ) -> Result<GreedyWitness<'k, 'm>, String> {
        if key.polynomials != 47 || !std::ptr::eq(key.gpu, self.gpu) {
            return Err("greedy witness requires the 16-variable Akita key".into());
        }
        let position = *trace
            .positions
            .get(selection)
            .ok_or("unknown output position")?;
        let token = *trace
            .selected
            .get(selection)
            .ok_or("missing selected token")?;
        if position as usize >= trace.rows || token as usize >= VOCAB {
            return Err("invalid selected token".into());
        }
        let g = self.gpu;
        let status = g.upload(&[0u32])?;
        let groups = g.commands(|enc| unsafe {
            let distances = g.buffer(VOCAB * 8)?;
            g.dispatch(
                enc,
                30,
                &[&trace.normalized, &self.embed, &distances, &status],
                &[position, token],
                Grid(VOCAB.div_ceil(128), 1, 1),
            );
            (0..GREEDY_GROUPS)
                .map(|i| {
                    let addresses = g.buffer(47 * 4096)?;
                    g.dispatch(
                        enc,
                        31,
                        &[&distances, &addresses],
                        &[i as u32],
                        Grid(47 * 4096 / 128, 1, 1),
                    );
                    let (root, image) = key.record_commit(enc, &addresses)?;
                    Ok(CommittedRoot {
                        key,
                        image,
                        addresses,
                        root,
                    })
                })
                .collect::<Result<Vec<_>, String>>()
        })?;
        if unsafe { status.contents().cast::<u32>().read() } != 0 {
            return Err("selected token violates greedy bounds".into());
        }
        Ok(GreedyWitness {
            groups,
            position,
            token,
        })
    }
}

impl GreedyStatement {
    fn digit_statement<'a>(&self, slack: u128) -> TokenStatement<'a> {
        TokenStatement {
            transcript: self.binding,
            point: &[MODULUS / 2 + 1; 4],
            coefficients: &[16],
            value: slack,
        }
    }
    fn opening_point(&self, digits: &[u128]) -> Vec<u128> {
        digits
            .iter()
            .rev()
            .chain(self.vocabulary[6..].iter().rev())
            .copied()
            .collect()
    }
    /// Check consistency with the evaluations that the Akita verifier must authenticate.
    pub fn verify_digits(
        &self,
        slack: u128,
        reduction: &TokenReduction,
        values: &[&[u128]],
    ) -> Result<Vec<u128>, String> {
        let point = reduction.verify(&self.digit_statement(slack))?;
        if values.len() != GREEDY_GROUPS
            || values
                .iter()
                .any(|v| v.len() != 47 || v.iter().any(|&x| x >= MODULUS))
        {
            return Err("invalid greedy opening claims".into());
        }
        let high = weights(&self.vocabulary[..6]);
        let mut total = 0;
        let mut scale = 1;
        for d in 0..14 {
            let mut sum = 0;
            for (j, &factor) in high[..38].iter().enumerate() {
                let i = d * 38 + j;
                sum = add(sum, mul(factor, values[i / 47][i % 47]));
            }
            total = add(total, mul(sum, scale));
            scale = mul(scale, 16);
        }
        let digit = point.iter().fold(0, |v, &r| add(add(v, v), r));
        if reduction.evaluations != [total, digit] {
            return Err("greedy digit evaluation mismatch".into());
        }
        Ok(self.opening_point(&point))
    }
}
impl GreedyWitness<'_, '_> {
    pub fn reduce_digits(
        &self,
        request: [u8; 32],
        slack: u128,
    ) -> Result<(TokenReduction, Vec<OpeningPreparation>), String> {
        let statement = self.statement(request)?;
        let seed = statement.digit_statement(slack).seed()?;
        let g = self.groups[0].key.gpu;
        let data = g.buffer(32 * 16)?;
        let proof = g.buffer(4 * 48)?;
        let random = g.buffer(4 * 16)?;
        let messages = g.commands(|enc| unsafe {
            let axis = |coords: &[u128]| -> Result<Owned, String> {
                let n = 1 << coords.len();
                let b = g.buffer(16 * n)?;
                g.dispatch(
                    enc,
                    5,
                    &[&g.upload(coords)?, &b],
                    &[n as u32, coords.len() as u32],
                    Grid(n.div_ceil(128), 1, 1),
                );
                Ok(b)
            };
            let low = axis(&statement.vocabulary[6..])?;
            let high = axis(&statement.vocabulary[..6])?;
            let bins = g.buffer(16 * GREEDY_GROUPS * 47 * 16)?;
            for (i, root) in self.groups.iter().enumerate() {
                g.dispatch(
                    enc,
                    32,
                    &[&root.addresses, &low, &bins],
                    &[i as u32],
                    Grid(16, 47, 1),
                );
            }
            g.dispatch(enc, 33, &[&bins, &high, &data], &[14], Grid(1, 1, 1));
            g.record_tokens(
                enc,
                [4, 1],
                [
                    &data,
                    &g.upload(&[MODULUS / 2 + 1; 4])?,
                    &g.upload(&[16u128])?,
                    &g.upload(&seed)?,
                    &proof,
                    &random,
                ],
            )?;
            let channels = g.buffer(128 * 16)?;
            g.dispatch(
                enc,
                34,
                &[&g.upload(&statement.vocabulary)?, &random, &channels],
                &[128],
                Grid(1, 1, 1),
            );
            let cols = axis(&statement.vocabulary[7..15])?;
            let rows = axis(&statement.vocabulary[6..7])?;
            self.groups
                .iter()
                .map(|root| root.record_opening(enc, &cols, &channels, &rows))
                .collect::<Result<Vec<_>, _>>()
        })?;
        let reductions = self
            .groups
            .iter()
            .zip(messages)
            .map(|(root, m)| root.opening_message(m))
            .collect();
        let product = unsafe {
            let m = data.contents().cast::<u128>();
            TokenReduction {
                rounds: std::slice::from_raw_parts(proof.contents().cast(), 4).to_vec(),
                evaluations: vec![m.read(), m.add(16).read()],
            }
        };
        Ok((product, reductions))
    }
}

/// Balanced base-eight response and quotient witnesses for the first Akita fold.
pub struct RootResponse {
    digits: Owned,
    packing: Owned,
    inner: Owned,
}
impl RootResponse {
    pub fn storage_bytes(&self) -> usize {
        unsafe {
            [&self.digits, &self.packing, &self.inner]
                .into_iter()
                .map(|b| msg!(b.0, "length", usize))
                .sum()
        }
    }
}
impl CommittedRoot<'_, '_> {
    /// Consume signed one-based monomial indices from the opening transcript.
    pub fn fold_response(&self, point: &[u128], coins: &[i16]) -> Result<RootResponse, String> {
        let k = self.key;
        let g = k.gpu;
        let a = k.degree.ilog2() as usize;
        let b = k.columns.ilog2() as usize;
        let (terms, depth) = if k.degree == 512 { (19, 2) } else { (31, 3) };
        if point.len() != a + b + k.blocks.ilog2() as usize
            || point.iter().any(|&x| x >= MODULUS)
            || coins.len() != terms * k.blocks * k.polynomials
        {
            return Err("invalid root fold dimensions".into());
        }
        for block in coins.chunks_exact(terms) {
            let mut occupied = [0u64; 8];
            for c in block {
                let v = usize::from(c.unsigned_abs());
                if !(1..=k.degree).contains(&v) {
                    return Err("invalid fold monomial".into());
                }
                let bit = 1 << ((v - 1) % 64);
                let word = &mut occupied[(v - 1) / 64];
                if *word & bit != 0 {
                    return Err("repeated fold monomial".into());
                }
                *word |= bit;
            }
        }
        let shape = [
            k.degree as u32,
            k.columns as u32,
            k.blocks as u32,
            k.polynomials as u32,
        ];
        let width = k.degree * k.columns;
        let status = g.upload(&[0u32])?;
        let result = g.commands(|enc| unsafe {
            let z = g.buffer(32 * width)?;
            let high = g.buffer(32 * width)?;
            let digits = g.buffer(8 * width * depth)?;
            let coins = g.upload(coins)?;
            let eq = g.buffer(16 * k.columns)?;
            let packing = g.buffer(16 * k.degree)?;
            let inner = g.buffer(16 * k.ranks * k.degree)?;
            g.dispatch(
                enc,
                5,
                &[
                    &g.upload(&point[a..a + b].iter().rev().copied().collect::<Vec<_>>())?,
                    &eq,
                ],
                &[k.columns as u32, b as u32],
                Grid(k.columns.div_ceil(128), 1, 1),
            );
            g.dispatch(
                enc,
                35,
                &[&self.addresses, &coins, &z, &high, &digits, &status],
                &shape,
                Grid(width / 128, 8, 1),
            );
            g.dispatch(
                enc,
                36,
                &[
                    &z,
                    &high,
                    &eq,
                    &self.image,
                    &k.key,
                    &coins,
                    &packing,
                    &inner,
                ],
                &shape,
                Grid(k.degree, k.ranks, 1),
            );
            Ok(RootResponse {
                digits,
                packing,
                inner,
            })
        })?;
        if unsafe { status.contents().cast::<u32>().read() } != 0 {
            return Err("Akita response exceeds digit depth".into());
        }
        Ok(result)
    }
}
