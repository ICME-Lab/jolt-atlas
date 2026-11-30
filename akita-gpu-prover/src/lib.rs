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
    kernels: [Owned; 4],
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
        if !(1..=11).contains(&self.point.len())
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
        let dispatch = |kernel: usize, bufs: &[&Owned], args: &[u32], grid: Grid| {
            msg!(enc,"setComputePipelineState:",(),self.kernels[kernel].0=>Id);
            for (i, b) in bufs.iter().enumerate() {
                msg!(enc,"setBuffer:offset:atIndex:",(),b.0=>Id,0=>usize,i=>usize);
            }
            msg!(enc,"setBytes:length:atIndex:",(),args.as_ptr()=>*const u32,std::mem::size_of_val(args)=>usize,bufs.len()=>usize);
            msg!(enc,"dispatchThreadgroups:threadsPerThreadgroup:",(),grid=>Grid,Grid(128,1,1)=>Grid);
        };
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
        let _pool = Pool::new();
        let data = self.buffer(16 * maps.len())?;
        let point = self.buffer(16 * bits)?;
        let co = self.buffer(16 * terms)?;
        let digest = self.buffer(32)?;
        let proof = self.buffer(48 * bits)?;
        let random = self.buffer(16 * bits)?;
        unsafe {
            data.put(maps);
            point.put(s.point);
            co.put(s.coefficients);
            digest.put(&seed);
            let cb = msg!(self.queue.0, "commandBuffer", Id);
            let enc = msg!(cb, "computeCommandEncoder", Id);
            if enc.is_null() {
                return Err("could not encode token Sumcheck".into());
            }
            self.record_tokens(
                enc,
                [bits, terms],
                [&data, &point, &co, &digest, &proof, &random],
            )?;
            msg!(enc, "endEncoding", ());
            msg!(cb, "commit", ());
            msg!(cb, "waitUntilCompleted", ());
            if msg!(cb, "status", usize) != 4 {
                return Err("Metal token Sumcheck failed".into());
            }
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
        let mut seed = s.seed()?;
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
        Ok(point)
    }
}

#[cfg(test)]
#[path = "../tests/token.rs"]
mod token_tests;
