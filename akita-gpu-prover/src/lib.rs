//! GPU kernels for the standalone Akita model prover.
pub const METAL_SOURCE: &str = include_str!("prover.metal");
pub const MODULUS: u128 = u128::MAX - 0xffff_a7f6;

#[cfg(target_os = "macos")]
mod metal {
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::ptr::{null_mut, NonNull};

    type Id = *mut c_void;
    #[repr(C)]
    struct Size(usize, usize, usize);

    #[link(name = "Metal", kind = "framework")]
    extern "C" {
        fn MTLCreateSystemDefaultDevice() -> Id;
    }
    #[link(name = "objc")]
    extern "C" {
        fn objc_msgSend();
        fn sel_registerName(name: *const c_char) -> Id;
        fn objc_getClass(name: *const c_char) -> Id;
        fn objc_retain(obj: Id) -> Id;
        fn objc_release(obj: Id);
        fn objc_autoreleasePoolPush() -> Id;
        fn objc_autoreleasePoolPop(pool: Id);
    }
    macro_rules! send {
        ($obj:expr,$sel:literal $(,$ty:ty => $arg:expr)* ; $ret:ty) => {{
            let call = std::mem::transmute::<unsafe extern "C" fn(),unsafe extern "C" fn(Id, Id $(,$ty)*) -> $ret>(objc_msgSend);
            call($obj,sel_registerName(concat!($sel,"\0").as_ptr().cast()) $(,$arg)*)
        }}
    }
    struct Pool(Id);
    impl Pool {
        fn new() -> Self {
            unsafe { Self(objc_autoreleasePoolPush()) }
        }
    }
    impl Drop for Pool {
        fn drop(&mut self) {
            unsafe { objc_autoreleasePoolPop(self.0) }
        }
    }
    struct Object(NonNull<c_void>);
    impl Object {
        fn take(ptr: Id) -> Result<Self, String> {
            NonNull::new(ptr)
                .map(Self)
                .ok_or_else(|| "Metal resource allocation failed".into())
        }
        fn id(&self) -> Id {
            self.0.as_ptr()
        }
    }
    impl Drop for Object {
        fn drop(&mut self) {
            unsafe { objc_release(self.id()) }
        }
    }
    unsafe fn string(s: &str) -> Id {
        let bytes = CString::new(s).expect("static Metal name or source");
        send!(objc_getClass(c"NSString".as_ptr()),"stringWithUTF8String:",*const c_char=>bytes.as_ptr();Id)
    }
    unsafe fn error(obj: Id) -> String {
        if obj.is_null() {
            return "Metal returned no diagnostic".into();
        }
        let text = send!(obj,"localizedDescription";Id);
        let bytes = send!(text,"UTF8String";*const c_char);
        if bytes.is_null() {
            return "Metal error".into();
        }
        CStr::from_ptr(bytes).to_string_lossy().into_owned()
    }

    pub struct Metal {
        device: Object,
        queue: Object,
        pipes: Vec<Object>,
    }
    pub struct ProductProof {
        /// Per round, the value at zero and the quadratic coefficient.
        pub rounds: Vec<[u128; 2]>,
        pub evaluations: [u128; 2],
        pub digest: [u8; 32],
        pub gpu_seconds: f64,
    }
    impl Metal {
        pub fn new() -> Result<Self, String> {
            let _pool = Pool::new();
            unsafe {
                let device = Object::take(MTLCreateSystemDefaultDevice())?;
                let queue = Object::take(send!(device.id(),"newCommandQueue";Id))?;
                let mut err = null_mut();
                let lib = send!(device.id(),"newLibraryWithSource:options:error:",Id=>string(super::METAL_SOURCE),Id=>null_mut(),*mut Id=>&mut err;Id);
                let lib = Object::take(lib).map_err(|_| error(err))?;
                let mut pipes = Vec::new();
                for name in [
                    "product_parts",
                    "product_round",
                    "product_fold",
                    "product_tail",
                    "row_weights",
                    "project_inputs",
                    "project_weights",
                    "project_sum",
                ] {
                    let f =
                        Object::take(send!(lib.id(),"newFunctionWithName:",Id=>string(name);Id))?;
                    let pipe = send!(device.id(),"newComputePipelineStateWithFunction:error:",Id=>f.id(),*mut Id=>&mut err;Id);
                    pipes.push(Object::take(pipe).map_err(|_| error(err))?);
                }
                Ok(Self {
                    device,
                    queue,
                    pipes,
                })
            }
        }
        fn buffer(&self, n: usize, private: bool) -> Result<Object, String> {
            unsafe {
                Object::take(
                    send!(self.device.id(),"newBufferWithLength:options:",usize=>n.max(32),usize=>if private {32} else {0};Id),
                )
            }
        }
        unsafe fn contents<T>(buf: &Object) -> *mut T {
            send!(buf.id(),"contents";*mut T)
        }

        unsafe fn dispatch<P: Copy>(
            &self,
            encoder: Id,
            pipe: usize,
            buffers: &[(&Object, usize)],
            count: P,
            groups: usize,
        ) {
            send!(encoder,"setComputePipelineState:",Id=>self.pipes[pipe].id();());
            for (i, (b, offset)) in buffers.iter().enumerate() {
                send!(encoder,"setBuffer:offset:atIndex:",Id=>b.id(),usize=>*offset,usize=>i;());
            }
            send!(encoder,"setBytes:length:atIndex:",*const P=>&count,usize=>std::mem::size_of::<P>(),usize=>buffers.len();());
            send!(encoder,"dispatchThreadgroups:threadsPerThreadgroup:",Size=>Size(groups,1,1),Size=>Size(128,1,1);());
            send!(encoder,"memoryBarrierWithScope:",usize=>1;());
        }
        // Buffers passed here are already resident. The caller owns submission.
        unsafe fn record_product(
            &self,
            encoder: Id,
            a: &Object,
            b: &Object,
            chain: &Object,
            messages: &Object,
            parts: &Object,
            mut n: u32,
        ) {
            let mut offset = 0;
            while n > 1024 {
                let h = n / 2;
                let groups = h.div_ceil(512);
                self.dispatch(
                    encoder,
                    0,
                    &[(a, 0), (b, 0), (parts, 0)],
                    h,
                    groups as usize,
                );
                self.dispatch(
                    encoder,
                    1,
                    &[(parts, 0), (messages, offset), (chain, 0)],
                    groups,
                    1,
                );
                self.dispatch(
                    encoder,
                    2,
                    &[(a, 0), (b, 0), (chain, 0)],
                    h,
                    h.div_ceil(128) as usize,
                );
                n = h;
                offset += 32;
            }
            self.dispatch(
                encoder,
                3,
                &[(a, 0), (b, 0), (messages, offset), (chain, 0)],
                n,
                1,
            );
        }
        /// Reduce a public dot-product claim. The caller binds the statement and
        /// commitments into seed and must authenticate the two final evaluations.
        pub fn product(
            &self,
            left: &[u128],
            right: &[u128],
            seed: [u8; 32],
        ) -> Result<ProductProof, String> {
            let n = u32::try_from(left.len()).map_err(|_| "domain exceeds u32")?;
            if !n.is_power_of_two()
                || right.len() != left.len()
                || left.iter().chain(right).any(|&v| v >= super::MODULUS)
            {
                return Err("invalid field vector or domain".into());
            }
            self.run_product(
                n,
                seed,
                self.upload(left)?,
                self.upload(right)?,
                |_, _, _| {},
            )
        }
        fn upload<T: Copy>(&self, values: &[T]) -> Result<Object, String> {
            let buffer = self.buffer(std::mem::size_of_val(values), false)?;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    values.as_ptr(),
                    Self::contents(&buffer),
                    values.len(),
                )
            }
            Ok(buffer)
        }
        /// Reduce the raw matrix product evaluated at (token_point, output_point).
        /// Rows are contiguous; columns form the shared, power-of-two inner axis.
        pub fn projection(
            &self,
            width: u32,
            inputs: &[i32],
            weights: &[i16],
            token_point: &[u128],
            output_point: &[u128],
            context: [u8; 32],
            claim: u128,
        ) -> Result<ProductProof, String> {
            if !width.is_power_of_two() {
                return Err("invalid projection width".into());
            }
            let prepare = |point: &[u128], len: usize| -> Result<_, String> {
                let rows = 1u32
                    .checked_shl(point.len().try_into().map_err(|_| "point too long")?)
                    .ok_or("invalid row count")?;
                if len != rows as usize * width as usize
                    || point.iter().any(|&x| x >= super::MODULUS)
                {
                    return Err("invalid projection rows or point".into());
                }
                Ok((
                    rows,
                    self.upload(point)?,
                    self.buffer(rows as usize * 16, true)?,
                ))
            };
            let (tokens, p, ep) = prepare(token_point, inputs.len())?;
            let (outputs, q, eq) = prepare(output_point, weights.len())?;
            let x = self.upload(inputs)?;
            let w = self.upload(weights)?;
            let a = self.buffer(width as usize * 16, false)?;
            let b = self.buffer(width as usize * 16, false)?;
            let max_tiles = tokens.max(outputs).div_ceil(32) as usize;
            let tiles = max_tiles * width as usize;
            if tiles > u32::MAX as usize {
                return Err("projection exceeds Metal grid".into());
            }
            let scratch = self.buffer(if max_tiles > 1 { tiles * 16 } else { 0 }, true)?;
            let record = |encoder, a: &Object, b: &Object| unsafe {
                for (pipe, rows, point, eq, mat, out) in
                    [(5, tokens, &p, &ep, &x, a), (6, outputs, &q, &eq, &w, b)]
                {
                    self.dispatch(
                        encoder,
                        4,
                        &[(point, 0), (eq, 0)],
                        rows,
                        rows.div_ceil(128) as usize,
                    );
                    self.dispatch(
                        encoder,
                        pipe,
                        &[
                            (mat, 0),
                            (eq, 0),
                            (if rows <= 32 { out } else { &scratch }, 0),
                        ],
                        [rows, width],
                        (rows.div_ceil(32) as usize * width as usize).div_ceil(128),
                    );
                    if rows > 32 {
                        self.dispatch(
                            encoder,
                            7,
                            &[(&scratch, 0), (out, 0)],
                            [rows.div_ceil(32), width],
                            width.div_ceil(128) as usize,
                        );
                    }
                }
            };
            if claim >= super::MODULUS {
                return Err("noncanonical projection claim".into());
            }
            self.run_product(
                width,
                super::projection_seed(context, width, token_point, output_point, claim),
                a,
                b,
                record,
            )
        }
        fn run_product(
            &self,
            n: u32,
            seed: [u8; 32],
            a: Object,
            b: Object,
            prepare: impl FnOnce(Id, &Object, &Object),
        ) -> Result<ProductProof, String> {
            let _pool = Pool::new();
            unsafe {
                let chain = self.buffer(32, false)?;
                std::ptr::copy_nonoverlapping(seed.as_ptr(), Self::contents(&chain), 32);
                let rounds = n.ilog2() as usize;
                let messages = self.buffer(rounds * 32, false)?;
                let parts = self.buffer((n as usize).div_ceil(1024) * 32, true)?;
                let cmd = Object::take(objc_retain(send!(self.queue.id(),"commandBuffer";Id)))?;
                let encoder = send!(cmd.id(),"computeCommandEncoder";Id);
                if encoder.is_null() {
                    return Err("cannot create compute encoder".into());
                }
                prepare(encoder, &a, &b);
                self.record_product(encoder, &a, &b, &chain, &messages, &parts, n);
                send!(encoder,"endEncoding";());
                send!(cmd.id(),"commit";());
                send!(cmd.id(),"waitUntilCompleted";());
                if send!(cmd.id(),"status";usize) != 4 {
                    return Err(error(send!(cmd.id(),"error";Id)));
                }
                Ok(ProductProof {
                    rounds: std::slice::from_raw_parts(Self::contents(&messages), rounds).to_vec(),
                    digest: Self::contents::<[u8; 32]>(&chain).read(),
                    evaluations: [
                        Self::contents::<u128>(&a).read(),
                        Self::contents::<u128>(&b).read(),
                    ],
                    gpu_seconds: send!(cmd.id(),"GPUEndTime";f64)
                        - send!(cmd.id(),"GPUStartTime";f64),
                })
            }
        }
    }
}
#[cfg(target_os = "macos")]
pub use metal::{Metal, ProductProof};

fn add(a: u128, b: u128) -> u128 {
    let (s, c) = a.overflowing_add(b);
    if c || s >= MODULUS {
        s.wrapping_sub(MODULUS)
    } else {
        s
    }
}
fn sub(a: u128, b: u128) -> u128 {
    if a >= b {
        a - b
    } else {
        MODULUS - (b - a)
    }
}
fn mul(a: u128, b: u128) -> u128 {
    let lo = |x: u128| x as u64 as u128;
    let (ah, bh) = (a >> 64, b >> 64);
    let p = lo(a) * lo(b);
    let x = ah * lo(b) + (p >> 64);
    let y = lo(a) * bh + lo(x);
    let high = ah * bh + (x >> 64) + (y >> 64);
    let low = lo(p) | (y << 64);
    let k = u128::MAX - MODULUS + 1;
    let t = (high >> 64) * k + (lo(high) * k >> 64);
    add(
        add(low % MODULUS, (lo(lo(high) * k) | (t << 64)) % MODULUS),
        (t >> 64) * k,
    )
}
fn hash(input: &[u8]) -> [u8; 32] {
    let mut state = [0u64; 25];
    let mut blocks = input.chunks_exact(136);
    let mut absorb = |bytes: &[u8]| {
        for (lane, b) in state.iter_mut().zip(bytes.chunks_exact(8)) {
            *lane ^= u64::from_le_bytes(b.try_into().unwrap())
        }
        let mut lfsr = 1u8;
        for _ in 0..24 {
            let c: [u64; 5] = std::array::from_fn(|x| (0..5).fold(0, |a, y| a ^ state[5 * y + x]));
            for (i, v) in state.iter_mut().enumerate() {
                *v ^= c[(i + 4) % 5] ^ c[(i + 1) % 5].rotate_left(1);
            }
            let (mut x, mut y, mut prev) = (1, 0, state[1]);
            for k in 1..=24 {
                (x, y) = (y, (2 * x + 3 * y) % 5);
                prev = std::mem::replace(&mut state[x + 5 * y], prev.rotate_left(k * (k + 1) / 2));
            }
            for row in state.chunks_exact_mut(5) {
                let old: [u64; 5] = row[..].try_into().unwrap();
                for x in 0..5 {
                    row[x] = old[x] ^ (!old[(x + 1) % 5] & old[(x + 2) % 5]);
                }
            }
            for j in 0..7 {
                if lfsr & 1 != 0 {
                    state[0] ^= 1u64 << ((1 << j) - 1);
                }
                lfsr = (lfsr << 1) ^ if lfsr >> 7 == 1 { 0x71 } else { 0 };
            }
        }
    };
    for b in &mut blocks {
        absorb(b)
    }
    let tail = blocks.remainder();
    let mut end = [0u8; 136];
    end[..tail.len()].copy_from_slice(tail);
    end[tail.len()] ^= 6;
    end[135] ^= 128;
    absorb(&end);
    std::array::from_fn(|i| state[i / 8].to_le_bytes()[i % 8])
}
fn projection_seed(context: [u8; 32], width: u32, p: &[u128], q: &[u128], claim: u128) -> [u8; 32] {
    let mut bytes = b"akita/qwen3/raw-projection/v1".to_vec();
    bytes.extend(context);
    bytes.extend(width.to_le_bytes());
    bytes.extend((p.len() as u64).to_le_bytes());
    bytes.extend((q.len() as u64).to_le_bytes());
    for x in p.iter().chain(q) {
        bytes.extend(x.to_le_bytes())
    }
    bytes.extend(claim.to_le_bytes());
    hash(&bytes)
}
fn equality(point: &[u128]) -> Vec<u128> {
    let mut eq = vec![1];
    for &r in point {
        eq.resize(eq.len() * 2, 0);
        for i in (0..eq.len() / 2).rev() {
            let right = mul(eq[i], r);
            eq[2 * i] = sub(eq[i], right);
            eq[2 * i + 1] = right;
        }
    }
    eq
}
#[cfg(target_os = "macos")]
impl ProductProof {
    /// The returned point and value are the remaining input-tensor claim.
    /// The context must bind the model, operation, and previous transcript.
    pub fn verify_projection(
        &self,
        width: u32,
        weights: &[i16],
        p: &[u128],
        q: &[u128],
        context: [u8; 32],
        claim: u128,
    ) -> Result<(Vec<u128>, u128), String> {
        if !width.is_power_of_two()
            || width.ilog2() as usize != self.rounds.len()
            || q.len() >= 32
            || p.len() >= 32
            || weights.len() != (1usize << q.len()) * width as usize
            || self
                .evaluations
                .iter()
                .chain(p)
                .chain(q)
                .chain([&claim])
                .any(|&x| x >= MODULUS)
        {
            return Err("invalid projection statement".into());
        }
        let mut digest = projection_seed(context, width, p, q, claim);
        let mut value = claim;
        let mut point = Vec::with_capacity(self.rounds.len());
        for &[zero, quadratic] in &self.rounds {
            if zero >= MODULUS || quadratic >= MODULUS {
                return Err("noncanonical round".into());
            }
            let mut bytes = [0; 64];
            bytes[..32].copy_from_slice(&digest);
            bytes[32..48].copy_from_slice(&zero.to_le_bytes());
            bytes[48..].copy_from_slice(&quadratic.to_le_bytes());
            digest = hash(&bytes);
            let r = u128::from_le_bytes(digest[..16].try_into().unwrap()) % MODULUS;
            point.push(r);
            value = add(
                zero,
                mul(
                    r,
                    add(sub(value, add(zero, zero)), mul(sub(r, 1), quadratic)),
                ),
            );
        }
        let inner = equality(&point);
        let mut weight = 0;
        for (row, eq) in weights.chunks_exact(width as usize).zip(equality(q)) {
            let mut sum = 0;
            for (&w, &basis) in row.iter().zip(&inner) {
                let term = mul(w.unsigned_abs() as u128, basis);
                sum = if w < 0 {
                    sub(sum, term)
                } else {
                    add(sum, term)
                };
            }
            weight = add(weight, mul(eq, sum));
        }
        if self.digest != digest
            || self.evaluations[1] != weight
            || mul(self.evaluations[0], weight) != value
        {
            return Err("projection sumcheck failed".into());
        }
        let mut input_point = p.to_vec();
        input_point.extend(point);
        Ok((input_point, self.evaluations[0]))
    }
}
