//! GPU kernels for the standalone Akita model prover.
pub const METAL_SOURCE: &str = include_str!("prover.metal");
pub const MODULUS: u128 = u128::MAX - 0xa7f6;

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

        unsafe fn dispatch(
            &self,
            encoder: Id,
            pipe: usize,
            buffers: &[(&Object, usize)],
            count: u32,
            groups: usize,
        ) {
            send!(encoder,"setComputePipelineState:",Id=>self.pipes[pipe].id();());
            for (i, (b, offset)) in buffers.iter().enumerate() {
                send!(encoder,"setBuffer:offset:atIndex:",Id=>b.id(),usize=>*offset,usize=>i;());
            }
            send!(encoder,"setBytes:length:atIndex:",*const u32=>&count,usize=>4,usize=>buffers.len();());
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
            let _pool = Pool::new();
            unsafe {
                let upload = |v: &[u128]| -> Result<Object, String> {
                    let buffer = self.buffer(std::mem::size_of_val(v), false)?;
                    std::ptr::copy_nonoverlapping(v.as_ptr(), Self::contents(&buffer), v.len());
                    Ok(buffer)
                };
                let a = upload(left)?;
                let b = upload(right)?;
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
