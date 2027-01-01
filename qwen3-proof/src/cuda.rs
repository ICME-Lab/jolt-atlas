//! One calling thread drives CUDA. The CPU remains the transcript owner.
//! Kernels operate only on fixed arrays of little-endian machine words.
use crate::{
    check,
    forward::Engine,
    gkr::{self, End, MixedEnd, Poles},
    model::*,
    pcs::E,
    wire::{eq, line, num, Wire},
    Result,
};
use jolt_field::{Field, One, Zero};
use serde_json::{json, Value};
use std::{
    ffi::c_void,
    mem::{size_of, size_of_val},
    sync::{
        atomic::{AtomicUsize, Ordering::Relaxed},
        OnceLock,
    },
};

type Ptr = *mut c_void;
#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(lib: *const u8, flags: i32) -> Ptr;
    fn dlsym(lib: Ptr, name: *const u8) -> Ptr;
}
macro_rules! call {
    ($name:ident, $($ty:ty => $v:expr),* $(,)?) => {{
        type Proc=unsafe extern "C" fn($($ty),*)->i32;
        static API:OnceLock<Proc>=OnceLock::new();
        let fun=*API.get_or_init(||{
            let p=unsafe { dlsym(std::ptr::null_mut(),concat!(stringify!($name),"\0").as_ptr()) };
            assert!(!p.is_null(), "missing {}",stringify!($name));
            unsafe {std::mem::transmute::<Ptr,Proc>(p)}
        });
        let code=unsafe{fun($($v),*)};
        assert_eq!(code,0,"{}",stringify!($name));
    }};
}
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static UP: AtomicUsize = AtomicUsize::new(0);
static DOWN: AtomicUsize = AtomicUsize::new(0);
static KERNELS: AtomicUsize = AtomicUsize::new(0);
static GEMMS: AtomicUsize = AtomicUsize::new(0);
static MODULE: OnceLock<usize> = OnceLock::new();
static BLAS: OnceLock<usize> = OnceLock::new();

pub fn enabled() -> bool {
    BLAS.get().is_some()
}
pub fn report() -> Value {
    if !enabled() {
        return Value::Null;
    }
    call!(cuCtxSynchronize,);
    let resident = LIVE.load(Relaxed);
    json!({"resident":resident,"peak":PEAK.swap(resident,Relaxed),"up":UP.swap(0,Relaxed),"down":DOWN.swap(0,Relaxed),
           "launches":KERNELS.swap(0,Relaxed),"dgemm":GEMMS.swap(0,Relaxed)})
}
fn kernel(name: &'static str, blocks: usize, args: &mut [Ptr], cache: &OnceLock<usize>) {
    assert!(blocks > 0 && blocks <= i32::MAX as usize);
    let h=*cache.get_or_init(||{
        let mut h=0;
        call!(cuModuleGetFunction,*mut usize=>&mut h,usize=>*MODULE.get().unwrap(),*const u8=>name.as_ptr());
        h
    });
    KERNELS.fetch_add(1, Relaxed);
    call!(cuLaunchKernel,usize=>h,u32=>blocks as u32,u32=>1,u32=>1,
        u32=>128,u32=>1,u32=>1,u32=>0,usize=>0,*mut Ptr=>args.as_mut_ptr(),Ptr=>std::ptr::null_mut());
}
macro_rules! launch {
    ($name:ident,$grid:expr,$($v:expr),+ $(,)?)=>{{
        static HANDLE:OnceLock<usize>=OnceLock::new();
        kernel(concat!(stringify!($name),"\0"),$grid,&mut[$(std::ptr::from_ref(&{ $v }).cast_mut().cast::<c_void>()),+],&HANDLE)
    }}
}
struct Mem {
    ptr: u64,
    bytes: usize,
}
impl Mem {
    fn new(bytes: usize) -> Self {
        assert!(bytes > 0);
        let mut ptr = 0;
        call!(cuMemAlloc_v2,*mut u64=>&mut ptr,usize=>bytes);
        PEAK.fetch_max(LIVE.fetch_add(bytes, Relaxed) + bytes, Relaxed);
        Self { ptr, bytes }
    }
    fn upload<T: Copy>(v: &[T]) -> Self {
        let m = Self::new(size_of_val(v));
        m.put(v);
        m
    }
    fn put<T: Copy>(&self, v: &[T]) {
        assert!(size_of_val(v) <= self.bytes);
        write(self.ptr, v)
    }
    fn plus(&self, offset: usize) -> u64 {
        assert!(offset < self.bytes);
        self.ptr + offset as u64
    }
}
fn write<T: Copy>(dst: u64, v: &[T]) {
    let n = size_of_val(v);
    UP.fetch_add(n, Relaxed);
    call!(cuMemcpyHtoD_v2,u64=>dst,*const c_void=>v.as_ptr().cast(),usize=>n);
}
fn read<T: Copy>(src: u64, v: &mut [T]) {
    let n = size_of_val(v);
    DOWN.fetch_add(n, Relaxed);
    call!(cuMemcpyDtoH_v2,Ptr=>v.as_mut_ptr().cast(),u64=>src,usize=>n);
}
impl Drop for Mem {
    fn drop(&mut self) {
        call!(cuMemFree_v2,u64=>self.ptr);
        LIVE.fetch_sub(self.bytes, Relaxed);
    }
}

fn init() {
    assert_eq!(size_of::<E>(), 16);
    // Validate the field ABI before passing host slices to device code.
    assert_eq!(
        unsafe {
            std::mem::transmute::<E, [u64; 2]>(E::new(num(73).coeffs[0], num(-39).coeffs[0]))
        },
        [73, u64::MAX - 97]
    );
    for libs in [
        &[&b"libcuda.so.1\0"[..]][..],
        &[&b"libcublas.so.13\0"[..], &b"libcublas.so.12\0"[..]][..],
    ] {
        assert!(
            libs.iter()
                .any(|s| !unsafe { dlopen(s.as_ptr(), 0x102) }.is_null()),
            "CUDA driver and cuBLAS required"
        );
    }
    call!(cuInit,u32=>0);
    let mut dev = 0;
    call!(cuDeviceGet,*mut i32=>&mut dev,i32=>0);
    let mut ctx = 0;
    call!(cuDevicePrimaryCtxRetain,*mut usize=>&mut ctx,i32=>dev);
    call!(cuCtxSetCurrent,usize=>ctx);
    CTX.set(ctx).unwrap();
    if std::env::var_os("Q3_STOCK").is_none() {
        qwen3_akita::signed::install(qwen3_akita::signed::Kernels {
            pack: root_pack,
            fold: root_fold,
            audit: std::env::var_os("Q3_AUDIT").is_some(),
        })
    }
    let mut h = 0;
    const PTX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/author.ptx"));
    call!(cuModuleLoadData,*mut usize=>&mut h,*const u8=>PTX.as_ptr());
    MODULE.set(h).unwrap();
    call!(cublasCreate_v2,*mut usize=>&mut h);
    BLAS.set(h).unwrap();
}
pub struct Device {
    model: Model,
    matrix: Mem,
    x: Mem,
    y: Mem,
    buf: Mem,
}
impl Device {
    pub fn new(model: Model) -> Self {
        init();
        let matrix = Mem::new(M * TILE * 8);
        let src = Mem::new(TILE * 2);
        let shifts = Mem::new(K);
        for i in 0..M {
            src.put(model.tile(i));
            shifts.put(model.c.shift(i).unwrap_or(&[0u8; K]));
            launch!(
                widen,
                TILE / 128,
                matrix.plus(i * TILE * 8),
                src.ptr,
                shifts.ptr,
                TILE as u32
            );
            for (j, d) in model.c.correction(i) {
                let z = (i32::from(model.tile(i)[j]) + d) as f64;
                write(matrix.plus((i * TILE + j) * 8), &[z]);
            }
        }
        let dev = Self {
            model,
            matrix,
            x: Mem::new(16 * TILE),
            y: Mem::new(16 * TILE),
            buf: Mem::new(8 * TILE),
        };
        let warm = dev.project(0, &[1; K], false);
        let expected: i64 = dev.model.embed(0).iter().map(|&x| i64::from(x)).sum();
        assert_eq!(warm[0], expected);
        dev
    }
}
impl Engine for Device {
    fn model(&self) -> &Model {
        &self.model
    }
    fn project(&self, tile: usize, x: &[i64], transpose: bool) -> Vec<i64> {
        let n = x.len() / K;
        assert!((1..=MAX_T).contains(&n) && x.len() == n * K && tile < M);
        self.buf.put(x);
        let len = x.len() as u32;
        let limb = u32::from(transpose);
        launch!(split_in, x.len() / 128, self.x.ptr, self.buf.ptr, len, limb);
        let (a, b) = (1f64, 0f64);
        GEMMS.fetch_add(1, Relaxed);
        // Column-major view is Y^t=W X^t. Combine the two wide limbs
        // as two independent sets of columns in the same call.
        call!(cublasDgemm_v2,usize=>*BLAS.get().unwrap(),i32=>i32::from(!transpose),i32=>0,
            i32=>K as i32,i32=>(n<<limb) as i32,i32=>K as i32,*const f64=>&a,
            u64=>self.matrix.plus(tile*TILE*8),i32=>K as i32,u64=>self.x.ptr,i32=>K as i32,
            *const f64=>&b,u64=>self.y.ptr,i32=>K as i32);
        launch!(
            combine_out,
            x.len() / 128,
            self.buf.ptr,
            self.y.ptr,
            len,
            limb
        );
        let mut y = vec![0; x.len()];
        read(self.buf.ptr, &mut y);
        y
    }
}

// All levels occupy one allocation with the leaves first. A layer uses
// its own old storage on alternate rounds, after its parent has been read.
struct Tree {
    mem: Mem,
    partial: Mem,
    scratch: Mem,
    weights: Mem,
}
impl Tree {
    fn new(entries: usize) -> Self {
        Self {
            mem: Mem::new(2 * entries * 16),
            partial: Mem::new(3 * 16 * 4097),
            scratch: Mem::new(entries * 8),
            weights: Mem::new(16 * (1 << 17)),
        }
    }
    fn levels<const D: usize>(&self, n: usize, bits: usize) -> Vec<u64> {
        let mut src = self.mem.ptr;
        let mut ptrs = Vec::new();
        for i in 0..bits {
            ptrs.push(src);
            let jobs = n >> (i + 1);
            let dst = src + (2 * jobs * D * 16) as u64;
            launch!(
                merge_tree,
                jobs.div_ceil(128),
                dst,
                src,
                jobs as u32,
                (D - 1) as u32
            );
            src = dst;
        }
        ptrs.push(src);
        ptrs
    }
    fn descent<const D: usize>(
        &self,
        io: &mut Wire,
        mut ptrs: Vec<u64>,
        mut point: Vec<E>,
        mut claim: [E; D],
    ) -> Result<(Vec<E>, [E; D])> {
        for ptr in ptrs.drain(..).rev() {
            let tag = if D == 1 { E::zero() } else { io.coin() };
            let (r, ends) = self.layer::<D>(io, &point, gkr::mix(claim, tag), tag, ptr)?;
            let u = io.coin();
            claim = std::array::from_fn(|j| line(ends[0][j], ends[1][j], u));
            point.clear();
            point.push(u);
            point.extend(r);
        }
        Ok((point, claim))
    }
    fn layer<const D: usize>(
        &self,
        io: &mut Wire,
        point: &[E],
        mut claim: E,
        tag: E,
        mut src: u64,
    ) -> Result<(Vec<E>, [[E; D]; 2])> {
        let rounds = point.len().saturating_sub(8);
        let mut prefix = E::one();
        let mut r = vec![];
        let mut dst = self.scratch.ptr;
        if rounds > 0 {
            // Send suffix equality factors once per layer, split in half.
            let middle = point.len().div_ceil(2);
            let mut table = eq(&point[middle..]);
            let mut index = Vec::new();
            for j in 1..=rounds {
                let low = table.len();
                let (cut, high) = if j <= middle {
                    table.extend(eq(&point[j..middle]));
                    (middle - j, 0)
                } else {
                    table.push(E::one());
                    table.extend(eq(&point[j..]));
                    (0, low + 1)
                };
                index.push((
                    self.weights.plus(low * 16),
                    self.weights.plus(high * 16),
                    cut as u32,
                ));
            }
            self.weights.put(&table);
            for (j, (lo, hi, cut)) in index.into_iter().enumerate() {
                let n = 1usize << (point.len() - j - 1);
                let blocks = n.div_ceil(128).min(4096);
                let partial = self.partial.ptr;
                if D == 1 {
                    launch!(scalar_msg, blocks, partial, src, lo, hi, cut, n as u32, tag);
                } else {
                    launch!(ratio_msg, blocks, partial, src, lo, hi, cut, n as u32, tag);
                }
                let out = self.partial.plus(blocks * 48);
                launch!(sum3, 1, out, partial, blocks as u32);
                let mut terms = [E::zero(); 3];
                read(out, &mut terms);
                let [x, y, z] = terms;
                let u = point[j];
                let a = (E::one() - u) * prefix;
                let b = u * prefix - a;
                let t = io.round(&mut claim, [a * x, a * z + b * (y - x - z), b * z], 3)?;
                let size = n * 2 * D;
                launch!(
                    bind_pairs,
                    size.div_ceil(128),
                    dst,
                    src,
                    t,
                    size as u32,
                    (2 * D) as u32
                );
                std::mem::swap(&mut src, &mut dst);
                r.push(t);
                prefix *= line(E::one() - u, u, t);
            }
        }
        let mut pairs = vec![[[E::zero(); D]; 2]; 1usize << (point.len() - rounds)];
        read(src, &mut pairs);
        let (tail, ends) = gkr::suffix(io, &point[rounds..], claim, tag, pairs, prefix)?;
        r.extend(tail);
        Ok((r, ends))
    }
}
pub fn range(io: &mut Wire, z: [E; 2], bits: usize, words: &[u16]) -> Result<([E; 2], End)> {
    let n = 1usize << bits;
    check(n == words.len() && bits <= 25, "GPU range shape")?;
    let t = Tree::new(2 * n);
    let input = Mem::upload(words);
    launch!(
        range_leaves,
        n.div_ceil(128),
        t.mem.ptr,
        input.ptr,
        z[0],
        z[1],
        n as u32
    );
    let mut levels = t.levels::<1>(2 * n, bits);
    let mut roots = [E::zero(); 2];
    read(levels.pop().unwrap(), &mut roots);
    io.fields(&mut roots)?;
    let tag = io.coin();
    let (mut x, v) = t.descent(io, levels, vec![tag], [line(roots[0], roots[1], tag)])?;
    let r = x.pop().unwrap();
    Ok((
        roots,
        End {
            x,
            v: line(z[0], z[1], r) - v[0],
        },
    ))
}
pub fn fraction(io: &mut Wire, p: Poles, bits: usize, sites: &[[E; 2]]) -> Result<(E, MixedEnd)> {
    let n = 1usize << bits;
    check(n == sites.len() && bits <= 24, "GPU occurrence shape")?;
    let t = Tree::new(2 * n);
    let input = Mem::upload(sites);
    launch!(
        fraction_leaves,
        n.div_ceil(128),
        t.mem.ptr,
        input.ptr,
        p.a,
        p.b,
        p.c,
        n as u32
    );
    let mut levels = t.levels::<2>(n, bits);
    let mut root = [E::zero(); 2];
    read(levels.pop().unwrap(), &mut root);
    io.fields(&mut root)?;
    let total = root[0] * root[1].inverse().ok_or("pole on occurrence")?;
    let (point, v) = t.descent(io, levels, vec![], root)?;
    let tag = io.coin();
    let claim = v[0] + tag * v[1] - tag * (p.a - p.c) * (p.b - p.c);
    launch!(
        factors,
        n.div_ceil(128),
        t.mem.ptr,
        input.ptr,
        p.c,
        p.a + p.b - p.c,
        tag,
        n as u32
    );
    let (x, [[a], [b]]) = t.layer(io, &point, claim, E::zero(), t.mem.ptr)?;
    let key = p.c - a;
    let weight = b - tag * (p.a + p.b - p.c - key);
    Ok((total, MixedEnd { x, key, weight }))
}

static CTX: OnceLock<usize> = OnceLock::new();

fn root_source(tiles: &[&[i16]]) -> Mem {
    call!(cuCtxSetCurrent,usize=>*CTX.get().unwrap());
    let bytes = size_of_val(tiles[0]);
    let m = Mem::new(bytes * tiles.len());
    for (i, x) in tiles.iter().enumerate() {
        assert_eq!(size_of_val(*x), bytes);
        write(m.plus(i * bytes), x)
    }
    m
}
fn root_pack(tiles: &[&[i16]], d: usize, pos: usize, weights: &[E]) -> Vec<E> {
    let w = root_source(tiles);
    let z = Mem::upload(weights);
    let stride = weights.len() / pos;
    let n = w.bytes / (2 * weights.len());
    assert!(d.is_multiple_of(stride) && n > 0 && w.bytes / 2 == n * weights.len());
    let out = Mem::new(16 * n);
    launch!(
        root_pack,
        n.div_ceil(4),
        out.ptr,
        w.ptr,
        z.ptr,
        d as u32,
        stride as u32,
        pos as u32,
        n as u32
    );
    let mut v = vec![E::zero(); n];
    read(out.ptr, &mut v);
    v
}
fn root_fold(tiles: &[&[i16]], d: usize, pos: usize, offsets: &[u32], mass: usize) -> Vec<i32> {
    assert!((32..=2048).contains(&d) && d.is_power_of_two());
    let w = root_source(tiles);
    let z = Mem::upload(offsets);
    let n = d * pos;
    let rows = w.bytes / (2 * n);
    assert_eq!(offsets.len(), rows * mass);
    let shards = 1024usize.div_ceil(pos).min(rows);
    let partial = Mem::new(8 * n * shards);
    let out = Mem::new(8 * n);
    launch!(
        root_fold,
        shards * pos,
        partial.ptr,
        w.ptr,
        z.ptr,
        mass as u32,
        pos as u32,
        rows as u32,
        shards as u32,
        d as u32
    );
    launch!(
        root_total,
        n.div_ceil(128),
        out.ptr,
        partial.ptr,
        n as u32,
        shards as u32
    );
    let mut v = vec![0i64; n];
    read(out.ptr, &mut v);
    v.into_iter()
        .map(|i| i32::try_from(i).expect("signed Fold bound"))
        .collect()
}
