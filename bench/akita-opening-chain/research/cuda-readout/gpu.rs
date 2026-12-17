// Single producer thread. Only Fp2 scalars and fixed-width arrays cross this ABI.
use super::*;
use std::{
    cell::RefCell,
    ffi::c_void,
    sync::{
        atomic::{AtomicUsize, Ordering::Relaxed},
        OnceLock,
    },
};
type P = *mut c_void;
#[link(name = "dl")]
extern "C" {
    fn dlopen(lib: *const u8, flags: i32) -> P;
    fn dlsym(lib: P, name: *const u8) -> P;
}
macro_rules! call {
    ($name:ident, $($ty:ty => $v:expr),* $(,)?) => {{
        type Proc=unsafe extern "C" fn($($ty),*)->i32;
        static API:OnceLock<Proc>=OnceLock::new();
        let fun=*API.get_or_init(||{
            let p=unsafe { dlsym(std::ptr::null_mut(),concat!(stringify!($name),"\0").as_ptr()) };
            assert!(!p.is_null(), "{}",stringify!($name));
            unsafe {std::mem::transmute::<P,Proc>(p)}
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
static MODULE: OnceLock<usize> = OnceLock::new();
static BLAS: OnceLock<usize> = OnceLock::new();
static W: OnceLock<(Mem, Mem)> = OnceLock::new();
static PROJECTED: OnceLock<Mem> = OnceLock::new();
static PROFILE: OnceLock<bool> = OnceLock::new();
thread_local! {static EVENTS:RefCell<Vec<(&'static str,usize,usize)>>=const {RefCell::new(Vec::new())};}
fn event() -> usize {
    let mut h = 0;
    call!(cuEventCreate,*mut usize=>&mut h,u32=>0);
    call!(cuEventRecord,usize=>h,usize=>0);
    h
}
fn trace(name: &'static str, f: impl FnOnce()) {
    KERNELS.fetch_add(1, Relaxed);
    if *PROFILE.get().unwrap() {
        let a = event();
        f();
        let b = event();
        EVENTS.with_borrow_mut(|v| v.push((name, a, b)));
    } else {
        f();
    }
}
fn kernel(name: &'static str, blocks: usize, args: &mut [P], cache: &OnceLock<usize>) {
    assert!(blocks > 0);
    let h=*cache.get_or_init(||{
    let mut h=0;
    call!(cuModuleGetFunction,*mut usize=>&mut h,usize=>*MODULE.get().unwrap(),*const u8=>name.as_ptr());
    h
 });
    trace(name, || {
        call!(cuLaunchKernel,usize=>h,u32=>blocks as u32,u32=>1,u32=>1,
     u32=>128,u32=>1,u32=>1,u32=>0,usize=>0,*mut P=>args.as_mut_ptr(),P=>std::ptr::null_mut())
    });
}
// Bind every scalar to a temporary valid through the driver call.
macro_rules! launch{
 ($name:ident,$grid:expr,$($v:expr),+)=>{{
    static HANDLE:OnceLock<usize>=OnceLock::new();
    kernel(concat!(stringify!($name),"\0"),$grid,&mut[$(std::ptr::from_ref(&{ $v }).cast_mut().cast::<c_void>()),+],&HANDLE)
 }};
}
struct Mem {
    ptr: u64,
    bytes: usize,
}
impl Mem {
    fn allocate(bytes: usize) -> Self {
        assert!(bytes > 0);
        let mut ptr = 0;
        call!(cuMemAlloc_v2,*mut u64=>&mut ptr,usize=>bytes);
        PEAK.fetch_max(LIVE.fetch_add(bytes, Relaxed) + bytes, Relaxed);
        Self { ptr, bytes }
    }
    fn upload<T: Copy>(v: &[T]) -> Self {
        let m = Self::allocate(size_of_val(v));
        m.put(v);
        m
    }
    fn put<T: Copy>(&self, v: &[T]) {
        let bytes = size_of_val(v);
        assert!(bytes <= self.bytes);
        UP.fetch_add(bytes, Relaxed);
        call!(cuMemcpyHtoD_v2,u64=>self.ptr,*const c_void=>v.as_ptr().cast(),usize=>bytes);
    }
    fn get<T: Copy>(&self, v: &mut [T]) {
        assert!(size_of_val(v) <= self.bytes);
        read(self.ptr, v)
    }
}
fn read<T: Copy>(src: u64, v: &mut [T]) {
    let bytes = size_of_val(v);
    DOWN.fetch_add(bytes, Relaxed);
    call!(cuMemcpyDtoH_v2,P=>v.as_mut_ptr().cast(),u64=>src,usize=>bytes);
}
impl Drop for Mem {
    fn drop(&mut self) {
        call!(cuMemFree_v2,u64=>self.ptr);
        LIVE.fetch_sub(self.bytes, Relaxed);
    }
}
fn sync() {
    call!(cuCtxSynchronize,);
}
fn gemm(n: usize, q: &Mem, w: &Mem, out: &Mem) {
    let a = 1f32;
    let b = 0f32;
    trace("sgemm", || {
        call!(cublasSgemm_v2,usize=>*BLAS.get().unwrap(),i32=>1,i32=>0,
   i32=>V as i32,i32=>n as i32,i32=>K as i32,*const f32=>&a,
   u64=>w.ptr,i32=>K as i32,u64=>q.ptr,i32=>K as i32,*const f32=>&b,u64=>out.ptr,i32=>V as i32)
    });
}
pub(super) fn init(w: &[i16], f: &[f32]) {
    let t = Instant::now();
    assert_eq!(size_of::<E>(), 16);
    assert_eq!(size_of::<Pair>(), 32);
    assert_eq!(size_of::<Cell>(), 48);
    assert_eq!(
        unsafe { std::mem::transmute::<E, [u64; 2]>(E::new(scalar(73), scalar(-39))) },
        [73, u64::MAX - 97]
    );
    assert!(cfg!(target_endian = "little"));
    for libs in [
        &[&b"libcuda.so.1\0"[..]][..],
        &[&b"libcublas.so.13\0"[..], &b"libcublas.so.12\0"[..]][..],
    ] {
        assert!(
            libs.iter()
                .any(|s| !unsafe { dlopen(s.as_ptr(), 0x102) }.is_null()),
            "CUDA library"
        );
    }
    call!(cuInit,u32=>0);
    let mut dev = 0;
    call!(cuDeviceGet,*mut i32=>&mut dev,i32=>0);
    let mut ctx = 0;
    call!(cuDevicePrimaryCtxRetain,*mut usize=>&mut ctx,i32=>dev);
    call!(cuCtxSetCurrent,usize=>ctx);
    let mut handle = 0;
    call!(cuModuleLoad,*mut usize=>&mut handle,*const u8=>b"grid.ptx\0".as_ptr());
    MODULE.set(handle).unwrap();
    call!(cublasCreate_v2,*mut usize=>&mut handle);
    BLAS.set(handle).unwrap();
    PROFILE
        .set(std::env::var_os("CUDA_PROFILE").is_some())
        .unwrap();
    let (a, b) = (Mem::upload(w), Mem::upload(f));
    gemm(
        16,
        &Mem::upload(&vec![0f32; K * 16]),
        &b,
        &Mem::allocate(4 * V * 16),
    );
    sync();
    assert!(W.set((a, b)).is_ok());
    eprintln!(
        "setup,{},{},{}",
        elapsed(t),
        UP.swap(0, Relaxed),
        LIVE.load(Relaxed)
    );
    KERNELS.store(0, Relaxed);
    EVENTS.with_borrow_mut(|v| v.clear());
}
pub(super) fn report() {
    sync();
    let mut d = std::collections::BTreeMap::<&str, (usize, f64)>::new();
    EVENTS.with_borrow(|v| {
        for &(name, a, b) in v {
            let mut ms = 0f32;
            call!(cuEventElapsedTime,*mut f32=>&mut ms,usize=>a,usize=>b);
            let p = d.entry(name.trim_end_matches('\0')).or_default();
            p.0 += 1;
            p.1 += f64::from(ms);
        }
    });
    for (name, (count, ms)) in d {
        eprintln!("kernel,{name},{count},{ms}");
    }
    eprintln!(
        "cuda,{},{},{},{}",
        KERNELS.load(Relaxed),
        UP.load(Relaxed),
        DOWN.load(Relaxed),
        PEAK.load(Relaxed)
    );
}
pub(super) fn project(p: &Data) -> Vec<i32> {
    let q = Mem::upload(&p.q.iter().map(|&x| x as f32).collect::<Vec<_>>());
    let out = Mem::allocate(p.n * V * 4);
    gemm(p.n, &q, &W.get().unwrap().1, &out);
    let mut r = vec![0i32; p.n * V];
    out.get(&mut r);
    r.par_chunks_mut(V).enumerate().for_each(|(t, row)| {
        for (i, x) in row.iter_mut().enumerate() {
            let a = f32::from_bits(*x as u32);
            assert!(a.abs() <= 2097152. && a == a.trunc());
            *x = p.limit(t, i) - a as i32;
        }
    });
    if plain(p.mode) {
        assert!(PROJECTED.set(out).is_ok());
    }
    r
}
// Two adjacent children per pair. Levels use disjoint storage. During
// descent a consumed level can be overwritten on every other fold.
const CUT: usize = 8192;
const BLOCKS: usize = 1024;
struct Aggregate(Mem, Mem);
impl Aggregate {
    fn new() -> Self {
        Self(Mem::allocate(48 * BLOCKS), Mem::allocate(48))
    }
    fn finish<const N: usize>(&self, blocks: usize) -> [E; N] {
        launch!(collect, N, self.0.ptr, self.1.ptr, blocks as u32, N as u32);
        let mut v = [E::zero(); N];
        self.1.get(&mut v);
        v
    }
}
fn descent(
    ch: &mut impl ProofChannel,
    mut src: u64,
    mut dst: u64,
    mut n: usize,
    x: &[E],
    stage: u32,
    previous: Pair,
    claim: &mut E,
    acc: &Aggregate,
    weights: &Mem,
    y: &mut Vec<E>,
) -> Vec<E> {
    while n >= CUT {
        let k = y.len();
        let here = x[k];
        let first = k == 0;
        let mut w = sc::equality(&x[k + 1..k + 9]);
        w.extend(sc::equality(&x[k + 9..]));
        weights.put(&w);
        let choose = if first {
            2u32
        } else {
            u32::from(here == E::zero())
        };
        let blocks = (n / 512).min(BLOCKS);
        launch!(
            tree,
            blocks,
            src,
            weights.ptr,
            choose,
            (n / 4) as u32,
            acc.0.ptr
        );
        let [end, c] = acc.finish::<2>(blocks);
        let d = if first {
            previous[1] - previous[0]
        } else if choose == 1 {
            end - *claim
        } else {
            (*claim - end) * jolt_field::Field::inverse(&here).unwrap()
        };
        let msg = Quadratic {
            a: if first {
                previous[0]
            } else if choose == 1 {
                *claim
            } else {
                end
            },
            d,
            k: c,
        };
        let t = msg
            .round(ch, stage, k, true, here, first.then_some(previous), claim)
            .expect("producer");
        y.push(t);
        n /= 2;
        launch!(descend, n / 128, src, t, dst);
        std::mem::swap(&mut src, &mut dst);
    }
    let mut rem = vec![E::zero(); n];
    read(src, &mut rem);
    rem
}
pub(super) fn product(
    ch: &mut impl ProofChannel,
    first: u32,
    bits: usize,
    z: Pair,
    words: &[[u16; 2]],
) -> Result<(Pair, Point)> {
    let total = 1usize << bits;
    ensure(
        words.len() * 2 == total && (14..=21).contains(&bits),
        "CUDA tree shape",
    )?;
    let packed = Mem::upload(words);
    let arena = Mem::allocate(2 * total * 16);
    let temp = Mem::allocate(total * 8);
    let weights = Mem::allocate(16 * (256 + total / 1024));
    let acc = Aggregate::new();
    let mut a = arena.ptr;
    launch!(
        leaves,
        total / 128,
        packed.ptr,
        z[0],
        z[1],
        a,
        (total / 2) as u32
    );
    let mut n = total;
    let mut device = Vec::new();
    while n >= CUT {
        device.push((a, n));
        let b = a + (n * 16) as u64;
        n /= 2;
        launch!(up, n / 128, a, b);
        a = b;
    }
    let mut v = vec![E::zero(); n];
    read(a, &mut v);
    let mut host = Vec::new();
    while v.len() > 2 {
        let parent = v.chunks_exact(2).map(|p| p[0] * p[1]).collect::<Vec<_>>();
        host.push(v);
        v = parent;
    }
    let mut roots = [v[0], v[1]];
    exchange_extension_group::<F, E, _>(ch, site(first, 0), &mut roots)?;
    ensure(!roots.contains(&E::zero()), "zero product root")?;
    let r = ext_challenge(ch, site(first, 1))?;
    let mut x = vec![r];
    let mut claim = roots[0] + r * (roots[1] - roots[0]);
    let mut previous = roots;
    let mut pole = E::zero();
    for depth in 1..=bits {
        let stage = first + depth as u32;
        if depth == bits {
            let t = x.pop().unwrap();
            let dz = z[1] - z[0];
            let correction = t * (E::one() - t) * dz * dz;
            claim -= correction;
            previous.iter_mut().for_each(|a| *a -= correction);
            pole = z[0] + t * dz;
            launch!(bottom, total / 256, packed.ptr, pole, arena.ptr);
            device.push((arena.ptr, total));
        }
        let mut y = Vec::with_capacity(x.len() + 1);
        let mut v = if let Some(v) = host.pop() {
            v
        } else {
            let (src, n) = device.pop().unwrap();
            assert_eq!(n, 2 << x.len());
            descent(
                ch, src, temp.ptr, n, &x, stage, previous, &mut claim, &acc, &weights, &mut y,
            )
        };
        for k in y.len()..x.len() {
            let prior = (k == 0).then_some(previous);
            let msg = tree_message(
                &v,
                &x[k..],
                E::one(),
                claim,
                prior,
                |a, b| *a * *b,
                |d| (d[0] - d[2]) * (d[1] - d[3]),
            );
            let t = msg.round(ch, stage, k, true, x[k], prior, &mut claim)?;
            fold_tree(&mut v, |a, b| a + t * (b - a));
            y.push(t);
        }
        let mut child = [v[0], v[1]];
        exchange_extension_group::<F, E, _>(ch, site(stage, x.len()), &mut child)?;
        ensure(claim == child[0] * child[1], "GPU product terminal")?;
        let t = ext_challenge(ch, site(stage, x.len() + 1))?;
        y.insert(0, t);
        claim = child[0] + t * (child[1] - child[0]);
        previous = child;
        x = y;
    }
    Ok((roots, (x, pole - claim)))
}
pub(super) fn direct(rows: usize, first: usize, t: &[E], h: &[E]) -> Vec<E> {
    let high = h
        .iter()
        .flat_map(|&a| t.iter().map(move |&b| a * b))
        .collect::<Vec<_>>();
    let q = Mem::upload(&high);
    let n = high.len().div_ceil(32);
    let a = Mem::allocate(n * K * 16);
    let b = Mem::allocate(K * 16);
    launch!(
        linear,
        n * K / 128,
        PROJECTED.get().unwrap().ptr,
        q.ptr,
        (first * 16) as u32,
        high.len() as u32,
        rows as u32,
        a.ptr
    );
    launch!(finishLinear, K / 128, a.ptr, n as u32, b.ptr);
    let mut z = vec![E::zero(); K];
    b.get(&mut z);
    z
}
struct Active {
    v: Mem,
    next: Mem,
    acc: Aggregate,
    n: usize,
}
pub(super) struct Dense(Option<Active>);
impl Dense {
    pub(super) fn new(m: &Map, r: Option<&[i32]>, full: &[Pair], diff: &[Pair]) -> Self {
        let Some(r) = r else { return Self(None) };
        let n = r.len();
        let v = Mem::allocate(n * 48);
        let res = Mem::upload(r);
        let f = Mem::upload(full);
        let index = Mem::upload(
            &m.nodes
                .iter()
                .map(|g| {
                    assert!(g.n <= 128);
                    [g.at, g.n as u32]
                })
                .collect::<Vec<_>>(),
        );
        launch!(
            expand,
            full.len().div_ceil(4),
            res.ptr,
            index.ptr,
            f.ptr,
            full.len() as u32,
            v.ptr
        );
        if !diff.is_empty() {
            let edits = Mem::upload(diff);
            let pos = Mem::upload(&m.edits.iter().map(|d| d.pos).collect::<Vec<_>>());
            launch!(
                edit,
                diff.len().div_ceil(128),
                pos.ptr,
                edits.ptr,
                diff.len() as u32,
                v.ptr
            );
        }
        Self(Some(Active {
            v,
            next: Mem::allocate(n * 24),
            acc: Aggregate::new(),
            n,
        }))
    }
    pub(super) fn pad(&mut self, p: &Data) {
        if let Some(a) = &mut self.0 {
            let new = p.n.next_power_of_two() * 2048;
            assert_eq!(a.n, p.n * (V / 128));
            assert!(new * 48 <= a.next.bytes);
            launch!(extendCells, new / 128, a.v.ptr, a.n as u32, a.next.ptr);
            std::mem::swap(&mut a.v, &mut a.next);
            a.n = new;
        }
    }
    pub(super) fn three(&self) -> Cell {
        let Some(a) = &self.0 else {
            return Cell::default();
        };
        let n = a.n / 2;
        let blocks = n.div_ceil(128).min(BLOCKS);
        launch!(message, blocks, a.v.ptr, n as u32, a.acc.0.ptr);
        a.acc.finish::<3>(blocks)
    }
    pub(super) fn narrow(&mut self, t: E) {
        if let Some(a) = &mut self.0 {
            assert!(a.n > 1 && a.n % 2 == 0);
            a.n /= 2;
            launch!(
                narrowCells,
                a.n.div_ceil(128),
                a.v.ptr,
                t,
                a.n as u32,
                a.next.ptr
            );
            std::mem::swap(&mut a.v, &mut a.next);
        }
    }
    pub(super) fn value(&self) -> E {
        let mut c = [Cell::default(); 1];
        if let Some(a) = &self.0 {
            assert_eq!(a.n, 1);
            a.v.get(&mut c);
        }
        c[0][0]
    }
}
pub(super) struct Rows(Mem);
pub(super) fn restore(low: &[E], v: &mut [Pair], y: &[E]) -> Rows {
    let z = Mem::upload(&sc::equality(low));
    let y = Mem::upload(y);
    let n = M * K / 32;
    assert_eq!(v.len(), n);
    let part = Mem::allocate(n * K * 16);
    let r = Mem::allocate(n * 16);
    launch!(
        lowRows,
        n * K / 128,
        W.get().unwrap().0.ptr,
        z.ptr,
        part.ptr
    );
    launch!(restoreRows, n, part.ptr, y.ptr, r.ptr);
    let mut s = vec![E::zero(); n];
    r.get(&mut s);
    for (p, t) in v.iter_mut().zip(s) {
        p[1] = t;
    }
    Rows(part)
}
pub(super) fn final_rows(rows: Rows, high: &[E]) -> Vec<E> {
    let z = Mem::upload(&sc::equality(high));
    let a = Mem::allocate(M * K * 16);
    launch!(highRows, M * K / 128, rows.0.ptr, z.ptr, a.ptr);
    let mut s = vec![E::zero(); M * K];
    a.get(&mut s);
    s
}
