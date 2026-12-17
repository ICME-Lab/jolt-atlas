// Akita's source callback can execute on a CPU worker.
static CONTEXT: OnceLock<usize> = OnceLock::new();
pub(super) fn halves(rows: Rows, high: &[E]) -> Vec<E> {
    let z = Mem::upload(&sc::equality(&high[..4]));
    let dst = Mem::allocate(2 * M * K * 16);
    launch!(halves, 2 * M * K / 128, rows.0.ptr, z.ptr, dst.ptr);
    let mut v = vec![E::zero(); 2 * M * K];
    dst.get(&mut v);
    root::retain(v, high[4])
}
pub(super) fn sparse(offsets: &[u32], mass: usize) -> Vec<i32> {
    call!(cuCtxSetCurrent,usize=>*CONTEXT.get().unwrap());
    let d = Mem::upload(offsets);
    let batch = 511 / mass;
    let n = (M * 2).div_ceil(batch);
    let buf = Mem::allocate(n * 512 * K * 4);
    let out = Mem::allocate(K * K * 4);
    launch!(
        shortFold,
        n * 512,
        W.get().unwrap().0.ptr,
        d.ptr,
        mass as u32,
        batch as u32,
        buf.ptr
    );
    launch!(unpackFold, 512 * K / 128, buf.ptr, n as u32, out.ptr);
    let mut z = vec![0i32; K * K];
    out.get(&mut z);
    z
}
