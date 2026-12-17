// Standalone CPU check, including both planes of every position and every retry.
use super::*;
pub(super) fn halves(v: &[E], high: &[E]) -> Vec<E> {
    let z = sc::equality(&high[..4]);
    let mut h = vec![E::zero(); 2 * M * K];
    h.par_chunks_mut(K)
        .zip(v.par_chunks_exact(16 * K))
        .for_each(|(x, v)| {
            for (r, &t) in v.chunks_exact(K).zip(&z) {
                for (a, &b) in x.iter_mut().zip(r) {
                    *a += t * b;
                }
            }
        });
    root::retain(h, high[4])
}
extern "C" {
    fn packed(w: *const i16, offset: *const u32, m: u32, out: *mut i32);
}
pub(super) fn sparse(offsets: &[u32], m: usize) -> Vec<i32> {
    let mut w = fs::read("private/W").unwrap();
    w.resize(2 * PAD * K, 0);
    let mut dst = vec![0i32; K * K];
    assert!(w.as_ptr().is_aligned() && (w.as_ptr() as usize) % 2 == 0);
    unsafe {
        packed(
            w.as_ptr().cast(),
            offsets.as_ptr(),
            m as u32,
            dst.as_mut_ptr(),
        );
    }
    dst
}
