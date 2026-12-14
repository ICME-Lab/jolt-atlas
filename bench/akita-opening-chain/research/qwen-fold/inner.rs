//! Exact packed A image only. No change to Akita's public matrices,
//! accepted source reach, outer commitment, opening or verification.
use super::*;
use akita_types::RingVec;
use jolt_field::Ring;
use rayon::prelude::*;
use std::any::Any;

const N: usize = 1024;
const POS: usize = 4096;
const P: [u32; 2] = [1073692673, 1073668097];
const ROOT: [u32; 2] = [295993548, 409813024];
const INV: [u32; 2] = [898357112, 823179741];
const SCALE: [u32; 2] = [1072644145, 1072619593];
const FP: i128 = (1i128 << 64) - 59;

// Use only witnessed extrema. Absence of an endpoint in a prefix
// says nothing about its absence from the rest of the polynomial.
fn inspected(words: &[super::super::Pack]) -> (bool, bool, usize) {
    let mut lo = false;
    let mut hi = false;
    for (i, x) in words.iter().enumerate() {
        let [a, b, c] = x.0;
        let x = u32::from_le_bytes([a, b, c, 0]);
        lo |= !(x | x >> 1 | x >> 2) & 0x249249 != 0;
        hi |= x & (x >> 1) & (x >> 2) & 0x249249 != 0;
        if lo && hi {
            return (lo, hi, i + 1);
        }
    }
    (lo, hi, words.len())
}
pub(super) fn reach(source: &Source, b: &SignedBlockPoly, m: u128, t: u128) -> R<(u128, u128)> {
    let fallback = || CommitmentSource::<F>::committed_centered_reach(b, m, t);
    let mode = std::env::var("AKITA_INNER").unwrap_or_default();
    if !matches!(mode.as_str(), "probe" | "check")
        || !columns::long()
        || columns::layout().positions != 1024
        || t < 3
        || t >= m
        || m - t <= 4
    {
        return fallback();
    }
    let Some(slab) = &source.slab else {
        return fallback();
    };
    let id = source
        .i
        .checked_sub(columns::NW)
        .ok_or_else(|| bad("slab index"))?;
    let start = if id < columns::layout().d { 0 } else { 3 << 15 };
    let (lo, hi, n) = inspected(&slab[start..start + 256]);
    let certified = lo && hi;
    let extent = if certified { (4, 3) } else { fallback()? };
    if mode == "check" {
        if certified && extent != fallback()? {
            return Err(bad("packed reach mismatch"));
        }
        eprintln!("reach,{id},{n},{},{},{}", u8::from(certified), extent.0, extent.1);
    }
    Ok(extent)
}

struct Operation;
static KERNEL: Operation = Operation;

pub(super) fn selected(backend: BackendKindId) -> R<Option<ExternalInnerCommitmentCapability>> {
    let capability = cpu_external_inner_commitment_capability::<Source, Operation, F>("packed inner")?;
    if capability.backend() != backend {
        return Err(bad("inner backend"));
    }
    Ok(Some(capability))
}
pub(super) fn prepare(
    source: &Source,
    capability: ExternalInnerCommitmentCapability,
) -> R<PreparedExternalInnerCommitment<'_, F>> {
    PreparedExternalInnerCommitment::new(capability, source, &KERNEL, None)
}

fn table(p: u32, root: u32) -> Vec<[u32; 2]> {
    let mut tw = vec![[0, 0]; N];
    let mut x = 1u64;
    for j in 0..N {
        tw[j.reverse_bits() >> (usize::BITS - 10)] = [x as u32, ((x << 32) / u64::from(p)) as u32];
        x = x * u64::from(root) % u64::from(p)
    }
    assert_eq!(x, u64::from(p - 1));
    tw
}
fn inverse(x: &mut [[u32; 2]], tw: &[[u32; 2]], p: u32, scale: u32) {
    for j in (0..10).rev() {
        let size = N >> j;
        for (i, section) in x.chunks_exact_mut(size).enumerate() {
            let (a, b) = section.split_at_mut(size / 2);
            let [w, k] = tw[(1 << j) + i];
            for (x, y) in a.iter_mut().zip(b) {
                for c in 0..2 {
                    let sum = x[c] + y[c];
                    let diff = x[c] + p - y[c];
                    x[c] = if sum >= p { sum - p } else { sum };
                    let quotient = ((u64::from(diff) * u64::from(k)) >> 32) as u32;
                    let rem = diff.wrapping_mul(w).wrapping_sub(quotient.wrapping_mul(p));
                    y[c] = if rem >= p { rem - p } else { rem };
                }
            }
        }
    }
    for v in x.iter_mut().flatten() {
        *v = (u64::from(*v) * u64::from(scale) % u64::from(p)) as u32
    }
}
fn lift(u: u32, v: u32) -> i128 {
    let u = i64::from(u);
    let t = ((i64::from(v) - u) * 357845678).rem_euclid(i64::from(P[1]));
    let value = u + t * i64::from(P[0]);
    let m = i64::from(P[0]) * i64::from(P[1]);
    i128::from(if value > m / 2 { value - m } else { value })
}

// Check a complete negacyclic coefficient per block at unrelated offsets.
// The standard slab decoder supplies the reference order.
fn direct(index: usize, source: &Source, key: &[u64], out: &RingVec<F>) -> R<()> {
    let decoder = Digits(
        source.i,
        source.slab.clone().ok_or_else(|| bad("inner decoder"))?,
        0,
    );
    let mut digits = vec![0i8; POS * N];
    for block in 0..4 {
        decoder.decode_i8(block * POS * N, &mut digits);
        let k = ([0, 1, 511, 1023][block] + index) % N;
        let mut sum = 0i128;
        for (a, w) in key.as_chunks::<N>().0.iter().zip(digits.as_chunks::<N>().0) {
            for (i, &v) in a.iter().enumerate() {
                let z = i128::from(v) * i128::from(w[(N + k - i) % N]);
                sum += if i <= k { z } else { -z };
            }
        }
        if out.coeffs()[block * N + k] != F::from_u64(sum.rem_euclid(FP) as u64) {
            return Err(bad("packed A comparison"));
        }
    }
    Ok(())
}

impl ExternalInnerCommitmentOperation<F> for Operation {
    fn identity(&self) -> ExternalOperationIdentity {
        ExternalOperationIdentity::of::<Source, Operation, CpuPreparedSetup<F>>()
    }
    fn commit_group(
        &self,
        plan: &CommitInnerPlan,
        sources: &[ExternalInnerCommitmentInput<'_>],
        context: &dyn Any,
    ) -> R<Vec<RingVec<F>>> {
        let n = sources.len();
        if !columns::long()
            || columns::layout().positions != 1024
            || n != columns::layout().width()
            || !(1..=270).contains(&n)
            || plan.ring_dimension != N
            || plan.num_live_blocks != 4
            || plan.n_a != 1
            || plan.num_positions_per_block != POS
            || plan.num_digits_inner != 1
            || plan.log_basis_inner < 3
        {
            return Err(bad(&format!("unsupported packed A shape {n} {plan:?}")));
        }
        let mut clock = columns::Clock::start();
        let mut addresses = Vec::with_capacity(n);
        for (i, input) in sources.iter().enumerate() {
            let src = input.payload::<Source>()?;
            let slab = src.slab.as_ref().ok_or_else(|| bad("missing inner slab"))?;
            if src.i != columns::NW + i
                || slab.len() != (1 << 21)
                || split(src.i, 0) != (4, 12)
                || tail(src.i, 0) != 6
            {
                return Err(bad("inner polynomial order"));
            }
            addresses.push(slab.as_ptr().cast::<u8>());
        }
        let setup = cpu_external_inner_prepared_setup::<F>(context)?;
        let prefix = setup
            .expanded()
            .shared_matrix
            .as_field_slice()
            .get(..N * POS)
            .ok_or_else(|| bad("inner matrix prefix"))?;
        let key: Vec<_> = prefix.iter().map(|x| x.to_canonical_u64()).collect();
        let roots: Vec<_> = (0..2).flat_map(|i| table(P[i], ROOT[i])).collect();
        let mut residues = vec![[0u32; 2]; 2 * n * 4 * N];
        let shader = include_bytes!("inner.metal");
        clock.step("inner_setup", 0);
        extern "C" {
            fn inner_images(
                code: *const u8,
                len: usize,
                slabs: *const *const u8,
                n: u32,
                a: *const u64,
                roots: *const u32,
                dst: *mut u32,
            ) -> i32;
        }
        // The bridge waits on every batch before returning. All inputs are
        // immutable references and each coefficient of dst holds two limbs.
        let status = unsafe {
            inner_images(
                shader.as_ptr(),
                shader.len(),
                addresses.as_ptr(),
                n as u32,
                key.as_ptr(),
                roots.as_ptr().cast(),
                residues.as_mut_ptr().cast(),
            )
        };
        if status != 0 {
            return Err(bad("inner Metal transform"));
        }
        clock.step("inner_ntt", 0);
        let tw = [table(P[0], INV[0]), table(P[1], INV[1])];
        residues.par_chunks_exact_mut(N).enumerate().for_each(|(i, x)| {
            let j = i / (4 * n);
            inverse(x, &tw[j], P[j], SCALE[j]);
        });
        let (a, b) = residues.split_at(n * 4 * N);
        let images = a
            .par_chunks_exact(4 * N)
            .zip(b.par_chunks_exact(4 * N))
            .map(|(x, y)| {
                let coeff = x
                    .iter()
                    .zip(y)
                    .map(|(u, v)| {
                        let value = lift(u[0], v[0]) + (lift(u[1], v[1]) << 32);
                        F::from_u64(value.rem_euclid(FP) as u64)
                    })
                    .collect();
                RingVec::from_coeffs_with_ring_dim(coeff, N)
            })
            .collect::<R<Vec<_>>>()?;
        clock.step("inner_recover", 0);
        let check = std::env::var("AKITA_INNER").as_deref() == Ok("check");
        if check {
            for i in [0, columns::layout().d - 1, n - 1] {
                direct(i, sources[i].payload::<Source>()?, &key, &images[i])?
            }
        }
        eprintln!(
            "packed inner images {n} coefficients {} direct checks {}",
            n * 4 * N,
            if check { 12 } else { 0 }
        );
        Ok(images)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reach_requires_both_endpoints() {
        use super::super::super::Pack;
        let z = Pack::new(&[0; 8]);
        assert_eq!(inspected(&[z; 256]), (false, false, 256));
        for i in 0..8 {
            let mut w = [0; 8];
            w[i] = -4;
            let a = Pack::new(&w);
            w[i] = 3;
            let b = Pack::new(&w);
            assert_eq!(inspected(&[a, z]), (true, false, 2));
            assert_eq!(inspected(&[b, z]), (false, true, 2));
            assert_eq!(inspected(&[z, b, a, z]), (true, true, 3));
        }
    }
    #[test]
    fn signed_lift() {
        let high = i128::from(P[0]) * i128::from(P[1]) / 2;
        for z in [-high, -(1 << 56), -1, 0, 1, 1 << 56, high] {
            let [a, b] = P.map(|p| z.rem_euclid(i128::from(p)) as u32);
            assert_eq!(lift(a, b), z)
        }
        for j in 0..2 {
            let tw = table(P[j], INV[j]);
            let mut y = vec![[1, 1]; N];
            inverse(&mut y, &tw, P[j], SCALE[j]);
            assert_eq!(y[0], [1, 1]);
            assert!(y[1..].iter().all(|&x| x == [0, 0]));
        }
    }
}
