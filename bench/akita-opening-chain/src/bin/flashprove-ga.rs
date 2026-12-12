use akita_config::{policy_of, proof_optimized::fp64, CommitmentConfig, TrustedScheduleCatalog};
use akita_cpu_backend::{CpuBackend, DensePoly, GroupContext};
use akita_params::{
    lagrange_weights, BasisMode, ChunkedWitnessCfg, CommittedGroupBatchProfile,
    GroupCommitPhaseParams, PolynomialGroupLayout, ScheduleLookupKey,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_prover::SelectedProverOpeningData;
use akita_schedules::ValidatedScheduleCatalog;
use akita_serialization::{AkitaSerialize, Compress};
use akita_types::{GroupBatchStatement, OpeningClaims, PolynomialGroupClaims};
use akita_verifier::SetupPolicy;
use jolt_field::{One, Ring, Zero};
use sha3::{Digest, Sha3_256};
type F = fp64::Field;
type E = fp64::ExtensionField;
type Cfg = fp64::Dense;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
// Reduced public smallness equation, one shared qa and two independent readers.
// No product tree, mask protocol, or inference claim.
const N: usize = 16;
const S: usize = 1 << N;
const M: usize = 128;
const K: usize = 128;
const T: usize = 128;
const R: usize = 64;
const A: usize = 4;
fn e(x: usize) -> E {
    E::from_u64(x as u64)
}
fn lift(f: F) -> E {
    E::new(f, F::zero())
}
fn absorb(h: &mut Sha3_256, x: E) {
    h.update(x.c0().to_canonical_u64().to_le_bytes());
    h.update(x.c1().to_canonical_u64().to_le_bytes());
}
fn challenge(h: &Sha3_256) -> E {
    let bytes = h.clone().finalize();
    let reduce = |part: &[u8]| {
        part.iter().fold(F::zero(), |v, &b| {
            v * F::from_u64(256) + F::from_u64(b as u64)
        })
    };
    E::new(reduce(&bytes[..16]), reduce(&bytes[16..]))
}
fn draw(h: &mut Sha3_256) -> E {
    let z = challenge(h);
    absorb(h, z);
    z
}
fn enc(out: &mut Vec<u8>, x: E) {
    for f in [x.c0(), x.c1()] {
        out.extend(f.to_canonical_u64().to_le_bytes())
    }
}
fn pow(mut x: E, mut n: usize) -> E {
    let mut v = e(1);
    while n > 0 {
        if n & 1 == 1 {
            v *= x
        }
        n >>= 1;
        x *= x
    }
    v
}
fn dot(a: &[E], b: &[E]) -> E {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(e(0), |s, (&x, &y)| s + x * y)
}
fn contract(v: &mut Vec<E>, z: E) {
    for i in 0..v.len() / 2 {
        v[i] = v[2 * i] + z * (v[2 * i + 1] - v[2 * i])
    }
    v.truncate(v.len() / 2)
}
fn sample(h: &mut Sha3_256, n: usize) -> Vec<E> {
    lagrange_weights(&(0..n).map(|_| draw(h)).collect::<Vec<_>>()).unwrap()
}
fn trits(h: &mut Sha3_256) -> Vec<i8> {
    let mut v = vec![];
    for i in 0..K * T / 128 {
        let mut g = h.clone();
        g.update((i as u64).to_le_bytes());
        for x in g.finalize() {
            for j in 0..4 {
                v.push(match (x >> (2 * j)) & 3 {
                    1 => 1,
                    3 => -1,
                    _ => 0,
                })
            }
        }
    }
    h.update(v.iter().map(|&x| x as u8).collect::<Vec<_>>());
    v
}
struct Read {
    start: usize,
    off: usize,
    stride: usize,
    phi: Vec<E>,
}
fn reads(h: &mut Sha3_256, seg: u8) -> Vec<Read> {
    let mut out = vec![];
    let mut off = 0;
    for bits in if seg == 0 { vec![7, 1] } else { vec![7; 9] } {
        let phi = sample(h, bits);
        let stride = M / phi.len();
        for b in 0..stride {
            out.push(Read {
                start: b * phi.len(),
                off: off + b,
                stride,
                phi: phi.clone(),
            })
        }
        off += K * stride;
    }
    out
}
// Compressed local numbering. LP2 takes power zero, followed by TIE and READ slots.
fn weights(rr: &[Read], cf: &[i8], chi: E, tail: E) -> (Vec<Vec<E>>, E, Vec<E>) {
    let mut w = vec![vec![e(0); S]; A];
    let mut row = vec![e(0); M];
    let mut col = vec![];
    let mut bias = e(2 * T * M);
    for i in 0..S {
        w[3][i] = e(1 << (i % 32))
    }
    for i in 0..M {
        row[i] = chi * pow(chi, T * (i / 3)) * e(1 << (20 * (i % 3)))
    }
    let mut beta = pow(chi, 1 + T * R);
    for r in rr {
        for (i, &f) in r.phi.iter().enumerate() {
            row[r.start + i] += beta * f
        }
        beta *= pow(chi, T)
    }
    let mut p = e(1);
    for u in 0..T {
        for i in 0..M {
            let a = row[i] * p;
            w[2][u * 2 * M + i] = a;
            w[2][u * 2 * M + M + i] = a * e(1024);
            bias += a * e(1 << 17)
        }
        p *= chi;
    }
    let mut pad = tail;
    for j in 0..K {
        let l = cf[j * T..(j + 1) * T]
            .iter()
            .rev()
            .fold(e(0), |a, &x| a * chi + e((x + 1) as usize) - e(1));
        assert_ne!(l, e(0));
        col.push(l);
        for i in 0..R {
            w[0][j * R + i] = if i < M.div_ceil(3) {
                e(0) - chi * pow(chi, T * i) * l
            } else {
                pad *= tail;
                pad
            };
        }
        let mut beta = pow(chi, 1 + T * R);
        for r in rr {
            let idx = 2 * (r.off + j * r.stride);
            w[1][idx] = e(0) - beta * l;
            w[1][idx + 1] = w[1][idx] * E::new(F::zero(), F::one());
            beta *= pow(chi, T);
        }
    }
    (w, bias, col)
}
fn main() -> Result<()> {
    let chunks = ChunkedWitnessCfg::default_non_chunked();
    let policy = policy_of::<Cfg>(chunks);
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::new(N, 1));
    let plan = akita_planner::find_schedule(
        &key,
        Cfg::committed_source_contract()?,
        &[],
        &policy,
        Cfg::ring_challenge_config,
    )?;
    let profile =
        GroupCommitPhaseParams::try_from_params(key.final_group, &plan.schedule.root.params)?;
    let profiles = CommittedGroupBatchProfile {
        final_group: profile,
        precommitteds: vec![],
    };
    let catalog = TrustedScheduleCatalog::<Cfg>::new(
        ValidatedScheduleCatalog::try_new(
            Cfg::schedule_family_name(),
            [(profiles, plan.schedule)],
            &policy,
            Cfg::ring_challenge_config,
        )?,
        chunks,
    )?;
    let selection = catalog.resolve_key(&key)?.selection();
    let scheme = AkitaCommitmentScheme::new(catalog);
    let setup = scheme.setup_prover(N, 1)?;
    let backend = CpuBackend::new(setup.expanded.clone())?;
    let verifier = scheme.verifier(scheme.setup_verifier(&setup)?)?;
    let commit = |v: &[F]| -> Result<_> {
        let src = backend.import_source(vec![DensePoly::from_field_evals(N, v)?])?;
        Ok(backend.commit(
            scheme.schedules(),
            &src,
            GroupContext::scheduler_without_precommitted_groups(),
        )?)
    };
    let mut data = vec![vec![F::zero(); S]; A];
    let cell = |j: usize, i: usize| ((i * 31 + j * 17 + i * j * 7 + 13) % 101) as i32 - 50;
    for j in 0..K {
        for i in 0..M {
            data[0][j * R + i / 3] +=
                (e((cell(j, i) + 50) as usize) - e(50)).c0() * F::from_u64(1 << (20 * (i % 3)))
        }
    }
    let qa = commit(&data[0])?;
    for seg in 0..2u8 {
        let mut h = Sha3_256::new();
        h.update(b"ga-qa-fp64-test-v1");
        h.update([seg]);
        let bind = |h: &mut Sha3_256, g: &_| -> Result<()> {
            let mut b = vec![];
            AkitaSerialize::serialize_with_mode(g, &mut b, Compress::No)?;
            h.update(b);
            Ok(())
        };
        bind(&mut h, &qa.committed_group)?;
        let rr = reads(&mut h, seg);
        data[1].fill(F::zero());
        for r in &rr {
            for j in 0..K {
                let v = r.phi.iter().enumerate().fold(e(0), |a, (i, &x)| {
                    a + x * (e((cell(j, r.start + i) + 50) as usize) - e(50))
                });
                let k = 2 * (r.off + j * r.stride);
                data[1][k] = v.c0();
                data[1][k + 1] = v.c1();
            }
        }
        let u3 = commit(&data[1])?;
        bind(&mut h, &u3.committed_group)?;
        let cf = trits(&mut h);
        let mut count = [0usize; 2048];
        for u in 0..T {
            for i in 0..M {
                let z = (0..K)
                    .map(|j| cell(j, i) * cf[j * T + u] as i32)
                    .sum::<i32>()
                    + (1 << 17);
                assert!((0..1 << 18).contains(&z));
                for c in 0..2 {
                    let d = ((z as usize) >> (10 * c)) & 1023;
                    count[d * 2 + c] += 1;
                    data[2][u * 2 * M + c * M + i] = F::from_u64(d as u64)
                }
            }
        }
        for i in 0..S {
            data[3][i] = F::from_u64(((count[i / 32] >> (i % 32)) & 1) as u64)
        }
        let zz = commit(&data[2])?;
        let bz = commit(&data[3])?;
        bind(&mut h, &zz.committed_group)?;
        bind(&mut h, &bz.committed_group)?;
        let chi = draw(&mut h);
        let tail = draw(&mut h);
        let (weights, target, l) = weights(&rr, &cf, chi, tail);
        // A single precombined scalar loses a direction unless lambda is proportional to rho.
        let rho = draw(&mut h);
        let diff = l[0] * rho - l[1];
        assert_ne!(diff, e(0));
        let (a, b) = (lift(data[0][0]), lift(data[0][R]));
        assert_eq!(a + rho * b, (a + rho) + rho * (b - e(1)));
        assert_ne!(l[0] * a + l[1] * b, l[0] * (a + rho) + l[1] * (b - e(1)));
        let mut x: Vec<Vec<E>> = data
            .iter()
            .map(|v| v.iter().copied().map(lift).collect())
            .collect();
        let mut w = weights.clone();
        assert_eq!((0..A).fold(e(0), |v, k| v + dot(&x[k], &w[k])), target);
        for (k, i) in [(0, 0), (0, 43), (1, 0), (1, 1), (2, 0), (2, M), (3, 0)] {
            assert_ne!(w[k][i], e(0))
        }
        let mut out = vec![];
        enc(&mut out, chi);
        out.extend(cf.iter().map(|&v| v as u8));
        for &v in &l {
            enc(&mut out, v)
        }
        for vs in [&x, &w] {
            for v in vs.iter().flatten() {
                enc(&mut out, *v)
            }
        }
        let mut messages = [[e(0); 2]; N];
        let mut point = vec![];
        for msg in &mut messages {
            let (mut c0, mut c2) = (e(0), e(0));
            for k in 0..A {
                for (a, b) in x[k].chunks_exact(2).zip(w[k].chunks_exact(2)) {
                    c0 += a[0] * b[0];
                    c2 += (a[1] - a[0]) * (b[1] - b[0]);
                }
            }
            absorb(&mut h, c0);
            absorb(&mut h, c2);
            let r = draw(&mut h);
            point.push(r);
            for v in [c0, c2, r] {
                enc(&mut out, v)
            }
            *msg = [c0, c2];
            for v in x.iter_mut().chain(w.iter_mut()) {
                contract(v, r)
            }
        }
        // Replay from public commitments, without consulting any source polynomial.
        let verify_reduction = |msgs: &[[E; 2]; N], values: [E; A]| -> Result<_> {
            let mut vh = Sha3_256::new();
            vh.update(b"ga-qa-fp64-test-v1");
            vh.update([seg]);
            bind(&mut vh, &qa.committed_group)?;
            let reads_v = reads(&mut vh, seg);
            bind(&mut vh, &u3.committed_group)?;
            let cf_v = trits(&mut vh);
            bind(&mut vh, &zz.committed_group)?;
            bind(&mut vh, &bz.committed_group)?;
            let c = draw(&mut vh);
            let t = draw(&mut vh);
            let (coeff, mut sum, _) = crate::weights(&reads_v, &cf_v, c, t);
            draw(&mut vh);
            let mut challenges = vec![];
            for &[a, b] in msgs {
                absorb(&mut vh, a);
                absorb(&mut vh, b);
                let r = draw(&mut vh);
                challenges.push(r);
                sum = a + r * (sum - a - a + (r - e(1)) * b);
            }
            let eq = lagrange_weights(&challenges)?;
            let mut rhs = e(0);
            for k in 0..A {
                rhs += dot(&eq, &coeff[k]) * values[k];
                absorb(&mut vh, values[k]);
            }
            if sum != rhs {
                return Err("inconsistent smallness reduction".into());
            }
            Ok((challenges, vh))
        };
        let values = std::array::from_fn(|i| x[i][0]);
        for v in values {
            enc(&mut out, v);
            absorb(&mut h, v)
        }
        let (vp, vh) = verify_reduction(&messages, values)?;
        assert_eq!(vp, point);
        assert_eq!(vh.clone().finalize(), h.clone().finalize());
        for i in 0..N * 2 {
            let mut bad = messages;
            bad[i / 2][i % 2] += e(1);
            assert!(verify_reduction(&bad, values).is_err());
        }
        let mut size = 0;
        for (k, g) in [&qa, &u3, &zz, &bz].iter().enumerate() {
            let mut hh = h.clone();
            hh.update([k as u8]);
            let session = hh.finalize().to_vec();
            let claims = OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
                point.clone(),
                vec![x[k][0]],
                g.committed_group.clone(),
            )?])?;
            let opening = SelectedProverOpeningData::from_committed_claims::<Cfg>(
                claims,
                vec![g.private_handle.clone()],
                scheme.schedules(),
            )?;
            let proof =
                scheme.batched_prove(&setup, opening, &backend, &session, BasisMode::Lagrange)?;
            size += proof.len();
            let check = |v: E| -> Result<()> {
                let claims = OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
                    point.clone(),
                    vec![v],
                    &g.committed_group,
                )?])?;
                verifier.batched_verify(
                    &proof,
                    &session,
                    GroupBatchStatement::new(selection, claims)?,
                    BasisMode::Lagrange,
                    SetupPolicy::Check(None),
                )?;
                Ok(())
            };
            check(x[k][0])?;
            assert!(check(x[k][0] + e(1)).is_err());
        }
        if let Some(dir) = std::env::args().nth(1) {
            std::fs::write(format!("{dir}/ga{seg}.bin"), out)?
        }
        println!("reader={seg} reads={} rounds={N} openings=4 bytes={size} verified=4 altered_values_rejected=4 altered_coefficients_rejected=32 scalar_fold_collision=true",rr.len());
    }
    Ok(())
}
