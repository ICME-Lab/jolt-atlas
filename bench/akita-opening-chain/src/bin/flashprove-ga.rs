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
// --lookup and --matrices enable masked digit lookup. No inference or hiding claim.
const N: usize = 16;
const S: usize = 1 << N;

const K: usize = 128;
const T: usize = 128;
const R: usize = 64;
#[path = "flashprove-ga/lookup.rs"]
mod lookup;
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
fn trits(h: &mut Sha3_256, cols: usize) -> Vec<i8> {
    let mut v = vec![];
    for i in 0..cols * T / 128 {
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
// (cell rows, number of parts, runs per part). Matrix order follows 11.2 and 11.3.
// Reduced dimensions preserve the run counts, not the model's tensor shapes.
struct Matrix {
    name: &'static str,
    rows: usize,
    parts: Vec<(usize, usize)>,
    offset: usize,
    source: usize,
    base: usize,
}
struct Layout {
    mat: Vec<Matrix>,
    cols: usize,
    m: usize,
}
impl Layout {
    fn new(seg: u8, many: bool) -> Self {
        let qa = if seg == 0 {
            vec![(1, 1), (1, 64)]
        } else {
            vec![(9, 1)]
        };
        let layout = if !many {
            vec![("qa", 128, qa)]
        } else if seg == 0 {
            vec![
                ("af0", 32, vec![(5, 1)]),
                ("af1", 32, vec![(5, 1)]),
                ("af2", 32, vec![(5, 1)]),
                ("ad", 32, vec![(2, 32)]),
                ("ar", 16, vec![(4, 8)]),
                ("b", 16, vec![(3, 1)]),
                ("qa", 64, qa),
                ("xbO", 16, vec![(1, 1)]),
                ("xbI", 16, vec![(4, 1)]),
            ]
        } else {
            vec![
                ("as", 64, vec![(3, 1)]),
                ("ah", 32, vec![(8, 8)]),
                ("ao", 64, vec![(1, 1)]),
                ("bA", 32, vec![(3, 1)]),
                ("qa", 64, qa),
            ]
        };
        let mut mat = vec![];
        let mut m = 0;
        let mut at = 0;
        for (name, rows, parts) in layout {
            let (source, base) = if name == "qa" {
                (0, 0)
            } else {
                let b = at;
                at += K * R;
                (5, b)
            };
            mat.push(Matrix {
                name,
                rows,
                parts,
                offset: m,
                source,
                base,
            });
            m += rows;
        }
        assert_eq!(m, if many { 256 } else { 128 });
        Self {
            cols: K * mat.len(),
            mat,
            m,
        }
    }
    fn pack(&self, seg: u8, data: &mut [Vec<F>], source: usize) {
        data[source].fill(F::zero());
        for m in self.mat.iter().filter(|m| m.source == source) {
            for j in 0..K {
                for i in 0..m.rows {
                    data[source][m.base + j * R + i / 3] +=
                        m.cell(seg, j, i).c0() * F::from_u64(1 << (20 * (i % 3)));
                }
            }
        }
    }
    fn reads(&self, h: &mut Sha3_256) -> Vec<Read> {
        let mut out = vec![];
        let mut off = 0;
        for (mu, m) in self.mat.iter().enumerate() {
            for &(parts, stride) in &m.parts {
                for _ in 0..parts {
                    let phi = sample(h, (m.rows / stride).ilog2() as usize);
                    for b in 0..stride {
                        out.push(Read {
                            mu,
                            start: b * phi.len(),
                            off: off + b,
                            stride,
                            phi: phi.clone(),
                        })
                    }
                    off += K * stride;
                }
            }
        }
        assert!(2 * off <= S);
        out
    }
}
impl Matrix {
    fn value(&self, seg: u8, j: usize, i: usize) -> i32 {
        let salt = if self.name == "qa" {
            0
        } else {
            self.base / 64 + seg as usize * 11 + 7
        };
        ((i * 31 + j * 17 + i * j * 7 + 13 + salt) % 101) as i32 - 50
    }
    fn cell(&self, seg: u8, j: usize, i: usize) -> E {
        e((self.value(seg, j, i) + 50) as usize) - e(50)
    }
}
struct Read {
    mu: usize,
    start: usize,
    off: usize,
    stride: usize,
    phi: Vec<E>,
}
fn weights<const A: usize>(
    layout: &Layout,
    rr: &[Read],
    cf: &[i8],
    chi: E,
    tail: E,
) -> (Vec<Vec<E>>, E, Vec<E>) {
    let mut w = vec![vec![e(0); S]; A];
    let mut row = vec![e(0); layout.m];
    let mut bias = e(2 * T * layout.m);
    for i in 0..S {
        w[3][i] = e(1 << (i % 32))
    }
    let col: Vec<_> = cf
        .chunks_exact(T)
        .map(|v| {
            v.iter()
                .rev()
                .fold(e(0), |a, &x| a * chi + e((x + 1) as usize) - e(1))
        })
        .collect();
    assert!(col.iter().all(|&x| x != e(0)));
    let step = pow(chi, T);
    let mut beta = chi;
    let mut pad = tail;
    for (mu, m) in layout.mat.iter().enumerate() {
        let n = m.rows.div_ceil(3);
        for i in 0..m.rows {
            row[m.offset + i] = beta * pow(step, i / 3) * e(1 << (20 * (i % 3)))
        }
        for j in 0..K {
            for i in 0..R {
                w[m.source][m.base + j * R + i] = if i < n {
                    e(0) - beta * pow(step, i) * col[mu * K + j]
                } else {
                    pad *= tail;
                    pad
                };
            }
        }
        beta *= pow(step, n.next_power_of_two());
    }
    for r in rr {
        let m = &layout.mat[r.mu];
        for (i, &f) in r.phi.iter().enumerate() {
            row[m.offset + r.start + i] += beta * f
        }
        for j in 0..K {
            let idx = 2 * (r.off + j * r.stride);
            w[1][idx] = e(0) - beta * col[r.mu * K + j];
            w[1][idx + 1] = w[1][idx] * E::new(F::zero(), F::one());
        }
        beta *= step;
    }
    let mut power = e(1);
    for u in 0..T {
        for (i, &v) in row.iter().enumerate() {
            let a = v * power;
            let ix = u * 2 * layout.m + i;
            w[2][ix] = a;
            w[2][ix + layout.m] = a * e(1024);
            bias += a * e(1 << 17)
        }
        power *= chi;
    }
    (w, bias, col)
}
#[path = "flashprove-ga/replay.rs"]
mod replay;
fn main() -> Result<()> {
    if std::env::args().nth(1).as_deref() == Some("--integer-replay") {
        return replay::run(&std::env::args().nth(2).ok_or("missing replay directory")?);
    }
    if std::env::args().any(|v| v == "--matrices") {
        run::<6>()
    } else if std::env::args().any(|v| v == "--lookup") {
        run::<5>()
    } else {
        run::<4>()
    }
}
fn run<const A: usize>() -> Result<()> {
    let domain: &[u8] = if A == 6 {
        b"ga-matrices-v1"
    } else if A >= 5 {
        b"ga-qa-lookup-v2"
    } else {
        b"ga-qa-fp64-test-v1"
    };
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
    let group = std::env::args().any(|s| s == "--group");
    let mut rows = vec![(profiles.clone(), plan.schedule.clone())];
    let mut batch_selection = None;
    if group {
        use akita_planner::emit::{GroupedGenerationRequest, PrecommittedProducer};
        let base = akita_schedules::ResolvedScheduleRow::try_new(profiles, plan.schedule, &policy)?;
        let contract = Cfg::committed_source_contract()?;
        let producer = PrecommittedProducer::try_new(profile, contract)?;
        let request = GroupedGenerationRequest::new(key.final_group, vec![producer; A - 1]);
        let mut adapted = policy.clone();
        adapted.opening_basis_range.0 = adapted
            .opening_basis_range
            .0
            .max(profile.outer.digits.log_basis);
        let schedule = akita_planner::find_adapted_schedule(
            &base,
            &request,
            contract,
            &adapted,
            Cfg::ring_challenge_config,
        )?
        .schedule;
        let final_group =
            GroupCommitPhaseParams::try_from_params(key.final_group, &schedule.root.params)?;
        if final_group != profile {
            return Err("group schedule requires another final commitment".into());
        }
        let batch = CommittedGroupBatchProfile {
            final_group,
            precommitteds: request.key().precommitteds,
        };
        let row = akita_schedules::ResolvedScheduleRow::try_new(
            batch.clone(),
            schedule.clone(),
            &policy,
        )?;
        rows.push((batch, schedule));
        batch_selection = Some(row.selection());
    }
    let catalog = TrustedScheduleCatalog::<Cfg>::new(
        ValidatedScheduleCatalog::try_new(
            Cfg::schedule_family_name(),
            rows,
            &policy,
            Cfg::ring_challenge_config,
        )?,
        chunks,
    )?;
    let selection = catalog.resolve_key(&key)?.selection();
    let scheme = AkitaCommitmentScheme::new(catalog);
    let setup = scheme.setup_prover(N, if group { A } else { 1 })?;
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
    Layout::new(0, A == 6).pack(0, &mut data, 0);
    let qa = commit(&data[0])?;
    for seg in 0..2u8 {
        let mut h = Sha3_256::new();
        h.update(domain);
        h.update([seg]);
        let bind = |h: &mut Sha3_256, g: &_| -> Result<()> {
            let mut b = vec![];
            AkitaSerialize::serialize_with_mode(g, &mut b, Compress::No)?;
            h.update(b);
            Ok(())
        };
        let mask = if A >= 5 {
            data[4] = lookup::fresh()?;
            let m = commit(&data[4])?;
            bind(&mut h, &m.committed_group)?;
            Some(m)
        } else {
            None
        };
        bind(&mut h, &qa.committed_group)?;
        let layout = Layout::new(seg, A == 6);
        let local = if A == 6 {
            layout.pack(seg, &mut data, 5);
            let g = commit(&data[5])?;
            bind(&mut h, &g.committed_group)?;
            Some(g)
        } else {
            None
        };
        let rr = layout.reads(&mut h);
        if A == 6 {
            assert_eq!(rr.len(), [184, 80][seg as usize]);
            println!(
                "reader={seg} matrices={} U3_entries={}",
                layout.mat.len(),
                rr.len() * K
            )
        }
        data[1].fill(F::zero());
        for r in &rr {
            for j in 0..K {
                let v = r.phi.iter().enumerate().fold(e(0), |a, (i, &x)| {
                    a + x * layout.mat[r.mu].cell(seg, j, r.start + i)
                });
                let k = 2 * (r.off + j * r.stride);
                data[1][k] = v.c0();
                data[1][k + 1] = v.c1();
            }
        }
        let u3 = commit(&data[1])?;
        bind(&mut h, &u3.committed_group)?;
        let cf = trits(&mut h, layout.cols);
        let mut count = [0usize; 2048];
        for (mu, m) in layout.mat.iter().enumerate() {
            for u in 0..T {
                for i in 0..m.rows {
                    let z = (0..K)
                        .map(|j| m.value(seg, j, i) * cf[(mu * K + j) * T + u] as i32)
                        .sum::<i32>()
                        + (1 << 17);
                    assert!((0..1 << 18).contains(&z));
                    for c in 0..2 {
                        let d = ((z as usize) >> (10 * c)) & 1023;
                        count[d * 2 + c] += 1;
                        data[2][u * 2 * layout.m + c * layout.m + m.offset + i] =
                            F::from_u64(d as u64)
                    }
                }
            }
        }
        for i in 0..S {
            data[3][i] = F::from_u64(((count[i / 32] >> (i % 32)) & 1) as u64)
        }
        let pre = h.clone();
        let zz = commit(&data[2])?;
        let bz = commit(&data[3])?;
        bind(&mut h, &zz.committed_group)?;
        bind(&mut h, &bz.committed_group)?;
        let mut lookup_seed = h.clone();
        let shift = draw(&mut lookup_seed);
        let alpha = draw(&mut lookup_seed);
        let mut tape = vec![];
        let extra = if A >= 5 {
            Some(lookup::lookup(layout.m, &mut h, Some(&data), &mut tape)?)
        } else {
            None
        };
        let chi = draw(&mut h);
        let tail = draw(&mut h);
        let (mut weights, mut target, l) = weights::<A>(&layout, &rr, &cf, chi, tail);
        if let Some(ext) = extra {
            ext.join(&mut weights, &mut target);
            // Recommit invalid witnesses and rerun every lookup challenge.
            // Each change preserves the old total count. Case 2 also preserves
            // every multiplicity in the field by carrying two units into bit 1.
            for case in 0..3 {
                let mut bad = data.clone();
                let idx = count.iter().position(|n| n % 2 == 1).unwrap() * 32;
                match case {
                    0 => bad[2][layout.m] = F::from_u64(256),
                    1 => {
                        let other = count.iter().position(|n| n % 2 == 0).unwrap() * 32;
                        bad[3][idx] = F::zero();
                        bad[3][other] = F::one()
                    }
                    _ => {
                        bad[3][idx] += F::from_u64(2);
                        bad[3][idx + 1] -= F::one()
                    }
                }
                let mut g = pre.clone();
                bind(&mut g, &commit(&bad[2])?.committed_group)?;
                bind(&mut g, &commit(&bad[3])?.committed_group)?;
                let check = lookup::lookup(layout.m, &mut g, Some(&bad), &mut vec![])?;
                let mut total = check.constant;
                for (v, k) in [(&check.zz, 2), (&check.bz, 3), (&check.mask, 4)] {
                    for (&w, &f) in v.iter().zip(&bad[k]) {
                        total += w * lift(f)
                    }
                }
                assert_ne!(total, e(0));
            }
        }
        // A single precombined scalar loses a direction unless lambda is proportional to rho.
        let rho = draw(&mut h);
        let qa_idx = layout.mat.iter().position(|m| m.name == "qa").unwrap() * K;
        let lqa = &l[qa_idx..];
        let diff = lqa[0] * rho - lqa[1];
        assert_ne!(diff, e(0));
        let (a, b) = (lift(data[0][0]), lift(data[0][R]));
        assert_eq!(a + rho * b, (a + rho) + rho * (b - e(1)));
        assert_ne!(
            lqa[0] * a + lqa[1] * b,
            lqa[0] * (a + rho) + lqa[1] * (b - e(1))
        );
        let mut x: Vec<Vec<E>> = data
            .iter()
            .map(|v| v.iter().copied().map(lift).collect())
            .collect();
        let mut w = weights.clone();
        assert_eq!((0..A).fold(e(0), |v, k| v + dot(&x[k], &w[k])), target);
        for (k, i) in [
            (0, 0),
            (0, 43),
            (1, 0),
            (1, 1),
            (2, 0),
            (2, layout.m),
            (3, 0),
        ] {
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
        let verify_reduction =
            |transcript: &[E], msgs: &[[E; 2]; N], values: [E; A]| -> Result<_> {
                let mut vh = Sha3_256::new();
                vh.update(domain);
                vh.update([seg]);
                if let Some(m) = &mask {
                    bind(&mut vh, &m.committed_group)?
                }
                bind(&mut vh, &qa.committed_group)?;
                if let Some(g) = &local {
                    bind(&mut vh, &g.committed_group)?
                }
                let reads_v = layout.reads(&mut vh);
                bind(&mut vh, &u3.committed_group)?;
                let cf_v = trits(&mut vh, layout.cols);
                bind(&mut vh, &zz.committed_group)?;
                bind(&mut vh, &bz.committed_group)?;
                let extra = if A >= 5 {
                    if transcript.len() != tape.len() {
                        return Err("wrong tape length".into());
                    }
                    Some(lookup::lookup(
                        layout.m,
                        &mut vh,
                        None,
                        &mut transcript.to_vec(),
                    )?)
                } else {
                    None
                };
                let c = draw(&mut vh);
                let t = draw(&mut vh);
                let (mut coeff, mut sum, _) = crate::weights::<A>(&layout, &reads_v, &cf_v, c, t);
                if let Some(ext) = extra {
                    ext.join(&mut coeff, &mut sum)
                }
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
        let (vp, vh) = verify_reduction(&tape, &messages, values)?;
        assert_eq!(vp, point);
        assert_eq!(vh.clone().finalize(), h.clone().finalize());
        for i in 0..N * 2 {
            let mut bad = messages;
            bad[i / 2][i % 2] += e(1);
            assert!(verify_reduction(&tape, &bad, values).is_err());
        }
        if A >= 5 {
            for index in [0, 4, 100, 200, tape.len() / 2, tape.len() - 1] {
                let mut bad = tape.clone();
                bad[index] += e(1);
                assert!(verify_reduction(&bad, &messages, values).is_err())
            }
            println!(
                "lookup_scalars={} lookup_mutations_rejected=6 invalid_witness_residuals=3",
                tape.len()
            );
        }
        let mut size = 0;
        for (k, g) in [&qa, &u3, &zz, &bz]
            .into_iter()
            .chain(mask.iter())
            .chain(local.iter())
            .enumerate()
        {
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
        if let Some(batch) = batch_selection {
            let inputs: Vec<_> = [&qa, &u3, &zz, &bz]
                .into_iter()
                .chain(mask.iter())
                .chain(local.iter())
                .collect();
            let mut hash = h.clone();
            hash.update(b"grouped");
            let session = hash.finalize().to_vec();
            let claims = OpeningClaims::from_groups(
                inputs
                    .iter()
                    .enumerate()
                    .map(|(k, g)| {
                        PolynomialGroupClaims::new(
                            point.clone(),
                            vec![values[k]],
                            g.committed_group.clone(),
                        )
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()?,
            )?;
            let opening = SelectedProverOpeningData::from_committed_claims::<Cfg>(
                claims,
                inputs.iter().map(|g| g.private_handle.clone()).collect(),
                scheme.schedules(),
            )?;
            let proof =
                scheme.batched_prove(&setup, opening, &backend, &session, BasisMode::Lagrange)?;
            let check = |v: [E; A]| -> Result<()> {
                let claims = OpeningClaims::from_groups(
                    inputs
                        .iter()
                        .enumerate()
                        .map(|(k, g)| {
                            PolynomialGroupClaims::new(
                                point.clone(),
                                vec![v[k]],
                                &g.committed_group,
                            )
                        })
                        .collect::<std::result::Result<Vec<_>, _>>()?,
                )?;
                verifier.batched_verify(
                    &proof,
                    &session,
                    GroupBatchStatement::new(batch, claims)?,
                    BasisMode::Lagrange,
                    SetupPolicy::Check(None),
                )?;
                Ok(())
            };
            check(values)?;
            let eq = lagrange_weights(&point)?;
            let mut bad = values;
            bad[0] += dot(&eq, &weights[1]);
            bad[1] -= dot(&eq, &weights[0]);
            assert_ne!(bad, values);
            assert!(verify_reduction(&tape, &messages, bad).is_ok());
            assert!(check(bad).is_err());
            println!(
                "reader={seg} grouped_bytes={} grouped_verified=true cancelling_pair_rejected=true",
                proof.len()
            );
        }
        if A >= 5 {
            enc(&mut out, shift);
            enc(&mut out, alpha)
        }
        if let Some(dir) = std::env::args().skip(1).find(|s| !s.starts_with("--")) {
            std::fs::write(format!("{dir}/ga{seg}.bin"), out)?
        }
        println!("reader={seg} reads={} rounds={N} openings={A} bytes={size} verified={A} altered_values_rejected={A} altered_coefficients_rejected=32 scalar_fold_collision=true",rr.len());
    }
    Ok(())
}
