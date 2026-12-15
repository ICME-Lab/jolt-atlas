// I0233. The setup, outer commitment, Akita transcript and verifier are unmodified.
use akita_cpu_backend::{CpuBackend, GroupContext};
use akita_error::AkitaError;
use akita_params::BasisMode;
use akita_pcs::{custom_source::*, AkitaCommitmentScheme};
use akita_prover::SelectedProverOpeningData;
use akita_types::{
    Commitment, CommittedGroup, GroupBatchStatement, OpeningClaims, PolynomialGroupClaims, RingVec,
};
use akita_verifier::SetupPolicy;
use jolt_field::{One, Ring};
use rayon::prelude::*;
use sha3::{Digest, Sha3_256};
use std::{
    any::Any,
    borrow::Cow,
    fs,
    io::{self, Read, Write},
    sync::{Arc, Mutex},
    time::Instant,
};
type F = fp64::Field;
type E = fp64::ExtensionField;
type C = Signed<13>;
type R<T> = std::result::Result<T, AkitaError>;
const D: usize = 1024;
const M: usize = 373;
const S: usize = 32768;
const B: usize = 32;
const P: u64 = u64::MAX - 58;
const TAG: &[u8] = b"I0233/full-registered-root/v1";
fn bad(x: &str) -> AkitaError {
    AkitaError::InvalidInput(x.into())
}
fn receive(n: usize) -> Vec<u8> {
    let mut bytes = vec![0; n];
    io::stdin().lock().read_exact(&mut bytes).expect("worker response");
    bytes
}
fn send(bytes: &[u8]) {
    let mut out = io::stdout().lock();
    out.write_all(bytes).unwrap();
    out.flush().unwrap();
}
fn hash(parts: &[&[u8]]) -> [u8; 32] {
    let mut h = Sha3_256::new();
    for x in parts {
        h.update(x)
    }
    h.finalize().into()
}
fn hex(x: &[u8]) -> String {
    x.iter().map(|v| format!("{v:02x}")).collect()
}
fn field(a: &[u8]) -> F {
    let x = u64::from_le_bytes(a.try_into().unwrap());
    assert!(x < P);
    F::from_u64(x)
}
fn statement() -> ([u8; 32], Vec<E>, Vec<E>) {
    let seed = receive(32).try_into().unwrap();
    let mut v = receive((30 + M) * 16)
        .as_chunks::<16>()
        .0
        .iter()
        .map(|a| E::new(field(&a[..8]), field(&a[8..])))
        .collect::<Vec<_>>();
    let vals = v.split_off(30);
    (seed, v, vals)
}
fn rss() -> u64 {
    fs::read_to_string("/proc/self/status")
        .unwrap_or_default()
        .lines()
        .find(|x| x.starts_with("VmHWM:"))
        .map_or(0, |x| {
            x.split_whitespace().nth(1).unwrap().parse::<u64>().unwrap() * 1024
        })
}
fn metric(label: &str, clock: Instant) {
    eprintln!("time {label} {:.6} {}", clock.elapsed().as_secs_f64(), rss());
}
#[derive(Default)]
struct State {
    point: Vec<E>,
    parts: Vec<F>,
    passed: usize,
    calls: usize,
}
struct Source(usize, Arc<Mutex<State>>);
struct Batch<'a>(&'a [&'a Source]);
struct Operation;
static OP: Operation = Operation;

impl CommitmentSource<F> for Source {
    fn descriptor(&self) -> R<CommitSourceDescriptor> {
        CommitSourceDescriptor::new(30, 1 << 30, 1 << 30, CommitSourceClass::Dense, "atlas_w13_gpu")
    }
    fn committed_centered_reach(&self, m: u128, t: u128) -> R<(u128, u128)> {
        if t < 4095 || m <= t + 4095 {
            return Err(bad("centering"));
        }
        Ok((4095, 4095))
    }
    fn available_polynomial_types(&self, _: &CommitInnerPlan) -> R<AvailablePolynomialTypes> {
        Ok(AvailablePolynomialTypes::external_only())
    }
    fn external_inner_commitment_capability(
        &self,
        b: BackendKindId,
        _: &CommitInnerPlan,
    ) -> R<Option<ExternalInnerCommitmentCapability>> {
        let c = cpu_external_inner_commitment_capability::<Source, Operation, F>("full W13")?;
        if c.backend() != b {
            return Err(bad("owner"));
        }
        Ok(Some(c))
    }
    fn prepare_external_inner_commitment(
        &self,
        c: ExternalInnerCommitmentCapability,
        _: &CommitInnerPlan,
    ) -> R<PreparedExternalInnerCommitment<'_, F>> {
        PreparedExternalInnerCommitment::new(c, self, &OP, None)
    }
    fn represent_as(&self, _: PolynomialTypeSelection, _: &CommitInnerPlan) -> R<PolynomialRepresentation<'_, F>> {
        Err(bad("no ordinary representation"))
    }
}
impl SourceCoefficients<F> for Source {
    fn source_coefficients(&self) -> R<Cow<'_, [F]>> {
        Err(bad("no dense export"))
    }
}
impl RootPolyMeta<F> for Source {
    fn num_vars(&self) -> usize {
        30
    }
}
impl<const K: usize> RootPolyShape<F, K> for Source {
    fn num_ring_elems(&self) -> usize {
        (1 << 30) / K
    }
}
impl<const K: usize> RootOpeningSource<F, K> for Source {
    type OpeningView<'a> = SignedBlocks<'a>;
    type OpeningBatchView<'a> = Batch<'a>;
    fn opening_view(&self) -> R<SignedBlocks<'_>> {
        Err(bad("no single view"))
    }
    fn opening_batch<'a>(ps: &'a [&'a Self]) -> R<Batch<'a>> {
        if ps.len() != M
            || ps
                .iter()
                .enumerate()
                .any(|(i, s)| s.0 != i || !Arc::ptr_eq(&ps[0].1, &s.1))
        {
            return Err(bad("source order"));
        }
        Ok(Batch(ps))
    }
}
// F1578. Each modular result has already passed the inverse transform.
fn lift(v: &[[u8; 4]], i: usize) -> i128 {
    let a = i64::from(u32::from_le_bytes(v[i]));
    let b = i64::from(u32::from_le_bytes(v[v.len() / 2 + i]));
    assert!(a < 1073692673 && b < 1073668097);
    let t = ((b - a) * 357845678).rem_euclid(1073668097);
    let mut x = a + 1073692673 * t;
    if x > 576394784491376640 {
        x -= 1152789568982753281;
    }
    assert!(x.abs() <= 1 << 58);
    i128::from(x)
}
// Reconstruct individual coefficients without any transform or limb split.
fn direct(key: &[F], out: &[RingVec<F>], heights: &[u8]) {
    let h = heights.as_chunks::<2>().0;
    let cases = [
        (0, 0, 0, 0),
        (0, 31, 1, 1023),
        (159, 10, 0, 47),
        (271, 13, 1, 989),
        (360, 5, 0, 706),
        (371, 31, 1, 14),
        (372, 10, 0, 513),
        (372, 31, 1, 7),
    ];
    cases.into_par_iter().for_each(|(m, b, row, k)| {
        let salt = word(m as u32) ^ 0x230aa55a;
        let mut total = 0i128;
        for pos in 0..S {
            let first = (b * S + pos) * D;
            if (pos & 1023) >= usize::from(u16::from_le_bytes(h[m * D + (first >> 20)])) {
                continue;
            }
            let a = &key[(row * S + pos) * D..][..D];
            for (i, x) in a.iter().enumerate() {
                let j = first + ((D + k - i) & 1023);
                let w = i128::from(word(j as u32 ^ salt) % 8191) - 4095;
                let val = i128::from(x.to_canonical_u64()) * w;
                total += if i <= k { val } else { -val };
            }
        }
        assert_eq!(
            out[m].coeffs()[(b * 2 + row) * D + k].to_canonical_u64(),
            total.rem_euclid(i128::from(P)) as u64
        );
    });
}
impl ExternalInnerCommitmentOperation<F> for Operation {
    fn identity(&self) -> ExternalOperationIdentity {
        ExternalOperationIdentity::of::<Source, Operation, CpuPreparedSetup<F>>()
    }
    fn commit_group(
        &self,
        p: &CommitInnerPlan,
        sources: &[ExternalInnerCommitmentInput<'_>],
        ctx: &dyn Any,
    ) -> R<Vec<RingVec<F>>> {
        let start = Instant::now();
        if (
            p.ring_dimension,
            p.n_a,
            p.num_positions_per_block,
            p.num_live_blocks,
            p.num_digits_inner,
            p.log_basis_inner,
            sources.len(),
        ) != (D, 2, S, B, 1, 13, M)
        {
            return Err(bad("unexpected A layout"));
        }
        for (i, s) in sources.iter().enumerate() {
            assert_eq!(s.payload::<Source>()?.0, i);
        }
        let setup = cpu_external_inner_prepared_setup::<F>(ctx)?;
        let key = &setup.expanded().shared_matrix.as_field_slice()[..2 * S * D];
        send(b"K");
        for chunk in key.chunks(1 << 20) {
            let b = chunk
                .iter()
                .flat_map(|x| x.to_canonical_u64().to_le_bytes())
                .collect::<Vec<_>>();
            send(&b)
        }
        let bytes = receive(2 * M * B * 6 * D * 4);
        let v = bytes.as_chunks::<4>().0;
        let images = (0..M)
            .into_par_iter()
            .map(|m| {
                let a = (0..B * 2 * D)
                    .map(|j| {
                        let i = (m * B * 2 + (j / D)) * 3 * D + (j % D);
                        let z = lift(v, i) + (lift(v, i + D) << 22) + (lift(v, i + 2 * D) << 43);
                        F::from_u64(z.rem_euclid(i128::from(P)) as u64)
                    })
                    .collect();
                RingVec::from_coeffs_with_ring_dim(a, D)
            })
            .collect::<R<Vec<_>>>()?;
        metric("inner", start);
        let c = Instant::now();
        direct(key, &images, &fs::read("heights.bin").unwrap());
        metric("eight-direct", c);
        Ok(images)
    }
}
impl<const K: usize> SubringCoefficientPackingBatchKernel<Batch<'_>, F, E, K> for CpuBackend<F, E> {
    fn coefficient_packing_partials_batch(
        &self,
        _: Option<&CpuPreparedSetup<F>>,
        src: Batch<'_>,
        plan: SubringCoefficientPackingPlan<'_, E>,
    ) -> R<Vec<SubringCoefficientPackingPartials<F>>> {
        plan.validate::<K>(30)?;
        let mut data = src.0[0].1.lock().unwrap();
        let p = plan.tables.point();
        let x = &data.point;
        if K != D
            || p.basis() != BasisMode::Lagrange
            || p.num_live_blocks() != B
            || p.num_positions_per_block() != S
            || p.packing_point() != &x[..3]
            || p.tail_point() != &x[3..10]
            || p.position_point() != &x[10..25]
            || p.block_point() != &x[25..]
            || data.parts.len() != M * B * 256
        {
            return Err(bad("wrong partial point"));
        }
        data.passed += 1;
        data.parts
            .chunks_exact(B * 256)
            .map(|v| SubringCoefficientPackingPartials::new(p.geometry(), B, v.to_vec()))
            .collect()
    }
}
impl<const K: usize> OpeningBatchKernel<Batch<'_>, F, K> for CpuBackend<F, E> {
    fn evaluate_and_fold_batch(
        &self,
        _: Option<&CpuPreparedSetup<F>>,
        _: Batch<'_>,
        _: OpeningFoldPlan<'_, F>,
    ) -> R<Vec<OpeningFoldOutput<F, K>>> {
        Err(bad("no dense fold"))
    }
    fn decompose_fold_batch(
        &self,
        _: Option<&CpuPreparedSetup<F>>,
        src: Batch<'_>,
        plan: DecomposeFoldBatchPlan<'_>,
    ) -> R<CpuFoldResponses> {
        let start = Instant::now();
        let DecomposeFoldBatchPlan::Sparse {
            challenges,
            num_positions_per_block: S,
            num_digits: 1,
            log_basis: 13,
        } = plan
        else {
            return Err(bad("unexpected source fold"));
        };
        if K != D || plan.validate_uniform_batch(src.0.iter().map(|_| B))? != B || challenges.len() != M * B {
            return Err(bad("fold dimensions"));
        }
        let mut offsets = Vec::with_capacity(M * B * 31);
        for c in challenges {
            c.validate::<D>()?;
            if c.positions.len() != 31 {
                return Err(bad("sparsity"));
            }
            for (&a, &b) in c.positions.iter().zip(&c.coeffs) {
                if a % 8 != 0 || !matches!(b, -1 | 1) {
                    return Err(bad("subring challenge"));
                }
                offsets.push((a / 8) as u8 | if b < 0 { 128 } else { 0 });
            }
        }
        let mut data = src.0[0].1.lock().unwrap();
        assert!(data.passed > 0);
        data.calls += 1;
        send(b"Z");
        send(&offsets);
        let bytes = receive(S * D * 4);
        let z = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&x| i32::from_le_bytes(x))
            .collect::<Vec<_>>();
        assert!(z.par_iter().all(|x| x.unsigned_abs() <= 4095 * 31 * (M * B) as u32));
        metric("response", start);
        Ok(CpuFoldResponses::sparse(DecomposeFoldWitness::from_centered_flat::<K>(
            z,
        )?))
    }
}
fn main() -> Result<()> {
    let start = Instant::now();
    let args: Vec<_> = std::env::args().collect();
    let cat = fs::read("model.akita")?;
    let h = fs::read("heights.bin")?;
    assert_eq!(h.len(), M * D * 2);
    let anchor = |reg: &[u8]| hash(&[TAG, &hash(&[&cat]), &hash(&[&h]), reg]);
    let scheme = AkitaCommitmentScheme::<C>::new(TrustedScheduleCatalog::<C>::from_artifact_bytes(&cat, CHUNKS)?);
    let row = scheme.schedules().rows().next().unwrap();
    let gp = &row.profiles().final_group;
    let setup = scheme.setup_prover(30, M)?;
    metric("setup", start);
    if args[1] == "check" {
        let raw = fs::read("results/registered.bin")?;
        if hex(&anchor(&raw)) != args[2] {
            return Err("registration pin".into());
        }
        let vs = scheme.setup_verifier_for_schedule(&setup, row.schedule(), &row.profiles().opening_layout()?)?;
        drop(setup);
        let verifier = scheme.verifier(vs)?;
        metric("ready", start);
        let mut count = 0;
        while receive(1) == b"O" {
            let (seed, point, values) = statement();
            let n = u64::from_le_bytes(receive(8).try_into().unwrap());
            assert!(n < 1 << 20);
            let proof = receive(n as usize);
            let check = |p: Vec<E>, v: Vec<E>, b: &[u8], session: &[u8; 32], data: &[u8]| -> Result<()> {
                let g = parse(*gp, b)?;
                let claims = PolynomialGroupClaims::new(p, v, &g)?;
                let st = GroupBatchStatement::new(row.selection(), OpeningClaims::from_groups(vec![claims])?)?;
                verifier.batched_verify(data, session, st, BasisMode::Lagrange, SetupPolicy::Check(None))?;
                Ok(())
            };
            let now = Instant::now();
            check(point.clone(), values.clone(), &raw, &seed, &proof)?;
            metric("verify", now);
            if count == 0 {
                let now = Instant::now();
                let mut pt = point.clone();
                pt.swap(2, 10);
                assert!(check(pt, values.clone(), &raw, &seed, &proof).is_err());
                let mut vs = values.clone();
                vs[M - 1] += E::one();
                assert!(check(point.clone(), vs, &raw, &seed, &proof).is_err());
                let mut altered = raw.clone();
                altered[0] ^= 1;
                assert!(check(point.clone(), values.clone(), &altered, &seed, &proof).is_err());
                let mut s = seed;
                s[31] ^= 1;
                assert!(check(point.clone(), values.clone(), &raw, &s, &proof).is_err());
                let mut b = proof.clone();
                b[proof.len() / 2] ^= 1;
                assert!(check(point.clone(), values.clone(), &raw, &seed, &b).is_err());
                let mut b = proof.clone();
                b.push(0);
                assert!(check(point.clone(), values.clone(), &raw, &seed, &b).is_err());
                metric("six-rejections", now);
            }
            count += 1;
        }
        assert!(count > 0);
        eprintln!("verified {count} rejected 6");
        return Ok(());
    }
    assert_eq!(args[1], "prove");
    let start = Instant::now();
    let backend = CpuBackend::<F, E>::new(setup.expanded.clone())?;
    let shared = Arc::new(Mutex::new(State::default()));
    let handle = backend.import_source((0..M).map(|i| Source(i, shared.clone())).collect::<Vec<_>>())?;
    let reg = backend.commit(scheme.schedules(), &handle, GroupContext::explicit(gp))?;
    let bytes = coeff(&reg.committed_group);
    assert_eq!(bytes.len(), 256);
    metric("registration", start);
    send(b"R");
    send(&bytes);
    send(&anchor(&bytes));
    while receive(1) == b"O" {
        let start = Instant::now();
        let (session, point, values) = statement();
        let parts = receive(M * B * 256 * 8)
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| field(b))
            .collect::<Vec<_>>();
        *shared.lock().unwrap() = State {
            point: point.clone(),
            parts,
            ..Default::default()
        };
        let claims = PolynomialGroupClaims::new(point, values, reg.committed_group.clone())?;
        let opening = SelectedProverOpeningData::from_committed_claims::<C>(
            OpeningClaims::from_groups(vec![claims])?,
            vec![reg.private_handle.clone()],
            scheme.schedules(),
        )?;
        let proof = scheme.batched_prove(&setup, opening, &backend, &session, BasisMode::Lagrange)?;
        metric("authenticated", start);
        let mut data = shared.lock().unwrap();
        assert!(data.passed > 0 && data.calls > 0);
        eprintln!("callbacks {} {} {}", data.passed, data.calls, proof.len());
        *data = State::default();
        send(b"P");
        send(&(proof.len() as u64).to_le_bytes());
        send(&proof);
    }
    Ok(())
}
