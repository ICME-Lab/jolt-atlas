// Research statements share the Akita configuration, transcript and integer codecs.
mod block;
mod response;
use akita_config::{policy_of, proof_optimized::fp64, CommitmentConfig, TrustedScheduleCatalog};
use akita_cpu_backend::{CpuBackend, DensePoly, GroupContext};
use akita_params::{
    sis::CommittedSourceClass, BasisMode, ChunkedWitnessCfg, CommittedGroupBatchProfile, DecompositionParams,
    GroupCommitPhaseParams, PolynomialGroupLayout,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_planner::emit::{GroupedGenerationRequest, PrecommittedProducer};
use akita_prover::SelectedProverOpeningData;
use akita_schedules::ValidatedScheduleCatalog;
use akita_transcript::{
    exchange_extension_group, ext_challenge, ext_challenges, new_prover_channel, new_verifier_channel,
    public_bytes, ProofChannel, ProtocolSiteId,
};
use akita_types::{
    Commitment, CommittedGroup, GroupBatchStatement, OpeningClaims, PolynomialGroupClaims, RingVec,
};
use akita_verifier::SetupPolicy;
use jolt_field::{Field, One, Ring, Zero};
use sha3::{Digest, Sha3_256};
use std::{collections::BTreeSet, fs};
type F = fp64::Field;
type E = fp64::ExtensionField;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const CHUNKS: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();
const N: usize = 22;
const K: usize = 1024;
const O: usize = 4096;
const R: usize = 98;
const TAG: &[u8] = b"atlas/research/qwen3-q10/qkv/98x1024x4096/negative-bits-v1";
#[derive(Clone, Debug)]
struct Signed<const B: u32>;
type W = Signed<12>;
const FULL: &[u8] = b"atlas/research/qwen3-q10/qkv/98x1024x4096/ordered-octal-v1";
const SHIFT: [usize; 10] = [0, 3, 6, 9, 10, 13, 16, 19, 22, 25];
const Y0: i64 = 18724; // sum_j 4 * 8^j - 2^17 for j = 0..5.
const A0: i64 = 1024 * Y0 + 292; // includes the cancellation of the rounding bias.
impl<const B: u32> CommitmentConfig for Signed<B> {
    type Field = F;
    type ExtField = E;
    const RING_DIMENSION_SCHEDULE: akita_schedules::RingDimensionSchedule =
        fp64::Dense::RING_DIMENSION_SCHEDULE;
    fn decomposition() -> DecompositionParams {
        DecompositionParams {
            log_basis: 3,
            log_commit_bound: B,
            log_open_bound: Some(64),
        }
    }
    fn ring_challenge_config(
        d: usize,
    ) -> std::result::Result<akita_challenges::SparseChallengeConfig, akita_error::AkitaError> {
        fp64::Dense::ring_challenge_config(d)
    }
    fn sis_modulus_profile() -> akita_params::SisModulusProfileId {
        fp64::Dense::sis_modulus_profile()
    }
    fn opening_basis_range() -> (u32, u32) {
        fp64::Dense::opening_basis_range()
    }
    fn inner_basis_range() -> (u32, u32) {
        fp64::Dense::inner_basis_range()
    }
    fn committed_source_class() -> CommittedSourceClass {
        CommittedSourceClass::BalancedSignedDigit
    }
    fn schedule_family_name() -> &'static str {
        if B == 1 {
            "atlas_qkv_b1"
        } else if B == 3 {
            "atlas_qkv_d3"
        } else if B == 16 {
            "atlas_state_s16"
        } else {
            "atlas_qkv_w12"
        }
    }
}
fn catalog<C: CommitmentConfig>(
    prev: Vec<PrecommittedProducer>,
    path: &str,
    vars: usize,
) -> Result<GroupCommitPhaseParams> {
    let request = GroupedGenerationRequest::new(PolynomialGroupLayout::singleton(vars), prev);
    let key = request.key();
    let def = policy_of::<C>(CHUNKS);
    let mut policy = def;
    policy.opening_basis_range.1 = 3;
    let p = akita_planner::find_schedule(
        &key,
        C::committed_source_contract()?,
        &request.source_contracts(),
        &policy,
        C::ring_challenge_config,
    )?;
    let f = GroupCommitPhaseParams::try_from_params(key.final_group, &p.schedule.root.params)?;
    let all = CommittedGroupBatchProfile {
        final_group: f,
        precommitteds: key.precommitteds,
    };
    let cat = ValidatedScheduleCatalog::try_new(
        C::schedule_family_name(),
        [(all, p.schedule)],
        &def,
        C::ring_challenge_config,
    )?;
    let bytes = TrustedScheduleCatalog::<C>::new(cat, CHUNKS)?.to_artifact_bytes()?;
    fs::write(path, bytes)?;
    eprintln!(
        "validated {path}, {} digit planes, {} per digit, {:?}",
        f.inner.digits.num_digits,
        f.inner.digits.log_basis,
        f.blocks()
    );
    Ok(f)
}
fn scalar(x: i64) -> F {
    if x < 0 {
        -F::from_u64(x.unsigned_abs())
    } else {
        F::from_u64(x as u64)
    }
}
fn ext(x: F) -> E {
    E::new(x, F::zero())
}
fn site(stage: u32, index: usize) -> ProtocolSiteId {
    ProtocolSiteId {
        stage,
        round: index as u32,
        ..Default::default()
    }
}
#[allow(dead_code)]
mod sc {
    include!("round.rs");
}
fn digest(v: &[&[u8]]) -> [u8; 32] {
    let mut h = Sha3_256::new();
    for s in v {
        h.update((s.len() as u64).to_le_bytes());
        h.update(s);
    }
    h.finalize().into()
}
fn coeff(g: &CommittedGroup<F>) -> Vec<u8> {
    g.rows()
        .coeffs()
        .iter()
        .flat_map(|x| x.to_canonical_u64().to_le_bytes())
        .collect()
}
fn parse(p: GroupCommitPhaseParams, b: &[u8]) -> Result<CommittedGroup<F>> {
    let map = p.outer_compression_plan()?;
    if b.len() != 8 * map.terminal_coefficients() {
        return Err("commit length".into());
    }
    let mut v = vec![];
    for s in b.as_chunks::<8>().0 {
        let x = u64::from_le_bytes(*s);
        if x >= u64::MAX - 58 {
            return Err("coefficient".into());
        }
        v.push(F::from_u64(x))
    }
    Ok(CommittedGroup::new(
        p,
        Commitment::new(RingVec::from_coeffs_with_ring_dim(
            v,
            map.maps().last().unwrap().ring_dimension(),
        )?),
    )?)
}

// The public model rows come from the verifier's registration in ascending ID order.
fn read_statement(packed: bool) -> Result<Vec<u8>> {
    if packed {
        Ok([fs::read("ids")?, fs::read("selected.i16")?].concat())
    } else {
        Ok(fs::read("public.io")?)
    }
}
struct Boundary {
    x: Vec<i64>,
    y: Vec<i64>,
    slots: Vec<usize>,
}
fn io(buf: &[u8], packed: bool) -> Result<Boundary> {
    let size = if packed { 2 * R * K } else { 4 * R * (K + O) };
    if buf.len() != 4096 + size {
        return Err("public input length".into());
    }
    let ids = buf[..4096]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|s| u32::from_le_bytes(*s))
        .collect::<Vec<_>>();
    let keys = ids
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    if keys.len() != R || keys[R - 1] >= 151936 {
        return Err("token mapping".into());
    }
    let slots = ids.iter().map(|id| keys.binary_search(id).unwrap()).collect();
    let (x, y): (Vec<i64>, Vec<i64>) = if packed {
        let x = buf[4096..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|s| i16::from_le_bytes(*s) as i64)
            .collect::<Vec<_>>();
        if x.as_chunks::<K>()
            .0
            .iter()
            .any(|r| r.iter().map(|u| u * u).sum::<i64>() >= 1 << 29)
        {
            return Err("input norm".into());
        }
        (x, vec![])
    } else {
        let mut v = buf[4096..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|s| i32::from_le_bytes(*s) as i64);
        (v.by_ref().take(R * K).collect(), v.collect())
    };
    if x.iter().chain(&y).any(|a| !(-(1 << 23)..1 << 23).contains(a)) {
        return Err("signed 24 bit".into());
    }
    Ok(Boundary { x, y, slots })
}
fn fold(a: &mut Vec<E>, r: E) {
    let n = a.len() / 2;
    for i in 0..n {
        a[i] = a[2 * i] + (a[2 * i + 1] - a[2 * i]) * r
    }
    a.truncate(n);
}
fn dot(a: &[E], b: &[E]) -> E {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(E::zero(), |acc, (&x, &y)| acc + x * y)
}
fn weighted(a: &[i64], eq: &[E], width: usize) -> Vec<E> {
    let mut r = vec![E::zero(); width];
    for (row, &w) in a.chunks_exact(width).zip(eq) {
        for (z, &x) in r.iter_mut().zip(row) {
            *z += ext(scalar(x)) * w
        }
    }
    r
}
fn get(v: &[E], i: usize, t: E) -> E {
    v[2 * i] + (v[2 * i + 1] - v[2 * i]) * t
}

struct Ends {
    wp: Vec<E>,
    wv: E,
    bp: Vec<E>,
    bv: E,
    query: Vec<E>,
}
fn range_test(d: E) -> E {
    let s = d * (d + E::one());
    let q = s * (s - ext(scalar(12)));
    let twice = s + s;
    q * (q + twice + twice + ext(scalar(12)))
}
fn polynomial(d: E, linear: E, quad: E, weight: E, packed: bool) -> E {
    if packed {
        let roots = range_test(d);
        d * (linear + quad * d) + weight * roots
    } else {
        d * linear + weight * d * (d + E::one())
    }
}
fn high_round(ch: &mut impl ProofChannel, j: usize, msg: &mut [E], goal: &mut E) -> Result<E> {
    // The point 1 is fixed by the previous claim. Interpolate 0..=9 via forward differences.
    let loc = site(1, j);
    exchange_extension_group::<F, E, _>(ch, loc, msg)?;
    let r = ext_challenge(ch, loc)?;
    let mut v = vec![msg[0], *goal - msg[0]];
    v.extend_from_slice(&msg[1..]);
    let mut coefficient = E::one();
    *goal = v[0];
    for k in 1..v.len() {
        for i in 0..v.len() - k {
            v[i] = v[i + 1] - v[i]
        }
        coefficient *= (r - ext(scalar(k as i64 - 1)))
            * ext(scalar(k as i64)).inverse().ok_or("singular interpolation")?;
        *goal += coefficient * v[0];
    }
    Ok(r)
}
fn reduce(
    ch: &mut impl ProofChannel,
    bind: &[u8],
    data: &[u8],
    packed: bool,
    block_mode: bool,
    inputs: Option<(&[i64], &[F], &[i64])>,
) -> Result<Ends> {
    public_bytes(ch, site(0, 0), bind)?;
    if block_mode {
        return block::reduce_block(ch, data, inputs);
    }
    let Boundary { x, y, slots } = io(data, packed)?;
    // One read of the rounded output in the original order of the 1024 positions.
    let mut query = Vec::new();
    let mut slot = vec![E::zero(); R];
    let mut out = vec![E::zero(); O];
    let mut value = E::zero();
    let mut mix = E::zero();
    if packed {
        query = ext_challenges(ch, site(0, 5), 22)?;
        out = sc::equality(&query[10..]);
        for (t, c) in slots.into_iter().zip(sc::equality(&query[..10])) {
            slot[t] += c
        }
        if let Some((_, _, answers)) = inputs {
            value = dot(&weighted(answers, &slot, O), &out)
        }
        exchange_extension_group::<F, E, _>(ch, site(0, 6), std::slice::from_mut(&mut value))?;
        query.push(value);
        mix = ext_challenge(ch, site(0, 7))?;
    }
    let r: Vec<E> = ext_challenges(ch, site(0, 1), 12)?;
    let h: Vec<E> = ext_challenges(ch, site(0, 2), 7)?;
    let tau: Vec<E> = ext_challenges(ch, site(0, 3), N)?;
    let tags: Vec<E> = ext_challenges(ch, site(0, 4), 2)?;
    let (beta, gamma) = (tags[0], tags[1]);
    let (a, b) = (sc::equality(&r), sc::equality(&h));
    let xp = weighted(&x, &b, K);
    let live = b[..R].iter().copied().fold(E::zero(), |a, z| a + z);
    let goal = if packed {
        mix * (value - ext(scalar(Y0))) + ext(scalar(A0)) * live
    } else {
        dot(&weighted(&y, &b, O), &a) * ext(scalar(1024)) - ext(scalar(512)) * live
    };
    // Separate the column and plane factors. No full table is needed at the verifier.
    let mut read = vec![E::zero(); 1024];
    let mut high = read.clone();
    let mut extra = read.clone();
    let mut quad = read.clone();
    for u in 0..1024 {
        let j = u % 10;
        let t = u / 10;
        if t >= R {
            if packed {
                quad[u] = gamma
            } else {
                extra[u] = gamma
            }
        } else if packed {
            read[u] = -b[t] * ext(scalar(1 << SHIFT[j]));
            if j >= 4 {
                high[u] = mix * slot[t] * ext(scalar(1 << (SHIFT[j] - 10)))
            }
            if j == 3 {
                extra[u] = gamma;
                quad[u] = gamma
            }
        } else {
            read[u] = b[t] * ext(scalar(1 << j))
        }
    }

    let input = inputs.map(|(w, d, _)| (weighted(w, &a, K), d));
    let p = Parts {
        r,
        tau,
        beta,
        goal,
        xp,
        quad,
        forms: vec![(a, read), (out, high), (vec![E::one(); O], extra)],
        query,
    };
    finish(ch, p, packed, input)
}

struct Parts {
    r: Vec<E>,
    tau: Vec<E>,
    beta: E,
    goal: E,
    xp: Vec<E>,
    quad: Vec<E>,
    forms: Vec<(Vec<E>, Vec<E>)>,
    query: Vec<E>,
}
// Each public coefficient splits into a column factor and a plane factor.
// The verifier contracts those separately and never builds the dense extension table.
fn finish(ch: &mut impl ProofChannel, p: Parts, packed: bool, input: Option<(Vec<E>, &[F])>) -> Result<Ends> {
    let Parts {
        r,
        tau,
        beta,
        mut goal,
        mut xp,
        quad,
        forms,
        query,
    } = p;
    let mut prover = input.map(|(w, digits)| {
        let mut linear = vec![E::zero(); digits.len()];
        for (col, row) in &forms {
            assert_eq!(col.len() * row.len(), linear.len());
            for (dst, &c) in linear.chunks_exact_mut(col.len()).zip(row) {
                if c != E::zero() {
                    for (v, &a) in dst.iter_mut().zip(col) {
                        *v += a * c
                    }
                }
            }
        }
        (
            w,
            digits.iter().copied().map(ext).collect::<Vec<_>>(),
            linear,
            sc::equality(&tau)
                .into_iter()
                .map(|x| x * beta)
                .collect::<Vec<_>>(),
            quad.clone(),
        )
    });
    let n = tau.len();
    let krounds = xp.len().ilog2() as usize;
    let cols = n - quad.len().ilog2() as usize;
    let mut bp = Vec::new();
    let mut wv = E::zero();
    let degree = if packed { 9 } else { 3 };
    for j in 0..n {
        let mut msg = vec![E::zero(); degree];
        if let Some((w, bits, lin, eq, q)) = &prover {
            for (u, sample) in (0..=degree).filter(|&s| s != 1).enumerate() {
                let t = ext(scalar(sample as i64));
                if j < krounds {
                    for i in 0..w.len() / 2 {
                        msg[u] += get(w, i, t) * get(&xp, i, t)
                    }
                }
                for i in 0..bits.len() / 2 {
                    let k = if j < cols {
                        q[i >> (cols - 1 - j)]
                    } else {
                        get(q, i, t)
                    };
                    msg[u] += polynomial(get(bits, i, t), get(lin, i, t), k, get(eq, i, t), packed);
                }
            }
        }
        let t = if packed {
            high_round(ch, j, &mut msg, &mut goal)?
        } else {
            sc::round(ch, 1, j, &mut msg, &mut goal)?
        };
        bp.push(t);
        if j < krounds {
            fold(&mut xp, t)
        }
        if let Some((w, bits, lin, eq, q)) = &mut prover {
            if j < krounds {
                fold(w, t)
            }
            if j >= cols {
                fold(q, t)
            }
            fold(bits, t);
            fold(lin, t);
            fold(eq, t);
            if j + 1 == krounds {
                wv = w[0]
            }
        }
        if j + 1 == krounds {
            exchange_extension_group::<F, E, _>(ch, site(2, 0), std::slice::from_mut(&mut wv))?;
            goal -= wv * xp[0];
        }
    }
    let mut bv = prover.map_or(E::zero(), |(_, bits, _, _, _)| bits[0]);
    exchange_extension_group::<F, E, _>(ch, site(2, 1), std::slice::from_mut(&mut bv))?;

    let mut lin = E::zero();
    for (col, row) in &forms {
        let j = col.len().ilog2() as usize;
        lin += dot(col, &sc::equality(&bp[..j])) * dot(row, &sc::equality(&bp[j..]));
    }
    let q = dot(&quad, &sc::equality(&bp[cols..]));
    if goal != polynomial(bv, lin, q, beta * sc::product_point(&tau, &bp), packed) {
        return Err("terminal row mismatch".into());
    }
    let mut wp = bp[..10].to_vec();
    wp.extend(r);
    wp.extend_from_slice(&bp[10..krounds]);
    Ok(Ends {
        wp,
        wv,
        bp,
        bv,
        query,
    })
}

// Independent of the statement hash used by Fiat–Shamir. The instance
// owner selects a trusted registration and the original request in advance.
fn pin(tag: &[u8], catalog: &[u8], wr: &[u8], data: &[u8]) -> Result<()> {
    let (n, want) = match tag {
        block::BLOCK_TAG => {
            let shape = block::Layout::from_ids(data)?;
            let h = match shape.slots {
                98 => "f1ebf963ddee2d9415354a59dc3ce81def405526538f43d94c3f7b72efc361f0",
                1 => "72b9593000d28e3b2ef99d2168bfa4983b70f2fba96bc9db467f38266b1736fe",
                402 => "06669bd53edee07ad37b5859a77501542bd5d1f07084b6b4f3e3337fd1f2b21d",
                1024 => "5ab3ab5f2e374039a4fc1386b1faefa4ed34fa05238db8ca76c99abf255284ec",
                _ => return Err("unregistered control".into()),
            };
            (shape.hint, h)
        }
        FULL => (
            4096 + 2 * R * K,
            "c4ef7517307ad3d1ab9088b3d1a80e0ca8596b261118f87d14e5be21f00f2bd8",
        ),
        TAG => (
            4096 + 4 * R * K,
            "46b62b51595e0bc9620a413a947773ebeaf096fcf73b2857a3e0cf1ba28c5be6",
        ),
        _ => return Err("unknown instance".into()),
    };
    let b = data.get(..n).ok_or("missing public model data")?;
    let value = digest(&[b"atlas/research/registered-material-v1", tag, catalog, wr, b]);
    let actual: String = value.iter().map(|v| format!("{v:02x}")).collect();
    if actual != want {
        return Err("wrong registration or request".into());
    }
    Ok(())
}

fn fresh(data: &[u8], catalog: &[u8], wr: &[u8], br: &[u8], w: &[i64], bits: &[F]) -> Result<()> {
    let layout = block::Layout::from_ids(data)?;
    let old = block::parse_block(data)?;
    for (label, index) in layout.sites {
        let mut changed = data.to_vec();
        changed[layout.hint + index] ^= 1;
        let new = block::parse_block(&changed)?;
        let same = old.same_inputs(&new);
        if !same && index >= layout.sites[2].1 {
            return Err("low-bit control changed the next input".into());
        }
        let bind = digest(&[block::BLOCK_TAG, catalog, &changed, wr, br]);
        let mut ch = new_prover_channel(block::BLOCK_TAG);
        match reduce(&mut ch, &bind, &changed, true, true, Some((w, bits, &[]))) {
            Err(e) if e.to_string() == "terminal row mismatch" => {
                println!("fresh {label} rejected at terminal, same downstream inputs {same}")
            }
            Err(e) => return Err(e),
            Ok(_) => return Err(format!("accepted fresh change to {label}").into()),
        }
    }
    Ok(())
}
fn qkv_digits(data: &[u8], w: &[i64], packed: bool) -> Result<(Vec<F>, Vec<i64>)> {
    let Boundary { x, y, .. } = io(data, packed)?;
    let mut answers = Vec::with_capacity(R * O);
    let mut bits = vec![F::zero(); 1 << N];
    for t in 0..R {
        for i in 0..O {
            let z = (0..K).map(|j| x[t * K + j] * w[i * K + j]).sum::<i64>() + 512;
            let answer = z.div_euclid(1024);
            answers.push(answer);
            if packed {
                if !(-(1 << 27)..1 << 27).contains(&z) {
                    return Err("product too wide".into());
                }
                for l in 0..10 {
                    let bias = if l == 3 { 1 } else { 4 };
                    bits[(t * 10 + l) * O + i] = scalar((((z + (1 << 27)) >> SHIFT[l]) & (2 * bias - 1)) - bias)
                }
            } else {
                if y[t * O + i] != answer {
                    return Err("integer projection mismatch".into());
                }
                for l in 0..10 {
                    bits[(t * 10 + l) * O + i] = scalar(-((z >> l) & 1))
                }
            }
        }
    }
    println!("recomputed {} rounded outputs by integer dot products", R * O);
    Ok((bits, answers))
}

fn run<const B: u32>(block_mode: bool) -> Result<()> {
    let packed = B == 3;
    let layout = if block_mode {
        Some(block::Layout::from_ids(&fs::read("ids")?)?)
    } else {
        None
    };
    let (wn, dn) = layout.map_or((N, N), |l| (block::WN, l.vars));
    let load = || {
        if let Some(l) = layout {
            block::read(l)
        } else {
            read_statement(packed)
        }
    };
    let tag = if block_mode {
        block::BLOCK_TAG
    } else if packed {
        FULL
    } else {
        TAG
    };
    let mode = std::env::args().nth(1).ok_or("plan, register, prove or verify")?;
    if mode == "plan" {
        let m = catalog::<W>(vec![], "matrix.akita", wn)?;
        let b = catalog::<Signed<B>>(
            vec![PrecommittedProducer::try_new(m, W::committed_source_contract()?)?],
            "joint.akita",
            dn,
        )?;
        assert_eq!(b.inner.digits.num_digits, 1);
        return Ok(());
    }
    let catalog_bytes = fs::read("joint.akita")?;
    let request = if mode == "verify" {
        let data = load()?;
        let wr = fs::read("registered")?;
        pin(tag, &catalog_bytes, &wr, &data)?;
        Some((data, wr))
    } else {
        None
    };
    let cat = TrustedScheduleCatalog::<Signed<B>>::from_artifact_bytes(&catalog_bytes, CHUNKS)?;
    let scheme = AkitaCommitmentScheme::<Signed<B>>::new(cat);
    let row = scheme.schedules().rows().next().ok_or("missing schedule")?;
    let pw = row.profiles().precommitteds[0];
    let py = row.profiles().final_group;
    let setup = scheme.setup_prover(wn, 2)?;
    if mode == "register" || mode == "prove" || (mode == "fresh" && block_mode) {
        let backend = CpuBackend::<F, E>::new(setup.expanded.clone())?;
        let bytes = fs::read("weights.i16")?;
        if bytes.len() != 2 << wn {
            return Err("weight count".into());
        }
        let w: Vec<_> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|s| i16::from_le_bytes(*s) as i64)
            .collect();
        if w.iter().any(|v| !(-2048..2048).contains(v)) {
            return Err("weight outside interval".into());
        }
        if block_mode && w[15 * K * K..].iter().any(|v| *v != 0) {
            return Err("nonzero tile".into());
        }
        if packed
            && w[..4 * K * K]
                .as_chunks::<K>()
                .0
                .iter()
                .any(|row| row.iter().map(|v| v * v).sum::<i64>() >= 1 << 24)
        {
            return Err("weight norm".into());
        }
        let wc = TrustedScheduleCatalog::<W>::from_artifact_bytes(&fs::read("matrix.akita")?, CHUNKS)?;
        let wp = DensePoly::from_field_evals(wn, w.iter().copied().map(scalar).collect::<Vec<_>>())?;
        drop(bytes);
        let ws = backend.import_source(vec![wp])?;
        let reg = backend.commit(&wc, &ws, GroupContext::explicit(&pw))?;
        let wr = coeff(&reg.committed_group);
        if mode == "register" {
            fs::write("registered", &wr)?;
            println!(
                "registered {} signed Q10 weights, anchor {} bytes",
                w.len(),
                wr.len()
            );
            return Ok(());
        }
        if fs::read("registered")? != wr {
            return Err("unregistered weights".into());
        }
        let data = load()?;
        let (bits, answers) = if block_mode {
            (block::parse_block(&data)?.digits(&w)?, vec![])
        } else {
            qkv_digits(&data, &w, packed)?
        };
        let bp = DensePoly::from_field_evals(dn, &bits)?;
        let bs = backend.import_source(vec![bp])?;
        let bc = backend.commit(scheme.schedules(), &bs, GroupContext::explicit(&py))?;
        let br = coeff(&bc.committed_group);
        pin(tag, &catalog_bytes, &wr, &data)?;
        if mode == "fresh" {
            return fresh(&data, &catalog_bytes, &wr, &br, &w, &bits);
        }
        let bind = digest(&[tag, &catalog_bytes, &data, &wr, &br]);
        let mut ch = new_prover_channel(tag);
        let e = reduce(
            &mut ch,
            &bind,
            &data,
            packed,
            block_mode,
            Some((&w, &bits, &answers)),
        )?;
        let red = ch.narg_string().to_vec();
        let domain = digest(&[tag, &bind, &red]);
        let claims = OpeningClaims::from_groups(vec![
            PolynomialGroupClaims::new(e.wp, vec![e.wv], reg.committed_group.clone())?,
            PolynomialGroupClaims::new(e.bp, vec![e.bv], bc.committed_group.clone())?,
        ])?;
        let q = SelectedProverOpeningData::from_committed_claims::<Signed<B>>(
            claims,
            vec![reg.private_handle, bc.private_handle],
            scheme.schedules(),
        )?;
        let pcs = scheme.batched_prove(&setup, q, &backend, &domain, BasisMode::Lagrange)?;
        fs::write("bits", &br)?;
        fs::write("reduction", &red)?;
        fs::write("opening", &pcs)?;
        let core = br.len() + red.len() + pcs.len();
        let extra = layout.map_or(0, |l| l.output - l.hint);
        println!(
            "commitment {} reduction {} opening {} core {core} bridges {extra} proof bytes {}",
            br.len(),
            red.len(),
            pcs.len(),
            core + extra
        );
        return Ok(());
    }
    if mode != "verify" {
        return Err("unknown mode".into());
    }
    let v = scheme.verifier(scheme.setup_verifier(&setup)?)?;
    let verify = |data: &[u8], wr: &[u8], br: &[u8], red: &[u8], pcs: &[u8], fault: &str| -> Result<()> {
        let wg = parse(pw, wr)?;
        let bg = parse(py, br)?;
        let bind = digest(&[tag, &catalog_bytes, data, wr, br]);
        let mut ch = new_verifier_channel(tag, red);
        let mut e = reduce(&mut ch, &bind, data, packed, block_mode, None)?;
        ch.check_eof()?;
        let mut domain = digest(&[tag, &bind, red]);
        match fault {
            "matrix value" => e.wv += E::one(),
            "digit value" => e.bv += E::one(),
            "matrix point" => e.wp[0] += E::one(),
            "digit point" => e.bp[0] += E::one(),
            "domain" => domain[0] ^= 1,
            _ => {}
        }
        let g = OpeningClaims::from_groups(vec![
            PolynomialGroupClaims::new(e.wp, vec![e.wv], &wg)?,
            PolynomialGroupClaims::new(e.bp, vec![e.bv], &bg)?,
        ])?;
        let st = GroupBatchStatement::new(row.selection(), g)?;
        v.batched_verify(pcs, &domain, st, BasisMode::Lagrange, SetupPolicy::Check(None))?;
        if !e.query.is_empty() && fault.is_empty() {
            print!("query_and_read");
            for y in &e.query {
                for c in y.coeffs {
                    print!(" {}", c.to_canonical_u64())
                }
            }
            println!();
        }
        Ok(())
    };
    let (data, wr) = request.ok_or("unknown mode")?;
    let br = fs::read("bits")?;
    let red = fs::read("reduction")?;
    let pcs = fs::read("opening")?;
    verify(&data, &wr, &br, &red, &pcs, "")?;
    if let Some(layout) = layout {
        println!(
            "accepted QWEN3S13 block 1 at position 1023, 1024 output components, {} bridge bytes",
            layout.output - layout.hint
        );
        for (label, index) in layout.sites {
            let mut bad = data.clone();
            bad[layout.hint + index] ^= 1;
            if verify(&bad, &wr, &br, &red, &pcs, label).is_ok() {
                return Err(format!("accepted {label}").into());
            }
            println!("rejected {label}");
        }
    } else {
        println!("accepted Q10 linear projections for 98 slots and 4096 outputs per slot")
    }
    for fault in [
        "token order",
        "input",
        "output",
        "range",
        "weight anchor",
        "digit commitment",
        "noncanonical commitment",
        "round",
        "extra round",
        "matrix value",
        "digit value",
        "matrix point",
        "digit point",
        "domain",
        "opening",
        "truncated opening",
        "extended opening",
    ] {
        let (mut d, mut w, mut b, mut r, mut p) =
            (data.clone(), wr.clone(), br.clone(), red.clone(), pcs.clone());
        match fault {
            "token order" => {
                if let Some(i) = d[..4096].as_chunks::<4>().0.iter().position(|a| a != &data[..4]) {
                    for j in 0..4 {
                        d.swap(j, 4 * i + j)
                    }
                } else {
                    d[0] ^= 1
                }
            }
            "input" => d[4096] ^= 1,
            "output" => {
                if let Some(layout) = layout {
                    d[layout.output] ^= 1
                } else if packed {
                    r[0] ^= 1
                } else {
                    d[4096 + 4 * R * K] ^= 1
                }
            }
            "range" => {
                if let Some(layout) = layout {
                    d[4096 + layout.slots * K * 2 + 9216] = 99
                } else if packed {
                    d[4096..4096 + 2 * K].fill(127)
                } else {
                    d[4099] ^= 4
                }
            }
            "weight anchor" => w[0] ^= 1,
            "digit commitment" => b[0] ^= 1,
            "noncanonical commitment" => b[..8].fill(255),
            "round" => r[if packed && !block_mode { 16 } else { 0 }] ^= 1,
            "extra round" => r.push(0),
            "opening" => p[0] ^= 1,
            "truncated opening" => {
                p.pop();
            }
            "extended opening" => p.push(0),
            _ => {}
        }
        if verify(&d, &w, &b, &r, &p, fault).is_ok() {
            return Err(format!("accepted mutation {fault}").into());
        }
        println!("rejected {fault}");
    }
    Ok(())
}
fn main() -> Result<()> {
    if std::env::var_os("AKITA_OPEN_PHASES").is_some() {
        use tracing_subscriber::{filter, fmt::format::FmtSpan, layer::SubscriberExt, Layer};
        let layer = tracing_subscriber::fmt::layer()
            .with_ansi(false)
            .with_timer(tracing_subscriber::fmt::time::uptime())
            .with_writer(std::io::stderr)
            .with_target(false)
            .with_span_events(FmtSpan::CLOSE)
            .with_filter(filter::filter_fn(|m| {
                m.is_span() && *m.level() <= tracing::Level::INFO
            }));
        tracing::subscriber::set_global_default(tracing_subscriber::registry().with(layer))?;
    }
    match std::env::args().nth(2).as_deref() {
        Some("response") => response::run(response::Mode::Short),
        Some("chat") => response::run(response::Mode::Chat),
        Some("columns") => response::run(response::Mode::Columns),
        Some("six") => response::run(response::Mode::Six),
        Some("duo") => response::run(response::Mode::Duo),
        Some("bundle") => response::run(response::Mode::Bundle),
        Some("pair") => response::run(response::Mode::Pair),
        Some("aligned") => response::run(response::Mode::Aligned),
        Some("rows") => response::run(response::Mode::Rows),
        Some("mlp") => response::run(response::Mode::Mlp),
        Some("block") => run::<3>(true),
        Some("packed") => run::<3>(false),
        Some("public") | None => run::<1>(false),
        _ => Err(
            "expected columns, six, duo, bundle, pair, aligned, rows, mlp, chat, response, block, packed or public"
                .into(),
        ),
    }
}
