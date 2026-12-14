//! Select equal-point groups using the upstream planner at the full 24-variable extent.
use super::*;
use std::collections::BTreeMap;

struct Plan {
    profile: GroupCommitPhaseParams,
    bytes: Vec<u8>,
    costs: String,
}

fn plan<C: CommitmentConfig>(n: usize, prev: Vec<PrecommittedProducer>) -> Result<Plan> {
    let req = GroupedGenerationRequest::new(PolynomialGroupLayout::new(VARS, n), prev);
    let key = req.key();
    let def = policy_of::<C>(CHUNKS);
    let mut policy = def;
    policy.opening_basis_range.1 = 3;
    let p = akita_planner::find_schedule(
        &key,
        C::committed_source_contract()?,
        &req.source_contracts(),
        &policy,
        C::ring_challenge_config,
    )?;
    let root = &p.schedule.root;
    let mut totals = [0usize; 5];
    let mut shapes = vec![];
    for g in root.params.groups() {
        let m = g.profile.group.num_polynomials();
        let d = g.profile.inner.matrix.ring_dimension();
        let pos = g.num_positions_per_block();
        let b = g.num_live_blocks();
        assert_eq!(d * pos * b, 1 << VARS);
        let w = g.opening_method().physical_coefficient_width(2, d)?;
        let z = d * pos * g.num_digits_inner() * g.num_digits_fold();
        let e = m * b * w * g.num_digits_open();
        let t = m * b * d * g.a_rows_len() * g.num_digits_outer();
        let c = g.profile.outer_compression_plan()?.terminal_coefficients() * 8;
        for (sum, term) in totals.iter_mut().zip([z, e, t, m * b * w / 2, c]) {
            *sum += term;
        }
        let shape = format!(
            "{m}/{d}/{pos}/{b}/{w}/{}/{}/{}/{}",
            g.num_digits_inner(),
            g.num_digits_fold(),
            g.num_digits_open(),
            g.num_digits_outer()
        );
        if shapes.last() != Some(&shape) {
            shapes.push(shape);
        }
    }
    let [z, e, t, partial, commit] = totals;
    let output = root.output_witness_len;
    let overhead = output.checked_sub(z + e + t).ok_or("witness formula")?;
    let recursive: usize = p
        .schedule
        .recursive_folds
        .iter()
        .map(|f| f.output_witness_len)
        .sum();
    let setup = p.estimate.estimated_num_setup_field_elements;
    let payload = p.estimate.estimated_proof_payload_bytes()?;
    let steps = p.schedule.recursive_folds.len();
    let groups = root.params.groups().len();
    let profile = GroupCommitPhaseParams::try_from_params(key.final_group, &root.params)?;
    let all = CommittedGroupBatchProfile {
        final_group: profile,
        precommitteds: key.precommitteds.clone(),
    };
    let cat = ValidatedScheduleCatalog::try_new(
        C::schedule_family_name(),
        [(all, p.schedule)],
        &def,
        C::ring_challenge_config,
    )?;
    let bytes = TrustedScheduleCatalog::<C>::new(cat, CHUNKS)?.to_artifact_bytes()?;
    TrustedScheduleCatalog::<C>::from_artifact_bytes(&bytes, CHUNKS)?.resolve_key(&key)?;
    let costs=format!("{groups},{z},{e},{t},{overhead},{output},{steps},{recursive},{partial},{setup},{commit},{payload},{},{}",bytes.len(),shapes.join("|"));
    Ok(Plan {
        profile,
        bytes,
        costs,
    })
}

fn partition(n: usize, cap: usize) -> Vec<usize> {
    (0..n).step_by(cap).map(|i| cap.min(n - i)).collect()
}

fn earlier<C: CommitmentConfig>(cache: &mut BTreeMap<usize, Plan>, n: usize) -> Result<PrecommittedProducer> {
    let p = match cache.entry(n) {
        std::collections::btree_map::Entry::Occupied(a) => a.into_mut(),
        std::collections::btree_map::Entry::Vacant(a) => a.insert(plan::<C>(n, vec![])?),
    };
    Ok(PrecommittedProducer::try_new(
        p.profile,
        C::committed_source_contract()?,
    )?)
}

fn sweep() -> Result<()> {
    let mut weights = BTreeMap::new();
    let mut digits = BTreeMap::new();
    println!("weight_cap,digit_cap,requests,groups,z,e,t,overhead,root,recursive_steps,recursive_outputs,partial_ext,setup_est,all_commitment_bytes,proof_est,catalog_bytes,shapes");
    for w in [1, 38, 19, 10, 8, 6, 5, 4, 3, 2, 36] {
        for d in [1, 7, 4, 2] {
            if w == NW && d != 7 {
                continue;
            }
            for jobs in [1, 2] {
                let mut candidate = || -> Result<Plan> {
                    let mut prev = vec![];
                    for n in partition(if w == NW { NW } else { SHARDS }, w) {
                        prev.push(earlier::<W>(&mut weights, n)?);
                    }
                    let mut ds = partition(7, d).repeat(jobs);
                    let last = ds.pop().unwrap();
                    for n in ds {
                        prev.push(earlier::<Cfg>(&mut digits, n)?);
                    }
                    plan::<Cfg>(last, prev)
                };
                match candidate() {
                    Ok(p) => {
                        assert!(!p.bytes.is_empty());
                        println!("{w},{d},{jobs},{}", p.costs);
                    }
                    Err(e) => eprintln!("unavailable {w},{d},{jobs} {e}"),
                }
            }
        }
    }
    Ok(())
}
pub(super) const NW: usize = 36;
pub(super) const SINGLE: usize = NW + 7;
pub(super) const TWO: usize = NW + 14;
pub(super) const SIX: usize = NW + 6;
pub(super) const DUO: usize = NW + 12;
const SIX_TAG: &[u8] = b"atlas/research/qwen3-s13/causal-28/first-eos-151645/swiglu/six/v1";
const SIX_PIN: &str = "5189f4406c0e8e089d1a72cfbebeae90942072d3080314181be6a102f0b2415f";
const TAG: &[u8] = b"atlas/research/qwen3-s13/causal-28/first-eos-151645/swiglu/columns/v1";
const PIN: &str = "8ca46bb4becbfc8f6c2acf6171857db4d47e4008f5dabd6ee77e995600446336";

pub(super) fn compact(n: usize) -> bool {
    matches!(n, SINGLE | TWO | SIX | DUO)
}

pub(super) fn make(pair: bool, width: usize) -> Result<()> {
    let w = plan::<W>(NW, vec![])?;
    fs::write("matrix.akita", w.bytes)?;
    let mut prev = vec![PrecommittedProducer::try_new(
        w.profile,
        W::committed_source_contract()?,
    )?];
    if pair {
        let d = plan::<Cfg>(width, vec![])?;
        fs::write("digit.akita", d.bytes)?;
        prev.push(PrecommittedProducer::try_new(
            d.profile,
            Cfg::committed_source_contract()?,
        )?);
    }
    let j = plan::<Cfg>(width, prev)?;
    fs::write(if pair { "bundle.akita" } else { "joint.akita" }, j.bytes)?;
    println!("validated native groups {}", j.costs);
    Ok(())
}

// Logical data stay in the existing order until all within-tile checks
// finish. Real tiles are the first 15 per layer and 149 vocabulary tiles.
pub(super) fn prune(v: &mut Vec<E>, width: usize) {
    assert_eq!(v.len(), SHARDS * TILES * width);
    for l in 1..=BODY {
        let n = if l == BODY { 149 } else { 15 };
        v.copy_within(l * TILES * width..(l * TILES + n) * width, l * 15 * width);
    }
    v.truncate(569 * width);
    v.resize(NW * TILES * width, E::zero());
}

// Reuse the 10 row challenges and first four column challenges.
// In physical order: 10 columns, 1 tile bit, 10 rows, 3 tile bits.
pub(super) fn save_weights(cache: &aligned::Cache, w: &[E], u: &[E], r: &[E]) -> Result<()> {
    let mut rows = w.to_vec();
    prune(&mut rows, 64);
    let prefix = [u, r].concat();
    for (i, table) in rows.as_chunks::<1024>().0.iter().enumerate() {
        cache.save(i, &prefix, table)?;
    }
    Ok(())
}

// The last vocabulary tile has only 384 rows. Akita supplies the
// omitted zero suffix. The Metal kernel enforces the same last row.
pub(super) fn extent(i: usize) -> usize {
    if i + 1 == NW {
        8 * K * K + 384 * 2 * K
    } else {
        1 << VARS
    }
}

pub(super) fn weights(
    backend: &CpuBackend<F, E>,
    cache: Option<&Arc<aligned::Cache>>,
) -> Result<akita_cpu_backend::SourceHandle<F, E>> {
    let mut slot = 0;
    let mut polys = Vec::with_capacity(NW);
    let mut words = Vec::new();
    let store = cache.and_then(|c| c.resident.as_ref());
    rows::load(&mut |l, input| {
        if input.len() != live(l) {
            return Err("live source length".into());
        }
        for tile in input.chunks(K * K) {
            let i = slot / TILES;
            if slot.is_multiple_of(TILES) {
                words = Vec::with_capacity(extent(i) + 8192);
                words.resize(extent(i), 0);
            }
            let start = (slot % TILES / 2) * 2 * K * K + (slot % 2) * K;
            for (r, row) in tile.as_chunks::<K>().0.iter().enumerate() {
                let j = start + 2 * K * r;
                words[j..j + K].copy_from_slice(row);
            }
            slot += 1;
            if slot.is_multiple_of(TILES) || slot == 569 {
                let w = std::mem::take(&mut words);
                if let Some(store) = store {
                    store.insert(i, w)?;
                    polys.push(None);
                } else {
                    polys.push(Some(SignedBlockPoly::i16(w, VARS)?));
                }
            }
        }
        Ok(())
    })?;
    if slot != 569 || polys.len() != NW {
        return Err("compact tiles".into());
    }
    aligned::many(backend, polys, &[], 0, cache)
}

pub(super) fn digits(
    backend: &CpuBackend<F, E>,
    cache: Option<&Arc<aligned::Cache>>,
    cells: &[Arc<Slab>],
    offset: usize,
    total: usize,
) -> Result<akita_cpu_backend::SourceHandle<F, E>> {
    let mut polys = Vec::new();
    for (i, d) in cells.iter().enumerate() {
        polys.push(Some(aligned::digit(NW + offset + i, total, d.clone())?));
    }
    aligned::many(backend, polys, cells, NW + offset, cache)
}

pub(super) fn claims(values: &[(Vec<E>, E)]) -> Result<(Vec<E>, Vec<E>)> {
    let key = &values.first().ok_or("empty point list")?.0;
    if key.len() != VARS || values.iter().any(|(x, _)| x != key) {
        return Err("inconsistent column points".into());
    }
    Ok((key.clone(), values.iter().map(|v| v.1).collect()))
}

// Host intervals include any synchronous GPU work. The nested round
// intervals partition the application reduction, not the PCS opening.
pub(super) struct Clock(Option<std::time::Instant>);
impl Clock {
    pub(super) fn start() -> Self {
        Self(std::env::var_os("AKITA_PHASES").map(|_| std::time::Instant::now()))
    }
    pub(super) fn step(&mut self, phase: &str, index: usize) {
        if let Some(previous) = self.0 {
            let now = std::time::Instant::now();
            eprintln!(
                "phase,{phase},{index},{}",
                now.duration_since(previous).as_nanos()
            );
            self.0 = Some(now);
        }
    }
}

pub(crate) fn run(kind: Mode) -> Result<()> {
    let mut clock = Clock::start();
    let (tag, pin) = if kind.paired() {
        (SIX_TAG, SIX_PIN)
    } else {
        (TAG, PIN)
    };
    let width = kind.width();
    let total = NW + width;
    let action = std::env::args().nth(1).ok_or("missing action")?;
    if action == "sweep" {
        return sweep();
    }
    if action == "plan" {
        return make(false, width);
    }
    let reg = action == "register";
    let cat = fs::read("joint.akita")?;
    let model = fs::read("model")?;
    let anchor = if reg { vec![] } else { fs::read("registered")? };
    if !reg && fingerprint(tag, &cat, &model, &anchor) != pin {
        return Err("wrong model registration".into());
    }
    let scheme =
        AkitaCommitmentScheme::<Cfg>::new(TrustedScheduleCatalog::<Cfg>::from_artifact_bytes(&cat, CHUNKS)?);
    let row = scheme.schedules().rows().next().ok_or("schedule")?;
    let profiles = row.profiles();
    let setup = scheme.setup_prover(VARS, total)?;
    let mp = &profiles.precommitteds[0];
    let dp = &profiles.final_group;
    if action == "verify" {
        let req = fs::read(std::env::args().nth(3).ok_or("public request")?)?;
        let bits = fs::read("bits")?;
        let hints = fs::read("hints")?;
        let red = fs::read("reduction")?;
        let proof = fs::read("opening")?;
        let wg = parse(*mp, &anchor)?;
        let dg = parse(*dp, &bits)?;
        let bind = digest(&[tag, &cat, &model, &anchor, &req, &hints, &bits]);
        let mut ch = new_verifier_channel(tag, &red);
        let ends = reduce_all(&mut ch, &bind, &model, &req, &hints, kind, None)?;
        ch.check_eof()?;
        let domain = digest(&[tag, &bind, &red]);
        let verifier = scheme.verifier(scheme.setup_verifier(&setup)?)?;
        let verify = |v: &Evaluations| -> Result<()> {
            let (p, y) = claims(&v[..NW])?;
            let (u, z) = claims(&v[NW..])?;
            let claims = vec![
                PolynomialGroupClaims::new(p, y, &wg)?,
                PolynomialGroupClaims::new(u, z, &dg)?,
            ];
            let st = GroupBatchStatement::new(row.selection(), OpeningClaims::from_groups(claims)?)?;
            verifier.batched_verify(&proof, &domain, st, BasisMode::Lagrange, SetupPolicy::Check(None))?;
            Ok(())
        };
        verify(&ends)?;
        if std::env::var_os("AKITA_CHECK_ORDER").is_some() {
            for i in [0, NW] {
                let mut bad = ends.clone();
                bad.swap(i, i + 1);
                if bad == ends || verify(&bad).is_ok() {
                    return Err("unbound order".into());
                }
                bad = ends.clone();
                bad[i].0[0] += E::one();
                if verify(&bad).is_ok() {
                    return Err("unbound point".into());
                }
            }
            eprintln!("rejected both column swaps and both inconsistent points");
        }
        println!("verified first generated stop 151645");
        println!("accepted {} greedy prediction(s), {BODY} layers, {VOCAB} candidates each, {total} evaluations in two Akita groups",u32::from_le_bytes(req[4..8].try_into()?));
        return Ok(());
    }
    if !matches!(action.as_str(), "register" | "prove" | "stream") {
        return Err("columns action".into());
    }
    let wc = TrustedScheduleCatalog::<W>::from_artifact_bytes(&fs::read("matrix.akita")?, CHUNKS)?;
    let backend = CpuBackend::<F, E>::new(setup.expanded.clone())?;
    let cache = aligned::Cache::new(!reg, total)?;
    clock.step("setup", 0);
    let w = weights(&backend, cache.as_ref())?;
    clock.step("load_weights", 0);
    let weights = backend.commit(&wc, &w, GroupContext::explicit(mp))?;
    drop(w);
    let got = coeff(&weights.committed_group);
    if reg {
        fs::write("registered", &got)?;
        println!(
            "columns registration {} bytes model {}",
            got.len(),
            fingerprint(tag, &cat, &model, &got)
        );
        return Ok(());
    }
    if anchor != got {
        return Err("weights differ from registration".into());
    }
    clock.step("commit_weights", 0);
    let stream = action == "stream";
    let mut jobs = vec![(
        std::path::PathBuf::from("."),
        fs::read(std::env::args().nth(3).ok_or("request")?)?,
    )];
    for dir in std::env::args().skip(4).map(std::path::PathBuf::from) {
        if stream {
            return Err("one packed stream".into());
        }
        let req = fs::read(dir.join("request"))?;
        jobs.push((dir, req));
    }
    for (job, (dir, req)) in jobs.into_iter().enumerate() {
        let mut input: Box<dyn Read> = if stream {
            Box::new(std::io::stdin().lock())
        } else {
            Box::new(fs::File::open(dir.join("digits.i8"))?)
        };
        let cells = (0..width)
            .map(|_| Slab::load(&mut input, stream))
            .collect::<Result<Vec<_>>>()?;
        let hints = if stream {
            let mut v = vec![];
            input.take(64 << 20).read_to_end(&mut v)?;
            v
        } else {
            if input.read(&mut [0])? != 0 {
                return Err("trailing digit source".into());
            }
            fs::read(dir.join("hints"))?
        };
        clock.step("load_digits", job);
        let d = digits(&backend, cache.as_ref(), &cells, 0, total)?;
        let dg = backend.commit(scheme.schedules(), &d, GroupContext::explicit(dp))?;
        drop(d);
        clock.step("commit_digits", job);
        let bits = coeff(&dg.committed_group);
        let bind = digest(&[tag, &cat, &model, &anchor, &req, &hints, &bits]);
        let mut ch = new_prover_channel(tag);
        clock.step("bind", job);
        let ends = reduce_all(
            &mut ch,
            &bind,
            &model,
            &req,
            &hints,
            kind,
            Some(Raw {
                ready: true,
                cells: &cells,
                cache: cache.as_deref(),
                shared: None,
                offset: 0,
                retain: &mut |_, _| Err("unexpected repeated load".into()),
            }),
        )?;
        clock.step("application", job);
        let red = ch.narg_string().to_vec();
        let domain = digest(&[tag, &bind, &red]);
        let (p, y) = claims(&ends[..NW])?;
        let (u, z) = claims(&ends[NW..])?;
        let groups = vec![
            PolynomialGroupClaims::new(p, y, weights.committed_group.clone())?,
            PolynomialGroupClaims::new(u, z, dg.committed_group)?,
        ];
        let opening = SelectedProverOpeningData::from_committed_claims::<Cfg>(
            OpeningClaims::from_groups(groups)?,
            vec![weights.private_handle.clone(), dg.private_handle],
            scheme.schedules(),
        )?;
        clock.step("claims", job);
        let pcs = scheme.batched_prove(&setup, opening, &backend, &domain, BasisMode::Lagrange)?;
        if let Some(c) = &cache {
            c.finish()?;
        }
        clock.step("opening", job);
        if stream {
            fs::write(dir.join("hints"), &hints)?;
        }
        fs::write(dir.join("bits"), &bits)?;
        fs::write(dir.join("reduction"), &red)?;
        fs::write(dir.join("opening"), &pcs)?;
        let body = bits.len() + red.len() + pcs.len();
        println!(
            "commitment {} reduction {} opening {} core {body} bridges {} proof bytes {}",
            bits.len(),
            red.len(),
            pcs.len(),
            hints.len(),
            body + hints.len()
        );
        clock.step("write", job);
    }
    Ok(())
}
