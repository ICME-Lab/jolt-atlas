//! Select equal-point groups using the upstream planner at the full 24-variable extent.
use super::*;
use std::collections::BTreeMap;

struct Plan {
    profile: GroupCommitPhaseParams,
    bytes: Vec<u8>,
    costs: String,
    roles: String,
    bases: String,
}

fn plan<C: CommitmentConfig>(n: usize, prev: Vec<PrecommittedProducer>) -> Result<Plan> {
    plan_range::<C>(n, prev, (3, 3))
}

fn plan_range<C: CommitmentConfig>(n: usize, prev: Vec<PrecommittedProducer>, bounds: (u32, u32)) -> Result<Plan> {
    let req = GroupedGenerationRequest::new(PolynomialGroupLayout::new(VARS, n), prev);
    let key = req.key();
    let def = policy_of::<C>(CHUNKS);
    let mut policy = def;
    policy.opening_basis_range = bounds;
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
    let recursive: usize = p.schedule.recursive_folds.iter().map(|f| f.output_witness_len).sum();
    let setup = p.estimate.estimated_num_setup_field_elements;
    let payload = p.estimate.estimated_proof_payload_bytes()?;
    let steps = p.schedule.recursive_folds.len();
    let groups = root.params.groups().len();
    let profile = GroupCommitPhaseParams::try_from_params(key.final_group, &root.params)?;
    let all = CommittedGroupBatchProfile {
        final_group: profile,
        precommitteds: key.precommitteds.clone(),
    };
    let bases = std::iter::once(root)
        .chain(p.schedule.recursive_folds.iter())
        .map(|step| step.params.witness_log_basis().to_string())
        .collect::<Vec<_>>()
        .join("|");
    let roles = root
        .params
        .groups()
        .iter()
        .map(|g| format!("{}/{}/{}", g.log_basis_inner(), g.log_basis_outer(), g.log_basis_open()))
        .collect::<Vec<_>>()
        .join("|");
    let cat = ValidatedScheduleCatalog::try_new(
        C::schedule_family_name(),
        [(all, p.schedule)],
        &def,
        C::ring_challenge_config,
    )?;
    let bytes = TrustedScheduleCatalog::<C>::new(cat, CHUNKS)?.to_artifact_bytes()?;
    TrustedScheduleCatalog::<C>::from_artifact_bytes(&bytes, CHUNKS)?.resolve_key(&key)?;
    let costs = format!(
        "{groups},{z},{e},{t},{overhead},{output},{steps},{recursive},{partial},{setup},{commit},{payload},{},{}",
        bytes.len(),
        shapes.join("|")
    );
    Ok(Plan {
        profile,
        bytes,
        costs,
        bases,
        roles,
    })
}

fn panels() -> Result<()> {
    let w = plan::<W>(NW, vec![])?;
    let fixed = PrecommittedProducer::try_new(w.profile, W::committed_source_contract()?)?;
    println!("positions,responses,d,h,groups,z,e,t,overhead,root,recursive_steps,recursive_outputs,partial_ext,setup_est,all_commitment_bytes,proof_est,catalog_bytes,shapes");
    for (t, r) in [
        (27usize, 12usize),
        (54, 24),
        (216, 96),
        (1024, 1),
        (1024, 128),
        (1024, 1001),
    ] {
        let d = (28 * 42 * t + 149 * 9 * r).div_ceil(16384);
        let h = 3 * t.div_ceil(27);
        match plan::<Cfg>(d + h, vec![fixed]) {
            Ok(q) => {
                let key = if r == 1 {
                    "next".to_owned()
                } else if r == 1001 {
                    "prefix".to_owned()
                } else {
                    t.to_string()
                };
                fs::write(format!("panels-{key}.akita"), q.bytes)?;
                println!("{t},{r},{d},{h},{}", q.costs);
            }
            Err(e) => eprintln!("unavailable {t} {e}"),
        }
    }
    Ok(())
}

fn producers() -> Result<()> {
    use akita_params::sis::{rounded_up_collision_inf_norm, SisMatrixRole};
    let policy = policy_of::<Cfg>(CHUNKS);
    println!("bits,source,ring_a,ring_b,declared_a,declared_b,price3,price4,price5,price6,shapes_io,standalone_root");
    for b in 3..=6 {
        let out = |label: &str, p: &Plan| -> Result<()> {
            let a = &p.profile.inner.matrix;
            let outer = &p.profile.outer.matrix;
            let dim = outer.ring_dimension();
            let prices = (3..=6)
                .map(|bits| {
                    rounded_up_collision_inf_norm(
                        policy.sis_security_policy,
                        policy.sis_modulus_profile,
                        SisMatrixRole::Outer,
                        dim,
                        bits,
                    )
                    .map(|n| n.to_string())
                    .unwrap_or_default()
                })
                .collect::<Vec<_>>()
                .join(",");
            fs::write(format!("producer-{label}-{b}.akita"), &p.bytes)?;
            println!(
                "{b},{label},{},{dim},{},{},{prices},{},{}",
                a.ring_dimension(),
                a.coeff_linf_bound().ok_or("A profile")?,
                outer.coeff_linf_bound(),
                p.roles,
                p.costs.split(',').nth(5).ok_or("root")?
            );
            Ok(())
        };
        let w = plan_range::<W>(NW, vec![], (b, b));
        let d = plan_range::<Cfg>(6, vec![], (b, b));
        if let Ok(p) = &w {
            out("w", p)?;
        } else if let Err(e) = &w {
            eprintln!("W unavailable {b} {e}");
        }
        if let Ok(p) = &d {
            out("d", p)?;
        } else if let Err(e) = &d {
            eprintln!("D unavailable {b} {e}");
        }
        if b == 3 {
            continue;
        }
        if let Ok(p) = &w {
            let mut prev = vec![PrecommittedProducer::try_new(
                p.profile,
                W::committed_source_contract()?,
            )?];
            for jobs in [1, 2] {
                if jobs == 2 {
                    let Ok(q) = &d else {
                        continue;
                    };
                    prev.push(PrecommittedProducer::try_new(
                        q.profile,
                        Cfg::committed_source_contract()?,
                    )?);
                }
                match plan_range::<Cfg>(6, prev.clone(), (b, b)) {
                    Ok(v) => {
                        fs::write(format!("rebuilt-{b}-{jobs}.akita"), &v.bytes)?;
                        eprintln!("rebuilt,{b},{jobs},{},{},{}", v.bases, v.roles, v.costs);
                    }
                    Err(e) => eprintln!("rebuilt unavailable {b},{jobs} {e}"),
                }
            }
        }
    }
    Ok(())
}

// The source catalogs stay pinned to the existing three-bit plans.
// Bounds apply to the joint opening plan alone. The normal validator
// always receives the unmodified config policy.
fn widths() -> Result<()> {
    let weight = plan::<W>(NW, vec![])?;
    let digit = plan::<Cfg>(6, vec![])?;
    println!("min_bits,max_bits,requests,bases,shapes_io,groups,z,e,t,overhead,root,recursive_steps,recursive_outputs,partial_ext,setup_est,all_commitment_bytes,proof_est,catalog_bytes,shapes");
    for (lo, hi) in [(3, 3), (4, 4), (5, 5), (6, 6), (3, 4), (3, 5), (3, 6)] {
        for n in [1, 2] {
            let mut prev = vec![PrecommittedProducer::try_new(
                weight.profile,
                W::committed_source_contract()?,
            )?];
            if n == 2 {
                prev.push(PrecommittedProducer::try_new(
                    digit.profile,
                    Cfg::committed_source_contract()?,
                )?)
            }
            match plan_range::<Cfg>(6, prev, (lo, hi)) {
                Ok(p) => {
                    fs::write(format!("opening-{lo}-{hi}-{n}.akita"), p.bytes)?;
                    println!("{lo},{hi},{n},{},{},{}", p.bases, p.roles, p.costs);
                }
                Err(err) => eprintln!("unavailable {lo},{hi},{n} {err}"),
            }
        }
    }
    Ok(())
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
const NEXT_TAG: &[u8] = b"atlas/research/qwen3-s13/causal-28/next-1024/swiglu/six/v1";
const NEXT_PIN: &str = "ed343f9eec3dc43a2021f1671ca09cd689ef7cb7f26db1355d97da0f32da94f6";
const COVER_TAG: &[u8] = b"atlas/research/qwen3-s13/causal-28/prefix-24-plus-1001/norm-cover-128/six/v1";
const COVER_PIN: &str = "8d44af5d71b1af21261f1fa7d82dcb9bf52dc23ad03231de43996ad71c0fc226";
const PREFIX_TAG: &[u8] = b"atlas/research/qwen3-s13/causal-28/prefix-24-plus-1001/swiglu/six/v1";
const SIX_TAG: &[u8] = b"atlas/research/qwen3-s13/causal-28/first-eos-151645/swiglu/six/v1";
const SIX_PIN: &str = "5189f4406c0e8e089d1a72cfbebeae90942072d3080314181be6a102f0b2415f";
const TAG: &[u8] = b"atlas/research/qwen3-s13/causal-28/first-eos-151645/swiglu/columns/v1";
const PIN: &str = "8ca46bb4becbfc8f6c2acf6171857db4d47e4008f5dabd6ee77e995600446336";

// Chosen once at CLI dispatch. The verifier accepts only one exact
// registration for this policy, including the joint catalog bytes.

// A panel contains 27 token rows across all 28 layers. Only the
// gate certificates are partitioned. Positions and W remain global.
#[derive(Clone, Copy)]
pub(super) struct Layout {
    pub(super) positions: usize,
    pub(super) replies: usize,
    pub(super) d: usize,
    pub(super) panels: usize,
}
impl Layout {
    pub(super) fn width(self) -> usize {
        self.d + 3 * self.panels
    }
    pub(super) fn long(self) -> bool {
        self.panels > 1
    }
}
static LAYOUT: std::sync::OnceLock<Layout> = std::sync::OnceLock::new();
pub(super) fn layout() -> Layout {
    LAYOUT.get().copied().unwrap_or(Layout {
        positions: 27,
        replies: 12,
        d: 3,
        panels: 1,
    })
}
pub(super) fn next_only() -> bool {
    layout().replies == 1
}
pub(super) fn prefix() -> bool {
    layout().replies == 1001
}
pub(super) fn certified() -> bool {
    prefix() && layout().d == cover::D
}
pub(super) fn long() -> bool {
    layout().long()
}

fn select_panel(cap: &str) -> Result<&'static str> {
    let (positions, replies, key) = match cap {
        "54" => (
            54usize,
            24usize,
            "d396fc2582ace417778cacaba739acd0da1f34d056ae86223f6ed0a7079e27d6",
        ),
        "216" => (
            216usize,
            96usize,
            "cca897a879aed8d890525923b8d23de5789f395458925a964a5dd5d64ceda68d",
        ),
        "next" => (1024usize, 1usize, NEXT_PIN),
        "cover" => (1024usize, 1001usize, COVER_PIN),
        "prefix" => (
            1024usize,
            1001usize,
            "3224195ae2397fb459a89dd317ecb9f2910ed26532b9dc0cefd06ae0f721736c",
        ),
        "1024" => (
            1024usize,
            128usize,
            "a81f420a1de211092a301923d5e258896391244392e0cd75a74bd5d9c0e5c901",
        ),
        _ => return Err("unknown AKITA_PANELS".into()),
    };
    let d = if cap == "cover" {
        cover::D
    } else {
        (28 * 42 * positions + 149 * 9 * replies).div_ceil(16384)
    };
    LAYOUT
        .set(Layout {
            positions,
            replies,
            d,
            panels: positions.div_ceil(27),
        })
        .map_err(|_| "duplicate panel configuration")?;
    Ok(key)
}

static RANGE: std::sync::OnceLock<(u32, u32)> = std::sync::OnceLock::new();

pub(super) fn source_bits() -> u32 {
    RANGE.get().map_or(3, |r| r.0)
}
pub(super) fn pick(pair: bool, default: &'static str) -> Result<&'static str> {
    let (lo, hi) = match std::env::var("AKITA_OPENING").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("3") => (3, 3),
        Ok("tail5") => (3, 5),
        Ok("tail6") => (3, 6),
        Ok("4") => (4, 4),
        Ok("5") => (5, 5),
        Ok("6") => (6, 6),
        _ => return Err("invalid AKITA_OPENING".into()),
    };
    RANGE.set((lo, hi)).map_err(|_| "duplicate opening policy")?;
    if let Some(raw) = std::env::var_os("AKITA_PANELS") {
        if pair || (lo, hi) != (3, 3) {
            return Err("panels require six with the default opening".into());
        }
        return select_panel(raw.to_str().ok_or("invalid AKITA_PANELS")?);
    }
    Ok(match (lo, hi, pair) {
        (3, 3, _) => default,
        (3, 5, false) => "11cc8278d227aaf85d83c5a35bd630fa4495f3d11c5c87f147e312b9a4e5d044",
        (3, 5, true) => "356ae6ae8084964a2e3589e6ba2e9ff1344d43506c1a488dd9d10ca3ec817930",
        (3, 6, false) => "1757bbd445c7c461df42e7e1214ae1356b8d2f3c64191185c5829cb2b54949f4",
        (3, 6, true) => "4e80c83a7873f98f6f976752d5e90a51b5fb7af906f2f37d89142f22d4ffecbe",
        (4, 4, false) => "85098973d7dc648db7bea8fb47beff42b4f7f509698b2e37e196ceb62883a86b",
        (4, 4, true) => "425ef6f3d8141275e03e481079e1e31fb9c5b2318cacea3b508c4ee47b944611",
        (5, 5, false) => "b0820d047e404596872e337491b2e27498f7142a90dfc49014cc98df3371b59b",
        (5, 5, true) => "db3032c0ccd07f1d27ccf3b7decae2c022dcc2d7ab99ab4ad3c19488253feb02",
        (6, 6, false) => "1adb2f1d6c69dc32760099aab11abf024843106ea7d08f5f0e19ae50633ecf42",
        (6, 6, true) => "bef956d7d6f78c84355cecc98f4b8363e8d10531889d1a07d09eb94c7cf19c77",
        _ => return Err("unregistered opening policy".into()),
    })
}

pub(super) fn compact(n: usize) -> bool {
    matches!(n, SINGLE | TWO | SIX | DUO) || (long() && n == NW + layout().width())
}

pub(super) fn make(pair: bool, width: usize) -> Result<()> {
    let &(lo, hi) = RANGE.get().unwrap_or(&(3, 3));
    let w = plan_range::<W>(NW, vec![], (lo, lo))?;
    fs::write("matrix.akita", w.bytes)?;
    let mut prev = vec![PrecommittedProducer::try_new(
        w.profile,
        W::committed_source_contract()?,
    )?];
    if pair {
        let d = plan_range::<Cfg>(width, vec![], (lo, lo))?;
        fs::write("digit.akita", d.bytes)?;
        prev.push(PrecommittedProducer::try_new(
            d.profile,
            Cfg::committed_source_contract()?,
        )?);
    }
    let j = plan_range::<Cfg>(width, prev, (lo, hi))?;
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
            eprintln!("phase,{phase},{index},{}", now.duration_since(previous).as_nanos());
            footprint(phase, index);
            self.0 = Some(now);
        }
    }
}

// Apple reports both the live footprint and a process high-water mark.
// A new high locates an interval, even if the allocation was transient.
pub(super) fn footprint(_phase: &str, _index: usize) {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if std::env::var_os("AKITA_PHASES").is_some() {
        unsafe extern "C" {
            fn atlas_footprint(now: *mut u64, peak: *mut u64) -> i32;
        }
        let (mut now, mut peak) = (0, 0);
        // SAFETY: The synchronous bridge writes one u64 to each distinct local.
        if unsafe { atlas_footprint(&mut now, &mut peak) } == 0 {
            eprintln!("footprint,{_phase},{_index},{now},{peak}");
        }
    }
}

pub(crate) fn run(kind: Mode) -> Result<()> {
    let mut clock = Clock::start();
    let (tag, pin) = if kind.paired() {
        let pin = pick(false, SIX_PIN)?;
        (
            if next_only() {
                NEXT_TAG
            } else if certified() {
                COVER_TAG
            } else if prefix() {
                PREFIX_TAG
            } else {
                SIX_TAG
            },
            pin,
        )
    } else {
        (TAG, PIN)
    };
    let width = kind.width();
    let total = NW + width;
    let action = std::env::args().nth(1).ok_or("missing action")?;
    if action == "states" || action == "qa-plans" {
        return residual::plans(action == "qa-plans");
    }
    if action == "panels" {
        return panels();
    }
    if action == "producers" {
        return producers();
    }
    if action == "widths" {
        return widths();
    }
    if action == "sweep" {
        return sweep();
    }
    if action == "plan" {
        return make(false, width);
    }
    let reg = action == "register";
    if certified() && reg {
        return Err("generate the combined registration with cover-register.py".into());
    }
    let cat = fs::read("joint.akita")?;
    let model = fs::read("model")?;
    let anchor = if reg { vec![] } else { fs::read("registered")? };
    if !reg && fingerprint(tag, &cat, &model, &anchor) != pin {
        return Err("wrong model registration".into());
    }
    let scheme = AkitaCommitmentScheme::<Cfg>::new(TrustedScheduleCatalog::<Cfg>::from_artifact_bytes(&cat, CHUNKS)?);
    let row = scheme.schedules().rows().next().ok_or("schedule")?;
    let profiles = row.profiles();
    let batch = residual::Batch::load(action != "verify", profiles)?;
    let single = batch.as_ref().is_some_and(|b| b.all);
    let setup = if single {
        None
    } else {
        Some(residual::Material::new(&scheme, action != "verify", VARS, total)?)
    };
    let mp = &profiles.precommitteds[0];
    let dp = &profiles.final_group;
    if action == "verify" {
        let req = fs::read(std::env::args().nth(3).ok_or("public request")?)?;
        let bits = fs::read("bits")?;
        let mut hints = fs::read("hints")?;
        let dir = std::path::Path::new(".");
        let mut state = residual::State::begin(kind, &model, &req, &mut hints, dir, false, None, batch.as_ref())?;
        let red = fs::read("reduction")?;

        let wg = parse(*mp, &anchor)?;
        let dg = parse(*dp, &bits)?;
        let bind = residual::bind(digest(&[tag, &cat, &model, &anchor, &req, &hints, &bits]), &state);
        #[cfg(feature = "audit")]
        akita_transcript::clear_thread_events();
        let mut ch = new_verifier_channel(tag, &red);
        let ends = if let Some(s) = state.as_mut() {
            reduce_layout::<21, 8>(&mut ch, &bind, &model, &req, &hints, kind, None, Some(s))?
        } else {
            reduce_all(&mut ch, &bind, &model, &req, &hints, kind, None)?
        };
        ch.check_eof()?;
        #[cfg(feature = "audit")]
        if prefix() && state.is_none() {
            audit_prefix(red.len())?;
        }
        let domain = digest(&[tag, &bind, &red]);
        if single {
            if dir.join("opening").try_exists()? {
                return Err("unexpected model opening".into());
            }
            let prefix = vec![(anchor, claims(&ends[..NW])?), (bits, claims(&ends[NW..])?)];
            state
                .as_ref()
                .ok_or("missing full state")?
                .verify(dir, &domain, prefix)?;
        } else {
            let proof = fs::read("opening")?;
            let verifier = scheme.verifier(setup.as_ref().ok_or("model setup")?.verifier(&scheme)?)?;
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
            drop(verifier);
            if let Some(s) = &state {
                s.verify(dir, &domain, vec![])?;
            }
        }
        if next_only() {
            println!("verified next token after 1024 prompt tokens");
        } else if certified() {
            println!("verified 1001 greedy tokens after 24 prompt tokens using a certified head cover");
        } else if prefix() {
            println!("verified fixed prefix of 1001 greedy tokens after 24 prompt tokens");
        } else {
            println!("verified first generated stop 151645");
        }
        let extra = if single {
            " plus attention, high and residual groups in the same opening"
        } else if batch.is_some() {
            " plus attention, high and residual groups in a second opening"
        } else if state.as_ref().is_some_and(residual::State::shared_qa) {
            " plus one residual group and one shared attention group"
        } else if state.is_some() {
            " plus one residual group"
        } else {
            ""
        };
        println!("accepted {} greedy prediction(s), {BODY} layers, {VOCAB} candidates each, {total} evaluations in two Akita groups{extra}",u32::from_le_bytes(req[4..8].try_into()?));
        return Ok(());
    }
    let infer = action == "infer";
    if infer && (!cfg!(feature = "metal") || kind != Mode::Six) {
        return Err("infer requires six and Metal".into());
    }
    if !matches!(action.as_str(), "register" | "prove" | "stream" | "infer") {
        return Err("columns action".into());
    }
    let wc = TrustedScheduleCatalog::<W>::from_artifact_bytes(&fs::read("matrix.akita")?, CHUNKS)?;
    let backend = if let Some(b) = batch.as_ref().filter(|b| b.all) {
        b.host()?
    } else {
        Arc::new(CpuBackend::<F, E>::new(
            setup.as_ref().ok_or("model setup")?.prover()?.expanded.clone(),
        )?)
    };
    let cache = aligned::Cache::new(!reg, total)?;
    let check_inner = match std::env::var("AKITA_INNER").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("stock") => false,
        Ok(v @ ("metal" | "probe" | "check"))
            if cfg!(feature = "metal") && cache.is_some() && long() && layout().positions == 1024 =>
        {
            v == "check"
        }
        _ => {
            return Err("AKITA_INNER expects stock, or metal/probe/check on the 1024-position cached Metal path".into())
        }
    };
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
    // Keep the registered model, never a request's cells, reductions or challenges.
    // The next input is read after writing the preceding proof.
    let mut args = std::env::args().skip(3);
    let path = std::path::PathBuf::from(args.next().ok_or("request")?);
    if stream && args.len() != 0 {
        return Err("one packed stream".into());
    }
    let first = std::iter::once((std::path::PathBuf::from("."), path));
    let rest = args.map(|name| {
        let dir = std::path::PathBuf::from(name);
        let path = dir.join("request");
        (dir, path)
    });
    for (job, (dir, path)) in first.chain(rest).enumerate() {
        let req = fs::read(path)?;
        clock.step("request", job);
        let (cells, mut hints, retained, capture) = if infer {
            #[cfg(feature = "metal")]
            {
                let store = cache
                    .as_ref()
                    .and_then(|c| c.resident.as_ref())
                    .ok_or("infer needs resident weights")?;
                trace::generate(store, &model, &req)?
            }
            #[cfg(not(feature = "metal"))]
            return Err("infer requires Metal".into());
        } else {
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
                // Two bytes per embedding coordinate, up to six per bridge
                // coordinate (including the escape), and one i32 per label.
                let cap = if long() {
                    layout().positions * K * (2 + 6 * 6 * BODY) + 4 * layout().replies
                } else {
                    64 << 20
                };
                input.take((cap + 1) as u64).read_to_end(&mut v)?;
                if v.len() > cap {
                    return Err("oversized bridge input".into());
                }
                v
            } else {
                if input.read(&mut [0])? != 0 {
                    return Err("trailing digit source".into());
                }
                fs::read(dir.join("hints"))?
            };
            (cells, hints, hold::Retained::default(), None)
        };
        clock.step(if infer { "trace" } else { "load_digits" }, job);
        let d = digits(&backend, cache.as_ref(), &cells, 0, total)?;
        let dg = backend.commit(scheme.schedules(), &d, GroupContext::explicit(dp))?;
        drop(d);
        clock.step("commit_digits", job);
        let bits = coeff(&dg.committed_group);
        if check_inner {
            let reference = digits(&backend, None, &cells, 0, total)?;
            let standard = backend.commit(scheme.schedules(), &reference, GroupContext::explicit(dp))?;
            if bits != coeff(&standard.committed_group) {
                return Err("upstream commitment mismatch".into());
            }
            eprintln!("packed inner stock comparison true");
            clock.step("inner_control", job);
        }
        if !(infer || stream) && std::env::var("AKITA_STATE").as_deref() == Ok("1") {
            return Err("residual prover needs fresh infer or stream".into());
        }
        let mut state = residual::State::begin(kind, &model, &req, &mut hints, &dir, true, capture, batch.as_ref())?;
        let bind = residual::bind(digest(&[tag, &cat, &model, &anchor, &req, &hints, &bits]), &state);
        let mut ch = new_prover_channel(tag);
        clock.step("bind", job);
        let raw = Some(Raw {
            retained,
            ready: true,
            cells: &cells,
            cache: cache.as_deref(),
            shared: None,
            offset: 0,
            retain: &mut |_, _| Err("unexpected repeated load".into()),
        });
        let ends = if let Some(s) = state.as_mut() {
            reduce_layout::<21, 8>(&mut ch, &bind, &model, &req, &hints, kind, raw, Some(s))?
        } else {
            reduce_all(&mut ch, &bind, &model, &req, &hints, kind, raw)?
        };
        clock.step("application", job);
        let red = ch.narg_string().to_vec();
        let domain = digest(&[tag, &bind, &red]);
        let (p, y) = claims(&ends[..NW])?;
        let (u, z) = claims(&ends[NW..])?;
        let mut prefix = vec![];
        let pcs = if single {
            let w = akita_cpu_backend::CommitOutput {
                committed_group: weights.committed_group.clone(),
                private_handle: weights.private_handle.clone(),
            };
            prefix.push((w, (p, y)));
            prefix.push((dg, (u, z)));
            clock.step("claims", job);
            vec![]
        } else {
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
            scheme.batched_prove(
                setup.as_ref().ok_or("model setup")?.prover()?,
                opening,
                &backend,
                &domain,
                BasisMode::Lagrange,
            )?
        };
        if !single {
            if let Some(c) = &cache {
                c.finish()?;
            }
        }
        clock.step("opening", job);
        drop(cells);
        let extra = if let Some(s) = state.as_mut() {
            s.prove(&dir, &domain, prefix)?
        } else if single {
            return Err("missing full state".into());
        } else {
            0
        };
        if single {
            if let Some(c) = &cache {
                c.finish()?;
            }
        }
        if stream || infer {
            fs::write(dir.join("hints"), &hints)?;
        }
        fs::write(dir.join("bits"), &bits)?;
        fs::write(dir.join("reduction"), &red)?;
        if !single {
            fs::write(dir.join("opening"), &pcs)?;
        }
        let body = bits.len() + red.len() + pcs.len() + extra;
        println!(
            "commitment {} reduction {} opening {} core {body} bridges {} proof bytes {}",
            bits.len(),
            red.len(),
            pcs.len(),
            hints.len(),
            body + hints.len()
        );
        drop(hints);
        clock.step("write", job);
    }
    Ok(())
}

// Upstream diagnostic contexts are not messages in the proof.
// Compare the intended 24 + 1001 schedule to the verifier's actual calls.
#[cfg(feature = "audit")]
fn audit_prefix(bytes: usize) -> Result<()> {
    use akita_transcript::{thread_events, ChallengeCodec, ProtocolMessageKind as Kind, TranscriptEvent};
    let mut total = 0;
    let mut challenges = 0;
    let mut elements = 0;
    let (tag_count, expected, encoded) = if certified() {
        (8485, 9671, 122720)
    } else {
        (9510, 10696, 123104)
    };
    let mut log = String::from("stage,round,kind,atoms,encoded_bytes,squeezed_bytes,extension_challenges\n");
    for TranscriptEvent::Context(e) in thread_events() {
        let stage = u32::from_le_bytes(e.site_id[12..16].try_into()?);
        let j = u32::from_le_bytes(e.site_id[16..20].try_into()?);
        let mut count = 0;
        if e.kind == Kind::Challenge as u32 {
            count = match (stage, j) {
                (4, 0) | (0, 2) => 10,
                (4, 1) => 1024,
                (4, 2..=11) | (1, 0..=23) => 1,
                (0, 3) => 24,
                (0, 4) => tag_count,
                (3, 1) => 84,
                _ => return Err("unexpected application challenge".into()),
            };
            if Some(e.challenge_bytes as usize) != E::challenge_bytes(count) {
                return Err("application challenge extent".into());
            }
            challenges += 1;
            elements += count;
        } else if e.kind == Kind::ProofAtoms as u32 {
            total += e.encoded_bytes as usize;
        }
        use std::fmt::Write;
        writeln!(
            log,
            "{stage},{j},{},{},{},{},{count}",
            e.kind, e.atom_count, e.encoded_bytes, e.challenge_bytes
        )?;
    }
    if (challenges, elements, total) != (40, expected, encoded) || bytes != total {
        return Err(format!("application totals {challenges} {elements} {total} {bytes}").into());
    }
    eprint!("{log}");
    Ok(())
}
