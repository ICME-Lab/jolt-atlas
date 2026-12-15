// I0168, I0171, I0172, I0180, I0181, I0190. Run against the plain Q10 build's Akita dependencies.
use akita_config::{policy_of, proof_optimized::fp64, CommitmentConfig, TrustedScheduleCatalog};
use akita_params::{
    sis::CommittedSourceClass, ChunkedWitnessCfg, CommittedGroupBatchProfile, DecompositionParams,
    GroupCommitPhaseParams, PolynomialGroupLayout,
};
use akita_planner::emit::{GroupedGenerationRequest, PrecommittedProducer};
use akita_schedules::ValidatedScheduleCatalog;
use std::fs;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const CHUNKS: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();
#[derive(Clone, Debug)]
struct Signed<const B: u32>;
impl<const B: u32> CommitmentConfig for Signed<B> {
    type Field = fp64::Field;
    type ExtField = fp64::ExtensionField;
    const RING_DIMENSION_SCHEDULE: akita_schedules::RingDimensionSchedule = fp64::Dense::RING_DIMENSION_SCHEDULE;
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
        } else if B == 12 {
            "atlas_qkv_w12"
        } else {
            "atlas_state_s16"
        }
    }
}
// Cost the exact schedules, including the response digits of all
// groups. These are planner estimates, not measured proof lengths.
fn measure<C: CommitmentConfig>(
    n: usize,
    label: &str,
    width: usize,
    prev: Vec<PrecommittedProducer>,
) -> Result<PrecommittedProducer> {
    let req = GroupedGenerationRequest::new(PolynomialGroupLayout::new(n, width), prev);
    let key = req.key();
    let def = policy_of::<C>(CHUNKS);
    let mut policy = def;
    policy.opening_basis_range = (3, 3);
    let p = akita_planner::find_schedule(
        &key,
        C::committed_source_contract()?,
        &req.source_contracts(),
        &policy,
        C::ring_challenge_config,
    )?;
    let root = &p.schedule.root;
    let groups = root.params.groups().len();
    let profile = GroupCommitPhaseParams::try_from_params(key.final_group, &root.params)?;
    let total = root.output_witness_len
        + p.schedule
            .recursive_folds
            .iter()
            .map(|f| f.output_witness_len)
            .sum::<usize>();
    let payload = p.estimate.estimated_proof_payload_bytes()?;
    let setup = p.estimate.estimated_num_setup_field_elements;
    if label != "bins" {
        println!(
            "{label},{n},{width},{groups},{},{},{total},{setup},{payload}",
            p.schedule.recursive_folds.len(),
            root.output_witness_len
        );
        // Only the grouped modes write public artifacts.
        if std::env::args().nth(1).is_some() {
            let all = CommittedGroupBatchProfile {
                final_group: profile,
                precommitteds: key.precommitteds,
            };
            let cat = ValidatedScheduleCatalog::try_new(
                C::schedule_family_name(),
                [(all, p.schedule)],
                &def,
                C::ring_challenge_config,
            )?;
            let bytes = TrustedScheduleCatalog::<C>::new(cat, CHUNKS)?.to_artifact_bytes()?;
            fs::write(format!("{label}-{n}.akita"), bytes)?;
        }
    }
    Ok(PrecommittedProducer::try_new(profile, C::committed_source_contract()?)?)
}
fn plans() -> Result<()> {
    println!(
        "case,num_vars,final_width,groups,recursive_steps,root_outputs,total_outputs,setup_fields,estimated_payload_B"
    );
    match std::env::args().nth(1).as_deref() {
        Some("roots") => return grouped(false, false, false),
        Some("late") => return grouped(true, false, false),
        Some("paired") => return grouped(true, true, false),
        Some("window") => return grouped(true, false, true),
        Some("split-checks") => return split_checks(),
        Some(_) => return Err("expected roots, late, paired, window, split-checks or no argument".into()),
        None => (),
    }
    for (n, slots) in [(16, 8), (18, 12), (20, 20)] {
        let height = 1usize << (n - 10);
        let width = 171 + 8 + (n - 10) / 2 + (if n == 20 { 6 } else { 3 }) * ((32 * 65536) >> n);
        let attention = 28 * (120 + height / 16) / 4;
        let q = measure::<Signed<16>>(n - 1, "attention", attention, vec![])?;
        measure::<Signed<16>>(n, "state", width, vec![])?;
        let h = measure::<Signed<16>>(n, "high", slots, vec![])?;
        let b = measure::<Signed<8>>(n, "high8", slots, vec![])?;
        for (name, group) in [
            ("state_qa", vec![q]),
            ("state_high", vec![h]),
            ("state_high8", vec![b]),
            ("state_qa_high", vec![q, h]),
            ("state_qa_high8", vec![q, b]),
        ] {
            measure::<Signed<16>>(n, name, width, group)?;
        }
    }
    Ok(())
}
fn main() -> Result<()> {
    if std::env::args().nth(1).as_deref() == Some("capacities") {
        return capacities();
    }
    if std::env::args().nth(1).as_deref() == Some("inspect") {
        return inspect();
    }
    plans()
}

fn read<C: CommitmentConfig>(path: &str) -> Result<CommittedGroupBatchProfile> {
    let a = TrustedScheduleCatalog::<C>::from_artifact_bytes(&fs::read(path)?, CHUNKS)?;
    let row = a.rows().next().ok_or("missing profile")?;
    Ok(row.profiles().clone())
}

// Reuse the model and attention profiles. Only the quarter-window
// layout needs a different high-word commitment.
fn grouped(late: bool, paired: bool, window: bool) -> Result<()> {
    type Coef = Signed<16>;
    let bins = if late {
        Some(measure::<Coef>(16, "bins", if paired { 8 } else { 10 }, vec![])?)
    } else {
        None
    };
    let parts = if paired {
        Some(measure::<Coef>(19, "bins", 8, vec![])?)
    } else {
        None
    };
    // I0190. Do not change the commitment to the attention group.
    // Reuse each signed-eight window profile across all panels of a height.
    let mut short = std::collections::BTreeMap::new();
    if window {
        for (n, w) in [(16, 4), (18, 6), (20, 12)] {
            short.insert(n, measure::<Signed<8>>(n, "bins", w, vec![])?);
        }
    }
    let heights = if late { [16, 20, 18] } else { [16, 18, 20] };
    for (n, panel) in heights.map(|n| (n, "")).into_iter().chain([
        (16, "54"),
        (20, "prefix"),
        (18, "216"),
        (20, "next"),
        (20, "1024"),
        (20, "cover"),
    ]) {
        if paired && !panel.is_empty() {
            continue;
        }
        let a = read::<Coef>(&format!("qa-{}.akita", n - 1))?;
        let b = read::<Coef>(&format!("old-{n}.akita"))?;
        let q = PrecommittedProducer::try_new(a.final_group, Coef::committed_source_contract()?)?;
        let h = if window {
            short[&n]
        } else {
            PrecommittedProducer::try_new(b.precommitteds[0], Signed::<8>::committed_source_contract()?)?
        };
        let width = b.final_group.group.num_polynomials() - usize::from(late) * ((32 * 65536) >> n);
        let mut prev = vec![];
        let label = if panel.is_empty() {
            if window {
                "window".into()
            } else if paired {
                "paired".into()
            } else if late {
                "late".into()
            } else {
                "state".into()
            }
        } else {
            let w = read::<Signed<3>>(&format!("joint-{panel}.akita"))?;
            prev.push(PrecommittedProducer::try_new(
                w.precommitteds[0],
                Signed::<12>::committed_source_contract()?,
            )?);
            prev.push(PrecommittedProducer::try_new(
                w.final_group,
                Signed::<3>::committed_source_contract()?,
            )?);
            format!(
                "{}-{panel}",
                if window {
                    "window"
                } else if late {
                    "late"
                } else {
                    "all"
                }
            )
        };
        prev.extend([q, h]);
        if n == 20 && paired {
            let mut chunked = prev.clone();
            chunked.extend(parts);
            measure::<Coef>(n, "chunked", width, chunked)?;
        }
        prev.extend(bins);
        measure::<Coef>(n, &label, width, prev)?;
    }
    Ok(())
}

fn describe<C: CommitmentConfig>(s: &str) -> Result<()> {
    let a = TrustedScheduleCatalog::<C>::from_artifact_bytes(&fs::read(s)?, CHUNKS)?;
    let r = a.rows().next().ok_or("missing row")?;
    let name = std::path::Path::new(s).file_name().unwrap().to_str().unwrap();
    for (i, g) in r.schedule().root.params.groups().iter().enumerate() {
        let d = g.profile.inner.matrix.ring_dimension();
        let w = g.opening_method().physical_coefficient_width(2, d)?;
        println!(
            "{name},{i},{},{},{},{},{},{},{}",
            g.profile.group.num_polynomials(),
            d,
            g.num_positions_per_block(),
            g.num_live_blocks(),
            w,
            (2 * d / w).ilog2(),
            (w / 2).ilog2()
        );
    }
    Ok(())
}
fn inspect() -> Result<()> {
    println!("name,order,polys,d,positions,blocks,width,packing_bits,tail_bits");
    for p in std::env::args().skip(2) {
        if p.contains("/joint-") {
            describe::<Signed<3>>(&p)?;
        } else {
            describe::<Signed<16>>(&p)?;
        }
    }
    Ok(())
}

fn capacity<C: CommitmentConfig>(s: &str) -> Result<()> {
    use akita_params::{
        accumulate_terminal_matrix_field_elements as size, verifier_setup_matrix_capacity_for_schedule as need,
        SetupMode,
    };
    let cat = TrustedScheduleCatalog::<C>::from_artifact_bytes(&fs::read(s)?, CHUNKS)?;
    let row = cat.rows().next().ok_or("missing profile")?;
    let sch = row.schedule();
    let layout = row.profiles().opening_layout()?;
    let n = need(sch, &layout, SetupMode::Check)?.num_field_elements;
    let m = need(sch, &layout, SetupMode::Defer)?.num_field_elements;
    let mut k = 0;
    size(&sch.terminal, &mut k)?;
    let name = std::path::Path::new(s).file_name().unwrap().to_str().unwrap();
    let steps = 1 + sch.recursive_folds.len();
    println!("{name},{steps},{n},{m},{k}");
    Ok(())
}
fn capacities() -> Result<()> {
    println!("name,levels,check_fields,compression_fields,terminal_fields");
    for s in std::env::args().skip(2) {
        if s.contains("/joint-") {
            capacity::<Signed<3>>(&s)?;
        } else {
            capacity::<Signed<16>>(&s)?;
        }
    }
    Ok(())
}

// I0210. Reproduce the old profile first. Keep every unchanged producer and
// change only the late numerator columns and the final state counters.
fn split_checks() -> Result<()> {
    type Coef = Signed<16>;
    let original = read::<Coef>("window-prefix-20.akita")?;
    let [weight, digits, qa, slots, _] = original.precommitteds.as_slice() else {
        return Err("expected prefix profile".into());
    };
    let base = vec![
        PrecommittedProducer::try_new(*weight, Signed::<12>::committed_source_contract()?)?,
        PrecommittedProducer::try_new(*digits, Signed::<3>::committed_source_contract()?)?,
        PrecommittedProducer::try_new(*qa, Coef::committed_source_contract()?)?,
        PrecommittedProducer::try_new(*slots, Signed::<8>::committed_source_contract()?)?,
    ];
    for groups in [1, 4, 7, 14, 28] {
        let mut prev = base.clone();
        prev.push(measure::<Coef>(16, "bins", 8 + 2 * groups, vec![])?);
        for windows in [1, 2, 4] {
            if groups > 7 && windows != 4 {
                continue;
            }
            let width = original.final_group.group.num_polynomials() + 10 * (windows - 1);
            measure::<Coef>(20, &format!("w{windows}g{groups}"), width, prev.clone())?;
        }
    }
    Ok(())
}
