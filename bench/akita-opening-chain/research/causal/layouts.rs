// I0168. Run against the plain Q10 build's Akita dependencies.
use akita_config::{policy_of, proof_optimized::fp64, CommitmentConfig};
use akita_params::{
    sis::CommittedSourceClass, ChunkedWitnessCfg, DecompositionParams, GroupCommitPhaseParams,
    PolynomialGroupLayout,
};
use akita_planner::emit::{GroupedGenerationRequest, PrecommittedProducer};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const CHUNKS: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();
#[derive(Clone, Debug)]
struct Signed<const B: u32>;
impl<const B: u32> CommitmentConfig for Signed<B> {
    type Field = fp64::Field;
    type ExtField = fp64::ExtensionField;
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
    println!(
        "{label},{n},{width},{groups},{},{},{total},{setup},{payload}",
        p.schedule.recursive_folds.len(),
        root.output_witness_len
    );
    Ok(PrecommittedProducer::try_new(
        profile,
        C::committed_source_contract()?,
    )?)
}
fn plans() -> Result<()> {
    println!(
        "case,num_vars,final_width,groups,recursive_steps,root_outputs,total_outputs,setup_fields,estimated_payload_B"
    );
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
    plans()
}
