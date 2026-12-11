//! Time Akita's CPU one-hot commit and opening for two encodings of the same 16-bit values.
use std::time::Instant;

use akita_challenges::SparseChallengeConfig;
use akita_config::{policy_of, proof_optimized::fp64, CommitmentConfig, TrustedScheduleCatalog};
use akita_cpu_backend::{CpuBackend, GroupContext, OneHotPoly};
use akita_error::AkitaError;
use akita_fold_check::segment::Result;
use akita_params::{
    lagrange_weights, sis::CommittedSourceClass, ChunkedWitnessCfg, CommittedGroupBatchProfile,
    DecompositionParams, GroupCommitPhaseParams, PolynomialGroupLayout, ScheduleLookupKey,
    SisModulusProfileId,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_prover::execution::{OpeningChainProver, OpeningFoldStage};
use akita_schedules::{RingDimensionSchedule, ValidatedScheduleCatalog};
use akita_types::{GroupBatchStatement, OpeningClaims, PolynomialGroupClaims};
use akita_verifier::SetupPolicy;
use jolt_field::{Ring, Zero};

type Base = fp64::OneHot;
type F = fp64::Field;
type E = fp64::ExtensionField;

#[derive(Clone)]
struct Range<const BITS: usize>;

impl<const BITS: usize> CommitmentConfig for Range<BITS> {
    type Field = F;
    type ExtField = E;
    const RING_DIMENSION_SCHEDULE: RingDimensionSchedule = Base::RING_DIMENSION_SCHEDULE;
    fn schedule_family_name() -> &'static str {
        if BITS == 4 {
            "range_nibble"
        } else {
            "range_byte"
        }
    }
    fn committed_source_class() -> CommittedSourceClass {
        CommittedSourceClass::UnitOneHot {
            source_chunk_size: 1 << BITS,
        }
    }
    fn decomposition() -> DecompositionParams {
        Base::decomposition()
    }
    fn ring_challenge_config(d: usize) -> std::result::Result<SparseChallengeConfig, AkitaError> {
        Base::ring_challenge_config(d)
    }
    fn sis_modulus_profile() -> SisModulusProfileId {
        Base::sis_modulus_profile()
    }
    fn opening_basis_range() -> (u32, u32) {
        Base::opening_basis_range()
    }
    fn inner_basis_range() -> (u32, u32) {
        Base::inner_basis_range()
    }
}

fn measure<const BITS: usize>(values: &[u16], runs: usize) -> Result<()> {
    let lanes = 1usize << BITS;
    let mask = (lanes - 1) as u16;
    let keys: Vec<_> = values
        .iter()
        .flat_map(|&value| {
            (0..16)
                .step_by(BITS)
                .map(move |shift| Some(((value >> shift) & mask) as u8))
        })
        .collect();
    let vars = (keys.len() * lanes).ilog2() as usize;
    let chunks = ChunkedWitnessCfg::default_non_chunked();
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(vars));
    let policy = policy_of::<Range<BITS>>(chunks);
    let plan = akita_planner::find_schedule(
        &key,
        Range::<BITS>::committed_source_contract()?,
        &[],
        &policy,
        Range::<BITS>::ring_challenge_config,
    )?;
    let profile =
        GroupCommitPhaseParams::try_from_params(key.final_group, &plan.schedule.root.params)?;
    let profiles = CommittedGroupBatchProfile {
        final_group: profile,
        precommitteds: vec![],
    };
    let catalog = TrustedScheduleCatalog::<Range<BITS>>::new(
        ValidatedScheduleCatalog::try_new(
            Range::<BITS>::schedule_family_name(),
            [(profiles, plan.schedule)],
            &policy,
            Range::<BITS>::ring_challenge_config,
        )?,
        chunks,
    )?;
    let selection = catalog.resolve_key(&key)?.selection();
    let scheme = AkitaCommitmentScheme::new(catalog);
    let setup = scheme.setup_prover(vars, 1)?;
    let backend = CpuBackend::new(setup.expanded.clone())?;
    let prefixes = backend.import_setup_prefixes(&setup.prefix_slots, &[])?;
    let verifier = scheme.verifier(scheme.setup_verifier(&setup)?)?;
    let point: Vec<_> = (0..vars)
        .map(|i| E::new(F::from_u64(i as u64 + 2), F::from_u64(i as u64 + 17)))
        .collect();
    let hot = lagrange_weights(&point[..BITS])?;
    let weights = lagrange_weights(&point[BITS..])?;
    let evaluation = keys
        .iter()
        .zip(weights)
        .fold(E::zero(), |sum, (index, weight)| {
            sum + weight * hot[index.expect("all rows are live") as usize]
        });
    let rows = keys.len();
    let source = backend.import_source(vec![OneHotPoly::<F, u8>::new(lanes, keys)?])?;
    let domain = b"akita-range-width";
    for run in 0..runs {
        let start = Instant::now();
        let commit = backend.commit(
            scheme.schedules(),
            &source,
            GroupContext::scheduler_without_precommitted_groups(),
        )?;
        let commit_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let claims =
            PolynomialGroupClaims::new(point.clone(), vec![evaluation], &commit.committed_group)?;
        let statement =
            GroupBatchStatement::new(selection, OpeningClaims::from_groups(vec![claims])?)?;
        let mut transcript = akita_transcript::new_prover_channel(domain);
        let start = Instant::now();
        OpeningChainProver::<Range<BITS>, _>::new(
            setup.expanded.descriptor(),
            scheme.schedules(),
            &prefixes,
            &backend,
            &mut transcript,
        )
        .close(
            OpeningFoldStage {
                statement: statement.clone(),
                handles: vec![commit.private_handle],
            },
            None,
        )?;
        let opening_ms = start.elapsed().as_secs_f64() * 1_000.0;
        let proof = transcript.narg_string();
        verifier
            .opening_chain(proof, domain, SetupPolicy::Check(None))
            .close(statement)?;
        println!(
            "{BITS},{},{rows},{vars},{run},{commit_ms:.3},{opening_ms:.3},{}",
            values.len(),
            proof.len()
        );
    }
    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let log_values: u32 = args.first().map_or(Ok(14), |arg| arg.parse())?;
    let runs = args.get(1).map_or(Ok(4), |arg| arg.parse())?;
    let values: Vec<_> = (0..1u64.checked_shl(log_values).ok_or("invalid value count")?)
        .map(|i| ((i.wrapping_mul(0x9e3779b97f4a7c15) >> 32) ^ i) as u16)
        .collect();
    println!("digit_bits,values,rows,variables,run,commit_ms,opening_ms,proof_bytes");
    measure::<4>(&values, runs)?;
    measure::<8>(&values, runs)
}

fn main() -> Result<()> {
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(|| run().map_err(|error| error.to_string()))?
        .join()
        .map_err(|_| "benchmark thread panicked")??;
    Ok(())
}
