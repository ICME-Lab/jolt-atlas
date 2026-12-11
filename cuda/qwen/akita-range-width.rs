//! Export and verify the standalone CUDA Akita digit-width cases.

#[allow(dead_code)]
mod layout;

use akita_challenges::SparseChallengeConfig;
use akita_config::{
    policy_of, proof_optimized::fp64, transcript_instance_descriptor, CommitmentConfig,
    RingDimensionSchedule, TrustedScheduleCatalog, ValidatedScheduleCatalog,
};
use akita_cpu_backend::{CpuBackend, GroupContext, OneHotPoly};
use akita_error::AkitaError;
use akita_params::{lagrange_weights, BasisMode, ChunkedWitnessCfg};
use akita_params::{
    sis::CommittedSourceClass, CommittedGroupBatchProfile, DecompositionParams,
    GroupCommitPhaseParams, OpeningClaimsLayout, PolynomialGroupLayout, ScheduleLookupKey,
    SisModulusProfileId,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_prover::SelectedProverOpeningData;
use akita_serialization::{AkitaSerialize, Compress};
use akita_types::{GroupBatchStatement, OpeningClaims, PolynomialGroupClaims};
use akita_verifier::SetupPolicy;
use jolt_field::{CanonicalEncoding, ExtField, Ring, Zero};
use jolt_transcript::{BytesMsg, Shake128};
use spongefish::{instantiations::Keccak, DuplexSpongeInterface, Encoding};
use std::io::{BufWriter, Write};
use std::{env, error::Error, fs, path::Path};

type Base = fp64::OneHot;

#[derive(Clone)]
struct Range<const BITS: usize>;

impl<const BITS: usize> CommitmentConfig for Range<BITS> {
    type Field = F;
    type ExtField = E;
    const RING_DIMENSION_SCHEDULE: RingDimensionSchedule = Base::RING_DIMENSION_SCHEDULE;
    fn schedule_family_name() -> &'static str {
        // The standalone GPU prover uses the fp64 one-hot sumcheck policy.
        Base::schedule_family_name()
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

type F = fp64::Field;
type E = fp64::ExtensionField;
type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn write_fields(out: &mut impl Write, fields: &[F]) -> Result<()> {
    for value in fields {
        out.write_all(
            &value
                .to_u64_checked()
                .ok_or("invalid fp64 coefficient")?
                .to_le_bytes(),
        )?;
    }
    Ok(())
}

fn run<Config: CommitmentConfig<Field = F, ExtField = E>>(
    proof_path: &Path,
    variables: usize,
    mode: &str,
    bits: usize,
) -> Result<()> {
    let session = b"akita-cuda-fp64-opening";
    let basis = BasisMode::Lagrange;
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(variables));
    let chunks = ChunkedWitnessCfg::default_non_chunked();
    let policy = policy_of::<Config>(chunks);
    let plan = akita_planner::find_schedule(
        &key,
        Config::committed_source_contract()?,
        &[],
        &policy,
        Config::ring_challenge_config,
    )?;
    let root_layout = OpeningClaimsLayout::new(variables, 1)?;
    let grinding = akita_config::derive_transcript_grinding_plan::<Config>(
        &plan.schedule,
        &root_layout,
        None,
    )?;
    if grinding.runs().iter().any(|run| {
        matches!(run.site(), akita_params::GrindingSite::SumcheckRound { .. })
            && run.grind_bits() != 0
    }) {
        return Err("standalone CUDA fixture requires the CUDA sumcheck policy".into());
    }
    let profile =
        GroupCommitPhaseParams::try_from_params(key.final_group, &plan.schedule.root.params)?;
    let profiles = CommittedGroupBatchProfile {
        final_group: profile,
        precommitteds: vec![],
    };
    if mode == "case" {
        layout::export_layout::<Config>(
            &proof_path.with_extension("layout"),
            &root_layout,
            &plan.schedule,
            4,
        )?;
    }
    let scheme = AkitaCommitmentScheme::new(TrustedScheduleCatalog::<Config>::new(
        ValidatedScheduleCatalog::try_new(
            Config::schedule_family_name(),
            [(profiles, plan.schedule)],
            &policy,
            Config::ring_challenge_config,
        )?,
        chunks,
    )?);
    let setup = scheme.setup_prover(variables, 1)?;
    let backend = CpuBackend::<F, E>::new(setup.expanded.clone())?;

    let point: Vec<E> = (0..variables)
        .map(|i| E::from_base_slice(&[F::from_u64(i as u64 + 2), F::from_u64(i as u64 + 3)]))
        .collect();
    let k = 1usize << bits;
    let values = (1usize << (variables - bits)) / (16 / bits);
    let indices: Vec<_> = (0..values as u64)
        .flat_map(|i| {
            let value = ((i.wrapping_mul(0x9e3779b97f4a7c15) >> 32) ^ i) as u16;
            (0..16)
                .step_by(bits)
                .map(move |shift| ((value >> shift) & (k - 1) as u16) as u8)
        })
        .collect();
    let hot = lagrange_weights(&point[..bits])?;
    let weights = lagrange_weights(&point[bits..])?;
    let evaluation = indices
        .iter()
        .zip(weights)
        .fold(E::zero(), |sum, (&index, weight)| {
            sum + weight * hot[index as usize]
        });
    let handle = backend.import_source(vec![OneHotPoly::<F, u8>::new(
        k,
        indices.iter().copied().map(Some).collect(),
    )?])?;
    let output = backend.commit(
        scheme.schedules(),
        &handle,
        GroupContext::scheduler_without_precommitted_groups(),
    )?;
    let commitment = output.committed_group;
    let claim = PolynomialGroupClaims::new(point.clone(), vec![evaluation], commitment.clone())?;
    let opening = SelectedProverOpeningData::from_committed_claims::<Config>(
        OpeningClaims::from_groups(vec![claim])?,
        vec![output.private_handle],
        scheme.schedules(),
    )?;
    let selection = opening.selection();
    if mode == "case" {
        let resolved = scheme.schedules().resolve_selection(selection)?;
        let (_, descriptor) = transcript_instance_descriptor::<F, Config>(
            &setup.expanded.descriptor,
            opening.opening_layout(),
            selection,
            resolved.schedule(),
            basis,
            None,
        )?;
        let session_id =
            spongefish::derive_session_id::<Shake128>(&akita_transcript::STANDALONE_SESSION_TAG);
        let mut preamble = session_id.as_bytes().to_vec();
        preamble.extend_from_slice(BytesMsg(session.as_slice()).encode().as_ref());
        preamble.extend_from_slice(&akita_transcript::PROTOCOL_TAG);
        preamble.extend_from_slice(BytesMsg(descriptor.as_slice()).encode().as_ref());
        preamble.extend_from_slice(commitment.digest().as_bytes());
        if preamble.len() % 8 != 0 {
            return Err("unaligned standalone preamble".into());
        }
        let mut expected = akita_transcript::new_prover_channel(session);
        akita_transcript::bind_instance(&mut expected, &descriptor)?;
        let site = akita_types::FoldSite::RootCommitment {
            group: 0,
            ring_dimension: commitment
                .profile()
                .outer_compression_plan()?
                .maps()
                .last()
                .ok_or("missing root compression map")?
                .ring_dimension(),
        }
        .id()?;
        akita_transcript::public_bytes(&mut expected, site, commitment.digest().as_bytes())?;
        let mut reconstructed = Keccak::default();
        reconstructed.absorb(&preamble);
        let mut intended = [0u8; 32];
        let mut obtained = [0u8; 32];
        expected.duplex_sponge_state.squeeze(&mut intended);
        reconstructed.squeeze(&mut obtained);
        if intended != obtained {
            return Err("standalone preamble differs from Akita channel".into());
        }

        let matrix = setup.expanded.shared_matrix().as_field_slice();
        let payload = commitment.rows().coeffs();
        let mut digest_prefix = Vec::from(akita_transcript::COMMITMENT_DIGEST_TAG);
        commitment.serialize_with_mode(&mut digest_prefix, Compress::No)?;
        let mut payload_bytes = Vec::new();
        write_fields(&mut payload_bytes, payload)?;
        let prefix_len = digest_prefix
            .strip_suffix(payload_bytes.as_slice())
            .ok_or("commitment payload is not the canonical serialization suffix")?
            .len();
        digest_prefix.truncate(prefix_len);
        preamble.truncate(preamble.len() - commitment.digest().as_bytes().len());
        let mut out = BufWriter::new(fs::File::create(proof_path)?);
        out.write_all(b"AK1HOT17")?;
        for n in [variables, matrix.len(), preamble.len() / 8, payload.len()] {
            out.write_all(&(n as u64).to_le_bytes())?;
        }
        write_fields(&mut out, matrix)?;
        out.write_all(&indices)?;
        let claim: Vec<F> = point
            .iter()
            .chain(std::iter::once(&evaluation))
            .flat_map(|value| [value.base_coefficient(0), value.base_coefficient(1)])
            .collect();
        write_fields(&mut out, &claim)?;
        out.write_all(&preamble)?;
        write_fields(&mut out, payload)?;
        out.write_all(&(digest_prefix.len() as u64).to_le_bytes())?;
        out.write_all(&digest_prefix)?;
        out.flush()?;
        println!("Exported fp64 opening case for 2^{variables} coefficients");
        return Ok(());
    }
    let proof = if mode == "reference" {
        scheme.batched_prove(&setup, opening, &backend, session, basis)?
    } else {
        fs::read(proof_path)?
    };
    let claims = OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
        point,
        vec![evaluation],
        &commitment,
    )?])?;
    let statement = GroupBatchStatement::new(selection, claims)?;
    let verifier = scheme.verifier(scheme.setup_verifier(&setup)?)?;
    verifier.batched_verify(&proof, session, statement, basis, SetupPolicy::Check(None))?;
    if mode == "reference" {
        fs::write(proof_path, &proof)?;
    }
    println!(
        "Verified {} proof bytes for 2^{variables} fp64 coefficients",
        proof.len()
    );
    Ok(())
}

fn main() -> Result<()> {
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(|| {
            let args: Vec<String> = env::args().collect();
            if args.len() != 5 || !matches!(args[1].as_str(), "case" | "reference" | "verify") {
                return Err(
                    "usage: cuda-range-width <case|reference|verify> <file> <log2-values> <4|8>"
                        .into(),
                );
            }
            let log_values: usize = args[3].parse().map_err(|_| "invalid log2-values")?;
            let path = Path::new(&args[2]);
            match args[4].as_str() {
                "4" if log_values <= 26 => run::<Range<4>>(path, log_values + 6, &args[1], 4),
                "8" if log_values <= 23 => run::<Range<8>>(path, log_values + 9, &args[1], 8),
                "4" | "8" => {
                    Err("the standalone opening layout supports up to 32 variables".into())
                }
                _ => Err("expected 4 or 8 bits".into()),
            }
            .map_err(|e| e.to_string())
        })?
        .join()
        .map_err(|_| "oracle thread panicked")??;
    Ok(())
}
