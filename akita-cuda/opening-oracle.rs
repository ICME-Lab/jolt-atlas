// Test the GPU wire bytes with the pinned public verifier.
use akita_config::{
    CommitmentConfig, RecursiveCommitmentConfig, proof_optimized::fp64,
    transcript_instance_descriptor,
};
use akita_cpu_backend::{CpuBackend, DensePoly, GroupContext, OneHotPoly};
use akita_params::{BasisMode, ChunkedWitnessCfg, lagrange_weights};
use akita_pcs::AkitaCommitmentScheme;
use akita_prover::SelectedProverOpeningData;
use akita_serialization::{AkitaSerialize, Compress};
use akita_types::{GroupBatchStatement, OpeningClaims, PolynomialGroupClaims};
use akita_verifier::SetupPolicy;
use jolt_field::{CanonicalEncoding, ExtField, Ring, Zero};
use jolt_transcript::{BytesMsg, Shake128};
use spongefish::{DuplexSpongeInterface, Encoding, instantiations::Keccak};
use std::io::{BufWriter, Write};
use std::{env, error::Error, fs, path::Path};

type Dense = RecursiveCommitmentConfig<fp64::Dense>;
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
    checkout: &Path,
    proof_path: &Path,
    variables: usize,
    mode: &str,
    onehot: bool,
    matched_dense: bool,
) -> Result<()> {
    let session = b"akita-cuda-fp64-opening";
    let basis = BasisMode::Lagrange;
    let family = Config::schedule_family_name();
    let catalog = fs::read(checkout.join(format!("artifacts/schedules/{family}.aks")))?;
    let scheme = AkitaCommitmentScheme::<Config>::from_schedule_artifact(
        &catalog,
        ChunkedWitnessCfg::default_non_chunked(),
    )?;
    let setup = scheme.setup_prover(variables, 1)?;
    let backend = CpuBackend::<F, E>::new(setup.expanded.clone())?;

    let point: Vec<E> = (0..variables)
        .map(|i| E::from_base_slice(&[F::from_u64(i as u64 + 2), F::from_u64(i as u64 + 3)]))
        .collect();
    let mut source = Vec::new();
    let mut indices = Vec::new();
    let (handle, evaluation) = if onehot || matched_dense {
        let k = 16;
        let rows = 1usize << (variables - 4);
        let choices: Vec<_> = (0..rows)
            .map(|row| {
                let mut x = (row as u64).wrapping_add(0x9e3779b97f4a7c15);
                x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
                x ^= x >> 31;
                (row % 97 != 0).then_some((x % k as u64) as u8)
            })
            .collect();
        let split = 4 + (variables - 4) / 2;
        let choice_weights = lagrange_weights(&point[..4])?;
        let low = lagrange_weights(&point[4..split])?;
        let high = lagrange_weights(&point[split..])?;
        let evaluation = choices.chunks_exact(low.len()).zip(high).fold(
            E::zero(),
            |sum, (chunk, high_weight)| {
                let part = chunk
                    .iter()
                    .zip(&low)
                    .fold(E::zero(), |sum, (choice, &weight)| match choice {
                        Some(index) => sum + weight * choice_weights[*index as usize],
                        None => sum,
                    });
                sum + part * high_weight
            },
        );
        if onehot && mode == "case" {
            indices = choices
                .iter()
                .map(|choice| choice.unwrap_or(u8::MAX))
                .collect();
        }
        let handle = if onehot {
            backend.import_source(vec![OneHotPoly::<F, u8>::new(k, choices)?])?
        } else {
            source.resize(rows * k, F::zero());
            for (row, choice) in choices.into_iter().enumerate() {
                if let Some(choice) = choice {
                    source[k * row + usize::from(choice)] = F::from_u64(1);
                }
            }
            backend.import_source(vec![DensePoly::from_field_evals(variables, &source)?])?
        };
        (handle, evaluation)
    } else {
        source = (0..1usize << variables)
            .map(|i| F::from_u128_reduced((i as u64).wrapping_mul(0x9e3779b97f4a7c15) as u128))
            .collect();
        let evaluation = source
            .iter()
            .zip(lagrange_weights(&point)?)
            .fold(E::zero(), |sum, (&value, weight)| {
                sum + weight * E::from_base_slice(&[value, F::zero()])
            });
        (
            backend.import_source(vec![DensePoly::from_field_evals(variables, &source)?])?,
            evaluation,
        )
    };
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
        out.write_all(if onehot { b"AK1HOT17" } else { b"AKDENSE2" })?;
        for n in [variables, matrix.len(), preamble.len() / 8, payload.len()] {
            out.write_all(&(n as u64).to_le_bytes())?;
        }
        write_fields(&mut out, matrix)?;
        if onehot {
            out.write_all(&indices)?;
        } else {
            write_fields(&mut out, &source)?;
        }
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
    let args: Vec<_> = env::args_os().skip(1).collect();
    let profile = args.get(4).and_then(|arg| arg.to_str());
    let onehot = profile == Some("onehot");
    let matched_dense = profile == Some("matched-dense");
    if args.len() != 4 + usize::from(onehot || matched_dense)
        || (args[2] != "verify" && args[2] != "reference" && args[2] != "case")
    {
        return Err(
            "expected: CHECKOUT OUTPUT verify|reference|case VARIABLES [onehot|matched-dense]"
                .into(),
        );
    }
    let variables = args[3]
        .to_str()
        .ok_or("invalid variables")?
        .parse::<usize>()?;
    if variables >= usize::BITS as usize || ((onehot || matched_dense) && variables < 4) {
        return Err("variables overflow the source length".into());
    }
    // Akita uses fixed-size ring buffers on the prover's stack.
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || {
            let checkout = Path::new(&args[0]);
            let path = Path::new(&args[1]);
            let mode = args[2].to_str().ok_or("invalid mode")?;
            if onehot {
                run::<fp64::OneHot>(checkout, path, variables, mode, true, false)
            } else if matched_dense {
                run::<fp64::Dense>(checkout, path, variables, mode, false, true)
            } else {
                run::<Dense>(checkout, path, variables, mode, false, false)
            }
            .map_err(|error| error.to_string())
        })?
        .join()
        .map_err(|_| "Akita oracle thread panicked")??;
    Ok(())
}
