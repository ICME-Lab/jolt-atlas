// Synthetic device sources and public verifier inputs for the grouped CUDA benchmark.
use akita_config::{
    proof_optimized::fp64, transcript_instance_descriptor, CommitmentConfig, TrustedScheduleCatalog,
};
use akita_fold_check::segment::{akita::Config, schedule::successor};
use akita_params::{
    lagrange_weights, BasisMode, ChunkedWitnessCfg, GrindingSite, GroupCommitPhaseParams,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_serialization::{AkitaSerialize, Compress};
use akita_types::{
    opening_claims::{validate_carried_root, CARRIED_ROOT_TAG},
    Commitment, CommittedGroup, GroupBatchStatement, OpeningClaims, PolynomialGroupClaims, RingVec,
};
use akita_verifier::SetupPolicy;
use jolt_field::{Ring, Zero};
use jolt_transcript::{BytesMsg, Shake128};
use rayon::prelude::*;
use spongefish::Encoding;
use std::{
    env,
    error::Error,
    fs,
    io::{BufWriter, Read, Write},
    path::Path,
};

type F = fp64::Field;
type E = fp64::ExtensionField;
type Result<T> = std::result::Result<T, Box<dyn Error>>;
const DOMAIN: &[u8] = b"atlas/cuda-grouped-bench/v1";

fn write_word(out: &mut impl Write, word: u64) -> std::io::Result<()> {
    out.write_all(&word.to_le_bytes())
}

fn write_bytes(out: &mut impl Write, bytes: &[u8]) -> std::io::Result<()> {
    write_word(out, bytes.len() as u64)?;
    out.write_all(bytes)
}

fn read_word(input: &mut impl Read) -> std::io::Result<u64> {
    let mut bytes = [0; 8];
    input.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn sizing(profile: &GroupCommitPhaseParams) -> Result<(usize, usize)> {
    let map = profile.outer_compression_plan()?;
    let last = map.maps().last().ok_or("missing final map")?;
    Ok((last.ring_dimension(), map.terminal_coefficients()))
}

fn commitment(profile: GroupCommitPhaseParams, fields: Vec<F>) -> Result<CommittedGroup<F>> {
    let (degree, _) = sizing(&profile)?;
    Ok(CommittedGroup::new(
        profile,
        Commitment::new(RingVec::from_coeffs_with_ring_dim(fields, degree)?),
    )?)
}

fn prefix(profile: GroupCommitPhaseParams) -> Result<Vec<u8>> {
    let (_, count) = sizing(&profile)?;
    let zero = commitment(profile, vec![F::zero(); count])?;
    let mut bytes = akita_transcript::COMMITMENT_DIGEST_TAG.to_vec();
    zero.serialize_with_mode(&mut bytes, Compress::No)?;
    bytes.truncate(bytes.len() - count * 8);
    Ok(bytes)
}

fn matched_value(point: &[E]) -> Result<E> {
    let split = 4 + (point.len() - 4) / 2;
    let choice_weights = lagrange_weights(&point[..4])?;
    let low = lagrange_weights(&point[4..split])?;
    let high = lagrange_weights(&point[split..])?;
    Ok(high
        .into_par_iter()
        .enumerate()
        .map(|(chunk, high_weight)| {
            let mut partial = E::zero();
            for (offset, &weight) in low.iter().enumerate() {
                let row = (chunk * low.len() + offset) as u64;
                if row % 97 != 0 {
                    let mut value = row.wrapping_add(0x9e3779b97f4a7c15);
                    value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                    value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
                    let index = ((value ^ (value >> 31)) & 15) as usize;
                    partial += weight * choice_weights[index];
                }
            }
            high_weight * partial
        })
        .reduce(E::zero, |a, b| a + b))
}

fn claim(profile: &GroupCommitPhaseParams, seed: u64) -> Result<(Vec<E>, E, bool)> {
    let vars = profile.group.num_vars();
    let onehot =
        seed != 0 && profile.inner.digits.num_digits == 1 && profile.inner.digits.log_basis == 1;
    let point: Vec<_> = (0..vars)
        .map(|i| {
            E::new(
                F::from_u64(i as u64 + seed + 2),
                F::from_u64(i as u64 + if seed == 0 { 3 } else { 1 }),
            )
        })
        .collect();
    let value = if seed == 0 {
        matched_value(&point)?
    } else if onehot {
        lagrange_weights(&point[..4])?[(seed & 15) as usize]
    } else {
        E::new(F::from_u64(seed % 17 + 1), F::zero()) + point[0]
    };
    Ok((point, value, onehot))
}

fn seed(count: usize, stage: usize, group: usize) -> u64 {
    if count == 1 {
        0
    } else {
        (1 + stage * 131 + group) as u64
    }
}

fn main() -> Result<()> {
    // The patched Atlas reference also gates its CUDA transcript policy at runtime.
    env::set_var("AKITA_CUDA_OPENING", "1");
    let args: Vec<_> = env::args().collect();
    if args.len() != 6 {
        return Err("expected CATALOG CASE_DIR STAGES MAX_VARS export|verify".into());
    }
    let dir = Path::new(&args[2]);
    let count: usize = args[3].parse()?;
    if count == 0 {
        return Err("expected at least one stage".into());
    }
    let limit: usize = args[4].parse()?; // optional cap in fresh group domains, expressed as maximum variables
    let export = match args[5].as_str() {
        "export" => true,
        "verify" => false,
        _ => return Err("expected export or verify".into()),
    };
    if count == 1 {
        run::<fp64::Dense>(&args[1], dir, count, limit, export)
    } else {
        run::<Config>(&args[1], dir, count, limit, export)
    }
}

fn run<C: CommitmentConfig<Field = F, ExtField = E>>(
    path: &str,
    dir: &Path,
    count: usize,
    limit: usize,
    export: bool,
) -> Result<()> {
    let catalog = TrustedScheduleCatalog::<C>::from_artifact_bytes(
        &fs::read(path)?,
        ChunkedWitnessCfg::default_non_chunked(),
    )?;
    let limit = if count == 1 && limit == 0 {
        catalog
            .rows()
            .filter(|row| row.profiles().precommitteds.is_empty())
            .map(|row| row.profiles().final_group.group.num_vars())
            .max()
            .ok_or("missing singleton schedule")?
    } else {
        limit
    };
    let start = catalog
        .rows()
        .enumerate()
        .filter(|(_, row)| {
            count != 1
                || (row.profiles().precommitteds.is_empty()
                    && row.profiles().final_group.group.num_vars() == limit)
        })
        .min_by_key(|(_, row)| row.profiles().precommitteds.len())
        .ok_or("empty catalog")?;
    let sources = &start.1.profiles().precommitteds;
    let mut rows = vec![start];
    while rows.len() < count {
        let previous = rows.last().ok_or("empty chain")?.1;
        let mut expected: Vec<_> = successor(previous.schedule())?
            .iter()
            .map(|p| p.descriptor())
            .collect();
        expected.push(previous.profiles().final_group);
        expected.extend_from_slice(&sources[1..]);
        let next = catalog
            .rows()
            .enumerate()
            .find(|(_, row)| row.profiles().precommitteds == expected)
            .ok_or("no matching next row")?;
        validate_carried_root(previous.schedule(), next.1.schedule())?;
        rows.push(next);
    }
    let layouts = rows
        .iter()
        .map(|(_, row)| row.profiles().opening_layout())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let vars = layouts
        .iter()
        .map(|layout| layout.max_num_vars())
        .max()
        .ok_or("no groups")?;
    if vars > limit {
        return Err("layout exceeds requested variable limit".into());
    }
    let groups = layouts
        .iter()
        .map(|layout| layout.num_total_polynomials())
        .max()
        .ok_or("no groups")?;
    let domain = if count == 1 {
        b"akita-cuda-fp64-opening".as_slice()
    } else {
        DOMAIN
    };
    let scheme = AkitaCommitmentScheme::new(catalog.clone());
    let setup = scheme.setup_prover(vars, groups)?;
    if export {
        fs::create_dir_all(dir)?;
        let mut out = BufWriter::new(fs::File::create(dir.join("input"))?);
        write_word(&mut out, count as u64)?;
        let matrix = setup.expanded.shared_matrix().as_field_slice();
        write_word(&mut out, matrix.len() as u64)?;
        for field in matrix {
            write_word(&mut out, field.to_canonical_u64())?;
        }
        for (i, ((index, row), layout)) in rows.iter().zip(&layouts).enumerate() {
            println!("{index}");
            let profiles = row.profiles();
            let (grinding, mut descriptor) = transcript_instance_descriptor::<F, C>(
                setup.expanded.descriptor(),
                layout,
                row.selection(),
                row.schedule(),
                BasisMode::Lagrange,
                None,
            )?;
            if grinding.runs().iter().any(|run| {
                matches!(run.site(), GrindingSite::SumcheckRound { .. }) && run.grind_bits() != 0
            }) {
                return Err("fixture expects Akita's CUDA sumcheck policy".into());
            }
            if i + 1 < count {
                descriptor.extend_from_slice(CARRIED_ROOT_TAG);
            }
            let mut preamble = Vec::new();
            if i == 0 {
                let id = spongefish::derive_session_id::<Shake128>(
                    &akita_transcript::STANDALONE_SESSION_TAG,
                );
                preamble.extend_from_slice(id.as_bytes());
                preamble.extend_from_slice(BytesMsg(domain).encode().as_ref());
            }
            preamble.extend_from_slice(&akita_transcript::PROTOCOL_TAG);
            preamble.extend_from_slice(BytesMsg(descriptor.as_slice()).encode().as_ref());
            if preamble.len() % 8 != 0 {
                return Err("unaligned CUDA preamble".into());
            }
            write_bytes(&mut out, &preamble)?;
            if i + 1 < count {
                let carried = successor(row.schedule())?;
                if carried.len() != 1 {
                    return Err("expected the direct-setup carry".into());
                }
                write_bytes(&mut out, &prefix(carried[0].descriptor())?)?;
            } else {
                write_bytes(&mut out, &[])?;
            }
            let all = profiles
                .precommitteds
                .iter()
                .chain(std::iter::once(&profiles.final_group));
            for (g, profile) in all.enumerate().skip(usize::from(i != 0)) {
                let seed = seed(count, i, g);
                let (point, value, onehot) = claim(profile, seed)?;
                write_word(&mut out, seed)?;
                write_word(&mut out, u64::from(onehot))?;
                write_bytes(&mut out, &prefix(*profile)?)?;
                for x in point.iter().chain(std::iter::once(&value)) {
                    write_word(&mut out, x.c0().to_canonical_u64())?;
                    write_word(&mut out, x.c1().to_canonical_u64())?;
                }
            }
        }
    } else {
        let verifier = scheme.verifier(scheme.setup_verifier(&setup)?)?;
        let proof = fs::read(dir.join("proof"))?;
        let mut payload = &fs::read(dir.join("payload"))?[..];
        let mut chain =
            (count > 1).then(|| verifier.opening_chain(&proof, domain, SetupPolicy::Check(None)));
        for (i, (_, row)) in rows.iter().enumerate() {
            let profiles = row.profiles();
            let groups = profiles
                .precommitteds
                .iter()
                .chain(std::iter::once(&profiles.final_group))
                .enumerate()
                .skip(usize::from(i != 0))
                .map(|(g, profile)| {
                    let (p, v, _) = claim(profile, seed(count, i, g))?;
                    let len = read_word(&mut payload)? as usize;
                    let fields = (0..len)
                        .map(|_| read_word(&mut payload).map(F::from_u64))
                        .collect::<std::io::Result<Vec<_>>>()?;
                    Ok((p, v, commitment(*profile, fields)?))
                })
                .collect::<Result<Vec<_>>>()?;
            let claims = groups
                .iter()
                .map(|(point, value, handle)| {
                    PolynomialGroupClaims::new(point.as_slice(), vec![*value], handle)
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let statement =
                GroupBatchStatement::new(row.selection(), OpeningClaims::from_groups(claims)?)?;
            if count == 1 {
                verifier.batched_verify(
                    &proof,
                    domain,
                    statement,
                    BasisMode::Lagrange,
                    SetupPolicy::Check(None),
                )?;
            } else if let Some((_, next)) = rows.get(i + 1) {
                chain
                    .as_mut()
                    .ok_or("missing grouped verifier")?
                    .fold(statement, next.selection())?;
            } else {
                chain
                    .take()
                    .ok_or("missing grouped verifier")?
                    .close(statement)?;
            }
        }
        if !payload.is_empty() {
            return Err("unexpected commitment data".into());
        }
        println!("verified stages={count} proof_bytes={}", proof.len());
    }
    Ok(())
}
