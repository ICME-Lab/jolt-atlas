use super::bridge::{as_flock_f128, into_flock_f128s};
use super::challenger::ProverChallenger;
use super::{
    Fixture, Reduced, SecurityLevel, Shape, TRAILER, profiles, ring_reduction, verified_fixture,
};
use flock_core::challenger::Challenger;
use flock_core::field::F128;
use flock_core::hash::HashKind;
use flock_core::pcs::ligerito::{
    LigeritoProfile, LigeritoProof, LigeritoSecurityConfig, recursive_prover_with_basis,
};
use flock_core::pcs::{PcsParams, ProverData, commit};
use std::{
    error::Error,
    fs,
    io::{BufWriter, Write},
};

fn setup(
    fixture: Fixture,
    security: SecurityLevel,
    packed: &[F128],
) -> Result<(LigeritoSecurityConfig, ProverData), Box<dyn Error>> {
    let m = fixture.t + fixture.s;
    let config = profiles::security_config(m, security).map_err(|e| format!("{e:?}"))?;
    let (_, data) = commit(
        packed,
        &PcsParams {
            m,
            log_inv_rate: config.levels[0].log_inv_rate,
            log_batch_size: config.initial_k,
            profile: LigeritoProfile::Fast,
            merkle_hash: HashKind::Blake3,
        },
    );
    Ok((config, data))
}

fn u32s(out: &mut impl Write, values: impl IntoIterator<Item = usize>) -> std::io::Result<()> {
    for n in values {
        out.write_all(&u32::try_from(n).unwrap().to_le_bytes())?;
    }
    Ok(())
}

fn fields(out: &mut impl Write, values: &[F128]) -> std::io::Result<()> {
    for v in values {
        out.write_all(&v.lo.to_le_bytes())?;
        out.write_all(&v.hi.to_le_bytes())?;
    }
    Ok(())
}

fn fold_only_pcs(fixture: Fixture, security: SecurityLevel) -> Result<pcs::Pcs, Box<dyn Error>> {
    if security != SecurityLevel::Bits128 {
        return Err("CUDA Ligerito requires the 128-bit profile with fold-only PoW".into());
    }
    let shape = Shape::new(fixture.t, fixture.s).map_err(|e| format!("{e:?}"))?;
    pcs::Pcs::new(&shape, security).map_err(|e| format!("{e:?}").into())
}

pub(super) fn prepare(
    path: &str,
    fixture: Fixture,
    security: SecurityLevel,
    config_only: bool,
) -> Result<(), Box<dyn Error>> {
    let pcs = fold_only_pcs(fixture, security)?;
    let config =
        profiles::security_config(fixture.t + fixture.s, security).map_err(|e| format!("{e:?}"))?;
    let mut schedule = pcs.pow_schedule().iter().copied();
    let mut out = BufWriter::new(fs::File::create(path)?);
    out.write_all(if config_only { b"LGC2" } else { b"LGI2" })?;
    u32s(&mut out, [config.log_n, config.levels.len()])?;
    for level in &config.levels {
        let mut folds = [0; 4];
        for slot in folds.iter_mut().take(level.k_recursive) {
            let (_, effective) = schedule
                .next()
                .ok_or("Missing fold PoW in World schedule")?;
            *slot = effective as usize;
        }
        let (native_query, effective_query) = schedule
            .next()
            .ok_or("Missing query PoW in World schedule")?;
        if native_query as usize != level.grinding_bits
            || effective_query != 0
            || level.ood_samples != 0
        {
            return Err("World is not configured for unique decoding with fold-only PoW".into());
        }
        u32s(
            &mut out,
            [
                level.k_recursive,
                level.log_inv_rate,
                level.queries,
                effective_query as usize,
                folds[0],
                folds[1],
                folds[2],
                folds[3],
                level.ood_samples,
            ],
        )?;
    }
    if schedule.next().is_some() {
        return Err("Unused PoW calls in World schedule".into());
    }
    if !config_only {
        let packed = into_flock_f128s(fixture.packed());
        let (_, data) = setup(fixture, security, &packed)?;
        fields(&mut out, &data.codeword)?;
        for node in &data.merkle_tree {
            out.write_all(node)?;
        }
    }
    out.flush()?;
    Ok(())
}

fn write_proof(out: &mut impl Write, proof: &LigeritoProof, next: F128) -> std::io::Result<()> {
    out.write_all(b"LGO1")?;
    u32s(
        out,
        [
            proof.recursive_roots.len() + 1,
            proof.sumcheck_transcript.len(),
            proof.ood_values.len(),
            proof.fold_grinding_nonces.len(),
        ],
    )?;
    out.write_all(&proof.initial_root)?;
    for root in &proof.recursive_roots {
        out.write_all(root)?;
    }
    for msg in &proof.sumcheck_transcript {
        fields(out, &[msg.u_0, msg.u_2])?;
    }
    fields(out, &proof.ood_values)?;
    fields(out, &proof.final_proof.yr)?;
    for nonce in proof
        .fold_grinding_nonces
        .iter()
        .chain(&proof.grinding_nonces)
    {
        out.write_all(&nonce.to_le_bytes())?;
    }
    fields(out, &[next])?;
    let levels = std::iter::once((
        &proof.initial_proof.opened_rows,
        &proof.initial_proof.merkle_proof,
    ))
    .chain(
        proof
            .recursive_proofs
            .iter()
            .map(|level| (&level.opened_rows, &level.merkle_proof)),
    )
    .chain(std::iter::once((
        &proof.final_proof.opened_rows,
        &proof.final_proof.merkle_proof,
    )));
    for (rows, path) in levels {
        u32s(out, [rows.len(), rows[0].len(), path.len()])?;
        for row in rows {
            fields(out, row)?;
        }
        for hash in path {
            out.write_all(hash)?;
        }
    }
    Ok(())
}

fn reference(fixture: Fixture, statement: &[u8]) -> Result<Vec<u8>, Box<dyn Error>> {
    let Reduced {
        security,
        mut transcript,
        target,
        basis,
        ..
    } = ring_reduction(fixture, statement)?;
    let packed = into_flock_f128s(fixture.packed());
    let (config, data) = setup(fixture, security, &packed)?;
    let (prover, _) = config.to_prover_verifier_configs()?;
    let pcs = fold_only_pcs(fixture, security)?;
    let target = as_flock_f128(target);
    let mut challenger =
        ProverChallenger::new_ligerito(&mut transcript, target, pcs.pow_schedule());
    let proof = recursive_prover_with_basis(
        &prover,
        packed,
        basis,
        target,
        &data.codeword,
        &data.merkle_tree,
        &mut challenger,
    );
    let queries = prover.queries[prover.recursive_steps];
    let _ = challenger.sample_f128_vec(queries.next_power_of_two().ilog2() as usize);
    let _ = challenger.sample_f128();
    if challenger.failed() {
        return Err("World Ligerito did not consume the selected PoW schedule".into());
    }
    transcript.public_message(&TRAILER);
    let next = as_flock_f128(transcript.verifier_message());
    let mut reference = Vec::new();
    write_proof(&mut reference, &proof, next)?;
    Ok(reference)
}

pub(super) fn prepare_reference(
    path: &str,
    fixture: Fixture,
    statement_path: &str,
) -> Result<(), Box<dyn Error>> {
    fs::write(path, reference(fixture, &fs::read(statement_path)?)?)?;
    Ok(())
}

pub(super) fn verify(path: &str, statement_path: &str) -> Result<(), Box<dyn Error>> {
    let fixture = verified_fixture(path)?;
    let reference = reference(fixture, &fs::read(statement_path)?)?;
    let actual = fs::read(format!("{path}.ligerito"))?;
    if actual != reference {
        let first = actual.iter().zip(&reference).position(|(a, b)| a != b);
        return Err(format!(
            "Ligerito differs from World at byte {first:?} ({} versus {} bytes)",
            actual.len(),
            reference.len()
        )
        .into());
    }
    println!("World matched the Ligerito proof and continuing transcript");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maximum_cuda_opening_uses_unique_decoding_and_fold_only_grinding() {
        let fixture = Fixture::new(14, 21, 0).unwrap();
        assert!(fold_only_pcs(fixture, SecurityLevel::Bits100).is_err());
        let pcs = fold_only_pcs(fixture, SecurityLevel::Bits128).unwrap();
        let config = profiles::security_config(35, SecurityLevel::Bits128).unwrap();
        let mut calls = pcs.pow_schedule().iter().copied();
        let query_counts = [309, 189, 155, 141, 134, 131, 130, 129];
        assert_eq!(config.levels.len(), query_counts.len());
        for (level, expected_queries) in config.levels.iter().zip(query_counts) {
            assert_eq!(
                level.regime,
                flock_core::pcs::ligerito::SoundnessRegime::Udr
            );
            assert_eq!(level.queries, expected_queries);
            assert_eq!(level.ood_samples, 0);
            for round in 0..level.k_recursive {
                let effective = level.fold_grinding_bits as u32;
                assert!(effective > 0);
                assert_eq!(calls.next(), Some((effective - round as u32, effective)));
            }
            assert_eq!(calls.next(), Some((4, 0)));
        }
        assert_eq!(calls.next(), None);
    }
}
