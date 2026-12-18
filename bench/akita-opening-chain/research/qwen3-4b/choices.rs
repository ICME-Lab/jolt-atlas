//! Compare the ordinary single and grouped Akita schedules using the same source contract.
use akita_config::{policy_of, CommitmentConfig, TrustedScheduleCatalog};
use akita_params::{
    ChunkedWitnessCfg, CommittedGroupBatchProfile, GroupCommitPhaseParams, PolynomialGroupLayout,
};
use akita_planner::emit::{GroupedGenerationRequest, PrecommittedProducer};
use akita_schedules::ValidatedScheduleCatalog;
use qwen3_akita::Word;
use std::{collections::BTreeMap, env, fs, path::Path};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const CHUNKS: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();

fn plan(
    out: &Path,
    order: &[usize],
    fixed: &BTreeMap<usize, PrecommittedProducer>,
) -> Result<PrecommittedProducer> {
    let (&n, prior) = order.split_last().unwrap();
    let name = order
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join("-");
    let req = GroupedGenerationRequest::new(
        PolynomialGroupLayout::new(n, 1),
        prior.iter().map(|i| fixed[i]).collect(),
    );
    let key = req.key();
    let def = policy_of::<Word>(CHUNKS);
    let mut policy = def;
    policy.opening_basis_range = (3, 3);
    policy.inner_basis_range = (16, 16);
    let p = if std::env::args_os().nth(2).is_some() && !prior.is_empty() {
        let key = GroupedGenerationRequest::new(PolynomialGroupLayout::new(n, 1), vec![]).key();
        let cat = ValidatedScheduleCatalog::from_artifact_bytes(
            &fs::read(out.join(format!("{n}.catalog")))?,
            Word::schedule_family_name(),
            &def,
            Word::ring_challenge_config,
        )?;
        akita_planner::find_adapted_schedule(
            cat.resolve_key(&key)?,
            &req,
            Word::committed_source_contract()?,
            &policy,
            Word::ring_challenge_config,
        )?
    } else {
        akita_planner::find_schedule(
            &key,
            Word::committed_source_contract()?,
            &req.source_contracts(),
            &policy,
            Word::ring_challenge_config,
        )?
    };
    let root = &p.schedule.root;
    let params = GroupCommitPhaseParams::try_from_params(key.final_group, &root.params)?;
    let final_group = PrecommittedProducer::try_new(params, Word::committed_source_contract()?)?;
    let stable = fixed.get(&n).is_none_or(|v| *v == final_group);
    let first = root.output_witness_len;
    let digits = params.inner.digits.num_digits;
    let total = first
        + p.schedule
            .recursive_folds
            .iter()
            .map(|f| f.output_witness_len)
            .sum::<usize>();
    let payload = p.estimate.estimated_proof_payload_bytes()?;
    let setup = p.estimate.estimated_num_setup_field_elements;
    let levels = p.schedule.recursive_folds.len();
    let profile = CommittedGroupBatchProfile {
        final_group: params,
        precommitteds: key.precommitteds,
    };
    let cat = ValidatedScheduleCatalog::try_new(
        Word::schedule_family_name(),
        [(profile, p.schedule)],
        &def,
        Word::ring_challenge_config,
    )?;
    let b = cat.to_artifact_bytes()?;
    TrustedScheduleCatalog::<Word>::new(cat, CHUNKS)?;
    fs::write(out.join(format!("{name}.catalog")), b)?;
    println!("{name},{stable},{digits},{levels},{first},{total},{setup},{payload}");
    Ok(final_group)
}
fn main() -> Result<()> {
    let out = env::args_os().nth(1).unwrap();
    let out = Path::new(&out);
    fs::create_dir_all(out)?;
    let mut fixed = BTreeMap::new();
    println!("group_order,original_final,digits,folds,root_words,total_words,setup_fields,estimated_payload_bytes");
    let sizes = [26, 30, 32];
    for i in sizes {
        fixed.insert(i, plan(out, &[i], &fixed)?);
    }
    if let Some(arg) = std::env::args_os().nth(2) {
        if arg != "guided" {
            return Err("expected guided".into());
        }
        let p = plan(out, &sizes, &fixed)?;
        assert!(p == fixed[&32]);
        return Ok(());
    }
    for i in sizes {
        for j in sizes {
            if i == j {
                continue;
            }
            let k = sizes.iter().sum::<usize>() - i - j;
            for order in [&[i, j][..], &[i, j, k][..]] {
                if let Err(e) = plan(out, order, &fixed) {
                    eprintln!("{order:?} {e}");
                }
            }
        }
    }
    Ok(())
}
