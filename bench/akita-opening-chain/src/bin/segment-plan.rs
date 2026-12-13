// Size a joint Akita opening with independently frozen commitment moments.
// The CSV has one-based reader/owner indices. Explicitly skip borrowed
// matrices when allocating source cells. Weights remain separate.
use akita_config::{policy_of, proof_optimized::fp64, CommitmentConfig};
use akita_params::{
    ChunkedWitnessCfg, CommittedGroupBatchProfile, GroupCommitPhaseParams, PolynomialGroupLayout,
    ScheduleLookupKey,
};
use akita_schedules::ValidatedScheduleCatalog;
type Cfg = fp64::Dense;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn main() -> Result<()> {
    let bits: usize = std::env::args().nth(1).unwrap().parse()?;
    let chunk = 1usize << bits;
    let mut moments = [[0usize; 3]; 25];
    let mut reads = vec![];
    for line in include_str!("../../results/flashprove-arrays.csv")
        .lines()
        .skip(1)
    {
        let a: Vec<_> = line.split(',').collect();
        let reader = a[0].parse::<usize>()? - 1;
        let owner = a[2].parse::<usize>()? - 1;
        let (moment, limbs) = match a[3] {
            "U3" => (1, 3),
            "BZ" | "ZZ" => (2, 1),
            _ => (0, 1),
        };
        let cells = a[4].parse::<usize>()? * a[5].parse::<usize>()? * limbs;
        if owner != reader {
            assert!(owner < reader && moment == 0);
            reads.push((reader, owner));
            continue;
        }
        moments[owner][moment] += cells;
    }
    assert_eq!(reads.len(), 24);
    let policy = policy_of::<Cfg>(ChunkedWitnessCfg::default_non_chunked());
    let contract = Cfg::committed_source_contract()?;
    // Each chunk is independently committed so that no future moment
    // contributes any data to a commitment used earlier.
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::new(bits, 1));
    let plan =
        akita_planner::find_schedule(&key, contract, &[], &policy, Cfg::ring_challenge_config)?;
    let profile =
        GroupCommitPhaseParams::try_from_params(key.final_group, &plan.schedule.root.params)?;
    let mut rows = vec![(
        CommittedGroupBatchProfile {
            final_group: profile,
            precommitteds: vec![],
        },
        plan.schedule,
    )];
    let base = akita_schedules::ResolvedScheduleRow::try_new(
        rows[0].0.clone(),
        rows[0].1.clone(),
        &policy,
    )?;
    let mut last = 0;
    for n in [3, 25] {
        let cells: usize = moments[..n].iter().flatten().sum();
        let k: usize = moments[..n]
            .iter()
            .flatten()
            .map(|x| x.div_ceil(chunk))
            .sum();
        assert!(k > last);
        last = k;
        println!("bits={bits} links={n} moments={} shared_reads={} cells={cells} chunks={k} padded={} endpoint_bytes={}",3*n,reads.iter().filter(|x|x.0<n).count(),k*chunk,k*16);
        let mut grouped = key.clone();
        grouped.precommitteds = vec![profile; k - 1];
        use akita_planner::emit::{GroupedGenerationRequest, PrecommittedProducer};
        let adapted = if std::env::var_os("FULL_SEARCH").is_some() {
            akita_planner::find_schedule(
                &grouped,
                contract,
                &vec![contract; k - 1],
                &policy,
                Cfg::ring_challenge_config,
            )?
        } else {
            let request = GroupedGenerationRequest::new(
                key.final_group,
                (1..k)
                    .map(|_| PrecommittedProducer::try_new(profile, contract))
                    .collect::<std::result::Result<Vec<_>, _>>()?,
            );
            assert_eq!(request.key(), grouped);
            let mut guided = policy.clone();
            guided.opening_basis_range.0 = guided
                .opening_basis_range
                .0
                .max(profile.outer.digits.log_basis);
            akita_planner::find_adapted_schedule(
                &base,
                &request,
                contract,
                &guided,
                Cfg::ring_challenge_config,
            )?
        };
        let final_group = GroupCommitPhaseParams::try_from_params(
            key.final_group,
            &adapted.schedule.root.params,
        )?;
        println!(
            "root_output_len={} recursive_folds={}",
            adapted.schedule.root.output_witness_len,
            adapted.schedule.recursive_folds.len()
        );
        rows.push((
            CommittedGroupBatchProfile {
                final_group,
                precommitteds: grouped.precommitteds,
            },
            adapted.schedule,
        ));
        ValidatedScheduleCatalog::try_new(
            Cfg::schedule_family_name(),
            rows.clone(),
            &policy,
            Cfg::ring_challenge_config,
        )?;
        println!("links={n} catalog_validated=true opening_executed=false");
    }
    Ok(())
}
