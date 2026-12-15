type C = Signed<13>;
fn measure(
    label: &str, n: usize, m: usize, previous: Vec<PrecommittedProducer>
) -> Result<PrecommittedProducer> {
    let req = GroupedGenerationRequest::new(PolynomialGroupLayout::new(n, m), previous);
    let key = req.key();
    let def = policy_of::<C>(CHUNKS);
    let mut policy = def;
    policy.opening_basis_range = (3,3);
    let contract = C::committed_source_contract()?;
    let p = akita_planner::find_schedule(
        &key, contract, &req.source_contracts(), &policy, C::ring_challenge_config,
    )?;
    let root = &p.schedule.root;
    let profile = GroupCommitPhaseParams::try_from_params(key.final_group, &root.params)?;
    let mut partial = 0;
    let mut packed = 0;
    let mut images = 0;
    let mut z = 0;
    let mut columns = 0;
    let mut first = 0;
    let mut commit = 0;
    let mut digits = 0;
    let mut geometry = String::new();
    let groups = root.params.groups().len();
    assert_eq!(groups, key.precommitteds.len()+1);
    for (i,g) in root.params.groups().iter().enumerate() {
        let stored = if i+1==groups { profile } else { key.precommitteds[i] };
        assert_eq!(g.profile,stored);
        let width=g.profile.group.num_polynomials();
        let d=g.profile.inner.matrix.ring_dimension();
        let pos=g.num_positions_per_block();
        let b=g.num_live_blocks();
        let h=g.num_digits_inner();
        let w=g.opening_method().physical_coefficient_width(2,d)?;
        let sub=match g.opening_method() {
            akita_params::OpeningMethod::EvaluationTrace => d,
            akita_params::OpeningMethod::SubringCoefficientPacking {challenge_subring_dimension} => challenge_subring_dimension,
        };
        assert_eq!(d*pos*b,1<<n);
        let f=g.fold_challenge_config();
        let limbs = width*b*d*g.a_rows_len();
        columns+=width;
        digits+=h*width*(1usize<<n);
        partial+=width*b*sub;
        packed+=width*b*w;
        images+=limbs;
        z+=d*pos*h;
        first+=d*pos*h*g.num_digits_fold()+width*b*w*g.num_digits_open()+limbs*g.num_digits_outer();
        commit+=g.profile.outer_compression_plan()?.terminal_coefficients()*8;
        if i==0 || i+1==groups {
            geometry+=&format!("{width}/{d}/{sub}/{pos}/{b}/{h}/{}/{}/{}/{} ",g.log_basis_inner(),g.a_rows_len(),f.count_pm1,f.count_pm2);
        } else {
            assert_eq!(stored,key.precommitteds[0]);
        }
    }
    let root_size=root.output_witness_len;
    assert!(root_size>=first);
    let recursive: usize=p.schedule.recursive_folds.iter().map(|x| x.output_witness_len).sum();
    let payload=p.estimate.estimated_proof_payload_bytes()?;
    let setup=p.estimate.estimated_num_setup_field_elements;
    let batch=CommittedGroupBatchProfile {final_group:profile,precommitteds:key.precommitteds.clone()};
    let cat=ValidatedScheduleCatalog::try_new(C::schedule_family_name(),[(batch,p.schedule)],&def,C::ring_challenge_config)?;
    let bytes=TrustedScheduleCatalog::<C>::new(cat,CHUNKS)?.to_artifact_bytes()?;
    TrustedScheduleCatalog::<C>::from_artifact_bytes(&bytes,CHUNKS)?.resolve_key(&key)?;
    println!("{label},{groups},{n},{columns},{digits},{partial},{packed},{images},{z},{root_size},{recursive},{setup},{commit},{payload},{},{}",bytes.len(),geometry.trim());
    Ok(PrecommittedProducer::try_new(profile,contract)?)
}

fn main() -> Result<()> {
    let v = std::env::args().skip(1).map(|s|s.parse::<usize>().unwrap()).collect::<Vec<_>>();
    let [n,m,head,c] = v[..] else {unreachable!()};
    if c==1 {measure("head",n,head,vec![])?;}
    else {
        let earlier=measure("base",n,m,vec![])?;
        measure("head",n,head,vec![])?;
        measure("all",n,head,vec![earlier;c-1])?;
    }
    Ok(())
}
