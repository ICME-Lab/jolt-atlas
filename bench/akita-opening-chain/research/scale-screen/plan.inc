fn root(n: usize, m: usize) -> Result<()> {
    type C = Signed<13>;
    let req = GroupedGenerationRequest::new(PolynomialGroupLayout::new(n, m), vec![]);
    let key = req.key();
    let def = policy_of::<C>(CHUNKS);
    let mut policy = def;
    policy.opening_basis_range = (3, 3);
    let p = akita_planner::find_schedule(
        &key, C::committed_source_contract()?, &req.source_contracts(), &policy, C::ring_challenge_config,
    )?;
    let r = &p.schedule.root;
    let g = &r.params.groups()[0];
    let d = g.profile.inner.matrix.ring_dimension();
    let pos = g.num_positions_per_block();
    let b = g.num_live_blocks();
    let w = g.opening_method().physical_coefficient_width(2, d)?;
    assert_eq!(d*pos*b, 1<<n);
    let z = d * pos * g.num_digits_inner() * g.num_digits_fold();
    let e = m * b * w * g.num_digits_open();
    let t = m * b * d * g.a_rows_len() * g.num_digits_outer();
    let commitment = g.profile.outer_compression_plan()?.terminal_coefficients() * 8;
    let method = match g.opening_method() {
        akita_params::OpeningMethod::EvaluationTrace => 0,
        akita_params::OpeningMethod::SubringCoefficientPacking { challenge_subring_dimension } => challenge_subring_dimension,
    };
    let partials = m * b * if method == 0 { d } else { method };
    let fc = g.fold_challenge_config();
    let meta = if std::env::args().nth(3).as_deref() == Some("bank") {
        format!(",{method},{},{},{},{},{},{},{}", g.log_basis_inner(), g.num_digits_outer(),
                g.num_digits_open(), g.num_digits_fold(), fc.count_pm1, fc.count_pm2, g.log_basis_outer())
    } else { String::new() };
    let inner = g.num_digits_inner();
    let a = g.a_rows_len();
    let rank = r.output_witness_len;
    assert!(rank >= z+e+t);
    let all = CommittedGroupBatchProfile {
        final_group: GroupCommitPhaseParams::try_from_params(key.final_group, &r.params)?,
        precommitteds: vec![],
    };
    let recursive: usize = p.schedule.recursive_folds.iter().map(|f| f.output_witness_len).sum();
    let setup = p.estimate.estimated_num_setup_field_elements;
    let payload = p.estimate.estimated_proof_payload_bytes()?;
    let catalog = ValidatedScheduleCatalog::try_new(
        C::schedule_family_name(), [(all, p.schedule)], &def, C::ring_challenge_config,
    )?;
    let bytes = TrustedScheduleCatalog::<C>::new(catalog, CHUNKS)?.to_artifact_bytes()?;
    TrustedScheduleCatalog::<C>::from_artifact_bytes(&bytes, CHUNKS)?.resolve_key(&key)?;
    println!("{n},{m},{d},{pos},{b},{w},{inner},{a},{partials},{z},{e},{t},{rank},{recursive},{setup},{commitment},{payload},{}{meta}", bytes.len());
    Ok(())
}

fn main() -> Result<()> {
    root(std::env::args().nth(1).unwrap().parse()?, std::env::args().nth(2).unwrap().parse()?)
}
