fn plan<const B: u32>(
    label: &str,
    n: usize,
    prev: Vec<PrecommittedProducer>,
    pin: bool,
) -> Result<PrecommittedProducer> {
    let request = GroupedGenerationRequest::new(PolynomialGroupLayout::new(20, n), prev);
    let key = request.key();
    let def = policy_of::<Signed<B>>(CHUNKS);
    let mut policy = def;
    policy.opening_basis_range = (3, 3);
    if pin {
        policy.inner_basis_range = (B, B);
    }
    let contract = Signed::<B>::committed_source_contract()?;
    let p = akita_planner::find_schedule(
        &key,
        contract,
        &request.source_contracts(),
        &policy,
        Signed::<B>::ring_challenge_config,
    )?;
    let root = &p.schedule.root;
    let profile = GroupCommitPhaseParams::try_from_params(key.final_group, &root.params)?;
    if label.is_empty() {
        return Ok(PrecommittedProducer::try_new(profile, contract)?);
    }
    let total = root.output_witness_len
        + p.schedule
            .recursive_folds
            .iter()
            .map(|f| f.output_witness_len)
            .sum::<usize>();
    let payload = p.estimate.estimated_proof_payload_bytes()?;
    let setup = p.estimate.estimated_num_setup_field_elements;
    let count = p.schedule.recursive_folds.len();
    let first = root.output_witness_len;
    let all = CommittedGroupBatchProfile {
        final_group: profile,
        precommitteds: key.precommitteds,
    };
    let name = Signed::<B>::schedule_family_name();
    let cat = ValidatedScheduleCatalog::try_new(
        name,
        [(all, p.schedule)],
        &def,
        Signed::<B>::ring_challenge_config,
    )?;
    let bytes = TrustedScheduleCatalog::<Signed<B>>::new(cat, CHUNKS)?.to_artifact_bytes()?;
    fs::write(format!("{label}.akita"), &bytes)?;
    let back = ValidatedScheduleCatalog::from_artifact_bytes(
        &fs::read(format!("{label}.akita"))?,
        name,
        &def,
        Signed::<B>::ring_challenge_config,
    )?;
    let mut rows = back.rows();
    let row = rows.next().unwrap();
    assert!(rows.next().is_none());
    let r = &row.schedule().root;
    assert_eq!(first, r.output_witness_len);
    let mut planes = 0;
    let mut setup_rows = 0;
    for (i, g) in r.params.groups().iter().enumerate() {
        let width = g.profile.group.num_polynomials();
        let d = g.profile.inner.matrix.ring_dimension();
        let (pos, blocks) = (g.num_positions_per_block(), g.num_live_blocks());
        let carrier = match g.opening_method() {
            akita_params::OpeningMethod::EvaluationTrace => d,
            akita_params::OpeningMethod::SubringCoefficientPacking {
                challenge_subring_dimension,
            } => challenge_subring_dimension,
        };
        assert_eq!(d * pos * blocks, 1 << 20);
        let (b, h) = (g.log_basis_inner(), g.num_digits_inner());
        assert_eq!(g.log_basis_open(), 3);
        let f = g.fold_challenge_config();
        let setup_len = g.a_rows_len();
        planes += width * h;
        setup_rows += setup_len * width;
        let (reach, hi) =
            akita_params::sis::decomposition_digits::checked_balanced_digit_representable_bounds(
                b, h,
            );
        eprintln!(
            "{label},{i},{width},{d},{carrier},{pos},{blocks},{setup_len},{b},{h},{},{},{},{},{}",
            g.num_digits_fold(),
            f.count_pm1,
            f.count_pm2,
            reach.unwrap(),
            hi.unwrap()
        );
    }
    println!(
        "{label},pass,{},{planes},{setup_rows},{count},{first},{total},{setup},{payload},{}",
        r.params.groups().len(),
        bytes.len()
    );
    Ok(PrecommittedProducer::try_new(profile, contract)?)
}
fn case<const B: u32>(name: &str, n: usize, pin: bool, small: usize, other: usize) -> Result<()> {
    let mut v = vec![];
    if small > 0 {
        v.push(plan::<3>("", small, vec![], false)?);
    }
    if other > 0 {
        v.push(plan::<8>("", other, vec![], pin)?);
    }
    plan::<B>(name, n - small - other, v, pin)?;
    Ok(())
}
fn sets<const B: u32>() {
    for pin in [false, true] {
        let how = if pin { "pin" } else { "auto" };
        for (tag, n, small, other) in [
            ("W", 149, 0, 0),
            ("WD", 373, 0, 0),
            ("WDU", 625, 0, 0),
            ("WD", 373, 84, 0),
            ("WDU", 625, 168, 0),
            ("WD", 373, 84, 233),
            ("WDU", 625, 168, 317),
        ] {
            if (B == 7 && n != 149) || (B == 16 && n != 625) || (other != 0 && B <= 8) {
                continue;
            }
            let name = format!("{tag}-{small}-{other}-{B}-{how}");
            if let Err(e) = case::<B>(&name, n, pin, small, other) {
                let reason = e.to_string().replace([',', '\n'], " ");
                println!("{name},rejected {reason},,,,,,,,,");
            }
        }
    }
}
fn main() {
    println!("case,status,groups,source_planes,weighted_rows,recursions,root,total,setup,payload,catalog_bytes");
    eprintln!("case,index,width,ring,carrier,positions,blocks,rows,basis,digits,fold_digits,pm1,pm2,negative,positive");
    sets::<7>();
    sets::<8>();
    sets::<9>();
    sets::<10>();
    sets::<11>();
    sets::<12>();
    sets::<13>();
    sets::<16>();
}
