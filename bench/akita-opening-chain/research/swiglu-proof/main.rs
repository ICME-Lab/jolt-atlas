include!("shared.inc");
include!("paired.inc");
include!("endpoints.inc");
include!("fraction.inc");
include!("ranges.inc");
include!("data.rs");
include!("project.rs");
include!("linear.rs");
#[cfg(test)]
mod tests;

const TAG: &[u8] = b"atlas/qwen3/spherical-v16/swiglu/v1";
type Config = Signed<16>;

fn main() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() != 11 || std::env::var_os("AKITA_QA").is_some() {
        return Err("action data item t bits mode catalog pin registration stage".into());
    }
    let action = args[1].as_str();
    let control = match args[6].as_str() {
        "virtual" => false,
        "activation" => true,
        _ => return Err("control".into()),
    };
    let c = Shape {
        t: args[4].parse()?,
        bits: if args[5] == "20e" {
            20
        } else {
            args[5].parse()?
        },
        expanded_tail: args[5] == "20e",
        control,
    };
    if !(129..=1024).contains(&c.t) || !(19..=23).contains(&c.bits) {
        return Err("shape".into());
    }
    let start = Instant::now();
    let cat = fs::read(&args[7])?;
    if content_hash(&cat) != args[8] {
        return Err("catalog pin".into());
    }
    let scheme = AkitaCommitmentScheme::<Config>::new(TrustedScheduleCatalog::from_artifact_bytes(
        &cat, CHUNKS,
    )?);
    let row = scheme.schedules().rows().next().ok_or("catalog row")?;
    let profiles = row.profiles();
    let dp = profiles.final_group;
    if profiles.precommitteds.len() != 1 {
        return Err("group number".into());
    }
    let ep = profiles.precommitteds[0];
    if ep.group.num_vars() != c.e()
        || ep.group.num_polynomials() != c.columns()
        || dp.group.num_vars() != c.late()
        || dp.group.num_polynomials() != 1
    {
        return Err("catalog shape".into());
    }
    let setup = scheme.setup_prover(c.e().max(c.late()), c.columns() + 1)?;
    let setup_s = elapsed(start);
    let t = Instant::now();
    let p = Public::read(c, &args[2], &args[3], &args[9], &args[10])?;
    let read_s = elapsed(t);
    if action == "verify" {
        let io = Instant::now();
        if fs::metadata("side")?.len() > (8 + 4 * WORDS + 4 * c.exceptions()) as u64 {
            return Err("side bytes".into());
        }
        let side = fs::read("side")?;
        let [early, late, red, proof] = read_frames("packet")?;
        let io = elapsed(io);
        let start = Instant::now();
        let alpha = Alphabet::parse(c, &side)?;
        let e = parse(ep, &early)?;
        let l = parse(dp, &late)?;
        let mut ch = new_verifier_channel(TAG, &red);
        let (dir, r, goal) = directions(&mut ch, &p, &side, &early, &alpha, None)?;
        let project = elapsed(start);
        let a = Lookup {
            dir: &dir,
            r,
            goal,
            late: &late,
            alpha: &alpha,
        };
        let (q, times) = reduce(&mut ch, &p, a, None)?;
        ch.check_eof()?;
        let clock = Instant::now();
        let claims = vec![
            PolynomialGroupClaims::new(q.x, q.values, &e)?,
            PolynomialGroupClaims::new(q.late.0, vec![q.late.1], &l)?,
        ];
        let st = GroupBatchStatement::new(row.selection(), OpeningClaims::from_groups(claims)?)?;
        let bind = digest(&[TAG, &p.id, &side, &early, &late, &red]);
        scheme
            .verifier(scheme.setup_verifier(&setup)?)?
            .batched_verify(
                &proof,
                &bind,
                st,
                BasisMode::Lagrange,
                SetupPolicy::Check(None),
            )?;
        let opening = elapsed(clock);
        let warm = elapsed(start);
        println!(
            "verify,{setup_s},{read_s},{io},{project},{},{},{},{},{opening},{warm}",
            times.tree, times.end, times.table, times.linear
        );
        return Ok(());
    }
    if action != "prove" {
        return Err("action".into());
    }
    let start = Instant::now();
    let backend = CpuBackend::<F, E>::new(setup.expanded.clone())?;
    let (witness, alpha) = p.witness()?;
    let side = alpha.wire();
    let prepared = elapsed(start);
    let mut polys = Vec::new();
    for v in &witness.early {
        polys.push(SignedBlockPoly::i16(v.clone(), c.e())?)
    }
    let e = backend.commit(
        scheme.schedules(),
        &backend.import_source(polys)?,
        GroupContext::explicit(&ep),
    )?;
    let early = coeff(&e.committed_group);
    let precommit = elapsed(start) - prepared;
    let mut ch = new_prover_channel(TAG);
    let clock = Instant::now();
    let (dir, r, goal) = directions(&mut ch, &p, &side, &early, &alpha, Some(&witness))?;
    let project = elapsed(clock);
    let ranges = ch.narg_string().len();
    let clock = Instant::now();
    let h = histogram(&p, &alpha, &witness, &dir, r);
    let hist = elapsed(clock);
    let clock = Instant::now();
    let signed = SignedBlockPoly::i16(bins(c, &h), c.late())?;
    let l = backend.commit(
        scheme.schedules(),
        &backend.import_source(vec![signed])?,
        GroupContext::explicit(&dp),
    )?;
    let late = coeff(&l.committed_group);
    let commit = elapsed(clock);
    let a = Lookup {
        dir: &dir,
        r,
        goal,
        late: &late,
        alpha: &alpha,
    };
    let (q, times) = reduce(&mut ch, &p, a, Some(State { witness, bins: h }))?;
    let clock = Instant::now();
    let red = ch.narg_string().to_vec();
    let claims = vec![
        PolynomialGroupClaims::new(q.x, q.values, e.committed_group)?,
        PolynomialGroupClaims::new(q.late.0, vec![q.late.1], l.committed_group)?,
    ];
    let opening = SelectedProverOpeningData::from_committed_claims::<Config>(
        OpeningClaims::from_groups(claims)?,
        vec![e.private_handle, l.private_handle],
        scheme.schedules(),
    )?;
    let bind = digest(&[TAG, &p.id, &side, &early, &late, &red]);
    let proof = scheme.batched_prove(&setup, opening, &backend, &bind, BasisMode::Lagrange)?;
    let open = elapsed(clock);
    let warm = elapsed(start);
    let io = Instant::now();
    fs::write("side", &side)?;
    write_frames("packet", &[&early, &late, &red, &proof])?;
    let bytes = fs::metadata("packet")?.len();
    let io = elapsed(io);
    println!(
        "prove,{setup_s},{read_s},{prepared},{precommit},{project},{hist},{commit},{},{},{},{},{open},{warm},{io},{},{},{},{},{},{},{},{bytes}",
        times.tree,
        times.end,
        times.table,
        times.linear,
        alpha.extra.len(),
        side.len(),
        early.len(),
        late.len(),
        ranges,
        red.len(),
        proof.len()
    );
    Ok(())
}
