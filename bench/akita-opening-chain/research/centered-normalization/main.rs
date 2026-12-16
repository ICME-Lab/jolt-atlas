include!("shared.inc");
include!("ops.inc");
include!("data.rs");
include!("sign.rs");
include!("coeff.rs");
include!("sum.rs");
include!("gram.rs");
#[cfg(test)]
mod tests;

fn prelude(ch: &mut impl ProofChannel, p: &Input, side: &[u8], commit: &[u8]) -> Result<Vec<u8>> {
    public_bytes(
        ch,
        site(0, 0),
        &digest(&[TAG, &p.id, &[p.c.direct as u8], side, commit]),
    )?;
    if p.c.direct {
        Ok(vec![])
    } else {
        supports(ch, p.c)
    }
}
fn binding(p: &Input, side: &[u8], commit: &[u8], z: &[u8], red: &[u8]) -> [u8; 32] {
    digest(&[TAG, &p.id, &[p.c.direct as u8], side, commit, z, red])
}
fn reduce(
    ch: &mut impl ProofChannel,
    p: &Input,
    a: &Side,
    bits: &[u8],
    reply: &[u8],
    fast: bool,
    mut w: Option<&mut Witness>,
) -> Result<(Opening, [f64; 4])> {
    let c = p.c;
    let z = parse_answers(c, reply)?;
    public_bytes(ch, site(2, 0), reply)?;
    let start = Instant::now();
    let main = membership(
        ch,
        10,
        16 + c.bits() + c.labels().ilog2() as usize,
        &a.counts,
        w.as_ref().map(|v| v.words.as_slice()),
    )?;
    let high = if c.direct {
        Some(membership(
            ch,
            60,
            c.bits() + 10 + c.hp.ilog2() as usize,
            &a.high,
            w.as_ref().map(|v| v.extra.as_slice()),
        )?)
    } else {
        None
    };
    if let Some(prover) = &mut w {
        prover.words = vec![];
        prover.extra = vec![];
    }
    let tree = elapsed(start);
    let start = Instant::now();
    let mu = ext_challenge::<E, _>(ch, site(110, 0))?;
    let eta = ext_challenges::<E, _>(ch, site(111, 0), c.t * S)?;
    let (d, goal) = Direction::separate(p, a, main, high, mu, &eta)?;
    let (out, join) = joint(
        ch,
        p,
        a,
        w.as_deref(),
        &d,
        goal,
        eta,
        Mask { fast, bits, z: &z },
    )?;
    let time = elapsed(start) - join;
    let start = Instant::now();
    let open = rebase(ch, p, w.as_deref(), &d, out)?;
    Ok((open, [tree, time, join, elapsed(start)]))
}
fn main() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() < 7 || std::env::var_os("AKITA_QA").is_some() {
        return Err("action data mode n hp catalog [pin receipt]".into());
    }
    let action = args[1].as_str();
    let base = &args[2];
    let c = Shape::new(args[4].parse()?, args[5].parse()?, &args[3])?;
    let file = &args[6];
    let vars = c.bits() + 10;
    if action == "plan" {
        catalog::<Config>(vec![], file, vars, c.width())?;
        println!("{}", content_hash(&fs::read(file)?));
        return Ok(());
    }
    let start = Instant::now();
    let cat = fs::read(file)?;
    if &content_hash(&cat) != args.get(7).ok_or("pin absent")? {
        return Err("schedule pin".into());
    }
    let scheme = AkitaCommitmentScheme::<Config>::new(TrustedScheduleCatalog::from_artifact_bytes(
        &cat, CHUNKS,
    )?);
    let row = scheme.schedules().rows().next().ok_or("catalog row")?;
    let dp = row.profiles().final_group;
    if !row.profiles().precommitteds.is_empty()
        || dp.group.num_vars() != vars
        || dp.group.num_polynomials() != c.width()
    {
        return Err("catalog shape".into());
    }
    let setup = scheme.setup_prover(vars, c.width())?;
    let setup_s = elapsed(start);
    let start = Instant::now();
    let p = Input::new(c, base, &cat)?;
    let read_s = elapsed(start);
    if action == "verify" {
        let clock = Instant::now();
        let [commit, side, z, red, proof] = read_frames("packet")?;
        let io = elapsed(clock);
        let start = Instant::now();
        if &p.receipt(&commit) != args.get(8).ok_or("receipt absent")? {
            return Err("changed statement".into());
        }
        let parsed = parse(dp, &commit)?;
        let a = Side::new(c, &side)?;
        let prepared = elapsed(start);
        let mut ch = new_verifier_channel(TAG, &red);
        let t = Instant::now();
        let bits = prelude(&mut ch, &p, &side, &commit)?;
        let support = elapsed(t);
        let (out, [tree, eval, join, scatter]) = reduce(&mut ch, &p, &a, &bits, &z, false, None)?;
        ch.check_eof()?;
        let t = Instant::now();
        let claim = PolynomialGroupClaims::new(out.point, out.values, &parsed)?;
        let st =
            GroupBatchStatement::new(row.selection(), OpeningClaims::from_groups(vec![claim])?)?;
        let bind = binding(&p, &side, &commit, &z, &red);
        scheme
            .verifier(scheme.setup_verifier(&setup)?)?
            .batched_verify(
                &proof,
                &bind,
                st,
                BasisMode::Lagrange,
                SetupPolicy::Check(None),
            )?;
        let opening = elapsed(t);
        let warm = elapsed(start);
        println!("verify,{setup_s},{read_s},{io},{prepared},0,{support},{tree},{eval},{join},{scatter},{opening},{warm}");
        return Ok(());
    }
    let backend = CpuBackend::<F, E>::new(setup.expanded.clone())?;
    let load = Instant::now();
    let mut witness;
    let mut side;
    let polys;
    let io;
    let start;
    if action == "register" {
        let n = K * c.t * 2;
        let data = bytes(&format!("{base}/{}.ref", c.arithmetic()), n * c.width())?;
        let mut v = Vec::new();
        for a in data.chunks_exact(n) {
            v.push(SignedBlockPoly::i16(
                a.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&x| i16::from_le_bytes(x))
                    .collect(),
                vars,
            )?);
        }
        let group = backend.commit(
            scheme.schedules(),
            &backend.import_source(v)?,
            GroupContext::explicit(&dp),
        )?;
        println!("{}", p.receipt(&coeff(&group.committed_group)));
        return Ok(());
    }
    if !matches!(
        action,
        "prove"
            | "gram"
            | "overflow"
            | "false_energy"
            | "false_reply"
            | "false_gain"
            | "false_high"
    ) {
        return Err("action".into());
    }
    let x = bytes(&format!("{base}/x"), c.four_bytes())?;
    io = elapsed(load);
    start = Instant::now();
    let source = if action == "false_gain" {
        Some(Input::new(c, &format!("{base}/true"), &cat)?)
    } else {
        None
    };
    (witness, side) = Witness::build(source.as_ref().unwrap_or(&p), &x)?;
    drop(x);
    if action == "false_energy" {
        side[0] ^= 1
    }
    if action == "false_high" {
        if !c.direct {
            return Err("direct only".into());
        }
        let v = &mut witness.extra[0][0];
        let k = side.len() - 1024;
        for (u, d) in [(*v, -1i32), (*v ^ 1, 1)] {
            let b = k + 4 * u as usize;
            let count = i32::from_le_bytes(side[b..b + 4].try_into()?);
            side[b..b + 4].copy_from_slice(&(count + d).to_le_bytes());
        }
        *v ^= 1;
    }
    let a = Side::new(c, &side)?;
    let prepared = elapsed(start);
    let t = Instant::now();
    polys = witness
        .cols
        .iter()
        .map(|v| SignedBlockPoly::i16(v.clone(), vars))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let group = backend.commit(
        scheme.schedules(),
        &backend.import_source(polys)?,
        GroupContext::explicit(&dp),
    )?;
    let commit = coeff(&group.committed_group);
    let commitment = elapsed(t);
    if &p.receipt(&commit) != args.get(8).ok_or("receipt absent")? {
        return Err("reference mismatch".into());
    }
    let mut ch = new_prover_channel(TAG);
    let t = Instant::now();
    let bits = prelude(&mut ch, &p, &side, &commit)?;
    let (mut z, peak) = if c.direct {
        (vec![], 0)
    } else {
        answers(&p, &witness, &bits, a.parity)?
    };
    if matches!(action, "false_reply" | "overflow") && c.direct {
        return Err("centered only".into());
    }
    if peak > CAP || action == "overflow" {
        eprintln!("overflow,{peak},{},{}", elapsed(start), bits.len());
        std::process::exit(74);
    }
    if action == "false_reply" {
        z[0] ^= 1
    }
    let support = elapsed(t);
    let (out, [tree, eval, join, scatter]) = reduce(
        &mut ch,
        &p,
        &a,
        &bits,
        &z,
        action == "gram",
        Some(&mut witness),
    )?;
    let t = Instant::now();
    let red = ch.narg_string().to_vec();
    let claim = PolynomialGroupClaims::new(out.point, out.values, group.committed_group)?;
    let opening = SelectedProverOpeningData::from_committed_claims::<Config>(
        OpeningClaims::from_groups(vec![claim])?,
        vec![group.private_handle],
        scheme.schedules(),
    )?;
    let bind = binding(&p, &side, &commit, &z, &red);
    let proof = scheme.batched_prove(&setup, opening, &backend, &bind, BasisMode::Lagrange)?;
    let opening = elapsed(t);
    let warm = elapsed(start);
    let write = Instant::now();
    write_frames("packet", &[&commit, &side, &z, &red, &proof])?;
    let io = io + elapsed(write);
    println!("{action},{setup_s},{read_s},{io},{prepared},{commitment},{support},{tree},{eval},{join},{scatter},{opening},{warm},{peak},{},{},{},{},{},{},{}",
        a.indices.len(),bits.len(),side.len(),z.len(),commit.len(),red.len(),proof.len());
    Ok(())
}
