include!("shared.inc");
include!("ops.inc");
include!("data.rs");
include!("layout.rs");
include!("sum.rs");
include!("terms.rs");
include!("joint.rs");
#[cfg(test)]
mod tests;
fn pin(parts: &[&[u8]]) -> String {
    digest(parts).iter().map(|b| format!("{b:02x}")).collect()
}
fn main() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() < 2 || std::env::var_os("AKITA_QA").is_some() {
        return Err("arguments".into());
    }
    let op = &args[1];
    if op == "plan" {
        catalog::<Config>(vec![], "catalog", 20, M)?;
        println!("{}", content_hash(&fs::read("catalog")?));
        return Ok(());
    }
    let start = Instant::now();
    let cat = fs::read("catalog")?;
    ensure(args.get(2) == Some(&content_hash(&cat)), "catalog pin")?;
    let scheme = AkitaCommitmentScheme::<Config>::new(TrustedScheduleCatalog::from_artifact_bytes(
        &cat, CHUNKS,
    )?);
    let row = scheme.schedules().rows().next().ok_or("profile")?;
    let dp = row.profiles().final_group;
    ensure(
        row.profiles().precommitteds.is_empty()
            && dp.group.num_vars() == 20
            && dp.group.num_polynomials() == M,
        "catalog",
    )?;
    let setup = scheme.setup_prover(20, M)?;
    let setup_s = elapsed(start);
    let meta = fs::read("public/model")?;
    if op == "register" {
        let timer = Instant::now();
        let a = weights(&meta)?;
        let backend = CpuBackend::<F, E>::new(setup.expanded.clone())?;
        let cols = a
            .chunks_exact(K * K)
            .map(|v| SignedBlockPoly::i16(v.to_vec(), 20))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let import = backend.import_source(cols)?;
        let read_s = elapsed(timer);
        let timer = Instant::now();
        let group = backend.commit(scheme.schedules(), &import, GroupContext::explicit(&dp))?;
        let commit = coeff(&group.committed_group);
        println!(
            "{},{setup_s},{read_s},{},{}",
            pin(&[TAG, &cat, &meta, &commit]),
            elapsed(timer),
            commit.len()
        );
        return Ok(());
    }
    ensure(
        args.len() == 6
            && matches!(
                op.as_str(),
                "verify" | "prove" | "bad_word" | "bad_score" | "bad_extra"
            ),
        "action",
    )?;
    let mode = args[4].parse::<u8>()?;
    let item = args[5].parse::<u32>()?;
    let input = fs::read(format!("public/{item}"))?;
    ensure(input.starts_with(&item.to_le_bytes()), "request ID")?;
    let tag = digest(&[TAG, &cat, &meta, &input, &[mode]]);
    let author = op != "verify";
    let mut io = 0.;
    let mut model_s = 0.;
    let mut source = None;
    let expected;
    let mut prefix = vec![];
    let mut layout_bytes = vec![];
    let mut tail = vec![];
    let mut counts = vec![];
    let mut red = vec![];
    let mut proof = vec![];
    let mut proposed = vec![];
    if author {
        let timer = Instant::now();
        let w = weights(&meta)?;
        let f: Vec<f32> = w.par_iter().map(|&x| f32::from(x)).collect();
        let backend = CpuBackend::<F, E>::new(setup.expanded.clone())?;
        let cols = w
            .chunks_exact(K * K)
            .map(|v| SignedBlockPoly::i16(v.to_vec(), 20))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let group = backend.commit(
            scheme.schedules(),
            &backend.import_source(cols)?,
            GroupContext::explicit(&dp),
        )?;
        expected = coeff(&group.committed_group);
        source = Some((backend, group, w, f));
        model_s = elapsed(timer);
        proposed = fs::read(format!("private/{item}"))?;
    } else {
        let timer = Instant::now();
        [expected, prefix, layout_bytes, tail, counts, red, proof] = read_frames("packet")?;
        io = elapsed(timer);
    }
    let start = Instant::now();
    ensure(
        pin(&[TAG, &cat, &meta, &expected]) == args[3],
        "registered model",
    )?;
    let parsed = parse(dp, &expected)?;
    let w = source.as_ref().map(|x| x.2.as_slice());
    let mut p = Data::read(&meta, &input, mode)?;
    if author {
        let mut proposal = Data::read(&meta, &input, mode)?;
        prefix = proposal.prefix(&proposed, w)?.0;
        if op == "bad_score" {
            prefix[9] ^= 1;
        }
    }
    let (_, mut edges) = p.prefix(&prefix, None)?;
    let query_s = elapsed(start);
    let timer = Instant::now();
    let r = if let Some((_, _, _, f)) = &source {
        Some(project(&p, f)?)
    } else {
        None
    };
    let project_s = elapsed(timer);
    let timer = Instant::now();
    let mut pairs = None;
    if let Some(r) = r.as_deref() {
        let (data, mut words) = encode(&p, r);
        layout_bytes = data;
        if op == "bad_word" {
            words[0] ^= 1;
        }
        let (v, h) = padded(words);
        counts = h;
        pairs = Some(v);
    }
    let m = Map::read(&p, layout_bytes.clone())?;
    if author {
        let mut v = vec![];
        tail = p.extras(&m.neg, w, &[], &mut v)?;
        if op == "bad_extra" {
            ensure(!tail.is_empty(), "missing extra")?;
            tail[0] ^= 1;
        }
    }
    p.extras(&m.neg, None, &tail, &mut edges)?;
    let n = if plain(mode) {
        dsize(p.n)
    } else {
        m.nodes.len()
    };
    let anchor = digest(&[&tag, &expected, &prefix, &layout_bytes, &tail, &counts]);
    let pack_s = elapsed(timer);
    let mut times = [0.; 5];
    let (point, values) = if author {
        let mut ch = new_prover_channel(TAG);
        let out = run(
            &mut ch,
            &p,
            &m,
            &edges,
            w,
            r.as_deref(),
            &anchor,
            &counts,
            pairs.as_deref(),
            n,
            &mut times,
        )?;
        red = ch.narg_string().to_vec();
        out
    } else {
        let mut ch = new_verifier_channel(TAG, &red);
        let out = run(
            &mut ch, &p, &m, &edges, None, None, &anchor, &counts, None, n, &mut times,
        )?;
        ch.check_eof()?;
        out
    };
    drop(pairs);
    drop(r);
    let timer = Instant::now();
    let binding = digest(&[TAG, &anchor, &red]);
    if let Some((backend, group, _, _)) = source {
        let claim = PolynomialGroupClaims::new(point, values, group.committed_group)?;
        let opening = SelectedProverOpeningData::from_committed_claims::<Config>(
            OpeningClaims::from_groups(vec![claim])?,
            vec![group.private_handle],
            scheme.schedules(),
        )?;
        proof = scheme.batched_prove(&setup, opening, &backend, &binding, BasisMode::Lagrange)?;
    } else {
        let claim = PolynomialGroupClaims::new(point, values, &parsed)?;
        let statement =
            GroupBatchStatement::new(row.selection(), OpeningClaims::from_groups(vec![claim])?)?;
        scheme
            .verifier(scheme.setup_verifier(&setup)?)?
            .batched_verify(
                &proof,
                &binding,
                statement,
                BasisMode::Lagrange,
                SetupPolicy::Check(None),
            )?;
    }
    let open_s = elapsed(timer);
    let warm = elapsed(start);
    if author {
        let timer = Instant::now();
        write_frames(
            "packet",
            &[
                &expected,
                &prefix,
                &layout_bytes,
                &tail,
                &counts,
                &red,
                &proof,
            ],
        )?;
        io += elapsed(timer);
    }
    let [tree, edge, coef, dense, rows] = times;
    let (groups, edits, neg, original) = (m.nodes.len(), m.edits.len(), m.neg.len(), edges.len());
    let words: usize = layout(n).iter().sum();
    println!("{op},{setup_s},{model_s},{io},{query_s},{project_s},{pack_s},{tree},{edge},{coef},{dense},{rows},{open_s},{warm},{n},{words},{groups},{edits},{neg},{original}");
    Ok(())
}
fn run(
    ch: &mut impl ProofChannel,
    p: &Data,
    m: &Map,
    edges: &[Edge],
    w: Option<&[i16]>,
    r: Option<&[i32]>,
    anchor: &[u8],
    counts: &[u8],
    pairs: Option<&[[u16; 2]]>,
    n: usize,
    times: &mut [f64; 5],
) -> Result<(Vec<E>, Vec<E>)> {
    let timer = Instant::now();
    public_bytes(ch, site(0, 0), anchor)?;
    let chunks = membership(ch, n, counts, pairs)?;
    times[0] = elapsed(timer);
    let (point, values, t) = together(ch, p, m, &chunks, edges, w, r)?;
    times[1..].copy_from_slice(&t);
    Ok((point, values))
}
