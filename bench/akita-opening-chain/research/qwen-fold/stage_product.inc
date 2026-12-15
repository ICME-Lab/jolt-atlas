fn block_scores() -> bool {
    matches!(std::env::var("AKITA_QA").as_deref(), Ok("scores" | "scoresall"))
}

// I0192. The seven extra input stages are zero before subtraction.
// The count commitment still covers exactly 57 real stages.
fn one_stage_product() -> bool {
    matches!(
        std::env::var("AKITA_QA").as_deref(),
        Ok("stage" | "scores" | "stageall" | "scoresall")
    )
}

fn stage_weights(x: &[E], real: usize) -> Vec<E> {
    let mut weights = sc::equality(x);
    weights.truncate(real);
    weights
}

fn octet_tree(words: &[u16], z: E) -> (Vec<Vec<E>>, E) {
    let zz = z * z;
    let cells = words
        .par_chunks_exact(8)
        .with_min_len(1024)
        .map(|p| {
            let q = |k: usize| shifted_pair(&p[k..], z, zz) * shifted_pair(&p[k + 2..], z, zz);
            q(0) * q(4)
        })
        .collect();
    let (mut levels, root) = tree(cells);
    levels.insert(0, Vec::new());
    levels.insert(0, Vec::new());
    (levels, root)
}

fn stage_tree(
    ch: &mut impl ProofChannel,
    n: usize,
    z: E,
    words: Option<&[u16]>,
    keep: bool,
) -> Result<(Vec<E>, E, E)> {
    if n < 6 || z == E::zero() {
        return Err("residual stage padding".into());
    }
    let (x, c, root, _) = forest_mode(ch, 100, n, &[z], words, true, false, if keep { 2 } else { 3 })?;
    let dummy = ((64 - STAGES) as u64) << (n - 6);
    let q = power(z, dummy).inverse().ok_or("zero padding product")?;
    Ok((x, c, root[0] * q))
}

#[test]
fn padded_stage_product() -> Result<()> {
    let tag = b"test/57-stage-products";
    let z = E::new(scalar(731), scalar(19));
    for n in [8, 11, 14] {
        let count = STAGES << (n - 6);
        let mut words = vec![0; 1 << n];
        for (i, w) in words[..count].iter_mut().enumerate() {
            *w = (9001 * i + 14) as u16;
        }
        let vals = words[..count]
            .iter()
            .map(|&w| el(i64::from(w)))
            .collect::<Vec<_>>();
        let exact = vals.iter().fold(E::one(), |acc, &v| acc * (z - v));
        let mut original = new_prover_channel(tag);
        product_tree(&mut original, 100, n, z, Some(&words), true)?;
        for keep in [true, false] {
            let mut ch = new_prover_channel(tag);
            let (x, leaf, root) = stage_tree(&mut ch, n, z, Some(&words), keep)?;
            assert_eq!(root, exact);
            let weights = sc::equality(&x[n - 6..]);
            assert_eq!(stage_weights(&x[n - 6..], STAGES), weights[..STAGES]);
            let w = sc::equality(&x);
            assert_eq!(z - leaf, dot(&w[..count], &vals));
            assert_eq!(original.narg_string(), ch.narg_string());
            assert_eq!(ch.narg_string().len(), 16 * (n * n + 2));
            let mut r = new_verifier_channel(tag, ch.narg_string());
            assert_eq!((x, leaf, root), stage_tree(&mut r, n, z, None, !keep)?);
            r.check_eof()?;
        }
        // Preserve the full multiset but move one genuine nonzero
        // word to the first omitted stage. Generate new messages.
        words.swap(0, count);
        let mut ch = new_prover_channel(tag);
        let (x, leaf, root) = stage_tree(&mut ch, n, z, Some(&words), false)?;
        assert_eq!(root, exact);
        let w = sc::equality(&x);
        assert_ne!(z - leaf, dot(&w[..count], &vals));
        assert!(stage_tree(&mut ch, n, E::zero(), Some(&words), true).is_err());
    }
    Ok(())
}
