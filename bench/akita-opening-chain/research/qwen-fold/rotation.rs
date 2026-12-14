//! Standalone PCS check for the fixed rows of I0110. No claim about
//! integer inference is made by accepting the three openings alone.
use super::*;

const TAG: &[u8] = b"atlas/research/qwen3/qk-rotation/three-only/v1";

fn read_point(ch: &mut impl ProofChannel, domain: &[u8]) -> Result<Vec<E>> {
    public_bytes(ch, site(0, 0), domain)?;
    Ok(ext_challenges(ch, site(0, 1), VARS)?)
}

// Direct Lagrange evaluation in 4K blocks. No full extension-field copy.
fn evaluate(digits: &Slab, point: &[E]) -> E {
    let low = sc::equality(&point[..12]);
    let high = sc::equality(&point[12..]);
    let mut chunk = [0i8; 4096];
    let vals: [E; 8] = std::array::from_fn(|i| ext(scalar(i as i64 - 4)));
    let mut result = E::zero();
    for (i, h) in high.iter().enumerate() {
        digits.decode_i8(4096 * i, &mut chunk);
        let sum = low
            .iter()
            .zip(chunk)
            .fold(E::zero(), |acc, (a, b)| acc + *a * vals[(b + 4) as usize]);
        result += sum * *h;
    }
    result
}

#[test]
#[ignore = "requires both packed sources from rotation.py"]
fn three_openings() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var("AKITA_ROTATION_DIR")?);
    let early = dir.join("early.akita");
    let batch = dir.join("three.akita");
    let first = catalog::<Cfg>(vec![], early.to_str().unwrap(), VARS)?;
    let prev = PrecommittedProducer::try_new(first, Cfg::committed_source_contract()?)?;
    catalog::<Cfg>(vec![prev; 2], batch.to_str().unwrap(), VARS)?;
    let bytes = fs::read(batch)?;
    let base = TrustedScheduleCatalog::<Cfg>::from_artifact_bytes(&fs::read(early)?, CHUNKS)?;
    let scheme = AkitaCommitmentScheme::<Cfg>::new(TrustedScheduleCatalog::<Cfg>::from_artifact_bytes(
        &bytes, CHUNKS,
    )?);
    let row = scheme.schedules().rows().next().ok_or("schedule")?;
    let profiles = row.profiles();
    let profile = |i: usize| {
        if i < 2 {
            profiles.precommitteds[i]
        } else {
            profiles.final_group
        }
    };
    let setup = scheme.setup_prover(VARS, 3)?;
    let verifier = scheme.verifier(scheme.setup_verifier(&setup)?)?;
    for name in ["jp", "en"] {
        let (bits, values, proof) = {
            let backend = CpuBackend::<F, E>::new(setup.expanded.clone())?;
            let mut file = fs::File::open(dir.join(format!("{name}.packed")))?;
            let mut digits = vec![];
            let mut bits = vec![];
            let mut groups = vec![];
            let mut handles = vec![];
            for i in 0..3 {
                let slab = Slab::load(&mut file, true)?;
                let source =
                    backend.import_source(vec![SignedBlockPoly::decoded_i8(slab.clone(), 1 << VARS, VARS)?])?;
                let com = backend.commit(
                    if i < 2 { &base } else { scheme.schedules() },
                    &source,
                    GroupContext::explicit(&profile(i)),
                )?;
                digits.push(slab);
                bits.push(coeff(&com.committed_group));
                groups.push(com.committed_group);
                handles.push(com.private_handle);
            }
            assert_eq!(file.read(&mut [0])?, 0);
            let domain = digest(&[TAG, name.as_bytes(), &bytes, &bits.concat()]);
            let point = read_point(&mut new_prover_channel(TAG), &domain)?;
            let values: Vec<_> = digits.iter().map(|slab| evaluate(slab, &point)).collect();
            let claims = groups
                .into_iter()
                .zip(&values)
                .map(|(g, y)| PolynomialGroupClaims::new(point.clone(), vec![*y], g))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let opening = SelectedProverOpeningData::from_committed_claims::<Cfg>(
                OpeningClaims::from_groups(claims)?,
                handles,
                scheme.schedules(),
            )?;
            let proof = scheme.batched_prove(&setup, opening, &backend, &domain, BasisMode::Lagrange)?;
            (bits, values, proof)
        };
        // All private handles and source tables have now been dropped.
        let verify = |bits: &[Vec<u8>], values: &[E], proof: &[u8], change_point: bool| -> Result<()> {
            let domain = digest(&[TAG, name.as_bytes(), &bytes, &bits.concat()]);
            let mut ch = new_verifier_channel(TAG, &[]);
            let mut point = read_point(&mut ch, &domain)?;
            ch.check_eof()?;
            if change_point {
                point[0] += E::one();
            }
            let groups = (0..3)
                .map(|i| parse(profile(i), &bits[i]))
                .collect::<Result<Vec<_>>>()?;
            let claims = groups
                .iter()
                .zip(values)
                .map(|(g, y)| PolynomialGroupClaims::new(point.clone(), vec![*y], g))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let st = GroupBatchStatement::new(row.selection(), OpeningClaims::from_groups(claims)?)?;
            verifier.batched_verify(proof, &domain, st, BasisMode::Lagrange, SetupPolicy::Check(None))?;
            Ok(())
        };
        verify(&bits, &values, &proof, false)?;
        for i in 0..3 {
            let mut wrong = values.clone();
            wrong[i] += E::one();
            assert!(verify(&bits, &wrong, &proof, false).is_err());
        }
        assert!(verify(&bits, &values, &proof, true).is_err());
        assert!(verify(&bits, &values, &proof[..proof.len() - 1], false).is_err());
        let mut other = bits.clone();
        other.swap(0, 1);
        assert!(verify(&other, &values, &proof, false).is_err());
        let hash = Sha3_256::digest(&proof);
        let hex: String = hash.iter().map(|x| format!("{x:02x}")).collect();
        println!("rotation {name} groups 3 vars {VARS} table_bytes {} commitments {} opening {} verified rejected 6 sha3_256 {hex}",
            3 * (3 << (VARS-3)),bits.concat().len(),proof.len());
    }
    Ok(())
}
