// I0468. Read the actual signed root and compute a conservative
// coefficient lift price using the entire balanced interval.
fn main() -> Result<()> {
    type C = Signed<16>;
    println!("case,group,n,width,ambient,carrier,positions,blocks,rows,pm1,pm2,digits,source_log,fold_digits,fold_log,chunks,alpha_l1,alpha_max,recompose,diameter,z_bound");
    for dir in std::env::args().skip(1) {
        let blob = fs::read(format!("{dir}/pair.akita"))?;
        let catalog = ValidatedScheduleCatalog::from_artifact_bytes(
            &blob,
            C::schedule_family_name(),
            &policy_of::<C>(CHUNKS),
            C::ring_challenge_config,
        )?;
        let mut rows = catalog.rows();
        let root = &rows.next().unwrap().schedule().root;
        assert!(rows.next().is_none());
        let chunks = root.params.witness_chunk.num_chunks;
        assert_eq!(chunks, 1);
        for (i, g) in root.params.groups().iter().enumerate() {
            let n = g.profile.group.num_vars();
            let width = g.profile.group.num_polynomials();
            let d = g.profile.inner.matrix.ring_dimension();
            let (pos, blocks) = (g.num_positions_per_block(), g.num_live_blocks());
            let carrier = match g.opening_method() {
                akita_params::OpeningMethod::EvaluationTrace => d,
                akita_params::OpeningMethod::SubringCoefficientPacking {
                    challenge_subring_dimension,
                } => challenge_subring_dimension,
            };
            assert_eq!(d * pos * blocks, 1 << n);
            let f = g.fold_challenge_config();
            let (b, h) = (g.log_basis_inner(), g.num_digits_inner());
            let (u, t) = (g.log_basis_open(), g.num_digits_fold());
            let factor = (0..h).map(|k| 1u128 << (k * b as usize)).sum::<u128>();
            let span = ((1u128 << (t * u as usize)) - 1) * chunks as u128;
            let tag = std::path::Path::new(&dir)
                .file_name()
                .unwrap()
                .to_str()
                .unwrap();
            println!("{tag},{i},{n},{width},{d},{carrier},{pos},{blocks},{},{},{},{h},{b},{t},{u},{chunks},{},{},{factor},{span},{}",
                g.a_rows_len(),f.count_pm1,f.count_pm2,2*f.l1_norm(),2*f.infinity_norm(),span*factor);
        }
    }
    Ok(())
}
