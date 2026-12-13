// Untimed public-model preprocessing oracle. Include from Akita's CPU API tests.
// Equal-size outer slices reuse A and B at identical relative offsets. Commit
// one slice as a prefix at a time, then concatenate and compress exactly once.
#[test]
fn sampled_model_authority() {
    use akita_config::{proof_optimized::fp64, TrustedScheduleCatalog};
    use akita_params::{ChunkedWitnessCfg, ScheduleLookupKey};
    use std::{env, fs, path::PathBuf};
    type A = fp64::Field;
    let dir = PathBuf::from(env::var_os("SAMPLED_MODEL").unwrap());
    let cycles: Vec<_> = fs::read(dir.join("cycles"))
        .unwrap()
        .chunks_exact(8)
        .map(|p| u64::from_le_bytes(p.try_into().unwrap()))
        .collect();
    let catalog = TrustedScheduleCatalog::<fp64::Dense>::from_artifact_bytes(
        include_bytes!("../../../../../artifacts/schedules/fp64_dense.aks"),
        ChunkedWitnessCfg::default_non_chunked(),
    )
    .unwrap();
    let cases = env::var("SAMPLED_N").unwrap_or_else(|_| "29 28 30".to_owned());
    for n in cases
        .split_whitespace()
        .map(|s| s.parse::<usize>().unwrap())
    {
        let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(n));
        let profile = catalog.resolve_key(&key).unwrap().profiles().final_group;
        let slots = 1usize << (n - 22);
        let slices = if n == 30 { 4 } else { 8 };
        assert_eq!(profile.blocks.live_blocks % slots, 0);
        let plan = CommitmentExecutionPlan::for_root(&profile).unwrap();
        let setup = AkitaProverSetup::<A>::generate_with_capacity(
            n,
            1,
            SetupMatrixCapacity {
                num_field_elements: plan.max_setup_field_elements().unwrap(),
            },
        )
        .unwrap();
        let backend = CpuBackend::<A, A>::new(setup.expanded.clone()).unwrap();
        let executor = CommitmentExecutor::cpu(
            &backend,
            backend.prepared().unwrap(),
            setup.expanded.as_ref(),
            Vec::new(),
            PortableStatePolicy,
        )
        .unwrap();
        let mut jobs = vec![(1, dir.join(format!("c{n}b1")))];
        if env::var_os("SAMPLED_SINGLE").is_none() {
            jobs.push((24, dir.join(format!("c{n}b24"))));
        }
        if n == 29 && dir.join("public/c29b1").is_dir() {
            jobs.push((1, dir.join("public/c29b1")));
        }
        for (batch, case) in jobs {
            let ids: Vec<_> = fs::read(case.join("indices"))
                .unwrap()
                .chunks_exact(4)
                .map(|p| u32::from_le_bytes(p.try_into().unwrap()) as usize)
                .collect();
            assert_eq!(ids.len(), slots);
            let packed = case.join("columns").is_file();
            let cols: Vec<_> = if packed {
                fs::read(case.join("columns"))
                    .unwrap()
                    .chunks_exact(4)
                    .map(|p| u32::from_le_bytes(p.try_into().unwrap()) as usize)
                    .collect()
            } else {
                Vec::new()
            };
            let mut slot = 0;
            let mut outer = Vec::new();
            for chosen in ids.chunks_exact(slots / slices) {
                let mut data = vec![
                    A::from_u64(0);
                    1usize << n.saturating_sub(slices.trailing_zeros() as usize)
                ];
                for (dest, &j) in data.chunks_exact_mut(1 << 22).zip(chosen) {
                    let pair = packed && slot < 71;
                    let col = if !packed {
                        j
                    } else if pair {
                        0
                    } else {
                        cols[slot + 71]
                    };
                    let cycle = &cycles[col / (1 << 18) * (1 << 18)..];
                    for (i, word) in dest.chunks_exact_mut(2).take(1_532_920).enumerate() {
                        if pair {
                            for h in 0..2 {
                                let val = cycles[(cols[slot * 2 + h] + i) % 262_144] as i128;
                                let signed = if val > 2_139_062_143 {
                                    val - 0xffff_ffff_0000_0001i128
                                } else {
                                    val
                                };
                                word[h] = A::from_u64(
                                    u32::try_from(signed + 2_155_905_152).unwrap() as u64,
                                );
                            }
                            continue;
                        }
                        let x = cycle[(col + i) % 262_144];
                        word[0] = A::from_u64(x & 0xffff_ffff);
                        word[1] = A::from_u64(x >> 32);
                    }
                    if case.join("planar").exists() {
                        let pair = dest.to_vec();
                        for j in 0..(1 << 21) {
                            dest[j] = pair[2 * j];
                            dest[j + (1 << 21)] = pair[2 * j + 1];
                        }
                    }
                    slot += 1;
                }
                let poly = DensePoly::<A>::from_field_prefix(n, data).unwrap();
                let sources: [&dyn CommitmentSource<A>; 1] = [&poly];
                let raw = executor
                    .execute_uncompressed_stages(&plan, &sources, None)
                    .unwrap()
                    .into_parts()
                    .1;
                assert_eq!(raw.coeffs().len(), 1024);
                outer.extend_from_slice(&raw.coeffs()[..1024 / slices]);
            }
            let serialize = |x: &[A]| {
                x.iter()
                    .flat_map(|v| v.to_canonical_u64().to_le_bytes())
                    .collect::<Vec<_>>()
            };
            fs::write(case.join("trusted-outer"), serialize(&outer)).unwrap();
            let image =
                RingVec::from_coeffs_with_ring_dim(outer, profile.outer.matrix.ring_dimension())
                    .unwrap();
            let group = backend.compress_root_outer_image(profile, image).unwrap().0;
            let payload = group.rows().coeffs();
            let mut bytes = (payload.len() as u64).to_le_bytes().to_vec();
            bytes.extend(serialize(payload));
            fs::write(case.join("trusted"), bytes).unwrap();
            println!(
                "model-root n={n} batch={batch} slices={slices} coefficients={}",
                payload.len()
            );
        }
    }
}
