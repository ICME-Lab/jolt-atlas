// Additional algebra test loaded into a disposable copy of Akita's own API tests.
// Uses the stock arithmetic and checks byte equality. No time measurements.
#[test]
fn sampled_weight_outer_identity() {
    use akita_config::{proof_optimized::fp64, TrustedScheduleCatalog};
    use akita_params::{ChunkedWitnessCfg, ScheduleLookupKey};
    type A = fp64::Field;
    let n = 20;
    let slots = 8;
    let len = 1usize << n;
    let chunk = len / slots;
    let catalog = TrustedScheduleCatalog::<fp64::Dense>::from_artifact_bytes(
        include_bytes!("../../../../../artifacts/schedules/fp64_dense.aks"),
        ChunkedWitnessCfg::default_non_chunked(),
    )
    .unwrap();
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(n));
    let profile = catalog.resolve_key(&key).unwrap().profiles().final_group;
    let blocks = profile.blocks.live_blocks;
    assert_eq!(blocks % slots, 0);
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
    let raw = |data: &[A]| {
        let poly = DensePoly::<A>::from_field_evals(n, data).unwrap();
        let sources: [&dyn CommitmentSource<A>; 1] = [&poly];
        executor
            .execute_uncompressed_stages(&plan, &sources, None)
            .unwrap()
            .into_parts()
            .1
    };
    let compress = |x: &[A]| {
        let src =
            RingVec::from_coeffs_with_ring_dim(x.to_vec(), profile.outer.matrix.ring_dimension())
                .unwrap();
        backend.compress_root_outer_image(profile, src).unwrap().0
    };
    let zero = A::from_u64(0);
    let all_zero = vec![zero; len];
    let origin = raw(&all_zero);
    let base = compress(origin.coeffs());
    let mut joined = origin.coeffs().to_vec();
    let mut wrong = base.rows().coeffs().to_vec();
    let selected = (0..len)
        .map(|i| A::from_u64(((i as u64 + 13).wrapping_mul(0x9e3779b97f4a7c15)) >> 32))
        .collect::<Vec<_>>();
    for s in 0..slots {
        let mut isolated = all_zero.clone();
        let span = s * chunk..(s + 1) * chunk;
        isolated[span.clone()].copy_from_slice(&selected[span]);
        let image = raw(&isolated);
        let partial = compress(image.coeffs());
        for i in 0..joined.len() {
            joined[i] += image.coeffs()[i] - origin.coeffs()[i];
        }
        for i in 0..wrong.len() {
            wrong[i] += partial.rows().coeffs()[i] - base.rows().coeffs()[i];
        }
    }
    assert_eq!(joined.as_slice(), raw(&selected).coeffs());
    let payload = compress(&joined);
    let poly = DensePoly::<A>::from_field_evals(n, &selected).unwrap();
    let sources: [&dyn CommitmentSource<A>; 1] = [&poly];
    let (ordinary, _) = executor.execute_full(&plan, &sources).unwrap().into_parts();
    let expected = CommittedGroup::new(profile, Commitment::new(ordinary)).unwrap();
    assert_eq!(payload, expected);
    assert_ne!(wrong.as_slice(), expected.rows().coeffs());
    let mut misplaced = selected.clone();
    misplaced.rotate_left(chunk);
    assert_ne!(joined.as_slice(), raw(&misplaced).coeffs());
    joined[0] += A::from_u64(1);
    assert_ne!(compress(&joined), expected);
    println!("Checked fp64_dense n={n}, {slots} slots, {blocks} blocks, {} slices, {} raw bytes, {} compressed bytes. Raw sum and full commitment agree. Rejected compressed sum, wrong slot and altered image.",profile.outer_slice_count.get(),joined.len()*8,wrong.len()*8);
}
