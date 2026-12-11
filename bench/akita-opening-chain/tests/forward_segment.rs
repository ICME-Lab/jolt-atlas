use akita_config::{
    policy_of, test_support::workspace_schedule_catalog, CommitmentConfig, TrustedScheduleCatalog,
};
use akita_fold_check::segment::schedule::{plan_grouped, selector_profile};
use akita_fold_check::segment::{
    akita::{self, Config, Prover},
    scalar,
    shout::Lookup,
    Equation, Operand, Segment, Term,
};
use akita_params::{
    ChunkedWitnessCfg, GroupCommitPhaseParams, OpeningScheduleSelection, PolynomialGroupLayout,
    ScheduleLookupKey,
};
use akita_schedules::ValidatedScheduleCatalog;

fn on_prover_stack(
    test: fn() -> akita_fold_check::segment::Result<()>,
) -> akita_fold_check::segment::Result<()> {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(move || test().map_err(|error| error.to_string()))?
        .join()
        .map_err(|_| "proof test worker panicked")??;
    Ok(())
}

#[test]
fn projection_and_residual_share_a_committed_activation() -> akita_fold_check::segment::Result<()> {
    on_prover_stack(projection_residual)
}

fn mixed(
    vars: usize,
) -> akita_fold_check::segment::Result<(
    Prover,
    OpeningScheduleSelection,
    GroupCommitPhaseParams,
    GroupCommitPhaseParams,
)> {
    let chunks = ChunkedWitnessCfg::default_non_chunked();
    let builtin = workspace_schedule_catalog::<Config>(chunks)?;
    let base = builtin.resolve_key(&ScheduleLookupKey::single(
        PolynomialGroupLayout::singleton(vars),
    ))?;
    let source = selector_profile(20)?;
    let sparse = source.descriptor();
    let row = plan_grouped(base, vec![source])?;
    let layout = row.profiles().opening_layout()?;
    let catalog = TrustedScheduleCatalog::new(
        ValidatedScheduleCatalog::try_new(
            Config::schedule_family_name(),
            [(row.profiles().clone(), row.schedule().clone())],
            &policy_of::<Config>(chunks),
            Config::ring_challenge_config,
        )?,
        chunks,
    )?;
    let prover = Prover::setup(
        catalog,
        layout.max_num_vars(),
        layout.num_total_polynomials(),
    )?;
    Ok((
        prover,
        row.selection(),
        row.profiles().final_group.clone(),
        sparse,
    ))
}

fn projection_residual() -> akita_fold_check::segment::Result<()> {
    let (prover, selection, profile, sparse) = mixed(21)?;
    let verifier = prover.verifier()?;
    // x = [2, -3], W = [3, 5], projection = -9, residual = -7.
    let mut packed = vec![scalar(0); 1 << 21];
    for (cell, n) in [2, -3, 3, 5, -9, -7].into_iter().enumerate() {
        packed[cell] = scalar(n);
    }
    // Seventeen reads over sixteen address slots exercise the histogram
    // and public padding, whose value is table[0] = 8.
    packed[6] = scalar(4);
    packed[8] = scalar(1);
    packed[9] = scalar(8);
    let handle = prover.commit(&profile, &packed)?;
    let cells = |indices| Operand::Committed { group: 0, indices };
    let term = |coefficient, left, right| Term {
        coefficient,
        left,
        right,
        third: None,
    };
    let lookup = Lookup {
        packed_address: false,
        quotient_chunks: 0,
        direct_rows: 0,
        table: vec![8, 1, 4],
        group: 0,
        output: [6, 8, 9].into_iter().cycle().take(17).map(Some).collect(),
        address: [0, 8, 7].into_iter().cycle().take(17).map(Some).collect(),
    };
    let witness = vec![packed].into();
    let mut handles = vec![handle];
    let selectors = prover.commit_selectors(
        std::slice::from_ref(&lookup),
        None,
        &witness,
        &[],
        &[sparse],
    )?;
    let statement = Segment {
        domain: b"projection-residual".to_vec(),
        groups: vec![handles[0].committed_group.clone()],
        selectors: selectors
            .iter()
            .map(|h| h.committed_group.clone())
            .collect(),
        digit_sizes: Default::default(),
        boundary: None,
        partitions: Vec::new(),
        projections: Vec::new(),
        projection_outputs: Vec::new(),
        silu: None,
        attention: Vec::new(),
        maxima: Vec::new(),
        exponent: None,
        score_heads: Vec::new(),
        lookups: vec![lookup],
        equations: vec![
            Equation {
                inner_len: 2,
                rows: 1,
                operands: vec![
                    cells(vec![Some(0), Some(1)]),
                    cells(vec![Some(2), Some(3)]),
                    cells(vec![Some(4), None]),
                    Operand::Public(vec![1, 0]),
                ],
                terms: vec![term(1, 0, 1), term(-1, 2, 3)],
            },
            Equation {
                inner_len: 1,
                rows: 1,
                operands: vec![
                    cells(vec![Some(0)]),
                    cells(vec![Some(4)]),
                    cells(vec![Some(5)]),
                    Operand::Public(vec![1]),
                ],
                terms: vec![term(1, 0, 3), term(1, 1, 3), term(-1, 2, 3)],
            },
        ],
    };
    handles.extend(selectors);
    let proof = prover.prove(&statement, selection, &witness, &handles)?;
    // This entry point receives only the public commitment, program and proof.
    drop(prover);
    akita::verify(&verifier, &statement, selection, &proof)
}

#[test]
fn full_qwen3_layer_verifies_from_a_public_program_and_proof(
) -> akita_fold_check::segment::Result<()> {
    on_prover_stack(qwen3_one_layer)
}

#[test]
fn qwen3_proves_attention_after_the_exponent_address_saturates(
) -> akita_fold_check::segment::Result<()> {
    // Without a right shift, the second query's first key is beyond the table.
    on_prover_stack(|| qwen3_layer_case(Some(0), 1, [3596, -1018, -634, 3603]))
}

#[test]
fn qwen3_proves_silu_with_both_clip_endpoints() -> akita_fold_check::segment::Result<()> {
    // The scaled gate contains -19,440 and 42,210, beyond the Q10 LUT endpoints.
    on_prover_stack(|| qwen3_layer_case(None, 30, [51451, -1160, -445, 59830]))
}

fn qwen3_one_layer() -> akita_fold_check::segment::Result<()> {
    qwen3_layer_case(None, 1, [3596, -1018, -397, 3375])
}

#[test]
fn windowed_qwen_layer_omits_keys_from_the_public_proof() -> akita_fold_check::segment::Result<()> {
    on_prover_stack(|| {
        let (mut layout, input, weights) = qwen_example();
        layout.tokens = 36;
        layout.cos = vec![1024; layout.tokens];
        layout.sin = vec![0; layout.tokens];
        let input: Vec<_> = input.into_iter().cycle().take(2 * layout.tokens).collect();
        let full = layout.compile([0; 3])?.selector_rows();
        layout.attention_windows = vec![1];
        assert!(layout.compile([0; 3])?.selector_rows() < full);
        prove_qwen_layer(&layout, &input, &weights, None)
    })
}

fn qwen3_layer_case(
    shift: Option<u32>,
    gate_scale: i64,
    expected: [i64; 4],
) -> akita_fold_check::segment::Result<()> {
    let (mut layout, input, mut weights) = qwen_example();
    // Exercise virtual claims together with the cubic SiLU endpoint relation.
    for diagonal in [0, 3] {
        weights[4 * 4 + diagonal] *= gate_scale;
    }
    if let Some(shift) = shift {
        layout.exponent_shift = shift;
    }
    if gate_scale > 1 {
        layout.certify_virtual_projections(&weights)?;
    }
    prove_qwen_layer(&layout, &input, &weights, Some(expected))
}

fn prove_qwen_layer(
    layout: &akita_fold_check::segment::qwen::Layout,
    input: &[i64],
    weights: &[i64],
    expected: Option<[i64; 4]>,
) -> akita_fold_check::segment::Result<()> {
    let roles = [0; 3];
    let program = layout.compile(roles)?;
    let vars = program.sizes()[0].next_power_of_two().ilog2().max(21) as usize;
    let (prover, selection, profile, sparse) = mixed(vars)?;
    let verifier = prover.verifier()?;
    let mut source = layout.execute(roles, input, weights)?;
    if let Some(expected) = expected {
        // Independent integer calculation of the same Q10 layer.
        let actual_output: Vec<_> = program
            .output_indices()
            .iter()
            .map(|&i| source.dense[0][i])
            .collect();
        assert_eq!(actual_output, expected.map(scalar));
    }
    source.dense[0].resize(1 << vars, scalar(0));
    let commitment = prover.commit(&profile, &source.dense[0])?;
    let selectors = program.commit_selectors(&prover, &source, &[], &[sparse])?;
    let mut statement = program.bind(
        vec![commitment.committed_group.clone()],
        selectors
            .iter()
            .map(|h| h.committed_group.clone())
            .collect(),
    )?;
    let mut frames = Vec::new();
    let offsets = statement.write_cuda_binding(&mut frames)?;
    assert_eq!(frames.len(), 48 + 32 * offsets.len());
    assert_eq!(
        offsets,
        (0..offsets.len())
            .map(|index| 48 + 32 * index)
            .collect::<Vec<_>>()
    );
    statement.domain.push(0);
    let mut other_program = Vec::new();
    statement.write_cuda_binding(&mut other_program)?;
    statement.domain.pop();
    assert_ne!(frames[..32], other_program[..32]);
    assert_eq!(frames[32..], other_program[32..]);
    assert_eq!(
        offsets.len(),
        statement.groups.len() + statement.selectors.len()
    );
    for (group, offset) in statement
        .groups
        .iter()
        .chain(&statement.selectors)
        .zip(offsets)
    {
        assert_eq!(&frames[offset..offset + 32], group.digest().as_bytes());
    }
    let mut handles = vec![commitment];
    handles.extend(selectors);
    let proof = prover.prove(&statement, selection, &source, &handles)?;
    drop(source);
    drop(prover);
    akita::verify(&verifier, &statement, selection, &proof)?;
    eprintln!(
        "Qwen3 constraints={} lookups={} reductions={} opening={}",
        statement.equations.len(),
        statement.lookups.len(),
        proof.reductions.len(),
        proof.opening.len()
    );
    Ok(())
}

#[test]
#[ignore = "searches for two grouped Akita schedules"]
fn qwen3_layers_fold_with_the_same_hidden_commitment() -> akita_fold_check::segment::Result<()> {
    on_prover_stack(qwen3_forward_pair)
}

fn qwen3_forward_pair() -> akita_fold_check::segment::Result<()> {
    use akita_fold_check::segment::{akita::Stage, schedule::successor};
    use akita_planner::emit::PrecommittedProducer;

    let (layout, input, weights) = qwen_example();
    let input_b = [3596, -1018, -397, 3375];
    let roles = [0, 1, 2];
    let vars = 21;
    let chunks = ChunkedWitnessCfg::default_non_chunked();
    let builtin = workspace_schedule_catalog::<Config>(chunks)?;
    let input_row = builtin.resolve_key(&ScheduleLookupKey::single(
        PolynomialGroupLayout::singleton(vars),
    ))?;
    let base = input_row;
    let profile = input_row.profiles().final_group.clone();
    let advice = builtin
        .rows()
        .filter(|row| {
            row.profiles().precommitteds.is_empty()
                && row.profiles().final_group.group.num_polynomials() == 1
                && row.profiles().final_group.group.num_vars() >= 24
        })
        .min_by_key(|row| row.profiles().final_group.group.num_vars())
        .ok_or("no dense advice profile")?
        .profiles()
        .final_group
        .clone();
    let producer =
        |params| PrecommittedProducer::try_new(params, Config::committed_source_contract()?);
    let selector = selector_profile(25)?;
    let sparse = selector.descriptor();
    eprintln!("Planning the first Qwen3 stage");
    let first = plan_grouped(
        base,
        [profile.clone(), advice.clone()]
            .into_iter()
            .map(producer)
            .chain([Ok(selector.clone())])
            .collect::<std::result::Result<Vec<_>, _>>()?,
    )?;
    let mut precommits = successor(first.schedule())?;
    precommits.extend([
        producer(first.profiles().final_group.clone())?,
        producer(advice.clone())?,
        selector,
    ]);
    eprintln!("Planning the second Qwen3 stage");
    let second = plan_grouped(base, precommits)?;
    eprintln!("Using both grouped Qwen3 schedules");
    let catalog = TrustedScheduleCatalog::new(
        ValidatedScheduleCatalog::try_new(
            Config::schedule_family_name(),
            [&first, &second]
                .iter()
                .map(|row| (row.profiles().clone(), row.schedule().clone())),
            &policy_of::<Config>(chunks),
            Config::ring_challenge_config,
        )?,
        chunks,
    )?;
    let first_layout = first.profiles().opening_layout()?;
    let second_layout = second.profiles().opening_layout()?;
    let prover = Prover::setup(
        catalog,
        first_layout
            .max_num_vars()
            .max(second_layout.max_num_vars()),
        first_layout
            .num_total_polynomials()
            .max(second_layout.num_total_polynomials()),
    )?;
    let verifier = prover.verifier()?;
    let (model, weight) = layout.register_weights(&prover, &advice, &weights)?;
    let mut previous = None;
    let selections = [first.selection(), second.selection()];
    let (segments, proof) = prover.prove_forward(b"qwen3-test", &selections, |layer| {
        let mut witness = layout.execute_registered(
            roles,
            &model,
            if layer == 0 { &input } else { &input_b },
            &weights,
        )?;
        let program = layout.compile_registered(roles, &model)?;
        let (input_profile, output_profile) = if layer == 0 {
            (&profile, &first.profiles().final_group)
        } else {
            (
                &first.profiles().final_group,
                &second.profiles().final_group,
            )
        };
        for (data, profile) in
            witness
                .dense
                .iter_mut()
                .zip([input_profile, &advice, output_profile])
        {
            data.resize(1 << profile.group.num_vars(), scalar(0));
        }
        let input_handle = match previous.take() {
            Some(handle) => handle,
            None => prover.commit(&profile, &witness.dense[0])?,
        };
        let output_handle = prover.commit(output_profile, &witness.dense[2])?;
        if layer == 0 {
            assert_eq!(&witness.dense[2][..input_b.len()], &input_b.map(scalar));
            previous = Some(clone_handle(&output_handle));
        }
        let mut handles = vec![input_handle, clone_handle(&weight), output_handle];
        let selectors =
            program.commit_selectors(&prover, &witness, &[], std::slice::from_ref(&sparse))?;
        let segment = program.bind(
            handles
                .iter()
                .map(|handle| handle.committed_group.clone())
                .collect(),
            selectors
                .iter()
                .map(|h| h.committed_group.clone())
                .collect(),
        )?;
        handles.extend(selectors);
        Ok(Stage {
            segment,
            handles,
            witness,
        })
    })?;
    drop(prover);
    akita::verify_forward(&verifier, b"qwen3-test", &selections, &segments, &proof)?;
    eprintln!(
        "Qwen3 two-layer proof: reductions={:?} opening={}",
        proof.reductions.iter().map(Vec::len).collect::<Vec<_>>(),
        proof.opening.len()
    );
    Ok(())
}

fn clone_handle(handle: &akita::GroupWitness) -> akita::GroupWitness {
    akita::GroupWitness {
        committed_group: handle.committed_group.clone(),
        private_handle: handle.private_handle.clone(),
    }
}

fn qwen_example() -> (akita_fold_check::segment::qwen::Layout, [i64; 4], Vec<i64>) {
    use akita_fold_check::segment::qwen::Layout;
    let layout = Layout {
        compact_nonlinear: false,
        reuse_exponent_quotient: false,
        gated_bits: 30,
        mlp_q8: false,
        attention_windows: Vec::new(),
        virtual_projections: false,
        tokens: 2,
        hidden: 2,
        heads: 1,
        kv_heads: 1,
        head_width: 2,
        intermediate: 2,
        activation_bits: 18,
        weight_bits: 16,
        qk_gain_bits: [12, 12],
        epsilon: 1,
        exponent_shift: 13,
        cos: vec![1024, 0],
        sin: vec![0, 1024],
        exp: (0..4096)
            .map(|i| (4096.0 * (-(i as f64) / 256.0).exp()).round() as i64)
            .collect(),
        silu: (-16384..=16384)
            .map(|i| (f64::from(i) / (1.0 + (-f64::from(i) / 1024.0).exp())).round() as i64)
            .collect(),
    };
    let input = [1024, -512, -256, 768];
    let weights: Vec<_> = (0..7)
        .flat_map(|_| [1024, 0, 0, 1024])
        .chain([1024; 8])
        .collect();
    (layout, input, weights)
}
