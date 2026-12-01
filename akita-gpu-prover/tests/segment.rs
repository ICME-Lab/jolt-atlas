#![cfg(target_os = "macos")]

use akita_gpu_prover::{verify, Field, Prover, Relation, Statement, Term};
use jolt_akita::{AkitaChunkProfile, AkitaScheduleArtifacts, AkitaScheme, AkitaSetupParams};
use jolt_field::{One, Ring};
use jolt_openings::CommitmentScheme;
use jolt_poly::Polynomial;

#[test]
fn metal_rounds_and_akita_opening_verify_on_cpu() {
    let variables = 14;
    let rows = 1 << variables;
    let columns = [
        Polynomial::new((0..rows).map(|x| Field::from_u64(x % 109)).collect()),
        Polynomial::new((0..rows).map(|x| Field::from_u64(x % 17)).collect()),
    ];
    let terms = [
        Term {
            coefficient: Field::one(),
            columns: [Some(0), Some(1), Some(0)],
        },
        Term {
            coefficient: Field::from_u64(7),
            columns: [Some(1), None, None],
        },
    ];
    let sum = columns[0]
        .evals()
        .iter()
        .copied()
        .zip(columns[1].evals().iter().copied())
        .map(|(a, b)| a * b * a + Field::from_u64(7) * b)
        .sum();
    let relations = [Relation { terms: &terms, sum }];
    let statement = Statement {
        context: [42; 32],
        variables,
        relations: &relations,
    };
    let artifacts =
        AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
    let (pk, vk) = AkitaScheme::setup(AkitaSetupParams::dense_only(
        variables as usize,
        columns.len(),
        [0; 32],
        artifacts,
    ))
    .unwrap();
    let (commitment, proof) = Prover::new()
        .unwrap()
        .prove(&pk, &statement, &columns)
        .unwrap();
    verify(&vk, &statement, &commitment, &proof).unwrap();
    assert!(verify(
        &vk,
        &Statement {
            relations: &[Relation {
                terms: &terms,
                sum: sum + Field::one()
            }],
            ..statement
        },
        &commitment,
        &proof
    )
    .is_err());
}

#[test]
fn packed_selectors_authenticate_one_segment_on_metal() {
    use jolt_akita::MetalTraceCompute;
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };
    use tracing_subscriber::{
        layer::{Context, SubscriberExt},
        Layer, Registry,
    };

    #[derive(Default)]
    struct Dispatch {
        commit: AtomicBool,
        packing: AtomicBool,
        fold: AtomicBool,
    }
    struct Observe(Arc<Dispatch>);
    impl<S: tracing::Subscriber> Layer<S> for Observe {
        fn on_new_span(
            &self,
            attrs: &tracing::span::Attributes<'_>,
            _: &tracing::Id,
            _: Context<'_, S>,
        ) {
            let stage = match attrs.metadata().name() {
                "metal_trace_commit_dispatch" => &self.0.commit,
                "metal_trace_packing_dispatch" => &self.0.packing,
                "metal_trace_fold_dispatch" => &self.0.fold,
                _ => return,
            };
            stage.store(true, Ordering::Relaxed);
        }
    }

    let profile = AkitaChunkProfile::new(8, 2);
    let artifacts = AkitaScheduleArtifacts::shared_from_default_directory(profile);
    let catalog = artifacts.one_hot_catalog_for_profile(16, profile).unwrap();
    let mut eligible = catalog
        .rows()
        .filter_map(|row| {
            let profiles = row.profiles();
            let group = profiles.final_group;
            (profiles.precommitteds.is_empty()
                && group.inner.matrix.ring_dimension() == 512
                && group.blocks.live_ring_elements_per_claim >= group.blocks.positions_per_block
                && group.group.num_polynomials() >= 2
                && group.group.num_vars() <= 20)
                .then_some(group.group)
        })
        .collect::<Vec<_>>();
    eligible.sort_unstable_by_key(|group| group.num_polynomials() << group.num_vars());
    let compact = eligible.first().expect("compact Metal fixture");
    let dispatch = Arc::new(Dispatch::default());
    let subscriber = Registry::default().with(Observe(dispatch.clone()));
    // The native backend sends work to Rayon threads.
    tracing::subscriber::set_global_default(subscriber).unwrap();
    let prover = Prover::new().unwrap();
    for (variables, width, require_gpu_pcs) in [
        (compact.num_vars() as u32, compact.num_polynomials(), true),
        (16, 47, false),
    ] {
        dispatch.commit.store(false, Ordering::Relaxed);
        dispatch.packing.store(false, Ordering::Relaxed);
        dispatch.fold.store(false, Ordering::Relaxed);
        eprintln!("Metal K16 fixture: {variables} variables, {width} columns, {profile}");
        let rows = 1 << (variables - 4);
        let addresses: Vec<_> = (0..width)
            .flat_map(|column| {
                (0..rows).map(move |row| ((row * (2 * column + 1) + column) % 17) as u8)
            })
            .collect();
        let matched = addresses[..rows]
            .iter()
            .zip(&addresses[rows..2 * rows])
            .filter(|(a, b)| a == b && **a < 16)
            .count();
        let selected = addresses.iter().filter(|&&b| b < 16).count();
        let product = [Term {
            coefficient: Field::one(),
            columns: [Some(0), Some(1), None],
        }];
        let counts: Vec<_> = (0..width as u32)
            .map(|column| Term {
                coefficient: Field::from_u64(7),
                columns: [Some(column); 3],
            })
            .collect();
        let relations = [
            Relation {
                terms: &product,
                sum: Field::from_u64(matched as u64),
            },
            Relation {
                terms: &counts,
                sum: Field::from_u64(7 * selected as u64),
            },
        ];
        let statement = Statement {
            context: [12; 32],
            variables,
            relations: &relations,
        };
        let (pk, vk) = AkitaScheme::setup(
            AkitaSetupParams::one_hot_only(
                variables as usize,
                width,
                [0; 32],
                16,
                artifacts.clone(),
            )
            .with_akita_chunk_profile(profile),
        )
        .unwrap();
        let pk = pk
            .with_trace_compute_kernel(|expanded| Ok(Arc::new(MetalTraceCompute::new(expanded)?)))
            .unwrap();

        let (commitment, proof) = prover
            .prove_one_hot(&pk, &statement, addresses.clone())
            .unwrap();
        verify(&vk, &statement, &commitment, &proof).unwrap();
        let commit = dispatch.commit.load(Ordering::Relaxed);
        let packing = dispatch.packing.load(Ordering::Relaxed);
        let fold = dispatch.fold.load(Ordering::Relaxed);
        eprintln!("Akita Metal dispatch: inner_commit={commit}, coefficient_packing={packing}, root_fold={fold}");
        if require_gpu_pcs {
            assert!(
                commit && (packing || fold),
                "expected Metal Akita arithmetic"
            );
        }
        let invalid_claims = [
            Relation {
                sum: relations[0].sum + Field::one(),
                ..relations[0]
            },
            Relation {
                sum: relations[1].sum - Field::one(),
                ..relations[1]
            },
        ];
        let invalid = Statement {
            relations: &invalid_claims,
            ..statement
        };
        let error = prover
            .prove_one_hot(&pk, &invalid, addresses)
            .err()
            .expect("opposite errors must not cancel in the batch");
        assert_eq!(error.to_string(), "invalid sumcheck round");
    }
}
