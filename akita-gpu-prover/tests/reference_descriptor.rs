fn reference_descriptor(variables: usize, columns: usize, seed: [u8; 32]) -> Vec<u8> {
    use akita_config::{
        proof_optimized::fp128::{Field, OneHot},
        recursive_commitment::RecursiveScheduleConfig,
        CommitmentConfig, RecursiveCommitmentConfig, TrustedScheduleCatalog,
    };
    #[derive(Clone)]
    struct K16;
    impl CommitmentConfig for K16 {
        type Field = Field;
        type ExtField = <OneHot as CommitmentConfig>::ExtField;
        const RING_DIMENSION_SCHEDULE: akita_schedules::RingDimensionSchedule =
            OneHot::RING_DIMENSION_SCHEDULE;

        fn schedule_family_name() -> &'static str {
            "jolt-fp128-onehot-k16-direct-planner"
        }
        fn decomposition() -> akita_params::DecompositionParams {
            OneHot::decomposition()
        }
        fn ring_challenge_config(
            d: usize,
        ) -> std::result::Result<akita_challenges::SparseChallengeConfig, akita_error::AkitaError>
        {
            OneHot::ring_challenge_config(d)
        }
        fn sis_modulus_profile() -> akita_params::SisModulusProfileId {
            OneHot::sis_modulus_profile()
        }
        fn opening_basis_range() -> (u32, u32) {
            OneHot::opening_basis_range()
        }
        fn inner_basis_range() -> (u32, u32) {
            OneHot::inner_basis_range()
        }
        fn committed_source_class() -> akita_params::sis::CommittedSourceClass {
            akita_params::sis::CommittedSourceClass::UnitOneHot {
                source_chunk_size: 16,
            }
        }
    }
    impl RecursiveScheduleConfig for K16 {
        const RECURSIVE_SCHEDULE_FAMILY_NAME: &'static str = "jolt-fp128-onehot-k16";
    }
    type CatalogConfig = RecursiveCommitmentConfig<K16>;
    use akita_params::{BasisMode, ChunkedWitnessCfg, OpeningClaimsLayout};
    let catalog = TrustedScheduleCatalog::<CatalogConfig>::from_artifact_bytes(
        include_bytes!("../parameters/jolt-fp128-onehot-k16-w8r2.aks"),
        ChunkedWitnessCfg {
            num_chunks: 8,
            num_activated_levels: 2,
        },
    )
    .unwrap();
    let layout = OpeningClaimsLayout::new(variables, columns).unwrap();
    let row = catalog
        .catalog()
        .rows()
        .find(|row| row.validate_opening_layout(&layout).is_ok())
        .unwrap();
    let setup = akita_types::AkitaSetupDescriptor {
        max_num_vars: variables,
        max_num_batched_polys: columns,
        num_field_elements: 0,
        setup_seed: akita_types::AkitaSetupSeed::shake256_paged_v1(seed),
    };
    akita_config::transcript_instance_descriptor::<Field, CatalogConfig>(
        &setup,
        &layout,
        row.selection(),
        row.schedule(),
        BasisMode::Lagrange,
        None,
    )
    .unwrap()
    .1
}
