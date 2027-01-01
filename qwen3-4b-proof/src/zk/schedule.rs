//! Certified Whiteout (`Q64Ext2Profile`) schedule planning and completion PCS setup
//! for `qwen3-4b-proof` (`ZkWord`: `BalancedSignedDigit`, 16-bit signed words, 169-bit ADPS16 Q-SVP).

use akita_config::{policy_of, proof_optimized::fp64, CommitmentConfig, TrustedScheduleCatalog};
use akita_cpu_backend::custom_source::SignedBlockPoly;
use akita_cpu_backend::{CommitOutput, CpuBackend, GroupContext, SourceHandle};
use akita_error::AkitaError;
use akita_params::sis::CommittedSourceClass;
use akita_params::zk::{
    AdmittedZkSchedule, AkitaZkConfig, AkitaZkL2Plan, ResidualGeometry, ZkOpeningSchedule,
};
use akita_params::{
    ChunkedWitnessCfg, CommittedGroupBatchProfile, DecompositionParams, FoldSchedule,
    GroupCommitPhaseParams, OpeningClaimsLayout, OpeningScheduleSelection, PolynomialGroupLayout,
    PrecommittedGroupProfiles, ScheduleLookupKey,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_planner::{find_schedule, find_zk_schedule};
use akita_zk::completion::{
    AkitaCompletionCommitment, AkitaCompletionHint, AkitaCompletionProof, AkitaCompletionProver,
    AkitaCompletionVerifier, CompletionFp64Aux2, CompletionFp64Z19, CompletionFp64Z20,
    CompletionFp64Z26, CompletionPcsProver,
};
use akita_zk::{AkitaZkSetup, PadCommitmentParams, Q64Ext2Profile, SigmaParams};
use jolt_field::CanonicalEncoding;
use jolt_zk::masking::PadLayout;
use qwen3_akita::{Word, E, F};
use std::sync::Arc;

pub const CHUNKS: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();

/// Ring-dimension schedule for `Q64Ext2Profile` Whiteout proofs over `ZkWord`.
///
/// Caps the inner/ring-switch `A` ring dimension at `1024` (instead of `2048`) so that
/// centered ring-switch quotient products at `vars = 32` (`rhs_abs_bound = 613_566_756`)
/// fit within `akita-cpu-backend`'s 3-prime Q64 + 14-bit `i16`-tail CRT capacity
/// (`max rhs_abs_bound ≈ 8.05e8` at `D = 1024`, vs `4.03e8` at `D = 2048`).
const ZK_RING_DIMENSION_SCHEDULE: akita_schedules::RingDimensionSchedule =
    akita_schedules::RingDimensionSchedule {
        num_search_levels: akita_schedules::ADAPTIVE_SEARCH_LEVELS,
        suffix_dimensions: &[64, 128],
        potential_a_dimensions: &[64, 128, 256, 512, 1024],
        potential_b_dimensions: &[64, 128, 256],
        potential_d_dimensions: &[64, 128, 256],
    };

/// Whiteout zero-knowledge commitment configuration for signed 16-bit Qwen3-4B tables
/// over `Q64Ext2Profile` ($p = 2^{64} - 59$, $E = \mathbb{F}_{p^2}$).
#[derive(Clone, Debug)]
pub struct ZkWord;

impl CommitmentConfig for ZkWord {
    type Field = F;
    type ExtField = E;
    const EXT_DEGREE: usize = fp64::Dense::EXT_DEGREE;
    const IS_ZK: bool = true;
    const RING_DIMENSION_SCHEDULE: akita_schedules::RingDimensionSchedule =
        ZK_RING_DIMENSION_SCHEDULE;

    fn decomposition() -> DecompositionParams {
        Word::decomposition()
    }

    fn ring_challenge_config(
        d: usize,
    ) -> Result<akita_challenges::SparseChallengeConfig, AkitaError> {
        Word::ring_challenge_config(d)
    }

    fn sis_modulus_profile() -> akita_params::SisModulusProfileId {
        Word::sis_modulus_profile()
    }

    fn opening_basis_range() -> (u32, u32) {
        Word::opening_basis_range()
    }

    fn inner_basis_range() -> (u32, u32) {
        Word::inner_basis_range()
    }

    fn committed_source_class() -> CommittedSourceClass {
        CommittedSourceClass::BalancedSignedDigit
    }

    fn schedule_family_name() -> &'static str {
        "qwen3_4b_whiteout_signed16_v1"
    }
}

type CommitZFn = dyn Fn(&CpuBackend<F, E>, &SourceHandle<F, E>) -> Result<CommitOutput<F, E>, AkitaError>
    + Send
    + Sync;

/// Real clear Akita two-group completion PCS (`Group 0 = z`, `Group 1 = w_aux`) over `Q64Ext2Profile`.
pub struct Q64CompletionHarness {
    commit_z: Box<CommitZFn>,
    cat_aux: TrustedScheduleCatalog<CompletionFp64Aux2>,
    setup: akita_cpu_backend::AkitaProverSetup<F>,
    backend: CpuBackend<F, E>,
    prefixes: akita_prover::SetupPrefixProverRegistry<F, akita_cpu_backend::CommitmentHandle<F, E>>,
    verifier: Arc<akita_verifier::AkitaVerifier<CompletionFp64Aux2>>,
}

fn z_profile<Z: CommitmentConfig>(
    catalog: &TrustedScheduleCatalog<Z>,
    layout: PolynomialGroupLayout,
) -> GroupCommitPhaseParams {
    catalog
        .resolve_key(&ScheduleLookupKey::single(layout))
        .expect("response commitment schedule")
        .profiles()
        .final_group
}

fn cached_catalog<Cfg: CommitmentConfig>(
    key: &str,
    plan: impl FnOnce() -> Result<TrustedScheduleCatalog<Cfg>, AkitaError>,
) -> Result<TrustedScheduleCatalog<Cfg>, AkitaError> {
    let dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("target"))
        .join("zk-catalog-cache");
    let path = dir.join(format!("{key}.akcat"));
    if let Ok(bytes) = std::fs::read(&path) {
        if let Ok(cat) = TrustedScheduleCatalog::<Cfg>::from_artifact_bytes(&bytes, CHUNKS) {
            return Ok(cat);
        }
    }
    let cat = plan()?;
    if let Ok(bytes) = cat.catalog().to_artifact_bytes() {
        let _ = std::fs::create_dir_all(&dir);
        let _ = std::fs::write(&path, bytes);
    }
    Ok(cat)
}

fn plan_z_catalog<Z: CommitmentConfig>(nu_z: usize) -> TrustedScheduleCatalog<Z> {
    cached_catalog(
        &format!("q64-comp-{}-{nu_z}", Z::schedule_family_name()),
        || {
            let pre = find_schedule(
                &ScheduleLookupKey::single(PolynomialGroupLayout::new(nu_z, 1)),
                Z::committed_source_contract()?,
                &[],
                &policy_of::<Z>(CHUNKS),
                Z::ring_challenge_config,
            )?;
            let profile = pre.schedule.root.params.own_group().profile;
            let profiles = CommittedGroupBatchProfile::from_profiles(vec![profile])?;
            TrustedScheduleCatalog::try_from_rows([(profiles, pre.schedule)], CHUNKS)
        },
    )
    .expect("plan Z completion schedule")
}

fn plan_aux_catalog<Z: CommitmentConfig<Field = F, ExtField = E>>(
    nu_z: usize,
    nu_aux: usize,
    cat_z: &TrustedScheduleCatalog<Z>,
) -> TrustedScheduleCatalog<CompletionFp64Aux2> {
    cached_catalog(
        &format!("q64-comp-aux-{}-{nu_z}-{nu_aux}", Z::schedule_family_name()),
        || {
            let pre_profile = z_profile(cat_z, PolynomialGroupLayout::new(nu_z, 1));
            let joint = find_schedule(
                &ScheduleLookupKey {
                    precommitteds: vec![pre_profile],
                    ..ScheduleLookupKey::single(PolynomialGroupLayout::new(nu_aux, 1))
                },
                CompletionFp64Aux2::committed_source_contract()?,
                &[Z::committed_source_contract()?],
                &policy_of::<CompletionFp64Aux2>(CHUNKS),
                CompletionFp64Aux2::ring_challenge_config,
            )?;
            let final_profile = joint.schedule.root.params.own_group().profile;
            let profiles =
                CommittedGroupBatchProfile::from_profiles(vec![pre_profile, final_profile])?;
            TrustedScheduleCatalog::try_from_rows([(profiles, joint.schedule)], CHUNKS)
        },
    )
    .expect("plan aux completion schedule")
}

impl Q64CompletionHarness {
    /// Build a completion harness selecting the tightest `CompletionFp64Z*` preset covering `z_linf_bound`.
    pub fn build(nu_z: usize, nu_aux: usize, z_linf_bound: u32) -> Self {
        if CompletionFp64Z19::covers_response_box(z_linf_bound) {
            let z = plan_z_catalog::<CompletionFp64Z19>(nu_z);
            let aux = plan_aux_catalog::<CompletionFp64Z19>(nu_z, nu_aux, &z);
            Self::from_catalogs::<CompletionFp64Z19>(nu_z, nu_aux, z, aux)
        } else if CompletionFp64Z20::covers_response_box(z_linf_bound) {
            let z = plan_z_catalog::<CompletionFp64Z20>(nu_z);
            let aux = plan_aux_catalog::<CompletionFp64Z20>(nu_z, nu_aux, &z);
            Self::from_catalogs::<CompletionFp64Z20>(nu_z, nu_aux, z, aux)
        } else {
            let z = plan_z_catalog::<CompletionFp64Z26>(nu_z);
            let aux = plan_aux_catalog::<CompletionFp64Z26>(nu_z, nu_aux, &z);
            Self::from_catalogs::<CompletionFp64Z26>(nu_z, nu_aux, z, aux)
        }
    }

    fn from_catalogs<Z: CommitmentConfig<Field = F, ExtField = E> + 'static>(
        nu_z: usize,
        nu_aux: usize,
        cat_z: TrustedScheduleCatalog<Z>,
        cat_aux: TrustedScheduleCatalog<CompletionFp64Aux2>,
    ) -> Self {
        let pre_layout = PolynomialGroupLayout::new(nu_z, 1);
        let final_layout = PolynomialGroupLayout::new(nu_aux, 1);
        let pre_profile = z_profile(&cat_z, pre_layout);
        let joint_row = cat_aux
            .resolve_key(&ScheduleLookupKey {
                precommitteds: vec![pre_profile],
                ..ScheduleLookupKey::single(final_layout)
            })
            .expect("joint completion schedule");

        let scheme = AkitaCommitmentScheme::<CompletionFp64Aux2>::new(cat_aux.clone());
        let setup = scheme
            .setup_prover(nu_z.max(nu_aux), 2)
            .expect("completion prover setup");
        let backend = CpuBackend::<F, E>::new(setup.expanded.clone()).expect("completion backend");

        let joint_opening_layout =
            OpeningClaimsLayout::from_groups(vec![pre_layout, final_layout]).unwrap();
        let prefix_ids = akita_config::required_setup_prefix_slot_ids_for_schedule(
            joint_row.schedule(),
            &joint_opening_layout,
        )
        .unwrap();
        let prefixes = backend
            .import_setup_prefixes(&setup.prefix_slots, &prefix_ids)
            .unwrap();
        let verifier = Arc::new(
            akita_verifier::AkitaVerifier::for_selection(
                scheme
                    .setup_verifier_for_schedule(
                        &setup,
                        joint_row.schedule(),
                        &joint_opening_layout,
                    )
                    .unwrap(),
                cat_aux.clone(),
                joint_row.selection(),
                None,
                akita_verifier::SetupMode::Check,
            )
            .unwrap(),
        );
        Self {
            commit_z: Box::new(move |backend, source| {
                backend.commit(
                    &cat_z,
                    source,
                    GroupContext::scheduler_without_precommitted_groups(),
                )
            }),
            cat_aux,
            setup,
            backend,
            prefixes,
            verifier,
        }
    }

    pub fn prover_pcs(
        &self,
    ) -> impl CompletionPcsProver<
        F,
        E,
        Commitment = AkitaCompletionCommitment,
        OpeningProof = AkitaCompletionProof,
    > + '_ {
        let commit_z = &self.commit_z;
        let cat_aux = &self.cat_aux;
        let backend = &self.backend;
        AkitaCompletionProver::new(
            self.verifier_pcs(),
            self.setup.expanded.descriptor().clone(),
            self.cat_aux.clone(),
            &self.backend,
            &self.prefixes,
            move |z: akita_zk::completion::SharedCompletionCoordinates<i32>,
                  aux: akita_zk::completion::SharedCompletionCoordinates<i8>,
                  nu_z,
                  nu_aux| {
                let src_z = backend
                    .import_source(vec![SignedBlockPoly::shared_i32(z.into_shared(), nu_z)?])?;
                let out_z = commit_z(backend, &src_z)?;
                let pre_profiles = PrecommittedGroupProfiles::from_profiles(vec![*out_z
                    .committed_group
                    .profile()])?;
                let p_aux = SignedBlockPoly::shared_i8(aux.into_shared(), nu_aux)?;
                let src_aux = backend.import_source(vec![p_aux])?;
                let out_aux = backend.commit(
                    cat_aux,
                    &src_aux,
                    GroupContext::scheduler_with_precommitted_groups(&pre_profiles),
                )?;
                Ok(AkitaCompletionHint {
                    cm_z: out_z.committed_group,
                    handle_z: out_z.private_handle,
                    cm_aux: out_aux.committed_group,
                    handle_aux: out_aux.private_handle,
                })
            },
        )
    }

    pub fn verifier_pcs(&self) -> AkitaCompletionVerifier<CompletionFp64Aux2> {
        AkitaCompletionVerifier::new(Arc::clone(&self.verifier))
    }
}

/// Complete planned 3-group Whiteout opening bundle (`[lookup_hist, trace, model]`)
/// for arbitrary group variable counts `vars: [usize; 3]` (e.g. `[26, 30, 32]` for 4B Qwen3,
/// or `[12, 12, 12]` for fast local tests).
pub struct ZkJointBundle {
    pub vars: [usize; 3],
    pub config: AkitaZkConfig,
    pub producer_catalogs: [TrustedScheduleCatalog<ZkWord>; 2],
    pub joint_catalog: TrustedScheduleCatalog<ZkWord>,
    pub selection: OpeningScheduleSelection,
    pub schedule: FoldSchedule,
    pub geometry: ResidualGeometry,
    pub w_k_len: usize,
    pub scheme: AkitaCommitmentScheme<ZkWord>,
    pub pcs_setup: akita_cpu_backend::AkitaProverSetup<F>,
    pub verifier: akita_verifier::AkitaVerifier<ZkWord>,
}

fn plan_single_zk(vars: usize, cfg: AkitaZkConfig) -> Result<FoldSchedule, AkitaError> {
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::new(vars, 1));
    let policy = policy_of::<ZkWord>(CHUNKS);
    let planned = find_zk_schedule(
        &key,
        ZkWord::committed_source_contract()?,
        &[],
        &policy,
        ZkWord::ring_challenge_config,
        ZkOpeningSchedule::from_config(cfg),
    )?;
    Ok(planned.schedule)
}

impl ZkJointBundle {
    /// Plan a certified 3-group Whiteout opening bundle for `vars = [hist_vars, trace_vars, model_vars]`.
    pub fn plan(vars: [usize; 3], cut_level: u32, d_res: usize) -> Result<Self, AkitaError> {
        let cfg = AkitaZkConfig::new(cut_level, 7, d_res)?;
        let cat0 = cached_catalog(
            &format!("zk-single-d1024-{}-c{cut_level}-d{d_res}", vars[0]),
            || {
                let s = plan_single_zk(vars[0], cfg)?;
                let p = s.root.params.own_group().profile;
                TrustedScheduleCatalog::<ZkWord>::try_from_rows(
                    [(CommittedGroupBatchProfile::from_profiles(vec![p])?, s)],
                    CHUNKS,
                )
            },
        )?;
        let cat1 = cached_catalog(
            &format!("zk-single-d1024-{}-c{cut_level}-d{d_res}", vars[1]),
            || {
                let s = plan_single_zk(vars[1], cfg)?;
                let p = s.root.params.own_group().profile;
                TrustedScheduleCatalog::<ZkWord>::try_from_rows(
                    [(CommittedGroupBatchProfile::from_profiles(vec![p])?, s)],
                    CHUNKS,
                )
            },
        )?;
        let p0 = cat0
            .catalog()
            .rows()
            .next()
            .ok_or_else(|| AkitaError::InvalidSetup("missing cat0 row".into()))?
            .profiles()
            .final_group;
        let p1 = cat1
            .catalog()
            .rows()
            .next()
            .ok_or_else(|| AkitaError::InvalidSetup("missing cat1 row".into()))?
            .profiles()
            .final_group;
        let contract = ZkWord::committed_source_contract()?;
        let joint_catalog = cached_catalog(
            &format!(
                "zk-joint-d1024-{}-{}-{}-c{cut_level}-d{d_res}",
                vars[0], vars[1], vars[2]
            ),
            || {
                let key = ScheduleLookupKey {
                    precommitteds: vec![p0, p1],
                    ..ScheduleLookupKey::single(PolynomialGroupLayout::new(vars[2], 1))
                };
                let policy = policy_of::<ZkWord>(CHUNKS);
                let joint = find_zk_schedule(
                    &key,
                    contract,
                    &[contract, contract],
                    &policy,
                    ZkWord::ring_challenge_config,
                    ZkOpeningSchedule::from_config(cfg),
                )?;
                let schedule = joint.schedule;
                let p2 = schedule.root.params.own_group().profile;
                let joint_profiles = CommittedGroupBatchProfile::from_profiles(vec![p0, p1, p2])?;
                TrustedScheduleCatalog::<ZkWord>::try_from_rows(
                    [(joint_profiles, schedule)],
                    CHUNKS,
                )
            },
        )?;
        let row = joint_catalog
            .catalog()
            .rows()
            .next()
            .ok_or_else(|| AkitaError::InvalidSetup("missing joint ZK row".into()))?;
        let selection = row.selection();
        let schedule = row.schedule().clone();
        let admitted = AdmittedZkSchedule::new(&schedule, contract, ZkWord::EXT_DEGREE)?;
        let geometry = ResidualGeometry::new(admitted, F::MODULUS_BITS)?;
        let w_k_len = schedule.recursive_folds[cut_level as usize - 1].output_witness_len;

        let scheme = AkitaCommitmentScheme::new(joint_catalog.clone());
        let max_vars = *vars.iter().max().unwrap();
        let pcs_setup = scheme.setup_prover(max_vars, 3)?;
        let verifier = scheme.verifier(scheme.setup_verifier(&pcs_setup)?)?;

        Ok(Self {
            vars,
            config: cfg,
            producer_catalogs: [cat0, cat1],
            joint_catalog,
            selection,
            schedule,
            geometry,
            w_k_len,
            scheme,
            pcs_setup,
            verifier,
        })
    }

    /// Derive the certified `AkitaZkL2Plan`, `PadCommitmentParams`, `SigmaParams`,
    /// and `Q64CompletionHarness` for a given full `PadLayout` (application IOP + Akita masked prefix).
    pub fn build_zk_tail(
        &self,
        pad_layout: &PadLayout,
    ) -> Result<
        (
            AkitaZkL2Plan,
            PadCommitmentParams,
            SigmaParams,
            Q64CompletionHarness,
        ),
        AkitaError,
    > {
        let (plan, pad_params) =
            PadCommitmentParams::plan_for_residual(&self.geometry, self.w_k_len, pad_layout)?;
        let sigma = SigmaParams::from_l2_plan(&plan)?;
        let seed = self.pcs_setup.expanded.descriptor().setup_seed.clone();
        let shape_setup = AkitaZkSetup::<Q64Ext2Profile, ()>::new_verifier_only(
            seed,
            pad_params,
            pad_layout,
            Some((self.geometry.clone(), self.w_k_len)),
            sigma.clone(),
            (),
        )?;
        let nu_z = plan.projection.nu_z() as usize;
        let nu_aux = shape_setup.layout().nu_aux;
        let harness = Q64CompletionHarness::build(nu_z, nu_aux, plan.z_linf_bound);
        Ok((plan, pad_params, sigma, harness))
    }
}

/// Complete planned `N`-group Whiteout opening bundle (e.g. 6 groups
/// `[C_in(11), C_out(11), C_adv(22), C_late(26), C_trace(30), C_model(32)]`)
/// where every group is a standalone 256-byte hiding `ZkWord` commitment (`Q64Ext2Profile`)
/// opened jointly inside a single Whiteout masked prefix, Sigma protocol, and completion PCS.
pub struct ZkMultiBundle {
    pub vars: Vec<usize>,
    pub config: AkitaZkConfig,
    /// Single-group producer catalogs for the first `N - 1` precommitted groups.
    pub producer_catalogs: Vec<TrustedScheduleCatalog<ZkWord>>,
    /// Joint `N`-group catalog for committing the final group (`model`) and opening all `N` groups.
    pub joint_catalog: TrustedScheduleCatalog<ZkWord>,
    pub selection: OpeningScheduleSelection,
    pub schedule: FoldSchedule,
    pub geometry: ResidualGeometry,
    pub w_k_len: usize,
    pub scheme: AkitaCommitmentScheme<ZkWord>,
    pub pcs_setup: akita_cpu_backend::AkitaProverSetup<F>,
    pub verifier: akita_verifier::AkitaVerifier<ZkWord>,
}

impl ZkMultiBundle {
    /// Plan a certified `N`-group Whiteout opening bundle (`N >= 2`).
    pub fn plan(vars: &[usize], cut_level: u32, d_res: usize) -> Result<Self, AkitaError> {
        if vars.len() < 2 {
            return Err(AkitaError::InvalidSetup(
                "ZkMultiBundle requires at least 2 groups".into(),
            ));
        }
        let cfg = AkitaZkConfig::new(cut_level, 7, d_res)?;
        let n = vars.len();
        let mut producer_catalogs = Vec::with_capacity(n - 1);
        let mut pre_profiles = Vec::with_capacity(n - 1);
        for &v in &vars[..n - 1] {
            let cat = cached_catalog(&format!("zk-pre2-d1024-{v}-c{cut_level}-d{d_res}"), || {
                // Find a valid ZK producer schedule for group `v`, stepping `cut` down if
                // `v` is small (e.g. `v = 11` for 1,024-token `C_in`/`C_out`).
                let mut last_err = None;
                let mut found = None;
                'search: for &dr in &[d_res, 128, 64] {
                    for c in (1..=cut_level).rev() {
                        if let Ok(sub_cfg) = AkitaZkConfig::new(c, 7, dr) {
                            match plan_single_zk(v, sub_cfg) {
                                Ok(s) => {
                                    found = Some(s);
                                    break 'search;
                                }
                                Err(e) => last_err = Some(e),
                            }
                        }
                    }
                }
                let s = match found {
                    Some(s) => s,
                    None => return Err(last_err.unwrap()),
                };
                let p = s.root.params.own_group().profile;
                TrustedScheduleCatalog::<ZkWord>::try_from_rows(
                    [(CommittedGroupBatchProfile::from_profiles(vec![p])?, s)],
                    CHUNKS,
                )
            })?;
            let prof = cat
                .catalog()
                .rows()
                .next()
                .ok_or_else(|| AkitaError::InvalidSetup("missing single producer row".into()))?
                .profiles()
                .final_group;
            producer_catalogs.push(cat);
            pre_profiles.push(prof);
        }

        let contract = ZkWord::committed_source_contract()?;
        let pre_contracts = vec![contract; n - 1];
        let vars_tag: String = vars
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join("-");
        let joint_catalog = cached_catalog(
            &format!("zk-multi-d1024-{vars_tag}-c{cut_level}-d{d_res}"),
            || {
                let key = ScheduleLookupKey {
                    precommitteds: pre_profiles.clone(),
                    ..ScheduleLookupKey::single(PolynomialGroupLayout::new(vars[n - 1], 1))
                };
                let policy = policy_of::<ZkWord>(CHUNKS);
                let joint = find_zk_schedule(
                    &key,
                    contract,
                    &pre_contracts,
                    &policy,
                    ZkWord::ring_challenge_config,
                    ZkOpeningSchedule::from_config(cfg),
                )?;
                let schedule = joint.schedule;
                let final_p = schedule.root.params.own_group().profile;
                let mut all_p = pre_profiles.clone();
                all_p.push(final_p);
                let joint_profiles = CommittedGroupBatchProfile::from_profiles(all_p)?;
                TrustedScheduleCatalog::<ZkWord>::try_from_rows(
                    [(joint_profiles, schedule)],
                    CHUNKS,
                )
            },
        )?;

        let row = joint_catalog
            .catalog()
            .rows()
            .next()
            .ok_or_else(|| AkitaError::InvalidSetup("missing multi joint ZK row".into()))?;
        let selection = row.selection();
        let schedule = row.schedule().clone();
        let admitted = AdmittedZkSchedule::new(&schedule, contract, ZkWord::EXT_DEGREE)?;
        let geometry = ResidualGeometry::new(admitted, F::MODULUS_BITS)?;
        let w_k_len = schedule.recursive_folds[cut_level as usize - 1].output_witness_len;

        let scheme = AkitaCommitmentScheme::new(joint_catalog.clone());
        let max_vars = *vars.iter().max().unwrap();
        let pcs_setup = scheme.setup_prover(max_vars, n)?;
        let verifier = scheme.verifier(scheme.setup_verifier(&pcs_setup)?)?;

        Ok(Self {
            vars: vars.to_vec(),
            config: cfg,
            producer_catalogs,
            joint_catalog,
            selection,
            schedule,
            geometry,
            w_k_len,
            scheme,
            pcs_setup,
            verifier,
        })
    }

    pub fn group_profiles(&self) -> Vec<GroupCommitPhaseParams> {
        let mut out: Vec<GroupCommitPhaseParams> = self
            .producer_catalogs
            .iter()
            .map(|c| c.catalog().rows().next().unwrap().profiles().final_group)
            .collect();
        out.push(self.schedule.root.params.own_group().profile);
        out
    }

    pub fn build_zk_tail(
        &self,
        pad_layout: &PadLayout,
    ) -> Result<
        (
            AkitaZkL2Plan,
            PadCommitmentParams,
            SigmaParams,
            Q64CompletionHarness,
        ),
        AkitaError,
    > {
        let (plan, pad_params) =
            PadCommitmentParams::plan_for_residual(&self.geometry, self.w_k_len, pad_layout)?;
        let sigma = SigmaParams::from_l2_plan(&plan)?;
        let seed = self.pcs_setup.expanded.descriptor().setup_seed.clone();
        let shape_setup = AkitaZkSetup::<Q64Ext2Profile, ()>::new_verifier_only(
            seed,
            pad_params,
            pad_layout,
            Some((self.geometry.clone(), self.w_k_len)),
            sigma.clone(),
            (),
        )?;
        let nu_z = plan.projection.nu_z() as usize;
        let nu_aux = shape_setup.layout().nu_aux;
        let harness = Q64CompletionHarness::build(nu_z, nu_aux, plan.z_linf_bound);
        Ok((plan, pad_params, sigma, harness))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn six_group_whiteout_schedule_plans_cleanly() {
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(|| {
                for &v_io in &[12usize, 13, 14] {
                    let t0 = std::time::Instant::now();
                    match ZkMultiBundle::plan(&[v_io, v_io, 22, 26, 30, 32], 4, 256) {
                        Ok(b) => {
                            eprintln!(
                                "OK 6-group [{v_io},{v_io},22,26,30,32] cut=4 d_res=256 in {:.2}s: w_k_len={}, commitment_len={:?}",
                                t0.elapsed().as_secs_f64(),
                                b.w_k_len,
                                b.geometry.commitment_len(),
                            );
                            return;
                        }
                        Err(e) => {
                            eprintln!("v_io={v_io} err: {e}");
                        }
                    }
                }
                panic!("no valid v_io found");
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
