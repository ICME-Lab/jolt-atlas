//! Native, non-interchangeable Akita polynomial groups. The reader derives
//! their layouts and schedules itself. No catalog is parsed from the proof.
#[cfg(feature = "joint")]
mod joint;
pub mod signed;
mod stack;
#[cfg(feature = "joint")]
pub use joint::Joint;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
fn check(ok: bool, err: &'static str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(err.into())
    }
}
use akita_config::{policy_of, proof_optimized::fp64, CommitmentConfig, TrustedScheduleCatalog};
use akita_cpu_backend::{AkitaProverSetup, CommitOutput, CpuBackend, GroupContext};
use akita_params::{
    sis::CommittedSourceClass, BasisMode, ChunkedWitnessCfg, CommittedGroupBatchProfile,
    DecompositionParams, GroupCommitPhaseParams, PolynomialGroupLayout,
};
use akita_pcs::{custom_source::SignedBlockPoly, AkitaCommitmentScheme};
use akita_planner::emit::GroupedGenerationRequest;
use akita_prover::SelectedProverOpeningData;
use akita_schedules::ValidatedScheduleCatalog;
use akita_types::{
    Commitment, CommittedGroup, GroupBatchStatement, OpeningClaims, PolynomialGroupClaims, RingVec,
};
use akita_verifier::SetupPolicy;
use jolt_field::Ring;

pub type F = fp64::Field;
pub type E = fp64::ExtensionField;
pub const P: u64 = u64::MAX - 58;
const CHUNKS: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();

#[derive(Clone, Debug)]
pub struct Word;
impl CommitmentConfig for Word {
    type Field = F;
    type ExtField = E;
    const RING_DIMENSION_SCHEDULE: akita_schedules::RingDimensionSchedule =
        fp64::Dense::RING_DIMENSION_SCHEDULE;
    fn decomposition() -> DecompositionParams {
        DecompositionParams {
            log_basis: 3,
            log_commit_bound: 16,
            log_open_bound: Some(64),
        }
    }
    fn ring_challenge_config(
        d: usize,
    ) -> std::result::Result<akita_challenges::SparseChallengeConfig, akita_error::AkitaError> {
        fp64::Dense::ring_challenge_config(d)
    }
    fn sis_modulus_profile() -> akita_params::SisModulusProfileId {
        fp64::Dense::sis_modulus_profile()
    }
    fn opening_basis_range() -> (u32, u32) {
        fp64::Dense::opening_basis_range()
    }
    fn inner_basis_range() -> (u32, u32) {
        fp64::Dense::inner_basis_range()
    }
    fn committed_source_class() -> CommittedSourceClass {
        CommittedSourceClass::BalancedSignedDigit
    }
    fn schedule_family_name() -> &'static str {
        "qwen3_once24_signed16_v1"
    }
}

pub struct Group {
    scheme: AkitaCommitmentScheme<Word>,
    setup: AkitaProverSetup<F>,
    params: GroupCommitPhaseParams,
}
pub struct Secret {
    backend: CpuBackend<F, E>,
    commitment: CommitOutput<F, E>,
}
pub struct Query {
    pub point: Vec<E>,
    pub values: Vec<E>,
}
impl Secret {
    pub fn bytes(&self) -> Vec<u8> {
        self.commitment
            .committed_group
            .rows()
            .coeffs()
            .iter()
            .flat_map(|x| x.to_canonical_u64().to_le_bytes())
            .collect()
    }
}
impl Group {
    fn plan(vars: usize, cols: usize) -> Result<ValidatedScheduleCatalog> {
        let req = GroupedGenerationRequest::new(PolynomialGroupLayout::new(vars, cols), vec![]);
        let key = req.key();
        let def = policy_of::<Word>(CHUNKS);
        let mut policy = def;
        policy.opening_basis_range = (3, 3);
        policy.inner_basis_range = (16, 16);
        let plan = akita_planner::find_schedule(
            &key,
            Word::committed_source_contract()?,
            &req.source_contracts(),
            &policy,
            Word::ring_challenge_config,
        )?;
        let params =
            GroupCommitPhaseParams::try_from_params(key.final_group, &plan.schedule.root.params)?;
        check(
            params.inner.digits.num_digits == 1,
            "expected a single signed plane",
        )?;
        let profile = CommittedGroupBatchProfile {
            final_group: params,
            precommitteds: key.precommitteds,
        };
        let cat = ValidatedScheduleCatalog::try_new(
            Word::schedule_family_name(),
            [(profile, plan.schedule)],
            &def,
            Word::ring_challenge_config,
        )?;
        Ok(cat)
    }
    pub fn catalog() -> Result<Vec<u8>> {
        let mut data = vec![];
        let shapes = std::iter::once((20, 737))
            .chain((14..=20).flat_map(|n| [(n, 451), (n, 394)]))
            .chain((2..=25).map(|b| (18, b * 8)));
        for (n, m) in shapes {
            let bytes = Self::plan(n, m)?.to_artifact_bytes()?;
            eprintln!("schedule {n} {m} {}", bytes.len());
            for k in [n, m, bytes.len()] {
                data.extend(u32::try_from(k)?.to_le_bytes())
            }
            data.extend(bytes);
        }
        Ok(data)
    }
    fn schedule(vars: usize, cols: usize) -> Result<ValidatedScheduleCatalog> {
        let mut bytes = if cols == 1 {
            include_bytes!("../stacks.pack").as_slice()
        } else {
            include_bytes!("../schedules.pack").as_slice()
        };
        while !bytes.is_empty() {
            let mut word =
                || u32::from_le_bytes(bytes.split_off(..4).unwrap().try_into().unwrap()) as usize;
            let (n, m, len) = (word(), word(), word());
            let row = bytes.split_off(..len).unwrap();
            if (n, m) == (vars, cols) {
                return Ok(ValidatedScheduleCatalog::from_artifact_bytes(
                    row,
                    Word::schedule_family_name(),
                    &policy_of::<Word>(CHUNKS),
                    Word::ring_challenge_config,
                )?);
            }
        }
        // Small standalone conformance tests use other public layouts.
        Self::plan(vars, cols)
    }
    pub fn new(vars: usize, cols: usize) -> Result<Self> {
        let cat = Self::schedule(vars, cols)?;
        let req = GroupedGenerationRequest::new(PolynomialGroupLayout::new(vars, cols), vec![]);
        let params = cat.resolve_key(&req.key())?.profiles().final_group;
        check(params.inner.digits.num_digits == 1, "signed plane")?;
        let scheme = AkitaCommitmentScheme::new(TrustedScheduleCatalog::<Word>::new(cat, CHUNKS)?);
        let setup = scheme.setup_prover(vars, cols)?;
        Ok(Self {
            scheme,
            setup,
            params,
        })
    }
    pub fn bytes(&self) -> Result<usize> {
        Ok(8 * self
            .params
            .outer_compression_plan()?
            .terminal_coefficients())
    }
    fn parse(&self, bytes: &[u8]) -> Result<CommittedGroup<F>> {
        Self::parse_for(self.params, bytes)
    }
    fn parse_for(params: GroupCommitPhaseParams, bytes: &[u8]) -> Result<CommittedGroup<F>> {
        let map = params.outer_compression_plan()?;
        check(
            bytes.len() == 8 * map.terminal_coefficients(),
            "commitment length",
        )?;
        let mut v = Vec::with_capacity(bytes.len() / 8);
        for &u in bytes.as_chunks::<8>().0 {
            let x = u64::from_le_bytes(u);
            check(x < P, "noncanonical commitment")?;
            v.push(F::from_u64(x))
        }
        let ring = map
            .maps()
            .last()
            .ok_or("missing compression")?
            .ring_dimension();
        Ok(CommittedGroup::new(
            params,
            Commitment::new(RingVec::from_coeffs_with_ring_dim(v, ring)?),
        )?)
    }
    pub fn commit(&self, tiles: Vec<Vec<i16>>) -> Result<Secret> {
        self.commit_shared(tiles.into_iter().map(std::sync::Arc::new).collect())
    }
    pub fn commit_shared(&self, tiles: Vec<std::sync::Arc<Vec<i16>>>) -> Result<Secret> {
        let n = self.params.group.num_vars();
        let polys = tiles
            .into_iter()
            .enumerate()
            .map(|(i, a)| {
                SignedBlockPoly::shared_i16(a.clone(), n).map(|p| signed::Source(i, p, a))
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        check(
            polys.len() == self.params.group.num_polynomials(),
            "group width",
        )?;
        let backend = CpuBackend::<F, E>::new(self.setup.expanded.clone())?;
        let source = backend.import_source(polys)?;
        let commitment = backend.commit(
            self.scheme.schedules(),
            &source,
            GroupContext::explicit(&self.params),
        )?;
        Ok(Secret {
            backend,
            commitment,
        })
    }
    pub fn open(&self, key: &Secret, query: Query, binding: &[u8]) -> Result<Vec<u8>> {
        let group = &key.commitment;
        let claim =
            PolynomialGroupClaims::new(query.point, query.values, group.committed_group.clone())?;
        let opening = SelectedProverOpeningData::from_committed_claims::<Word>(
            OpeningClaims::from_groups(vec![claim])?,
            vec![group.private_handle.clone()],
            self.scheme.schedules(),
        )?;
        Ok(self.scheme.batched_prove(
            &self.setup,
            opening,
            &key.backend,
            binding,
            BasisMode::Lagrange,
        )?)
    }
    pub fn verify(&self, root: &[u8], query: Query, binding: &[u8], proof: &[u8]) -> Result<()> {
        let committed = self.parse(root)?;
        let claim = PolynomialGroupClaims::new(query.point, query.values, &committed)?;
        let row = self
            .scheme
            .schedules()
            .rows()
            .next()
            .ok_or("missing profile")?;
        let statement =
            GroupBatchStatement::new(row.selection(), OpeningClaims::from_groups(vec![claim])?)?;
        self.scheme
            .verifier(self.scheme.setup_verifier(&self.setup)?)?
            .batched_verify(
                proof,
                binding,
                statement,
                BasisMode::Lagrange,
                SetupPolicy::Check(None),
            )?;
        Ok(())
    }
}
