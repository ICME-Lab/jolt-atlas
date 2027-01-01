//! Direct `akita-pcs` / `akita-verifier` adapter for Atlas signed base-4 witnesses (`[-2, 1]`).

mod config;
mod schedules;

pub use config::{AtlasSigned2, ATLAS_SIGNED2_CHUNKING};
pub use schedules::{schedule_artifacts, AkitaScheduleArtifacts};

use akita_config::{CommitmentConfig, TrustedScheduleCatalog};
use akita_error::AkitaError;
use akita_params::{
    BasisMode, OpeningClaimsLayout, OpeningScheduleSelection, PolynomialGroupLayout,
    ScheduleLookupKey, SetupMode,
};
use akita_serialization::{AkitaDeserialize, AkitaSerialize, Compress, Valid, Validate};
use akita_types::{
    derive_public_matrix_prefix, sample_akita_setup_seed, AkitaExpandedSetup, AkitaSetupDescriptor,
    AkitaVerifierSetup as RawVerifierSetup, CommittedGroup, GroupBatchStatement, OpeningClaims,
    PolynomialGroupClaims, SetupPrefixVerifierRegistry,
};
use akita_verifier::{AkitaVerifier, SetupPolicy};
use atlas_algebra::field::akita::AkitaField;
use rayon::prelude::*;
use std::{
    fmt::{Display, Formatter},
    sync::Arc,
};

#[cfg(feature = "akita")]
use akita_config::SetupRequirements;
#[cfg(feature = "akita")]
use akita_cpu_backend::{
    custom_source::{SignedBlockDecoder, SignedBlockPoly},
    AkitaProverSetup as RawProverSetup, CommitmentHandle, CpuBackend, GroupContext,
};
#[cfg(feature = "akita")]
use akita_pcs::{AkitaCommitmentScheme, SelectedProverOpeningData};

type Native = <AtlasSigned2 as CommitmentConfig>::Field;

/// Errors surfaced at the Atlas–Akita adapter boundary.
#[derive(Debug, Clone)]
pub enum AkitaAdapterError {
    /// Setup or catalog error.
    InvalidSetup(String),
    /// Invalid polynomial layout, opening point, or proof payload.
    InvalidBatch(String),
    /// Akita commitment or verification error.
    Backend(String),
}

impl Display for AkitaAdapterError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidSetup(msg) => write!(f, "Akita setup error: {msg}"),
            Self::InvalidBatch(msg) => write!(f, "invalid Akita batch: {msg}"),
            Self::Backend(msg) => write!(f, "Akita error: {msg}"),
        }
    }
}

impl std::error::Error for AkitaAdapterError {}

impl From<AkitaError> for AkitaAdapterError {
    fn from(error: AkitaError) -> Self {
        Self::Backend(error.to_string())
    }
}

/// Arity of a single packed `AtlasSigned2` super-polynomial.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct GroupLayout {
    num_vars: usize,
}

impl GroupLayout {
    /// Construct the layout for a packed super-polynomial of `num_vars` variables.
    pub fn new(num_vars: usize) -> Result<Self, AkitaAdapterError> {
        if num_vars == 0 || num_vars >= usize::BITS as usize {
            return Err(AkitaAdapterError::InvalidBatch(
                "invalid Akita polynomial arity".into(),
            ));
        }
        Ok(Self { num_vars })
    }

    /// Number of variables in the committed super-polynomial.
    pub fn num_vars(self) -> usize {
        self.num_vars
    }

    /// Convert an Atlas big-endian evaluation point to Akita's little-endian Lagrange point.
    fn native_point(self, point: &[AkitaField]) -> Result<Vec<Native>, AkitaAdapterError> {
        if point.len() != self.num_vars {
            return Err(AkitaAdapterError::InvalidBatch(
                "opening point does not match Akita group arity".into(),
            ));
        }
        Ok(point
            .iter()
            .rev()
            .copied()
            .map(AkitaField::into_native)
            .collect())
    }
}

/// Parameters selecting a single-row Akita setup for one packed super-polynomial group.
#[derive(Clone)]
pub struct AkitaSetupParams {
    num_vars: usize,
    layout_digest: [u8; 32],
    artifacts: Arc<AkitaScheduleArtifacts>,
}

impl AkitaSetupParams {
    /// Create setup parameters for one packed `AtlasSigned2` super-polynomial of `num_vars` vars.
    pub fn signed2(
        num_vars: usize,
        layout_digest: [u8; 32],
        artifacts: Arc<AkitaScheduleArtifacts>,
    ) -> Self {
        Self {
            num_vars,
            layout_digest,
            artifacts,
        }
    }

    /// The committed super-polynomial arity.
    pub fn num_vars(&self) -> usize {
        self.num_vars
    }

    /// The domain-separating layout digest.
    pub fn layout_digest(&self) -> [u8; 32] {
        self.layout_digest
    }
}

/// Commitment to one packed `AtlasSigned2` super-polynomial.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AkitaCommitment {
    layout_digest: [u8; 32],
    num_vars: usize,
    inner: CommittedGroup<Native>,
}

impl AkitaCommitment {
    /// The layout digest bound to this commitment.
    pub fn layout_digest(&self) -> [u8; 32] {
        self.layout_digest
    }

    /// Number of variables of the committed polynomial.
    pub fn num_vars(&self) -> usize {
        self.num_vars
    }

    /// Encode this commitment with an explicit frame length header.
    pub fn encode(&self) -> Result<Vec<u8>, AkitaAdapterError> {
        let mut payload = Vec::new();
        self.inner
            .serialize_compressed(&mut payload)
            .map_err(|e| AkitaAdapterError::InvalidBatch(e.to_string()))?;
        let payload_len = u32::try_from(payload.len())
            .map_err(|_| AkitaAdapterError::InvalidBatch("Akita commitment too large".into()))?;
        let num_vars = u32::try_from(self.num_vars)
            .map_err(|_| AkitaAdapterError::InvalidBatch("invalid Akita arity".into()))?;
        let mut out = Vec::with_capacity(32 + 4 + 4 + payload.len());
        out.extend_from_slice(&self.layout_digest);
        out.extend_from_slice(&num_vars.to_le_bytes());
        out.extend_from_slice(&payload_len.to_le_bytes());
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Decode one length-framed commitment from the front of `bytes`, returning `(commitment, used)`.
    pub fn decode_framed(bytes: &[u8]) -> Result<(Self, usize), AkitaAdapterError> {
        let Some((digest_bytes, rest)) = bytes.split_at_checked(32) else {
            return Err(AkitaAdapterError::InvalidBatch(
                "truncated Akita commitment digest".into(),
            ));
        };
        let Some((vars_bytes, rest)) = rest.split_at_checked(4) else {
            return Err(AkitaAdapterError::InvalidBatch(
                "truncated Akita commitment arity".into(),
            ));
        };
        let Some((len_bytes, rest)) = rest.split_at_checked(4) else {
            return Err(AkitaAdapterError::InvalidBatch(
                "truncated Akita commitment length".into(),
            ));
        };
        let mut layout_digest = [0u8; 32];
        layout_digest.copy_from_slice(digest_bytes);
        let num_vars =
            u32::from_le_bytes([vars_bytes[0], vars_bytes[1], vars_bytes[2], vars_bytes[3]])
                as usize;
        let payload_len =
            u32::from_le_bytes([len_bytes[0], len_bytes[1], len_bytes[2], len_bytes[3]]) as usize;
        let Some((payload, _)) = rest.split_at_checked(payload_len) else {
            return Err(AkitaAdapterError::InvalidBatch(
                "truncated Akita commitment payload".into(),
            ));
        };
        let mut cursor = payload;
        let inner = CommittedGroup::<Native>::deserialize_with_mode(
            &mut cursor,
            Compress::Yes,
            Validate::Yes,
            &(),
        )
        .map_err(|e| AkitaAdapterError::InvalidBatch(e.to_string()))?;
        if !cursor.is_empty() {
            return Err(AkitaAdapterError::InvalidBatch(
                "trailing bytes inside Akita commitment frame".into(),
            ));
        }
        Ok((
            Self {
                layout_digest,
                num_vars,
                inner,
            },
            40 + payload_len,
        ))
    }
}

/// Serialized Akita opening proof for one packed super-polynomial.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AkitaBatchProof {
    layout_digest: [u8; 32],
    bytes: Vec<u8>,
}

impl AkitaBatchProof {
    /// The layout digest bound to this proof.
    pub fn layout_digest(&self) -> [u8; 32] {
        self.layout_digest
    }

    /// Encode this opening proof with an explicit length prefix.
    pub fn encode(&self) -> Result<Vec<u8>, AkitaAdapterError> {
        let len = u32::try_from(self.bytes.len())
            .map_err(|_| AkitaAdapterError::InvalidBatch("Akita proof too large".into()))?;
        let mut out = Vec::with_capacity(32 + 4 + self.bytes.len());
        out.extend_from_slice(&self.layout_digest);
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&self.bytes);
        Ok(out)
    }

    /// Decode an opening proof, rejecting truncated or trailing bytes.
    pub fn decode_exact(bytes: &[u8]) -> Result<Self, AkitaAdapterError> {
        let Some((digest_bytes, rest)) = bytes.split_at_checked(32) else {
            return Err(AkitaAdapterError::InvalidBatch(
                "truncated Akita proof digest".into(),
            ));
        };
        let Some((len_bytes, payload)) = rest.split_at_checked(4) else {
            return Err(AkitaAdapterError::InvalidBatch(
                "truncated Akita proof length".into(),
            ));
        };
        let len =
            u32::from_le_bytes([len_bytes[0], len_bytes[1], len_bytes[2], len_bytes[3]]) as usize;
        if payload.len() != len {
            return Err(AkitaAdapterError::InvalidBatch(
                "Akita proof length does not match frame".into(),
            ));
        }
        let mut layout_digest = [0u8; 32];
        layout_digest.copy_from_slice(digest_bytes);
        Ok(Self {
            layout_digest,
            bytes: payload.to_vec(),
        })
    }
}

/// Precomputed verifier state for one packed `AtlasSigned2` super-polynomial.
pub struct AkitaVerifierSetup {
    num_vars: usize,
    layout_digest: [u8; 32],
    selection: OpeningScheduleSelection,
    verifier: AkitaVerifier<AtlasSigned2>,
}

/// Extract a single-row catalog for `num_vars` so setup only allocates matrices for that row.
fn single_row_catalog(
    artifacts: &AkitaScheduleArtifacts,
    num_vars: usize,
) -> Result<
    (
        TrustedScheduleCatalog<AtlasSigned2>,
        OpeningScheduleSelection,
    ),
    AkitaAdapterError,
> {
    let layout = PolynomialGroupLayout::singleton(num_vars);
    let key = ScheduleLookupKey::single(layout);
    let row = artifacts
        .catalog()
        .resolve_key(&key)
        .map_err(AkitaAdapterError::from)?;
    let selection = row.selection();
    let policy = akita_config::policy_of::<AtlasSigned2>(ATLAS_SIGNED2_CHUNKING);
    let single = akita_schedules::ValidatedScheduleCatalog::try_new(
        AtlasSigned2::schedule_family_name(),
        vec![(row.profiles().clone(), row.schedule().clone())],
        &policy,
        AtlasSigned2::ring_challenge_config,
    )
    .map_err(AkitaAdapterError::from)?;
    let catalog = TrustedScheduleCatalog::<AtlasSigned2>::new(single, ATLAS_SIGNED2_CHUNKING)
        .map_err(AkitaAdapterError::from)?;
    Ok((catalog, selection))
}

fn build_verifier_setup(
    params: &AkitaSetupParams,
) -> Result<AkitaVerifierSetup, AkitaAdapterError> {
    let (catalog, selection) = single_row_catalog(&params.artifacts, params.num_vars)?;
    let layout = PolynomialGroupLayout::singleton(params.num_vars);
    let key = ScheduleLookupKey::single(layout);
    let row = catalog.resolve_key(&key).map_err(AkitaAdapterError::from)?;
    let root_layout =
        OpeningClaimsLayout::new(params.num_vars, 1).map_err(AkitaAdapterError::from)?;
    let capacity = akita_params::verifier_setup_matrix_capacity_for_schedule(
        row.schedule(),
        &root_layout,
        SetupMode::Check,
    )
    .map_err(AkitaAdapterError::from)?;
    let seed = sample_akita_setup_seed();
    let descriptor = AkitaSetupDescriptor {
        max_num_vars: params.num_vars,
        max_num_batched_polys: 1,
        num_field_elements: capacity.num_field_elements,
        setup_seed: seed.clone(),
    };
    descriptor
        .check()
        .map_err(|e| AkitaAdapterError::InvalidSetup(e.to_string()))?;
    let matrix = derive_public_matrix_prefix::<Native>(capacity.num_field_elements, &seed);
    let expanded =
        Arc::new(AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(descriptor, matrix));
    let prefix_slots = SetupPrefixVerifierRegistry::new(seed);
    let raw =
        RawVerifierSetup::from_parts(expanded, prefix_slots).map_err(AkitaAdapterError::from)?;
    let verifier = AkitaVerifier::new(raw, catalog).map_err(AkitaAdapterError::from)?;
    Ok(AkitaVerifierSetup {
        num_vars: params.num_vars,
        layout_digest: params.layout_digest,
        selection,
        verifier,
    })
}

/// Precomputed prover state (expanded matrix + prepared CPU backend) for one super-polynomial.
#[cfg(feature = "akita")]
pub struct AkitaProverSetup {
    num_vars: usize,
    layout_digest: [u8; 32],
    scheme: AkitaCommitmentScheme<AtlasSigned2>,
    setup: RawProverSetup<Native>,
    backend: CpuBackend<Native, Native>,
}

/// Opaque prover commitment hint retained between `commit` and `prove_opening`.
#[cfg(feature = "akita")]
pub struct AkitaProverHint {
    handle: CommitmentHandle<Native, Native>,
}

/// Entry points for deriving Akita prover and verifier setups.
pub struct AkitaScheme;

impl AkitaScheme {
    /// Build a verifier-only setup without requiring prover crates or prover matrix capacity.
    pub fn verifier_setup_from_params(
        params: &AkitaSetupParams,
    ) -> Result<AkitaVerifierSetup, AkitaAdapterError> {
        build_verifier_setup(params)
    }

    /// Build both prover and verifier setups from a single matrix expansion.
    #[cfg(feature = "akita")]
    pub fn setup(
        params: AkitaSetupParams,
    ) -> Result<(AkitaProverSetup, AkitaVerifierSetup), AkitaAdapterError> {
        let (catalog, selection) = single_row_catalog(&params.artifacts, params.num_vars)?;
        let scheme = AkitaCommitmentScheme::<AtlasSigned2>::new(catalog.clone());
        let requirements =
            SetupRequirements::from_catalog::<AtlasSigned2>(&catalog, params.num_vars, 1)
                .map_err(AkitaAdapterError::from)?;
        let setup = akita_pcs::new_prover_setup::<Native>(&requirements)
            .map_err(AkitaAdapterError::from)?;
        let backend = CpuBackend::<Native, Native>::new(setup.expanded.clone())
            .map_err(AkitaAdapterError::from)?;
        let layout = PolynomialGroupLayout::singleton(params.num_vars);
        let row = catalog
            .resolve_key(&ScheduleLookupKey::single(layout))
            .map_err(AkitaAdapterError::from)?;
        let root_layout =
            OpeningClaimsLayout::new(params.num_vars, 1).map_err(AkitaAdapterError::from)?;
        let raw_verifier_setup = scheme
            .setup_verifier_for_schedule(&setup, row.schedule(), &root_layout)
            .map_err(AkitaAdapterError::from)?;
        let verifier = scheme
            .verifier(raw_verifier_setup)
            .map_err(AkitaAdapterError::from)?;
        let prover_setup = AkitaProverSetup {
            num_vars: params.num_vars,
            layout_digest: params.layout_digest,
            scheme,
            setup,
            backend,
        };
        let verifier_setup = AkitaVerifierSetup {
            num_vars: params.num_vars,
            layout_digest: params.layout_digest,
            selection,
            verifier,
        };
        Ok((prover_setup, verifier_setup))
    }
}

fn opening_session(tag: &[u8], layout_digest: &[u8; 32], seed: &[u8; 32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(tag.len() + 64);
    out.extend_from_slice(tag);
    out.extend_from_slice(layout_digest);
    out.extend_from_slice(seed);
    out
}

/// Zero-copy decoder sharing an `Arc<Vec<i8>>` witness prefix with `akita-cpu-backend`.
#[cfg(feature = "akita")]
struct ArcI8Decoder {
    coeffs: Arc<Vec<i8>>,
    live_len: usize,
    extrema: (i8, i8),
}

#[cfg(feature = "akita")]
impl SignedBlockDecoder for ArcI8Decoder {
    fn decode_i8(&self, start: usize, out: &mut [i8]) {
        let avail = self.live_len.saturating_sub(start).min(out.len());
        if avail > 0 {
            out[..avail].copy_from_slice(&self.coeffs[start..start + avail]);
        }
        if avail < out.len() {
            out[avail..].fill(0);
        }
    }

    fn exact_extrema_i8(&self, len: usize) -> Option<(i8, i8)> {
        (len == self.live_len).then_some(self.extrema)
    }
}

/// A single packed `AtlasSigned2` super-polynomial with coefficients in `[-2, 1]`.
#[cfg(feature = "akita")]
pub struct Group {
    layout: GroupLayout,
    poly: SignedBlockPoly,
}

#[cfg(feature = "akita")]
impl Group {
    /// Construct a single-polynomial signed group directly from `i8` values in `[-2, 1]`.
    pub fn from_signed_i8(coeffs: Vec<i8>) -> Result<Self, AkitaAdapterError> {
        if coeffs.is_empty() || !coeffs.len().is_power_of_two() {
            return Err(AkitaAdapterError::InvalidBatch(
                "signed group length must be a power of two".into(),
            ));
        }
        let num_vars = coeffs.len().ilog2() as usize;
        let layout = GroupLayout::new(num_vars)?;
        let poly = SignedBlockPoly::i8(coeffs, num_vars).map_err(AkitaAdapterError::from)?;
        Ok(Self { layout, poly })
    }

    /// Construct a single-polynomial signed group backed by a shared `Arc<Vec<i8>>` prefix of
    /// length `live_len <= 2^num_vars`, zero-extended to `2^num_vars` without cloning.
    pub fn from_signed_arc(
        coeffs: Arc<Vec<i8>>,
        live_len: usize,
        num_vars: usize,
        extrema: (i8, i8),
    ) -> Result<Self, AkitaAdapterError> {
        let layout = GroupLayout::new(num_vars)?;
        let domain = 1usize
            .checked_shl(num_vars as u32)
            .ok_or_else(|| AkitaAdapterError::InvalidBatch("Akita arity overflow".into()))?;
        if live_len > domain || live_len > coeffs.len() {
            return Err(AkitaAdapterError::InvalidBatch(
                "signed group live prefix exceeds domain or backing buffer".into(),
            ));
        }
        let decoder = Arc::new(ArcI8Decoder {
            coeffs,
            live_len,
            extrema,
        });
        let poly = SignedBlockPoly::decoded_i8(decoder, live_len, num_vars)
            .map_err(AkitaAdapterError::from)?;
        Ok(Self { layout, poly })
    }

    /// The arity layout of this packed group.
    pub fn layout(&self) -> GroupLayout {
        self.layout
    }

    /// Commit to this super-polynomial using the precomputed `setup`.
    pub fn commit(
        self,
        setup: &AkitaProverSetup,
    ) -> Result<(AkitaCommitment, AkitaProverHint), AkitaAdapterError> {
        if setup.num_vars != self.layout.num_vars {
            return Err(AkitaAdapterError::InvalidBatch(
                "Akita setup arity does not match group".into(),
            ));
        }
        let imported = setup
            .backend
            .import_source(vec![self.poly])
            .map_err(AkitaAdapterError::from)?;
        let output = setup
            .backend
            .commit(
                setup.scheme.schedules(),
                &imported,
                GroupContext::scheduler_without_precommitted_groups(),
            )
            .map_err(AkitaAdapterError::from)?;
        Ok((
            AkitaCommitment {
                layout_digest: setup.layout_digest,
                num_vars: self.layout.num_vars,
                inner: output.committed_group,
            },
            AkitaProverHint {
                handle: output.private_handle,
            },
        ))
    }
}

/// Produce an opening proof for one committed super-polynomial at `point` (Atlas big-endian).
#[cfg(feature = "akita")]
#[allow(clippy::too_many_arguments)]
pub fn prove_opening(
    setup: &AkitaProverSetup,
    layout: GroupLayout,
    commitment: &AkitaCommitment,
    hint: AkitaProverHint,
    point: &[AkitaField],
    evaluation: AkitaField,
    tag: &[u8],
    seed: &[u8; 32],
) -> Result<AkitaBatchProof, AkitaAdapterError> {
    if commitment.num_vars != layout.num_vars
        || commitment.num_vars != setup.num_vars
        || commitment.layout_digest != setup.layout_digest
    {
        return Err(AkitaAdapterError::InvalidBatch(
            "commitment does not match Akita prover setup".into(),
        ));
    }
    let native_point = layout.native_point(point)?;
    let group = PolynomialGroupClaims::new(
        native_point,
        vec![evaluation.into_native()],
        commitment.inner.clone(),
    )
    .map_err(AkitaAdapterError::from)?;
    let claims = OpeningClaims::from_groups(vec![group]).map_err(AkitaAdapterError::from)?;
    let data = SelectedProverOpeningData::from_committed_claims::<AtlasSigned2>(
        claims,
        vec![hint.handle],
        setup.scheme.schedules(),
    )
    .map_err(AkitaAdapterError::from)?;
    let session = opening_session(tag, &setup.layout_digest, seed);
    let bytes = setup
        .scheme
        .batched_prove(
            &setup.setup,
            data,
            &setup.backend,
            &session,
            BasisMode::Lagrange,
        )
        .map_err(AkitaAdapterError::from)?;
    Ok(AkitaBatchProof {
        layout_digest: setup.layout_digest,
        bytes,
    })
}

/// Verify an opening proof for one committed super-polynomial at `point` (Atlas big-endian).
#[allow(clippy::too_many_arguments)]
pub fn verify_opening(
    setup: &AkitaVerifierSetup,
    layout: GroupLayout,
    commitment: &AkitaCommitment,
    point: &[AkitaField],
    evaluation: AkitaField,
    proof: &AkitaBatchProof,
    tag: &[u8],
    seed: &[u8; 32],
) -> Result<(), AkitaAdapterError> {
    if commitment.num_vars != layout.num_vars
        || commitment.num_vars != setup.num_vars
        || commitment.layout_digest != setup.layout_digest
        || proof.layout_digest != setup.layout_digest
    {
        return Err(AkitaAdapterError::InvalidBatch(
            "commitment or proof does not match Akita verifier setup".into(),
        ));
    }
    let native_point = layout.native_point(point)?;
    let group = PolynomialGroupClaims::new(
        native_point,
        vec![evaluation.into_native()],
        &commitment.inner,
    )
    .map_err(AkitaAdapterError::from)?;
    let claims = OpeningClaims::from_groups(vec![group]).map_err(AkitaAdapterError::from)?;
    let statement =
        GroupBatchStatement::new(setup.selection, claims).map_err(AkitaAdapterError::from)?;
    let session = opening_session(tag, &setup.layout_digest, seed);
    setup
        .verifier
        .batched_verify(
            &proof.bytes,
            &session,
            statement,
            BasisMode::Lagrange,
            SetupPolicy::Check(None),
        )
        .map_err(AkitaAdapterError::from)
}

/// Inputs for verifying one independent Akita group opening.
pub struct OpeningVerification<'a> {
    /// Verifier setup for this group's shape.
    pub setup: &'a AkitaVerifierSetup,
    /// Group layout.
    pub layout: GroupLayout,
    /// Group commitment.
    pub commitment: &'a AkitaCommitment,
    /// Opening point in Atlas big-endian coordinate order.
    pub point: &'a [AkitaField],
    /// Claimed evaluation at `point`.
    pub evaluation: AkitaField,
    /// Opening proof.
    pub proof: &'a AkitaBatchProof,
    /// Transcript seed bound to the outer Fiat-Shamir state.
    pub seed: [u8; 32],
}

/// Verify one or more independent Akita openings, in parallel when there are multiple groups.
pub fn verify_openings(
    tag: &[u8],
    tasks: &[OpeningVerification<'_>],
) -> Result<(), AkitaAdapterError> {
    let verify_one = |task: &OpeningVerification<'_>| -> Result<(), AkitaAdapterError> {
        verify_opening(
            task.setup,
            task.layout,
            task.commitment,
            task.point,
            task.evaluation,
            task.proof,
            tag,
            &task.seed,
        )
    };
    if tasks.len() <= 1 {
        tasks.iter().try_for_each(verify_one)
    } else {
        tasks.par_iter().try_for_each(verify_one)
    }
}

#[cfg(all(test, feature = "akita"))]
mod tests;
