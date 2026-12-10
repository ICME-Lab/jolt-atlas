//! Public transcript-grinding policy and canonical replay plan.

use crate::OpeningMethod;
use crate::descriptor_bytes::digest_descriptor_bytes;
use akita_error::AkitaError;
use akita_transcript::nonce_max_bytes;

mod challenge_order;
pub use akita_transcript::{
    GRINDING_CHECK_BYTES, GRINDING_LITTLE_ENDIAN_BIT_ORDER, GRINDING_NONCE_SLACK_BITS,
    MAX_GRINDING_BITS,
};
pub use challenge_order::ChallengeFieldOrder;

/// Target work factor for every grinding-priced Fiat-Shamir query.
pub const TRANSCRIPT_SECURITY_BITS: u16 = 128;
const _: () = assert!(TRANSCRIPT_SECURITY_BITS as u32 == jolt_transcript::SECURITY_BITS);
/// Packed width of the existing fold-response search nonce.
pub const FOLD_RESPONSE_NONCE_BITS: u8 = 12;
/// Exclusive upper bound for the existing fold-response search.
pub const FOLD_RESPONSE_ATTEMPTS: u32 = 1 << FOLD_RESPONSE_NONCE_BITS;
/// Transcript-grinding binding encoding revision.
pub const GRINDING_ENCODING_VERSION: u16 = 5;
/// Query catalog and loss-policy revision.
pub const GRINDING_QUERY_POLICY_REVISION: u16 = 5;
/// Fold-challenge oracle revision: one decoded message per group.
pub const FOLD_COORDINATE_ORACLE_REVISION: u16 = 2;
/// Largest setup-claim collection one batch may carry.
///
/// A batch folded into an enclosing proof is priced at this bound, because
/// the public plan is fixed before the collection's size is known.
pub const MAX_SETUP_BATCH_CLAIMS: usize = 1 << 16;
/// Exclusive upper bound on expanded transcript queries in a complete plan.
///
/// This preserves the existing accepted set: a plan must contain fewer than
/// `u32::MAX` expanded queries.
pub const TRANSCRIPT_GRINDING_QUERY_LIMIT: u64 = u32::MAX as u64;

const GRINDING_PLAN_DOMAIN: &[u8] = b"akita/grinding-plan/v1";
const GRINDING_POLICY_BYTES: usize = 17;

fn active_grinding_policy_bytes() -> [u8; GRINDING_POLICY_BYTES] {
    let mut out = [0u8; GRINDING_POLICY_BYTES];
    out[0..2].copy_from_slice(&GRINDING_ENCODING_VERSION.to_le_bytes());
    out[2..4].copy_from_slice(&TRANSCRIPT_SECURITY_BITS.to_le_bytes());
    out[4] = GRINDING_NONCE_SLACK_BITS;
    out[5] = MAX_GRINDING_BITS;
    out[6] = GRINDING_CHECK_BYTES;
    out[7] = GRINDING_LITTLE_ENDIAN_BIT_ORDER;
    out[8] = FOLD_RESPONSE_NONCE_BITS;
    out[9..13].copy_from_slice(&FOLD_RESPONSE_ATTEMPTS.to_le_bytes());
    out[13..15].copy_from_slice(&GRINDING_QUERY_POLICY_REVISION.to_le_bytes());
    out[15..17].copy_from_slice(&FOLD_COORDINATE_ORACLE_REVISION.to_le_bytes());
    out
}

/// Security role of one ordered plan run.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum GrindingQueryKind {
    /// Public proof-of-work before a Fiat-Shamir challenge.
    ProofOfWork,
    /// Existing bounded response rejection search.
    FoldResponse,
    /// One sparse fold group message, decoded into all of its challenges.
    FoldChallengeGroup,
    /// Proof of work before a fold's group messages, priced against the
    /// fold's sparse challenge set rather than the plan's field.
    FoldChallengeWork,
}

/// Sumcheck family used in a fixed-width site payload.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum SumcheckProtocol {
    ExtensionOpeningReduction,
    Stage1,
    PhysicalL2,
    Stage2,
    Stage3,
    SetupBatch,
}

impl SumcheckProtocol {
    /// Canonical protocol discriminator stored in sumcheck site identities.
    #[must_use]
    pub const fn tag(self) -> u32 {
        match self {
            Self::ExtensionOpeningReduction => 0,
            Self::Stage1 => 1,
            Self::PhysicalL2 => 2,
            Self::Stage2 => 3,
            Self::Stage3 => 4,
            Self::SetupBatch => 5,
        }
    }

    /// Decode a canonical sumcheck protocol discriminator.
    #[must_use]
    pub const fn from_tag(tag: u32) -> Option<Self> {
        match tag {
            0 => Some(Self::ExtensionOpeningReduction),
            1 => Some(Self::Stage1),
            2 => Some(Self::PhysicalL2),
            3 => Some(Self::Stage2),
            4 => Some(Self::Stage3),
            5 => Some(Self::SetupBatch),
            _ => None,
        }
    }
}

/// Fixed-width logical query identity in verifier replay order.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum GrindingSite {
    EvaluationBatch {
        level: u32,
    },
    ExtensionOpeningPoint {
        level: u32,
    },
    ExtensionOpeningClaimBatch {
        level: u32,
    },
    SumcheckRound {
        protocol: SumcheckProtocol,
        level: u32,
        stage: u32,
        round: u32,
    },
    FoldResponse {
        level: u32,
    },
    FoldChallengeGroup {
        level: u32,
        group: u32,
    },
    /// Proof of work protecting every fold-challenge message of one fold.
    FoldChallengeWork {
        level: u32,
    },
    RingSwitchAlpha {
        level: u32,
    },
    Tau0Point {
        level: u32,
    },
    Tau1Point {
        level: u32,
    },
    Stage1InterstageBatch {
        level: u32,
        stage: u32,
    },
    L2SubclaimBatch {
        level: u32,
    },
    L2NormMerge {
        level: u32,
    },
    L2VirtualBatch {
        level: u32,
    },
    CompressionBinary {
        level: u32,
    },
    Stage2Batch {
        level: u32,
    },
    /// Independent coefficients batching one setup-claim collection.
    SetupBatch {
        level: u32,
    },
}

impl GrindingSite {
    pub fn site_id(self, detail: u32) -> akita_transcript::ProtocolSiteId {
        let mut site = akita_transcript::ProtocolSiteId {
            detail,
            ..akita_transcript::ProtocolSiteId::default()
        };
        match self {
            Self::EvaluationBatch { level } => {
                site.family = 100;
                site.level = level;
            }
            Self::ExtensionOpeningPoint { level } => {
                site.family = 101;
                site.level = level;
            }
            Self::ExtensionOpeningClaimBatch { level } => {
                site.family = 102;
                site.level = level;
            }
            Self::SumcheckRound {
                protocol,
                level,
                stage,
                round,
            } => {
                site.family = 103;
                site.invocation = protocol.tag();
                site.level = level;
                site.stage = stage;
                site.round = round;
            }
            Self::FoldResponse { level } => {
                site.family = 104;
                site.level = level;
            }
            Self::FoldChallengeGroup { level, group } => {
                site.family = 105;
                site.level = level;
                site.group = group;
            }
            Self::RingSwitchAlpha { level } => {
                site.family = 106;
                site.level = level;
            }
            Self::Tau0Point { level } => {
                site.family = 107;
                site.level = level;
            }
            Self::Tau1Point { level } => {
                site.family = 108;
                site.level = level;
            }
            Self::Stage1InterstageBatch { level, stage } => {
                site.family = 109;
                site.level = level;
                site.stage = stage;
            }
            Self::L2SubclaimBatch { level } => {
                site.family = 110;
                site.level = level;
            }
            Self::L2NormMerge { level } => {
                site.family = 111;
                site.level = level;
            }
            Self::L2VirtualBatch { level } => {
                site.family = 112;
                site.level = level;
            }
            Self::CompressionBinary { level } => {
                site.family = 113;
                site.level = level;
            }
            Self::Stage2Batch { level } => {
                site.family = 114;
                site.level = level;
            }
            Self::FoldChallengeWork { level } => {
                site.family = 115;
                site.level = level;
            }
            Self::SetupBatch { level } => {
                site.family = 116;
                site.level = level;
            }
        }
        site
    }

    /// Security role determined by this logical site.
    #[must_use]
    pub const fn kind(self) -> GrindingQueryKind {
        match self {
            Self::FoldResponse { .. } => GrindingQueryKind::FoldResponse,
            Self::FoldChallengeGroup { .. } => GrindingQueryKind::FoldChallengeGroup,
            Self::FoldChallengeWork { .. } => GrindingQueryKind::FoldChallengeWork,
            _ => GrindingQueryKind::ProofOfWork,
        }
    }

    /// Fold level containing this logical query.
    #[must_use]
    pub const fn level(self) -> u32 {
        match self {
            Self::EvaluationBatch { level }
            | Self::ExtensionOpeningPoint { level }
            | Self::ExtensionOpeningClaimBatch { level }
            | Self::SumcheckRound { level, .. }
            | Self::FoldResponse { level }
            | Self::FoldChallengeGroup { level, .. }
            | Self::RingSwitchAlpha { level }
            | Self::Tau0Point { level }
            | Self::Tau1Point { level }
            | Self::Stage1InterstageBatch { level, .. }
            | Self::L2SubclaimBatch { level }
            | Self::L2NormMerge { level }
            | Self::L2VirtualBatch { level }
            | Self::CompressionBinary { level }
            | Self::Stage2Batch { level }
            | Self::FoldChallengeWork { level }
            | Self::SetupBatch { level } => level,
        }
    }

    fn validate(self) -> Result<(), AkitaError> {
        let invalid = match self {
            Self::SumcheckRound {
                level,
                stage,
                round,
                ..
            } => level == u32::MAX || stage == u32::MAX || round == u32::MAX,
            Self::EvaluationBatch { level }
            | Self::ExtensionOpeningPoint { level }
            | Self::ExtensionOpeningClaimBatch { level }
            | Self::FoldResponse { level }
            | Self::RingSwitchAlpha { level }
            | Self::Tau0Point { level }
            | Self::Tau1Point { level }
            | Self::L2SubclaimBatch { level }
            | Self::L2NormMerge { level }
            | Self::L2VirtualBatch { level }
            | Self::CompressionBinary { level }
            | Self::Stage2Batch { level }
            | Self::FoldChallengeWork { level }
            | Self::SetupBatch { level } => level == u32::MAX,
            Self::FoldChallengeGroup { level, group } => level == u32::MAX || group == u32::MAX,
            Self::Stage1InterstageBatch { level, stage } => level == u32::MAX || stage == u32::MAX,
        };
        if invalid {
            return Err(AkitaError::InvalidSetup(
                "grinding site uses a reserved u32 sentinel".into(),
            ));
        }
        Ok(())
    }

    fn append_canonical_bytes(self, out: &mut Vec<u8>) {
        match self {
            Self::EvaluationBatch { level } => {
                out.push(0);
                push_u32(out, level);
            }
            Self::ExtensionOpeningPoint { level } => {
                out.push(1);
                push_u32(out, level);
            }
            Self::ExtensionOpeningClaimBatch { level } => {
                out.push(2);
                push_u32(out, level);
            }
            Self::SumcheckRound {
                protocol,
                level,
                stage,
                round,
            } => {
                out.push(3);
                push_u32(out, protocol.tag());
                push_u32(out, level);
                push_u32(out, stage);
                push_u32(out, round);
            }
            Self::FoldResponse { level } => {
                out.push(4);
                push_u32(out, level);
            }
            Self::FoldChallengeGroup { level, group } => {
                out.push(5);
                push_u32(out, level);
                push_u32(out, group);
            }
            Self::RingSwitchAlpha { level } => {
                out.push(6);
                push_u32(out, level);
            }
            Self::Tau0Point { level } => {
                out.push(7);
                push_u32(out, level);
            }
            Self::Tau1Point { level } => {
                out.push(8);
                push_u32(out, level);
            }
            Self::Stage1InterstageBatch { level, stage } => {
                out.push(9);
                push_u32(out, level);
                push_u32(out, stage);
            }
            Self::L2SubclaimBatch { level } => {
                out.push(10);
                push_u32(out, level);
            }
            Self::L2NormMerge { level } => {
                out.push(11);
                push_u32(out, level);
            }
            Self::L2VirtualBatch { level } => {
                out.push(12);
                push_u32(out, level);
            }
            Self::CompressionBinary { level } => {
                out.push(13);
                push_u32(out, level);
            }
            Self::Stage2Batch { level } => {
                out.push(14);
                push_u32(out, level);
            }
            Self::FoldChallengeWork { level } => {
                out.push(15);
                push_u32(out, level);
            }
            Self::SetupBatch { level } => {
                out.push(16);
                push_u32(out, level);
            }
        }
    }
}

/// One compact plan run in protocol replay order.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct GrindingRun {
    site: GrindingSite,
    loss_factor: u64,
    grind_bits: u8,
    nonce_bits: u8,
    multiplicity: u64,
    /// `log2` size of a fold proof of work's sparse challenge set; zero for
    /// every other run, which the plan's field order prices.
    challenge_set_bits: u32,
}

impl GrindingRun {
    /// Logical replay site.
    #[must_use]
    pub const fn site(self) -> GrindingSite {
        self.site
    }

    /// Security role of this run.
    #[must_use]
    pub const fn kind(self) -> GrindingQueryKind {
        self.site.kind()
    }

    /// Conditional bad set loss factor, or zero for a non proof of work run.
    #[must_use]
    pub const fn loss_factor(self) -> u64 {
        self.loss_factor
    }

    /// Public proof of work target in low zero bits.
    #[must_use]
    pub const fn grind_bits(self) -> u8 {
        self.grind_bits
    }

    /// Packed value width consumed by each expanded entry.
    #[must_use]
    pub const fn nonce_bits(self) -> u8 {
        self.nonce_bits
    }

    /// Number of logical entries represented by this compact run.
    #[must_use]
    pub const fn multiplicity(self) -> u64 {
        self.multiplicity
    }

    /// `log2` size of the sparse challenge set a fold proof of work is priced
    /// against, or zero for any other run.
    #[must_use]
    pub const fn challenge_set_bits(self) -> u32 {
        self.challenge_set_bits
    }

    /// Most canonical bytes the nonces of all this run's entries take in the
    /// proof.
    pub fn nonce_max_bytes(self) -> Result<usize, AkitaError> {
        usize::try_from(self.multiplicity)
            .ok()
            .and_then(|multiplicity| nonce_max_bytes(self.nonce_bits).checked_mul(multiplicity))
            .ok_or_else(|| {
                AkitaError::InvalidSetup("native grinding nonce byte count overflow".into())
            })
    }

    /// Construct one proof-of-work site priced against an exact challenge order.
    pub fn proof_of_work(
        site: GrindingSite,
        loss_factor: u64,
        challenge_order: ChallengeFieldOrder,
    ) -> Result<Self, AkitaError> {
        if !matches!(site.kind(), GrindingQueryKind::ProofOfWork) {
            return Err(AkitaError::InvalidSetup(
                "special grinding sites cannot be proof-of-work runs".into(),
            ));
        }
        let grind_bits = challenge_order.grind_bits(loss_factor)?;
        Ok(Self {
            site,
            loss_factor,
            grind_bits,
            nonce_bits: pow_nonce_bits(grind_bits)?,
            multiplicity: 1,
            challenge_set_bits: 0,
        })
    }

    /// Construct the proof of work that protects every challenge message of
    /// fold `level`: `challenges` sparse challenges in total, each uniform on
    /// a set of at least `2^challenge_set_bits` elements.
    pub fn fold_challenge_work(
        level: u32,
        challenges: u64,
        challenge_set_bits: u32,
    ) -> Result<Self, AkitaError> {
        let grind_bits =
            ChallengeFieldOrder::from_full_capacity(challenge_set_bits)?.grind_bits(challenges)?;
        Ok(Self {
            site: GrindingSite::FoldChallengeWork { level },
            loss_factor: challenges,
            grind_bits,
            nonce_bits: pow_nonce_bits(grind_bits)?,
            multiplicity: 1,
            challenge_set_bits,
        })
    }

    /// Construct the existing one-per-fold response search entry.
    #[must_use]
    pub const fn fold_response(level: u32) -> Self {
        Self {
            site: GrindingSite::FoldResponse { level },
            loss_factor: 0,
            grind_bits: 0,
            nonce_bits: FOLD_RESPONSE_NONCE_BITS,
            multiplicity: 1,
            challenge_set_bits: 0,
        }
    }

    /// Construct one zero-width group message run covering its challenges.
    pub fn fold_challenge_group(
        level: u32,
        group: u32,
        coordinate_count: u64,
    ) -> Result<Self, AkitaError> {
        Ok(Self {
            site: GrindingSite::FoldChallengeGroup { level, group },
            loss_factor: 0,
            grind_bits: 0,
            nonce_bits: 0,
            multiplicity: coordinate_count.checked_add(1).ok_or_else(|| {
                AkitaError::InvalidSetup("fold challenge query count overflow".into())
            })?,
            challenge_set_bits: 0,
        })
    }

    /// Number of challenges decoded from a fold challenge group's message.
    #[must_use]
    pub const fn fold_coordinate_count(self) -> Option<u64> {
        match self.kind() {
            GrindingQueryKind::FoldChallengeGroup => self.multiplicity.checked_sub(1),
            _ => None,
        }
    }

    fn validate(self) -> Result<(), AkitaError> {
        self.site.validate()?;
        let work_set_bits = match self.kind() {
            GrindingQueryKind::FoldChallengeWork => self.challenge_set_bits != 0,
            _ => self.challenge_set_bits == 0,
        };
        if !work_set_bits {
            return Err(AkitaError::InvalidSetup(
                "only a fold proof-of-work run carries a sparse challenge set".into(),
            ));
        }
        match self.kind() {
            GrindingQueryKind::ProofOfWork | GrindingQueryKind::FoldChallengeWork => {
                if self.loss_factor == 0 || self.multiplicity != 1 {
                    return Err(AkitaError::InvalidSetup(
                        "proof-of-work run has invalid loss or multiplicity".into(),
                    ));
                }
                if self.grind_bits > MAX_GRINDING_BITS
                    || self.nonce_bits != pow_nonce_bits(self.grind_bits)?
                {
                    return Err(AkitaError::InvalidSetup(
                        "proof-of-work run has invalid target or nonce width".into(),
                    ));
                }
                if self.kind() == GrindingQueryKind::FoldChallengeWork
                    && self.grind_bits
                        != ChallengeFieldOrder::from_full_capacity(self.challenge_set_bits)?
                            .grind_bits(self.loss_factor)?
                {
                    return Err(AkitaError::InvalidSetup(
                        "fold proof-of-work target does not match its challenge set".into(),
                    ));
                }
            }
            GrindingQueryKind::FoldResponse
                if self.loss_factor == 0
                    && self.grind_bits == 0
                    && self.nonce_bits == FOLD_RESPONSE_NONCE_BITS
                    && self.multiplicity == 1 => {}
            GrindingQueryKind::FoldChallengeGroup
                if self.loss_factor == 0
                    && self.grind_bits == 0
                    && self.nonce_bits == 0
                    && self.multiplicity > 1 => {}
            _ => {
                return Err(AkitaError::InvalidSetup(
                    "grinding run kind and site do not match".into(),
                ));
            }
        }
        Ok(())
    }

    fn append_canonical_bytes(self, out: &mut Vec<u8>) {
        self.site.append_canonical_bytes(out);
        out.extend_from_slice(&self.loss_factor.to_le_bytes());
        out.push(self.grind_bits);
        out.push(self.nonce_bits);
        out.extend_from_slice(&self.multiplicity.to_le_bytes());
        if self.kind() == GrindingQueryKind::FoldChallengeWork {
            push_u32(out, self.challenge_set_bits);
        }
    }
}

/// Nonce width Jolt's proof of work reads for a `grind_bits` target.
fn pow_nonce_bits(grind_bits: u8) -> Result<u8, AkitaError> {
    match grind_bits {
        0 => Ok(0),
        bits => bits
            .checked_add(GRINDING_NONCE_SLACK_BITS)
            .ok_or_else(|| AkitaError::InvalidSetup("grinding nonce width overflow".into())),
    }
}

/// Validated public transcript-grinding replay plan.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GrindingPlan {
    runs: Vec<GrindingRun>,
    challenge_order: ChallengeFieldOrder,
    total_nonce_bits: usize,
    nonce_max_bytes: usize,
    expanded_query_count: u64,
}

/// Aggregate transcript-grinding cost used while pricing planner candidates.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TranscriptGrindingCost {
    /// Semantic nonce widths used for range checks and security accounting.
    pub total_nonce_bits: usize,
    /// Maximum canonical bytes emitted by the independently encoded nonces.
    pub nonce_max_bytes: usize,
    /// Number of logical transcript queries after expanding compact runs.
    pub expanded_query_count: u64,
}

#[path = "transcript_grinding/sink.rs"]
mod sink;
pub(crate) use sink::{GrindingPlanSink, PlannerEdgeSink, SumcheckRoundBatch};

/// Transcript-grinding cost of one fold's proof of work and group challenge
/// messages. It depends only on the fold's parameters and opening layout, not
/// on its level or successor, so the planner prices it once per candidate and
/// carries it to every edge that reaches that fold.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FoldChallengeCost {
    counts: GrindingPlanAccumulator,
    challenge_set_bits: u32,
}

impl FoldChallengeCost {
    /// Price the fold challenge queries of `params` under `layout`.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the groups do not match the
    /// layout, a group's challenge family is invalid, or a group's challenge
    /// message exceeds the message limit.
    pub fn new(
        params: &crate::CommittedGroupParams,
        layout: &crate::OpeningClaimsLayout,
    ) -> Result<Self, AkitaError> {
        let (work, groups) = crate::fold_challenge_runs(0, params, layout)?;
        Self::from_runs(work, groups)
    }

    /// Price the terminal fold's challenge queries.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::InvalidSetup`] when the terminal challenge
    /// family is invalid or its message exceeds the message limit.
    pub fn terminal(terminal: &crate::TerminalFoldParams) -> Result<Self, AkitaError> {
        let (work, group) =
            crate::transcript_grinding_plan::terminal_fold_challenge_runs(0, terminal)?;
        Self::from_runs(work, [group])
    }

    fn from_runs(
        work: GrindingRun,
        groups: impl IntoIterator<Item = GrindingRun>,
    ) -> Result<Self, AkitaError> {
        let challenge_set_bits = work.challenge_set_bits();
        // No fold run is priced against a field order: the proof of work
        // carries its own challenge set, so any order counts them alike.
        let mut counts = GrindingPlanAccumulator::new(ChallengeFieldOrder::from_full_capacity(
            challenge_set_bits,
        )?);
        for run in std::iter::once(work).chain(groups) {
            counts.push(run)?;
        }
        Ok(Self {
            counts,
            challenge_set_bits,
        })
    }

    /// Most canonical bytes the fold's proof-of-work nonce takes in the proof.
    #[must_use]
    pub const fn nonce_max_bytes(&self) -> usize {
        self.counts.nonce_max_bytes
    }

    /// `log2` size of the smallest challenge set the fold's proof of work is
    /// priced against.
    #[must_use]
    pub const fn challenge_set_bits(&self) -> u32 {
        self.challenge_set_bits
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct GrindingPlanAccumulator {
    challenge_order: ChallengeFieldOrder,
    run_count: u32,
    total_nonce_bits: usize,
    nonce_max_bytes: usize,
    expanded_query_count: u64,
}

impl GrindingPlanAccumulator {
    pub(crate) fn new(challenge_order: ChallengeFieldOrder) -> Self {
        Self {
            challenge_order,
            run_count: 0,
            total_nonce_bits: 0,
            nonce_max_bytes: 0,
            expanded_query_count: 0,
        }
    }

    fn push_repeated(&mut self, run: GrindingRun, repetitions: u32) -> Result<(), AkitaError> {
        if run.kind() == GrindingQueryKind::ProofOfWork
            && run.grind_bits != self.challenge_order.grind_bits(run.loss_factor)?
        {
            return Err(AkitaError::InvalidSetup(
                "proof-of-work run target does not match its loss and challenge order".into(),
            ));
        }
        self.count_repeated(run, repetitions)
    }

    /// Count `repetitions` copies of `run` without re-deriving its target
    /// from this accumulator's challenge order. Only planner pricing calls
    /// this, for runs the plan builders priced against that same order;
    /// [`GrindingPlan::new`] rechecks every target of a completed plan.
    pub(crate) fn count_repeated(
        &mut self,
        run: GrindingRun,
        repetitions: u32,
    ) -> Result<(), AkitaError> {
        run.validate()?;
        let multiplicity = usize::try_from(run.multiplicity).map_err(|_| {
            AkitaError::InvalidSetup("grinding run multiplicity exceeds usize".into())
        })?;
        let run_bits = usize::from(run.nonce_bits)
            .checked_mul(multiplicity)
            .ok_or_else(|| AkitaError::InvalidSetup("grinding run bit count overflow".into()))?;
        let repeated_bits = run_bits
            .checked_mul(repetitions as usize)
            .ok_or_else(|| AkitaError::InvalidSetup("grinding run bit count overflow".into()))?;
        let repeated_queries = run
            .multiplicity
            .checked_mul(u64::from(repetitions))
            .ok_or_else(|| AkitaError::InvalidSetup("grinding query count overflow".into()))?;
        let repeated_bytes = run
            .nonce_max_bytes()?
            .checked_mul(repetitions as usize)
            .ok_or_else(|| {
                AkitaError::InvalidSetup("native grinding nonce byte count overflow".into())
            })?;
        self.add_counts(repetitions, repeated_bits, repeated_bytes, repeated_queries)
    }

    /// Add the runs another accumulator counted, such as a fold's challenge
    /// queries priced once by [`FoldChallengeCost`].
    pub(crate) fn add(&mut self, other: &Self) -> Result<(), AkitaError> {
        self.add_counts(
            other.run_count,
            other.total_nonce_bits,
            other.nonce_max_bytes,
            other.expanded_query_count,
        )
    }

    fn add_counts(
        &mut self,
        runs: u32,
        nonce_bits: usize,
        nonce_bytes: usize,
        queries: u64,
    ) -> Result<(), AkitaError> {
        self.run_count = self.run_count.checked_add(runs).ok_or_else(|| {
            AkitaError::InvalidSetup("grinding plan run count exceeds u32".into())
        })?;
        self.total_nonce_bits = self
            .total_nonce_bits
            .checked_add(nonce_bits)
            .ok_or_else(|| AkitaError::InvalidSetup("grinding plan bit count overflow".into()))?;
        self.nonce_max_bytes = self
            .nonce_max_bytes
            .checked_add(nonce_bytes)
            .ok_or_else(|| {
                AkitaError::InvalidSetup("native grinding nonce byte count overflow".into())
            })?;
        self.expanded_query_count = self
            .expanded_query_count
            .checked_add(queries)
            .ok_or_else(|| AkitaError::InvalidSetup("grinding query count overflow".into()))?;
        Ok(())
    }

    pub(crate) const fn cost(&self) -> TranscriptGrindingCost {
        TranscriptGrindingCost {
            total_nonce_bits: self.total_nonce_bits,
            nonce_max_bytes: self.nonce_max_bytes,
            expanded_query_count: self.expanded_query_count,
        }
    }
}

impl GrindingPlan {
    /// Validate ordered runs and derive all aggregate counts once.
    pub fn new(
        runs: Vec<GrindingRun>,
        challenge_order: ChallengeFieldOrder,
    ) -> Result<Self, AkitaError> {
        let mut accumulator = GrindingPlanAccumulator::new(challenge_order);
        for &run in &runs {
            accumulator.push(run)?;
        }
        let cost = accumulator.cost();
        if cost.expanded_query_count >= TRANSCRIPT_GRINDING_QUERY_LIMIT {
            return Err(AkitaError::InvalidSetup(
                "grinding plan query count must be less than u32::MAX".into(),
            ));
        }
        Ok(Self {
            runs,
            challenge_order,
            total_nonce_bits: cost.total_nonce_bits,
            nonce_max_bytes: cost.nonce_max_bytes,
            expanded_query_count: cost.expanded_query_count,
        })
    }

    /// Remove the work targets of sumcheck rounds from an already validated
    /// plan. The sites and their loss factors remain part of the transcript.
    /// This selects a different soundness policy and proof format.
    pub fn without_sumcheck_round_work(mut self) -> Result<Self, AkitaError> {
        let mut accumulator = GrindingPlanAccumulator::new(self.challenge_order);
        for run in &mut self.runs {
            if matches!(run.site(), GrindingSite::SumcheckRound { .. }) {
                run.grind_bits = 0;
                run.nonce_bits = 0;
            }
            accumulator.count_repeated(*run, 1)?;
        }
        let cost = accumulator.cost();
        self.total_nonce_bits = cost.total_nonce_bits;
        self.nonce_max_bytes = cost.nonce_max_bytes;
        Ok(self)
    }

    /// Compact ordered runs in this validated plan.
    #[must_use]
    pub fn runs(&self) -> &[GrindingRun] {
        &self.runs
    }

    /// Nominal bit width for diagnostics only; not a security or sizing bound.
    #[must_use]
    pub const fn nominal_capacity_bits(&self) -> u32 {
        self.challenge_order.nominal_capacity_bits()
    }

    #[must_use]
    pub const fn total_nonce_bits(&self) -> usize {
        self.total_nonce_bits
    }

    /// Maximum bytes emitted by inline proof-of-work and fold-response nonces.
    #[must_use]
    pub const fn nonce_max_bytes(&self) -> usize {
        self.nonce_max_bytes
    }

    #[must_use]
    pub const fn expanded_query_count(&self) -> u64 {
        self.expanded_query_count
    }

    /// Canonical digest input, including active policy and every run.
    pub fn canonical_bytes(&self) -> Result<Vec<u8>, AkitaError> {
        let run_count = u32::try_from(self.runs.len())
            .map_err(|_| AkitaError::InvalidSetup("grinding plan run count exceeds u32".into()))?;
        let mut out = Vec::new();
        out.extend_from_slice(GRINDING_PLAN_DOMAIN);
        out.extend_from_slice(&active_grinding_policy_bytes());
        self.challenge_order.append_canonical_bytes(&mut out);
        push_u32(&mut out, run_count);
        for run in &self.runs {
            run.append_canonical_bytes(&mut out);
        }
        Ok(out)
    }

    /// Digest bound into the instance descriptor.
    pub fn digest(&self) -> Result<[u8; 32], AkitaError> {
        Ok(digest_descriptor_bytes(&self.canonical_bytes()?))
    }
}

/// Loss for a nonzero polynomial identity of the declared degree.
pub fn polynomial_identity_loss_factor(degree: usize) -> Result<u64, AkitaError> {
    u64::try_from(degree.max(1))
        .map_err(|_| AkitaError::InvalidSetup("polynomial degree exceeds u64".into()))
}

/// Loss for one complete multilinear point draw.
pub fn multilinear_point_loss_factor(coordinates: usize) -> Result<u64, AkitaError> {
    u64::try_from(coordinates.max(1))
        .map_err(|_| AkitaError::InvalidSetup("multilinear point width exceeds u64".into()))
}

/// Loss for batching `values` with powers of one scalar.
pub fn powers_batch_loss_factor(values: usize) -> Result<u64, AkitaError> {
    u64::try_from(values.saturating_sub(1).max(1))
        .map_err(|_| AkitaError::InvalidSetup("powers batch length exceeds u64".into()))
}

/// Loss for batching `values` claims with independently sampled coefficients.
///
/// Each of the `values` coefficients is a fresh, unnormalized field draw. The
/// knowledge extractor separates the batched claims with a coordinate-wise
/// tree: one base coefficient vector plus one sibling that changes a single
/// coordinate, for `values + 1` children. That tree charges `values / |E|`.
/// The one-shot bound `1 / |E|` for a fixed discrepancy vector does not price
/// this site, because the extractor recovers each opening from the subtree
/// below the challenge rather than fixing it before the draw.
pub fn independent_batch_loss_factor(values: usize) -> Result<u64, AkitaError> {
    u64::try_from(values.max(1))
        .map_err(|_| AkitaError::InvalidSetup("independent batch length exceeds u64".into()))
}

/// Canonical ring-switch polynomial loss for one group's native inner ring.
///
/// Both opening methods check inner-consistency rows in this ring, regardless
/// of the challenge-subring dimension. Quotient-lift residuals have degree
/// below twice its dimension. The plan takes the maximum loss over all groups.
/// This also conservatively prices reduced evaluation, whose residual degree
/// is below the native ring dimension.
pub fn ring_switch_alpha_loss_factor(
    opening_method: OpeningMethod,
    inner_ring_dimension: usize,
) -> Result<u64, AkitaError> {
    let degree_bound = match opening_method {
        OpeningMethod::EvaluationTrace | OpeningMethod::SubringCoefficientPacking { .. } => {
            inner_ring_dimension
                .checked_mul(2)
                .and_then(|value| value.checked_sub(1))
        }
    }
    .ok_or_else(|| AkitaError::InvalidSetup("ring-switch alpha degree overflow".into()))?;
    polynomial_identity_loss_factor(degree_bound)
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

#[cfg(test)]
mod tests;
