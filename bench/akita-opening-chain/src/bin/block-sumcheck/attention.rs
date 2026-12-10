use super::*;
use akita_config::{
    policy_of, test_support::workspace_schedule_catalog, CommitmentConfig,
    RecursiveCommitmentConfig, TrustedScheduleCatalog,
};
use akita_cpu_backend::{CpuBackend, DensePoly, GroupContext};
use akita_params::{
    ChunkedWitnessCfg, CommittedGroupBatchProfile, GroupCommitPhaseParams, PolynomialGroupLayout,
    ScheduleLookupKey,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_prover::execution::{OpeningChainProver, OpeningFoldStage};
use akita_schedules::ValidatedScheduleCatalog;
use akita_types::{GroupBatchStatement, OpeningClaims, PolynomialGroupClaims};
use akita_verifier::SetupPolicy;
use std::collections::{BTreeMap, BTreeSet};

type Config = RecursiveCommitmentConfig<akita_config::proof_optimized::fp64::Dense>;
const CHUNKS: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();
const LINK_DOMAIN: &[u8] = b"atlas/qwen3/shared-attention-qa/v1";

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Layout {
    pub tokens: usize,
    pub heads: usize,
    pub groups: usize,
    pub width: usize,
    pub hidden: usize,
}

impl Layout {
    pub fn read(reader: &mut impl Read) -> Result<Self> {
        let mut words = [0; 5];
        for word in &mut words {
            *word = usize::try_from(read_word(reader)?)?;
        }
        let [tokens, heads, groups, width, hidden] = words;
        if tokens == 0
            || !heads.is_power_of_two()
            || !groups.is_power_of_two()
            || groups > heads
            || !width.is_power_of_two()
            || !hidden.is_power_of_two()
        {
            return Err("invalid attention layout".into());
        }
        Ok(Self {
            tokens,
            heads,
            groups,
            width,
            hidden,
        })
    }

    pub fn size(&self) -> usize {
        self.offset(Trace::Denominator) + self.tokens * self.heads
    }

    fn causal(&self) -> usize {
        self.tokens * (self.tokens + 1) / 2
    }

    fn offset(&self, trace: Trace) -> usize {
        let q = self.tokens * self.heads * self.width;
        let kv = self.tokens * self.groups * self.width;
        let score = self.heads * self.tokens * self.tokens;
        let rows = self.heads * self.tokens;
        let cells = self.heads * self.causal();
        let qa = 3 * (q + kv);
        match trace {
            Trace::Q => 0,
            Trace::K => q,
            Trace::V => q + kv,
            Trace::O => q + 2 * kv,
            Trace::NormQ => 2 * (q + kv),
            Trace::NormK => 3 * q + 2 * kv,
            Trace::Score => qa,
            Trace::Selector => qa + score,
            Trace::Max => qa + 2 * score,
            Trace::Winner => qa + 2 * score + rows,
            Trace::CausalSlack => qa + 2 * score + 2 * rows,
            Trace::Gap => qa + 2 * score + 3 * rows,
            Trace::Rem => qa + 2 * score + 3 * rows + cells,
            Trace::Raw => qa + 2 * score + 3 * rows + 2 * cells,
            Trace::Address => qa + 2 * score + 3 * rows + 3 * cells,
            Trace::Excess => qa + 2 * score + 3 * rows + 4 * cells,
            Trace::Weight => qa + 2 * score + 3 * rows + 5 * cells,
            Trace::Denominator => qa + 3 * score + 3 * rows + 5 * cells,
        }
    }

    pub fn has_alias(&self, relation: &str, column: usize) -> bool {
        self.alias(relation, column).is_some()
    }

    fn alias(&self, relation: &str, column: usize) -> Option<View> {
        let flat = |trace, heads| View::Flat(self.offset(trace), self.tokens * heads * self.width);
        let head_rows = |trace| View::HeadRows(trace);
        let causal_grid = |trace| View::CausalGrid {
            trace,
            compact: false,
        };
        let denom = View::Denominator;
        match (relation, column) {
            ("rope.q.shift", 4) => Some(flat(Trace::Q, self.heads)),
            ("rope.k.shift", 4) => Some(flat(Trace::K, self.groups)),
            ("self_attn.q_norm.gain.shift", 4) => Some(flat(Trace::NormQ, self.heads)),
            ("self_attn.k_norm.gain.shift", 4) => Some(flat(Trace::NormK, self.groups)),
            ("rope.q.source_chain", 0) => Some(flat(Trace::NormQ, self.heads)),
            ("rope.k.source_chain", 0) => Some(flat(Trace::NormK, self.groups)),
            ("rope.q.source_chain", 2) => Some(View::Mate(
                self.offset(Trace::NormQ),
                self.tokens * self.heads * self.width,
            )),
            ("rope.k.source_chain", 2) => Some(View::Mate(
                self.offset(Trace::NormK),
                self.tokens * self.groups * self.width,
            )),
            ("self_attn.v_proj.shift", 4) => Some(flat(Trace::V, self.groups)),
            ("attention.rounded_division.divide", 5) => Some(flat(Trace::O, self.heads)),
            ("attention.rounded_division.divide", 2 | 4)
            | ("attention.rounded_division.slack", 4) => Some(View::BroadcastDenominator),
            ("attention.rounded_division.positive", 2) => Some(denom),
            ("self_attn.o_proj.source_chain", 0) => Some(View::OutputProjection),
            ("attention.weighted_sum_chain", 0) => Some(View::WeightsInProduct),
            ("attention.weighted_sum_chain", 1) => Some(View::WeightedValues),
            ("attention.max_causal_address", 0) => Some(head_rows(Trace::Winner)),
            ("attention.max_causal_address", 2) => Some(head_rows(Trace::CausalSlack)),
            ("attention.max_index.reconstruct", 0) => Some(head_rows(Trace::Winner)),
            ("attention.max_causal_slack.reconstruct", 0) => Some(head_rows(Trace::CausalSlack)),
            ("attention.exp_lookup_tie", 0 | 2) => Some(causal_grid(Trace::Weight)),
            ("attention.exp", 0) => Some(View::CausalGrid {
                trace: Trace::Address,
                compact: true,
            }),
            ("attention.exp", 1) => Some(View::CausalGrid {
                trace: Trace::Weight,
                compact: true,
            }),
            ("attention.nonnegative_gap.reconstruct" | "attention.nonnegative_gap.limit", 0) => {
                Some(causal_grid(Trace::Gap))
            }
            ("attention.exp_address_remainder.reconstruct", 0) => Some(causal_grid(Trace::Rem)),
            ("attention.exp_raw_address.reconstruct", 0) => Some(causal_grid(Trace::Raw)),
            ("attention.exp_clip_excess.reconstruct", 0) => Some(causal_grid(Trace::Excess)),
            _ => {
                let (head, relation) = relation.strip_prefix("attention.")?.split_once('.')?;
                let head = head.parse::<usize>().ok()?;
                if head >= self.heads {
                    return None;
                }
                let matrix = |trace| View::HeadMatrix { head, trace };
                let row = |trace| View::BroadcastRow { head, trace };
                let causal = |trace| View::HeadCausal { head, trace };
                match (relation, column) {
                    ("qk", 0 | 1) => Some(View::Scores {
                        head,
                        key: column == 1,
                    }),
                    ("qk", 2) => Some(View::ScoresResult { head }),
                    ("max_select" | "max_address" | "max_unit" | "max_bit", 0)
                    | ("max_bit", 1 | 2) => Some(matrix(Trace::Selector)),
                    ("max_select", 1) => Some(matrix(Trace::Score)),
                    ("max_select", 2) => Some(row(Trace::Max)),
                    ("max_address", 2) => Some(row(Trace::Winner)),
                    ("gap", 0) => Some(causal(Trace::Max)),
                    ("gap", 2) => Some(causal(Trace::Score)),
                    ("gap", 4) | ("exp_scale", 0) => Some(causal(Trace::Gap)),
                    ("exp_scale", 2) | ("exp_clip", 0) => Some(causal(Trace::Raw)),
                    ("exp_scale", 4) => Some(causal(Trace::Rem)),
                    ("exp_clip", 2) => Some(causal(Trace::Address)),
                    ("exp_clip", 4) | ("exp_endpoint", 1) => Some(causal(Trace::Excess)),
                    ("exp_endpoint", 0) => Some(View::Endpoint { head }),
                    ("causal_zero" | "denominator", 0) => Some(matrix(Trace::Weight)),
                    ("denominator", 2) => Some(row(Trace::Denominator)),
                    _ => None,
                }
            }
        }
    }

    fn expected(&self, view: View) -> usize {
        let t = self.tokens.next_power_of_two();
        match view {
            View::Flat(_, size) | View::Mate(_, size) => size.next_power_of_two(),
            View::LookupView { shape, .. } => {
                shape.into_iter().map(usize::next_power_of_two).product()
            }
            View::ScoresResult { .. } => t * t * self.width,
            View::HeadMatrix { .. } | View::BroadcastRow { .. } => t * t,
            View::HeadRows(_) | View::Denominator => t * self.heads,
            View::BroadcastDenominator => t * self.heads * self.width,
            View::HeadCausal { .. } | View::Endpoint { .. } => self.causal().next_power_of_two(),
            View::CausalGrid { compact: true, .. } => {
                (self.heads * self.causal()).next_power_of_two()
            }
            View::CausalGrid { compact: false, .. } => {
                self.heads * self.causal().next_power_of_two()
            }
            View::WeightsInProduct => t * self.heads * self.width * t,
            View::Scores { .. } => t * t * self.width,
            View::WeightedValues => t * self.heads * self.width * t,
            View::OutputProjection => t * self.hidden * self.heads * self.width,
        }
    }

    fn index(&self, view: View, i: usize) -> Option<usize> {
        let [q, k, v, o] = [Trace::Q, Trace::K, Trace::V, Trace::O].map(|trace| self.offset(trace));
        let t = self.tokens.next_power_of_two();
        let sharing = self.heads / self.groups;
        match view {
            View::Flat(base, size) => (i < size).then_some(base + i),
            View::LookupView { base, shape } => {
                let mut padded = i;
                let mut compact = 0;
                let mut stride = 1;
                for dim in shape.into_iter().rev() {
                    let width = dim.next_power_of_two();
                    let coord = padded % width;
                    if coord >= dim {
                        return None;
                    }
                    compact += coord * stride;
                    stride *= dim;
                    padded /= width;
                }
                Some(base + compact)
            }
            View::Mate(base, size) => (i < size).then_some(base + (i ^ (self.width / 2))),
            View::ScoresResult { head } => self.index(
                View::HeadMatrix {
                    head,
                    trace: Trace::Score,
                },
                i / self.width,
            ),
            View::HeadMatrix { head, trace } => {
                let query = i / t;
                let key = i % t;
                (query < self.tokens && key < self.tokens).then_some(
                    self.offset(trace) + (head * self.tokens + query) * self.tokens + key,
                )
            }
            View::BroadcastRow { head, trace } => {
                let query = i / t;
                if query >= self.tokens || i % t >= self.tokens {
                    return None;
                }
                let row = if trace == Trace::Denominator {
                    query * self.heads + head
                } else {
                    head * self.tokens + query
                };
                Some(self.offset(trace) + row)
            }
            View::HeadRows(trace) => {
                (i % t < self.tokens).then_some(self.offset(trace) + i / t * self.tokens + i % t)
            }
            View::Denominator => {
                (i / self.heads < self.tokens).then_some(self.offset(Trace::Denominator) + i)
            }
            View::BroadcastDenominator => self.index(View::Denominator, i / self.width),
            View::HeadCausal { head, trace } => self.causal_index(trace, head, i),
            View::Endpoint { head } => self.causal_index(Trace::Address, head, i),
            View::CausalGrid { trace, compact } => {
                let n = if compact {
                    self.causal()
                } else {
                    self.causal().next_power_of_two()
                };
                self.causal_index(trace, i / n, i % n)
            }
            View::WeightsInProduct => {
                let key = i % t;
                let head = (i / (t * self.width)) % self.heads;
                let query = i / (t * self.heads * self.width);
                self.index(
                    View::HeadMatrix {
                        head,
                        trace: Trace::Weight,
                    },
                    query * t + key,
                )
            }
            View::Scores { head, key } => {
                let feature = i % self.width;
                let query = i / (self.width * t);
                let key_token = (i / self.width) % t;
                if query >= self.tokens || key_token >= self.tokens {
                    return None;
                }
                Some(if key {
                    k + (key_token * self.groups + head / sharing) * self.width + feature
                } else {
                    q + (query * self.heads + head) * self.width + feature
                })
            }
            View::WeightedValues => {
                let key_token = i % t;
                let feature = (i / t) % self.width;
                let head = (i / (t * self.width)) % self.heads;
                let query = i / (t * self.width * self.heads);
                (key_token < self.tokens && query < self.tokens).then_some(
                    v + (key_token * self.groups + head / sharing) * self.width + feature,
                )
            }
            View::OutputProjection => {
                let stride = self.heads * self.width;
                let token = i / (self.hidden * stride);
                (token < self.tokens).then_some(o + token * stride + (i % stride))
            }
        }
    }
    fn causal_index(&self, trace: Trace, head: usize, i: usize) -> Option<usize> {
        if head >= self.heads || i >= self.causal() {
            return None;
        }
        let n = if matches!(trace, Trace::Weight | Trace::Score | Trace::Max) {
            // Packed causal rows have lengths 1, 2, 3, ...
            let q = ((8 * i + 1).isqrt() - 1) / 2;
            let k = i - q * (q + 1) / 2;
            if trace == Trace::Max {
                head * self.tokens + q
            } else {
                (head * self.tokens + q) * self.tokens + k
            }
        } else {
            head * self.causal() + i
        };
        Some(self.offset(trace) + n)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Trace {
    Q,
    K,
    V,
    O,
    NormQ,
    NormK,
    Score,
    Selector,
    Max,
    Winner,
    CausalSlack,
    Gap,
    Rem,
    Raw,
    Address,
    Excess,
    Weight,
    Denominator,
}

#[derive(Clone, Copy)]
enum View {
    Flat(usize, usize),
    LookupView { base: usize, shape: [usize; 4] },
    Mate(usize, usize),
    ScoresResult { head: usize },
    HeadMatrix { head: usize, trace: Trace },
    BroadcastRow { head: usize, trace: Trace },
    HeadRows(Trace),
    Denominator,
    BroadcastDenominator,
    HeadCausal { head: usize, trace: Trace },
    Endpoint { head: usize },
    CausalGrid { trace: Trace, compact: bool },
    WeightsInProduct,
    Scores { head: usize, key: bool },
    WeightedValues,
    OutputProjection,
}

#[derive(Clone, Copy)]
pub(super) struct LookupTrace {
    pub offset: usize,
    pub rows: usize,
    pub bits: usize,
    pub shape: [usize; 4],
}

#[derive(Default)]
pub(super) struct AuxiliaryTrace {
    pub lookups: BTreeMap<String, LookupTrace>,
    pub ranges: BTreeMap<String, (usize, usize)>,
}

struct Claim {
    view: View,
    point: Vec<E>,
    value: E,
}

pub(super) struct Links {
    layout: Layout,
    pub binding: [u8; 32],
    claims: Vec<Claim>,
    seen: BTreeSet<(String, usize)>,
    rotary: [Vec<E>; 2],
    trace: AuxiliaryTrace,
}

impl Links {
    pub fn public_value(&self, relation: &str, column: usize, point: &[E]) -> Option<E> {
        let heads = match relation {
            "rope.q.source_chain" => self.layout.heads,
            "rope.k.source_chain" => self.layout.groups,
            _ => return None,
        };
        let trig = match column {
            1 => 0,
            3 => 1,
            _ => return None,
        };
        let width = self.layout.width;
        let bits = width.ilog2() as usize;
        let channel = weights(&point[..bits]);
        let token = weights(&point[bits + heads.ilog2() as usize..]);
        let mut sum = E::zero();
        for (r, &w) in token.iter().take(self.layout.tokens).enumerate() {
            for c in 0..width / 2 {
                let second = channel[c + width / 2];
                let factor = if trig == 0 {
                    second + channel[c]
                } else {
                    second - channel[c]
                };
                sum += w * factor * self.rotary[trig][r * (width / 2) + c];
            }
        }
        Some(sum)
    }

    fn view(&self, relation: &str, column: usize) -> Option<View> {
        self.layout
            .alias(relation, column)
            .or_else(|| {
                let trace = self.trace.lookups.get(relation)?;
                (column < 2 + trace.bits)
                    .then_some(View::Flat(trace.offset + column * trace.rows, trace.rows))
            })
            .or_else(|| self.lookup_operand(relation, column))
            .or_else(|| self.range_operand(relation, column))
    }

    fn lookup_operand(&self, relation: &str, column: usize) -> Option<View> {
        let (name, output) = match (relation, column) {
            ("mlp.silu_address", 0) => ("mlp.silu".to_owned(), 0),
            ("mlp.silu.tail", 0) => ("mlp.silu".to_owned(), 1),
            (name, column) if column >= 2 && column % 2 == 0 => {
                let name = name.strip_suffix(".reconstruct")?;
                (format!("{name}.digit{}", column / 2 - 1), 1)
            }
            _ => return None,
        };
        let trace = self.trace.lookups.get(&name)?;
        Some(View::LookupView {
            base: trace.offset + output * trace.rows,
            shape: trace.shape,
        })
    }

    fn range_operand(&self, relation: &str, column: usize) -> Option<View> {
        let (prefix, role) = relation.rsplit_once('.')?;
        let name = match (role, column) {
            ("reconstruct" | "limit", 0) => prefix.to_owned(),
            ("limit", 2) => format!("{prefix}.limit_slack"),
            ("shift" | "divide", 6) | ("slack", 2) => format!("{prefix}.remainder"),
            ("slack", 0) => format!("{prefix}.remainder_slack"),
            ("positive", 0) => format!("{prefix}.denominator_positive"),
            ("sqrt_lower" | "sqrt_upper", 4) => relation.to_owned(),
            ("sqrt_upper", 2) => format!("{prefix}.sqrt_lower"),
            ("clip", 4) if prefix == "mlp.silu" => "mlp.silu_lower_excess".to_owned(),
            ("clip", 6) if prefix == "mlp.silu" => "mlp.silu_upper_excess".to_owned(),
            ("lower_endpoint", 1) if prefix == "mlp.silu" => "mlp.silu_lower_excess".to_owned(),
            ("upper_endpoint", 1) if prefix == "mlp.silu" => "mlp.silu_upper_excess".to_owned(),
            _ => return None,
        };
        let reconstruct = format!("{name}.reconstruct");
        self.layout.alias(&reconstruct, 0).or_else(|| {
            let &(base, size) = self.trace.ranges.get(&name)?;
            Some(View::Flat(base, size))
        })
    }

    pub fn bind(&self, relation: &str, column: usize) -> Option<[u8; 32]> {
        self.view(relation, column).map(|_| self.binding)
    }

    pub fn accept(&mut self, relation: &str, column: usize, point: &[E], value: E) -> Result<bool> {
        let Some(view) = self.view(relation, column) else {
            return Ok(false);
        };
        if self.layout.expected(view) != 1 << point.len() {
            return Err(format!("invalid shared qa view for {relation}").into());
        }
        if !self.seen.insert((relation.to_owned(), column)) {
            return Err(format!("duplicate shared qa view for {relation}").into());
        }
        self.claims.push(Claim {
            view,
            point: point.to_vec(),
            value,
        });
        Ok(true)
    }

    fn batch<S: ProofChannel>(&self, channel: &mut S, size: usize) -> Result<(Vec<E>, E)> {
        let mut values = Vec::new();
        for claim in &self.claims {
            values.extend_from_slice(&claim.point);
            values.push(claim.value);
        }
        public_bytes(channel, site(0, 0), &self.binding)?;
        public_bytes(channel, site(0, 1), &digest(&values))?;
        let mix: E = ext_challenge(channel, site(1, 0))?;
        let mut coeffs = vec![E::zero(); size];
        let mut sum = E::zero();
        let mut power = E::one();
        for claim in &self.claims {
            sum += claim.value * power;
            let reduced;
            let point = if matches!(claim.view, View::OutputProjection) {
                let input_bits = (self.layout.heads * self.layout.width).ilog2() as usize;
                let output_bits = self.layout.hidden.ilog2() as usize;
                reduced = [
                    claim.point[..input_bits].to_vec(),
                    claim.point[input_bits + output_bits..].to_vec(),
                ]
                .concat();
                &reduced
            } else {
                &claim.point
            };
            for (i, w) in weights(point).into_iter().enumerate() {
                let source = if matches!(claim.view, View::OutputProjection) {
                    let stride = self.layout.heads * self.layout.width;
                    self.layout.index(
                        claim.view,
                        i / stride * (self.layout.hidden * stride) + i % stride,
                    )
                } else {
                    self.layout.index(claim.view, i)
                };
                if let Some(source) = source {
                    if matches!(claim.view, View::Endpoint { .. }) {
                        sum -= w * power * lift(4095);
                        coeffs[source] -= w * power;
                    } else {
                        coeffs[source] += w * power;
                    }
                } else if matches!(
                    claim.view,
                    View::CausalGrid {
                        trace: Trace::Weight,
                        compact: true
                    }
                ) {
                    // Shout pads with address zero, so an exponent lookup's padded read is LUT[0].
                    sum -= w * power * lift(4096);
                }
            }
            power *= mix;
        }
        Ok((coeffs, sum))
    }
}

pub(super) fn prove(
    layout: Layout,
    mut source: Vec<F>,
    rotary: [Vec<E>; 2],
    trace: AuxiliaryTrace,
    run: impl FnOnce(&mut Links) -> Result<()>,
) -> Result<()> {
    if source.len() < layout.size() {
        return Err("wrong qa witness length".into());
    }
    let min_vars = source.len().next_power_of_two().ilog2() as usize;
    let policy = policy_of::<Config>(CHUNKS);
    let catalog = workspace_schedule_catalog::<Config>(CHUNKS)?;
    let prebuilt = catalog
        .rows()
        .filter(|row| {
            let profile = row.profiles();
            let group = profile.final_group.group;
            profile.precommitteds.is_empty()
                && group.num_polynomials() == 1
                && group.num_vars() >= min_vars
        })
        .min_by_key(|row| row.profiles().final_group.group.num_vars());
    let vars = prebuilt.map_or(min_vars, |row| row.profiles().final_group.group.num_vars());
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(vars));
    let schedule = if let Some(row) = prebuilt {
        row.schedule().clone()
    } else {
        akita_planner::find_schedule(
            &key,
            Config::committed_source_contract()?,
            &[],
            &policy,
            Config::ring_challenge_config,
        )?
        .schedule
    };
    println!(
        "Shared block trace domain: live={} vars={vars}",
        source.len()
    );
    let profile = GroupCommitPhaseParams::try_from_params(key.final_group, &schedule.root.params)?;
    let validated = ValidatedScheduleCatalog::try_new(
        Config::schedule_family_name(),
        [(
            CommittedGroupBatchProfile {
                final_group: profile,
                precommitteds: vec![],
            },
            schedule.clone(),
        )],
        &policy,
        Config::ring_challenge_config,
    )?;
    let scheme =
        AkitaCommitmentScheme::new(TrustedScheduleCatalog::<Config>::new(validated, CHUNKS)?);
    let setup = scheme.setup_prover(vars, 1)?;
    let verifier = scheme.verifier(scheme.setup_verifier(&setup)?)?;
    let catalog = scheme.schedules();
    let row = catalog.resolve_key(&key)?;
    let setup_ids = akita_config::required_setup_prefix_slot_ids_for_schedule(
        &schedule,
        &row.profiles().opening_layout()?,
    )?;
    let backend = CpuBackend::<F, E>::new(setup.expanded.clone())?;
    let prefixes = backend.import_setup_prefixes(&setup.prefix_slots, &setup_ids)?;
    source.resize(1 << vars, F::zero());
    let committed = backend.commit(
        catalog,
        &backend.import_source(vec![DensePoly::from_field_evals(vars, &source)?])?,
        GroupContext::explicit(&profile),
    )?;
    let binding = *committed.committed_group.digest().as_bytes();
    let mut links = Links {
        layout,
        binding,
        claims: vec![],
        seen: BTreeSet::new(),
        rotary,
        trace,
    };
    run(&mut links)?;
    if links.claims.len() < 2 * links.layout.heads + 6 {
        return Err(format!("incomplete shared attention claims: {}", links.claims.len()).into());
    }

    let mut channel = new_prover_channel(LINK_DOMAIN);
    let (coeffs, mut claim) = links.batch(&mut channel, source.len())?;
    let half = E::new(F::from_u64(P.div_ceil(2)), F::zero());
    let eq = vec![half; vars];
    let mut columns = [
        source.iter().map(|&v| E::new(v, F::zero())).collect(),
        coeffs,
    ];
    gruen_rounds(
        &mut columns,
        |i, cols, leading| {
            if leading {
                (cols[0][i + 1] - cols[0][i]) * (cols[1][i + 1] - cols[1][i])
            } else {
                cols[0][i] * cols[1][i]
            }
        },
        SplitEquality::new(&eq, lift(source.len() as i64)),
        &mut channel,
        0,
        &mut claim,
    )?;
    let mut claimed_value = [columns[0][0]];
    exchange_extension_group::<F, E, _>(&mut channel, site(3, 0), &mut claimed_value)?;
    let proof = channel.narg_string();
    let mut check = new_verifier_channel(LINK_DOMAIN, proof);
    let (coeffs, expected) = links.batch(&mut check, source.len())?;
    let (point, final_claim) = verify_sumcheck(vars, &mut check, expected)?;
    let mut verified_value = [E::zero()];
    exchange_extension_group::<F, E, _>(&mut check, site(3, 0), &mut verified_value)?;
    if final_claim != verified_value[0] * evaluate(&coeffs, &weights(&point)) {
        return Err("shared attention linear claim failed".into());
    }
    check.check_eof()?;

    let statement = GroupBatchStatement::new(
        row.selection(),
        OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
            point,
            verified_value.to_vec(),
            &committed.committed_group,
        )?])?,
    )?;
    // Bind the view-reduction proof to the native opening's transcript domain.
    let mut opening_domain = LINK_DOMAIN.to_vec();
    opening_domain.extend_from_slice(proof);
    let mut wire = new_prover_channel(&opening_domain);
    OpeningChainProver::<Config, _>::new(
        setup.expanded.descriptor(),
        catalog,
        &prefixes,
        &backend,
        &mut wire,
    )
    .close(
        OpeningFoldStage {
            statement: statement.clone(),
            handles: vec![committed.private_handle],
        },
        None,
    )?;
    verifier
        .opening_chain(
            wire.narg_string(),
            &opening_domain,
            SetupPolicy::Check(None),
        )
        .close(statement)?;
    println!(
        "Verified shared block trace Akita opening: {} terminal claims batched into one",
        links.claims.len()
    );
    Ok(())
}
