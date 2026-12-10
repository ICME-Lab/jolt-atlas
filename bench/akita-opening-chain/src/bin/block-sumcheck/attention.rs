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
use std::collections::BTreeSet;

type Config = RecursiveCommitmentConfig<akita_config::proof_optimized::fp64::Dense>;
const CHUNKS: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();
const LINK_DOMAIN: &[u8] = b"atlas/qwen3/shared-attention-qa/v1";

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
        2 * self.tokens * self.width * (self.heads + self.groups)
    }

    fn offsets(&self) -> [usize; 4] {
        let q = self.tokens * self.heads * self.width;
        let kv = self.tokens * self.groups * self.width;
        [0, q, q + kv, q + 2 * kv]
    }

    fn alias(&self, relation: &str, column: usize) -> Option<View> {
        let [q, k, v, o] = self.offsets();
        match (relation, column) {
            ("rope.q.shift", 4) => Some(View::Flat(q, self.tokens * self.heads * self.width)),
            ("rope.k.shift", 4) => Some(View::Flat(k, self.tokens * self.groups * self.width)),
            ("self_attn.v_proj.shift", 4) => {
                Some(View::Flat(v, self.tokens * self.groups * self.width))
            }
            ("attention.rounded_division.divide", 5) => {
                Some(View::Flat(o, self.tokens * self.heads * self.width))
            }
            ("self_attn.o_proj.source_chain", 0) => Some(View::OutputProjection),
            ("attention.weighted_sum_chain", 1) => Some(View::WeightedValues),
            (relation, 0 | 1) => {
                let head: usize = relation
                    .strip_prefix("attention.")?
                    .strip_suffix(".qk")?
                    .parse()
                    .ok()?;
                if head >= self.heads {
                    return None;
                }
                Some(View::Scores {
                    head,
                    key: column == 1,
                })
            }
            _ => None,
        }
    }

    fn expected(&self, view: View) -> usize {
        let t = self.tokens.next_power_of_two();
        match view {
            View::Flat(_, size) => size.next_power_of_two(),
            View::Scores { .. } => t * t * self.width,
            View::WeightedValues => t * self.heads * self.width * t,
            View::OutputProjection => t * self.hidden * self.heads * self.width,
        }
    }

    fn index(&self, view: View, i: usize) -> Option<usize> {
        let [q, k, v, o] = self.offsets();
        let t = self.tokens.next_power_of_two();
        let sharing = self.heads / self.groups;
        match view {
            View::Flat(base, size) => (i < size).then_some(base + i),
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
}

#[derive(Clone, Copy)]
enum View {
    Flat(usize, usize),
    Scores { head: usize, key: bool },
    WeightedValues,
    OutputProjection,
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
}

impl Links {
    pub fn bind(&self, relation: &str, column: usize) -> Option<[u8; 32]> {
        self.layout.alias(relation, column).map(|_| self.binding)
    }

    pub fn accept(&mut self, relation: &str, column: usize, point: &[E], value: E) -> Result<bool> {
        let Some(view) = self.layout.alias(relation, column) else {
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
            for (i, w) in weights(&claim.point).into_iter().enumerate() {
                if let Some(source) = self.layout.index(claim.view, i) {
                    coeffs[source] += w * power;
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
    run: impl FnOnce(&mut Links) -> Result<()>,
) -> Result<()> {
    if source.len() != layout.size() {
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
    println!("Shared attention domain: live={} vars={vars}", source.len());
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
    };
    run(&mut links)?;
    if links.claims.len() != 2 * links.layout.heads + 6 {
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
        "Verified shared Q/K/V/O Akita opening: {} terminal claims batched into one",
        links.claims.len()
    );
    Ok(())
}
