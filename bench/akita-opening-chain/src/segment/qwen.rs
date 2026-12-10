//! Public Q10 Qwen3 layer program. Compilation reads no private tensor values.
mod circuit;

use super::{shout::Lookup, Equation, Group, Result, Segment};
use circuit::{Builder, Cell};

pub(super) const Q: i128 = 1024;
pub(super) const SILU_LIMIT: i128 = 16 * Q;
const FIELD_MARGIN: u128 = (u64::MAX as u128 - 58) / 8;

#[derive(Clone)]
pub struct Layout {
    pub tokens: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_width: usize,
    pub intermediate: usize,
    /// Signed integer widths of the fixed-point operands (including the sign).
    pub activation_bits: u32,
    pub weight_bits: u32,
    pub qk_gain_bits: [u32; 2],
    pub epsilon: i64,
    pub exponent_shift: u32,
    pub cos: Vec<i64>,
    pub sin: Vec<i64>,
    pub exp: Vec<i64>,
    pub silu: Vec<i64>,
}

pub type GroupRoles = [usize; 4];
const INPUT: usize = 0;
const WEIGHTS: usize = 1;
const TRACE: usize = 2;
const OUTPUT: usize = 3;

/// Model parameters whose integer range was checked at registration.
pub struct RegisteredWeights {
    commitment: Group,
    shape: [usize; 5],
    bits: u32,
    qk_gain_bits: [u32; 2],
}

pub struct Program {
    sizes: Vec<usize>,
    selector_rows: usize,
    digit_sizes: [usize; super::selector::BITS],
    equations: Vec<Equation>,
    projections: Vec<super::projection::Projection>,
    projection_outputs: Vec<super::projection::OutputDigits>,
    lookups: Vec<Lookup>,
    silu: Option<super::silu::Gate>,
    maxima: Vec<super::maximum::Selection>,
    exponent: Option<super::exponent::Relation>,
    score_heads: Vec<super::scores::Head>,
    group_roles: GroupRoles,
    hidden_shape: [usize; 2],
    output_indices: Vec<usize>,
    domain: Vec<u8>,
    registered_weights: Option<Group>,
}

impl Layout {
    fn validate(&self) -> Result<()> {
        let Self {
            tokens,
            hidden,
            heads,
            kv_heads,
            head_width,
            intermediate,
            ..
        } = *self;
        if tokens == 0
            || hidden == 0
            || kv_heads == 0
            || heads == 0
            || heads % kv_heads != 0
            || head_width == 0
            || head_width % 2 != 0
            || intermediate == 0
            || self.epsilon <= 0
            || self.epsilon as u128 >= FIELD_MARGIN
            || self.exponent_shift > 32
            || !(12..=20).contains(&self.activation_bits)
            || !(2..=24).contains(&self.weight_bits)
            || self
                .qk_gain_bits
                .iter()
                .any(|bits| !(2..=self.weight_bits).contains(bits))
        {
            return Err("invalid Qwen3 layer layout".into());
        }
        let rotary = tokens
            .checked_mul(head_width / 2)
            .ok_or("rotary size overflow")?;
        if self.cos.len() != rotary
            || self.sin.len() != rotary
            || self
                .cos
                .iter()
                .chain(&self.sin)
                .any(|x| x.unsigned_abs() > Q as u64)
            || self.exp.len() < 2
            || self.exp.len() >= 1 << 16
            || self.exp[0] == 0
            || self.exp.iter().any(|&x| !(0..=4096).contains(&x))
            || self.silu.len() != 32 * Q as usize + 1
            || self
                .silu
                .iter()
                .any(|x| x.unsigned_abs() >= 1 << (self.activation_bits - 1))
        {
            return Err("invalid public Qwen3 tables".into());
        }
        let activation = 1_u128 << (self.activation_bits - 1);
        let weight = 1_u128 << (self.weight_bits - 1);
        for bound in [
            activation * activation * 4096 * hidden.max(head_width) as u128,
            activation * activation * head_width as u128 * 4,
            activation
                * weight
                * hidden.max(intermediate).max(
                    heads
                        .checked_mul(head_width)
                        .ok_or("query width overflow")?,
                ) as u128,
            activation * 4096 * tokens as u128 * 4,
        ] {
            if bound >= FIELD_MARGIN {
                return Err("Qwen3 integer arithmetic exceeds the fp64 margin".into());
            }
        }
        Ok(())
    }

    /// The weights are seven row-major projection matrices (Q, K, V, O,
    /// gate, up, down), then the four RMS gains (input, Q, K, post-attention).
    pub fn compile(&self, group_roles: GroupRoles) -> Result<Program> {
        let (program, _) = self.build(group_roles, None, None, false)?;
        Ok(program)
    }

    pub fn execute(
        &self,
        group_roles: GroupRoles,
        input: &[i64],
        weights: &[i64],
    ) -> Result<super::Witness> {
        let (_, source) = self.build(group_roles, Some((input, weights)), None, false)?;
        source.ok_or_else(|| "missing Qwen3 witness".into())
    }

    fn weight_shape(&self) -> [usize; 5] {
        [
            self.hidden,
            self.heads * self.head_width,
            self.kv_heads * self.head_width,
            self.intermediate,
            self.head_width,
        ]
    }

    fn check_weight_values(&self, values: &[i64]) -> Result<()> {
        let [hidden, q, kv, middle, head_width] = self.weight_shape();
        let count = (2 * q + 2 * kv + 3 * middle) * hidden + 2 * (hidden + head_width);
        let limit = 1_i64 << (self.weight_bits - 1);
        if values.len() != count || values.iter().any(|x| !(-limit..limit).contains(x)) {
            return Err("invalid Qwen3 weight count or signed range".into());
        }
        let start = values.len() - hidden - 2 * head_width;
        for (gain, bits) in values[start..start + 2 * head_width]
            .chunks_exact(head_width)
            .zip(self.qk_gain_bits)
        {
            let limit = 1_i64 << (bits - 1);
            if gain.iter().any(|value| !(-limit..limit).contains(value)) {
                return Err("Qwen3 Q/K gain exceeds the registered bound".into());
            }
        }
        Ok(())
    }

    /// Check and commit the quantized weights once during model registration.
    /// The verifier keeps this registration as part of the public model.
    pub fn register_weights(
        &self,
        prover: &super::akita::Prover,
        profile: &akita_params::GroupCommitPhaseParams,
        weights: &[i64],
    ) -> Result<(RegisteredWeights, super::akita::GroupWitness)> {
        self.validate()?;
        self.check_weight_values(weights)?;
        let len = 1_usize
            .checked_shl(profile.group.num_vars() as u32)
            .ok_or("invalid weight profile")?;
        if weights.len() > len {
            return Err("weight profile is too small".into());
        }
        let mut packed: Vec<_> = weights.iter().map(|&value| super::scalar(value)).collect();
        packed.resize(len, super::scalar(0));
        let handle = prover.commit(profile, &packed)?;
        let registration = RegisteredWeights {
            commitment: handle.committed_group.clone(),
            shape: self.weight_shape(),
            bits: self.weight_bits,
            qk_gain_bits: self.qk_gain_bits,
        };
        Ok((registration, handle))
    }

    /// Read a previously registered model commitment from the verifier's
    /// trusted statement. Model registration certified the signed weight bound.
    pub fn trusted_registration(&self, commitment: Group) -> Result<RegisteredWeights> {
        self.validate()?;
        Ok(RegisteredWeights {
            commitment,
            shape: self.weight_shape(),
            bits: self.weight_bits,
            qk_gain_bits: self.qk_gain_bits,
        })
    }

    pub fn compile_registered(
        &self,
        roles: GroupRoles,
        weights: &RegisteredWeights,
    ) -> Result<Program> {
        Ok(self.build(roles, None, Some(weights), false)?.0)
    }

    pub fn execute_registered(
        &self,
        roles: GroupRoles,
        model: &RegisteredWeights,
        input: &[i64],
        weights: &[i64],
    ) -> Result<super::Witness> {
        self.build(roles, Some((input, weights)), Some(model), false)?
            .1
            .ok_or_else(|| "missing Qwen3 witness".into())
    }

    /// Get the public group capacities before registering the model weights.
    pub fn registered_sizes(&self, roles: GroupRoles) -> Result<Vec<usize>> {
        Ok(self.registered_layout(roles)?.0)
    }

    pub fn registered_layout(&self, roles: GroupRoles) -> Result<(Vec<usize>, usize)> {
        let (program, _) = self.build(roles, None, None, true)?;
        Ok((program.sizes, program.selector_rows))
    }

    fn build(
        &self,
        roles: GroupRoles,
        source: Option<(&[i64], &[i64])>,
        registered: Option<&RegisteredWeights>,
        sizing: bool,
    ) -> Result<(Program, Option<super::Witness>)> {
        self.validate()?;
        if roles.iter().any(|&role| role >= roles.len())
            || (0..=*roles.iter().max().unwrap()).any(|role| !roles.contains(&role))
        {
            return Err("invalid Qwen3 commitment group numbering".into());
        }
        let mut b = Builder::new(roles, source, !sizing && source.is_none());
        let query = self.heads * self.head_width;
        let kv = self.kv_heads * self.head_width;
        let x = b.input(
            INPUT,
            self.tokens
                .checked_mul(self.hidden)
                .ok_or("input size overflow")?,
        )?;
        let mut matrices = Vec::new();
        for (out, in_) in [
            (query, self.hidden),
            (kv, self.hidden),
            (kv, self.hidden),
            (self.hidden, query),
            (self.intermediate, self.hidden),
            (self.intermediate, self.hidden),
            (self.hidden, self.intermediate),
        ] {
            matrices.push(b.input(WEIGHTS, out.checked_mul(in_).ok_or("weight size overflow")?)?);
        }
        let gains = [
            b.input(WEIGHTS, self.hidden)?,
            b.input(WEIGHTS, self.head_width)?,
            b.input(WEIGHTS, self.head_width)?,
            b.input(WEIGHTS, self.hidden)?,
        ];
        if let Some(registered) = registered {
            if roles.iter().filter(|&&role| role == roles[WEIGHTS]).count() != 1
                || registered.bits != self.weight_bits
                || registered.qk_gain_bits != self.qk_gain_bits
                || registered.shape != self.weight_shape()
            {
                return Err("registered model weights do not match the layer layout".into());
            }
            if let Some((_, weights)) = source {
                self.check_weight_values(weights)?;
            }
        } else if !sizing {
            for cell in matrices.iter().flatten() {
                b.signed(*cell, self.weight_bits)?;
            }
            for (gain, bits) in gains.iter().zip([
                self.weight_bits,
                self.qk_gain_bits[0],
                self.qk_gain_bits[1],
                self.weight_bits,
            ]) {
                for cell in gain {
                    b.signed(*cell, bits)?;
                }
            }
        }
        for &cell in &x {
            b.signed(cell, self.activation_bits)?;
        }

        let u = self.norm(&mut b, &x, &gains[0])?;
        let q = self.linear(&mut b, &u, &matrices[0], self.hidden, query)?;
        let k = self.linear(&mut b, &u, &matrices[1], self.hidden, kv)?;
        let v = self.linear(&mut b, &u, &matrices[2], self.hidden, kv)?;
        let q = self.rotary(&mut b, &q, &gains[1], self.heads)?;
        let k = self.rotary(&mut b, &k, &gains[2], self.kv_heads)?;
        let attention = self.attention(&mut b, &q, &k, &v)?;
        let branch = self.linear(&mut b, &attention, &matrices[3], query, self.hidden)?;
        let skip = self.residual(&mut b, &x, &branch, TRACE)?;
        let m = self.norm(&mut b, &skip, &gains[3])?;
        let gate = self.linear(&mut b, &m, &matrices[4], self.hidden, self.intermediate)?;
        let up = self.linear(&mut b, &m, &matrices[5], self.hidden, self.intermediate)?;
        let activation_max = (1i128 << (self.activation_bits - 1)) - 1;
        // Inside the LUT domain the table already satisfies the range. Above it,
        // the endpoint is increased by at most the excess of the largest input.
        let last = i128::from(self.silu[self.silu.len() - 1]);
        let check_activation = last + (activation_max - SILU_LIMIT).max(0) > activation_max;
        let gated = b.gated_silu(
            &gate,
            &up,
            &self.silu,
            self.activation_bits,
            check_activation,
        )?;
        let down = self.linear(&mut b, &gated, &matrices[6], self.intermediate, self.hidden)?;
        let output = self.residual(&mut b, &skip, &down, OUTPUT)?;
        let output_indices = output.iter().map(|cell| cell.offset).collect();
        let (
            sizes,
            selector_rows,
            digit_sizes,
            equations,
            projections,
            projection_outputs,
            lookups,
            silu,
            maxima,
            exponent,
            score_heads,
            source,
        ) = b.finish()?;
        let domain = format!(
            "qwen3/q10/v3/{}/{}/{}/{}/{}/{}/{}/{:?}/{:?}",
            self.tokens,
            self.hidden,
            self.heads,
            self.kv_heads,
            self.head_width,
            self.intermediate,
            self.exponent_shift,
            self.qk_gain_bits,
            roles,
        )
        .into_bytes();
        Ok((
            Program {
                sizes,
                selector_rows,
                digit_sizes,
                equations,
                projections,
                projection_outputs,
                lookups,
                silu,
                maxima,
                exponent,
                score_heads,
                group_roles: roles,
                hidden_shape: [self.tokens, self.hidden],
                output_indices,
                domain,
                registered_weights: registered.map(|model| model.commitment.clone()),
            },
            source,
        ))
    }

    fn residual(
        &self,
        b: &mut Builder<'_>,
        x: &[Cell],
        y: &[Cell],
        role: usize,
    ) -> Result<Vec<Cell>> {
        x.iter()
            .zip(y)
            .map(|(&x, &y)| {
                let z = b.affine(role, &[(1, x.into()), (1, y.into())])?;
                b.signed(z, self.activation_bits)?;
                Ok(z)
            })
            .collect()
    }

    fn linear(
        &self,
        b: &mut Builder<'_>,
        x: &[Cell],
        w: &[Cell],
        input: usize,
        output: usize,
    ) -> Result<Vec<Cell>> {
        b.project(x, w, input, output, Q.ilog2(), self.activation_bits)
    }

    fn norm(&self, b: &mut Builder<'_>, x: &[Cell], gain: &[Cell]) -> Result<Vec<Cell>> {
        let width = gain.len();
        let mut result = Vec::with_capacity(x.len());
        for row in x.chunks_exact(width) {
            let square = b.dot(row, row)?;
            let scaled = b.affine(TRACE, &[(4096, square.into())])?;
            let mean = b.floor(scaled, width as i128)?;
            let radicand = b.affine(
                TRACE,
                &[(1, mean.into()), (1, (self.epsilon as i128).into())],
            )?;
            let root_bits = self.activation_bits + 6;
            let root = b.sqrt(radicand, root_bits)?;
            let divisor = b.positive_divisor(root, (1u128 << root_bits) - 1)?;
            for (&x, &gain) in row.iter().zip(gain) {
                let n = b.affine(TRACE, &[(Q * 64, x.into())])?;
                let normalized = b.round_div(n, divisor, self.activation_bits)?;
                let raw = b.mul(normalized, gain)?;
                result.push(b.fixed_div(raw, Q, self.activation_bits)?);
            }
        }
        Ok(result)
    }

    fn rotary(
        &self,
        b: &mut Builder<'_>,
        src: &[Cell],
        gain: &[Cell],
        heads: usize,
    ) -> Result<Vec<Cell>> {
        let norm = self.norm(b, src, gain)?;
        let width = self.head_width;
        let half = width / 2;
        let mut result = Vec::with_capacity(norm.len());
        for (i, row) in norm.chunks_exact(width).enumerate() {
            let token = i / heads;
            for d in 0..width {
                let k = token * half + d % half;
                let sin = self.sin[k] as i128 * if d < half { -1 } else { 1 };
                let x = b.affine(
                    TRACE,
                    &[
                        (self.cos[k] as i128, row[d].into()),
                        (sin, row[(d + half) % width].into()),
                    ],
                )?;
                result.push(b.fixed_div(x, Q, self.activation_bits)?);
            }
        }
        Ok(result)
    }

    fn score_gap_bits(&self) -> u32 {
        // sqrt(floor(4096*S/d)+epsilon) rounded down is at least half
        // of 64*sqrt(S/d). When epsilon >= 65 the factor improves to 31/32:
        // above 32 the floor loses at most one, and below 32 epsilon covers it.
        let normalized = if self.epsilon >= 65 {
            (Q as u128 * 32).div_ceil(31) + 1
        } else {
            2 * Q as u128 + 1
        };
        let rotary_squared = self
            .cos
            .iter()
            .zip(&self.sin)
            .map(|(&c, &s)| (c * c + s * s) as u128)
            .max()
            .unwrap();
        let rotary = rotary_squared.isqrt();
        let rotary = rotary + u128::from(rotary * rotary != rotary_squared);
        // Each rounding adds at most half per component. A Q10 RoPE block
        // has operator norm sqrt(cos^2+sin^2)/1024 on each coordinate pair.
        let [q, k] = self.qk_gain_bits.map(|bits| {
            let gain = 1u128 << (bits - 1);
            let norm = (normalized * gain).div_ceil(Q as u128) + 1;
            (norm * rotary).div_ceil(Q as u128) + 1
        });
        let norm_bound = 2 * self.head_width as u128 * q * k;
        let signed_bound =
            2 * self.head_width as u128 * (1u128 << (2 * (self.activation_bits - 1)));
        norm_bound.min(signed_bound).max(1).ilog2() + 1
    }

    fn attention(
        &self,
        b: &mut Builder<'_>,
        q: &[Cell],
        k: &[Cell],
        v: &[Cell],
    ) -> Result<Vec<Cell>> {
        let d = self.head_width;
        b.reserve_exponent(self.tokens, self.heads)?;
        let score_bits = self.score_gap_bits();
        // The zero sentinel represents every address beyond the useful table.
        let last_nonzero = self.exp.iter().rposition(|&weight| weight != 0).unwrap();
        let mut exp = self.exp[..=last_nonzero].to_vec();
        exp.push(0);
        let max_weight = *self.exp.iter().max().ok_or("empty exponent table")? as u128;
        let mut output = vec![None; q.len()];
        let head = |cells: &[Cell], count: usize, h: usize| {
            (0..self.tokens)
                .flat_map(|t| {
                    let start = (t * count + h) * d;
                    cells[start..start + d].iter().copied()
                })
                .collect::<Vec<_>>()
        };
        for h in 0..self.heads {
            let kv = h / (self.heads / self.kv_heads);
            let query = head(q, self.heads, h);
            let key = head(k, self.kv_heads, kv);
            let values = head(v, self.kv_heads, kv);
            let scores = b.causal_scores(&query, &key, d)?;
            let mut weights = Vec::with_capacity(self.tokens);
            let mut denominators = Vec::with_capacity(self.tokens);
            let maxima = b.select_maxima(&scores)?;
            for (row, max) in scores.into_iter().zip(maxima) {
                let mut row_weights = Vec::with_capacity(row.len());
                for score in row {
                    row_weights.push(b.exponent_weight(
                        score,
                        max,
                        &exp,
                        self.exponent_shift,
                        score_bits,
                    )?);
                }
                let terms: Vec<_> = row_weights
                    .iter()
                    .map(|&weight| (1, weight.into()))
                    .collect();
                let denominator = b.affine(TRACE, &terms)?;
                denominators
                    .push(b.positive_divisor(denominator, row_weights.len() as u128 * max_weight)?);
                weights.push(row_weights);
            }
            let numerators = b.weighted_values(&weights, &values, d)?;
            for (t, (row, denominator)) in numerators.chunks_exact(d).zip(denominators).enumerate()
            {
                for (channel, &value) in row.iter().enumerate() {
                    let index = (t * self.heads + h) * d + channel;
                    output[index] = Some(b.round_div(value, denominator, self.activation_bits)?);
                }
            }
        }
        output
            .into_iter()
            .map(|cell| cell.ok_or_else(|| "missing attention output".into()))
            .collect()
    }
}

impl Program {
    pub fn sizes(&self) -> &[usize] {
        &self.sizes
    }

    pub fn commit_selectors(
        &self,
        prover: &super::akita::Prover,
        witness: &super::Witness,
        partitions: &[usize],
        profiles: &[akita_params::GroupCommitPhaseParams],
    ) -> Result<Vec<super::akita::GroupWitness>> {
        prover.commit_selectors(
            &self.lookups,
            self.silu.as_ref().map(|gate| &gate.lookup),
            witness,
            partitions,
            profiles,
        )
    }

    pub fn selector_rows(&self) -> usize {
        self.selector_rows
    }

    pub fn bind(self, groups: Vec<Group>, selectors: Vec<Group>) -> Result<Segment> {
        self.bind_sharded(groups, Vec::new(), selectors)
    }

    /// Bind consecutive trace shards without changing logical tensor indices.
    pub fn bind_sharded(
        self,
        groups: Vec<Group>,
        partitions: Vec<usize>,
        selectors: Vec<Group>,
    ) -> Result<Segment> {
        let spans = super::group_spans(&groups, &partitions)?;
        if spans.len() != self.sizes.len()
            || spans
                .iter()
                .zip(&self.sizes)
                .any(|(span, &size)| !span.covers(size))
        {
            return Err("commitment domains do not cover this Qwen3 program".into());
        }
        let trace = self.group_roles[TRACE];
        if spans
            .iter()
            .enumerate()
            .any(|(role, span)| role != trace && span.shards != 1)
            || (spans[trace].shards != 1
                && self
                    .group_roles
                    .iter()
                    .filter(|&&group| group == trace)
                    .count()
                    != 1)
        {
            return Err("only a dedicated trace group can be sharded".into());
        }
        let weight = spans[self.group_roles[WEIGHTS]].start;
        if self
            .registered_weights
            .as_ref()
            .is_some_and(|model| *model != groups[weight])
        {
            return Err("segment weight commitment differs from the registered model".into());
        }
        let input = self.input_group();
        let output = self.output_group();
        let dedicated = self
            .group_roles
            .iter()
            .filter(|&&group| group == input)
            .count()
            == 1
            && self
                .group_roles
                .iter()
                .filter(|&&group| group == output)
                .count()
                == 1;
        Ok(Segment {
            domain: self.domain,
            equations: self.equations,
            projections: self.projections,
            projection_outputs: self.projection_outputs,
            lookups: self.lookups,
            silu: self.silu,
            maxima: self.maxima,
            exponent: self.exponent,
            score_heads: self.score_heads,
            groups,
            selectors,
            digit_sizes: self.digit_sizes,
            partitions,
            boundary: dedicated.then_some(super::Boundary {
                input: spans[input].start,
                output: spans[output].start,
                tokens: self.hidden_shape[0],
                hidden: self.hidden_shape[1],
            }),
        })
    }

    pub fn input_group(&self) -> usize {
        self.group_roles[INPUT]
    }
    pub fn output_indices(&self) -> &[usize] {
        &self.output_indices
    }

    pub fn output_group(&self) -> usize {
        self.group_roles[OUTPUT]
    }
}
