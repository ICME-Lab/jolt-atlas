//! Public Q10 Qwen3 layer program. Compilation reads no private tensor values.
mod circuit;

use super::{shout::Lookup, Equation, Group, Result, Segment};
use circuit::{Builder, Cell, NativeKind, NativeRegion};

pub(super) const Q: i128 = 1024;
const MLP_BITS: u32 = 20;
const GATED_BITS: u32 = 2 * MLP_BITS - Q.ilog2();

fn norm_reciprocal_bits(epsilon: i64, scale: i128) -> u32 {
    let root = (epsilon as u64).isqrt() as i128;
    ((64 * Q * scale + root / 2) / root).ilog2() + 1
}

fn norm_ratio(width: usize) -> (u32, usize) {
    let gcd = 1 << width.trailing_zeros().min(12);
    (4096 / gcd, width / gcd as usize)
}

fn norm_mean_bound(bits: u32) -> u128 {
    4096 * (1_u128 << (2 * (bits - 1)))
}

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
    pub compact_nonlinear: bool,
    pub reuse_exponent_quotient: bool,
    pub gated_bits: u32,
    /// Keep the exact up dot and round the gated product to Q8.
    pub mlp_q8: bool,
    /// Per-query-head recent widths, with zero denoting full causal attention.
    pub attention_windows: Vec<usize>,
    pub qk_gain_bits: [u32; 2],
    pub epsilon: i64,
    pub exponent_shift: u32,
    pub cos: Vec<i64>,
    pub sin: Vec<i64>,
    pub exp: Vec<i64>,
    pub silu: Vec<i64>,
    /// Enable only for a trusted statement with certified projection bounds.
    pub virtual_projections: bool,
}

pub type GroupRoles = [usize; 3];
const INPUT: usize = 0;
const WEIGHTS: usize = 1;
const OUTPUT: usize = 2;

/// Model parameters whose integer range was checked at registration.
pub struct RegisteredWeights {
    commitment: Group,
    shape: [usize; 5],
    bits: u32,
    qk_gain_bits: [u32; 2],
}

pub struct Program {
    sizes: Vec<usize>,
    native: Vec<NativeRegion>,
    selector_rows: usize,
    digit_sizes: [usize; super::selector::BITS],
    equations: Vec<Equation>,
    projections: Vec<super::projection::Projection>,
    projection_outputs: Vec<super::projection::OutputDigits>,
    lookups: Vec<Lookup>,
    silu: Option<super::silu::Gate>,
    attention: Vec<super::attention::Head>,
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
    fn nonlinear_scale(&self) -> i128 {
        if self.compact_nonlinear { 16 } else { Q }
    }

    fn norm_scale(&self) -> i128 {
        1 << if self.compact_nonlinear { 14 } else { 16 }
    }

    fn gate_width(&self) -> u32 {
        self.activation_bits.min(MLP_BITS) - (Q / self.nonlinear_scale()).ilog2()
    }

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
        if (self.mlp_q8 && !self.reuse_exponent_quotient) || !(2..=GATED_BITS).contains(&self.gated_bits)
            || (!self.compact_nonlinear && (self.gated_bits != GATED_BITS || self.reuse_exponent_quotient))
            || (self.compact_nonlinear && self.epsilon < 65)
            || tokens == 0
            || hidden == 0
            || kv_heads == 0
            || heads == 0
            || heads % kv_heads != 0
            || (!self.attention_windows.is_empty()
                && (self.attention_windows.len() != heads
                    || self.attention_windows.iter().any(|&width| width > 65535)
                    || self.attention_windows.chunks_exact(heads / kv_heads)
                        .any(|group| group.iter().any(|&width| width != group[0]))))
            || head_width == 0
            || head_width % 2 != 0
            || intermediate == 0
            || self.epsilon <= 0
            || self.epsilon as u128 >= FIELD_MARGIN
            || self.exponent_shift > 32
            || !(12..=24).contains(&self.activation_bits)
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
                .any(|x| x.unsigned_abs() > self.nonlinear_scale() as u64)
            || self.exp.len() < 2
            || self.exp.len() >= 1 << 16
            || self.exp[0] == 0
            || self.exp.iter().any(|&x| !(0..=4096).contains(&x))
            || self.silu.len() != 32 * self.nonlinear_scale() as usize + 1
            || self
                .silu
                .iter()
                .any(|x| x.unsigned_abs() >= 1 << (self.gate_width() - 1))
        {
            return Err("invalid public Qwen3 tables".into());
        }
        let activation = 1_u128 << (self.activation_bits - 1);
        let weight = 1_u128 << (self.weight_bits - 1);
        let root_limit = 1_u128 << (self.activation_bits + 6);
        let reciprocal_limit = 1_u128 << norm_reciprocal_bits(self.epsilon, self.norm_scale());
        if (2 * root_limit * reciprocal_limit + 4 * root_limit + 2 * (64 * Q * self.norm_scale()) as u128)
            >= FIELD_MARGIN
            || activation * reciprocal_limit + activation * self.norm_scale() as u128 >= FIELD_MARGIN
        {
            return Err("Qwen3 RMSNorm reciprocal exceeds the fp64 margin".into());
        }
        for width in [hidden, head_width] {
            let (factor, divisor) = norm_ratio(width);
            let mean = norm_mean_bound(self.activation_bits);
            let lhs = activation * activation * factor as u128 * width as u128;
            let rhs = (1_u128 << (mean.ilog2() + 1)) * divisor as u128
                + (divisor as u128).next_power_of_two();
            if lhs.max(rhs) >= FIELD_MARGIN {
                return Err("Qwen3 RMSNorm exceeds the fp64 margin".into());
            }
        }
        // mean = floor(4096 * sum(x²) / width) and epsilon >= 1 imply
        // |x| / root <= sqrt(width) / 32 for the positive integer root.
        let width = hidden.max(head_width) as u128;
        let ceil_root = width.isqrt();
        let ceil_root = ceil_root + u128::from(ceil_root * ceil_root != width);
        let gain_bits = self
            .qk_gain_bits
            .into_iter()
            .fold(self.weight_bits, u32::max);
        let gain = 1u128 << (gain_bits - 1);
        let unrounded = 2 * ceil_root * Q as u128 * self.norm_scale() as u128 + activation;
        let divisor = (Q * self.norm_scale()) as u128;
        if unrounded * gain + (activation + 2) * divisor >= FIELD_MARGIN {
            return Err("Qwen3 fused RMSNorm exceeds the fp64 margin".into());
        }
        let gated = 1_u128 << (self.gated_bits - 1);
        for bound in [
            // The down equation uses the difference of two bounded residuals.
            gated * weight * intermediate as u128 + 2 * activation * Q as u128 + Q as u128,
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
    /// Check the omitted signed output ranges against the checkpoint that
    /// supplies the weight commitment. The caller must authenticate those weights.
    pub fn certify_virtual_projections(&mut self, weights: &[i64]) -> Result<()> {
        self.validate()?;
        self.check_weight_values(weights)?;
        let h = self.hidden;
        let q = self.heads * self.head_width;
        let kv = self.kv_heads * self.head_width;
        let m = self.intermediate;
        let matrices = [q * h, kv * h, kv * h, h * q, m * h, m * h, h * m];
        let gain_start: usize = matrices.iter().sum();
        let post = gain_start + h + 2 * self.head_width;
        let ceil_sqrt = |x: u128| {
            let root = x.isqrt();
            root + u128::from(root * root != x)
        };
        // |x|/root <= sqrt(width)/32 from the checked RMS statistics.
        let scale = Q as u128;
        let activation = 1u128 << (self.activation_bits - 1);
        let norm = ceil_sqrt(h as u128) * (2 * scale + activation.div_ceil(2 * self.norm_scale() as u128));
        let mut offset = 0;
        for (i, size) in matrices.into_iter().enumerate() {
            if matches!(i, 0 | 1 | 2 | 4 | 5) {
                let start = if i < 3 { gain_start } else { post };
                let gains = &weights[start..start + h];
                let (limit, divisor) = if i < 3 {
                    (activation, scale * scale)
                } else if i == 4 {
                    (1 << (self.gate_width() - 1), scale * scale * (Q / self.nonlinear_scale()) as u128)
                } else {
                    if self.mlp_q8 {
                        (1 << (self.activation_bits.min(MLP_BITS) + Q.ilog2() - 1), scale)
                    } else {
                        (1 << (self.activation_bits.min(MLP_BITS) - 1), scale * scale)
                    }
                };
                for row in weights[offset..offset + size].chunks_exact(h) {
                    let mut squared = 0u128;
                    let mut l1 = 0u128;
                    for (&weight, &gain) in row.iter().zip(gains) {
                        let weight = u128::from(weight.unsigned_abs());
                        let scaled = weight * u128::from(gain.unsigned_abs());
                        squared = squared
                            .checked_add(scaled * scaled)
                            .ok_or("projection norm overflow")?;
                        l1 += weight;
                    }
                    let bound = (2 * norm * ceil_sqrt(squared) + scale * l1 + divisor)
                        .div_ceil(2 * divisor);
                    if bound >= limit {
                        return Err(
                            format!("projection {i} cannot omit the signed output range").into(),
                        );
                    }
                }
            }
            offset += size;
        }
        self.virtual_projections = true;
        Ok(())
    }

    pub fn compile(&self, group_roles: GroupRoles) -> Result<Program> {
        let (program, _) = self.build(group_roles, None, None, false, false, true)?;
        Ok(program)
    }

    pub fn execute(
        &self,
        group_roles: GroupRoles,
        input: &[i64],
        weights: &[i64],
    ) -> Result<super::Witness> {
        let (_, source) = self.build(
            group_roles,
            Some((input, weights)),
            None,
            false,
            false,
            true,
        )?;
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
        Ok(self
            .build(roles, None, Some(weights), false, false, true)?
            .0)
    }

    pub fn execute_registered(
        &self,
        roles: GroupRoles,
        model: &RegisteredWeights,
        input: &[i64],
        weights: &[i64],
    ) -> Result<super::Witness> {
        self.build(
            roles,
            Some((input, weights)),
            Some(model),
            false,
            false,
            true,
        )?
        .1
        .ok_or_else(|| "missing Qwen3 witness".into())
    }

    pub fn trace_registered(
        &self,
        roles: GroupRoles,
        input: &[i64],
        weights: &[i64],
    ) -> Result<super::Witness> {
        self.validate()?;
        self.check_weight_values(weights)?;
        self.build(roles, Some((input, weights)), None, true, false, true)?
            .1
            .ok_or_else(|| "missing Qwen3 witness".into())
    }

    /// Get the public group capacities before registering the model weights.
    pub fn registered_sizes(&self, roles: GroupRoles) -> Result<Vec<usize>> {
        Ok(self.registered_layout(roles)?.0)
    }

    pub fn registered_layout(&self, roles: GroupRoles) -> Result<(Vec<usize>, usize)> {
        let (program, _) = self.build(roles, None, None, true, false, true)?;
        Ok((program.sizes, program.selector_rows))
    }

    /// The chain verifier supplies the width proved for the same incoming commitment.
    pub fn compile_cuda(
        &self,
        weights: &RegisteredWeights,
        input_range: Option<u32>,
    ) -> Result<Program> {
        Ok(self
            .build(
                [0, 1, 2],
                None,
                Some(weights),
                false,
                false,
                self.check_input_range(input_range)?,
            )?
            .0)
    }

    fn check_input_range(&self, prior: Option<u32>) -> Result<bool> {
        if prior == Some(0) {
            return Err("invalid Qwen3 carried input range".into());
        }
        Ok(prior.is_none_or(|bits| bits > self.activation_bits))
    }

    /// Encode the exact native selector destinations from a public checkpoint
    /// header. This uses the same allocation order as the verifier's program.
    pub fn write_cuda_selector_layout(&self, mut out: impl std::io::Write) -> Result<()> {
        self.write_cuda_selector_layout_with_range(&mut out, None)
    }

    fn native_layout(&self, input_range: Option<u32>) -> Result<Program> {
        Ok(self.build([0, 1, 2], None, None, true, true, self.check_input_range(input_range)?)?.0)
    }

    pub fn cuda_selector_rows(&self, input_range: Option<u32>) -> Result<usize> {
        Ok(self.native_layout(input_range)?.selector_rows())
    }

    pub fn write_cuda_selector_layout_with_range(
        &self,
        mut out: impl std::io::Write,
        input_range: Option<u32>,
    ) -> Result<()> {
        let program = self.native_layout(input_range)?;
        let mut header = vec![program.selector_rows];
        header.extend(program.digit_sizes);
        header.extend([
            program.native.len(),
            self.tokens,
            self.heads,
            self.head_width,
            self.intermediate,
            self.exponent_table().len(),
            self.silu.len(),
        ]);
        let words = |out: &mut dyn std::io::Write, xs: &[usize]| -> Result<()> {
            for &x in xs {
                out.write_all(&u64::try_from(x)?.to_le_bytes())?;
            }
            Ok(())
        };
        let field = |out: &mut dyn std::io::Write,
                     field: Option<&super::projection::OutputDigits>| {
            if let Some(field) = field {
                words(out, &[field.bits as usize, field.offset() as usize])?;
                for column in &field.columns {
                    words(out, &[column.width, column.start, column.stride])?;
                }
                Ok(())
            } else {
                words(out, &[0, 0])
            }
        };
        out.write_all(if self.reuse_exponent_quotient { b"QW17DIG3" } else { b"QW16DIG3" })?;
        if self.reuse_exponent_quotient {
            header.push(self.exponent_selector_chunks());
        }
        words(&mut out, &header)?;
        for region in &program.native {
            words(
                &mut out,
                &[region.kind as usize, region.len, region.fields.len()],
            )?;
            for value in &region.fields {
                field(&mut out, value.as_ref())?;
            }
        }
        words(
            &mut out,
            &[
                program.projection_outputs.len(),
                super::projection::OutputDigits::group(0),
                super::selector::FIRST_DIGIT_GROUP,
            ],
        )?;
        for output in &program.projection_outputs {
            words(&mut out, &[output.len])?;
            if let Some(source) = output.source {
                words(&mut out, &[0, source])?;
            } else {
                field(&mut out, Some(output))?;
            }
        }
        Ok(())
    }

    fn build(
        &self,
        roles: GroupRoles,
        source: Option<(&[i64], &[i64])>,
        registered: Option<&RegisteredWeights>,
        sizing: bool,
        native: bool,
        check_input: bool,
    ) -> Result<(Program, Option<super::Witness>)> {
        self.validate()?;
        if roles.iter().any(|&role| role >= roles.len())
            || (0..=*roles.iter().max().unwrap()).any(|role| !roles.contains(&role))
        {
            return Err("invalid Qwen3 commitment group numbering".into());
        }
        let mut b = Builder::new(roles, source, !sizing && source.is_none(), native);
        b.virtual_projections = self.virtual_projections;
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
        b.native_region(
            NativeKind::Input,
            x.len(),
            &[if check_input { self.activation_bits } else { 0 }],
            1,
        );
        if check_input {
            for &cell in &x {
                b.signed(cell, self.activation_bits)?;
            }
        }

        let u = self.norm(&mut b, &x, &gains[0])?;
        let q = self.linear(&mut b, &u, &matrices[0], self.hidden, query)?;
        let k = self.linear(&mut b, &u, &matrices[1], self.hidden, kv)?;
        let v = self.linear(&mut b, &u, &matrices[2], self.hidden, kv)?;
        let q = self.rotary(&mut b, &q, &gains[1], self.heads)?;
        let k = self.rotary(&mut b, &k, &gains[2], self.kv_heads)?;
        let attention = self.attention(&mut b, &q, &k, &v)?;
        let branch = self.linear(&mut b, &attention, &matrices[3], query, self.hidden)?;
        let skip = b.add_internal(&x, &branch, self.activation_bits)?;
        let m = self.norm(&mut b, &skip, &gains[3])?;
        let mlp_bits = self.activation_bits.min(MLP_BITS);
        let gate = b.project(
            &m,
            &matrices[4],
            self.hidden,
            self.intermediate,
            2 * Q.ilog2() - self.nonlinear_scale().ilog2(),
            self.gate_width(),
            None,
        )?;
        let up = b.project(
            &m,
            &matrices[5],
            self.hidden,
            self.intermediate,
            if self.mlp_q8 { 0 } else { Q.ilog2() },
            if self.mlp_q8 { mlp_bits + Q.ilog2() } else { mlp_bits },
            None,
        )?;
        let activation_max = (1i128 << (self.gate_width() - 1)) - 1;
        // Above the LUT domain the endpoint is increased by at most the excess.
        let last = i128::from(self.silu[self.silu.len() - 1]);
        let check_activation = last + (activation_max - 16 * self.nonlinear_scale()).max(0) > activation_max;
        let product_shift = if self.mlp_q8 { 16 } else { self.nonlinear_scale().ilog2() };
        let gated = b
            .gated_silu(&gate, &up, &self.silu, self.gate_width(), self.gated_bits, product_shift,
                        check_activation)
            .map_err(|error| format!("gated SiLU: {error}"))?;
        let output = b.project(
            &gated,
            &matrices[6],
            self.intermediate,
            self.hidden,
            if self.mlp_q8 { 8 } else { Q.ilog2() },
            self.activation_bits,
            Some((&skip, OUTPUT)),
        )?;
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
            attention,
            maxima,
            exponent,
            score_heads,
            source,
            native,
        ) = b.finish()?;
        let mut domain = format!(
            "qwen3/q10/v5/{}/{}/{}/{}/{}/{}/{}/{:?}/{:?}",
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
        if self.compact_nonlinear {
            domain.extend_from_slice(
                format!("/compact/{}/{}", self.gated_bits, self.reuse_exponent_quotient).as_bytes(),
            );
        }
        if self.mlp_q8 {
            domain.extend_from_slice(b"/mlp-q8");
        }
        if !self.attention_windows.is_empty() {
            domain.extend_from_slice(b"/attention-windows");
            for &window in &self.attention_windows {
                domain.extend_from_slice(&(window as u16).to_le_bytes());
            }
        }
        Ok((
            Program {
                sizes,
                native,
                selector_rows,
                digit_sizes,
                equations,
                projections,
                projection_outputs,
                lookups,
                silu,
                attention,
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

    fn linear(
        &self,
        b: &mut Builder<'_>,
        x: &[Cell],
        w: &[Cell],
        input: usize,
        output: usize,
    ) -> Result<Vec<Cell>> {
        b.project(x, w, input, output, Q.ilog2(), self.activation_bits, None)
    }

    fn norm(&self, b: &mut Builder<'_>, x: &[Cell], gain: &[Cell]) -> Result<Vec<Cell>> {
        b.norm(x, gain, self.epsilon, self.activation_bits, self.norm_scale())
    }

    fn rotary(
        &self,
        b: &mut Builder<'_>,
        src: &[Cell],
        gain: &[Cell],
        heads: usize,
    ) -> Result<Vec<Cell>> {
        let norm = self.norm(b, src, gain)?;
        b.rotary(
            &norm,
            heads,
            self.head_width,
            &self.cos,
            &self.sin,
            self.activation_bits,
            self.nonlinear_scale(),
        )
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
        let normalized = normalized + if self.compact_nonlinear {
            (1u128 << (self.activation_bits - 1)).div_ceil(2 * self.norm_scale() as u128)
        } else {
            0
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
            (norm * rotary).div_ceil(self.nonlinear_scale() as u128) + 1
        });
        let norm_bound = 2 * self.head_width as u128 * q * k;
        let signed_bound =
            2 * self.head_width as u128 * (1u128 << (2 * (self.activation_bits - 1)));
        norm_bound.min(signed_bound).max(1).ilog2() + 1
    }

    pub fn exponent_selector_chunks(&self) -> usize {
        if self.reuse_exponent_quotient {
            usize::max(2, self.score_gap_bits().saturating_sub(self.exponent_shift).div_ceil(4) as usize)
        } else {
            self.exponent_table().len().next_power_of_two().ilog2().div_ceil(4) as usize
        }
    }

    /// Public parameters and table used by the CUDA trace fixture.
    pub fn cuda_trace_layout(&self) -> Result<(Vec<i64>, u32, bool)> {
        self.validate()?;
        let bits = self.gate_width();
        let max = (1i128 << (bits - 1)) - 1;
        let silu_check =
            i128::from(self.silu[self.silu.len() - 1]) + (max - 16 * self.nonlinear_scale()).max(0) > max;
        Ok((self.exponent_table(), self.score_gap_bits(), silu_check))
    }

    fn exponent_table(&self) -> Vec<i64> {
        let last = self.exp.iter().rposition(|&weight| weight != 0).unwrap();
        let mut table = self.exp[..=last].to_vec();
        table.push(0);
        table
    }

    fn attention(
        &self,
        b: &mut Builder<'_>,
        q: &[Cell],
        k: &[Cell],
        v: &[Cell],
    ) -> Result<Vec<Cell>> {
        let table = self.exponent_table();
        let chunks = if self.reuse_exponent_quotient { self.exponent_selector_chunks() } else { 0 };
        if chunks > 5 || (chunks != 0 && table.len() != 64) {
            return Err("unsupported compact exponent quotient layout".into());
        }
        b.attention(
            q,
            k,
            v,
            self.tokens,
            self.heads,
            self.kv_heads,
            self.head_width,
            &table,
            self.exponent_shift,
            self.score_gap_bits(),
            self.activation_bits,
            chunks,
            &self.attention_windows,
        )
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

    /// Bind the input, registered weights, output, and native selector commitments.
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
        if spans.iter().any(|span| span.shards != 1) {
            return Err(
                "Qwen3 uses one commitment for each boundary tensor or registered weight group"
                    .into(),
            );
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
            attention: self.attention,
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
