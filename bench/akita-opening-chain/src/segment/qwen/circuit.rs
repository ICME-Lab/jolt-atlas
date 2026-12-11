use std::{
    collections::HashMap,
    hash::{DefaultHasher, Hash, Hasher},
    sync::Arc,
};

use crate::segment::{
    attention,
    exponent::{Relation, Row},
    layout::{Packed, Sequence},
    maximum::Selection,
    projection::{Matrix, OutputDigits, Projection},
    scalar, scores, selector,
    shout::Lookup,
    silu, Equation, Operand, Result, Term, Witness, EXPONENT_VALUE_GROUP, MAXIMUM_GROUP,
};

use super::{GroupRoles, Q};

#[derive(Clone, Copy)]
pub(super) struct Cell {
    group: usize,
    pub(super) offset: usize,
}

#[derive(Clone, Copy)]
pub(super) enum Value {
    Public(i128),
    Private(Cell),
}

impl From<Cell> for Value {
    fn from(value: Cell) -> Self {
        Self::Private(value)
    }
}
impl From<i128> for Value {
    fn from(value: i128) -> Self {
        Self::Public(value)
    }
}

impl Value {
    fn group(self) -> Option<usize> {
        match self {
            Self::Public(_) => None,
            Self::Private(cell) => Some(cell.group),
        }
    }
}

type Form = (i128, Value, Value);
type Kind = Vec<(i128, Option<usize>, Option<usize>)>;

struct Arithmetic {
    kind: Kind,
    operands: Vec<Sequence>,
}

fn packed(group: Option<usize>, values: Sequence, live: usize, stride: usize) -> Operand {
    Operand::Packed {
        group,
        layout: Arc::new(Packed {
            values,
            live,
            stride,
        }),
    }
}

#[repr(u8)]
#[derive(Clone, Copy)]
pub(super) enum NativeKind {
    Input,
    Projection,
    NormRows,
    NormEntries,
    Rotary,
    Residual,
    Winner,
    Gap,
    Denominator,
    Attention,
    Silu,
}

pub(super) struct NativeRegion {
    pub kind: NativeKind,
    pub len: usize,
    pub fields: Vec<Option<OutputDigits>>,
}

type Finished = (
    Vec<usize>,
    usize,
    [usize; selector::BITS],
    Vec<Equation>,
    Vec<Projection>,
    Vec<OutputDigits>,
    Vec<Lookup>,
    Option<silu::Gate>,
    Vec<attention::Head>,
    Vec<Selection>,
    Option<Relation>,
    Vec<scores::Head>,
    Option<Witness>,
    Vec<NativeRegion>,
);

pub(super) struct Builder<'a> {
    pub(super) virtual_projections: bool,
    projection_count: usize,
    roles: GroupRoles,
    emit: bool,
    sizes: Vec<usize>,
    selector_rows: usize,
    digit_sizes: [usize; selector::BITS],
    digit_keys: [selector::Digits; selector::BITS],
    small: HashMap<u64, Vec<Arithmetic>>,
    projections: Vec<Projection>,
    projection_outputs: Vec<OutputDigits>,
    equations: Vec<Equation>,
    projected_values: Vec<Vec<i32>>,
    mlp_ranges: [(i64, i64); 3],
    silu: Option<silu::Gate>,
    silu_addresses: Vec<u16>,
    attention: Vec<attention::Head>,
    maxima_values: Vec<i64>,
    maxima_count: usize,
    exponent_table: Vec<i64>,
    maxima: Vec<Selection>,
    exponent: Vec<Row>,
    exponent_layout: Option<(u32, u32, i64)>,
    exponent_addresses: Vec<u32>,
    quotient_chunks: usize,
    score_heads: Vec<scores::Head>,
    score_count: usize,
    score_values: Vec<i64>,
    source: Option<(&'a [i64], &'a [i64])>,
    witness: Option<Vec<Vec<i64>>>,
    consumed: [usize; 2],
    native: Option<Vec<NativeRegion>>,
}

impl<'a> Builder<'a> {
    pub(super) fn new(
        roles: GroupRoles,
        source: Option<(&'a [i64], &'a [i64])>,
        emit: bool,
        native: bool,
    ) -> Self {
        let groups = roles.iter().copied().max().unwrap() + 1;
        Self {
            virtual_projections: false,
            projection_count: 0,
            roles,
            emit,
            sizes: vec![0; groups],
            selector_rows: 0,
            digit_sizes: [0; selector::BITS],
            digit_keys: Default::default(),
            small: HashMap::new(),
            projections: Vec::new(),
            projection_outputs: Vec::new(),
            equations: Vec::new(),
            projected_values: Vec::new(),
            mlp_ranges: [(i64::MAX, i64::MIN); 3],
            silu: None,
            silu_addresses: Vec::new(),
            attention: Vec::new(),
            maxima_values: Vec::new(),
            maxima_count: 0,
            exponent_table: Vec::new(),
            maxima: Vec::new(),
            exponent: Vec::new(),
            exponent_layout: None,
            exponent_addresses: Vec::new(),
            quotient_chunks: 0,
            score_heads: Vec::new(),
            score_count: 0,
            score_values: Vec::new(),
            source,
            witness: source.map(|_| vec![Vec::new(); groups]),
            consumed: [0; 2],
            native: native.then(Vec::new),
        }
    }

    pub(super) fn native_region(
        &mut self,
        kind: NativeKind,
        len: usize,
        widths: &[u32],
        signed: usize,
    ) {
        if let Some(regions) = &mut self.native {
            let fields = widths
                .iter()
                .enumerate()
                .map(|(i, &bits)| {
                    (bits != 0).then(|| {
                        OutputDigits::interleaved(
                            len,
                            self.digit_sizes,
                            widths,
                            i,
                            signed >> i & 1 != 0,
                        )
                    })
                })
                .collect();
            regions.push(NativeRegion { kind, len, fields });
        }
    }

    fn read(&self, value: Value) -> i128 {
        match value {
            Value::Public(value) => value,
            Value::Private(cell) if cell.group == MAXIMUM_GROUP => {
                self.maxima_values[cell.offset] as i128
            }
            Value::Private(cell) if cell.group == EXPONENT_VALUE_GROUP => {
                i128::from(self.exponent_table[(self.exponent_addresses[cell.offset] as usize).min(self.exponent_table.len() - 1)])
            }
            Value::Private(cell) if cell.group == scores::GROUP => {
                self.score_values[cell.offset] as i128
            }
            Value::Private(cell)
                if let Some(values) = OutputDigits::get(&self.projected_values, cell.group) =>
            {
                i128::from(values[cell.offset])
            }
            Value::Private(cell) => self.witness.as_ref().unwrap()[cell.group][cell.offset] as i128,
        }
    }

    fn put(&mut self, role: usize, value: impl FnOnce(&Self) -> i128) -> Result<Cell> {
        let group = self.roles[role];
        let offset = self.sizes[group];
        self.sizes[group] += 1;
        if self.witness.is_some() {
            let value = i64::try_from(value(self))?;
            self.witness.as_mut().unwrap()[group].push(value);
        }
        Ok(Cell { group, offset })
    }

    pub(super) fn input(&mut self, role: usize, len: usize) -> Result<Vec<Cell>> {
        let start = self.consumed[role];
        self.consumed[role] += len;
        if let Some((input, weights)) = self.source {
            let source = [input, weights][role];
            if self.consumed[role] > source.len() {
                return Err("Qwen3 tensor data are truncated".into());
            }
        }
        (start..start + len)
            .map(|i| {
                self.put(role, |b| {
                    let (input, weights) = b.source.unwrap();
                    [input, weights][role][i] as i128
                })
            })
            .collect()
    }

    fn constrain(&mut self, forms: impl IntoIterator<Item = Form> + Clone) -> Result<()> {
        if !self.emit {
            return Ok(());
        }
        let shape = || {
            forms
                .clone()
                .into_iter()
                .map(|(scale, a, b)| (scale, a.group(), b.group()))
        };
        let mut hash = DefaultHasher::new();
        for term in shape() {
            term.hash(&mut hash);
        }
        let batches = self.small.entry(hash.finish()).or_default();
        let batch = match batches
            .iter_mut()
            .find(|batch| batch.kind.iter().copied().eq(shape()))
        {
            Some(batch) => batch,
            None => {
                let kind: Kind = shape().collect();
                let operands = (0..kind.len() * 2).map(|_| Sequence::default()).collect();
                batches.push(Arithmetic { kind, operands });
                batches.last_mut().unwrap()
            }
        };
        for (column, value) in batch
            .operands
            .iter_mut()
            .zip(forms.into_iter().flat_map(|(_, a, b)| [a, b]))
        {
            column.push(match value {
                Value::Private(cell) => i64::try_from(cell.offset)?,
                Value::Public(value) => i64::try_from(value)?,
            });
        }
        Ok(())
    }

    /// Generate the lookup digits of a derived integer. Its affine or
    /// contraction relation authenticates their reconstruction.
    fn digits(&mut self, value: Option<i128>, bits: u32) -> Result<Vec<Cell>> {
        if bits >= 63 || value.is_some_and(|value| !(0..1i128 << bits).contains(&value)) {
            return Err(
                format!("Qwen3 value {value:?} outside its {bits}-bit unsigned range").into(),
            );
        }
        self.selector_rows += bits.div_ceil(4) as usize;
        if !self.emit && self.witness.is_none() && self.native.is_none() {
            return Ok(Vec::new());
        }
        let mut digits = Vec::new();
        for shift in (0..bits).step_by(4) {
            let width = (bits - shift).min(4) as usize;
            let offset = self.digit_sizes[width - 1];
            self.digit_sizes[width - 1] += 1;
            if let Some(value) = value {
                self.digit_keys[width - 1].push(((value >> shift) & ((1 << width) - 1)) as u8);
            }
            if self.emit {
                digits.push(Cell {
                    group: selector::FIRST_DIGIT_GROUP + (width - 1),
                    offset,
                });
            }
        }
        Ok(digits)
    }

    fn unsigned_form(&mut self, terms: &[(i128, Value)], bits: u32) -> Result<()> {
        let value = self.witness.as_ref().map(|_| {
            terms
                .iter()
                .map(|&(coeff, value)| coeff * self.read(value))
                .sum()
        });
        let digits = self.digits(value, bits)?;
        if self.emit {
            let columns = digits
                .iter()
                .zip((0..bits).step_by(4))
                .map(|(&digit, shift)| (1 << shift, digit.into(), 1.into()));
            self.constrain(terms.iter().map(|&(c, v)| (-c, v, 1.into())).chain(columns))?;
        }
        Ok(())
    }

    pub(super) fn signed(&mut self, value: Cell, bits: u32) -> Result<()> {
        self.unsigned_form(
            &[(1, value.into()), (1, (1i128 << (bits - 1)).into())],
            bits,
        )
    }

    pub(super) fn project(
        &mut self,
        activations: &[Cell],
        weights: &[Cell],
        input: usize,
        output: usize,
        shift: u32,
        activation_bits: u32,
        residual: Option<(&[Cell], usize)>,
    ) -> Result<Vec<Cell>> {
        let tokens = activations.len() / input;
        let cells = tokens
            .checked_mul(output)
            .ok_or("projection result overflow")?;
        let virtual_output =
            self.virtual_projections && matches!(self.projection_count, 0 | 1 | 2 | 4 | 5);
        self.projection_count += 1;
        self.native_region(
            NativeKind::Projection,
            cells,
            &[shift, if virtual_output { 0 } else { activation_bits }],
            2,
        );
        let divisor = 1i128 << shift;
        let half = divisor / 2;
        let group = OutputDigits::group(self.projection_outputs.len());
        let mut encoding = OutputDigits::new(cells, activation_bits, self.digit_sizes, shift);
        if virtual_output {
            encoding.columns.clear();
            encoding.source = Some(self.projection_count);
        }
        let signed_offset = i128::from(encoding.offset());
        let skip = residual.map(|(skip, _)| skip);
        if skip.is_some_and(|skip| skip.len() != cells) {
            return Err("projection residual has the wrong shape".into());
        }
        let mut result = Vec::with_capacity(cells);
        let mut digit_columns = vec![Vec::new(); shift.div_ceil(4) as usize];
        let mut values = if self.witness.is_some() {
            Vec::with_capacity(cells)
        } else {
            Vec::new()
        };
        for row in activations.chunks_exact(input) {
            for weight in weights.chunks_exact(input) {
                let adjusted: Option<i128> = self.witness.as_ref().map(|_| {
                    half + row
                        .iter()
                        .zip(weight)
                        .map(|(&a, &b)| self.read(a.into()) * self.read(b.into()))
                        .sum::<i128>()
                });
                let digits = self.digits(adjusted.map(|n| n.rem_euclid(divisor)), shift)?;
                let quotient = adjusted.map(|n| n.div_euclid(divisor));
                let q = if let Some((skip, role)) = residual {
                    let prior = skip[result.len()];
                    let out = self.put(role, |b| quotient.unwrap() + b.read(prior.into()))?;
                    self.signed(out, activation_bits)?;
                    if let Some(down) = quotient {
                        let hidden = self.read(out.into());
                        self.record_mlp_range(1, down)?;
                        self.record_mlp_range(2, hidden)?;
                    }
                    out
                } else {
                    if !virtual_output {
                        self.digits(quotient.map(|q| q + signed_offset), activation_bits)?;
                    }
                    if let Some(q) = quotient {
                        values.push(i32::try_from(q)?);
                    }
                    Cell {
                        group,
                        offset: result.len(),
                    }
                };
                for (column, digit) in digit_columns.iter_mut().zip(digits) {
                    column.push(digit);
                }
                result.push(q);
            }
        }
        if residual.is_none() {
            self.projection_outputs.push(encoding);
            self.projected_values.push(values);
        }
        if self.emit {
            self.projections.push(Projection {
                tokens,
                input,
                output,
                shift,
                activations: matrix(activations),
                weights: matrix(weights),
                rounded: matrix(&result),
                subtract: skip.map(matrix),
                digits: digit_columns.iter().map(|digits| matrix(digits)).collect(),
            });
        }
        Ok(result)
    }

    fn record_mlp_range(&mut self, index: usize, value: i128) -> Result<()> {
        let value = i64::try_from(value)?;
        let (low, high) = &mut self.mlp_ranges[index];
        *low = (*low).min(value);
        *high = (*high).max(value);
        Ok(())
    }

    fn digit_tensors(&mut self, len: usize, widths: &[u32], signed_mask: usize) -> Vec<usize> {
        widths
            .iter()
            .enumerate()
            .map(|(i, &bits)| {
                if bits == 0 {
                    return 0;
                }
                let group = OutputDigits::group(self.projection_outputs.len());
                self.projection_outputs.push(OutputDigits::interleaved(
                    len,
                    self.digit_sizes,
                    widths,
                    i,
                    signed_mask & (1 << i) != 0,
                ));
                self.projected_values.push(Vec::new());
                group
            })
            .collect()
    }

    fn store_digits<const N: usize>(
        &mut self,
        groups: &[usize],
        widths: [u32; N],
        offset: usize,
        values: Option<[i128; N]>,
    ) -> Result<[Value; N]> {
        let mut cells = [Value::Public(0); N];
        for (i, bits) in widths.into_iter().enumerate() {
            if bits == 0 {
                continue;
            }
            let group = groups[i];
            let encoding = OutputDigits::get(&self.projection_outputs, group).unwrap();
            let shift = i128::from(encoding.offset());
            self.digits(values.map(|v| v[i] + shift), bits)?;
            cells[i] = Cell { group, offset }.into();
        }
        Ok(cells)
    }

    fn finish_digit_tensor(&mut self, group: usize, values: Vec<i32>, len: usize) -> Vec<Cell> {
        let index = OutputDigits::group(0) - group;
        self.projected_values[index] = values;
        (0..len).map(|offset| Cell { group, offset }).collect()
    }

    pub(super) fn add_internal(&mut self, x: &[Cell], y: &[Cell], bits: u32) -> Result<Vec<Cell>> {
        let len = x.len();
        self.native_region(NativeKind::Residual, len, &[bits], 1);
        let groups = self.digit_tensors(len, &[bits], 1);
        let mut values = Vec::new();
        for (i, (&x, &y)) in x.iter().zip(y).enumerate() {
            let value = self
                .witness
                .as_ref()
                .map(|_| self.read(x.into()) + self.read(y.into()));
            let [z] = self.store_digits(&groups, [bits], i, value.map(|v| [v]))?;
            if let Some(value) = value {
                values.push(i32::try_from(value)?);
            }
            self.constrain([
                (1, x.into(), 1.into()),
                (1, y.into(), 1.into()),
                (-1, z, 1.into()),
            ])?;
        }
        Ok(self.finish_digit_tensor(groups[0], values, len))
    }

    pub(super) fn rotary(
        &mut self,
        x: &[Cell],
        heads: usize,
        width: usize,
        cos: &[i64],
        sin: &[i64],
        bits: u32,
        scale: i128,
    ) -> Result<Vec<Cell>> {
        let half = width / 2;
        let len = x.len();
        let widths = [scale.ilog2(), bits];
        self.native_region(NativeKind::Rotary, len, &widths, 2);
        let groups = self.digit_tensors(len, &widths, 2);
        let mut values = Vec::new();
        for (i, row) in x.chunks_exact(width).enumerate() {
            for d in 0..width {
                let k = i / heads * half + d % half;
                let (a, b) = (row[d], row[(d + half) % width]);
                let c = i128::from(cos[k]);
                let s = i128::from(sin[k]) * if d < half { -1 } else { 1 };
                let adjusted = self
                    .witness
                    .as_ref()
                    .map(|_| c * self.read(a.into()) + s * self.read(b.into()) + scale / 2);
                let [rem, q] = self.store_digits(
                    &groups,
                    widths,
                    i * width + d,
                    adjusted.map(|v| [v.rem_euclid(scale), v.div_euclid(scale)]),
                )?;
                if let Some(value) = adjusted {
                    values.push(i32::try_from(value.div_euclid(scale))?);
                }
                self.constrain([
                    (1, c.into(), a.into()),
                    (1, s.into(), b.into()),
                    (scale / 2, 1.into(), 1.into()),
                    (-scale, q, 1.into()),
                    (-1, rem, 1.into()),
                ])?;
            }
        }
        Ok(self.finish_digit_tensor(groups[1], values, len))
    }

    pub(super) fn norm(
        &mut self,
        x: &[Cell],
        gains: &[Cell],
        epsilon: i64,
        bits: u32,
        scale: i128,
    ) -> Result<Vec<Cell>> {
        let width = gains.len();
        let count = x.len() / width;
        let (factor, divisor) = super::norm_ratio(width);
        let rem_bits = (divisor - 1).checked_ilog2().map_or(0, |n| n + 1);
        let slack_bits = if divisor.is_power_of_two() {
            0
        } else {
            rem_bits
        };
        let divisor_i = divisor as i128;
        let root_bits = bits + 6;
        let reciprocal_bits = super::norm_reciprocal_bits(epsilon, scale);
        let numerator = 64 * Q * scale;
        let row_widths = [
            super::norm_mean_bound(bits).ilog2() + 1,
            rem_bits,
            slack_bits,
            root_bits,
            root_bits + 1,
            root_bits + 1,
            root_bits,
            reciprocal_bits,
            root_bits + 1,
            root_bits + 1,
        ];
        self.native_region(NativeKind::NormRows, count, &row_widths, 0);
        let row_groups = self.digit_tensors(count, &row_widths, 0);
        let mut rows = Vec::with_capacity(count);
        let mut input_cells = Sequence::default();
        for (i, row) in x.chunks_exact(width).enumerate() {
            let statistics = self.witness.as_ref().map(|_| {
                let scaled = i128::from(factor)
                    * row
                        .iter()
                        .map(|&cell| self.read(cell.into()).pow(2))
                        .sum::<i128>();
                let mean = scaled.div_euclid(divisor_i);
                let rem = scaled.rem_euclid(divisor_i);
                let radicand = mean + i128::from(epsilon);
                let root = (radicand as u128).isqrt() as i128;
                let low = radicand - root * root;
                let divisor = 2 * root;
                let rounded = 2 * numerator + root;
                let reciprocal = rounded / divisor;
                let remainder = rounded % divisor;
                [
                    mean,
                    rem,
                    divisor_i - 1 - rem,
                    root,
                    low,
                    2 * root - low,
                    root - 1,
                    reciprocal,
                    remainder,
                    divisor - 1 - remainder,
                ]
            });
            let [mean, rem, slack, root, low, high, positive, reciprocal, remainder, limit] =
                self.store_digits(&row_groups, row_widths, i, statistics)?;
            if self.emit {
                for cell in row {
                    input_cells.push(i64::try_from(cell.offset)?);
                }
            }
            if slack_bits != 0 {
                self.constrain([
                    (divisor_i - 1, 1.into(), 1.into()),
                    (-1, rem, 1.into()),
                    (-1, slack, 1.into()),
                ])?;
            }
            self.constrain([
                (1, mean, 1.into()),
                (i128::from(epsilon), 1.into(), 1.into()),
                (-1, root, root),
                (-1, low, 1.into()),
            ])?;
            self.constrain([
                (2, root, 1.into()),
                (-1, low, 1.into()),
                (-1, high, 1.into()),
            ])?;
            self.constrain([
                (1, root, 1.into()),
                (-1, positive, 1.into()),
                (-1, 1.into(), 1.into()),
            ])?;
            self.constrain([
                (2 * numerator, 1.into(), 1.into()),
                (1, root, 1.into()),
                (-2, root, reciprocal),
                (-1, remainder, 1.into()),
            ])?;
            self.constrain([
                (2, root, 1.into()),
                (-1, remainder, 1.into()),
                (-1, limit, 1.into()),
                (-1, 1.into(), 1.into()),
            ])?;
            rows.push((reciprocal, statistics.map(|row| row[7])));
        }

        if self.emit {
            let inner_len = width.next_power_of_two();
            let indices = || {
                let mut seq = Sequence::default();
                for row in 0..count {
                    seq.push(row as i64);
                }
                seq
            };
            let mut operands = vec![
                packed(Some(x[0].group), input_cells, width, inner_len),
                packed(Some(row_groups[0]), indices(), 1, inner_len),
                Operand::Constant(1),
            ];
            let mut terms = vec![
                Term {
                    coefficient: i64::from(factor),
                    left: 0,
                    right: 0,
                    third: None,
                },
                Term {
                    coefficient: -(i64::try_from(divisor)?),
                    left: 1,
                    right: 2,
                    third: None,
                },
            ];
            if rem_bits != 0 {
                operands.push(packed(Some(row_groups[1]), indices(), 1, inner_len));
                terms.push(Term {
                    coefficient: -1,
                    left: 3,
                    right: 2,
                    third: None,
                });
            }
            self.equations.push(Equation {
                inner_len,
                rows: count.next_power_of_two(),
                operands,
                terms,
            });
        }

        let len = x.len();
        let divisor = scale * Q;
        let widths = [divisor.ilog2(), 0, 0, bits];
        let signed = 1 << 3;
        self.native_region(NativeKind::NormEntries, len, &widths, signed);
        let groups = self.digit_tensors(len, &widths, signed);
        let mut values = Vec::new();
        let mut operands: [Sequence; 5] = std::array::from_fn(|_| Sequence::default());
        for (i, (&x, &gain)) in x.iter().zip(gains.iter().cycle()).enumerate() {
            let (reciprocal, value) = rows[i / width];
            let witness = value.map(|value| {
                let adjusted = self.read(x.into()) * value * self.read(gain.into()) + divisor / 2;
                [
                    adjusted.rem_euclid(divisor),
                    0,
                    0,
                    adjusted.div_euclid(divisor),
                ]
            });
            let [rem, _, _, output] = self.store_digits(&groups, widths, i, witness)?;
            if let Some(value) = witness {
                values.push(i32::try_from(value[3])?);
            }
            if self.emit {
                for (sequence, cell) in
                    operands
                        .iter_mut()
                        .zip([x.into(), reciprocal, gain.into(), output, rem])
                {
                    let Value::Private(cell) = cell else {
                        return Err("expected private RMSNorm operand".into());
                    };
                    sequence.push(i64::try_from(cell.offset)?);
                }
            }
        }
        if self.emit {
            let pitch = len.next_power_of_two();
            let private = [
                x[0].group,
                row_groups[7],
                gains[0].group,
                groups[3],
                groups[0],
            ];
            let mut operands: Vec<_> = operands
                .into_iter()
                .zip(private)
                .map(|(indices, group)| packed(Some(group), indices, 1, 1))
                .collect();
            // The rounding offset vanishes on the padded suffix.
            let mut live = Sequence::default();
            for _ in 0..len {
                live.push(1);
            }
            operands.push(packed(None, live, 1, 1));
            operands.push(Operand::Constant(1));
            self.equations.push(Equation {
                inner_len: 1,
                rows: pitch,
                operands,
                terms: vec![
                    Term {
                        coefficient: 1,
                        left: 0,
                        right: 1,
                        third: Some(2),
                    },
                    Term {
                        coefficient: -(divisor as i64),
                        left: 3,
                        right: 6,
                        third: None,
                    },
                    Term {
                        coefficient: -1,
                        left: 4,
                        right: 6,
                        third: None,
                    },
                    Term {
                        coefficient: (divisor / 2) as i64,
                        left: 5,
                        right: 6,
                        third: None,
                    },
                ],
            });
        }
        Ok(self.finish_digit_tensor(groups[3], values, len))
    }

    pub(super) fn causal_scores(
        &mut self,
        query: &[Cell],
        key: &[Cell],
        width: usize,
        window: scores::Window,
    ) -> Result<Vec<Vec<Cell>>> {
        let tokens = query.len() / width;
        if self.emit {
            self.score_heads.push(scores::Head {
                groups: [query[0].group, key[0].group],
                start: self.score_count,
                width,
                query: query.iter().map(|cell| Some(cell.offset)).collect(),
                key: key.iter().map(|cell| Some(cell.offset)).collect(),
                window,
            });
        }
        let mut scores = Vec::with_capacity(tokens);
        for (t, q) in query.chunks_exact(width).enumerate() {
            let mut row = Vec::with_capacity(window.pairs(t + 1) - window.pairs(t));
            for index in window.keys(t) {
                let k = &key[index * width..(index + 1) * width];
                row.push(Cell {
                    group: scores::GROUP,
                    offset: self.score_count,
                });
                self.score_count += 1;
                if self.witness.is_some() {
                    let score: i128 = q
                        .iter()
                        .zip(k)
                        .map(|(&x, &y)| self.read(x.into()) * self.read(y.into()))
                        .sum();
                    self.score_values.push(i64::try_from(score)?);
                }
            }
            scores.push(row);
        }
        Ok(scores)
    }

    pub(super) fn attention(
        &mut self,
        q: &[Cell],
        k: &[Cell],
        v: &[Cell],
        tokens: usize,
        heads: usize,
        kv_heads: usize,
        width: usize,
        table: &[i64],
        shift: u32,
        score_bits: u32,
        bits: u32,
        quotient_chunks: usize,
        recent: &[usize],
    ) -> Result<Vec<Cell>> {
        self.quotient_chunks = quotient_chunks;
        let windows: Vec<_> = (0..heads)
            .map(|h| scores::Window {
                sinks: 32,
                recent: recent.get(h).copied().unwrap_or(0),
            })
            .collect();
        self.reserve_exponent(windows.iter().map(|window| window.pairs(tokens)).sum(), table)?;
        let max_weight = *table.iter().max().ok_or("empty exponent table")? as u128;
        let maximum = tokens as u128 * max_weight;
        let twice = 2 * maximum;
        if twice == 0 || twice >= 1 << 62 {
            return Err("attention denominator exceeds the field margin".into());
        }
        let widths = [bits, (twice - 1).ilog2() + 1, (twice - 1).ilog2() + 1];
        let len = tokens * heads * width;
        let mut trace = Vec::new();
        let head = |cells: &[Cell], count: usize, h: usize| {
            (0..tokens)
                .flat_map(|t| {
                    let start = (t * count + h) * width;
                    cells[start..start + width].iter().copied()
                })
                .collect::<Vec<_>>()
        };
        for (h, window) in windows.into_iter().enumerate() {
            let kv = h / (heads / kv_heads);
            let query = head(q, heads, h);
            let key = head(k, kv_heads, kv);
            let values = head(v, kv_heads, kv);
            let exponent_start = self.score_count;
            let scores = self.causal_scores(&query, &key, width, window)?;
            if self.native.is_some() {
                let winners = scores.iter()
                    .map(|row| row.len().next_power_of_two().ilog2() as usize)
                    .sum();
                self.native_region(NativeKind::Winner, winners, &[1], 0);
            }
            let maxima = self.select_maxima(&scores)?;
            self.native_region(
                NativeKind::Gap,
                window.pairs(tokens),
                &[shift, if quotient_chunks == 0 { score_bits.saturating_sub(shift) } else { 0 }],
                0,
            );
            let d_width = maximum.ilog2() + 1;
            let mut denominators = Vec::with_capacity(tokens);
            let value_rows = self.witness.as_ref().map(|_| {
                values
                    .iter()
                    .map(|&cell| self.read(cell.into()))
                    .collect::<Vec<_>>()
            });
            let mut numerators = vec![0i128; width];
            for (query_index, (row, max)) in scores.into_iter().zip(maxima).enumerate() {
                numerators.fill(0);
                let mut denominator = 0i128;
                for (j, score) in window.keys(query_index).zip(row) {
                    let exponent = self.exponent_weight(score, max, table, shift, score_bits)?;
                    if let Some(values) = &value_rows {
                        let weight = self.read(exponent.into());
                        denominator += weight;
                        for (numerator, &value) in numerators
                            .iter_mut()
                            .zip(&values[j * width..(j + 1) * width])
                        {
                            *numerator += weight * value;
                        }
                    }
                }
                let denominator = self.witness.as_ref().map(|_| denominator);
                denominators.push(denominator);
                if let Some(d) = denominator {
                    if d <= 0 {
                        return Err("nonpositive attention denominator".into());
                    }
                    for &numerator in &numerators {
                        let num = 2 * numerator + d;
                        let remainder = num.rem_euclid(2 * d);
                        trace.push([
                            i64::try_from(num.div_euclid(2 * d))?,
                            i64::try_from(remainder)?,
                            i64::try_from(2 * d - 1 - remainder)?,
                        ]);
                    }
                }
            }
            // Write this row-wise domain only after all exponent limbs of the head.
            self.native_region(NativeKind::Denominator, tokens, &[d_width], 0);
            let denominator = self.digit_tensors(tokens, &[d_width], 0);
            for (i, d) in denominators.into_iter().enumerate() {
                self.store_digits(&denominator, [d_width], i, d.map(|d| [d - 1]))?;
            }
            if self.emit {
                self.attention.push(attention::Head {
                    tokens,
                    width,
                    exponent_start,
                    window,
                    value_group: values[0].group,
                    values: values.iter().map(|cell| Some(cell.offset)).collect(),
                    denominator: denominator[0],
                    rounded: [0; 3],
                    start: h * tokens * width,
                });
            }
        }
        self.native_region(NativeKind::Attention, len, &widths, 1);
        let groups = self.digit_tensors(len, &widths, 1);
        let mut rounded = Vec::new();
        for i in 0..len {
            let value = trace.get(i).map(|v| v.map(i128::from));
            self.store_digits(&groups, widths, i, value)?;
            if let Some(v) = value {
                rounded.push(i32::try_from(v[0])?);
            }
        }
        for head in &mut self.attention {
            head.rounded.copy_from_slice(&groups);
        }
        let output = self.finish_digit_tensor(groups[0], rounded, len);
        let mut result = Vec::with_capacity(len);
        for token in 0..tokens {
            for h in 0..heads {
                let start = (h * tokens + token) * width;
                result.extend_from_slice(&output[start..start + width]);
            }
        }
        Ok(result)
    }

    pub(super) fn gated_silu(
        &mut self,
        gate: &[Cell],
        up: &[Cell],
        table: &[i64],
        bits: u32,
        gated_bits: u32,
        product_shift: u32,
        check_activation: bool,
    ) -> Result<Vec<Cell>> {
        let len = gate.len();
        let scale = ((table.len() - 1) / 32) as i128;
        let limit = 16 * scale;
        let widths = [
            bits - 1,
            0,
            product_shift,
            gated_bits,
            if check_activation { bits } else { 0 },
        ];
        self.native_region(NativeKind::Silu, len, &widths, (1 << 3) | (1 << 4));
        let offset = 1i128 << (bits - 1);
        let output_offset = 1i128 << (gated_bits - 1);
        let rounding_scale = 1i128 << product_shift;
        let groups = self.digit_tensors(len, &widths, (1 << 3) | (1 << 4));
        self.selector_rows += len * table.len().next_power_of_two().ilog2().div_ceil(4) as usize;
        let mut quotients = if self.witness.is_some() {
            Vec::with_capacity(len)
        } else {
            Vec::new()
        };
        for (&x, &up) in gate.iter().zip(up) {
            let witness = self.witness.as_ref().map(|_| {
                let x = self.read(x.into());
                let clipped = x.clamp(-limit, limit);
                let lower = (-limit - x).max(0);
                let upper = (x - limit).max(0);
                let address = (clipped + limit) as u16;
                let activation = i128::from(table[address as usize]) + upper;
                let product = activation * self.read(up.into()) + rounding_scale / 2;
                (
                    address,
                    [
                        lower + upper,
                        0,
                        product.rem_euclid(rounding_scale),
                        product.div_euclid(rounding_scale) + output_offset,
                        activation + offset,
                    ],
                )
            });
            if let Some((address, values)) = witness {
                self.silu_addresses.push(address);
                let value = values[3] - output_offset;
                self.record_mlp_range(0, value)?;
                quotients.push(i32::try_from(value)?);
            }
            for (i, &width) in widths.iter().enumerate().filter(|&(_, &width)| width != 0) {
                self.digits(witness.map(|(_, values)| values[i]), width)?;
            }
        }
        let output = self.finish_digit_tensor(groups[3], quotients, len);
        if self.emit {
            let tensor = |cells: &[Cell]| {
                debug_assert!(cells.iter().enumerate().all(|(i, cell)| {
                    cell.group == cells[0].group && cell.offset == cells[0].offset + i
                }));
                (cells[0].group, cells[0].offset)
            };
            self.silu = Some(silu::Gate {
                product_shift,
                lookup: Lookup {
                    table: table.to_vec(),
                    group: 0,
                    address: Vec::new(),
                    output: Vec::new(),
                    packed_address: false,
                    quotient_chunks: 0,
                    direct_rows: len,
                },
                sources: [
                    tensor(gate),
                    tensor(up),
                    (groups[0], 0),
                    (groups[2], 0),
                    (groups[3], 0),
                ],
                activation: check_activation.then(|| (groups[4], 0)),
            });
        }
        Ok(output)
    }

    pub(super) fn select_maxima(&mut self, scores: &[Vec<Cell>]) -> Result<Vec<Cell>> {
        let width = scores.len().next_power_of_two().ilog2() as usize;
        let mut bits = (0..width).map(|_| Vec::new()).collect::<Vec<_>>();
        let mut maxima = Vec::with_capacity(scores.len());
        for row in scores {
            let winner = self.witness.as_ref().map_or(0, |_| {
                (0..row.len())
                    .max_by_key(|&i| self.read(row[i].into()))
                    .unwrap()
            });
            let max = Cell {
                group: MAXIMUM_GROUP,
                offset: self.maxima_count,
            };
            self.maxima_count += 1;
            if self.witness.is_some() {
                self.maxima_values
                    .push(i64::try_from(self.read(row[winner].into()))?);
            }
            maxima.push(max);
            for (shift, column) in bits
                .iter_mut()
                .enumerate()
                .take(row.len().next_power_of_two().ilog2() as usize)
            {
                let bit = self.digits(
                    self.witness
                        .as_ref()
                        .map(|_| ((winner >> shift) & 1) as i128),
                    1,
                )?;
                if self.emit {
                    column.push(Some(bit[0].offset));
                }
            }
            if self.emit {
                for column in &mut bits {
                    column.resize(maxima.len(), None);
                }
            }
        }
        if self.emit {
            let mut offsets = Vec::with_capacity(scores.len() + 1);
            offsets.push(0);
            for row in scores {
                offsets.push(offsets.last().unwrap() + row.len());
            }
            self.maxima.push(Selection {
                group: MAXIMUM_GROUP,
                scores: scores
                    .iter()
                    .flatten()
                    .map(|cell| Some(cell.offset))
                    .collect(),
                offsets: offsets.into(),
                maxima: maxima.iter().map(|cell| Some(cell.offset)).collect(),
                bits,
            });
        }
        Ok(maxima)
    }

    pub(super) fn reserve_exponent(
        &mut self,
        pairs: usize,
        table: &[i64],
    ) -> Result<()> {
        self.exponent_table = table.to_vec();
        if self.emit {
            self.exponent.try_reserve_exact(pairs)?;
        }
        Ok(())
    }

    pub(super) fn exponent_weight(
        &mut self,
        score: Cell,
        max: Cell,
        table: &[i64],
        shift: u32,
        score_bits: u32,
    ) -> Result<Cell> {
        let last = table.len() as i128 - 1;
        let gap = self
            .witness
            .as_ref()
            .map(|_| self.read(max.into()) - self.read(score.into()));
        let quotient = gap.map(|gap| gap >> shift);
        let packed_quotient = self.quotient_chunks != 0;
        let address = quotient.map(|value| if packed_quotient { value } else { value.min(last) });
        let key = address.map(u32::try_from).transpose()?;
        if let Some(key) = key {
            if packed_quotient && u64::from(key) >= 1u64 << (4 * self.quotient_chunks) {
                return Err("exponent quotient outside its digit range".into());
            }
            self.exponent_addresses.push(key);
        }
        self.selector_rows += if packed_quotient {
            self.quotient_chunks
        } else {
            table.len().next_power_of_two().ilog2().div_ceil(4) as usize
        };
        let low = self.digits(gap.map(|gap| gap.rem_euclid(1 << shift)), shift)?;
        let high_bits = if packed_quotient { 0 } else { score_bits.saturating_sub(shift) };
        let excess = if packed_quotient { Vec::new() } else {
            self.digits(quotient.map(|value| (value - last).max(0)), high_bits)?
        };
        if self.emit {
            self.exponent_layout = Some((shift, high_bits, i64::try_from(last)?));
            let start = |digits: &[Cell]| digits.first().map_or(0, |cell| cell.offset);
            let tail = |digits: &[Cell]| digits.last().map_or(0, |cell| cell.offset);
            if score.group != scores::GROUP || score.offset != self.exponent.len() {
                return Err("exponent order differs from the virtual scores".into());
            }
            self.exponent.push(Row {
                max: max.offset,

                low: start(&low),
                low_tail: tail(&low),
                high: start(&excess),
                high_tail: tail(&excess),
            });
        }
        Ok(Cell {
            group: EXPONENT_VALUE_GROUP,
            offset: score.offset,
        })
    }

    pub(super) fn finish(self) -> Result<Finished> {
        if self
            .source
            .is_some_and(|(input, weights)| [input.len(), weights.len()] != self.consumed)
        {
            return Err("Qwen3 tensor data have extra elements".into());
        }
        let mut equations = self.equations;
        let mut batches: Vec<_> = self.small.into_values().flatten().collect();
        batches.sort_unstable_by(|a, b| a.kind.cmp(&b.kind));
        for Arithmetic { kind, operands } in batches {
            let rows = operands[0].len().next_power_of_two();
            let mut unique: Vec<Operand> = Vec::new();
            let columns = kind.iter().flat_map(|&(_, a, b)| [a, b]);
            let indexes: Vec<_> = columns.zip(operands).map(|(group, values)| {
                if let Some(i) = unique.iter().position(|operand| {
                    matches!(operand, Operand::Packed { group: g, layout } if *g == group && layout.values == values)
                }) {
                    i
                } else {
                    unique.push(packed(group, values, 1, 1));
                    unique.len() - 1
                }
            }).collect();
            let operands = unique;
            let terms = kind
                .into_iter()
                .enumerate()
                .map(|(i, (coefficient, _, _))| {
                    Ok(Term {
                        coefficient: i64::try_from(coefficient)?,
                        left: indexes[2 * i],
                        right: indexes[2 * i + 1],
                        third: None,
                    })
                })
                .collect::<Result<_>>()?;
            equations.push(Equation {
                inner_len: 1,
                rows,
                operands,
                terms,
            });
        }
        let mut lookups = Vec::new();
        if self.exponent_layout.is_some() {
            lookups.push(Lookup {
                table: self.exponent_table,
                packed_address: true,
                quotient_chunks: self.quotient_chunks,
                direct_rows: self.score_count,
                group: 0,
                address: Vec::new(),
                output: Vec::new(),
            });
        }
        let witness = self.witness.map(|groups| Witness {
            mlp_ranges: Some(self.mlp_ranges),
            dense: groups
                .into_iter()
                .map(|values| values.into_iter().map(scalar).collect())
                .collect(),
            digits: self.digit_keys,
            exponent_addresses: self.exponent_addresses,
            silu_addresses: self.silu_addresses,
            virtual_outputs: self
                .projection_outputs
                .iter()
                .zip(self.projected_values)
                .map(|(layout, values)| {
                    if layout.is_virtual() {
                        values
                    } else {
                        Vec::new()
                    }
                })
                .collect(),
            causal_scores: self.score_values.into_iter().map(scalar).collect(),
            maxima: self.maxima_values.into_iter().map(scalar).collect(),
        });
        Ok((
            self.sizes,
            self.selector_rows,
            self.digit_sizes,
            equations,
            self.projections,
            self.projection_outputs,
            lookups,
            self.silu,
            self.attention,
            self.maxima,
            self.exponent_layout
                .map(|(shift, high_bits, sentinel)| Relation {
                    group: MAXIMUM_GROUP,
                    shift,
                    high_bits,
                    sentinel,
                    rows: std::sync::Arc::new(self.exponent),
                }),
            self.score_heads,
            witness,
            self.native.unwrap_or_default(),
        ))
    }
}

fn matrix(cells: &[Cell]) -> Matrix {
    Matrix {
        group: cells[0].group,
        indices: cells.iter().map(|cell| Some(cell.offset)).collect(),
        offsets: None,
    }
}
