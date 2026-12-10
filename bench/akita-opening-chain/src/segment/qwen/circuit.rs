use std::{
    collections::{BTreeMap, HashMap},
    hash::{DefaultHasher, Hash, Hasher},
    sync::Arc,
};

use crate::segment::{
    exponent::{Relation, Row},
    layout::{Packed, Sequence},
    maximum::Selection,
    projection::{Matrix, OutputDigits, Projection},
    scalar, scores, selector,
    shout::Lookup,
    Equation, Operand, Result, Term, Witness,
};

use super::{GroupRoles, Q, SILU_LIMIT, TRACE};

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

#[derive(Default)]
struct DotColumns {
    left: Sequence,
    right: Sequence,
    result: Sequence,
}

struct Arithmetic {
    kind: Kind,
    operands: Vec<Sequence>,
}

type DotRows = BTreeMap<(usize, usize, usize), DotColumns>;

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

type Finished = (
    Vec<usize>,
    usize,
    [usize; selector::BITS],
    Vec<Equation>,
    Vec<Projection>,
    Vec<OutputDigits>,
    Vec<Lookup>,
    Vec<Selection>,
    Option<Relation>,
    Vec<scores::Head>,
    Option<Witness>,
);

struct Reads {
    table: Vec<i64>,
    address_offset: i64,
    addresses: Vec<Cell>,
    outputs: Vec<Cell>,
}

#[derive(Clone, Copy)]
pub(super) struct PositiveDivisor {
    cell: Cell,
    remainder_bits: u32,
}

pub(super) struct Builder<'a> {
    roles: GroupRoles,
    emit: bool,
    sizes: Vec<usize>,
    selector_rows: usize,
    digit_sizes: [usize; selector::BITS],
    digit_keys: [selector::Digits; selector::BITS],
    small: HashMap<u64, Vec<Arithmetic>>,
    dots: DotRows,
    projections: Vec<Projection>,
    projection_outputs: Vec<OutputDigits>,
    projected_values: Vec<Vec<i32>>,
    reads: BTreeMap<usize, Reads>,
    maxima: Vec<Selection>,
    exponent: Vec<Row>,
    exponent_layout: Option<(u32, u32, i64)>,
    exponent_addresses: Vec<u16>,
    exponent_reads: Option<Reads>,
    score_heads: Vec<scores::Head>,
    score_count: usize,
    score_values: Vec<i64>,
    source: Option<(&'a [i64], &'a [i64])>,
    witness: Option<Vec<Vec<i64>>>,
    consumed: [usize; 2],
}

impl<'a> Builder<'a> {
    pub(super) fn new(
        roles: GroupRoles,
        source: Option<(&'a [i64], &'a [i64])>,
        emit: bool,
    ) -> Self {
        let groups = roles.iter().copied().max().unwrap() + 1;
        Self {
            roles,
            emit,
            sizes: vec![0; groups],
            selector_rows: 0,
            digit_sizes: [0; selector::BITS],
            digit_keys: Default::default(),
            small: HashMap::new(),
            dots: BTreeMap::new(),
            projections: Vec::new(),
            projection_outputs: Vec::new(),
            projected_values: Vec::new(),
            reads: BTreeMap::new(),
            maxima: Vec::new(),
            exponent: Vec::new(),
            exponent_layout: None,
            exponent_addresses: Vec::new(),
            exponent_reads: None,
            score_heads: Vec::new(),
            score_count: 0,
            score_values: Vec::new(),
            source,
            witness: source.map(|_| vec![Vec::new(); groups]),
            consumed: [0; 2],
        }
    }

    fn read(&self, value: Value) -> i128 {
        match value {
            Value::Public(value) => value,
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

    pub(super) fn affine(&mut self, role: usize, terms: &[(i128, Value)]) -> Result<Cell> {
        let result = self.put(role, |b| terms.iter().map(|&(c, a)| c * b.read(a)).sum())?;
        if self.emit {
            self.constrain(terms.iter().map(|&(c, a)| (c, a, 1.into())).chain([(
                -1,
                result.into(),
                1.into(),
            )]))?;
        }
        Ok(result)
    }

    pub(super) fn mul(&mut self, a: Cell, b: Cell) -> Result<Cell> {
        let result = self.put(TRACE, |v| v.read(a.into()) * v.read(b.into()))?;
        self.constrain([(1, a.into(), b.into()), (-1, result.into(), 1.into())])?;
        Ok(result)
    }

    pub(super) fn dot(&mut self, a: &[Cell], b: &[Cell]) -> Result<Cell> {
        let result = self.put(TRACE, |v| {
            a.iter()
                .zip(b)
                .map(|(&a, &b)| v.read(a.into()) * v.read(b.into()))
                .sum()
        })?;
        if self.emit {
            let columns = self
                .dots
                .entry((a.len(), a[0].group, b[0].group))
                .or_default();
            for (&left, &right) in a.iter().zip(b) {
                columns.left.push(i64::try_from(left.offset)?);
                columns.right.push(i64::try_from(right.offset)?);
            }
            columns.result.push(i64::try_from(result.offset)?);
        }
        Ok(result)
    }

    /// Generate the lookup digits of a derived integer. Its affine or
    /// contraction relation authenticates their reconstruction.
    fn digits(&mut self, value: Option<i128>, bits: u32) -> Result<Vec<Cell>> {
        if bits >= 63 || value.is_some_and(|value| !(0..1i128 << bits).contains(&value)) {
            return Err(format!("Qwen3 value outside its {bits}-bit unsigned range").into());
        }
        self.selector_rows += bits.div_ceil(4) as usize;
        if !self.emit && self.witness.is_none() {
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

    pub(super) fn unsigned(&mut self, value: Cell, bits: u32) -> Result<()> {
        self.unsigned_form(&[(1, value.into())], bits)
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
    ) -> Result<Vec<Cell>> {
        let tokens = activations.len() / input;
        let cells = tokens
            .checked_mul(output)
            .ok_or("projection result overflow")?;
        let divisor = 1i128 << shift;
        let half = divisor / 2;
        let group = OutputDigits::group(self.projection_outputs.len());
        let encoding = OutputDigits::new(cells, activation_bits, self.digit_sizes, shift);
        let signed_offset = i128::from(encoding.offset());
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
                self.digits(quotient.map(|q| q + signed_offset), activation_bits)?;
                if let Some(q) = quotient {
                    values.push(i32::try_from(q)?);
                }
                let q = Cell {
                    group,
                    offset: result.len(),
                };
                for (column, digit) in digit_columns.iter_mut().zip(digits) {
                    column.push(digit);
                }
                result.push(q);
            }
        }
        self.projection_outputs.push(encoding);
        self.projected_values.push(values);
        if self.emit {
            self.projections.push(Projection {
                tokens,
                input,
                output,
                shift,
                activations: matrix(activations),
                weights: matrix(weights),
                rounded: matrix(&result),
                digits: digit_columns.iter().map(|digits| matrix(digits)).collect(),
            });
        }
        Ok(result)
    }

    pub(super) fn causal_scores(
        &mut self,
        query: &[Cell],
        key: &[Cell],
        width: usize,
    ) -> Result<Vec<Vec<Cell>>> {
        let tokens = query.len() / width;
        if self.emit {
            self.score_heads.push(scores::Head {
                group: self.roles[TRACE],
                start: self.score_count,
                width,
                query: query.iter().map(|cell| Some(cell.offset)).collect(),
                key: key.iter().map(|cell| Some(cell.offset)).collect(),
            });
        }
        let mut scores = Vec::with_capacity(tokens);
        for (t, q) in query.chunks_exact(width).enumerate() {
            let mut row = Vec::with_capacity(t + 1);
            for k in key.chunks_exact(width).take(t + 1) {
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

    pub(super) fn weighted_values(
        &mut self,
        weights: &[Vec<Cell>],
        values: &[Cell],
        width: usize,
    ) -> Result<Vec<Cell>> {
        let tokens = weights.len();
        let mut output = Vec::with_capacity(tokens * width);
        for row in weights {
            for channel in 0..width {
                output.push(self.put(TRACE, |b| {
                    row.iter()
                        .enumerate()
                        .map(|(key, &weight)| {
                            b.read(weight.into()) * b.read(values[key * width + channel].into())
                        })
                        .sum()
                })?);
            }
        }
        if self.emit {
            let mut offsets = Vec::with_capacity(tokens + 1);
            let mut left = Vec::with_capacity(weights.iter().map(Vec::len).sum());
            offsets.push(0);
            for row in weights {
                left.extend(row.iter().map(|cell| Some(cell.offset)));
                offsets.push(left.len());
            }
            let right = (0..width)
                .flat_map(|channel| {
                    (0..tokens).map(move |token| Some(values[token * width + channel].offset))
                })
                .collect();
            self.raw_projection(
                tokens,
                tokens,
                width,
                Matrix {
                    group: self.roles[TRACE],
                    indices: left,
                    offsets: Some(offsets.into()),
                },
                Matrix {
                    group: values[0].group,
                    indices: right,
                    offsets: None,
                },
                matrix(&output),
            );
        }
        Ok(output)
    }

    fn raw_projection(
        &mut self,
        rows: usize,
        inner: usize,
        columns: usize,
        activations: Matrix,
        weights: Matrix,
        result: Matrix,
    ) {
        self.projections.push(Projection {
            tokens: rows,
            input: inner,
            output: columns,
            shift: 0,
            activations,
            weights,
            rounded: result,
            digits: Vec::new(),
        });
    }

    fn register(
        &mut self,
        kind: usize,
        table: &[i64],
        address: Cell,
        output: Cell,
        offset: i64,
    ) -> Result<()> {
        self.selector_rows += table
            .len()
            .next_power_of_two()
            .ilog2()
            .div_ceil(crate::segment::selector::BITS as u32) as usize;
        if self.emit {
            let reads = self.reads.entry(kind).or_insert_with(|| Reads {
                table: table.to_vec(),
                address_offset: offset,
                addresses: vec![],
                outputs: vec![],
            });
            reads.addresses.push(address);
            reads.outputs.push(output);
        }
        Ok(())
    }

    fn read_table(
        &mut self,
        kind: usize,
        table: &[i64],
        address: Cell,
        offset: i64,
    ) -> Result<Cell> {
        if self.witness.is_some()
            && !(0..table.len() as i128).contains(&(self.read(address.into()) + i128::from(offset)))
        {
            return Err("invalid Qwen3 lookup address".into());
        }
        let output = self.put(TRACE, |b| {
            table[(b.read(address.into()) + i128::from(offset)) as usize] as i128
        })?;
        self.register(kind, table, address, output, offset)?;
        Ok(output)
    }

    pub(super) fn gated_silu(
        &mut self,
        x: Cell,
        up: Cell,
        table: &[i64],
        bits: u32,
        check_activation: bool,
    ) -> Result<Cell> {
        let floor = self.max(x.into(), (-SILU_LIMIT).into(), bits)?;
        let clipped = self.min(floor.into(), SILU_LIMIT.into(), bits)?;
        let value = self.read_table(32, table, clipped, SILU_LIMIT as i64)?;
        if check_activation {
            self.unsigned_form(
                &[
                    (1, value.into()),
                    (1, floor.into()),
                    (-1, clipped.into()),
                    (1, (1i128 << (bits - 1)).into()),
                ],
                bits,
            )?;
        }
        let scale = Q;
        let product = self.witness.as_ref().map(|_| {
            (self.read(value.into()) + self.read(floor.into()) - self.read(clipped.into()))
                * self.read(up.into())
        });
        let adjusted = product.map(|product| product + scale / 2);
        let q = self.put(TRACE, |_| adjusted.unwrap_or(0).div_euclid(scale))?;
        let digits = self.digits(adjusted.map(|x| x.rem_euclid(scale)), scale.ilog2())?;
        if self.emit {
            self.constrain(
                [
                    (1, value.into(), up.into()),
                    (1, floor.into(), up.into()),
                    (-1, clipped.into(), up.into()),
                    (-scale, q.into(), 1.into()),
                    (scale / 2, 1.into(), 1.into()),
                ]
                .into_iter()
                .chain(digits.into_iter().enumerate().map(|(digit, cell)| {
                    (-(1i128 << (selector::BITS * digit)), cell.into(), 1.into())
                })),
            )?;
        }
        self.signed(q, bits)?;
        Ok(q)
    }

    pub(super) fn max(&mut self, a: Value, b: Value, bits: u32) -> Result<Cell> {
        let m = self.put(TRACE, |v| v.read(a).max(v.read(b)))?;
        let da = self.affine(TRACE, &[(1, m.into()), (-1, a)])?;
        let db = self.affine(TRACE, &[(1, m.into()), (-1, b)])?;
        // Their product is zero, so checking the sum checks the nonzero difference.
        self.unsigned_form(&[(1, da.into()), (1, db.into())], bits)?;
        self.constrain([(1, da.into(), db.into())])?;
        Ok(m)
    }

    pub(super) fn min(&mut self, a: Value, b: Value, bits: u32) -> Result<Cell> {
        let max = self.max(a, b, bits)?;
        self.affine(TRACE, &[(1, a), (1, b), (-1, max.into())])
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
            let max = self.put(TRACE, |b| b.read(row[winner].into()))?;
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
                group: self.roles[TRACE],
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

    pub(super) fn reserve_exponent(&mut self, tokens: usize, heads: usize) -> Result<()> {
        if self.emit {
            let pairs = tokens
                .checked_add(1)
                .and_then(|end| tokens.checked_mul(end))
                .and_then(|pairs| (pairs / 2).checked_mul(heads))
                .ok_or("exponent relation size overflow")?;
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
        let address = gap.map(|gap| (gap >> shift).min(last));
        let key = address.map(u16::try_from).transpose()?;
        if let Some(key) = key {
            self.exponent_addresses.push(key);
        }
        let output = self.put(TRACE, |_| table[usize::from(key.unwrap())] as i128)?;
        self.selector_rows += table.len().next_power_of_two().ilog2().div_ceil(4) as usize;
        let low = self.digits(gap.map(|gap| gap.rem_euclid(1 << shift)), shift)?;
        let excess = self.digits(
            gap.map(|gap| ((gap >> shift) - last).max(0)),
            score_bits.saturating_sub(shift),
        )?;
        if self.emit {
            let high_bits = score_bits.saturating_sub(shift);
            self.exponent_layout = Some((shift, high_bits, i64::try_from(last)?));
            let start = |digits: &[Cell]| digits.first().map_or(0, |cell| cell.offset);
            let tail = |digits: &[Cell]| digits.last().map_or(0, |cell| cell.offset);
            let reads = self.exponent_reads.get_or_insert_with(|| Reads {
                table: table.to_vec(),
                address_offset: 0,
                addresses: Vec::new(),
                outputs: Vec::new(),
            });
            reads.outputs.push(output);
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
        Ok(output)
    }

    pub(super) fn floor(&mut self, value: Cell, divisor: i128) -> Result<Cell> {
        let (q, bits) = self.floor_remainder(value, divisor)?;
        self.unsigned(q, 62 - bits)?;
        Ok(q)
    }

    fn floor_remainder(&mut self, value: Cell, divisor: i128) -> Result<(Cell, u32)> {
        let q = self.put(TRACE, |b| b.read(value.into()).div_euclid(divisor))?;
        let bits = (divisor - 1)
            .unsigned_abs()
            .checked_ilog2()
            .map_or(0, |n| n + 1);
        self.unsigned_form(&[(1, value.into()), (-divisor, q.into())], bits)?;
        if divisor != 1 << bits {
            self.unsigned_form(
                &[
                    (1, (divisor - 1).into()),
                    (-1, value.into()),
                    (divisor, q.into()),
                ],
                bits,
            )?;
        }
        Ok((q, bits))
    }

    pub(super) fn fixed_div(&mut self, value: Cell, divisor: i128, bits: u32) -> Result<Cell> {
        let q = self.put(TRACE, |b| {
            (b.read(value.into()) + divisor / 2).div_euclid(divisor)
        })?;
        self.unsigned_form(
            &[
                (1, value.into()),
                (-divisor, q.into()),
                (1, (divisor / 2).into()),
            ],
            divisor.ilog2(),
        )?;
        self.signed(q, bits)?;
        Ok(q)
    }

    /// The caller derives the upper bound from the constraints on the divisor.
    pub(super) fn positive_divisor(
        &mut self,
        cell: Cell,
        maximum: u128,
    ) -> Result<PositiveDivisor> {
        let twice = maximum
            .checked_mul(2)
            .ok_or("Qwen3 divisor bound overflow")?;
        if twice == 0 || twice >= 1 << 62 {
            return Err("Qwen3 divisor range exceeds the field margin".into());
        }
        self.unsigned_form(&[(1, cell.into()), (-1, 1.into())], maximum.ilog2() + 1)?;
        Ok(PositiveDivisor {
            cell,
            remainder_bits: (twice - 1).ilog2() + 1,
        })
    }

    pub(super) fn round_div(
        &mut self,
        n: Cell,
        divisor: PositiveDivisor,
        bits: u32,
    ) -> Result<Cell> {
        let d = divisor.cell;
        let value = self.witness.as_ref().map(|_| self.read(d.into()));
        if value.is_some_and(|value| value <= 0) {
            return Err("nonpositive Qwen3 divisor".into());
        }
        let q = self.put(TRACE, |b| {
            let divisor = b.read(d.into());
            (2 * b.read(n.into()) + divisor).div_euclid(2 * divisor)
        })?;
        let remainder = value.map(|d| (2 * self.read(n.into()) + d).rem_euclid(2 * d));
        let slack = remainder.zip(value).map(|(r, d)| 2 * d - 1 - r);
        let width = divisor.remainder_bits;
        let low = self.digits(remainder, width)?;
        let high = self.digits(slack, width)?;
        if self.emit {
            // Range-check the two expressions through their digits. Neither
            // the remainder nor the slack needs an additional committed cell.
            let quotient = [
                (2, n.into(), 1.into()),
                (1, d.into(), 1.into()),
                (-2, d.into(), q.into()),
            ];
            let bound = [(2, d.into(), 1.into()), (-1, 1.into(), 1.into())];
            let range = |digits| {
                (0..).zip(digits).map(|(i, &digit): (usize, &Cell)| {
                    (-(1i128 << (4 * i)), digit.into(), 1.into())
                })
            };
            self.constrain(quotient.into_iter().chain(range(low.iter())))?;
            self.constrain(
                bound
                    .into_iter()
                    .chain(range(low.iter()))
                    .chain(range(high.iter())),
            )?;
        }
        self.signed(q, bits)?;
        Ok(q)
    }

    pub(super) fn sqrt(&mut self, n: Cell, bits: u32) -> Result<Cell> {
        if self.witness.is_some() && self.read(n.into()) < 0 {
            return Err("negative radicand".into());
        }
        let root = self.put(TRACE, |b| (b.read(n.into()) as u128).isqrt() as i128)?;
        let sq = self.mul(root, root)?;
        let lo = self.affine(TRACE, &[(1, n.into()), (-1, sq.into())])?;
        let hi = self.affine(TRACE, &[(2, root.into()), (-1, lo.into())])?;
        self.unsigned(root, bits)?;
        self.unsigned(lo, bits + 1)?;
        self.unsigned(hi, bits + 1)?;
        Ok(root)
    }

    pub(super) fn finish(self) -> Result<Finished> {
        if self
            .source
            .is_some_and(|(input, weights)| [input.len(), weights.len()] != self.consumed)
        {
            return Err("Qwen3 tensor data have extra elements".into());
        }
        let mut equations = Vec::new();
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
        for ((inner, ga, gb), columns) in self.dots {
            let rows = columns.result.len().next_power_of_two();
            let inner_len = inner.next_power_of_two();
            equations.push(Equation {
                inner_len,
                rows,
                operands: vec![
                    packed(Some(ga), columns.left, inner, inner_len),
                    packed(Some(gb), columns.right, inner, inner_len),
                    packed(Some(self.roles[TRACE]), columns.result, 1, inner_len),
                    Operand::Constant(1),
                ],
                terms: vec![
                    Term {
                        coefficient: 1,
                        left: 0,
                        right: 1,
                    },
                    Term {
                        coefficient: -1,
                        left: 2,
                        right: 3,
                    },
                ],
            });
        }
        let mut lookups: Vec<_> = self
            .reads
            .into_values()
            .map(|reads| Lookup {
                table: reads.table,
                packed_address: false,
                address_offset: reads.address_offset,
                group: self.roles[TRACE],
                address: reads
                    .addresses
                    .into_iter()
                    .map(|cell| Some(cell.offset))
                    .collect(),
                output: reads
                    .outputs
                    .into_iter()
                    .map(|cell| Some(cell.offset))
                    .collect(),
            })
            .collect();
        if let Some(reads) = self.exponent_reads {
            lookups.push(Lookup {
                table: reads.table,
                packed_address: true,
                address_offset: 0,
                group: self.roles[TRACE],
                address: Vec::new(),
                output: reads
                    .outputs
                    .into_iter()
                    .map(|cell| Some(cell.offset))
                    .collect(),
            });
        }
        let witness = self.witness.map(|groups| Witness {
            dense: groups
                .into_iter()
                .map(|values| values.into_iter().map(scalar).collect())
                .collect(),
            digits: self.digit_keys,
            exponent_addresses: self.exponent_addresses,
            causal_scores: self.score_values.into_iter().map(scalar).collect(),
        });
        Ok((
            self.sizes,
            self.selector_rows,
            self.digit_sizes,
            equations,
            self.projections,
            self.projection_outputs,
            lookups,
            self.maxima,
            self.exponent_layout
                .map(|(shift, high_bits, sentinel)| Relation {
                    group: self.roles[TRACE],
                    shift,
                    high_bits,
                    sentinel,
                    rows: std::sync::Arc::new(self.exponent),
                }),
            self.score_heads,
            witness,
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
