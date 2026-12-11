//! Reduce a matrix product at a random output point before running sumcheck.
use super::*;
use sumcheck::Column;

const OUTPUT_GROUP_BASE: usize = MAXIMUM_GROUP - 1;

#[derive(Clone, Copy)]
pub(crate) struct DigitColumn {
    pub(crate) width: usize,
    pub(crate) start: usize,
    pub(crate) stride: usize,
}

impl DigitColumn {
    pub(crate) fn cell(self, row: usize) -> usize {
        self.start + row * self.stride
    }
}

/// Internal rounded outputs are signed integers encoded only in their Shout digits.
pub struct OutputDigits {
    pub(crate) len: usize,
    pub(crate) bits: u32,
    signed: bool,
    pub(crate) source: Option<usize>,
    pub(crate) columns: Vec<DigitColumn>,
}

impl OutputDigits {
    pub(crate) fn group(index: usize) -> usize {
        OUTPUT_GROUP_BASE - index
    }

    pub(crate) fn get<T>(outputs: &[T], group: usize) -> Option<&T> {
        outputs.get(OUTPUT_GROUP_BASE.checked_sub(group)?)
    }

    pub(crate) fn new(
        len: usize,
        bits: u32,
        bases: [usize; selector::BITS],
        remainder_bits: u32,
    ) -> Self {
        Self::interleaved(len, bases, &[remainder_bits, bits], 1, true)
    }

    pub(crate) fn interleaved(
        len: usize,
        bases: [usize; selector::BITS],
        widths_by_field: &[u32],
        field: usize,
        signed: bool,
    ) -> Self {
        let bits = widths_by_field[field];
        let widths = |bits| {
            (0..bits)
                .step_by(selector::BITS)
                .map(move |shift| (bits - shift).min(selector::BITS as u32) as usize - 1)
        };
        let mut starts = bases;
        let mut strides = [0; selector::BITS];
        for (i, &bits) in widths_by_field.iter().enumerate() {
            for width in widths(bits) {
                strides[width] += 1;
                starts[width] += usize::from(i < field);
            }
        }
        let columns = widths(bits)
            .map(|width| {
                let column = DigitColumn {
                    width,
                    start: starts[width],
                    stride: strides[width],
                };
                starts[width] += 1;
                column
            })
            .collect();
        Self {
            len,
            bits,
            signed,
            source: None,
            columns,
        }
    }

    pub(super) fn is_virtual(&self) -> bool {
        self.columns.is_empty()
    }

    pub(super) fn read(&self, digits: &[selector::Digits; selector::BITS], row: usize) -> i64 {
        let unsigned = self
            .columns
            .iter()
            .enumerate()
            .fold(0_i64, |value, (i, &column)| {
                value
                    | (i64::from(digits[column.width].get(column.cell(row)))
                        << (selector::BITS * i))
            });
        unsigned - self.offset()
    }

    pub(crate) fn offset(&self) -> i64 {
        if self.signed {
            1 << (self.bits - 1)
        } else {
            0
        }
    }

    pub(crate) fn bind(
        &self,
        bytes: &mut Vec<u8>,
        digit_sizes: &[usize; selector::BITS],
    ) -> Result<()> {
        if self.len == 0
            || !(1..63).contains(&self.bits)
            || (!self.is_virtual()
                && self.columns.len() != self.bits.div_ceil(selector::BITS as u32) as usize)
        {
            return Err("invalid projection output digit layout".into());
        }
        append_word(bytes, self.len);
        append_word(bytes, self.bits as usize);
        bytes.push(u8::from(self.signed) | (u8::from(self.is_virtual()) << 1));
        for (i, &column) in self.columns.iter().enumerate() {
            let width = (self.bits - (i * selector::BITS) as u32).min(selector::BITS as u32);
            if column.width + 1 != width as usize
                || column.stride == 0
                || (self.len - 1)
                    .checked_mul(column.stride)
                    .and_then(|offset| column.start.checked_add(offset))
                    .is_none_or(|last| last >= digit_sizes[column.width])
            {
                return Err("projection output digit outside selector domain".into());
            }
            append_word(bytes, column.start);
            append_word(bytes, column.stride);
        }
        Ok(())
    }
}

pub struct Matrix {
    pub group: usize,
    pub indices: Vec<Option<usize>>,
    /// Offsets for rows that store only a prefix. Missing suffixes are zero.
    pub offsets: Option<Arc<[usize]>>,
}

impl Matrix {
    fn row(&self, row: usize, width: usize) -> &[Option<usize>] {
        let range = self.offsets.as_ref().map_or_else(
            || row * width..(row + 1) * width,
            |offsets| offsets[row]..offsets[row + 1],
        );
        &self.indices[range]
    }

    fn basis(&self, rows: &Rc<[E]>, columns: &Rc<[E]>) -> Basis {
        Basis::Matrix {
            rows: Rc::clone(rows),
            columns: Rc::clone(columns),
            offsets: self.offsets.clone(),
        }
    }
}

pub struct Projection {
    pub tokens: usize,
    pub input: usize,
    pub output: usize,
    pub shift: u32,
    pub activations: Matrix,
    pub weights: Matrix,
    pub rounded: Matrix,
    pub subtract: Option<Matrix>,
    /// Low-to-high radix-16 digits of the remainder.
    pub digits: Vec<Matrix>,
}

impl Projection {
    fn result_terms(&self) -> impl Iterator<Item = (&Matrix, i64)> {
        let scale = 1i64 << self.shift;
        std::iter::once((&self.rounded, scale))
            .chain(self.subtract.iter().map(move |matrix| (matrix, -scale)))
            .chain(
                self.digits
                    .iter()
                    .enumerate()
                    .map(|(i, matrix)| (matrix, 1 << (4 * i))),
            )
    }

    pub(super) fn write_cuda(&self, out: &mut Vec<u8>) -> Result<()> {
        let result_count = 1 + usize::from(self.subtract.is_some()) + self.digits.len();
        for n in [
            self.tokens,
            self.input,
            self.output,
            self.shift as usize,
            result_count,
        ] {
            append_word(out, n);
        }
        let operand = |out: &mut Vec<u8>, matrix: &Matrix, width: usize| -> Result<()> {
            if matrix.offsets.is_some() {
                return Err("CUDA Qwen projections require rectangular matrices".into());
            }
            out.push(3);
            append_word(out, width);
            out.push(1);
            append_word(out, matrix.group);
            let mut sequence = layout::Sequence::default();
            for index in &matrix.indices {
                sequence.push(i64::try_from(index.ok_or("missing CUDA projection cell")?)?);
            }
            sequence.bind(out, None)
        };
        operand(out, &self.activations, self.input)?;
        operand(out, &self.weights, self.input)?;
        for (matrix, scale) in self.result_terms() {
            out.extend_from_slice(&scale.to_le_bytes());
            operand(out, matrix, self.output)?;
        }
        Ok(())
    }

    pub(super) fn bind(
        &self,
        bytes: &mut Vec<u8>,
        spans: &[GroupSpan],
        digit_sizes: &[usize; selector::BITS],
        outputs: &[OutputDigits],
    ) -> Result<()> {
        if self.tokens == 0
            || self.input == 0
            || self.output == 0
            || self.shift > 32
            || self.digits.len() != self.shift.div_ceil(4) as usize
        {
            return Err("invalid projection layout".into());
        }
        for value in [self.tokens, self.input, self.output, self.shift as usize] {
            if value.checked_next_power_of_two().is_none() {
                return Err("projection dimensions overflow".into());
            }
            append_word(bytes, value);
        }
        bytes.push(u8::from(self.subtract.is_some()));
        let matrices = [
            (&self.activations, (self.tokens, self.input)),
            (&self.weights, (self.output, self.input)),
        ]
        .into_iter()
        .chain(
            self.result_terms()
                .map(|(matrix, _)| (matrix, (self.tokens, self.output))),
        );
        for (matrix, (rows, columns)) in matrices {
            let limit = operand_len_with_outputs(matrix.group, spans, digit_sizes, outputs)?;
            append_word(bytes, matrix.group);
            match &matrix.offsets {
                Some(offsets) => {
                    if rows.checked_add(1) != Some(offsets.len())
                        || offsets.first() != Some(&0)
                        || offsets.last() != Some(&matrix.indices.len())
                        || offsets
                            .windows(2)
                            .any(|row| row[1].checked_sub(row[0]).is_none_or(|len| len > columns))
                    {
                        return Err("invalid projection row offsets".into());
                    }
                    bytes.push(1);
                    for &offset in offsets.iter() {
                        append_word(bytes, offset);
                    }
                }
                None => {
                    if rows.checked_mul(columns) != Some(matrix.indices.len()) {
                        return Err("projection matrix has the wrong shape".into());
                    }
                    bytes.push(0);
                }
            }
            for cell in &matrix.indices {
                match cell {
                    Some(i) if *i < limit => append_word(bytes, *i + 1),
                    Some(_) => return Err("projection index outside commitment".into()),
                    None => append_word(bytes, 0),
                }
            }
        }
        Ok(())
    }
}

struct BlockWeights {
    rows: Rc<[E]>,
    outputs: Rc<[E]>,
}

pub(super) struct Evaluation {
    pub(super) point: Vec<E>,
    pub(super) value: E,
}

pub(super) fn reduce_batch<'a>(
    projections: &[&'a Projection],
    channel: &mut impl SegmentChannel,
    stage: u32,
    witness: Option<WitnessView<'_>>,
    evaluations: Option<&[Evaluation]>,
) -> Result<Vec<OpeningForm<'a>>> {
    let inner_len = projections[0].input.next_power_of_two();
    let max_vars = |axis: fn(&Projection) -> usize| {
        projections
            .iter()
            .map(|p| axis(p).next_power_of_two().ilog2() as usize)
            .max()
            .unwrap_or(0)
    };
    let (token_point, output_point) = if evaluations.is_none() {
        (
            ext_challenges(channel, site(stage, usize::MAX), max_vars(|p| p.tokens))?,
            ext_challenges(channel, site(stage, usize::MAX - 1), max_vars(|p| p.output))?,
        )
    } else {
        (Vec::new(), Vec::new())
    };
    let mut forms = Vec::new();
    let mut block_weights = Vec::with_capacity(projections.len());
    let mut result_values = Vec::new();
    let mut token_weights = BTreeMap::<usize, Rc<[E]>>::new();
    let mut output_weights = BTreeMap::<usize, Rc<[E]>>::new();
    let prefix = |point: &[E], len: usize| -> Rc<[E]> {
        let mut weights = equality(&point[..len.next_power_of_two().ilog2() as usize]);
        weights.truncate(len);
        weights.into()
    };
    for (index, projection) in projections.iter().enumerate() {
        let (rows, outputs) = if let Some(evaluations) = evaluations {
            let col_vars = projection.output.next_power_of_two().ilog2() as usize;
            let (output, token) = evaluations[index].point.split_at(col_vars);
            (
                prefix(token, projection.tokens),
                prefix(output, projection.output),
            )
        } else {
            (
                Rc::clone(
                    token_weights
                        .entry(projection.tokens)
                        .or_insert_with(|| prefix(&token_point, projection.tokens)),
                ),
                Rc::clone(
                    output_weights
                        .entry(projection.output)
                        .or_insert_with(|| prefix(&output_point, projection.output)),
                ),
            )
        };
        for (term, (matrix, _)) in projection.result_terms().enumerate() {
            let value = if let Some(evaluations) = evaluations.filter(|_| term == 0) {
                evaluations[index].value
            } else {
                witness.map_or(E::zero(), |w| {
                    rows.iter()
                        .enumerate()
                        .fold(E::zero(), |sum, (row, &weight)| {
                            let partial = matrix
                                .row(row, projection.output)
                                .iter()
                                .zip(outputs.iter())
                                .fold(E::zero(), |partial, (cell, &column)| {
                                    if let Some(i) = cell {
                                        partial + column.mul_base(w.get(matrix.group, *i))
                                    } else {
                                        partial
                                    }
                                });
                            sum + weight * partial
                        })
                })
            };
            result_values.push(value);
        }
        block_weights.push(BlockWeights { rows, outputs });
    }
    exchange_extension_group::<F, E, _>(channel, site(stage, usize::MAX - 2), &mut result_values)?;
    let mixing = batch_weights(channel, stage, usize::MAX - 3, projections.len())?;
    let mut values = result_values.into_iter();
    let mut claim = E::zero();
    let mut terms = Vec::with_capacity(projections.len());
    for (index, ((projection, basis), mix)) in projections
        .iter()
        .zip(&block_weights)
        .zip(mixing)
        .enumerate()
    {
        let divisor = 1i64 << projection.shift;
        if projection.shift != 0 {
            let valid = basis.rows.iter().copied().fold(E::zero(), |a, b| a + b)
                * basis.outputs.iter().copied().fold(E::zero(), |a, b| a + b);
            claim -= mix * valid * ext(scalar(divisor / 2));
        }
        for (term, (matrix, coefficient)) in projection.result_terms().enumerate() {
            let value = values.next().ok_or("missing projection result")?;
            claim += mix * value * ext(scalar(coefficient));
            if let Some(evaluations) = evaluations.filter(|_| term == 0) {
                if value != evaluations[index].value {
                    return Err("virtual quotient differs from its matrix product claim".into());
                }
            } else {
                forms.push((
                    matrix.group,
                    matrix.indices.as_slice(),
                    matrix.basis(&basis.rows, &basis.outputs),
                    value,
                ));
            }
        }
        terms.push((mix, 2 * index, 2 * index + 1));
    }

    // Each matrix pair factors along the two output axes. Only the
    // contraction remains once the factors have been evaluated on those axes.
    let columns = witness.map(|witness| {
        projections
            .iter()
            .zip(&block_weights)
            .flat_map(|(projection, basis)| {
                [
                    (&projection.activations, &basis.rows),
                    (&projection.weights, &basis.outputs),
                ]
                .into_iter()
                .map(move |(matrix, weights)| {
                    let mut column = vec![E::zero(); inner_len];
                    for (row, &weight) in weights.iter().enumerate() {
                        for (dst, &cell) in column.iter_mut().zip(matrix.row(row, projection.input))
                        {
                            if let Some(i) = cell {
                                *dst += weight.mul_base(witness.get(matrix.group, i));
                            }
                        }
                    }
                    Column::Dense(column)
                })
            })
            .collect()
    });
    let (point, factors) = channel.reduce(
        stage,
        inner_len.ilog2() as usize,
        &[],
        claim,
        &terms,
        terms.len() * 2,
        columns,
    )?;
    let inner_basis = equality(&point);
    let mut inner_weights = BTreeMap::<usize, Rc<[E]>>::new();
    for (index, (projection, basis)) in projections.iter().zip(&block_weights).enumerate() {
        for (matrix, weights, value) in [
            (&projection.activations, &basis.rows, factors[2 * index]),
            (&projection.weights, &basis.outputs, factors[2 * index + 1]),
        ] {
            let columns = inner_weights
                .entry(projection.input)
                .or_insert_with(|| inner_basis[..projection.input].into());
            forms.push((
                matrix.group,
                matrix.indices.as_slice(),
                matrix.basis(weights, columns),
                value,
            ));
        }
    }
    Ok(forms)
}
