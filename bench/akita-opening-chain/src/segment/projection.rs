//! Reduce a matrix product at a random output point before running sumcheck.
use super::*;
use sumcheck::Column;

pub struct Matrix {
    pub group: usize,
    pub indices: Vec<Option<usize>>,
}

pub struct Projection {
    pub tokens: usize,
    pub input: usize,
    pub output: usize,
    pub shift: u32,
    pub activations: Matrix,
    pub weights: Matrix,
    pub rounded: Matrix,
    /// Low-to-high radix-16 digits of the remainder.
    pub digits: Vec<Matrix>,
}

impl Projection {
    pub(super) fn bind(&self, bytes: &mut Vec<u8>, spans: &[GroupSpan]) -> Result<()> {
        if self.tokens == 0
            || self.input == 0
            || self.output == 0
            || !(1..=32).contains(&self.shift)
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
        let sizes = [
            (self.tokens, self.input),
            (self.output, self.input),
            (self.tokens, self.output),
        ];
        let matrices = [&self.activations, &self.weights, &self.rounded]
            .into_iter()
            .chain(&self.digits);
        let sizes = sizes.into_iter().chain(std::iter::repeat_n(
            (self.tokens, self.output),
            self.digits.len(),
        ));
        for (matrix, (rows, columns)) in matrices.zip(sizes) {
            if rows.checked_mul(columns) != Some(matrix.indices.len()) {
                return Err("projection matrix has the wrong shape".into());
            }
            let span = spans.get(matrix.group).ok_or("unknown projection group")?;
            append_word(bytes, matrix.group);
            for cell in &matrix.indices {
                match cell {
                    Some(i) if *i < span.len * span.shards => append_word(bytes, *i + 1),
                    Some(_) => return Err("projection index outside commitment".into()),
                    None => append_word(bytes, 0),
                }
            }
        }
        Ok(())
    }

    pub(super) fn reduce<'a>(
        &'a self,
        channel: &mut impl SegmentChannel,
        stage: u32,
        witness: Option<WitnessView<'_>>,
    ) -> Result<Vec<OpeningForm<'a>>> {
        let tokens: Vec<E> = ext_challenges(
            channel,
            site(stage, usize::MAX),
            self.tokens.next_power_of_two().ilog2() as usize,
        )?;
        let outputs: Vec<E> = ext_challenges(
            channel,
            site(stage, usize::MAX - 1),
            self.output.next_power_of_two().ilog2() as usize,
        )?;
        let token_basis = equality(&tokens);
        let output_basis = equality(&outputs);
        let token_basis = &token_basis[..self.tokens];
        let output_basis = &output_basis[..self.output];
        let result_basis = tensor_weights(token_basis, output_basis);
        let result_matrices: Vec<_> = std::iter::once(&self.rounded).chain(&self.digits).collect();
        let mut result_values: Vec<_> = result_matrices
            .iter()
            .map(|matrix| {
                witness.map_or(E::zero(), |w| {
                    matrix.indices.iter().zip(result_basis.iter()).fold(
                        E::zero(),
                        |sum, (&cell, &weight)| {
                            sum + weight * ext(cell.map_or(F::zero(), |i| w.get(matrix.group, i)))
                        },
                    )
                })
            })
            .collect();
        exchange_extension_group::<F, E, _>(
            channel,
            site(stage, usize::MAX - 2),
            &mut result_values,
        )?;
        let valid_rows = token_basis.iter().copied().fold(E::zero(), |a, b| a + b)
            * output_basis.iter().copied().fold(E::zero(), |a, b| a + b);
        let divisor = 1i64 << self.shift;
        let mut claim =
            result_values[0] * ext(scalar(divisor)) - valid_rows * ext(scalar(divisor / 2));
        for (i, value) in result_values.iter().skip(1).enumerate() {
            claim += *value * ext(scalar(1 << (4 * i)));
        }

        // Q/K/V/O and MLP weight matrices do not depend on the token index.
        // Activations do not depend on the output-channel index. Evaluate
        // those two axes separately before proving the inner contraction.
        let inner_len = self.input.next_power_of_two();
        let columns = witness.map(|witness| {
            [
                (&self.activations, token_basis),
                (&self.weights, output_basis),
            ]
            .into_iter()
            .map(|(matrix, basis)| {
                let mut column = vec![E::zero(); inner_len];
                for (row, &weight) in matrix.indices.chunks_exact(self.input).zip(basis) {
                    for (dst, &cell) in column.iter_mut().zip(row) {
                        *dst +=
                            weight * ext(cell.map_or(F::zero(), |i| witness.get(matrix.group, i)));
                    }
                }
                Column::Dense(column)
            })
            .collect()
        });
        let (point, factors) = channel.reduce(
            stage,
            inner_len.ilog2() as usize,
            &[],
            claim,
            &[(E::one(), 0, 1)],
            2,
            columns,
        )?;

        let mut forms = Vec::with_capacity(result_matrices.len() + 2);
        for (matrix, value) in result_matrices.into_iter().zip(result_values) {
            forms.push((
                matrix.group,
                matrix.indices.as_slice(),
                Rc::clone(&result_basis),
                value,
            ));
        }
        let inner_basis = equality(&point);
        for (matrix, basis, value) in [
            (&self.activations, token_basis, factors[0]),
            (&self.weights, output_basis, factors[1]),
        ] {
            let weights = tensor_weights(basis, &inner_basis[..self.input]);
            forms.push((matrix.group, matrix.indices.as_slice(), weights, value));
        }
        Ok(forms)
    }
}

fn tensor_weights(rows: &[E], columns: &[E]) -> Rc<[E]> {
    rows.iter()
        .flat_map(|row| columns.iter().map(move |column| *row * *column))
        .collect::<Vec<_>>()
        .into()
}
