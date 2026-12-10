//! Shout over committed four-bit selector chunks.
use super::*;
use jolt_field::Field;

/// A table read with one 16-way selector chunk for each four address bits.
/// The program uses the same output indices in the consuming relations.
pub struct Lookup {
    pub table: Vec<i64>,
    pub group: usize,
    pub output: Vec<Option<usize>>,
    pub address: Vec<Option<usize>>,
    /// Each chunk is indexed by cell, then by digit.
    pub selectors: Vec<Vec<Option<usize>>>,
}

type Form<'a> = (usize, &'a [Option<usize>], Rc<[E]>, E);

impl Lookup {
    fn bits(&self) -> usize {
        self.table.len().next_power_of_two().ilog2().div_ceil(4) as usize * 4
    }

    pub(super) fn checks(&self) -> Vec<Equation> {
        let rows = self.output.len();
        let committed = |indices: &[Option<usize>]| Operand::Committed {
            group: self.group,
            indices: indices.to_vec(),
        };
        let term = |coefficient, left, right| Term {
            coefficient,
            left,
            right,
        };
        let mut equations = Vec::new();
        let mut address_operands = Vec::new();
        let mut address_terms = Vec::new();
        let first: Vec<_> = (0..rows * 16).map(|i| i64::from(i % 16 == 0)).collect();
        for (chunk, indices) in self.selectors.iter().enumerate() {
            equations.push(Equation {
                inner_len: 1,
                rows: rows * 16,
                operands: vec![committed(indices), Operand::Public(vec![1; rows * 16])],
                terms: vec![term(1, 0, 0), term(-1, 0, 1)],
            });
            equations.push(Equation {
                inner_len: 16,
                rows,
                operands: vec![
                    committed(indices),
                    Operand::Public(vec![1; rows * 16]),
                    Operand::Public(first.clone()),
                ],
                terms: vec![term(1, 0, 1), term(-1, 2, 1)],
            });
            let operand = address_operands.len();
            address_operands.push(committed(indices));
            address_operands.push(Operand::Public(
                (0..rows * 16).map(|i| (i % 16) as i64).collect(),
            ));
            address_terms.push(term(1i64 << (4 * chunk), operand, operand + 1));
        }
        let operand = address_operands.len();
        let address_at_zero = (0..rows * 16)
            .map(|i| {
                if i % 16 == 0 {
                    self.address[i / 16]
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        address_operands.push(committed(&address_at_zero));
        address_operands.push(Operand::Public(first));
        address_terms.push(term(-1, operand, operand + 1));
        equations.push(Equation {
            inner_len: 16,
            rows,
            operands: address_operands,
            terms: address_terms,
        });
        equations
    }

    pub(super) fn validate(&self, len: usize) -> Result<()> {
        let rows = self.output.len();
        if !rows.is_power_of_two()
            || self.table.len() < 2
            || self.bits() > 32
            || self.address.len() != rows
            || self.selectors.len() * 4 != self.bits()
            || self
                .selectors
                .iter()
                .any(|chunk| Some(chunk.len()) != rows.checked_mul(16))
        {
            return Err("invalid Shout layout".into());
        }
        if self
            .output
            .iter()
            .chain(&self.address)
            .chain(self.selectors.iter().flatten())
            .flatten()
            .any(|&i| i >= len)
        {
            return Err("Shout tensor index outside commitment".into());
        }
        Ok(())
    }

    pub(super) fn run<'a>(
        &'a self,
        channel: &mut impl ProofChannel,
        stage: u32,
        witness: Option<&[Vec<F>]>,
    ) -> Result<Vec<Form<'a>>> {
        let rows = self.output.len();
        let row_vars = rows.ilog2() as usize;
        let anchor: Vec<E> = ext_challenges(channel, site(stage, 0), row_vars)?;
        let row_weights = equality(&anchor);
        let eval_row = |source: &[F], cells: &[Option<usize>]| {
            cells
                .iter()
                .zip(&row_weights)
                .fold(E::zero(), |sum, (cell, weight)| {
                    sum + *weight * cell.map_or(E::zero(), |i| ext(source[i]))
                })
        };
        let mut output = [witness.map_or(E::zero(), |source| {
            eval_row(&source[self.group], &self.output)
        })];
        exchange_extension_group::<F, E, _>(channel, site(stage, 1), &mut output)?;
        let mix: E = ext_challenge(channel, site(stage, 2))?;
        let mut table: Vec<_> = (0..1usize << self.bits())
            .map(|i| self.table.get(i).map_or(mix, |&value| ext(scalar(value))))
            .collect();
        let mut choices = if let Some(source) = witness {
            let source = &source[self.group];
            let mut choices = vec![0; rows];
            for (j, chunk) in self.selectors.iter().enumerate() {
                for (row, entries) in chunk.chunks_exact(16).enumerate() {
                    let digit = entries
                        .iter()
                        .position(|cell| cell.is_some_and(|i| source[i] == F::one()))
                        .ok_or("missing Shout selector")?;
                    choices[row] |= digit << (4 * j);
                }
            }
            choices
        } else {
            Vec::new()
        };
        let mut root = output[0];
        let mut addr = Vec::new();
        let mut scales = row_weights.clone();
        for round in 0..self.bits() {
            let mut samples = vec![E::zero(); 2];
            if witness.is_some() {
                for (&choice, &scale) in choices.iter().zip(&scales) {
                    let lo = table[choice & !1];
                    let hi = table[choice | 1];
                    let digit = choice & 1;
                    if digit == 0 {
                        samples[0] += scale * lo;
                    }
                    let selector2 = if digit == 0 {
                        -E::one()
                    } else {
                        E::one() + E::one()
                    };
                    samples[1] += scale * selector2 * (hi + hi - lo);
                }
            }
            let r = sample_round(channel, stage, 3 + round, &mut samples, &mut root)?;
            for (index, scale) in choices.iter_mut().zip(&mut scales) {
                *scale *= if *index & 1 == 0 { E::one() - r } else { r };
                *index >>= 1;
            }
            fold(&mut table, r);
            addr.push(r);
        }
        let digit_weights: Vec<_> = addr.chunks_exact(4).map(equality).collect();
        let mut columns: Vec<Vec<E>> = witness.map_or_else(Vec::new, |source| {
            self.selectors
                .iter()
                .zip(&digit_weights)
                .map(|(chunk, weights)| {
                    chunk
                        .chunks_exact(16)
                        .map(|row| {
                            row.iter()
                                .zip(weights)
                                .fold(E::zero(), |sum, (cell, weight)| {
                                    sum + *weight
                                        * cell.map_or(E::zero(), |i| ext(source[self.group][i]))
                                })
                        })
                        .collect()
                })
                .collect()
        });
        let degree = self.selectors.len() + 1;
        let mut point = Vec::new();
        let mut eq_scale = E::one();
        for j in 0..row_vars {
            let mut samples = vec![E::zero(); degree];
            if witness.is_some() {
                let tail = equality(&anchor[j + 1..]);
                for (sample, t) in samples.iter_mut().zip(std::iter::once(0).chain(2..=degree)) {
                    let t = ext(scalar(t as i64));
                    let eq = eq_scale * ((E::one() - anchor[j]) * (E::one() - t) + anchor[j] * t);
                    for (i, &w) in tail.iter().enumerate() {
                        let product = columns.iter().fold(table[0], |acc, column| {
                            acc * (column[2 * i] + (column[2 * i + 1] - column[2 * i]) * t)
                        });
                        *sample += w * product;
                    }
                    *sample *= eq;
                }
            }
            let r = sample_round(channel, stage, 3 + self.bits() + j, &mut samples, &mut root)?;
            for column in &mut columns {
                fold(column, r);
            }
            eq_scale *= anchor[j] * r + (E::one() - anchor[j]) * (E::one() - r);
            point.push(r);
        }
        let mut values = if witness.is_some() {
            columns.iter().map(|column| column[0]).collect()
        } else {
            vec![E::zero(); self.selectors.len()]
        };
        exchange_extension_group::<F, E, _>(
            channel,
            site(stage, 3 + self.bits() + row_vars),
            &mut values,
        )?;
        if root
            != values
                .iter()
                .fold(eq_scale * table[0], |acc, value| acc * *value)
        {
            return Err("Shout read terminal identity failed".into());
        }

        let basis = equality(&point);
        let mut forms = vec![(
            self.group,
            self.output.as_slice(),
            row_weights.into(),
            output[0],
        )];
        for ((chunk, digits), value) in self.selectors.iter().zip(digit_weights).zip(values) {
            let tensor_basis: Vec<_> = basis
                .iter()
                .flat_map(|row| digits.iter().map(move |digit| *row * *digit))
                .collect();
            forms.push((self.group, chunk, tensor_basis.into(), value));
        }
        Ok(forms)
    }
}

fn fold(values: &mut Vec<E>, challenge: E) {
    for i in 0..values.len() / 2 {
        let lo = values[2 * i];
        values[i] = lo + (values[2 * i + 1] - lo) * challenge;
    }
    values.truncate(values.len() / 2);
}

fn sample_round(
    channel: &mut impl ProofChannel,
    stage: u32,
    round: usize,
    samples: &mut [E],
    claim: &mut E,
) -> Result<E> {
    let site = site(stage, round);
    exchange_extension_group::<F, E, _>(channel, site, samples)?;
    let r = ext_challenge(channel, site)?;
    let mut differences = vec![samples[0], *claim - samples[0]];
    differences.extend_from_slice(&samples[1..]);
    let mut power = E::one();
    *claim = differences[0];
    for order in 1..differences.len() {
        for i in 0..differences.len() - order {
            differences[i] = differences[i + 1] - differences[i];
        }
        let inverse = ext(scalar(order as i64))
            .inverse()
            .ok_or("singular Shout sample")?;
        power *= (r - ext(scalar(order as i64 - 1))) * inverse;
        *claim += differences[0] * power;
    }
    Ok(r)
}
