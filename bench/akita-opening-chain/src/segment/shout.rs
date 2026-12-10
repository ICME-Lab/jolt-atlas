//! Shout over a virtual one-hot selector factored by its committed address bits.
use super::*;
use akita_transcript::ext_challenge;
use jolt_field::Field;

/// A table read whose one-hot selector is the product of binary selectors.
/// The program uses the same output indices in the consuming relations.
pub struct Lookup {
    pub table: Vec<i64>,
    pub group: usize,
    pub output: Vec<Option<usize>>,
    pub address: Vec<Option<usize>>,
    /// One column per address bit, in increasing bit order.
    pub address_bits: Vec<Vec<Option<usize>>>,
}

impl Lookup {
    fn bits(&self) -> usize {
        self.table.len().next_power_of_two().ilog2() as usize
    }

    pub(super) fn checks(&self) -> Vec<Equation> {
        let rows = self.output.len().next_power_of_two();
        let committed = |indices: &[Option<usize>]| {
            let mut indices = indices.to_vec();
            indices.resize(rows, None);
            Operand::Committed {
                group: self.group,
                indices,
            }
        };
        let term = |coefficient, left, right| Term {
            coefficient,
            left,
            right,
        };
        let mut equations = Vec::new();
        let mut address_operands = Vec::new();
        let mut address_terms = Vec::new();
        for (bit, indices) in self.address_bits.iter().enumerate() {
            equations.push(Equation {
                inner_len: 1,
                rows,
                operands: vec![committed(indices), Operand::Constant(1)],
                terms: vec![term(1, 0, 0), term(-1, 0, 1)],
            });
            let operand = address_operands.len();
            address_operands.push(committed(indices));
            address_terms.push(term(1i64 << bit, operand, self.bits() + 1));
        }
        let operand = address_operands.len();
        address_operands.push(committed(&self.address));
        address_operands.push(Operand::Constant(1));
        address_terms.push(term(-1, operand, operand + 1));
        equations.push(Equation {
            inner_len: 1,
            rows,
            operands: address_operands,
            terms: address_terms,
        });
        equations
    }

    pub(super) fn validate(&self, len: usize) -> Result<()> {
        let rows = self.output.len();
        if rows == 0
            || rows.checked_next_power_of_two().is_none()
            || self.table.len() < 2
            || self.bits() > 32
            || self.address.len() != rows
            || self.address_bits.len() != self.bits()
            || self.address_bits.iter().any(|plane| plane.len() != rows)
        {
            return Err("invalid Shout layout".into());
        }
        if self
            .output
            .iter()
            .chain(&self.address)
            .chain(self.address_bits.iter().flatten())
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
        witness: Option<WitnessView<'_>>,
    ) -> Result<Vec<OpeningForm<'a>>> {
        // A full identity table merely returns its address. The bit and address
        // equations already prove the read when both refer to the same cells.
        if self.output == self.address
            && self.table.len().is_power_of_two()
            && self
                .table
                .iter()
                .enumerate()
                .all(|(i, &value)| value == i as i64)
        {
            return Ok(Vec::new());
        }
        let live = self.output.len();
        let rows = live.next_power_of_two();
        let row_vars = rows.ilog2() as usize;
        let anchor: Vec<E> = ext_challenges(channel, site(stage, 0), row_vars)?;
        let row_weights = equality(&anchor);
        let eval_row = |source: WitnessView<'_>, cells: &[Option<usize>]| {
            cells
                .iter()
                .zip(&row_weights)
                .fold(E::zero(), |sum, (cell, weight)| {
                    sum + *weight * cell.map_or(E::zero(), |i| ext(source.get(self.group, i)))
                })
        };
        let mut output = [witness.map_or(E::zero(), |source| eval_row(source, &self.output))];
        exchange_extension_group::<F, E, _>(channel, site(stage, 1), &mut output)?;
        let mix: E = ext_challenge(channel, site(stage, 2))?;
        let mut table: Vec<_> = (0..1usize << self.bits())
            .map(|i| self.table.get(i).map_or(mix, |&value| ext(scalar(value))))
            .collect();
        let keys = witness
            .map(|source| {
                self.address
                    .iter()
                    .map(|cell| {
                        let value = cell.map_or(0, |i| source.get(self.group, i).to_limbs());
                        if value >= table.len() as u64 {
                            return Err("Shout address outside its padded domain".into());
                        }
                        Ok(value as u32)
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?;

        // Padding denotes public reads of table[0]. Its weight belongs in
        // the lookup claim, while the output opening contains the live rows.
        let padding = row_weights[live..]
            .iter()
            .copied()
            .fold(E::zero(), |a, b| a + b);
        let mut root = output[0] + padding * table[0];
        let mut histogram = None;
        let mut sparse = Vec::new();
        if let Some(keys) = &keys {
            if keys.len() >= table.len() {
                // Atlas ReadRaf: group the equality weights by address once,
                // then fold this table-sized vector alongside the LUT.
                let mut bins = vec![E::zero(); table.len()];
                bins[0] = padding;
                for (&key, &weight) in keys.iter().zip(&row_weights) {
                    bins[key as usize] += weight;
                }
                histogram = Some(bins);
            } else {
                sparse.extend(keys.iter().copied().zip(row_weights.iter().copied()));
                if live < rows {
                    sparse.push((0, padding));
                }
            }
        }

        let mut addr = Vec::new();
        for round in 0..self.bits() {
            let mut samples = [E::zero(); 2];
            if let Some(bins) = &histogram {
                for (weights, values) in bins.chunks_exact(2).zip(table.chunks_exact(2)) {
                    samples[0] += weights[0] * values[0];
                    samples[1] += (weights[1] + weights[1] - weights[0])
                        * (values[1] + values[1] - values[0]);
                }
            } else {
                for &(choice, weight) in &sparse {
                    let lo = table[(choice & !1) as usize];
                    let hi = table[(choice | 1) as usize];
                    let at_two = weight + weight;
                    if choice & 1 == 0 {
                        samples[0] += weight * lo;
                        samples[1] -= weight * (hi + hi - lo);
                    } else {
                        samples[1] += at_two * (hi + hi - lo);
                    }
                }
            }
            let r = sample_round(channel, stage, 3 + round, &mut samples, &mut root)?;
            if let Some(bins) = &mut histogram {
                fold(bins, r);
            } else {
                for (key, weight) in &mut sparse {
                    *weight *= if *key & 1 == 0 { E::one() - r } else { r };
                    *key >>= 1;
                }
            }
            fold(&mut table, r);
            addr.push(r);
        }
        let binary_selector = |r: E, bit: E| (E::one() - r) + (r + r - E::one()) * bit;
        // Keep one address per row through the first row round. Only its
        // folded bit evaluations need extension-field storage.
        let mut columns: Option<Vec<Vec<E>>> = None;
        let key_at = |row| {
            keys.as_ref()
                .and_then(|keys| keys.get(row))
                .copied()
                .unwrap_or(0)
        };
        let degree = self.address_bits.len() + 1;
        let mut point = Vec::new();
        let mut eq_scale = E::one();
        for j in 0..row_vars {
            let mut samples = vec![E::zero(); degree];
            if witness.is_some() {
                let tail = equality(&anchor[j + 1..]);
                for (sample, t) in samples.iter_mut().zip(std::iter::once(0).chain(2..=degree)) {
                    let t = ext(scalar(t as i64));
                    let eq = eq_scale * ((E::one() - anchor[j]) * (E::one() - t) + anchor[j] * t);
                    if let Some(columns) = &columns {
                        for (i, &w) in tail.iter().enumerate() {
                            let product =
                                columns
                                    .iter()
                                    .zip(&addr)
                                    .fold(table[0], |acc, (column, &r)| {
                                        let bit =
                                            column[2 * i] + (column[2 * i + 1] - column[2 * i]) * t;
                                        acc * binary_selector(r, bit)
                                    });
                            *sample += w * product;
                        }
                    } else {
                        let factors: Vec<_> = addr
                            .iter()
                            .map(|&r| {
                                [E::zero(), t, E::one() - t, E::one()]
                                    .map(|bit| binary_selector(r, bit))
                            })
                            .collect();
                        for (i, &w) in tail.iter().enumerate() {
                            let (lo, hi) = (key_at(2 * i), key_at(2 * i + 1));
                            let product =
                                factors.iter().enumerate().fold(table[0], |acc, (bit, f)| {
                                    let pair = (((lo >> bit) & 1) << 1) | ((hi >> bit) & 1);
                                    acc * f[pair as usize]
                                });
                            *sample += w * product;
                        }
                    }
                    *sample *= eq;
                }
            }
            let r = sample_round(channel, stage, 3 + self.bits() + j, &mut samples, &mut root)?;
            if let Some(columns) = &mut columns {
                for column in columns {
                    fold(column, r);
                }
            } else if witness.is_some() {
                let bits = [E::zero(), r, E::one() - r, E::one()];
                columns = Some(
                    (0..self.bits())
                        .map(|bit| {
                            (0..rows / 2)
                                .map(|row| {
                                    let lo = (key_at(2 * row) >> bit) & 1;
                                    let hi = (key_at(2 * row + 1) >> bit) & 1;
                                    bits[((lo << 1) | hi) as usize]
                                })
                                .collect()
                        })
                        .collect(),
                );
            }
            eq_scale *= anchor[j] * r + (E::one() - anchor[j]) * (E::one() - r);
            point.push(r);
        }
        let mut values: Vec<E> = columns.map_or_else(
            || {
                (0..self.bits())
                    .map(|bit| ext(scalar(((key_at(0) >> bit) & 1) as i64)))
                    .collect()
            },
            |columns| columns.iter().map(|column| column[0]).collect(),
        );
        exchange_extension_group::<F, E, _>(
            channel,
            site(stage, 3 + self.bits() + row_vars),
            &mut values,
        )?;
        if root
            != values
                .iter()
                .zip(&addr)
                .fold(eq_scale * table[0], |acc, (&bit, &r)| {
                    acc * binary_selector(r, bit)
                })
        {
            return Err("Shout read terminal identity failed".into());
        }

        let basis: Rc<[E]> = equality(&point).into();
        let mut forms = vec![(
            self.group,
            self.output.as_slice(),
            Basis::Dense(row_weights.into()),
            output[0],
        )];
        for (plane, value) in self.address_bits.iter().zip(values) {
            forms.push((
                self.group,
                plane.as_slice(),
                Basis::Dense(Rc::clone(&basis)),
                value,
            ));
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
