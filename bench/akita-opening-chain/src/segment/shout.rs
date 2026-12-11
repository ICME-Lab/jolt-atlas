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
    pub direct_rows: usize,
    pub packed_address: bool,
    pub quotient_chunks: usize,
}

impl Lookup {
    pub(super) fn table_chunks(&self) -> usize {
        self.table
            .len()
            .next_power_of_two()
            .ilog2()
            .div_ceil(selector::BITS as u32) as usize
    }

    pub(super) fn chunks(&self) -> usize {
        self.table_chunks().max(self.quotient_chunks)
    }

    pub(super) fn rows(&self) -> usize {
        if self.direct_rows == 0 {
            self.output.len()
        } else {
            self.direct_rows
        }
    }

    pub(super) fn size(&self) -> usize {
        self.chunks() * self.rows()
    }

    pub(super) fn key(&self, source: WitnessView<'_>, row: usize) -> Result<u32> {
        let value = if self.packed_address {
            u64::from(
                *source
                    .exponent_addresses
                    .get(row)
                    .ok_or("missing packed lookup key")?,
            )
        } else if self.direct_rows != 0 {
            u64::from(
                *source
                    .silu_addresses
                    .get(row)
                    .ok_or("missing SiLU lookup key")?,
            )
        } else {
            self.address[row].map_or(0, |i| source.get(self.group, i).to_limbs())
        };
        let limit = if self.quotient_chunks == 0 {
            self.table.len() as u64
        } else {
            1u64 << (self.quotient_chunks * selector::BITS)
        };
        if value >= limit {
            return Err("Shout address outside the table".into());
        }
        Ok(value as u32)
    }

    pub(super) fn validate(&self, len: usize) -> Result<()> {
        let rows = self.rows();
        if rows == 0
            || rows.checked_next_power_of_two().is_none()
            || !(2..=65536).contains(&self.table.len())
            || (self.quotient_chunks != 0
                && (!self.packed_address
                    || self.table.len() != 64
                    || self.table.last() != Some(&0)
                    || !(2..=5).contains(&self.quotient_chunks)))
            || self.address.len()
                != if self.packed_address || self.direct_rows != 0 {
                    0
                } else {
                    rows
                }
            || (self.direct_rows != 0 && !self.output.is_empty())
        {
            return Err("invalid Shout layout".into());
        }
        if self
            .output
            .iter()
            .chain(&self.address)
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
    ) -> Result<(Vec<OpeningForm<'a>>, Vec<selector::Form>)> {
        let vars = self.rows().next_power_of_two().ilog2() as usize;
        let anchor = ext_challenges(channel, site(stage, 0), vars)?;
        self.run_at(channel, stage, witness, anchor, None)
    }

    pub(super) fn run_at<'a>(
        &'a self,
        channel: &mut impl ProofChannel,
        stage: u32,
        witness: Option<WitnessView<'_>>,
        anchor: Vec<E>,
        claim: Option<[E; 2]>,
    ) -> Result<(Vec<OpeningForm<'a>>, Vec<selector::Form>)> {
        let live = self.rows();
        let rows = live.next_power_of_two();
        let vars = rows.ilog2() as usize;
        if claim.is_some() != (self.direct_rows != 0) || anchor.len() != vars {
            return Err("invalid direct lookup claim".into());
        }
        let mut row_weights = equality(&anchor);
        let padding = row_weights[live..]
            .iter()
            .copied()
            .fold(E::zero(), |a, b| a + b);
        let eval = |cells: &[Option<usize>]| {
            witness.map_or(E::zero(), |source| {
                cells
                    .iter()
                    .zip(&row_weights)
                    .fold(E::zero(), |sum, (cell, &weight)| {
                        sum + cell.map_or(E::zero(), |i| weight.mul_base(source.get(self.group, i)))
                    })
            })
        };
        let identity = claim.is_none()
            && !self.packed_address
            && self.chunks() == 1
            && self.output == self.address
            && self.table.iter().enumerate().all(|(i, &v)| i as i64 == v);
        let values = if let Some(values) = claim {
            values.to_vec()
        } else {
            let mut values = vec![eval(&self.address)];
            if !identity {
                values.push(eval(&self.output));
            }
            exchange_extension_group::<F, E, _>(channel, site(stage, 1), &mut values)?;
            values
        };
        let mut opens = Vec::with_capacity(values.len());
        if identity {
            let tag: E = ext_challenge(channel, site(stage, 2))?;
            let lanes = std::array::from_fn(|lane| {
                ext(scalar(lane as i64))
                    + if lane >= self.table.len() {
                        tag
                    } else {
                        E::zero()
                    }
            });
            row_weights.truncate(live);
            let weights: Rc<[E]> = row_weights.into();
            opens.push((
                self.group,
                &self.address[..],
                Basis::Dense(Rc::clone(&weights)),
                values[0],
            ));
            return Ok((
                opens,
                vec![selector::Form {
                    rows: weights,
                    lanes,
                    value: values[0],
                }],
            ));
        }

        // The exponent arithmetic opens the key on these same selectors.
        // The packed path only has to bind the table output to those reads.
        let gamma: E = if self.packed_address {
            if values[0] != E::zero() {
                return Err("invalid packed lookup address claim".into());
            }
            E::zero()
        } else {
            ext_challenge(channel, site(stage, 2))?
        };
        let tag: E = ext_challenge(channel, site(stage, 3))?;
        let chunks = self.chunks();
        let table_chunks = if self.quotient_chunks == 0 { self.table_chunks() } else { 2 };
        let upper_shift = table_chunks * selector::BITS;
        let mut table: Vec<_> = (0..selector::LANES.pow(table_chunks as u32))
            .map(|i| {
                let pad = if self.quotient_chunks == 0 { tag } else { E::zero() };
                let encoded = self.table.get(i).map_or(pad, |&value| ext(scalar(value)));
                encoded + gamma * ext(scalar(i as i64))
            })
            .collect();
        let keys = witness
            .map(|source| {
                (0..live)
                    .map(|row| self.key(source, row))
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?;
        let mut root = values[1] + gamma * values[0] + padding * table[0];
        let mut histogram = None;
        let mut sparse = Vec::new();
        if let Some(keys) = &keys {
            if keys.len() >= table.len() || self.quotient_chunks != 0 {
                let mut bins = vec![E::zero(); table.len()];
                bins[0] = padding;
                for (&key, &weight) in keys.iter().zip(&row_weights) {
                    if key >> upper_shift == 0 {
                        bins[key as usize] += weight;
                    }
                }
                histogram = Some(bins);
            } else {
                sparse.extend(keys.iter().copied().zip(row_weights.iter().copied()));
                if live < rows {
                    sparse.push((0, padding));
                }
            }
        }
        row_weights.truncate(live);
        let initial: Rc<[E]> = row_weights.into();
        if claim.is_none() && !self.packed_address {
            opens.push((
                self.group,
                &self.address[..],
                Basis::Dense(Rc::clone(&initial)),
                values[0],
            ));
        }
        if claim.is_none() {
            opens.push((
                self.group,
                &self.output[..],
                Basis::Dense(initial),
                values[1],
            ));
        }

        let mut addr = Vec::new();
        for round in 0..table_chunks * selector::BITS {
            let mut samples = [E::zero(); 2];
            if let Some(bins) = &histogram {
                for (weights, values) in bins.chunks_exact(2).zip(table.chunks_exact(2)) {
                    samples[0] += weights[0] * values[0];
                    samples[1] += (weights[1] + weights[1] - weights[0])
                        * (values[1] + values[1] - values[0]);
                }
            } else {
                for &(key, weight) in &sparse {
                    let lo = table[(key & !1) as usize];
                    let hi = table[(key | 1) as usize];
                    if key & 1 == 0 {
                        samples[0] += weight * lo;
                        samples[1] -= weight * (hi + hi - lo);
                    } else {
                        samples[1] += (weight + weight) * (hi + hi - lo);
                    }
                }
            }
            let r = sample_round(channel, stage, 4 + round, &mut samples, &mut root)?;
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

        // Jolt's RA virtualization. Each column is one K=16 chunk
        // evaluated at its lane point, so the row check has degree d+1.
        let mut lanes: Vec<[E; selector::LANES]> = addr
            .chunks_exact(selector::BITS)
            .map(|point| equality(point).try_into().expect("K=16 equality table"))
            .collect();
        let mut zero_lane = [E::zero(); selector::LANES];
        zero_lane[0] = E::one();
        lanes.resize(chunks, zero_lane);
        let mut columns: Option<Vec<Vec<E>>> = None;
        let key_at = |row| {
            keys.as_ref()
                .and_then(|keys| keys.get(row))
                .copied()
                .unwrap_or(0)
        };
        let chunk = |key: u32, i| (key as usize >> (i * selector::BITS)) & (selector::LANES - 1);
        let mut point = Vec::new();
        let mut scale = E::one();
        let start = 4 + addr.len();
        for j in 0..vars {
            let mut samples = vec![E::zero(); chunks + 1];
            if witness.is_some() {
                let tail = equality(&anchor[j + 1..]);
                for (sample, t) in samples
                    .iter_mut()
                    .zip(std::iter::once(0).chain(2..=chunks + 1))
                {
                    let t = ext(scalar(t as i64));
                    let eq = scale * ((E::one() - anchor[j]) * (E::one() - t) + anchor[j] * t);
                    for (i, &w) in tail.iter().enumerate() {
                        let product = if let Some(columns) = &columns {
                            columns.iter().fold(table[0], |acc, column| {
                                let lo = column[2 * i];
                                acc * (lo + (column[2 * i + 1] - lo) * t)
                            })
                        } else {
                            let (lo, hi) = (key_at(2 * i), key_at(2 * i + 1));
                            lanes.iter().enumerate().fold(table[0], |acc, (c, lane)| {
                                let l = lane[chunk(lo, c)];
                                acc * (l + (lane[chunk(hi, c)] - l) * t)
                            })
                        };
                        *sample += w * product;
                    }
                    *sample *= eq;
                }
            }
            let r = sample_round(channel, stage, start + j, &mut samples, &mut root)?;
            if let Some(columns) = &mut columns {
                for column in columns {
                    fold(column, r);
                }
            } else if witness.is_some() {
                columns = Some(
                    lanes
                        .iter()
                        .enumerate()
                        .map(|(c, lane)| {
                            (0..rows / 2)
                                .map(|row| {
                                    let lo = lane[chunk(key_at(2 * row), c)];
                                    let hi = lane[chunk(key_at(2 * row + 1), c)];
                                    lo + (hi - lo) * r
                                })
                                .collect()
                        })
                        .collect(),
                );
            }
            scale *= anchor[j] * r + (E::one() - anchor[j]) * (E::one() - r);
            point.push(r);
        }
        let mut bits: Vec<E> = columns.map_or_else(
            || {
                lanes
                    .iter()
                    .enumerate()
                    .map(|(c, lane)| lane[chunk(key_at(0), c)])
                    .collect()
            },
            |columns| columns.iter().map(|column| column[0]).collect(),
        );
        exchange_extension_group::<F, E, _>(channel, site(stage, start + vars), &mut bits)?;
        if root != scale * bits.iter().fold(table[0], |acc, &v| acc * v) {
            return Err("Shout read terminal identity failed".into());
        }
        let mut weights = equality(&point);
        let padding = weights[live..]
            .iter()
            .copied()
            .fold(E::zero(), |a, b| a + b);
        weights.truncate(live);
        let rows: Rc<[E]> = weights.into();
        let selectors = lanes
            .into_iter()
            .zip(bits)
            .map(|(lanes, value)| selector::Form {
                rows: Rc::clone(&rows),
                value: value - padding * lanes[0],
                lanes,
            })
            .collect();
        Ok((opens, selectors))
    }
}

fn fold(values: &mut Vec<E>, challenge: E) {
    for i in 0..values.len() / 2 {
        let lo = values[2 * i];
        values[i] = lo + (values[2 * i + 1] - lo) * challenge;
    }
    values.truncate(values.len() / 2);
}

pub(super) fn sample_round(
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
