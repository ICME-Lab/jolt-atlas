//! Authenticate the score at a committed binary winner index for each causal row.
use super::*;
use akita_transcript::ext_challenge;

pub struct Selection {
    pub(super) group: usize,
    pub(super) scores: Vec<Option<usize>>,
    pub(super) offsets: Arc<[usize]>,
    pub(super) maxima: Vec<Option<usize>>,
    /// Low bit first. Missing high bits in short rows are public zero.
    pub(super) bits: Vec<Vec<Option<usize>>>,
}

impl Selection {
    pub(super) fn bind(
        &self,
        bytes: &mut Vec<u8>,
        spans: &[GroupSpan],
        digit_sizes: &[usize; selector::BITS],
    ) -> Result<()> {
        let live = self.maxima.len();
        let rows = live
            .checked_next_power_of_two()
            .ok_or("winner domain overflow")?;
        if live < 2
            || self.bits.len() != rows.ilog2() as usize
            || self.offsets.len() != live + 1
            || self.offsets[0] != 0
            || self.offsets[live] != self.scores.len()
            || self
                .offsets
                .windows(2)
                .enumerate()
                .any(|(i, pair)| pair[1].checked_sub(pair[0]) != Some(i + 1))
            || self.bits.iter().any(|bit| bit.len() != live)
        {
            return Err("invalid causal maximum layout".into());
        }
        let dense = operand_len(self.group, spans, digit_sizes)?;
        append_word(bytes, self.group);
        append_word(bytes, live);
        for cell in self.scores.iter().chain(&self.maxima) {
            match cell {
                Some(i) if *i < dense => append_word(bytes, *i),
                _ => return Err("maximum score outside dense commitment".into()),
            }
        }
        for bit in &self.bits {
            for cell in bit {
                match cell {
                    Some(i) if *i < digit_sizes[0] => append_word(bytes, *i + 1),
                    None => append_word(bytes, 0),
                    _ => return Err("winner bit outside selector commitment".into()),
                }
            }
        }
        Ok(())
    }

    pub(super) fn run<'a>(
        &'a self,
        channel: &mut impl SegmentChannel,
        stage: u32,
        witness: Option<WitnessView<'_>>,
    ) -> Result<Vec<OpeningForm<'a>>> {
        let live = self.maxima.len();
        let rows = live.next_power_of_two();
        let vars = self.bits.len();
        let anchor: Vec<E> = ext_challenges(channel, site(stage, usize::MAX), vars)?;
        let anchor_weights = equality(&anchor);
        // A random tag on the valid scores also proves that the selected
        // position lies in the causal prefix, even if the maximum is zero.
        let tag: E = ext_challenge(channel, site(stage, usize::MAX - 1))?;
        let mut max = [witness.map_or(E::zero(), |source| {
            self.maxima
                .iter()
                .zip(&anchor_weights)
                .map(|(cell, &w)| w * ext(source.get(self.group, cell.unwrap())))
                .fold(E::zero(), |a, b| a + b)
        })];
        exchange_extension_group::<F, E, _>(channel, site(stage, usize::MAX - 2), &mut max)?;
        let claim = max[0]
            + tag
                * anchor_weights[..live]
                    .iter()
                    .copied()
                    .fold(E::zero(), |a, b| a + b);
        let winners = witness.map(|source| {
            (0..rows)
                .map(|row| {
                    self.bits
                        .iter()
                        .enumerate()
                        .fold(0, |winner, (shift, bit)| {
                            winner
                                | (bit
                                    .get(row)
                                    .copied()
                                    .flatten()
                                    .map_or(0, |i| usize::from(source.digits[0].get(i)))
                                    << shift)
                        })
                })
                .collect::<Vec<_>>()
        });
        let score_at = |position: usize| {
            let (row, key) = (position / rows, position % rows);
            if row < live && key <= row {
                ext(witness
                    .unwrap()
                    .get(self.group, self.scores[self.offsets[row] + key].unwrap()))
                    + tag
            } else {
                E::zero()
            }
        };
        let selected_at = |position: usize| {
            let (row, key) = (position / rows, position % rows);
            if winners.as_ref().unwrap()[row] == key {
                E::one()
            } else {
                E::zero()
            }
        };
        let (point, terminal) = channel.reduce(
            stage,
            vars,
            &anchor,
            claim,
            &[(E::one(), 0, 1)],
            2,
            witness.map(|_| {
                vec![
                    Column::Generated(&score_at),
                    Column::Generated(&selected_at),
                ]
            }),
        )?;
        let (key_point, row_point) = point.split_at(vars);
        let row_weights = equality(row_point);
        let columns = equality(key_point);
        let valid = row_weights
            .iter()
            .zip(&columns)
            .take(live)
            .scan(E::zero(), |prefix, (&row, &key)| {
                *prefix += key;
                Some(row * *prefix)
            })
            .fold(E::zero(), |a, b| a + b);
        let mut openings = vec![
            (
                self.group,
                self.maxima.as_slice(),
                Basis::Dense(anchor_weights.into()),
                max[0],
            ),
            (
                self.group,
                self.scores.as_slice(),
                Basis::Matrix {
                    rows: row_weights.into(),
                    columns: columns.into(),
                    offsets: Some(Arc::clone(&self.offsets)),
                },
                terminal[0] - tag * valid,
            ),
        ];

        // Authenticate the virtual selector using its multilinear factors on
        // the row axis. Each factor is an affine function of one winner bit.
        let mut factors = witness.map(|source| {
            self.bits
                .iter()
                .zip(key_point)
                .map(|(bit, &key)| {
                    (0..rows)
                        .map(|row| {
                            let value = bit.get(row).copied().flatten().map_or(E::zero(), |i| {
                                ext(source.get(selector::FIRST_DIGIT_GROUP, i))
                            });
                            (E::one() - key) + (key + key - E::one()) * value
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        });
        let mut claim = terminal[1];
        let mut scale = E::one();
        let mut reduced = Vec::with_capacity(vars);
        let start = point.len() + 2;
        for j in 0..vars {
            let mut samples = vec![E::zero(); vars + 1];
            if let Some(factors) = &factors {
                let tail = equality(&row_point[j + 1..]);
                for (sample, t) in samples
                    .iter_mut()
                    .zip(std::iter::once(0).chain(2..=vars + 1))
                {
                    let t = ext(scalar(t as i64));
                    for (i, &w) in tail.iter().enumerate() {
                        let product = factors.iter().fold(E::one(), |acc, col| {
                            let lo = col[2 * i];
                            acc * (lo + (col[2 * i + 1] - lo) * t)
                        });
                        *sample += w * product;
                    }
                    *sample *= scale * product_point(&[row_point[j]], &[t]);
                }
            }
            let challenge =
                shout::sample_round(channel, stage, start + j, &mut samples, &mut claim)?;
            if let Some(factors) = &mut factors {
                for col in factors {
                    for i in 0..col.len() / 2 {
                        let lo = col[2 * i];
                        col[i] = lo + (col[2 * i + 1] - lo) * challenge;
                    }
                    col.truncate(col.len() / 2);
                }
            }
            scale *= product_point(&[row_point[j]], &[challenge]);
            reduced.push(challenge);
        }
        let weights: Rc<[E]> = equality(&reduced).into();
        let mut bits: Vec<_> = self
            .bits
            .iter()
            .map(|column| {
                witness.map_or(E::zero(), |source| {
                    column
                        .iter()
                        .zip(weights.iter())
                        .fold(E::zero(), |acc, (cell, &w)| {
                            acc + cell.map_or(E::zero(), |i| {
                                w.mul_base(source.get(selector::FIRST_DIGIT_GROUP, i))
                            })
                        })
                })
            })
            .collect();
        exchange_extension_group::<F, E, _>(channel, site(stage, start + vars), &mut bits)?;
        let expected = bits.iter().zip(key_point).fold(scale, |acc, (&bit, &key)| {
            acc * ((E::one() - key) + (key + key - E::one()) * bit)
        });
        if expected != claim {
            return Err("maximum index sumcheck terminal identity failed".into());
        }
        for (column, value) in self.bits.iter().zip(bits) {
            openings.push((
                selector::FIRST_DIGIT_GROUP,
                column,
                Basis::Dense(Rc::clone(&weights)),
                value,
            ));
        }
        Ok(openings)
    }
}
