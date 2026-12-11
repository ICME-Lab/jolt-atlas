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
        maxima_len: usize,
    ) -> Result<()> {
        let live = self.maxima.len();
        let rows = live
            .checked_next_power_of_two()
            .ok_or("winner domain overflow")?;
        if live == 0
            || self.bits.len() != rows.ilog2() as usize
            || self.offsets.len() != live + 1
            || self.offsets[0] != 0
            || self.offsets[live] != self.scores.len()
            || self
                .offsets
                .windows(2)
                .enumerate()
                .any(|(i, pair)| pair[1].checked_sub(pair[0]).is_none_or(|len| len == 0 || len > i + 1))
            || self.bits.iter().any(|bit| bit.len() != live)
        {
            return Err("invalid causal maximum layout".into());
        }
        let dense = if self.group == MAXIMUM_GROUP {
            maxima_len
        } else {
            operand_len(self.group, spans, digit_sizes)?
        };
        append_word(bytes, self.group);
        append_word(bytes, live);
        for cell in &self.scores {
            append_word(bytes, cell.ok_or("missing virtual score")?);
        }
        for cell in &self.maxima {
            match cell {
                Some(i) if *i < dense => append_word(bytes, *i),
                _ => return Err("maximum score outside tensor".into()),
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

    fn row_len(&self, row: usize) -> usize {
        self.offsets[row + 1] - self.offsets[row]
    }

    fn reduce_scores(
        &self,
        channel: &mut impl SegmentChannel,
        stage: u32,
        anchor: &[E],
        anchor_weights: &[E],
        tag: E,
        mut claim: E,
        witness: Option<WitnessView<'_>>,
        winners: Option<&[usize]>,
    ) -> Result<(Vec<E>, [E; 2])> {
        let vars = anchor.len();
        let rows = 1 << vars;
        let score = |row: usize, key: usize| {
            ext(witness
                .unwrap()
                .get(scores::GROUP, self.scores[self.offsets[row] + key].unwrap()))
                + tag
        };
        let mut scores = winners.map(|winners| {
            winners
                .iter()
                .enumerate()
                .map(|(row, &key)| {
                    if row < self.maxima.len() && key < self.row_len(row) {
                        score(row, key)
                    } else {
                        E::zero()
                    }
                })
                .collect::<Vec<_>>()
        });
        let mut selectors = witness.map(|_| vec![E::one(); rows]);
        let mut point = Vec::with_capacity(2 * vars);
        let mut siblings = witness.map(|_| vec![E::zero(); rows]);
        for bit in 0..vars {
            let mut samples = [E::zero(); 2];
            if let (Some(winners), Some(scores), Some(selectors), Some(siblings)) =
                (winners, &scores, &selectors, &mut siblings)
            {
                let prefix = equality(&point);
                for (row, &key) in winners.iter().enumerate() {
                    let first = ((key >> bit) ^ 1) << bit;
                    let count = if row < self.maxima.len() {
                        self.row_len(row).saturating_sub(first).min(prefix.len())
                    } else {
                        0
                    };
                    // Only the sibling of the selected subtree is needed.
                    // The causal suffix is public zero and never read.
                    let sibling = prefix[..count]
                        .iter()
                        .enumerate()
                        .fold(E::zero(), |acc, (k, &w)| acc + w * score(row, first + k));
                    siblings[row] = sibling;
                    let weight = anchor_weights[row] * selectors[row];
                    let selected = scores[row];
                    if (key >> bit) & 1 == 0 {
                        samples[0] += weight * selected;
                        samples[1] -= weight * (sibling + sibling - selected);
                    } else {
                        samples[1] += (weight + weight) * (selected + selected - sibling);
                    }
                }
            }
            let r = sumcheck::round(channel, stage, bit, &mut samples, &mut claim)?;
            if let (Some(winners), Some(scores), Some(selectors), Some(siblings)) =
                (winners, &mut scores, &mut selectors, &siblings)
            {
                for (row, &key) in winners.iter().enumerate() {
                    let keep = if (key >> bit) & 1 == 0 {
                        E::one() - r
                    } else {
                        r
                    };
                    scores[row] = keep * scores[row] + (E::one() - keep) * siblings[row];
                    selectors[row] *= keep;
                }
            }
            point.push(r);
        }
        let mut scale = E::one();
        for (row, &target) in anchor.iter().enumerate() {
            let mut samples = [E::zero(); 3];
            if let (Some(scores), Some(selectors)) = (&scores, &selectors) {
                let tail = equality(&anchor[row + 1..]);
                for (sample, t) in samples.iter_mut().zip([0, 2, 3]) {
                    let t = ext(scalar(t));
                    for (i, &w) in tail.iter().enumerate() {
                        let a = scores[2 * i];
                        let b = selectors[2 * i];
                        *sample += w
                            * (a + (scores[2 * i + 1] - a) * t)
                            * (b + (selectors[2 * i + 1] - b) * t);
                    }
                    *sample *= scale * product_point(&[target], &[t]);
                }
            }
            let r = sumcheck::round(channel, stage, vars + row, &mut samples, &mut claim)?;
            if let (Some(scores), Some(selectors)) = (&mut scores, &mut selectors) {
                for values in [scores, selectors] {
                    for i in 0..values.len() / 2 {
                        let lo = values[2 * i];
                        values[i] = lo + (values[2 * i + 1] - lo) * r;
                    }
                    values.truncate(values.len() / 2);
                }
            }
            scale *= product_point(&[target], &[r]);
            point.push(r);
        }
        let mut terminal = [
            scores.map_or(E::zero(), |v| v[0]),
            selectors.map_or(E::zero(), |v| v[0]),
        ];
        exchange_extension_group::<F, E, _>(channel, site(stage, point.len() + 1), &mut terminal)?;
        if claim != scale * terminal[0] * terminal[1] {
            return Err("maximum score sumcheck terminal identity failed".into());
        }
        Ok((point, terminal))
    }

    fn run_at<'a>(
        &'a self,
        channel: &mut impl SegmentChannel,
        stage: u32,
        witness: Option<WitnessView<'_>>,
        anchor: Vec<E>,
        max: E,
    ) -> Result<Vec<OpeningForm<'a>>> {
        let live = self.maxima.len();
        let rows = live.next_power_of_two();
        let vars = self.bits.len();
        let anchor_weights = equality(&anchor);
        // A random tag on the valid scores also proves that the selected
        // position lies in the causal prefix, even if the maximum is zero.
        let tag: E = ext_challenge(channel, site(stage, usize::MAX - 1))?;
        let claim = max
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
        let (point, terminal) = self.reduce_scores(
            channel,
            stage,
            &anchor,
            &anchor_weights,
            tag,
            claim,
            witness,
            winners.as_deref(),
        )?;
        let (key_point, row_point) = point.split_at(vars);
        let row_weights = equality(row_point);
        let columns = equality(key_point);
        let prefix: Vec<_> = std::iter::once(E::zero())
            .chain(columns.iter().scan(E::zero(), |sum, &key| {
                *sum += key;
                Some(*sum)
            }))
            .collect();
        let valid = row_weights[..live].iter().enumerate().fold(E::zero(), |sum, (row, &weight)| {
            sum + weight * prefix[self.row_len(row)]
        });
        let mut openings = vec![(
            scores::GROUP,
            self.scores.as_slice(),
            Basis::Matrix {
                rows: row_weights.into(),
                columns: columns.into(),
                offsets: Some(Arc::clone(&self.offsets)),
            },
            terminal[0] - tag * valid,
        )];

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

pub(super) fn reduce<'a>(
    selections: &'a [Selection],
    forms: &[OpeningForm<'_>],
    channel: &mut impl SegmentChannel,
    stage: &mut u32,
    witness: Option<WitnessView<'_>>,
) -> Result<Vec<OpeningForm<'a>>> {
    if selections.is_empty() {
        return if forms.is_empty() {
            Ok(Vec::new())
        } else {
            Err("missing maximum selections".into())
        };
    }
    let count = selections.iter().map(|head| head.maxima.len()).sum();
    let mix = batch_weights(channel, *stage, usize::MAX, forms.len())?;
    let expected = forms
        .iter()
        .zip(&mix)
        .fold(E::zero(), |sum, (form, &m)| sum + form.3 * m);
    let weights = virtual_claim::coefficients(count, forms, &mix)?;
    let mut start = 0;
    let mut sums = Vec::with_capacity(selections.len());
    for head in selections {
        let end = start + head.maxima.len();
        if head.group != MAXIMUM_GROUP || head.maxima.iter().copied().ne((start..end).map(Some)) {
            return Err("invalid virtual maximum ordering".into());
        }
        sums.push(witness.map_or(E::zero(), |source| {
            (start..end).fold(E::zero(), |sum, i| {
                sum + weights[i].mul_base(source.get(MAXIMUM_GROUP, i))
            })
        }));
        start = end;
    }
    exchange_extension_group::<F, E, _>(channel, site(*stage, usize::MAX - 1), &mut sums)?;
    if sums.iter().copied().fold(E::zero(), |a, b| a + b) != expected {
        return Err("virtual maximum batching mismatch".into());
    }
    *stage += 1;
    let mut result = Vec::new();
    let mut start = 0;
    for (head, value) in selections.iter().zip(sums) {
        let end = start + head.maxima.len();
        let (point, claim) = virtual_claim::at_point(
            channel,
            *stage,
            MAXIMUM_GROUP,
            start..end,
            weights[start..end].to_vec(),
            value,
            witness,
        )?;
        result.extend(head.run_at(channel, *stage + 1, witness, point, claim)?);
        *stage += 2;
        start = end;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    #[ignore = "compares the CPU winner sumcheck at 1,024 tokens"]
    fn profile_causal_maximum() -> Result<()> {
        let live = 1024;
        let vars = 10;
        let mut dense = Vec::new();
        let mut offsets = vec![0];
        let mut winners = Vec::new();
        for row in 0..live {
            let winner = (row * 17 / 7) % (row + 1);
            winners.push(winner);
            dense.extend((0..=row).map(|key| scalar(-((key as i64 - winner as i64).abs()))));
            offsets.push(dense.len());
        }
        let selection = Selection {
            group: 0,
            scores: (0..dense.len()).map(Some).collect(),
            offsets: offsets.clone().into(),
            maxima: Vec::new(),
            bits: Vec::new(),
        };
        let mut selection = selection;
        selection.maxima.resize(live, None);
        let physical = [dense];
        let spans = [GroupSpan {
            start: 0,
            len: physical[0].len(),
            shards: 1,
        }];
        let digits = Default::default();
        let witness = WitnessView {
            virtual_outputs: &[],
            physical: &physical,
            digits: &digits,
            exponent_addresses: &[],
            causal_scores: &physical[0],
            spans: &spans,
            projection_outputs: &[],
            silu_addresses: &[],
            maxima: &[],
            exponent_table: &[],
        };
        let anchor = vec![ext(scalar(42)); vars];
        let weights = equality(&anchor);
        let tag = ext(scalar(99));
        let score = |position: usize| {
            let (row, key) = (position / live, position % live);
            if key <= row {
                ext(physical[0][offsets[row] + key]) + tag
            } else {
                E::zero()
            }
        };
        let selected = |position: usize| {
            if winners[position / live] == position % live {
                E::one()
            } else {
                E::zero()
            }
        };
        let mut previous = new_prover_channel(b"causal-profile");
        let start = Instant::now();
        previous.reduce(
            1,
            vars,
            &anchor,
            tag,
            &[(E::one(), 0, 1)],
            2,
            Some(vec![
                Column::Generated(&score),
                Column::Generated(&selected),
            ]),
        )?;
        let baseline = start.elapsed().as_secs_f64();
        let mut channel = new_prover_channel(b"causal-profile");
        let start = Instant::now();
        selection.reduce_scores(
            &mut channel,
            1,
            &anchor,
            &weights,
            tag,
            tag,
            Some(witness),
            Some(&winners),
        )?;
        let actual = start.elapsed().as_secs_f64();
        assert_eq!(previous.proof(), channel.proof());
        eprintln!(
            "winner tokens={live} baseline_s={baseline:.6} sparse_s={actual:.6} speedup={:.2}",
            baseline / actual
        );
        Ok(())
    }
}
