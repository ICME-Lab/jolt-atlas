//! Reduce openings of virtual causal scores to the committed Q and K matrices.
use super::*;

pub(super) const GROUP: usize = exponent::ADDRESS_GROUP - 1;

pub struct Head {
    pub(super) groups: [usize; 2],
    pub(super) start: usize,
    pub(super) width: usize,
    pub(super) query: Vec<Option<usize>>,
    pub(super) key: Vec<Option<usize>>,
}

fn tiles(n: usize) -> Vec<(Range<usize>, Range<usize>)> {
    let mut result: Vec<_> = (0..n).map(|i| (i..i + 1, i..i + 1)).collect();
    let mut half = 1;
    while half < n {
        for lo in (0..n).step_by(2 * half) {
            let mid = lo + half;
            let hi = (mid + half).min(n);
            if mid < hi {
                result.push((mid..hi, lo..mid));
            }
        }
        half *= 2;
    }
    result
}

fn triangle(n: usize) -> usize {
    n * (n + 1) / 2
}

impl Head {
    fn tokens(&self) -> usize {
        self.query.len() / self.width
    }

    fn end(&self) -> usize {
        self.start + triangle(self.tokens())
    }

    pub(super) fn bind(
        &self,
        bytes: &mut Vec<u8>,
        spans: &[GroupSpan],
        outputs: &[projection::OutputDigits],
    ) -> Result<()> {
        if self.width == 0
            || self.query.is_empty()
            || self.query.len() % self.width != 0
            || self.query.len() != self.key.len()
        {
            return Err("invalid virtual score head".into());
        }
        for value in [self.start, self.width, self.query.len()] {
            append_word(bytes, value);
        }
        for (&group, cells) in self.groups.iter().zip([&self.query, &self.key]) {
            append_word(bytes, group);
            let limit = operand_len_with_outputs(group, spans, &[0; selector::BITS], outputs)?;
            for cell in cells {
                append_word(
                    bytes,
                    cell.filter(|&i| i < limit)
                        .ok_or("virtual score operand outside commitment")?,
                );
            }
        }
        Ok(())
    }

    /// The MLE of the masked score is the sum of the rectangular QK MLEs.
    /// Each rectangle is rank-one in the two token-axis interpolation weights.
    fn reduce_point<'a>(
        &'a self,
        channel: &mut impl SegmentChannel,
        stage: u32,
        value: E,
        rows: &[E],
        keys: &[E],
        witness: Option<WitnessView<'_>>,
    ) -> Result<Vec<OpeningForm<'a>>> {
        let tiles = tiles(self.tokens());
        let channels = self.width.next_power_of_two();
        let tile_count = tiles.len().next_power_of_two();
        let channel_vars = channels.ilog2() as usize;
        let tile_vars = tile_count.ilog2() as usize;
        // With no equality weighting, all coordinates use quadratic rounds.
        // An empty anchor and the total bit count are passed to the product SC.
        let (point, terminal) = channel.reduce(
            stage,
            channel_vars + tile_vars,
            &[],
            value,
            &[(E::one(), 0, 1)],
            2,
            witness.map(|source| {
                [&self.query, &self.key]
                    .into_iter()
                    .zip([rows, keys])
                    .enumerate()
                    .map(|(side, (cells, weights))| {
                        let mut values = vec![E::zero(); tile_count * channels];
                        for (tile, (left, right)) in tiles.iter().enumerate() {
                            let span = if side == 0 { left } else { right };
                            for row in span.clone() {
                                for col in 0..self.width {
                                    values[tile * channels + col] +=
                                        weights[row].mul_base(source.get(
                                            self.groups[side],
                                            cells[row * self.width + col].unwrap(),
                                        ));
                                }
                            }
                        }
                        Column::Dense(values)
                    })
                    .collect()
            }),
        )?;
        let (channel_point, tile_point) = point.split_at(channel_vars);
        let channel_weights: Rc<[E]> = equality(channel_point)[..self.width].into();
        let tile_weights = equality(tile_point);
        let mut query_weight = vec![E::zero(); self.tokens()];
        let mut key_weight = vec![E::zero(); self.tokens()];
        for ((left, right), &weight) in tiles.into_iter().zip(&tile_weights) {
            for row in left {
                query_weight[row] += weight * rows[row];
            }
            for key in right {
                key_weight[key] += weight * keys[key];
            }
        }
        Ok([(&self.query, query_weight), (&self.key, key_weight)]
            .into_iter()
            .zip(self.groups)
            .zip(terminal)
            .map(|(((cells, rows), group), value)| {
                (
                    group,
                    cells.as_slice(),
                    Basis::Matrix {
                        rows: rows.into(),
                        columns: Rc::clone(&channel_weights),
                        offsets: None,
                    },
                    value,
                )
            })
            .collect())
    }
}

pub(super) fn reduce<'a>(
    heads: &'a [Head],
    forms: &[OpeningForm<'_>],
    channel: &mut impl SegmentChannel,
    stage: &mut u32,
    witness: Option<WitnessView<'_>>,
) -> Result<Vec<OpeningForm<'a>>> {
    if forms.is_empty() {
        return Ok(Vec::new());
    }
    if heads.is_empty() {
        return Err("missing virtual score heads".into());
    }
    let mix = batch_weights(channel, *stage, usize::MAX, forms.len())?;
    let expected = forms
        .iter()
        .zip(&mix)
        .fold(E::zero(), |sum, (form, &mix)| sum + form.3 * mix);
    // Score uses within a form are in ascending causal order. Partition each
    // form once so later passes over a head only visit that head's score cells.
    let mut runs = vec![Vec::new(); heads.len()];
    for (id, (_, indices, basis, _)) in forms.iter().enumerate() {
        let mut previous: Option<(usize, usize)> = None;
        for position in 0..basis.len(indices) {
            let Some(cell) = basis.cell(indices, position) else {
                continue;
            };
            if !previous
                .is_some_and(|(head, _)| (heads[head].start..heads[head].end()).contains(&cell))
            {
                if let Some((head, first)) = previous {
                    runs[head].push((id, first..position));
                }
                let head = heads.partition_point(|head| head.end() <= cell);
                if head == heads.len() || cell < heads[head].start {
                    return Err("virtual score outside its head".into());
                }
                previous = Some((head, position));
            }
        }
        if let Some((head, first)) = previous {
            runs[head].push((id, first..basis.len(indices)));
        }
    }
    let mut sum = E::zero();
    let mut openings = Vec::new();
    for (head, runs) in heads.iter().zip(runs) {
        let n = head.tokens().next_power_of_two();
        let vars = n.ilog2() as usize;
        let mut rows_for_cell = Vec::with_capacity(head.end() - head.start);
        for row in 0..head.tokens() {
            rows_for_cell.extend(std::iter::repeat_n(row, row + 1));
        }
        let coefficients = |add: &mut dyn FnMut(usize, usize, E)| {
            for (form, positions) in &runs {
                let (_, indices, basis, _) = &forms[*form];
                basis.visit(indices, positions.clone(), mix[*form], |cell, weight| {
                    let row = rows_for_cell[cell - head.start];
                    add(row, cell - head.start - triangle(row), weight);
                });
            }
        };
        let score = |position: usize| {
            let (row, key) = (position / n, position % n);
            if row < head.tokens() && key <= row {
                ext(witness
                    .unwrap()
                    .get(GROUP, head.start + triangle(row) + key))
            } else {
                E::zero()
            }
        };
        let (columns, mut claim) = if witness.is_some() {
            let mut weights = vec![E::zero(); n * n];
            coefficients(&mut |row, key, value| weights[row * n + key] += value);
            let claim = weights
                .iter()
                .enumerate()
                .fold(E::zero(), |sum, (i, &w)| sum + w * score(i));
            (
                Some(vec![Column::Dense(weights), Column::Generated(&score)]),
                claim,
            )
        } else {
            (None, E::zero())
        };
        exchange_extension_group::<F, E, _>(
            channel,
            site(*stage, usize::MAX - 1),
            std::slice::from_mut(&mut claim),
        )?;
        sum += claim;
        let (point, terminal) = channel.reduce(
            *stage,
            2 * vars,
            &[],
            claim,
            &[(E::one(), 0, 1)],
            2,
            columns,
        )?;
        let keys = equality(&point[..vars]);
        let rows = equality(&point[vars..]);
        let mut coefficient = E::zero();
        coefficients(&mut |row, key, weight| coefficient += rows[row] * keys[key] * weight);
        if terminal[0] != coefficient {
            return Err("virtual score coefficient claim failed".into());
        }
        *stage += 1;
        openings.extend(head.reduce_point(channel, *stage, terminal[1], &rows, &keys, witness)?);
        *stage += 1;
    }
    if sum != expected {
        return Err("virtual score head claims do not match their batch".into());
    }
    Ok(openings)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "measures the virtual score reduction for a 1,024-token attention head"]
    fn profile_virtual_scores() -> Result<()> {
        let n = 1024;
        let width = 128;
        let dense: Vec<_> = (0..2 * n * width)
            .map(|i| scalar((i % 31) as i64 - 15))
            .collect();
        let start = n * width;
        let mut scores = Vec::with_capacity(triangle(n));
        for row in 0..n {
            for key in 0..=row {
                scores.push((0..width).fold(F::zero(), |sum, d| {
                    sum + dense[row * width + d] * dense[start + key * width + d]
                }));
            }
        }
        let head = Head {
            groups: [0; 2],
            start: 0,
            width,
            query: (0..start).map(Some).collect(),
            key: (start..2 * start).map(Some).collect(),
        };
        let mut offsets = vec![0];
        for row in 0..n {
            offsets.push(triangle(row + 1));
        }
        let ids: Vec<_> = (0..scores.len()).map(Some).collect();
        let weights: Rc<[E]> = equality(&vec![ext(scalar(3)); n.ilog2() as usize]).into();
        let columns: Rc<[E]> = equality(&vec![ext(scalar(5)); n.ilog2() as usize]).into();
        let value = (0..n).fold(E::zero(), |sum, row| {
            (0..=row).fold(sum, |sum, key| {
                sum + (weights[row] * columns[key]).mul_base(scores[triangle(row) + key])
            })
        });
        let forms = [(
            GROUP,
            ids.as_slice(),
            Basis::Matrix {
                rows: weights,
                columns,
                offsets: Some(offsets.into()),
            },
            value,
        )];
        let physical = [dense];
        let spans = [GroupSpan {
            start: 0,
            len: physical[0].len(),
            shards: 1,
        }];
        let digits = Default::default();
        let witness = WitnessView {
            physical: &physical,
            digits: &digits,
            spans: &spans,
            projection_outputs: &[],
            silu_addresses: &[],
            maxima: &[],
            exponent_table: &[],
            exponent_addresses: &[],
            causal_scores: &scores,
        };
        let mut prover = new_prover_channel(b"virtual-score-profile");
        let heads = [head];
        let start = std::time::Instant::now();
        reduce(&heads, &forms, &mut prover, &mut 1, Some(witness))?;
        let elapsed = start.elapsed().as_secs_f64();
        let proof = prover.proof();
        let mut verifier = new_verifier_channel(b"virtual-score-profile", &proof);
        let claims = reduce(&heads, &forms, &mut verifier, &mut 1, None)?;
        verifier.check_eof()?;
        for (group, ids, basis, value) in claims {
            let mut check = E::zero();
            basis.visit(ids, 0..basis.len(ids), E::one(), |cell, weight| {
                check += weight.mul_base(witness.get(group, cell))
            });
            assert_eq!(check, value);
        }
        eprintln!(
            "virtual score tokens={n} width={width} prover_s={elapsed:.6} reduction_bytes={}",
            proof.len()
        );
        Ok(())
    }
}
