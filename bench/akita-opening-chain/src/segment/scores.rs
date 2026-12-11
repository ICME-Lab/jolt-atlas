//! Reduce openings of virtual causal scores to the committed Q and K matrices.
use super::*;

pub(super) const GROUP: usize = exponent::ADDRESS_GROUP - 1;

pub struct Head {
    pub(super) groups: [usize; 2],
    pub(super) start: usize,
    pub(super) width: usize,
    pub(super) query: Vec<Option<usize>>,
    pub(super) key: Vec<Option<usize>>,
    pub(super) window: Window,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Window {
    pub(super) sinks: usize,
    pub(super) recent: usize,
}

impl Window {
    fn excluded(self, tokens: usize) -> usize {
        if self.recent == 0 {
            return 0;
        }
        tokens
            .saturating_sub(self.sinks)
            .saturating_sub(self.recent)
    }

    pub(super) fn pairs(self, tokens: usize) -> usize {
        triangle(tokens) - triangle(self.excluded(tokens))
    }

    fn ranges(self, row: usize) -> [Range<usize>; 2] {
        let end = row + 1;
        let prefix = if self.recent == 0 {
            end
        } else {
            end.min(self.sinks)
        };
        let recent = end.saturating_sub(self.recent).max(prefix);
        [0..prefix, recent..end]
    }

    pub(super) fn keys(self, row: usize) -> impl Iterator<Item = usize> {
        self.ranges(row).into_iter().flatten()
    }

    fn rank(self, row: usize, key: usize) -> Option<usize> {
        let [prefix, recent] = self.ranges(row);
        if prefix.contains(&key) {
            Some(key)
        } else {
            recent
                .contains(&key)
                .then(|| key - recent.start + prefix.end)
        }
    }

    pub(super) fn key(self, row: usize, rank: usize) -> usize {
        let [prefix, recent] = self.ranges(row);
        if rank < prefix.end {
            rank
        } else {
            recent.start + rank - prefix.end
        }
    }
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
        self.start + self.window.pairs(self.tokens())
    }

    fn signed_tiles(&self) -> impl Iterator<Item = (Range<usize>, Range<usize>, bool)> {
        let excluded = self.window.excluded(self.tokens());
        let query = self.window.sinks + self.window.recent;
        let key = self.window.sinks;
        tiles(self.tokens())
            .into_iter()
            .map(|(q, k)| (q, k, false))
            .chain(tiles(excluded).into_iter().map(move |(q, k)| {
                (
                    query + q.start..query + q.end,
                    key + k.start..key + k.end,
                    true,
                )
            }))
    }

    fn tile_slots(&self) -> usize {
        let excluded = self.window.excluded(self.tokens());
        let tile_count = |n: usize| (2 * n).saturating_sub(1);
        (tile_count(self.tokens()) + tile_count(excluded)).next_power_of_two()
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
        if self.window.recent != 0 {
            append_word(bytes, self.window.sinks);
            append_word(bytes, self.window.recent);
        }
        Ok(())
    }

    fn columns(
        &self,
        source: WitnessView<'_>,
        rows: &[E],
        keys: &[E],
        tile_slots: usize,
    ) -> Vec<Column<'static>> {
        let channels = self.width.next_power_of_two();
        let tiles: Vec<_> = self.signed_tiles().collect();
        [&self.query, &self.key]
            .into_iter()
            .zip([rows, keys])
            .enumerate()
            .map(|(side, (cells, weights))| {
                let mut values = vec![E::zero(); tile_slots * channels];
                for (tile, (left, right, subtract)) in tiles.iter().enumerate() {
                    let span = if side == 0 { left.clone() } else { right.clone() };
                    for row in span {
                        let weight = if side == 0 && *subtract {
                            -weights[row]
                        } else {
                            weights[row]
                        };
                        for col in 0..self.width {
                            values[tile * channels + col] += weight.mul_base(
                                source
                                    .get(self.groups[side], cells[row * self.width + col].unwrap()),
                            );
                        }
                    }
                }
                Column::Dense(values)
            })
            .collect()
    }

    fn openings(
        &self,
        point: &[E],
        terminal: &[E],
        rows: &[E],
        keys: &[E],
    ) -> Vec<OpeningForm<'_>> {
        let channel_vars = self.width.next_power_of_two().ilog2() as usize;
        let (channel_point, tile_point) = point.split_at(channel_vars);
        let channel_weights: Rc<[E]> = equality(channel_point)[..self.width].into();
        let tile_weights = equality(tile_point);
        let mut query_weight = vec![E::zero(); self.tokens()];
        let mut key_weight = vec![E::zero(); self.tokens()];
        for ((left, right, subtract), &weight) in self.signed_tiles().zip(&tile_weights) {
            let query_mix = if subtract { -weight } else { weight };
            for row in left {
                query_weight[row] += query_mix * rows[row];
            }
            for key in right {
                key_weight[key] += weight * keys[key];
            }
        }
        [(&self.query, query_weight), (&self.key, key_weight)]
            .into_iter()
            .zip(self.groups)
            .zip(terminal.iter().copied())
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
            .collect()
    }
}

pub(super) fn reduce<'a>(
    heads: &'a [Head],
    forms: &[OpeningForm<'_>],
    channel: &mut impl SegmentChannel,
    stage: &mut u32,
    witness: Option<WitnessView<'_>>,
    batch_heads: bool,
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
    let mut openings = Vec::new();
    if batch_heads {
        let shape = (heads[0].tokens(), heads[0].width);
        if heads
            .iter()
            .any(|head| (head.tokens(), head.width) != shape)
        {
            return Err("batched virtual score heads must have equal shapes".into());
        }
        let n = shape.0.next_power_of_two();
        let vars = n.ilog2() as usize;
        let tile_slots = heads
            .iter()
            .map(Head::tile_slots)
            .max()
            .ok_or("missing score heads")?;
        let terms: Vec<_> = (0..heads.len())
            .map(|i| (E::one(), 2 * i, 2 * i + 1))
            .collect();
        let columns = witness.map(|view| {
            heads
                .iter()
                .zip(&runs)
                .flat_map(|(head, run)| {
                    let mut weights = vec![E::zero(); n * n];
                    score_coefficients(head, run, forms, &mix, |row, key, value| {
                        weights[row * n + key] += value;
                    });
                    let mut values = vec![E::zero(); n * n];
                    for row in 0..head.tokens() {
                        let offset = head.start + head.window.pairs(row);
                        for (rank, key) in head.window.keys(row).enumerate() {
                            values[row * n + key] = ext(view.get(GROUP, offset + rank));
                        }
                    }
                    [Column::Dense(weights), Column::Dense(values)]
                })
                .collect()
        });
        let (point, terminal) = channel.reduce(
            *stage,
            2 * vars,
            &[],
            expected,
            &terms,
            2 * heads.len(),
            columns,
        )?;
        *stage += 1;
        let keys = equality(&point[..vars]);
        let rows = equality(&point[vars..]);
        let mut claims = Vec::new();
        for ((head, run), terminal) in heads.iter().zip(&runs).zip(terminal.chunks_exact(2)) {
            check_score_coefficient(head, run, forms, &mix, &rows, &keys, terminal[0])?;
            claims.push(terminal[1]);
        }

        let variables = shape.1.next_power_of_two().ilog2() + tile_slots.ilog2();
        let mixing = batch_weights(channel, *stage, 0, heads.len())?;
        let claim = claims
            .into_iter()
            .zip(&mixing)
            .fold(E::zero(), |sum, (v, &mix)| sum + mix * v);
        let terms: Vec<_> = mixing
            .into_iter()
            .enumerate()
            .map(|(i, mix)| (mix, 2 * i, 2 * i + 1))
            .collect();
        let columns = witness.map(|view| {
            heads
                .iter()
                .flat_map(|head| head.columns(view, &rows, &keys, tile_slots))
                .collect()
        });
        let (point, terminal) = channel.reduce(
            *stage,
            variables as usize,
            &[],
            claim,
            &terms,
            2 * heads.len(),
            columns,
        )?;
        for (head, terminal) in heads.iter().zip(terminal.chunks_exact(2)) {
            openings.extend(head.openings(&point, terminal, &rows, &keys));
        }
        *stage += 1;
    } else {
        let mut sum = E::zero();
        for (head, run) in heads.iter().zip(&runs) {
            let n = head.tokens().next_power_of_two();
            let vars = n.ilog2() as usize;
            let score = |position: usize| {
                let (row, key) = (position / n, position % n);
                (row < head.tokens())
                    .then(|| head.window.rank(row, key))
                    .flatten()
                    .map_or_else(E::zero, |rank| {
                        ext(witness
                            .unwrap()
                            .get(GROUP, head.start + head.window.pairs(row) + rank))
                    })
            };
            let (columns, mut claim) = if witness.is_some() {
                let mut weights = vec![E::zero(); n * n];
                score_coefficients(head, run, forms, &mix, |row, key, value| {
                    weights[row * n + key] += value;
                });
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
            check_score_coefficient(head, run, forms, &mix, &rows, &keys, terminal[0])?;
            *stage += 1;
            let tile_slots = head.tile_slots();
            let variables = head.width.next_power_of_two().ilog2() + tile_slots.ilog2();
            let (point, terminal) = channel.reduce(
                *stage,
                variables as usize,
                &[],
                terminal[1],
                &[(E::one(), 0, 1)],
                2,
                witness.map(|view| head.columns(view, &rows, &keys, tile_slots)),
            )?;
            openings.extend(head.openings(&point, &terminal, &rows, &keys));
            *stage += 1;
        }
        if sum != expected {
            return Err("virtual score head claims do not match their batch".into());
        }
    }
    Ok(openings)
}

fn score_coefficients(
    head: &Head,
    runs: &[(usize, Range<usize>)],
    forms: &[OpeningForm<'_>],
    mixing: &[E],
    mut visit: impl FnMut(usize, usize, E),
) {
    let offsets: Vec<_> = (0..=head.tokens())
        .map(|row| head.window.pairs(row))
        .collect();
    for (form, positions) in runs {
        let (_, indices, basis, _) = &forms[*form];
        let mut row = 0;
        basis.visit(indices, positions.clone(), mixing[*form], |cell, weight| {
            let offset = cell - head.start;
            if offset < offsets[row] || offset >= offsets[row + 1] {
                row = offsets.partition_point(|&first| first <= offset) - 1;
            }
            visit(row, head.window.key(row, offset - offsets[row]), weight);
        });
    }
}

fn check_score_coefficient(
    head: &Head,
    runs: &[(usize, Range<usize>)],
    forms: &[OpeningForm<'_>],
    mixing: &[E],
    rows: &[E],
    keys: &[E],
    terminal: E,
) -> Result<()> {
    let mut coefficient = E::zero();
    score_coefficients(head, runs, forms, mixing, |row, key, weight| {
        coefficient += rows[row] * keys[key] * weight;
    });
    if terminal != coefficient {
        return Err("virtual score coefficient claim failed".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_heads_share_contraction_rounds() -> Result<()> {
        check_virtual_scores(3, 4, &[Window::default(); 2], true)
    }

    #[test]
    fn mixed_windows_reduce_only_visible_scores() -> Result<()> {
        let windows = [
            Window::default(),
            Window {
                sinks: 2,
                recent: 4,
            },
            Window {
                sinks: 2,
                recent: 2,
            },
        ];
        check_virtual_scores(11, 4, &windows, false)?;
        check_virtual_scores(11, 4, &windows, true)
    }

    #[test]
    #[ignore = "measures the virtual score reduction for a 1,024-token attention head"]
    fn profile_virtual_scores() -> Result<()> {
        check_virtual_scores(1024, 128, &[Window::default()], false)
    }

    fn check_virtual_scores(
        n: usize,
        width: usize,
        windows: &[Window],
        batched: bool,
    ) -> Result<()> {
        let count = windows.len();
        let dense: Vec<_> = (0..2 * count * n * width)
            .map(|i| scalar((i % 31) as i64 - 15))
            .collect();
        let extent = n * width;
        let mut scores = Vec::with_capacity(count * triangle(n));
        let mut heads = Vec::new();
        for (h, &window) in windows.iter().enumerate() {
            let query = h * 2 * extent;
            let key = query + extent;
            heads.push(Head {
                groups: [0; 2],
                start: scores.len(),
                width,
                query: (query..key).map(Some).collect(),
                key: (key..key + extent).map(Some).collect(),
                window,
            });
            for row in 0..n {
                for col in 0..=row {
                    if window.recent != 0 && col >= window.sinks && row - col >= window.recent {
                        continue;
                    }
                    scores.push((0..width).fold(F::zero(), |sum, d| {
                        sum + dense[query + row * width + d] * dense[key + col * width + d]
                    }));
                }
            }
        }
        let weights = vec![ext(scalar(3)); scores.len()];
        let ids: Vec<_> = (0..scores.len()).map(Some).collect();
        let value = scores
            .iter()
            .zip(&weights)
            .fold(E::zero(), |sum, (&score, &weight)| {
                sum + weight.mul_base(score)
            });
        let forms = [(GROUP, ids.as_slice(), Basis::Dense(weights.into()), value)];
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
            spans: &spans,
            projection_outputs: &[],
            silu_addresses: &[],
            maxima: &[],
            exponent_table: &[],
            exponent_addresses: &[],
            causal_scores: &scores,
        };
        let mut prover = new_prover_channel(b"virtual-score-profile");
        let start = std::time::Instant::now();
        reduce(&heads, &forms, &mut prover, &mut 1, Some(witness), batched)?;
        let elapsed = start.elapsed().as_secs_f64();
        let proof = prover.proof();
        let mut verifier = new_verifier_channel(b"virtual-score-profile", &proof);
        let claims = reduce(&heads, &forms, &mut verifier, &mut 1, None, batched)?;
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
