//! Sparse K=16 Shout commitments with a single opening per physical shard.
use super::*;
use akita_transcript::ext_challenge;
use jolt_field::Unreduced;
use rayon::prelude::*;

pub const LANES: usize = 16;
pub const BITS: usize = 4;

pub(super) const FIRST_DIGIT_GROUP: usize = usize::MAX - (BITS - 1);

pub(super) fn digit_width(group: usize) -> Option<usize> {
    group.checked_sub(FIRST_DIGIT_GROUP)
}

#[derive(Default)]
pub(super) struct Digits {
    data: Vec<u8>,
    len: usize,
}

impl Digits {
    pub(super) fn push(&mut self, key: u8) {
        if self.len % 2 == 0 {
            self.data.push(key);
        } else {
            *self.data.last_mut().expect("low digit") |= key << 4;
        }
        self.len += 1;
    }

    pub(super) fn get(&self, index: usize) -> u8 {
        (self.data[index / 2] >> (4 * (index % 2))) & 15
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }
}

pub(super) struct Form {
    pub rows: Rc<[E]>,
    pub lanes: [E; LANES],
    pub value: E,
}

struct Part<'a> {
    rows: &'a [E],
    lanes: Vec<E>,
}

fn parts<'a>(
    forms: &'a [Form],
    mixing: &[E],
    range: Range<usize>,
    mut start: usize,
) -> Vec<Part<'a>> {
    forms
        .iter()
        .zip(mixing)
        .filter_map(|(form, &weight)| {
            let end = start + form.rows.len();
            let lo = range.start.max(start);
            let hi = range.end.min(end);
            let part = (lo < hi).then(|| Part {
                rows: &form.rows[lo - start..hi - start],
                lanes: form.lanes.iter().map(|&lane| lane * weight).collect(),
            });
            start = end;
            part
        })
        .collect()
}

fn rows<'a>(parts: &'a [Part<'a>], size: usize) -> impl Iterator<Item = (E, &'a [E])> {
    let used = parts.iter().map(|part| part.rows.len()).sum::<usize>();
    parts
        .iter()
        .flat_map(|part| {
            part.rows
                .iter()
                .map(|&weight| (weight, part.lanes.as_slice()))
        })
        .chain(std::iter::repeat_n((E::zero(), &[][..]), size - used))
}

fn linear_rows<'a>(
    parts: &'a [Part<'a>],
    size: usize,
    digits: &'a [E],
    lanes: &'a [E],
) -> impl Iterator<Item = (E, &'a [E])> {
    digits
        .iter()
        .map(move |&weight| (weight, lanes))
        .chain(rows(parts, size - digits.len()))
}

fn digit_intervals(sizes: &[usize; BITS], shard: &Range<usize>) -> [Range<usize>; BITS] {
    let mut offset = 0;
    std::array::from_fn(|i| {
        let start = offset;
        offset += sizes[i];
        let lo = start.clamp(shard.start, shard.end) - shard.start;
        let hi = offset.clamp(shard.start, shard.end) - shard.start;
        lo..hi
    })
}

fn prefix_product(count: usize, left: &[E], right: &[E]) -> E {
    let mut total = E::one();
    let mut prefix = E::zero();
    for (bit, (&a, &b)) in left.iter().zip(right).enumerate() {
        let zero = (E::one() - a) * (E::one() - b);
        let one = a * b;
        prefix = if count >> bit & 1 != 0 {
            zero * total + one * prefix
        } else {
            zero * prefix
        };
        total *= zero + one;
    }
    if count == 1 << left.len() {
        total
    } else {
        prefix
    }
}

type Run = (usize, usize, Range<usize>);

fn digit_runs(
    forms: &[OpeningForm<'_>],
    sizes: &[usize; BITS],
    boundaries: &[usize],
) -> Vec<Vec<Run>> {
    let mut runs = vec![Vec::new(); boundaries.len()];
    let mut offsets = [0; BITS];
    for i in 1..BITS {
        offsets[i] = offsets[i - 1] + sizes[i - 1];
    }
    for (form, &(group, indices, ref basis, _)) in forms.iter().enumerate() {
        let offset = offsets[digit_width(group).expect("digit form")];
        let mut current: Option<(usize, usize)> = None;
        for position in 0..basis.len(indices) {
            let Some(cell) = basis.cell(indices, position) else {
                continue;
            };
            let index = offset + cell;
            if current.is_some_and(|(shard, _)| {
                index < boundaries[shard] && (shard == 0 || index >= boundaries[shard - 1])
            }) {
                continue;
            }
            if let Some((shard, start)) = current {
                runs[shard].push((form, offset, start..position));
            }
            current = Some((boundaries.partition_point(|&end| end <= index), position));
        }
        if let Some((shard, start)) = current {
            runs[shard].push((form, offset, start..basis.len(indices)));
        }
    }
    runs
}

fn fold(values: &mut Vec<E>, r: E) {
    for i in 0..values.len() / 2 {
        let lo = values[2 * i];
        values[i] = lo + (values[2 * i + 1] - lo) * r;
    }
    values.truncate(values.len() / 2);
}

pub(super) fn prefix_weight(count: usize, point: &[E]) -> E {
    if count == 1 << point.len() {
        return E::one();
    }
    let mut prefix = E::one();
    let mut sum = E::zero();
    for (bit, &r) in point.iter().enumerate().rev() {
        let zero = E::one() - r;
        if count >> bit & 1 != 0 {
            sum += prefix * zero;
            prefix *= r;
        } else {
            prefix *= zero;
        }
    }
    sum
}

// As in compressed sumcheck, recover the linear coefficient from the
// running claim. Accumulate the constant and leading terms before reducing.
type LaneSums = [E; LANES];

fn lane_sums(keys: &[u8], weights: &[E]) -> LaneSums {
    let sum = |keys: &[u8], weights: &[E]| {
        let mut result = [E::zero(); LANES];
        for (&key, &weight) in keys.iter().zip(weights) {
            result[key as usize] += weight;
        }
        result
    };
    let size = keys.len().min(weights.len());
    let chunk = 1 << 16;
    if size <= chunk {
        return sum(keys, weights);
    }
    keys[..size]
        .par_chunks(chunk)
        .zip(weights[..size].par_chunks(chunk))
        .map(|(keys, weights)| sum(keys, weights))
        .reduce(
            || [E::zero(); LANES],
            |mut left, right| {
                for (left, right) in left.iter_mut().zip(right) {
                    *left += right;
                }
                left
            },
        )
}

struct LaneBuckets {
    eq: LaneSums,
    numeric: LaneSums,
    invalid: [LaneSums; BITS],
    parts: Vec<LaneSums>,
}

impl LaneBuckets {
    fn new(
        keys: &[u8],
        row_eq: &[E],
        digits: &[E],
        address_start: usize,
        address: &[E],
        parts: &[Part<'_>],
        intervals: &[Range<usize>; BITS],
    ) -> Self {
        let mut numeric = lane_sums(keys, digits);
        if !address.is_empty() {
            for (sum, part) in numeric
                .iter_mut()
                .zip(lane_sums(&keys[address_start..], address))
            {
                *sum += part;
            }
        }
        let invalid = std::array::from_fn(|width| {
            let range = intervals[width].clone();
            lane_sums(&keys[range.clone()], &row_eq[range])
        });
        let mut eq = lane_sums(&keys[digits.len()..], &row_eq[digits.len()..keys.len()]);
        for width in &invalid {
            for (sum, &weight) in eq.iter_mut().zip(width) {
                *sum += weight;
            }
        }
        let mut start = digits.len();
        let parts = parts
            .iter()
            .map(|part| {
                let end = start + part.rows.len();
                let values = lane_sums(&keys[start..end], part.rows);
                start = end;
                values
            })
            .collect();
        Self {
            eq,
            numeric,
            invalid,
            parts,
        }
    }

    fn root(&self, digits: &[E], parts: &[Part<'_>], hamming: E) -> E {
        (0..LANES).fold(hamming, |root, key| {
            self.parts.iter().zip(parts).fold(
                root + self.numeric[key] * digits[key],
                |sum, (weights, part)| sum + weights[key] * part.lanes[key],
            )
        })
    }

    fn samples(
        &self,
        bit: usize,
        mass: &LaneSums,
        lane_eq: &[E],
        digit_lane: &[E],
        invalid: &[Vec<E>; BITS],
        parts: &[Part<'_>],
        gamma: E,
        beta: E,
    ) -> [E; 3] {
        let mut samples = [E::zero(); 3];
        for (key, &mass) in mass.iter().enumerate() {
            let lane = key >> bit;
            let pair = lane & !1;
            let linear = |index| {
                let mut total = gamma * self.eq[key] + self.numeric[key] * digit_lane[index];
                for (part, coefficients) in parts.iter().zip(&self.parts) {
                    total += coefficients[key] * part.lanes[index];
                }
                for (lanes, coefficients) in invalid.iter().zip(&self.invalid).take(BITS - 1) {
                    total += coefficients[key] * lanes[index];
                }
                total
            };
            let lo = linear(pair);
            let slope = linear(pair + 1) - lo;
            let booleanity = beta * self.eq[key];
            for (sample, t) in samples.iter_mut().zip([0, 2, 3]) {
                let t = ext(scalar(t));
                let value = mass * if lane & 1 == 0 { E::one() - t } else { t };
                let eq = lane_eq[pair] + (lane_eq[pair + 1] - lane_eq[pair]) * t;
                *sample += value * (lo + slope * t + booleanity * eq * (value - E::one()));
            }
        }
        samples
    }
}

fn row_samples(s: &[E], l: &[E], eq: &[E], weight: E, claim: E) -> [E; 3] {
    type Acc = <E as Unreduced>::Product;
    let mut constant = Acc::zero();
    let mut quadratic = Acc::zero();
    let mut bool_constant = Acc::zero();
    let mut bool_quadratic = Acc::zero();
    let mut bool_cubic = Acc::zero();
    for ((s, l), eq) in s
        .chunks_exact(2)
        .zip(l.chunks_exact(2))
        .zip(eq.chunks_exact(2))
    {
        let ds = s[1] - s[0];
        let de = eq[1] - eq[0];
        let square = ds * ds;
        constant += s[0].mul_unreduced(l[0]);
        quadratic += ds.mul_unreduced(l[1] - l[0]);
        bool_constant += eq[0].mul_unreduced(s[0] * (s[0] - E::one()));
        bool_quadratic += eq[0].mul_unreduced(square);
        bool_quadratic += de.mul_unreduced(ds * (s[0] + s[0] - E::one()));
        bool_cubic += de.mul_unreduced(square);
    }
    let f0 = E::reduce_product(constant) + weight * E::reduce_product(bool_constant);
    let f1 = claim - f0;
    let c2 = E::reduce_product(quadratic) + weight * E::reduce_product(bool_quadratic);
    let c3 = weight * E::reduce_product(bool_cubic);
    [
        f0,
        f1 + f1 - f0 + c2 + c2 + c3.mul_base(scalar(6)),
        f1.mul_base(scalar(3)) - f0 - f0 + c2.mul_base(scalar(6)) + c3.mul_base(scalar(24)),
    ]
}

pub(super) struct AddressClaims<'a> {
    pub start: usize,
    pub rows: usize,
    pub chunks: usize,
    pub forms: &'a [OpeningForm<'a>],
}

impl AddressClaims<'_> {
    fn end(&self) -> usize {
        self.start + self.rows * self.chunks
    }

    fn visit(&self, range: &Range<usize>, mixing: &[E], mut add: impl FnMut(usize, E)) {
        for chunk in 0..self.chunks {
            let start = self.start + chunk * self.rows;
            let lo = range.start.max(start);
            let hi = range.end.min(start + self.rows);
            if lo >= hi {
                continue;
            }
            let radix = ext(scalar(1 << (BITS * chunk)));
            for ((_, _, basis, _), &mix) in self.forms.iter().zip(mixing) {
                let Basis::Exponent {
                    start: first,
                    weights,
                    ..
                } = basis
                else {
                    unreachable!("packed address claims use exponent rows");
                };
                let begin = (lo - start).max(*first);
                let end = (hi - start).min(*first + weights.len());
                if begin < end {
                    for row in begin..end {
                        add(start + row, weights[row - first] * (mix * radix));
                    }
                }
            }
        }
    }
}

pub(super) fn prove(
    channel: &mut impl ProofChannel,
    stage: u32,
    digit_sizes: &[usize; BITS],
    digits: &[OpeningForm<'_>],
    forms: &[Form],
    address: Option<AddressClaims<'_>>,
    groups: &[Group],
    keys: Option<impl Fn(Range<usize>) -> Result<Vec<u8>>>,
) -> Result<Vec<Evaluation>> {
    let address_forms = address.as_ref().map_or(&[][..], |address| address.forms);
    let weights = batch_weights(
        channel,
        stage,
        0,
        digits.len() + forms.len() + address_forms.len(),
    )?;
    let (mix_digits, rest) = weights.split_at(digits.len());
    let (mix_forms, mix_address) = rest.split_at(forms.len());
    let expected = digits
        .iter()
        .map(|form| form.3)
        .chain(forms.iter().map(|form| form.value))
        .chain(address_forms.iter().map(|form| form.3))
        .zip(&weights)
        .fold(E::zero(), |sum, (value, &weight)| sum + weight * value);
    let digit_total = digit_sizes.iter().sum::<usize>();
    let live_total = digit_total + forms.iter().map(|form| form.rows.len()).sum::<usize>();
    let mut capacity = 0usize;
    let boundaries = groups
        .iter()
        .map(|group| {
            let vars = group
                .profile()
                .group
                .num_vars()
                .checked_sub(BITS)
                .ok_or("invalid Shout selector group")?;
            let rows = 1usize
                .checked_shl(vars as u32)
                .ok_or("Shout selector group too large")?;
            capacity = capacity
                .checked_add(rows)
                .ok_or("Shout selector capacity overflow")?;
            Ok(capacity)
        })
        .collect::<Result<Vec<_>>>()?;
    if address
        .as_ref()
        .is_some_and(|address| address.end() > live_total)
    {
        return Err("packed address claims lie outside selector rows".into());
    }
    if capacity < live_total {
        return Err("Shout commitments do not cover the selectors".into());
    }
    let runs = digit_runs(digits, digit_sizes, &boundaries);
    let mut recorded = E::zero();
    let mut start = 0;
    let mut claims = Vec::with_capacity(groups.len());
    for (index, (&end, group)) in boundaries.iter().zip(groups).enumerate() {
        let stage = stage + 1 + u32::try_from(index)?;
        let vars = group.profile().group.num_vars();
        let size = end - start;
        let range = start..end;
        let mut parts = parts(forms, mix_forms, range.clone(), digit_total);
        let keys = keys.as_ref().map(|keys| keys(range.clone())).transpose()?;
        let intervals = digit_intervals(digit_sizes, &range);
        let digit_live = intervals.iter().map(Range::len).sum::<usize>();
        let live = live_total.clamp(start, end) - start;
        start = end;

        // One random row checks Hamming weight; an independent coefficient
        // batches Booleanity at a random lane and row with the Shout claims.
        let anchor: Vec<E> = ext_challenges(channel, site(stage, usize::MAX), vars)?;
        let gamma: E = ext_challenge(channel, site(stage, usize::MAX - 1))?;
        let beta: E = ext_challenge(channel, site(stage, usize::MAX - 2))?;
        let (lane_anchor, row_anchor) = anchor.split_at(BITS);
        let range_tag: E = ext_challenge(channel, site(stage, usize::MAX - 4))?;
        let hamming = gamma * prefix_weight(live, row_anchor);

        let mut digit_lane: Vec<_> = (0..LANES).map(|k| ext(scalar(k as i64))).collect();
        let mut invalid: [Vec<E>; BITS] = std::array::from_fn(|width| {
            (0..LANES)
                .map(|k| {
                    if k >= 1 << (width + 1) {
                        range_tag
                    } else {
                        E::zero()
                    }
                })
                .collect()
        });
        let weighted_digits = |visit: &mut dyn FnMut(usize, E)| {
            for (form, offset, run) in &runs[index] {
                let (_, indices, basis, _) = &digits[*form];
                basis.visit(indices, run.clone(), mix_digits[*form], |cell, weight| {
                    visit(offset + cell - range.start, weight);
                });
            }
        };
        let mut coefficients = Vec::new();
        let address_offset = address
            .as_ref()
            .map_or(0, |address| address.start.max(range.start));
        let mut address_weights = Vec::new();
        if let (Some(address), Some(_)) = (&address, &keys) {
            address_weights.resize(
                address.end().min(range.end).saturating_sub(address_offset),
                E::zero(),
            );
            address.visit(&range, mix_address, |row, value| {
                address_weights[row - address_offset] += value
            });
        }
        let address_start = address_offset.saturating_sub(range.start);
        let mut root = E::zero();
        let prover_lanes = keys.as_ref().map(|keys| {
            coefficients.resize(digit_live, E::zero());
            weighted_digits(&mut |row, weight| coefficients[row] += weight);
            let row_eq = equality(row_anchor);
            let buckets = LaneBuckets::new(
                keys,
                &row_eq,
                &coefficients,
                address_start,
                &address_weights,
                &parts,
                &intervals,
            );
            root = buckets.root(&digit_lane, &parts, hamming);
            (row_eq, buckets)
        });
        exchange_extension_group::<F, E, _>(
            channel,
            site(stage, usize::MAX - 3),
            std::slice::from_mut(&mut root),
        )?;
        recorded += root - hamming;
        let mut point = Vec::with_capacity(vars);

        if let (Some(keys), Some((mut row_eq, buckets))) = (&keys, prover_lanes) {
            let mut lane_eq = equality(lane_anchor);
            let mut mass = [E::one(); LANES];
            // Each key has the same folded selector value and lane factors for
            // every row. Only the sums of their public weights enter the rounds.
            for bit in 0..BITS {
                let mut samples = buckets.samples(
                    bit,
                    &mass,
                    &lane_eq,
                    &digit_lane,
                    &invalid,
                    &parts,
                    gamma,
                    beta,
                );
                let r = sumcheck::round(channel, stage, bit, &mut samples, &mut root)?;
                for (key, mass) in mass.iter_mut().enumerate() {
                    *mass *= if key >> bit & 1 == 0 { E::one() - r } else { r };
                }
                for part in &mut parts {
                    fold(&mut part.lanes, r);
                }
                fold(&mut lane_eq, r);
                fold(&mut digit_lane, r);
                for width in &mut invalid {
                    fold(width, r);
                }
                point.push(r);
            }
            let mut selector = Vec::with_capacity(size);
            selector.extend(keys.iter().map(|&key| mass[key as usize]));
            selector.resize(size, E::zero());
            let mut linear: Vec<_> = linear_rows(&parts, size, &coefficients, &digit_lane)
                .zip(&row_eq)
                .map(|((weight, lane), &eq)| {
                    gamma * eq + weight * lane.first().copied().unwrap_or_else(E::zero)
                })
                .collect();
            for (i, &weight) in address_weights.iter().enumerate() {
                linear[address_start + i] += weight * digit_lane[0];
            }
            drop(address_weights);
            for (width, interval) in intervals.iter().enumerate().take(BITS - 1) {
                for row in interval.clone() {
                    linear[row] += row_eq[row] * invalid[width][0];
                }
            }
            drop(coefficients);
            for round in BITS..vars {
                let mut samples = row_samples(&selector, &linear, &row_eq, beta * lane_eq[0], root);
                let r = sumcheck::round(channel, stage, round, &mut samples, &mut root)?;
                fold(&mut selector, r);
                fold(&mut linear, r);
                fold(&mut row_eq, r);
                point.push(r);
            }
            let mut value = selector[0];
            exchange_extension_group::<F, E, _>(
                channel,
                site(stage, vars),
                std::slice::from_mut(&mut value),
            )?;
            claims.push(Evaluation { point, value });
        } else {
            let (point, root) = sumcheck::verify(channel, stage, vars, 0, root)?;
            let mut value = E::zero();
            exchange_extension_group::<F, E, _>(
                channel,
                site(stage, vars),
                std::slice::from_mut(&mut value),
            )?;
            let (lane, row) = point.split_at(BITS);
            let lane_eq = equality(lane);
            let (low, high) = row.split_at(row.len().div_ceil(2));
            let (low, high) = (equality(low), equality(high));
            let mut linear = gamma * product_point(row, row_anchor);
            let mut weighted_rows = E::zero();
            weighted_digits(&mut |offset, weight| {
                weighted_rows += weight * low[offset % low.len()] * high[offset / low.len()];
            });
            let digit_at = lane_eq
                .iter()
                .zip(digit_lane)
                .fold(E::zero(), |sum, (&eq, lane)| sum + eq * lane);
            if let Some(address) = &address {
                address.visit(&range, mix_address, |row, weight| {
                    let offset = row - range.start;
                    weighted_rows += weight * low[offset % low.len()] * high[offset / low.len()];
                });
            }
            linear += weighted_rows * digit_at;
            for (width, interval) in intervals.iter().enumerate().take(BITS - 1) {
                if interval.is_empty() {
                    continue;
                }
                let invalid_at = lane_eq
                    .iter()
                    .zip(&invalid[width])
                    .fold(E::zero(), |sum, (&eq, &tag)| sum + eq * tag);
                linear += invalid_at
                    * (prefix_product(interval.end, row, row_anchor)
                        - prefix_product(interval.start, row, row_anchor));
            }
            let mut offset = digit_live;
            for part in parts {
                let l = lane_eq
                    .iter()
                    .zip(part.lanes)
                    .fold(E::zero(), |sum, (&eq, lane)| sum + eq * lane);
                let weight = part.rows.iter().fold(E::zero(), |sum, &w| {
                    let eq = low[offset % low.len()] * high[offset / low.len()];
                    offset += 1;
                    sum + eq * w
                });
                linear += l * weight;
            }
            if root != value * (linear + beta * product_point(&point, &anchor) * (value - E::one()))
            {
                return Err("invalid Shout selector opening relation".into());
            }
            claims.push(Evaluation { point, value });
        }
    }
    if recorded != expected {
        return Err("Shout shard claims do not match the lookup claims".into());
    }
    Ok(claims)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selector_rows_cross_physical_shards() {
        let weight = |value| ext(scalar(value));
        let form = |start| Form {
            rows: (start..start + 3).map(weight).collect::<Vec<_>>().into(),
            lanes: std::array::from_fn(|lane| weight(lane as i64 + 1)),
            value: E::zero(),
        };
        let forms = [form(1), form(4), form(7)];
        let mixing = [weight(2), weight(3), weight(4)];
        let middle = parts(&forms, &mixing, 4..8, 0);
        let evaluated: Vec<_> = rows(&middle, 4)
            .map(|(row, lanes)| row * lanes[0])
            .collect();
        assert_eq!(evaluated, [15, 18, 28, 32].map(weight));
        let end = parts(&forms, &mixing, 8..12, 0);
        let weights: Vec<_> = rows(&end, 4).map(|(row, _)| row).collect();
        assert_eq!(weights, [9, 0, 0, 0].map(weight));
    }

    #[test]
    fn lane_histograms_match_direct_round_samples() {
        let e = |a, b| E::new(scalar(a), scalar(b));
        let keys = [0, 1, 1, 0, 2, 3, 0, 5, 7, 5, 11, 13];
        let eq: Vec<_> = (0..keys.len()).map(|i| e(i as i64 + 1, -2)).collect();
        let digits: Vec<_> = (0..7).map(|i| e(i - 4, 3)).collect();
        let invalid_rows = [0..4, 4..7, 7..7, 7..7];
        let address = [e(9, 7), e(10, -1), e(0, 6)];
        let mut parts = vec![
            Part {
                rows: &eq[7..9],
                lanes: (0..LANES).map(|i| e(1, i as i64)).collect(),
            },
            Part {
                rows: &eq[9..12],
                lanes: (0..LANES).map(|i| e(i as i64, 3)).collect(),
            },
        ];
        let mut lanes = (0..LANES)
            .map(|i| ext(scalar(i as i64)))
            .collect::<Vec<_>>();
        let mut invalid: [Vec<E>; BITS] = std::array::from_fn(|width| {
            (0..LANES)
                .map(|i| {
                    if i >= 1 << (width + 1) {
                        e(2, 5)
                    } else {
                        E::zero()
                    }
                })
                .collect()
        });
        let mut lane_eq = equality(&[e(12, 3); BITS]);
        let gamma = e(5, 7);
        let beta = e(4, 11);
        let buckets = LaneBuckets::new(&keys, &eq, &digits, 8, &address, &parts, &invalid_rows);
        let mut mass = [E::one(); LANES];
        for bit in 0..BITS {
            let mut direct = [E::zero(); 3];
            for (row, (&key, (weight, table))) in keys
                .iter()
                .zip(linear_rows(&parts, keys.len(), &digits, &lanes))
                .enumerate()
            {
                let key = key as usize;
                let lane = key >> bit;
                let pair = lane & !1;
                let linear = |i| {
                    let mut v = gamma * eq[row] + weight * table[i];
                    if (8..11).contains(&row) {
                        v += address[row - 8] * lanes[i];
                    }
                    for (width, interval) in invalid_rows.iter().enumerate() {
                        if interval.contains(&row) {
                            v += eq[row] * invalid[width][i];
                        }
                    }
                    v
                };
                for (value, t) in direct.iter_mut().zip([0, 2, 3]) {
                    let t = ext(scalar(t));
                    let selected = mass[key] * if lane & 1 == 0 { E::one() - t } else { t };
                    let a = linear(pair) * (E::one() - t) + linear(pair + 1) * t;
                    let q = lane_eq[pair] * (E::one() - t) + lane_eq[pair + 1] * t;
                    *value += selected * (a + beta * eq[row] * q * (selected - E::one()));
                }
            }
            assert_eq!(
                buckets.samples(bit, &mass, &lane_eq, &lanes, &invalid, &parts, gamma, beta),
                direct
            );
            let r = e(11, 8);
            for (key, value) in mass.iter_mut().enumerate() {
                *value *= if key >> bit & 1 == 0 { E::one() - r } else { r };
            }
            for part in &mut parts {
                fold(&mut part.lanes, r);
            }
            for table in &mut invalid {
                fold(table, r);
            }
            fold(&mut lanes, r);
            fold(&mut lane_eq, r);
        }
    }

    #[test]
    fn packed_address_checks_weighted_chunks_across_shards() {
        let w = |value| ext(scalar(value));
        let form = |start, weights: Vec<E>| {
            (
                exponent::ADDRESS_GROUP,
                &[][..],
                Basis::Exponent {
                    rows: Arc::new(Vec::new()),
                    start,
                    weights: weights.into(),
                    source: exponent::Source::Address,
                },
                E::zero(),
            )
        };
        let forms = [form(0, vec![w(1), w(2)]), form(2, vec![w(3), w(4)])];
        let address = AddressClaims {
            start: 5,
            rows: 4,
            chunks: 3,
            forms: &forms,
        };
        let mut actual = [E::zero(); 4];
        address.visit(&(7..11), &[w(2), w(3)], |offset, value| {
            actual[offset - 7] += value
        });
        assert_eq!(actual, [9, 12, 32, 64].map(w));
    }

    #[test]
    fn shared_digit_routes_all_claims_across_shards() {
        let basis = || Basis::Dense(vec![E::one(); 4].into());
        let forms = [
            (
                FIRST_DIGIT_GROUP,
                &[Some(0), Some(2), Some(0), None][..],
                basis(),
                E::zero(),
            ),
            (
                FIRST_DIGIT_GROUP,
                &[Some(2), Some(1), None, None][..],
                basis(),
                E::zero(),
            ),
        ];
        let runs = digit_runs(&forms, &[3, 0, 0, 0], &[2, 4]);
        assert_eq!(runs[0], [(0, 0, 0..1), (0, 0, 2..4), (1, 0, 1..4)]);
        assert_eq!(runs[1], [(0, 0, 1..2), (1, 0, 0..1)]);
    }

    #[test]
    fn digit_width_prefix_product_matches_explicit_weights() {
        let a = [ext(scalar(2)), ext(scalar(3)), ext(scalar(4))];
        let b = [ext(scalar(8)), ext(scalar(9)), ext(scalar(10))];
        let weights = equality(&a)
            .into_iter()
            .zip(equality(&b))
            .map(|(x, y)| x * y)
            .collect::<Vec<_>>();
        for count in 0..=weights.len() {
            let expected = weights[..count]
                .iter()
                .copied()
                .fold(E::zero(), |sum, w| sum + w);
            assert_eq!(prefix_product(count, &a, &b), expected);
        }
        let mut packed = Digits::default();
        let digits = [1, 15, 0, 10, 7];
        for digit in digits {
            packed.push(digit);
        }
        assert_eq!(
            (0..packed.len()).map(|i| packed.get(i)).collect::<Vec<_>>(),
            digits
        );
    }

    #[test]
    fn hamming_target_omits_empty_padding() {
        let point = [ext(scalar(2)), ext(scalar(3)), ext(scalar(4))];
        let weights = equality(&point);
        for count in 0..=weights.len() {
            let expected = weights[..count]
                .iter()
                .copied()
                .fold(E::zero(), |sum, w| sum + w);
            assert_eq!(prefix_weight(count, &point), expected);
        }
    }
}
