//! Sparse K=16 Shout commitments with a single opening per physical shard.
use super::*;
use akita_transcript::ext_challenge;
use jolt_field::Unreduced;

pub const LANES: usize = 16;
pub const BITS: usize = 4;

pub(super) struct Form {
    pub rows: Rc<[E]>,
    pub lanes: [E; LANES],
    pub value: E,
}

struct Part<'a> {
    rows: &'a [E],
    lanes: Vec<E>,
}

fn parts<'a>(forms: &'a [Form], mixing: &[E], range: Range<usize>) -> Vec<Part<'a>> {
    let mut start = 0;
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

fn fold(values: &mut Vec<E>, r: E) {
    for i in 0..values.len() / 2 {
        let lo = values[2 * i];
        values[i] = lo + (values[2 * i + 1] - lo) * r;
    }
    values.truncate(values.len() / 2);
}

fn prefix_weight(count: usize, point: &[E]) -> E {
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

pub(super) fn prove(
    channel: &mut impl ProofChannel,
    stage: u32,
    forms: &[Form],
    groups: &[Group],
    keys: Option<impl Fn(Range<usize>) -> Result<Vec<u8>>>,
) -> Result<Vec<Evaluation>> {
    let weights = batch_weights(channel, stage, 0, forms.len())?;
    let expected = forms
        .iter()
        .zip(&weights)
        .fold(E::zero(), |sum, (form, &weight)| sum + weight * form.value);
    let mut recorded = E::zero();
    let mut start = 0;
    let mut claims = Vec::with_capacity(groups.len());
    for (index, group) in groups.iter().enumerate() {
        let stage = stage + 1 + u32::try_from(index)?;
        let vars = group.profile().group.num_vars();
        let row_vars = vars
            .checked_sub(BITS)
            .ok_or("invalid Shout selector group")?;
        let size = 1usize
            .checked_shl(row_vars as u32)
            .ok_or("Shout selector group too large")?;
        let range = start..start + size;
        let mut parts = parts(forms, &weights, range.clone());
        let keys = keys.as_ref().map(|keys| keys(range)).transpose()?;
        start += size;

        // One random row checks Hamming weight; an independent coefficient
        // batches Booleanity at a random lane and row with the Shout claims.
        let anchor: Vec<E> = ext_challenges(channel, site(stage, usize::MAX), vars)?;
        let gamma: E = ext_challenge(channel, site(stage, usize::MAX - 1))?;
        let beta: E = ext_challenge(channel, site(stage, usize::MAX - 2))?;
        let (lane_anchor, row_anchor) = anchor.split_at(BITS);
        let live: usize = parts.iter().map(|part| part.rows.len()).sum();
        let hamming = gamma * prefix_weight(live, row_anchor);

        let mut root = keys.as_ref().map_or(E::zero(), |keys| {
            keys.iter()
                .zip(rows(&parts, size))
                .fold(hamming, |sum, (&key, (weight, lane))| {
                    sum + weight * lane.get(key as usize).copied().unwrap_or_else(E::zero)
                })
        });
        exchange_extension_group::<F, E, _>(
            channel,
            site(stage, usize::MAX - 3),
            std::slice::from_mut(&mut root),
        )?;
        recorded += root - hamming;
        let mut point = Vec::with_capacity(vars);

        if let Some(keys) = &keys {
            let mut row_eq = equality(row_anchor);
            let mut lane_eq = equality(lane_anchor);
            let mut mass = [E::one(); LANES];
            // At any lane prefix, exactly one live lane per row can
            // contribute. Fold table-sized lane weights and keep row indices.
            for bit in 0..BITS {
                let mut samples = [E::zero(); 3];
                for ((&key, (weight, lanes)), &row_weight) in
                    keys.iter().zip(rows(&parts, size)).zip(&row_eq)
                {
                    let key = key as usize;
                    let lane = key >> bit;
                    let pair = lane & !1;
                    let (lo, hi) = if lanes.is_empty() {
                        (gamma * row_weight, gamma * row_weight)
                    } else {
                        (
                            weight * lanes[pair] + gamma * row_weight,
                            weight * lanes[pair + 1] + gamma * row_weight,
                        )
                    };
                    let booleanity = beta * row_weight;
                    for (sample, t) in samples.iter_mut().zip([0, 2, 3]) {
                        let t = ext(scalar(t));
                        let value = mass[key] * if lane & 1 == 0 { E::one() - t } else { t };
                        let linear = lo + (hi - lo) * t;
                        let eq = lane_eq[pair] + (lane_eq[pair + 1] - lane_eq[pair]) * t;
                        *sample += value * (linear + booleanity * eq * (value - E::one()));
                    }
                }
                let r = sumcheck::round(channel, stage, bit, &mut samples, &mut root)?;
                for (key, mass) in mass.iter_mut().enumerate() {
                    *mass *= if key >> bit & 1 == 0 { E::one() - r } else { r };
                }
                for part in &mut parts {
                    fold(&mut part.lanes, r);
                }
                fold(&mut lane_eq, r);
                point.push(r);
            }
            let mut selector = Vec::with_capacity(size);
            selector.extend(keys.iter().map(|&key| mass[key as usize]));
            selector.resize(size, E::zero());
            let mut linear: Vec<_> = rows(&parts, size)
                .zip(&row_eq)
                .map(|((weight, lane), &eq)| {
                    gamma * eq + weight * lane.first().copied().unwrap_or_else(E::zero)
                })
                .collect();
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
            let mut offset = 0;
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
    if recorded != expected || forms.iter().map(|form| form.rows.len()).sum::<usize>() > start {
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
        let middle = parts(&forms, &mixing, 4..8);
        let evaluated: Vec<_> = rows(&middle, 4)
            .map(|(row, lanes)| row * lanes[0])
            .collect();
        assert_eq!(evaluated, [15, 18, 28, 32].map(weight));
        let end = parts(&forms, &mixing, 8..12);
        let weights: Vec<_> = rows(&end, 4).map(|(row, _)| row).collect();
        assert_eq!(weights, [9, 0, 0, 0].map(weight));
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
