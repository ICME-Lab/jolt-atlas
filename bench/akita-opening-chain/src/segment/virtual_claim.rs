//! Combine evaluation claims on an uncommitted tensor at one sumcheck point.
use super::*;

pub(super) fn coefficients(len: usize, forms: &[OpeningForm<'_>], mixing: &[E]) -> Result<Vec<E>> {
    let mut weights = vec![E::zero(); len];
    let mut valid = true;
    for ((_, indices, basis, _), &mix) in forms.iter().zip(mixing) {
        basis.visit(indices, 0..basis.len(indices), mix, |cell, weight| {
            if let Some(coefficient) = weights.get_mut(cell) {
                *coefficient += weight;
            } else {
                valid = false;
            }
        });
    }
    if !valid {
        return Err("virtual claim outside tensor".into());
    }
    Ok(weights)
}

fn sumcheck(
    channel: &mut impl SegmentChannel,
    stage: u32,
    group: usize,
    range: Range<usize>,
    weights: Option<Vec<E>>,
    expected: E,
    witness: Option<WitnessView<'_>>,
) -> Result<(Vec<E>, Vec<E>)> {
    let len = range.len();
    let size = len.next_power_of_two();
    let value = |i| {
        if i < len {
            ext(witness.unwrap().get(group, range.start + i))
        } else {
            E::zero()
        }
    };
    let columns = weights.map(|mut weights| {
        weights.resize(size, E::zero());
        vec![Column::Dense(weights), Column::Generated(&value)]
    });
    channel.reduce(
        stage,
        size.ilog2() as usize,
        &[],
        expected,
        &[(E::one(), 0, 1)],
        2,
        columns,
    )
}

pub(super) fn at_point(
    channel: &mut impl SegmentChannel,
    stage: u32,
    group: usize,
    range: Range<usize>,
    mut weights: Vec<E>,
    expected: E,
    witness: Option<WitnessView<'_>>,
) -> Result<(Vec<E>, E)> {
    let columns = witness.map(|_| std::mem::take(&mut weights));
    let (point, answer) = sumcheck(channel, stage, group, range, columns, expected, witness)?;
    if witness.is_none() {
        let expected = equality(&point)
            .into_iter()
            .zip(weights)
            .fold(E::zero(), |sum, (eq, weight)| sum + eq * weight);
        if answer[0] != expected {
            return Err("virtual claim coefficient evaluation mismatch".into());
        }
    }
    Ok((point, answer[1]))
}

pub(super) fn reduce(
    channel: &mut impl SegmentChannel,
    stage: u32,
    group: usize,
    len: usize,
    forms: &[OpeningForm<'_>],
    mixing: &[E],
    expected: E,
    witness: Option<WitnessView<'_>>,
) -> Result<(Vec<E>, E)> {
    let columns = witness
        .map(|_| coefficients(len, forms, mixing))
        .transpose()?;
    let (point, answer) = sumcheck(channel, stage, group, 0..len, columns, expected, witness)?;
    if witness.is_none() {
        // The coefficients are a linear combination of public opening bases.
        // Evaluate each basis at the terminal point without assembling the vector.
        let low_vars = point.len() / 2;
        let (low, high) = point.split_at(low_vars);
        let (low, high) = (equality(low), equality(high));
        let mask = low.len() - 1;
        let mut partial = vec![E::zero(); high.len()];
        let mut valid = true;
        for ((_, indices, basis, _), &mix) in forms.iter().zip(mixing) {
            basis.visit(indices, 0..basis.len(indices), mix, |cell, weight| {
                if cell < len {
                    partial[cell >> low_vars] += weight * low[cell & mask];
                } else {
                    valid = false;
                }
            });
        }
        if !valid {
            return Err("virtual claim outside tensor".into());
        }
        let value = partial
            .into_iter()
            .zip(high)
            .fold(E::zero(), |sum, (v, w)| sum + v * w);
        if answer[0] != value {
            return Err("virtual claim coefficient evaluation mismatch".into());
        }
    }
    Ok((point, answer[1]))
}
