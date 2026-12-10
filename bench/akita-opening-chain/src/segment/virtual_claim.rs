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

pub(super) fn at_point(
    channel: &mut impl SegmentChannel,
    stage: u32,
    group: usize,
    range: Range<usize>,
    mut weights: Vec<E>,
    expected: E,
    witness: Option<WitnessView<'_>>,
) -> Result<(Vec<E>, E)> {
    let len = range.len();
    let size = len.next_power_of_two();
    let value = |i| {
        if i < len {
            ext(witness.unwrap().get(group, range.start + i))
        } else {
            E::zero()
        }
    };
    let columns = witness.map(|_| {
        let mut padded = std::mem::take(&mut weights);
        padded.resize(size, E::zero());
        vec![Column::Dense(padded), Column::Generated(&value)]
    });
    let (point, answer) = channel.reduce(
        stage,
        size.ilog2() as usize,
        &[],
        expected,
        &[(E::one(), 0, 1)],
        2,
        columns,
    )?;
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
    range: Range<usize>,
    forms: &[OpeningForm<'_>],
    mixing: &[E],
    expected: E,
    witness: Option<WitnessView<'_>>,
) -> Result<(Vec<E>, E)> {
    let mut weights = coefficients(range.end, forms, mixing)?;
    if range.start != 0 {
        weights.drain(..range.start);
    }
    at_point(channel, stage, group, range, weights, expected, witness)
}
