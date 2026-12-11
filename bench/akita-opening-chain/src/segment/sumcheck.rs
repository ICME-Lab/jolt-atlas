use akita_transcript::{exchange_extension_group, ext_challenge, ProofChannel, ProtocolSiteId};
use jolt_field::{Field, One, Ring, Unreduced, Zero};

type Acc = <E as Unreduced>::Product;

use super::{ext, site, Result, E, F};

pub(super) fn equality(point: &[E]) -> Vec<E> {
    let mut weights = vec![E::one()];
    for &value in point.iter().rev() {
        let len = weights.len();
        weights.resize(len * 2, E::zero());
        for i in (0..len).rev() {
            let high = weights[i] * value;
            weights[2 * i] = weights[i] - high;
            weights[2 * i + 1] = high;
        }
    }
    weights
}

pub(super) fn product_point(left: &[E], right: &[E]) -> E {
    left.iter().zip(right).fold(E::one(), |value, (a, b)| {
        value * ((*a * *b) + (E::one() - *a) * (E::one() - *b))
    })
}

const INV24: u64 = 14603672391686728316;

fn interpolate(values: &[E], point: E) -> E {
    // The product and the equality-weighted product have degree two and three.
    let inv2 = E::new(F::from_u64((1u64 << 63) - 29), F::zero());
    let delta = values[1] - values[0];
    let second = values[2] - values[1] - delta;
    let mut result = values[0] + delta * point + second * inv2 * point * (point - E::one());
    if values.len() >= 4 {
        let inv6 = E::new(F::from_u64(3_074_457_345_618_258_593), F::zero());
        let third = values[3] - values[2] - (values[2] - values[1]) - second;
        result += third * inv6 * point * (point - E::one()) * (point - E::one() - E::one());
        if values.len() == 5 {
            let fourth = values[4]
                - values[3]
                - (values[3] - values[2])
                - (values[3] - values[2] - (values[2] - values[1]))
                - third;
            let inv24 = ext(F::from_u64(INV24));
            result += fourth
                * inv24
                * point
                * (point - E::one())
                * (point - ext(F::from_u64(2)))
                * (point - ext(F::from_u64(3)));
        }
    }
    result
}

pub(super) fn round(
    channel: &mut impl ProofChannel,
    stage: u32,
    index: usize,
    coefficients: &mut [E],
    claim: &mut E,
) -> Result<E> {
    let round_site: ProtocolSiteId = site(stage, index);
    exchange_extension_group::<F, E, _>(channel, round_site, coefficients)?;
    let r = ext_challenge(channel, round_site)?;
    let mut values = [E::zero(); 5];
    values[0] = coefficients[0];
    values[1] = *claim - coefficients[0];
    values[2..=coefficients.len()].copy_from_slice(&coefficients[1..]);
    *claim = interpolate(&values[..=coefficients.len()], r);
    Ok(r)
}

pub(super) fn verify(
    channel: &mut impl ProofChannel,
    stage: u32,
    rounds: usize,
    unweighted_rounds: usize,
    claim: E,
) -> Result<(Vec<E>, E)> {
    verify_degree(channel, stage, rounds, unweighted_rounds, claim, 2)
}

pub(super) fn verify_degree(
    channel: &mut impl ProofChannel,
    stage: u32,
    rounds: usize,
    unweighted_rounds: usize,
    mut claim: E,
    product_degree: usize,
) -> Result<(Vec<E>, E)> {
    let mut point = Vec::with_capacity(rounds);
    for index in 0..rounds {
        let degree = product_degree + usize::from(index >= unweighted_rounds);
        let mut coefficients = [E::zero(); 4];
        point.push(round(
            channel,
            stage,
            index,
            &mut coefficients[..degree],
            &mut claim,
        )?);
    }
    Ok((point, claim))
}

pub(super) enum Column<'a> {
    Dense(Vec<E>),
    Base(&'a [F]),
    Generated(&'a dyn Fn(usize) -> E),
    Packed(
        &'a super::layout::Packed,
        Option<usize>,
        super::WitnessView<'a>,
    ),
    Prefix {
        live: usize,
        value: E,
        tail: E,
    },
    Digits(&'a [Option<usize>], &'a super::selector::Digits),
    Constant(E),
}

impl Column<'_> {
    fn at(&self, i: usize) -> E {
        match self {
            Self::Dense(values) => values[i],
            Self::Base(values) => ext(values[i]),
            Self::Generated(value) => value(i),
            Self::Packed(layout, group, witness) => layout.value_at(i).map_or(E::zero(), |value| {
                ext(group.map_or_else(
                    || super::scalar(value),
                    |group| witness.get(group, value as usize),
                ))
            }),
            Self::Prefix { live, value, tail } => {
                if i < *live {
                    *value
                } else if i == *live {
                    *tail
                } else {
                    E::zero()
                }
            }
            Self::Constant(value) => *value,
            Self::Digits(indices, values) => {
                indices[i].map_or(E::zero(), |i| ext(F::from_u64(u64::from(values.get(i)))))
            }
        }
    }

    fn bind(&mut self, r: E, width: usize) {
        match self {
            Self::Constant(_) => {}
            Self::Prefix { live, value, tail } => {
                *tail = if *live & 1 == 0 {
                    *tail * (E::one() - r)
                } else {
                    *value + (*tail - *value) * r
                };
                *live /= 2;
            }
            Self::Base(values) => {
                *self = Self::Dense(
                    values
                        .chunks_exact(2)
                        .map(|pair| {
                            let lo = ext(pair[0]);
                            lo + (ext(pair[1]) - lo) * r
                        })
                        .collect(),
                );
            }
            Self::Digits(..) | Self::Generated(_) | Self::Packed(..) => {
                *self = Self::Dense(
                    (0..width / 2)
                        .map(|i| {
                            let lo = self.at(2 * i);
                            lo + (self.at(2 * i + 1) - lo) * r
                        })
                        .collect(),
                );
            }
            Self::Dense(values) => {
                for i in 0..values.len() / 2 {
                    let lo = values[2 * i];
                    values[i] = lo + (values[2 * i + 1] - lo) * r;
                }
                values.truncate(values.len() / 2);
            }
        }
    }
}

// Terms carry a public multiplier and indices of their two multilinears.
// Factoring the equality out of the gate keeps its leading coefficient
// separate from the gate's quadratic leading coefficient.
pub(super) fn prove(
    channel: &mut impl ProofChannel,
    stage: u32,
    mut columns: Vec<Column<'_>>,
    terms: &[(E, usize, usize)],
    mut equality_point: &[E],
    mut unweighted_rounds: usize,
    mut claim: E,
) -> Result<(Vec<E>, Vec<E>)> {
    let mut width = 1_usize << (equality_point.len() + unweighted_rounds);
    let mut equality_scale = E::one();
    let mut point = Vec::with_capacity(width.ilog2() as usize);
    while width > 1 {
        let weighted = unweighted_rounds == 0 && !equality_point.is_empty();
        let rest = if weighted {
            &equality_point[1..]
        } else {
            equality_point
        };
        let (low, high) = rest.split_at(rest.len().div_ceil(2));
        let inner = equality(low);
        let outer = equality(high);
        let retained_units = if weighted {
            1
        } else {
            width / 2 / (inner.len() * outer.len())
        };
        let l1 = if weighted {
            equality_scale * equality_point[0]
        } else {
            E::one()
        };
        let l0 = if weighted {
            equality_scale - l1
        } else {
            E::one()
        };
        let slope = l1 - l0;
        let inverse = l1.inverse();
        let mut q0 = Acc::zero();
        let mut leading = Acc::zero();
        let mut at_one = Acc::zero();
        for (hi, &high_weight) in outer.iter().enumerate() {
            let mut outer_q0 = Acc::zero();
            let mut outer_leading = Acc::zero();
            let mut outer_one = Acc::zero();
            for (lo, &low_weight) in inner.iter().enumerate() {
                let mut pair_q0 = Acc::zero();
                let mut pair_leading = Acc::zero();
                let mut pair_one = Acc::zero();
                let start = (hi * inner.len() + lo) * retained_units;
                for row in start..start + retained_units {
                    for &(coefficient, a, b) in terms {
                        let a0 = columns[a].at(2 * row);
                        let a1 = columns[a].at(2 * row + 1);
                        let b0 = columns[b].at(2 * row);
                        let b1 = columns[b].at(2 * row + 1);
                        pair_q0 += (coefficient * a0).mul_unreduced(b0);
                        pair_leading += (coefficient * (a1 - a0)).mul_unreduced(b1 - b0);
                        if inverse.is_none() {
                            pair_one += (coefficient * a1).mul_unreduced(b1);
                        }
                    }
                }
                outer_q0 += low_weight.mul_unreduced(E::reduce_product(pair_q0));
                outer_leading += low_weight.mul_unreduced(E::reduce_product(pair_leading));
                if inverse.is_none() {
                    outer_one += low_weight.mul_unreduced(E::reduce_product(pair_one));
                }
            }
            q0 += high_weight.mul_unreduced(E::reduce_product(outer_q0));
            leading += high_weight.mul_unreduced(E::reduce_product(outer_leading));
            if inverse.is_none() {
                at_one += high_weight.mul_unreduced(E::reduce_product(outer_one));
            }
        }
        let q0 = E::reduce_product(q0);
        let twice_leading = E::reduce_product(leading) * (E::one() + E::one());
        let q1 = inverse.map_or_else(|| E::reduce_product(at_one), |inv| (claim - l0 * q0) * inv);
        let q2 = q1 + q1 - q0 + twice_leading;
        let q3 = q2 + q1 - q0 + twice_leading + twice_leading;
        let mut coefficients = [l0 * q0, (l1 + slope) * q2, (l1 + slope + slope) * q3];
        let degree = if weighted { 3 } else { 2 };
        let r = round(
            channel,
            stage,
            point.len(),
            &mut coefficients[..degree],
            &mut claim,
        )?;
        if weighted {
            let u = equality_point[0];
            equality_scale *= u * r + (E::one() - u) * (E::one() - r);
            equality_point = rest;
        } else {
            unweighted_rounds = unweighted_rounds.saturating_sub(1);
        }
        for column in &mut columns {
            column.bind(r, width);
        }
        width /= 2;
        point.push(r);
    }
    let mut terminal: Vec<_> = columns.iter().map(|column| column.at(0)).collect();
    exchange_extension_group::<F, E, _>(channel, site(stage, point.len() + 1), &mut terminal)?;
    Ok((point, terminal))
}

pub(super) type CubicTerm = (E, usize, usize, Option<usize>);

pub(super) fn prove_cubic(
    channel: &mut impl ProofChannel,
    stage: u32,
    mut columns: Vec<Column<'_>>,
    terms: &[CubicTerm],
    anchor: &[E],
    unweighted: usize,
) -> Result<(Vec<E>, Vec<E>)> {
    let rounds = unweighted + anchor.len();
    let mut point = Vec::with_capacity(rounds);
    let mut claim = E::zero();
    let mut prefix = E::one();
    for index in 0..rounds {
        let width = 1usize << (rounds - index);
        let weighted = index >= unweighted;
        let remaining = anchor.len().min(rounds - index - 1);
        let rest = equality(&anchor[anchor.len() - remaining..]);
        let retained = unweighted.saturating_sub(index + 1);
        let at = [
            E::zero(),
            ext(F::from_u64(2)),
            ext(F::from_u64(3)),
            ext(F::from_u64(4)),
        ];
        let degree = 3 + usize::from(weighted);
        let mut samples = [E::zero(); 4];
        for row in 0..width / 2 {
            for &(c, a, b, d) in terms {
                let linear = |column: usize, z: E| {
                    let lo = columns[column].at(2 * row);
                    lo + (columns[column].at(2 * row + 1) - lo) * z
                };
                for j in 0..degree {
                    let z = at[j];
                    samples[j] += c
                        * linear(a, z)
                        * linear(b, z)
                        * d.map_or(E::one(), |i| linear(i, z))
                        * rest[row >> retained];
                }
            }
        }
        if weighted {
            let a = anchor[index - unweighted];
            for j in 0..degree {
                samples[j] *= prefix * ((E::one() - a) + (a + a - E::one()) * at[j]);
            }
        }
        let r = round(channel, stage, index, &mut samples[..degree], &mut claim)?;
        if weighted {
            let a = anchor[index - unweighted];
            prefix *= (E::one() - a) + (a + a - E::one()) * r;
        }
        for column in &mut columns {
            column.bind(r, width);
        }
        point.push(r);
    }
    let mut terminal = columns
        .iter()
        .map(|column| column.at(0))
        .collect::<Vec<_>>();
    exchange_extension_group::<F, E, _>(channel, site(stage, point.len() + 1), &mut terminal)?;
    Ok((point, terminal))
}
