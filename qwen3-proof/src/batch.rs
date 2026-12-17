//! Sumcheck on a sum of products sharing a rectangular evaluation point.
use crate::{
    check,
    gkr::{add, fold, message},
    pcs::E,
    wire::Wire,
    Result,
};
use jolt_field::Zero;
use rayon::prelude::*;

pub fn total<const D: usize>(v: &[Vec<[E; D]>]) -> E {
    v.par_iter()
        .map(|b| {
            b.iter().fold(E::zero(), |s, p| {
                s + if D == 2 {
                    p[0] * p[1]
                } else {
                    p[0] * p[1] * p[2]
                }
            })
        })
        .reduce(E::zero, |a, b| a + b)
}
pub struct Last<const D: usize> {
    pub point: Vec<E>,
    pub values: Vec<[E; D]>,
}

pub fn reduce<const D: usize>(
    io: &mut Wire,
    cols: usize,
    bits: usize,
    mut goal: E,
    mut v: Vec<Vec<[E; D]>>,
) -> Result<Last<D>> {
    let mut point = Vec::with_capacity(bits);
    if io.author {
        check(
            v.len() == cols && v.iter().all(|a| a.len() == 1 << bits),
            "sumcheck layout",
        )?
    }
    for _ in 0..bits {
        let msg = v
            .par_iter()
            .map(|b| message(b))
            .reduce(|| [E::zero(); 3], add);
        let r = io.round(&mut goal, msg, D)?;
        v.par_iter_mut().for_each(|b| fold(b, r));
        point.push(r);
    }
    let mut values = vec![[E::zero(); D]; cols];
    if io.author {
        for (row, b) in values.iter_mut().zip(v) {
            *row = b[0]
        }
    }
    io.fields(values.as_flattened_mut())?;
    let end = values.iter().fold(E::zero(), |s, p| {
        s + if D == 2 {
            p[0] * p[1]
        } else {
            p[0] * p[1] * p[2]
        }
    });
    check(end == goal, "sumcheck terminal")?;
    Ok(Last { point, values })
}
