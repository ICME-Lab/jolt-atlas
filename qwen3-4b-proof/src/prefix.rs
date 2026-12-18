//! F5482–F5485 with the 4B two-alphabet expression.
use crate::{
    check,
    linear::Linear,
    model::*,
    wire::{eq, Wire},
    Result,
};
use qwen3_akita::E;

pub struct Prefix {
    pub state: E,
    pub rho: E,
    pub b: E,
    pub g: E,
    pub axis: Vec<E>,
    pub stage: Vec<E>,
    pub z: E,
    pub time: Vec<E>,
    pub channel: Vec<E>,
    pub level: Vec<E>,
    pub suffix: Vec<E>,
}
impl Prefix {
    pub fn read(io: &mut Wire, f: &mut Linear) -> Result<Self> {
        let seed = io.draw(20);
        let (z, b, g) = (seed[0], seed[1], seed[2]);
        let axis = eq(&seed[3..13]);
        let stage = eq(&seed[13..]);
        let total = io.field()?;
        let (point, v) = io.reduce(total, 29, 2)?;
        let (state, y) = (io.field()?, io.field()?);
        check(state * y == v, "implicit prefix product")?;
        let rho = io.coin();
        let time = eq(&point[9..19]);
        let level = eq(&point[22..]);
        let mut q = point[..9].to_vec();
        q.extend_from_slice(&point[19..22]);
        let mut channel = eq(&q);
        channel.truncate(H);
        let mut suffix = level[..ST].to_vec();
        for i in (0..ST - 1).rev() {
            suffix[i] = suffix[i] + suffix[i + 1]
        }
        f.goal += rho * y - total;
        Ok(Self {
            rho,
            b,
            g,
            axis,
            stage,
            state,
            z,
            time,
            channel,
            level,
            suffix,
        })
    }
}
