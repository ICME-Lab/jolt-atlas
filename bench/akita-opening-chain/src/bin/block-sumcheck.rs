//! CPU arithmetic sumcheck and Shout reductions for a full Qwen3 block fixture.

use akita_config::proof_optimized::fp64::{ExtensionField as E, Field as F};
use akita_transcript::{
    exchange_extension_group, ext_challenge, ext_challenges, field_digest, new_prover_channel,
    new_verifier_channel, public_bytes, ProofChannel, ProtocolSiteId,
};
use jolt_field::{Field, Fold, One, Ring, Unreduced, Zero};
use rayon::prelude::*;
use std::{
    error::Error,
    fs::File,
    io::{BufReader, Read, Seek},
};

#[path = "block-sumcheck/attention.rs"]
mod attention;
#[path = "block-sumcheck/selector.rs"]
mod selector;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const ARITH_DOMAIN: &[u8] = b"atlas/qwen3/block-arithmetic/fp64-ext2/v1";
const SHOUT_DOMAIN: &[u8] = b"atlas/qwen3/block-shout/fp64-ext2/v1";
const P: u64 = u64::MAX - 58;

fn lift(x: i64) -> E {
    let v = F::from_u64(x.unsigned_abs());
    E::new(if x < 0 { -v } else { v }, F::zero())
}

fn digest(column: &[E]) -> [u8; 32] {
    field_digest(
        &column
            .iter()
            .flat_map(|value| [value.c0(), value.c1()])
            .collect::<Vec<_>>(),
    )
}

fn site(stage: u32, round: usize) -> ProtocolSiteId {
    ProtocolSiteId {
        stage,
        round: round as u32,
        ..Default::default()
    }
}

fn eq_at(left: &[E], right: &[E]) -> E {
    left.iter().zip(right).fold(E::one(), |acc, (&a, &b)| {
        acc * ((E::one() - a) * (E::one() - b) + a * b)
    })
}

fn weights(point: &[E]) -> Vec<E> {
    let mut w = vec![E::one()];
    for &r in point {
        let count = w.len();
        w.extend((0..count).map(|_| E::zero()));
        for i in 0..count {
            w[i + count] = w[i] * r;
            w[i] = w[i] - w[i + count];
        }
    }
    w
}

fn evaluate(column: &[E], weights: &[E]) -> E {
    E::reduce_product(
        column
            .iter()
            .zip(weights)
            .fold(Acc::zero(), |acc, (&a, &b)| acc + a.mul_unreduced(b)),
    )
}

fn cubic_at([v0, v1, v2, v3]: [E; 4], x: E) -> E {
    let inv2 = E::new(F::from_u64(P.div_ceil(2)), F::zero());
    let inv6 = E::new(F::from_u64(P.div_ceil(6)), F::zero());
    let second = v2 - (v1 + v1) + v0;
    let third = (v3 - v2) - (v2 - v1) - second;
    v0 + x * (v1 - v0) + x * (x - E::one()) * (inv2 * second + (x - lift(2)) * inv6 * third)
}

fn prove_round(
    channel: &mut akita_transcript::ProverChannel,
    round: usize,
    claim: &mut E,
    values: [E; 4],
) -> Result<E> {
    if values[0] + values[1] != *claim {
        return Err("sumcheck claim does not match its two endpoints".into());
    }
    let tag = site(2, round);
    let mut compressed = [values[0], values[2], values[3]];
    exchange_extension_group::<F, E, _>(channel, tag, &mut compressed)?;
    let r = ext_challenge(channel, tag)?;
    *claim = cubic_at(values, r);
    Ok(r)
}

fn verify_sumcheck(
    rounds: usize,
    channel: &mut akita_transcript::VerifierChannel<'_>,
    mut claim: E,
) -> Result<(Vec<E>, E)> {
    let mut point = Vec::with_capacity(rounds);
    for round in 0..rounds {
        let tag = site(2, round);
        let mut compressed = [E::zero(); 3];
        exchange_extension_group::<F, E, _>(channel, tag, &mut compressed)?;
        let [v0, v2, v3] = compressed;
        let r = ext_challenge(channel, tag)?;
        claim = cubic_at([v0, claim - v0, v2, v3], r);
        point.push(r);
    }
    Ok((point, claim))
}

fn fold_column(values: &mut Vec<E>, context: &<E as Fold>::Ctx) {
    for i in 0..values.len() / 2 {
        values[i] = E::fold_one(context, values[2 * i], values[2 * i + 1]);
    }
    values.truncate(values.len() / 2);
}

type Acc = <E as Unreduced>::Product;

/// The Atlas split-eq layout specialized to Akita's fp64 Ext2 and LSB-first
/// tables. Inner and outer tables exclude the current coordinate.
struct SplitEquality<'a> {
    point: &'a [E],
    inner: Vec<Vec<E>>,
    outer: Vec<Vec<E>>,
    scale: E,
}

impl<'a> SplitEquality<'a> {
    fn new(point: &'a [E], scale: E) -> Self {
        let (inner, outer) = point.split_at(point.len().div_ceil(2));
        let suffixes = |half: &[E]| {
            (0..=half.len())
                .map(|len| weights(&half[half.len() - len..]))
                .collect()
        };
        Self {
            point,
            inner: suffixes(inner),
            outer: suffixes(outer),
            scale,
        }
    }

    fn tables(&self) -> (&[E], &[E]) {
        let tail = self.point.len() - 1;
        let outer = tail.min(self.outer.len() - 1);
        (&self.inner[tail - outer], &self.outer[outer])
    }

    fn weight(&self, i: usize) -> E {
        let (inner, outer) = self.tables();
        outer[i >> inner.len().ilog2()] * inner[i & (inner.len() - 1)]
    }

    fn bind(&mut self, r: E) {
        let at_one = self.scale * self.point[0];
        self.scale = self.scale - at_one + (at_one + at_one - self.scale) * r;
        self.point = &self.point[1..];
    }

    fn round(&self, q0: E, q2_coefficient: E, claim: E, q_at_one: impl FnOnce() -> E) -> [E; 4] {
        let l1 = self.scale * self.point[0];
        let l0 = self.scale - l1;
        let g0 = l0 * q0;
        if self.scale.is_zero() {
            return [E::zero(); 4];
        }
        let q1 = l1
            .inverse()
            .map_or_else(q_at_one, |inverse| (claim - g0) * inverse);
        let g1 = l1 * q1;
        let step = l1 - l0;
        let twice_leading = q2_coefficient + q2_coefficient;
        let q_at_two = q1 + q1 - q0 + twice_leading;
        let q_at_three = q_at_two + q1 - q0 + twice_leading + twice_leading;
        [
            g0,
            g1,
            (l1 + step) * q_at_two,
            (l1 + step + step) * q_at_three,
        ]
    }

    fn sum<const N: usize>(&self, row: impl Fn(usize) -> [E; N] + Sync) -> [E; N] {
        let (inner, outer) = self.tables();
        let group = |out: usize, &e_out: &E| {
            let mut sum = [Acc::zero(); N];
            for (row_in, &e_in) in inner.iter().enumerate() {
                let values = row(out * inner.len() + row_in);
                for (part, value) in sum.iter_mut().zip(values) {
                    *part += e_in.mul_unreduced(value);
                }
            }
            sum.map(|value| e_out.mul_unreduced(E::reduce_product(value)))
        };
        let merge = |mut left: [Acc; N], right: [Acc; N]| {
            for (part, value) in left.iter_mut().zip(right) {
                *part += value;
            }
            left
        };
        let sum = if inner.len() * outer.len() >= 1 << 11 {
            outer
                .par_iter()
                .enumerate()
                .map(|(i, e)| group(i, e))
                .reduce(|| [Acc::zero(); N], merge)
        } else {
            outer
                .iter()
                .enumerate()
                .map(|(i, e)| group(i, e))
                .fold([Acc::zero(); N], merge)
        };
        sum.map(E::reduce_product)
    }
}

fn gruen_rounds(
    columns: &mut [Vec<E>],
    gate: impl Fn(usize, &[Vec<E>], bool) -> E + Sync,
    mut equality: SplitEquality<'_>,
    channel: &mut akita_transcript::ProverChannel,
    start: usize,
    claim: &mut E,
) -> Result<()> {
    let rounds = columns[0].len().ilog2() as usize;
    for round in start..start + rounds {
        let [q0, q2] = equality.sum(|i| [gate(2 * i, columns, false), gate(2 * i, columns, true)]);
        // The closure is needed only when the current equality coefficient at one vanishes.
        // Its odd rows are q(1); ordinary rounds recover that endpoint from the previous claim.
        let values = equality.round(q0, q2, *claim, || {
            equality.sum(|i| [gate(2 * i + 1, columns, false)])[0]
        });
        let r = prove_round(channel, round, claim, values)?;
        let context = E::precompute(r);
        if columns[0].len() >= 1 << 11 {
            columns
                .par_iter_mut()
                .for_each(|column| fold_column(column, &context));
        } else {
            for column in columns.iter_mut() {
                fold_column(column, &context);
            }
        }
        equality.bind(r);
    }
    Ok(())
}

struct Handoff {
    next: String,
    point: Vec<E>,
    value: E,
}

fn downstream(name: &str) -> Option<String> {
    if name == "attention.rounded_division.divide" {
        return Some("attention.weighted_sum_chain".to_owned());
    }
    let base = name.strip_suffix(".shift")?;
    matches!(
        base,
        "self_attn.q_proj"
            | "self_attn.k_proj"
            | "self_attn.v_proj"
            | "self_attn.o_proj"
            | "mlp.gate_proj"
            | "mlp.up_proj"
            | "mlp.down_proj"
            | "mlp.gated"
            | "rope.q"
            | "rope.k"
            | "input_layernorm.gain"
            | "post_attention_layernorm.gain"
            | "self_attn.q_norm.gain"
            | "self_attn.k_norm.gain"
    )
    .then(|| format!("{base}.source_chain"))
}

struct Arithmetic {
    name: String,
    reduction: usize,
    coefficients: Vec<E>,
    columns: Vec<Vec<E>>,
}

struct ArithmeticStatement<'a> {
    name: &'a str,
    rows: usize,
    reduction: usize,
    coefficients: &'a [E],
}

impl ArithmeticStatement<'_> {
    fn bind<S: ProofChannel>(
        &self,
        channel: &mut S,
        bindings: &[[u8; 32]],
        incoming: Option<&Handoff>,
    ) -> Result<Vec<E>> {
        let mut descriptor = (self.name.len() as u64).to_le_bytes().to_vec();
        descriptor.extend_from_slice(self.name.as_bytes());
        descriptor.extend_from_slice(&(self.rows as u64).to_le_bytes());
        descriptor.extend_from_slice(&(self.reduction as u64).to_le_bytes());
        descriptor.extend_from_slice(&digest(self.coefficients));
        for binding in bindings {
            descriptor.extend_from_slice(binding);
        }
        public_bytes(channel, site(0, 0), &descriptor)?;
        let vars = (self.rows / self.reduction).ilog2() as usize;
        if let Some(incoming) = incoming {
            if incoming.point.len() != vars {
                return Err("wrong point for sumcheck handoff".into());
            }
            let mut bound = incoming.point.clone();
            bound.push(incoming.value);
            public_bytes(channel, site(0, 1), &digest(&bound))?;
            Ok(incoming.point.clone())
        } else {
            Ok(ext_challenges(channel, site(1, 0), vars)?)
        }
    }

    fn gate(&self, row: &[E]) -> E {
        self.coefficients
            .iter()
            .enumerate()
            .fold(E::zero(), |sum, (i, &c)| {
                sum + c * row[2 * i] * row[2 * i + 1]
            })
    }

    fn verify(
        &self,
        bindings: &[[u8; 32]],
        proof: &[u8],
        incoming: Option<&Handoff>,
    ) -> Result<(Vec<E>, Vec<E>)> {
        let mut verifier = new_verifier_channel(ARITH_DOMAIN, proof);
        let eq_point = self.bind(&mut verifier, bindings, incoming)?;
        let (point, claim) = verify_sumcheck(
            self.rows.ilog2() as usize,
            &mut verifier,
            incoming.map_or(E::zero(), |claim| claim.value),
        )?;
        let mut received = vec![E::zero(); self.coefficients.len() * 2];
        exchange_extension_group::<F, E, _>(&mut verifier, site(3, 0), &mut received)?;
        if claim
            != eq_at(&point[self.reduction.ilog2() as usize..], &eq_point) * self.gate(&received)
        {
            return Err("arithmetic sumcheck terminal identity".into());
        }
        verifier.check_eof()?;
        Ok((point, received))
    }
}

impl Arithmetic {
    // This driver checks the relation proof and then authenticates the terminal claims using
    // the input fixture as a test oracle. A standalone prover supplies these claims to the PCS.
    fn check(&self, links: &mut attention::Links, handoff: &mut Option<Handoff>) -> Result<usize> {
        let incoming = if self.name.ends_with(".source_chain")
            || self.name == "attention.weighted_sum_chain"
        {
            let previous = handoff.take().ok_or("missing sumcheck handoff")?;
            if previous.next != self.name {
                return Err("sumcheck handoff names a different relation".into());
            }
            Some(previous)
        } else {
            None
        };
        let next = downstream(&self.name);
        let statement = ArithmeticStatement {
            name: &self.name,
            rows: self.columns[0].len(),
            reduction: self.reduction,
            coefficients: &self.coefficients,
        };
        let bindings: Vec<_> = self
            .columns
            .iter()
            .enumerate()
            .map(|(i, column)| {
                if i == 0 && next.is_some() {
                    links.binding
                } else {
                    links.bind(&self.name, i).unwrap_or_else(|| digest(column))
                }
            })
            .collect();
        let mut prover = new_prover_channel(ARITH_DOMAIN);
        let eq_point = statement.bind(&mut prover, &bindings, incoming.as_ref())?;
        let half = E::new(F::from_u64(P.div_ceil(2)), F::zero());
        let mut weighted_point = vec![half; self.reduction.ilog2() as usize];
        weighted_point.extend_from_slice(&eq_point);
        let equality = SplitEquality::new(&weighted_point, lift(self.reduction as i64));
        let mut source = self.columns.clone();
        gruen_rounds(
            &mut source,
            |i, columns, leading| {
                let at = |j: usize| {
                    if leading {
                        columns[j][i + 1] - columns[j][i]
                    } else {
                        columns[j][i]
                    }
                };
                let mut sum = Acc::zero();
                for (j, &coefficient) in statement.coefficients.iter().enumerate() {
                    sum += (coefficient * at(2 * j)).mul_unreduced(at(2 * j + 1));
                }
                E::reduce_product(sum)
            },
            equality,
            &mut prover,
            0,
            &mut incoming.as_ref().map_or(E::zero(), |claim| claim.value),
        )?;
        let mut final_values: Vec<_> = source[..self.columns.len()].iter().map(|v| v[0]).collect();
        exchange_extension_group::<F, E, _>(&mut prover, site(3, 0), &mut final_values)?;
        drop(source);
        let proof = prover.narg_string();
        let (point, received) = statement.verify(&bindings, proof, incoming.as_ref())?;
        let eq = weights(&point);
        for (i, (&value, column)) in received.iter().zip(&self.columns).enumerate() {
            if let Some(next) = next.as_ref().filter(|_| i == 0) {
                if handoff
                    .replace(Handoff {
                        next: next.clone(),
                        point: point.clone(),
                        value,
                    })
                    .is_some()
                {
                    return Err("duplicate arithmetic handoff".into());
                }
            } else if let Some(public) = links.public_value(&self.name, i, &point) {
                if value != public {
                    return Err("RoPE coefficient differs from the public table".into());
                }
            } else if !links.accept(&self.name, i, &point, value)? && value != evaluate(column, &eq)
            {
                return Err("arithmetic opening claim differs from test oracle".into());
            }
        }
        Ok(proof.len())
    }
}

struct Shout {
    name: String,
    addresses: Vec<usize>,
    table: Vec<E>,
}

struct LookupChallenges {
    cell: Vec<E>,
    address: Vec<E>,
    mix: Vec<E>,
}

struct ShoutStatement<'a> {
    name: &'a str,
    rows: usize,
    table: &'a [E],
}

struct ShoutOpenings {
    point: Vec<E>,
    address_vars: usize,
    values: [E; 3],
}

fn shout_gate(ra: E, eq: E, target: E, v: [E; 3], mix: E) -> E {
    eq * (ra * v[0] - v[2] * target + mix * v[1] * ra * (ra - E::one()))
}

impl ShoutStatement<'_> {
    fn bind<S: ProofChannel>(
        &self,
        channel: &mut S,
        bindings: &[[u8; 32]; 3],
    ) -> Result<LookupChallenges> {
        let mut descriptor = (self.name.len() as u64).to_le_bytes().to_vec();
        descriptor.extend_from_slice(self.name.as_bytes());
        descriptor.extend_from_slice(&(self.rows as u64).to_le_bytes());
        descriptor.extend_from_slice(&(self.table.len() as u64).to_le_bytes());
        descriptor.extend_from_slice(&digest(self.table));
        for binding in bindings {
            descriptor.extend_from_slice(binding);
        }
        public_bytes(channel, site(0, 0), &descriptor)?;
        Ok(LookupChallenges {
            cell: ext_challenges(
                channel,
                site(1, 0),
                self.rows.next_power_of_two().ilog2() as usize,
            )?,
            address: ext_challenges(
                channel,
                site(1, 1),
                self.table.len().next_power_of_two().ilog2() as usize,
            )?,
            mix: ext_challenges(channel, site(1, 2), 4)?,
        })
    }

    // The read and address-recovery relations share the selector with its booleanity,
    // row normalization, and valid-index checks.
    fn table_profile(&self, c: &LookupChallenges) -> Vec<E> {
        (0..self.table.len().next_power_of_two())
            .map(|i| {
                self.table.get(i).copied().unwrap_or(E::zero())
                    + c.mix[0] * lift(i as i64)
                    + c.mix[1]
                    + c.mix[2] * lift(i64::from(i >= self.table.len()))
            })
            .collect()
    }

    fn verify(&self, bindings: &[[u8; 32]; 3], proof: &[u8]) -> Result<ShoutOpenings> {
        let mut verifier = new_verifier_channel(SHOUT_DOMAIN, proof);
        let c = self.bind(&mut verifier, bindings)?;
        let (point, claim) =
            verify_sumcheck(c.cell.len() + c.address.len(), &mut verifier, E::zero())?;
        let (address, cell) = point.split_at(c.address.len());
        let chi_addr = weights(address);
        let evaluated = [
            evaluate(&self.table_profile(&c), &chi_addr),
            eq_at(address, &c.address),
            chi_addr[0],
        ];
        let mut values = [E::zero(); 3];
        exchange_extension_group::<F, E, _>(&mut verifier, site(3, 0), &mut values)?;
        let [ra, addr, out] = values;
        if claim
            != shout_gate(
                ra,
                eq_at(cell, &c.cell),
                out + c.mix[0] * addr + c.mix[1],
                evaluated,
                c.mix[3],
            )
        {
            return Err("Shout terminal identity".into());
        }
        verifier.check_eof()?;
        Ok(ShoutOpenings {
            point,
            address_vars: c.address.len(),
            values,
        })
    }
}

impl Shout {
    fn check(&self, links: &mut attention::Links) -> Result<usize> {
        let statement = ShoutStatement {
            name: &self.name,
            rows: self.addresses.len(),
            table: &self.table,
        };
        let mut indices = self.addresses.clone();
        indices.resize(indices.len().next_power_of_two(), 0);
        let address_values: Vec<_> = indices.iter().map(|&i| lift(i as i64)).collect();
        let outputs: Vec<_> = indices.iter().map(|&i| self.table[i]).collect();
        let bindings = [links.binding; 3];
        let mut prover = new_prover_channel(SHOUT_DOMAIN);
        let c = statement.bind(&mut prover, &bindings)?;
        let eq_x = weights(&c.cell);
        let target: Vec<_> = outputs
            .iter()
            .zip(&address_values)
            .map(|(&out, &addr)| out + c.mix[0] * addr + c.mix[1])
            .collect();
        let mut table = statement.table_profile(&c);
        let target_sum = evaluate(&target, &eq_x);
        let mut zero = E::one();
        let mut address_eq = SplitEquality::new(&c.address, E::one());
        let indices_for_opening = indices.clone();
        let mut amplitudes = vec![E::one(); indices.len()];
        let mut claim = E::zero();
        for round in 0..c.address.len() {
            let mut read = [Acc::zero(); 3];
            let mut boolean = [Acc::zero(); 2];
            for (i, (&index, &amp)) in indices.iter().zip(&amplitudes).enumerate() {
                let lo = index & !1;
                let a0 = if index & 1 == 0 { amp } else { E::zero() };
                let delta = amp - a0 - a0;
                let step = table[lo + 1] - table[lo];
                let x = eq_x[i];
                let weight = x * address_eq.weight(lo >> 1);
                read[0] += (x * a0).mul_unreduced(table[lo]);
                read[1] += x.mul_unreduced(a0 * step + delta * table[lo]);
                read[2] += (x * delta).mul_unreduced(step);
                boolean[0] += (weight * a0).mul_unreduced(a0 - E::one());
                boolean[1] += (weight * delta).mul_unreduced(delta);
            }
            let [r0, r1, r2] = read.map(E::reduce_product);
            let read_at = |t: E| r0 + t * (r1 + t * r2) - (E::one() - t) * zero * target_sum;
            let [b0, b2] = boolean.map(|part| c.mix[3] * E::reduce_product(part));
            let mut values = address_eq.round(
                b0,
                b2,
                claim - read_at(E::zero()) - read_at(E::one()),
                || {
                    let mut sum = Acc::zero();
                    for (i, (&index, &amp)) in indices.iter().zip(&amplitudes).enumerate() {
                        if index & 1 != 0 {
                            let weight = eq_x[i] * address_eq.weight(index >> 1);
                            sum += (weight * amp).mul_unreduced(amp - E::one());
                        }
                    }
                    c.mix[3] * E::reduce_product(sum)
                },
            );
            for (t, value) in values.iter_mut().enumerate() {
                *value += read_at(lift(t as i64));
            }
            let r = prove_round(&mut prover, round, &mut claim, values)?;
            for (amp, index) in amplitudes.iter_mut().zip(&mut indices) {
                *amp *= if *index & 1 == 0 { E::one() - r } else { r };
                *index >>= 1;
            }
            address_eq.bind(r);
            let context = E::precompute(r);
            fold_column(&mut table, &context);
            zero *= E::one() - r;
        }
        let mut columns = [amplitudes, target, address_values.clone(), outputs.clone()];
        let folded = [table[0], address_eq.scale, zero];
        gruen_rounds(
            &mut columns,
            |i, cols, leading| {
                if leading {
                    let delta = cols[0][i + 1] - cols[0][i];
                    c.mix[3] * folded[1] * delta * delta
                } else {
                    shout_gate(cols[0][i], E::one(), cols[1][i], folded, c.mix[3])
                }
            },
            SplitEquality::new(&c.cell, E::one()),
            &mut prover,
            c.address.len(),
            &mut claim,
        )?;
        let mut claims = [columns[0][0], columns[2][0], columns[3][0]];
        exchange_extension_group::<F, E, _>(&mut prover, site(3, 0), &mut claims)?;

        let proof = prover.narg_string();
        let claims = statement.verify(&bindings, proof)?;
        let [ra, addr, out] = claims.values;
        let (address, cell) = claims.point.split_at(claims.address_vars);
        if !links.accept(&self.name, 0, cell, addr)? || !links.accept(&self.name, 1, cell, out)? {
            return Err("missing Shout address or output commitment".into());
        }
        let selector_bytes =
            selector::prove(&self.name, &indices_for_opening, address, cell, ra, links)?;
        Ok(proof.len() + selector_bytes)
    }
}

fn read_word(reader: &mut impl Read) -> Result<u64> {
    let mut bytes = [0; 8];
    reader.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn read_values(reader: &mut impl Read, len: usize) -> Result<Vec<u64>> {
    let mut bytes = vec![0; len.checked_mul(8).ok_or("fixture size overflow")?];
    reader.read_exact(&mut bytes)?;
    Ok(bytes
        .chunks_exact(8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
        .collect())
}

fn read_column(reader: &mut impl Read, len: usize) -> Result<Vec<E>> {
    Ok(read_values(reader, len)?
        .into_iter()
        .map(|word| lift(word as i64))
        .collect())
}

fn main() -> Result<()> {
    let mut paths = std::env::args_os().skip(1);
    let path = std::path::PathBuf::from(paths.next().ok_or("supply a Qwen block witness fixture")?);
    let public_path = paths
        .next()
        .ok_or("supply the separate verifier-owned public statement")?;
    if paths.next().is_some() {
        return Err("expected WITNESS_FIXTURE PUBLIC_STATEMENT".into());
    }
    let mut reader = BufReader::new(File::open(&path)?);
    let mut public = BufReader::new(File::open(public_path)?);
    let mut header = [0; 8];
    reader.read_exact(&mut header)?;
    if &header != b"QWENBLK4" {
        return Err("invalid linked block fixture".into());
    }
    public.read_exact(&mut header)?;
    if &header != b"QWENPUB2" {
        return Err("invalid public block statement".into());
    }
    let layout = attention::Layout::read(&mut public)?;
    if attention::Layout::read(&mut reader)? != layout {
        return Err("fixture layout differs from the public statement".into());
    }
    let trig_size = layout.tokens * (layout.width / 2);
    let rotary = [
        read_column(&mut public, trig_size)?,
        read_column(&mut public, trig_size)?,
    ];
    let mut qa = BufReader::new(File::open(path.with_extension("qa"))?);
    let mut source = read_values(&mut qa, layout.size())?
        .into_iter()
        .map(|v| lift(v as i64).c0())
        .collect::<Vec<_>>();
    if qa.read(&mut [0])? != 0 {
        return Err("extra shared attention witness data".into());
    }
    let reader_pos = reader.stream_position()?;
    let public_pos = public.stream_position()?;
    let trace = read_auxiliary_trace(layout, &mut reader, &mut public, &mut source)?;
    reader.seek(std::io::SeekFrom::Start(reader_pos))?;
    public.seek(std::io::SeekFrom::Start(public_pos))?;
    attention::prove(layout, source, rotary, trace, |links| {
        check_block(&mut reader, &mut public, links)
    })
}

fn read_relation(reader: &mut impl Read) -> Result<(u8, String, usize, usize)> {
    let mut kind = [0];
    reader.read_exact(&mut kind)?;
    if kind[0] == 0 {
        return Ok((
            0,
            String::new(),
            usize::try_from(read_word(reader)?)?,
            usize::try_from(read_word(reader)?)?,
        ));
    }
    let mut name = vec![0; usize::try_from(read_word(reader)?)?];
    reader.read_exact(&mut name)?;
    Ok((
        kind[0],
        String::from_utf8(name)?,
        usize::try_from(read_word(reader)?)?,
        usize::try_from(read_word(reader)?)?,
    ))
}

fn read_lookup_shape(
    witness: &mut impl Read,
    public: &mut impl Read,
    len: usize,
) -> Result<[usize; 4]> {
    let mut shape = [0; 4];
    let mut size = 1_usize;
    for axis in &mut shape {
        *axis = usize::try_from(read_word(public)?)?;
        if *axis == 0 || read_word(witness)? != *axis as u64 {
            return Err("lookup shape differs from the public statement".into());
        }
        size = size.checked_mul(*axis).ok_or("lookup shape overflow")?;
    }
    if size != len {
        return Err("lookup shape does not match cell count".into());
    }
    Ok(shape)
}

// Derive committed trace offsets from the public inventory before drawing challenges.
fn read_auxiliary_trace(
    layout: attention::Layout,
    witness: &mut (impl Read + Seek),
    public: &mut (impl Read + Seek),
    source: &mut Vec<F>,
) -> Result<attention::AuxiliaryTrace> {
    let mut trace = attention::AuxiliaryTrace::default();
    loop {
        let (kind, name, len, aux) = read_relation(public)?;
        let (witness_kind, witness_name, witness_len, witness_aux) = read_relation(witness)?;
        if (kind, &name, len, aux) != (witness_kind, &witness_name, witness_len, witness_aux) {
            return Err(format!("unexpected relation in witness: expected {name}").into());
        }
        match kind {
            0 => return Ok(trace),
            1 => {
                let terms = read_word(public)?;
                if read_word(witness)? != terms {
                    return Err("unexpected arithmetic term count".into());
                }
                let bytes =
                    i64::try_from(terms.checked_mul(8).ok_or("coefficient bytes overflow")?)?;
                public.seek_relative(bytes)?;
                witness.seek_relative(bytes)?;
                let mut column_count = terms.checked_mul(2).ok_or("column count overflow")?;
                if let Some(range) = name.strip_suffix(".reconstruct") {
                    if !layout.has_alias(&name, 0) {
                        if column_count == 0
                            || trace
                                .ranges
                                .insert(range.to_owned(), (source.len(), len))
                                .is_some()
                        {
                            return Err(format!("invalid range reconstruction: {name}").into());
                        }
                        source.extend(
                            read_values(witness, len)?
                                .into_iter()
                                .map(|v| lift(v as i64).c0()),
                        );
                        column_count -= 1;
                    }
                }
                let bytes = column_count
                    .checked_mul(len as u64)
                    .and_then(|n| n.checked_mul(8))
                    .ok_or("column bytes overflow")?;
                witness.seek_relative(i64::try_from(bytes)?)?;
            }
            2 if len > 0 && aux > 0 => {
                let shape = read_lookup_shape(witness, public, len)?;
                let table = read_column(public, aux)?;
                let indices = read_values(witness, len)?;
                if indices.iter().any(|&i| i >= aux as u64) {
                    return Err(format!("out of range address in {name}").into());
                }
                witness.seek_relative(i64::try_from(aux * 8)?)?;
                let rows = len.next_power_of_two();
                let bits = aux.next_power_of_two().ilog2() as usize;
                let offset = source.len();
                if trace
                    .lookups
                    .insert(
                        name.clone(),
                        attention::LookupTrace {
                            offset,
                            rows,
                            bits,
                            shape,
                        },
                    )
                    .is_some()
                {
                    return Err(format!("duplicate lookup {name}").into());
                }
                for column in 0..(bits + 2) {
                    for &index in indices.iter().chain(std::iter::repeat(&0)).take(rows) {
                        source.push(match column {
                            0 => F::from_u64(index),
                            1 => table[index as usize].c0(),
                            _ => F::from_u64((index >> (column - 2)) & 1),
                        });
                    }
                }
            }
            _ => return Err(format!("invalid relation {name}").into()),
        }
    }
}

fn check_block(
    reader: &mut impl Read,
    public: &mut impl Read,
    links: &mut attention::Links,
) -> Result<()> {
    let mut handoff = None;
    let mut passed_handoffs = 0;
    let (mut arithmetic, mut lookups, mut bytes) = (0, 0, 0);
    loop {
        let (kind, name, len, aux) = read_relation(public)?;
        if (kind, name.clone(), len, aux) != read_relation(reader)? {
            return Err(format!("unexpected relation in witness: expected {name}").into());
        }
        if kind == 0 {
            if len != arithmetic
                || aux != lookups
                || arithmetic == 0
                || lookups == 0
                || reader.read(&mut [0])? != 0
                || public.read(&mut [0])? != 0
            {
                return Err("invalid relation footer".into());
            }
            break;
        }
        let result = match kind {
            1 if len.is_power_of_two() && aux.is_power_of_two() && aux <= len => {
                let terms = usize::try_from(read_word(public)?)?;
                if terms == 0 || read_word(reader)? != terms as u64 {
                    return Err("unexpected arithmetic term count".into());
                }
                let coefficients = read_column(public, terms)?;
                if read_column(reader, terms)? != coefficients {
                    return Err("witness coefficients differ from the public statement".into());
                }
                let columns = (0..terms * 2)
                    .map(|_| read_column(reader, len))
                    .collect::<Result<_>>()?;
                let r = Arithmetic {
                    name: name.clone(),
                    reduction: aux,
                    coefficients,
                    columns,
                };
                arithmetic += 1;
                let result = r.check(links, &mut handoff);
                if (name.ends_with(".source_chain") || name == "attention.weighted_sum_chain")
                    && result.is_ok()
                {
                    passed_handoffs += 1;
                }
                result
            }
            2 if len != 0 && aux != 0 => {
                read_lookup_shape(reader, public, len)?;
                let raw = read_values(reader, len)?;
                let addresses = raw
                    .into_iter()
                    .map(usize::try_from)
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                if addresses.iter().any(|&i| i >= aux) {
                    return Err(format!("out of range address in {name}").into());
                }
                let table = read_column(public, aux)?;
                if read_column(reader, aux)? != table {
                    return Err("witness LUT differs from the public statement".into());
                }
                lookups += 1;
                Shout {
                    name: name.clone(),
                    addresses,
                    table,
                }
                .check(links)
            }
            _ => return Err(format!("invalid relation {name}").into()),
        };
        bytes += result.map_err(|error| format!("{name}: {error}"))?;
    }
    if handoff.is_some() || passed_handoffs != 15 {
        return Err("missing or unused attention sumcheck handoff".into());
    }
    println!("Verified {passed_handoffs} direct sumcheck handoffs, including attention division to weighted sum");
    println!("Full block reductions checked: arithmetic={arithmetic} shout={lookups}               transcript_bytes={bytes} arithmetic_terminal_oracle=unlinked_columns lookup_terminal_oracle=none");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_weights_match_full_lsb_first_table_after_each_bind() {
        let point: Vec<_> = (1..=7)
            .map(|i| E::new(F::from_u64(i), F::from_u64(i + 1)))
            .collect();
        let mut split = SplitEquality::new(&point, lift(3));
        for round in 0..point.len() {
            let tail = weights(&point[round + 1..]);
            let [weighted] = split.sum(|i| [lift((i * i + 1) as i64)]);
            let values: Vec<_> = (0..tail.len()).map(|i| lift((i * i + 1) as i64)).collect();
            assert_eq!(weighted, evaluate(&values, &tail));
            for (i, weight) in tail.iter().enumerate() {
                assert_eq!(split.weight(i), *weight);
            }
            split.bind(lift((round + 2) as i64));
        }
    }

    #[test]
    fn gruen_round_recovers_the_missing_endpoint_and_handles_zero_linear_factor() {
        let q = |t: E| lift(4) + lift(5) * t + lift(6) * t * t;
        for at in [lift(0), lift(1), lift(7)] {
            let point = [at];
            let eq = SplitEquality::new(&point, lift(3));
            let explicit = std::array::from_fn(|i| {
                let t = lift(i as i64);
                eq.scale * ((E::one() - at) * (E::one() - t) + at * t) * q(t)
            });
            assert_eq!(
                eq.round(q(E::zero()), lift(6), explicit[0] + explicit[1], || q(
                    E::one()
                )),
                explicit,
            );
        }
    }
}
