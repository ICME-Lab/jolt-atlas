//! CPU arithmetic sumcheck and Shout reductions for a full Qwen3 block fixture.

use akita_config::proof_optimized::fp64::{ExtensionField as E, Field as F};
use akita_transcript::{
    exchange_extension_group, ext_challenge, ext_challenges, field_digest, new_prover_channel,
    new_verifier_channel, public_bytes, ProofChannel, ProtocolSiteId,
};
use jolt_field::{One, Ring, Zero};
use std::{
    error::Error,
    fs::File,
    io::{BufReader, Read},
};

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
    column
        .iter()
        .zip(weights)
        .fold(E::zero(), |acc, (&a, &b)| acc + a * b)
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
) -> Result<(Vec<E>, E)> {
    let mut claim = E::zero();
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

fn fold_column(values: &mut Vec<E>, r: E) {
    for i in 0..values.len() / 2 {
        values[i] = values[2 * i] + r * (values[2 * i + 1] - values[2 * i]);
    }
    values.truncate(values.len() / 2);
}

fn dense_rounds(
    columns: &mut [Vec<E>],
    gate: impl Fn(&[E]) -> E,
    channel: &mut akita_transcript::ProverChannel,
    start: usize,
    claim: &mut E,
) -> Result<()> {
    let rounds = columns[0].len().ilog2() as usize;
    let mut row = vec![E::zero(); columns.len()];
    for round in start..start + rounds {
        let mut values = [E::zero(); 4];
        for i in (0..columns[0].len()).step_by(2) {
            for (t, value) in values.iter_mut().enumerate() {
                for (j, column) in columns.iter().enumerate() {
                    row[j] = match t {
                        0 => column[i],
                        1 => column[i + 1],
                        _ => column[i] + lift(t as i64) * (column[i + 1] - column[i]),
                    };
                }
                *value += gate(&row);
            }
        }
        let r = prove_round(channel, round, claim, values)?;
        for column in columns.iter_mut() {
            fold_column(column, r);
        }
    }
    Ok(())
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
    fn bind<S: ProofChannel>(&self, channel: &mut S, bindings: &[[u8; 32]]) -> Result<Vec<E>> {
        let mut descriptor = (self.name.len() as u64).to_le_bytes().to_vec();
        descriptor.extend_from_slice(self.name.as_bytes());
        descriptor.extend_from_slice(&(self.rows as u64).to_le_bytes());
        descriptor.extend_from_slice(&(self.reduction as u64).to_le_bytes());
        descriptor.extend_from_slice(&digest(self.coefficients));
        for binding in bindings {
            descriptor.extend_from_slice(binding);
        }
        public_bytes(channel, site(0, 0), &descriptor)?;
        Ok(ext_challenges(
            channel,
            site(1, 0),
            (self.rows / self.reduction).ilog2() as usize,
        )?)
    }

    fn gate(&self, row: &[E]) -> E {
        self.coefficients
            .iter()
            .enumerate()
            .fold(E::zero(), |sum, (i, &c)| {
                sum + c * row[2 * i] * row[2 * i + 1]
            })
    }

    fn verify(&self, bindings: &[[u8; 32]], proof: &[u8]) -> Result<(Vec<E>, Vec<E>)> {
        let mut verifier = new_verifier_channel(ARITH_DOMAIN, proof);
        let eq_point = self.bind(&mut verifier, bindings)?;
        let (point, claim) = verify_sumcheck(self.rows.ilog2() as usize, &mut verifier)?;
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
    fn check(&self) -> Result<usize> {
        let statement = ArithmeticStatement {
            name: &self.name,
            rows: self.columns[0].len(),
            reduction: self.reduction,
            coefficients: &self.coefficients,
        };
        let bindings: Vec<_> = self.columns.iter().map(|column| digest(column)).collect();
        let mut prover = new_prover_channel(ARITH_DOMAIN);
        let eq_point = statement.bind(&mut prover, &bindings)?;
        let eq = weights(&eq_point);
        let mut source = self.columns.clone();
        source.push(
            eq.iter()
                .flat_map(|&e| std::iter::repeat_n(e, self.reduction))
                .collect(),
        );
        dense_rounds(
            &mut source,
            |row| row[row.len() - 1] * statement.gate(row),
            &mut prover,
            0,
            &mut E::zero(),
        )?;
        let mut final_values: Vec<_> = source[..self.columns.len()].iter().map(|v| v[0]).collect();
        exchange_extension_group::<F, E, _>(&mut prover, site(3, 0), &mut final_values)?;
        drop(source);
        let proof = prover.narg_string();
        let (point, received) = statement.verify(&bindings, proof)?;
        let eq = weights(&point);
        for (value, column) in received.iter().zip(&self.columns) {
            if *value != evaluate(column, &eq) {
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
    fn table_columns(&self, c: &LookupChallenges) -> [Vec<E>; 3] {
        let size = self.table.len().next_power_of_two();
        [
            (0..size)
                .map(|i| {
                    self.table.get(i).copied().unwrap_or(E::zero())
                        + c.mix[0] * lift(i as i64)
                        + c.mix[1]
                        + c.mix[2] * lift(i64::from(i >= self.table.len()))
                })
                .collect(),
            weights(&c.address),
            (0..size).map(|i| lift(i64::from(i == 0))).collect(),
        ]
    }

    fn verify(&self, bindings: &[[u8; 32]; 3], proof: &[u8]) -> Result<ShoutOpenings> {
        let mut verifier = new_verifier_channel(SHOUT_DOMAIN, proof);
        let c = self.bind(&mut verifier, bindings)?;
        let (point, claim) = verify_sumcheck(c.cell.len() + c.address.len(), &mut verifier)?;
        let (address, cell) = point.split_at(c.address.len());
        let chi_addr = weights(address);
        let tables = self.table_columns(&c);
        let evaluated = std::array::from_fn(|j| evaluate(&tables[j], &chi_addr));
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
    fn check(&self) -> Result<usize> {
        let statement = ShoutStatement {
            name: &self.name,
            rows: self.addresses.len(),
            table: &self.table,
        };
        let mut indices = self.addresses.clone();
        indices.resize(indices.len().next_power_of_two(), 0);
        let address_values: Vec<_> = indices.iter().map(|&i| lift(i as i64)).collect();
        let outputs: Vec<_> = indices.iter().map(|&i| self.table[i]).collect();
        // Sparse selector encoding, address column, and output column stand-ins for PCS bindings.
        let bindings = [
            digest(&address_values),
            digest(&address_values),
            digest(&outputs),
        ];
        let mut prover = new_prover_channel(SHOUT_DOMAIN);
        let c = statement.bind(&mut prover, &bindings)?;
        let eq_x = weights(&c.cell);
        let target: Vec<_> = outputs
            .iter()
            .zip(&address_values)
            .map(|(&out, &addr)| out + c.mix[0] * addr + c.mix[1])
            .collect();
        let mut tables = statement.table_columns(&c);
        let mut amplitudes = vec![E::one(); indices.len()];
        let mut claim = E::zero();
        for round in 0..c.address.len() {
            let mut values = [E::zero(); 4];
            for (i, &index) in indices.iter().enumerate() {
                let lo = index & !1;
                let bit = index & 1;
                for (t, value) in values.iter_mut().enumerate() {
                    let t = lift(t as i64);
                    let ra = amplitudes[i] * if bit == 0 { E::one() - t } else { t };
                    let profile = tables[0][lo] + t * (tables[0][lo + 1] - tables[0][lo]);
                    let eq_a = tables[1][lo] + t * (tables[1][lo + 1] - tables[1][lo]);
                    let zero = tables[2][0] + t * (tables[2][1] - tables[2][0]);
                    *value += eq_x[i]
                        * (ra * profile - zero * target[i]
                            + c.mix[3] * eq_a * ra * (ra - E::one()));
                }
            }
            let r = prove_round(&mut prover, round, &mut claim, values)?;
            for (amp, index) in amplitudes.iter_mut().zip(&mut indices) {
                *amp *= if *index & 1 == 0 { E::one() - r } else { r };
                *index >>= 1;
            }
            for column in &mut tables {
                fold_column(column, r);
            }
        }
        let mut columns = [
            amplitudes,
            eq_x,
            target,
            address_values.clone(),
            outputs.clone(),
        ];
        let folded = std::array::from_fn(|j| tables[j][0]);
        dense_rounds(
            &mut columns,
            |r| shout_gate(r[0], r[1], r[2], folded, c.mix[3]),
            &mut prover,
            c.address.len(),
            &mut claim,
        )?;
        let mut claims = [columns[0][0], columns[3][0], columns[4][0]];
        exchange_extension_group::<F, E, _>(&mut prover, site(3, 0), &mut claims)?;

        let proof = prover.narg_string();
        let claims = statement.verify(&bindings, proof)?;
        let [ra, addr, out] = claims.values;
        let (address, cell) = claims.point.split_at(claims.address_vars);
        let chi_addr = weights(address);
        let chi_cell = weights(cell);
        let selector = chi_cell
            .iter()
            .enumerate()
            .fold(E::zero(), |sum, (i, &weight)| {
                sum + weight * chi_addr[self.addresses.get(i).copied().unwrap_or(0)]
            });
        if ra != selector
            || addr != evaluate(&address_values, &chi_cell)
            || out != evaluate(&outputs, &chi_cell)
        {
            return Err("Shout opening claim differs from test oracle".into());
        }
        Ok(proof.len())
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
    let path = std::env::args_os()
        .nth(1)
        .ok_or("supply the full Qwen block relations fixture")?;
    let mut reader = BufReader::new(File::open(path)?);
    let mut header = [0; 8];
    reader.read_exact(&mut header)?;
    if &header != b"QWENBLK1" {
        return Err("invalid fixture".into());
    }
    let (mut arithmetic, mut lookups, mut bytes) = (0, 0, 0);
    let mut kind = [0];
    loop {
        reader.read_exact(&mut kind)?;
        if kind[0] == 0 {
            if read_word(&mut reader)? != arithmetic as u64
                || read_word(&mut reader)? != lookups as u64
                || arithmetic == 0
                || lookups == 0
                || reader.read(&mut kind)? != 0
            {
                return Err("invalid relation fixture footer".into());
            }
            break;
        }
        let mut name = vec![0; usize::try_from(read_word(&mut reader)?)?];
        reader.read_exact(&mut name)?;
        let name = String::from_utf8(name)?;
        let len = usize::try_from(read_word(&mut reader)?)?;
        let aux = usize::try_from(read_word(&mut reader)?)?;
        let result = match kind[0] {
            1 if len.is_power_of_two() && aux.is_power_of_two() && aux <= len => {
                let terms = usize::try_from(read_word(&mut reader)?)?;
                if terms == 0 {
                    return Err("missing arithmetic terms".into());
                }
                let coefficients = read_column(&mut reader, terms)?;
                let columns = (0..terms * 2)
                    .map(|_| read_column(&mut reader, len))
                    .collect::<Result<_>>()?;
                let r = Arithmetic {
                    name: name.clone(),
                    reduction: aux,
                    coefficients,
                    columns,
                };
                arithmetic += 1;
                r.check()
            }
            2 if len != 0 && aux != 0 => {
                let raw = read_values(&mut reader, len)?;
                let addresses = raw
                    .into_iter()
                    .map(usize::try_from)
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                if addresses.iter().any(|&i| i >= aux) {
                    return Err(format!("out of range address in {name}").into());
                }
                let table = read_column(&mut reader, aux)?;
                lookups += 1;
                Shout {
                    name: name.clone(),
                    addresses,
                    table,
                }
                .check()
            }
            _ => return Err(format!("invalid relation {name}").into()),
        };
        bytes += result.map_err(|error| format!("{name}: {error}"))?;
    }
    println!("Full block reductions checked: arithmetic={arithmetic} shout={lookups}               transcript_bytes={bytes} terminal_oracle=direct_fixture_evaluation");
    Ok(())
}
