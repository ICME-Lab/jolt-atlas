//! Segment statements share tensor identities between arithmetic and lookup constraints.
pub mod akita;
pub mod qwen;
pub mod schedule;
pub mod shout;
mod sumcheck;

use akita_config::proof_optimized::fp64::{ExtensionField as E, Field as F};
use akita_transcript::{
    exchange_extension_group, ext_challenge, ext_challenges, new_prover_channel,
    new_verifier_channel, public_bytes, ProofChannel, ProtocolSiteId,
};
use jolt_field::{One, Ring, Zero};
use std::rc::Rc;
use sumcheck::{equality, product_point};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Group = akita_types::CommittedGroup<F>;

pub fn scalar(n: i64) -> F {
    let value = F::from_u64(n.unsigned_abs());
    if n < 0 {
        -value
    } else {
        value
    }
}
fn ext(x: F) -> E {
    E::new(x, F::zero())
}

fn site(stage: u32, index: usize) -> ProtocolSiteId {
    ProtocolSiteId {
        stage,
        round: index as u32,
        ..Default::default()
    }
}

/// A column of a relation. Repeated reads use the same committed group and
/// indices. None identifies a zero introduced by public padding.
pub enum Operand {
    Public(Vec<i64>),
    Constant(i64),
    Committed {
        group: usize,
        indices: Vec<Option<usize>>,
    },
}

pub struct Term {
    pub coefficient: i64,
    pub left: usize,
    pub right: usize,
}

/// Each consecutive group of inner_len lanes is contracted before the row is
/// checked. Row and inner dimensions may have verifier-defined zero padding.
pub struct Equation {
    pub inner_len: usize,
    pub rows: usize,
    pub operands: Vec<Operand>,
    pub terms: Vec<Term>,
}

/// The two groups are dedicated to a contiguous hidden tensor beginning at offset zero.
#[derive(Clone, Copy)]
pub struct Boundary {
    pub input: usize,
    pub output: usize,
    pub cells: usize,
}

/// All relations and layouts come from the verifier's public program.
pub struct Segment {
    pub domain: Vec<u8>,
    pub equations: Vec<Equation>,
    pub lookups: Vec<shout::Lookup>,
    pub groups: Vec<Group>,
    pub boundary: Option<Boundary>,
}

/// One evaluation per commitment, ready for the Akita opening chain.
pub struct Evaluation {
    pub point: Vec<E>,
    pub value: E,
}

fn append_word(data: &mut Vec<u8>, value: usize) {
    data.extend_from_slice(&(value as u64).to_le_bytes());
}

impl Segment {
    fn bind(&self, channel: &mut impl ProofChannel, checks: &[Equation]) -> Result<()> {
        if self.equations.is_empty() || self.groups.is_empty() {
            return Err("empty segment statement".into());
        }
        let mut bytes = Vec::new();
        append_word(&mut bytes, self.domain.len());
        bytes.extend_from_slice(&self.domain);
        if let Some(Boundary {
            input,
            output,
            cells,
        }) = self.boundary
        {
            if input == output
                || input >= self.groups.len()
                || output >= self.groups.len()
                || cells == 0
            {
                return Err("invalid segment boundary commitments".into());
            }
            bytes.push(1);
            append_word(&mut bytes, input);
            append_word(&mut bytes, output);
            append_word(&mut bytes, cells);
        } else {
            bytes.push(0);
        }
        append_word(&mut bytes, self.groups.len());
        for group in &self.groups {
            let layout = group.profile().group;
            if layout.num_polynomials() != 1 || layout.num_vars() >= usize::BITS as usize {
                return Err("invalid packed segment commitment".into());
            }
            bytes.extend_from_slice(group.digest().as_bytes());
        }
        append_word(&mut bytes, self.lookups.len());
        for lookup in &self.lookups {
            let group = self
                .groups
                .get(lookup.group)
                .ok_or("unknown Shout commitment")?;
            lookup.validate(1 << group.profile().group.num_vars())?;
            append_word(&mut bytes, lookup.group);
            append_word(&mut bytes, lookup.output.len());
            append_word(&mut bytes, lookup.table.len());
            for &value in &lookup.table {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            for cell in lookup
                .output
                .iter()
                .chain(&lookup.address)
                .chain(lookup.selectors.iter().flatten())
            {
                append_word(&mut bytes, cell.map_or(0, |i| i + 1));
            }
        }
        append_word(&mut bytes, self.equations.len() + checks.len());
        public_bytes(channel, site(1, 0), &bytes)?;
        for (i, equation) in self.equations.iter().chain(checks).enumerate() {
            bytes.clear();
            let len = equation
                .rows
                .checked_mul(equation.inner_len)
                .ok_or("equation size overflow")?;
            if !equation.rows.is_power_of_two()
                || !equation.inner_len.is_power_of_two()
                || equation.operands.is_empty()
                || equation.terms.is_empty()
            {
                return Err("invalid equation layout".into());
            }
            append_word(&mut bytes, equation.rows);
            append_word(&mut bytes, equation.inner_len);
            append_word(&mut bytes, equation.operands.len());
            for operand in &equation.operands {
                match operand {
                    Operand::Constant(value) => {
                        bytes.push(2);
                        bytes.extend_from_slice(&value.to_le_bytes());
                    }
                    Operand::Public(values) if values.len() == len => {
                        bytes.push(0);
                        for &value in values {
                            bytes.extend_from_slice(&value.to_le_bytes());
                        }
                    }
                    Operand::Committed { group, indices } if indices.len() == len => {
                        bytes.push(1);
                        let group_layout = self
                            .groups
                            .get(*group)
                            .ok_or("unknown operand commitment")?
                            .profile()
                            .group;
                        if group_layout.num_polynomials() != 1 {
                            return Err("segment requires singleton packed commitments".into());
                        }
                        append_word(&mut bytes, *group);
                        let limit = 1_usize
                            .checked_shl(group_layout.num_vars() as u32)
                            .ok_or("invalid group size")?;
                        for cell in indices {
                            match cell {
                                Some(i) if *i < limit => append_word(&mut bytes, *i + 1),
                                Some(_) => return Err("operand outside committed domain".into()),
                                None => append_word(&mut bytes, 0),
                            }
                        }
                    }
                    _ => return Err("operand has the wrong domain".into()),
                }
            }
            append_word(&mut bytes, equation.terms.len());
            for term in &equation.terms {
                if term.left >= equation.operands.len() || term.right >= equation.operands.len() {
                    return Err("invalid product operands".into());
                }
                bytes.extend_from_slice(&term.coefficient.to_le_bytes());
                append_word(&mut bytes, term.left);
                append_word(&mut bytes, term.right);
            }
            public_bytes(channel, site(1, i + 1), &bytes)?;
        }
        Ok(())
    }

    /// Produce only the algebraic reduction. The returned bytes contain no trace.
    pub fn prove(&self, witness: &[Vec<F>]) -> Result<(Vec<u8>, Vec<Evaluation>)> {
        if witness.len() != self.groups.len()
            || witness.iter().zip(&self.groups).any(|(source, group)| {
                Some(source.len()) != 1_usize.checked_shl(group.profile().group.num_vars() as u32)
            })
        {
            return Err("witness dimensions differ from the statement".into());
        }
        self.run(
            &mut new_prover_channel(b"atlas/forward-segment/fp64/v1"),
            Some(witness),
        )
    }

    /// Verify all local constraints and produce Akita evaluation claims.
    /// A caller must verify these claims against the same public commitments.
    pub fn verify(&self, proof: &[u8]) -> Result<Vec<Evaluation>> {
        let mut channel = new_verifier_channel(b"atlas/forward-segment/fp64/v1", proof);
        let (_, claims) = self.run(&mut channel, None)?;
        channel.check_eof()?;
        Ok(claims)
    }

    fn run<C: SegmentChannel>(
        &self,
        channel: &mut C,
        witness: Option<&[Vec<F>]>,
    ) -> Result<(Vec<u8>, Vec<Evaluation>)> {
        for lookup in &self.lookups {
            let group = self
                .groups
                .get(lookup.group)
                .ok_or("unknown Shout commitment")?;
            let limit = 1_usize
                .checked_shl(u32::try_from(group.profile().group.num_vars())?)
                .ok_or("invalid Shout commitment size")?;
            lookup.validate(limit)?;
        }
        let checks: Vec<_> = self
            .lookups
            .iter()
            .flat_map(shout::Lookup::checks)
            .collect();
        self.bind(channel, &checks)?;
        let mut openings = Vec::new();
        for (id, equation) in self.equations.iter().chain(&checks).enumerate() {
            let stage = 2 + u32::try_from(id)?;
            let row_vars = equation.rows.ilog2() as usize;
            let inner_vars = equation.inner_len.ilog2() as usize;
            let anchor: Vec<E> = ext_challenges(channel, site(stage, u32::MAX as usize), row_vars)?;
            let terms: Vec<_> = equation
                .terms
                .iter()
                .map(|term| (ext(scalar(term.coefficient)), term.left, term.right))
                .collect();
            let columns = witness.map(|witness| {
                equation
                    .operands
                    .iter()
                    .map(|operand| match operand {
                        Operand::Constant(value) => {
                            vec![ext(scalar(*value)); equation.rows * equation.inner_len]
                        }
                        Operand::Public(values) => values.iter().map(|&x| ext(scalar(x))).collect(),
                        Operand::Committed { group, indices } => indices
                            .iter()
                            .map(|cell| cell.map_or(E::zero(), |i| ext(witness[*group][i])))
                            .collect(),
                    })
                    .collect()
            });
            let (point, terminal) = channel.reduce(
                stage,
                inner_vars,
                &anchor,
                E::zero(),
                &terms,
                equation.operands.len(),
                columns,
            )?;
            let basis: Rc<[E]> = equality(&point).into();
            for (operand, value) in equation.operands.iter().zip(terminal) {
                match operand {
                    Operand::Constant(public) => {
                        if witness.is_none() && value != ext(scalar(*public)) {
                            return Err("public constant does not match its evaluation".into());
                        }
                    }
                    Operand::Public(values) => {
                        let expected = values
                            .iter()
                            .zip(basis.iter())
                            .fold(E::zero(), |acc, (&v, &w)| acc + ext(scalar(v)) * w);
                        if witness.is_none() && expected != value {
                            return Err("public operand does not match its evaluation".into());
                        }
                    }
                    Operand::Committed { group, indices } => {
                        openings.push((*group, indices.as_slice(), Rc::clone(&basis), value))
                    }
                }
            }
        }

        let mut stage = 2 + u32::try_from(self.equations.len() + checks.len())?;
        for lookup in &self.lookups {
            openings.extend(lookup.run(channel, stage, witness)?);
            stage += 1;
        }
        let mix: E = ext_challenge(channel, site(stage, 0))?;
        let mut coefficients: Vec<_> = self
            .groups
            .iter()
            .map(|group| vec![E::zero(); 1 << group.profile().group.num_vars()])
            .collect();
        let mut expected = vec![E::zero(); self.groups.len()];
        let mut power = E::one();
        for (group, indices, basis, value) in openings {
            expected[group] += value * power;
            for (&weight, cell) in basis.iter().zip(indices) {
                if let Some(i) = cell {
                    coefficients[group][*i] += weight * power;
                }
            }
            power *= mix;
        }

        let mut claims = Vec::with_capacity(self.groups.len());
        for (group, coeff) in coefficients.into_iter().enumerate() {
            let stage = stage + 1 + u32::try_from(group)?;
            let rounds = coeff.len().ilog2() as usize;
            let columns = witness.map(|witness| {
                vec![
                    witness[group].iter().copied().map(ext).collect(),
                    coeff.clone(),
                ]
            });
            let (point, terminal) = channel.reduce(
                stage,
                rounds,
                &[],
                expected[group],
                &[(E::one(), 0, 1)],
                2,
                columns,
            )?;
            let basis = equality(&point);
            if witness.is_none() {
                let value = coeff
                    .into_iter()
                    .zip(basis)
                    .fold(E::zero(), |sum, (a, b)| sum + a * b);
                if value != terminal[1] {
                    return Err("linear form does not match its evaluation".into());
                }
            }
            claims.push(Evaluation {
                point,
                value: terminal[0],
            });
        }
        Ok((channel.proof(), claims))
    }
}

trait SegmentChannel: ProofChannel + Sized {
    fn reduce(
        &mut self,
        stage: u32,
        inner_vars: usize,
        anchor: &[E],
        claim: E,
        terms: &[(E, usize, usize)],
        count: usize,
        columns: Option<Vec<Vec<E>>>,
    ) -> Result<(Vec<E>, Vec<E>)>;
    fn proof(&self) -> Vec<u8> {
        Vec::new()
    }
}

impl SegmentChannel for akita_transcript::ProverChannel {
    fn reduce(
        &mut self,
        stage: u32,
        inner_vars: usize,
        anchor: &[E],
        claim: E,
        terms: &[(E, usize, usize)],
        _count: usize,
        columns: Option<Vec<Vec<E>>>,
    ) -> Result<(Vec<E>, Vec<E>)> {
        sumcheck::prove(
            self,
            stage,
            columns.ok_or("missing prover columns")?,
            terms,
            anchor,
            inner_vars,
            claim,
        )
    }
    fn proof(&self) -> Vec<u8> {
        self.narg_string().to_vec()
    }
}

impl SegmentChannel for akita_transcript::VerifierChannel<'_> {
    fn reduce(
        &mut self,
        stage: u32,
        inner_vars: usize,
        anchor: &[E],
        claim: E,
        terms: &[(E, usize, usize)],
        count: usize,
        _columns: Option<Vec<Vec<E>>>,
    ) -> Result<(Vec<E>, Vec<E>)> {
        let (point, reduced) =
            sumcheck::verify(self, stage, anchor.len() + inner_vars, inner_vars, claim)?;
        let mut terminal = vec![E::zero(); count];
        exchange_extension_group::<F, E, _>(self, site(stage, point.len() + 1), &mut terminal)?;
        let value = terms.iter().fold(E::zero(), |sum, &(coeff, a, b)| {
            sum + coeff * terminal[a] * terminal[b]
        });
        if reduced != value * product_point(&point[inner_vars..], anchor) {
            return Err("segment sumcheck terminal identity failed".into());
        }
        Ok((point, terminal))
    }
}
