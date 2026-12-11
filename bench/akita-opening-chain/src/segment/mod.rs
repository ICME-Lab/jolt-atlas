//! Segment statements share tensor identities between arithmetic and lookup constraints.
pub mod akita;
pub mod attention;
pub mod exponent;
pub mod layout;
pub mod maximum;
pub mod projection;
pub mod qwen;
pub mod schedule;
pub mod scores;
pub mod selector;
pub mod shout;
pub mod silu;
mod sumcheck;
mod virtual_claim;

use akita_config::proof_optimized::fp64::{ExtensionField as E, Field as F};
use akita_transcript::{
    exchange_extension_group, ext_challenges, new_prover_channel, new_verifier_channel,
    public_bytes, ProofChannel, ProtocolSiteId,
};
use jolt_field::{ExtField, One, Ring, Zero};
use sha3::{Digest, Sha3_256};
use std::{collections::BTreeMap, ops::Range, rc::Rc, sync::Arc};
use sumcheck::{equality, product_point, Column};

const REDUCTION_DOMAIN: &[u8] = b"atlas/forward-segment/fp64/v15";
const COMPACT_REDUCTION_DOMAIN: &[u8] = b"atlas/forward-segment/fp64/compact-v2";
const OLD_COMPACT_REDUCTION_DOMAIN: &[u8] = b"atlas/forward-segment/fp64/compact-v1";
const PUBLIC_PROGRAM_DOMAIN: &[u8] = b"atlas/forward-segment/public-program/v1";

const EXPONENT_VALUE_GROUP: usize = scores::GROUP - 1;
const MAXIMUM_GROUP: usize = EXPONENT_VALUE_GROUP - 1;

type OpeningForm<'a> = (usize, &'a [Option<usize>], Basis, E);

struct MixedDigitSource {
    basis: Basis,
    indices: Box<[Option<usize>]>,
    mixing: E,
}

enum Basis {
    Rectangle {
        start: usize,
        rows: Rc<[E]>,
        columns: Rc<[E]>,
    },
    Triangle {
        start: usize,
        rows: Rc<[E]>,
        columns: Rc<[E]>,
        window: scores::Window,
    },
    Contiguous {
        start: usize,
        live: usize,
        weights: Rc<[E]>,
    },
    OutputDigit {
        source: Rc<Basis>,
        column: projection::DigitColumn,
    },
    MixedOutputDigit {
        sources: Rc<[MixedDigitSource]>,
        column: projection::DigitColumn,
    },
    Exponent {
        rows: Arc<Vec<exponent::Row>>,
        start: usize,
        weights: Rc<[E]>,
        source: exponent::Source,
    },
    Dense(Rc<[E]>),
    Packed {
        layout: Arc<layout::Packed>,
        weights: Rc<[E]>,
    },
    Matrix {
        rows: Rc<[E]>,
        columns: Rc<[E]>,
        offsets: Option<Arc<[usize]>>,
    },
}

impl Basis {
    fn len(&self, indices: &[Option<usize>]) -> usize {
        match self {
            Self::Exponent {
                weights, source, ..
            } => weights.len() * source.count(),
            Self::Packed { layout, .. } => layout.values.len(),
            Self::OutputDigit { source, .. } => source.len(indices),
            Self::MixedOutputDigit { sources, .. } => {
                sources.iter().map(|s| s.basis.len(&s.indices)).sum()
            }
            Self::Contiguous { live, .. } => *live,
            Self::Rectangle { rows, columns, .. } => rows.len() * columns.len(),
            Self::Triangle { rows, window, .. } => window.pairs(rows.len()),
            _ => indices.len(),
        }
    }

    fn cell(&self, indices: &[Option<usize>], position: usize) -> Option<usize> {
        match self {
            Self::Exponent {
                rows,
                start,
                source,
                ..
            } => {
                let count = source.count();
                Some(
                    if matches!(source, exponent::Source::Address | exponent::Source::Score) {
                        start + position
                    } else {
                        source.cell(rows[start + position / count], position % count)
                    },
                )
            }
            Self::Packed { layout, .. } => Some(layout.values.get(position) as usize),
            Self::OutputDigit { source, column } => {
                source.cell(indices, position).map(|row| column.cell(row))
            }
            Self::MixedOutputDigit { sources, column } => {
                let mut local = position;
                for source in sources.iter() {
                    let length = source.basis.len(&source.indices);
                    if local < length {
                        return source
                            .basis
                            .cell(&source.indices, local)
                            .map(|row| column.cell(row));
                    }
                    local -= length;
                }
                None
            }
            Self::Contiguous { start, .. }
            | Self::Rectangle { start, .. }
            | Self::Triangle { start, .. } => Some(start + position),
            _ => indices[position],
        }
    }

    fn visit(
        &self,
        indices: &[Option<usize>],
        range: Range<usize>,
        mix: E,
        mut visit: impl FnMut(usize, E),
    ) {
        if range.is_empty() {
            return;
        }
        match self {
            Self::OutputDigit { source, column } => {
                source.visit_leaf(indices, range, mix, |row, weight| {
                    visit(column.cell(row), weight)
                });
            }
            Self::MixedOutputDigit { sources, column } => {
                let mut offset = 0;
                for source in sources.iter() {
                    let end = offset + source.basis.len(&source.indices);
                    let lo = range.start.max(offset);
                    let hi = range.end.min(end);
                    if lo < hi {
                        source.basis.visit_leaf(
                            &source.indices,
                            lo - offset..hi - offset,
                            mix * source.mixing,
                            |row, weight| visit(column.cell(row), weight),
                        );
                    }
                    offset = end;
                    if offset >= range.end {
                        break;
                    }
                }
            }
            _ => self.visit_leaf(indices, range, mix, visit),
        }
    }

    fn visit_leaf(
        &self,
        indices: &[Option<usize>],
        range: Range<usize>,
        mix: E,
        mut visit: impl FnMut(usize, E),
    ) {
        match self {
            Self::OutputDigit { .. } | Self::MixedOutputDigit { .. } => {
                unreachable!("output digit forms are handled by visit")
            }
            Self::Exponent {
                weights, source, ..
            } => {
                let count = source.count();
                for position in range {
                    let cell = self.cell(indices, position).unwrap();
                    visit(
                        cell,
                        mix * weights[position / count] * source.factor(position % count),
                    );
                }
            }
            Self::Packed { layout, weights } => {
                for cell in range {
                    visit(
                        layout.values.get(cell) as usize,
                        mix * weights[layout.position(cell)],
                    );
                }
            }
            Self::Rectangle {
                start,
                rows,
                columns,
            } => {
                let width = columns.len();
                let mut row = range.start / width;
                let mut col = range.start % width;
                let mut weight = mix * rows[row];
                for i in range {
                    visit(start + i, weight * columns[col]);
                    col += 1;
                    if col == width && row + 1 < rows.len() {
                        row += 1;
                        weight = mix * rows[row];
                        col = 0;
                    }
                }
            }
            Self::Triangle {
                start,
                rows,
                columns,
                window,
            } => {
                // Locate the first row once, then walk each causal prefix in order.
                let (mut lo, mut hi) = (0, rows.len());
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    if window.pairs(mid + 1) <= range.start {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                let mut row = lo;
                let mut rank = range.start - window.pairs(row);
                let mut end = window.pairs(row + 1);
                let mut weight = mix * rows[row];
                for i in range {
                    visit(start + i, weight * columns[window.key(row, rank)]);
                    rank += 1;
                    if i + 1 == end && row + 1 < rows.len() {
                        row += 1;
                        end = window.pairs(row + 1);
                        weight = mix * rows[row];
                        rank = 0;
                    }
                }
            }
            Self::Contiguous { start, weights, .. } => {
                for row in range {
                    visit(start + row, mix * weights[row]);
                }
            }
            Self::Dense(weights) => {
                for (cell, &weight) in indices[range.clone()].iter().zip(&weights[range]) {
                    if let Some(cell) = cell {
                        visit(*cell, mix * weight);
                    }
                }
            }
            Self::Matrix {
                rows,
                columns,
                offsets,
            } => {
                let width = columns.len();
                let offset = |row| {
                    offsets
                        .as_ref()
                        .map_or_else(|| row * width, |offsets| offsets[row])
                };
                let mut row = offsets.as_ref().map_or(range.start / width, |offsets| {
                    offsets.partition_point(|&start| start <= range.start) - 1
                });
                let mut position = range.start;
                while position < range.end {
                    let start = offset(row);
                    let end = range.end.min(offset(row + 1));
                    let weight = mix * rows[row];
                    for (cell, &column) in indices[position..end]
                        .iter()
                        .zip(&columns[position - start..end - start])
                    {
                        if let Some(cell) = cell {
                            visit(*cell, weight * column);
                        }
                    }
                    position = end;
                    row += 1;
                }
            }
        }
    }
}

fn batch_weights(
    channel: &mut impl ProofChannel,
    stage: u32,
    site_index: usize,
    count: usize,
) -> Result<Vec<E>> {
    // Boolean Lagrange polynomials form a basis on the padded claim domain.
    // The combination is multilinear in ceil(log2(count)) fresh coordinates.
    if count <= 1 {
        return Ok(vec![E::one(); count]);
    }
    let rounds = count.next_power_of_two().ilog2() as usize;
    let point = ext_challenges(channel, site(stage, site_index), rounds)?;
    let mut weights = equality(&point);
    weights.truncate(count);
    Ok(weights)
}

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
    Packed {
        group: Option<usize>,
        layout: Arc<layout::Packed>,
    },
    Committed {
        group: usize,
        indices: Vec<Option<usize>>,
    },
}

pub struct Term {
    pub coefficient: i64,
    pub left: usize,
    pub right: usize,
    pub third: Option<usize>,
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
    pub tokens: usize,
    pub hidden: usize,
}

/// All relations and layouts come from the verifier's public program.
pub struct Segment {
    pub domain: Vec<u8>,
    pub equations: Vec<Equation>,
    pub projections: Vec<projection::Projection>,
    pub projection_outputs: Vec<projection::OutputDigits>,
    pub lookups: Vec<shout::Lookup>,
    pub silu: Option<silu::Gate>,
    pub attention: Vec<attention::Head>,
    pub maxima: Vec<maximum::Selection>,
    pub exponent: Option<exponent::Relation>,
    pub score_heads: Vec<scores::Head>,
    pub groups: Vec<Group>,
    pub selectors: Vec<Group>,
    pub digit_sizes: [usize; selector::BITS],
    /// Physical commitments per logical operand group, in operand-group order.
    /// An empty list means one commitment for each group.
    pub partitions: Vec<usize>,
    pub boundary: Option<Boundary>,
}

/// The dense tensors and the packed lane indices for range digits.
#[derive(Default)]
pub struct Witness {
    pub dense: Vec<Vec<F>>,
    /// Integer extrema for gated SiLU, down projection, and the output residual.
    pub mlp_ranges: Option<[(i64, i64); 3]>,
    digits: [selector::Digits; selector::BITS],
    exponent_addresses: Vec<u32>,
    silu_addresses: Vec<u16>,
    virtual_outputs: Vec<Vec<i32>>,
    causal_scores: Vec<F>,
    maxima: Vec<F>,
}

impl Witness {
    /// Native Akita one-hot index order for the registered Qwen3 trace.
    pub fn qwen_selector_bytes(
        &self,
        exponent_chunks: usize,
        silu_chunks: usize,
    ) -> ([usize; selector::BITS], Vec<u8>) {
        let mut bytes: Vec<_> = self
            .digits
            .iter()
            .flat_map(|bank| (0..bank.len()).map(|i| bank.get(i)))
            .collect();
        for i in 0..exponent_chunks {
            bytes.extend(self.exponent_addresses.iter().map(|&key| ((key >> (4 * i)) & 15) as u8));
        }
        for i in 0..silu_chunks {
            bytes.extend(self.silu_addresses.iter().map(|&key| ((key >> (4 * i)) & 15) as u8));
        }
        (self.digits.each_ref().map(|bank| bank.len()), bytes)
    }
}

impl From<Vec<Vec<F>>> for Witness {
    fn from(dense: Vec<Vec<F>>) -> Self {
        Self {
            dense,
            ..Self::default()
        }
    }
}

/// One evaluation per commitment, ready for the Akita opening chain.
pub struct Evaluation {
    pub point: Vec<E>,
    pub value: E,
}

fn append_word(data: &mut Vec<u8>, value: usize) {
    data.extend_from_slice(&(value as u64).to_le_bytes());
}

#[derive(Clone, Copy)]
struct GroupSpan {
    start: usize,
    len: usize,
    shards: usize,
}

impl GroupSpan {
    fn covers(self, size: usize) -> bool {
        self.len
            .checked_mul(self.shards)
            .is_some_and(|capacity| size <= capacity)
    }

    fn locate(self, cell: usize) -> (usize, usize) {
        (self.start + cell / self.len, cell % self.len)
    }
}

fn group_spans(groups: &[Group], partitions: &[usize]) -> Result<Vec<GroupSpan>> {
    let counts = if partitions.is_empty() {
        vec![1; groups.len()]
    } else {
        partitions.to_vec()
    };
    let mut start = 0usize;
    let mut spans = Vec::with_capacity(counts.len());
    for shards in counts {
        let end = start
            .checked_add(shards)
            .ok_or("partition count overflow")?;
        let slice = groups.get(start..end).ok_or("missing group shards")?;
        let first = slice.first().ok_or("empty group partition")?;
        let layout = first.profile().group;
        if layout.num_polynomials() != 1
            || slice.iter().any(|group| group.profile().group != layout)
        {
            return Err("group shards must use the same singleton domain".into());
        }
        let len = 1_usize
            .checked_shl(layout.num_vars() as u32)
            .ok_or("unsupported shard domain")?;
        len.checked_mul(shards).ok_or("partition domain overflow")?;
        spans.push(GroupSpan { start, len, shards });
        start = end;
    }
    if start != groups.len() {
        return Err("unused group shards".into());
    }
    Ok(spans)
}

#[derive(Clone, Copy)]
struct WitnessView<'a> {
    physical: &'a [Vec<F>],
    digits: &'a [selector::Digits; selector::BITS],
    exponent_addresses: &'a [u32],
    silu_addresses: &'a [u16],
    virtual_outputs: &'a [Vec<i32>],
    causal_scores: &'a [F],
    maxima: &'a [F],
    exponent_table: &'a [i64],
    spans: &'a [GroupSpan],
    projection_outputs: &'a [projection::OutputDigits],
}

impl WitnessView<'_> {
    fn get(self, group: usize, cell: usize) -> F {
        if let Some(width) = selector::digit_width(group) {
            return F::from_u64(u64::from(self.digits[width].get(cell)));
        }
        if group == scores::GROUP {
            return self.causal_scores[cell];
        }
        if group == MAXIMUM_GROUP {
            return self.maxima[cell];
        }
        if group == EXPONENT_VALUE_GROUP {
            let i = (self.exponent_addresses[cell] as usize).min(self.exponent_table.len() - 1);
            return scalar(self.exponent_table[i]);
        }
        if let Some(output) = projection::OutputDigits::get(self.projection_outputs, group) {
            return if output.is_virtual() {
                scalar(i64::from(
                    projection::OutputDigits::get(self.virtual_outputs, group).unwrap()[cell],
                ))
            } else {
                scalar(output.read(self.digits, cell))
            };
        }
        let (physical, offset) = self.spans[group].locate(cell);
        self.physical[physical][offset]
    }
}

fn operand_len(
    group: usize,
    spans: &[GroupSpan],
    digit_sizes: &[usize; selector::BITS],
) -> Result<usize> {
    if let Some(width) = selector::digit_width(group) {
        return Ok(digit_sizes[width]);
    }
    let span = spans.get(group).ok_or("unknown operand commitment")?;
    Ok(span.len * span.shards)
}

fn operand_len_with_outputs(
    group: usize,
    spans: &[GroupSpan],
    digit_sizes: &[usize; selector::BITS],
    outputs: &[projection::OutputDigits],
) -> Result<usize> {
    if let Some(output) = projection::OutputDigits::get(outputs, group) {
        return Ok(output.len);
    }
    operand_len(group, spans, digit_sizes)
}

fn reduce_projection_outputs<'a>(
    forms: Vec<OpeningForm<'a>>,
    outputs: &[projection::OutputDigits],
    channel: &mut impl ProofChannel,
    stage: u32,
    witness: Option<WitnessView<'_>>,
) -> Result<Vec<OpeningForm<'a>>> {
    let mut reduced = Vec::new();
    let mut round = 0;
    for (group, indices, basis, value) in forms {
        let Some(output) = projection::OutputDigits::get(outputs, group) else {
            reduced.push((group, indices, basis, value));
            continue;
        };
        let mut weight_sum = E::zero();
        let mut digits = vec![E::zero(); output.columns.len()];
        basis.visit(indices, 0..basis.len(indices), E::one(), |row, weight| {
            weight_sum += weight;
            if let Some(view) = witness {
                for (&column, sum) in output.columns.iter().zip(&mut digits) {
                    let digit = view.digits[column.width].get(column.cell(row));
                    *sum += weight.mul_base(F::from_u64(u64::from(digit)));
                }
            }
        });
        exchange_extension_group::<F, E, _>(channel, site(stage, round), &mut digits)?;
        round += 1;
        let mut decoded = -weight_sum.mul_base(scalar(output.offset()));
        let source = Rc::new(basis);
        for (i, (&column, digit)) in output.columns.iter().zip(digits).enumerate() {
            decoded += digit.mul_base(F::from_u64(1 << (selector::BITS * i)));
            reduced.push((
                selector::FIRST_DIGIT_GROUP + column.width,
                indices,
                Basis::OutputDigit {
                    source: Rc::clone(&source),
                    column,
                },
                digit,
            ));
        }
        if decoded != value {
            return Err("projection output does not match its signed digits".into());
        }
    }
    Ok(reduced)
}

fn batch_projection_outputs<'a>(
    forms: Vec<OpeningForm<'a>>,
    outputs: &[projection::OutputDigits],
    channel: &mut impl ProofChannel,
    stage: u32,
    witness: Option<WitnessView<'_>>,
) -> Result<Vec<OpeningForm<'a>>> {
    let mut reduced: Vec<OpeningForm<'a>> = Vec::new();
    let mut batches = BTreeMap::<usize, Vec<_>>::new();
    for (group, indices, basis, value) in forms {
        if projection::OutputDigits::get(outputs, group).is_some() {
            batches
                .entry(group)
                .or_default()
                .push((indices, basis, value));
        } else {
            reduced.push((group, indices, basis, value));
        }
    }
    for (batch, (group, forms)) in batches.into_iter().enumerate() {
        let output = projection::OutputDigits::get(outputs, group).ok_or("missing digit layout")?;
        let mixing = batch_weights(channel, stage, 2 * batch, forms.len())?;
        let mut expected = E::zero();
        let mut mass = E::zero();
        let mut digits = vec![E::zero(); output.columns.len()];
        let sources: Rc<[_]> = forms
            .into_iter()
            .zip(mixing)
            .map(|((indices, basis, value), mixing)| {
                expected += mixing * value;
                basis.visit(indices, 0..basis.len(indices), mixing, |row, weight| {
                    mass += weight;
                    if let Some(view) = witness {
                        for (&column, sum) in output.columns.iter().zip(&mut digits) {
                            let digit = view.digits[column.width].get(column.cell(row));
                            *sum += weight.mul_base(F::from_u64(u64::from(digit)));
                        }
                    }
                });
                MixedDigitSource {
                    basis,
                    indices: indices.into(),
                    mixing,
                }
            })
            .collect();
        exchange_extension_group::<F, E, _>(channel, site(stage, 2 * batch + 1), &mut digits)?;
        let mut decoded = -mass.mul_base(scalar(output.offset()));
        for (i, (&column, digit)) in output.columns.iter().zip(digits).enumerate() {
            decoded += digit.mul_base(F::from_u64(1 << (selector::BITS * i)));
            reduced.push((
                selector::FIRST_DIGIT_GROUP + column.width,
                &[][..],
                Basis::MixedOutputDigit {
                    sources: Rc::clone(&sources),
                    column,
                },
                digit,
            ));
        }
        if decoded != expected {
            return Err("batched projection output does not match its signed digits".into());
        }
    }
    Ok(reduced)
}

fn selector_keys<'a>(
    lookups: impl Iterator<Item = &'a shout::Lookup>,
    witness: WitnessView<'_>,
    range: Range<usize>,
) -> Result<Vec<u8>> {
    let mut keys = Vec::with_capacity(range.len());
    let mut start = 0;
    for digits in witness.digits {
        let end = start + digits.len();
        keys.extend((range.start.max(start)..range.end.min(end)).map(|i| digits.get(i - start)));
        start = end;
    }
    for lookup in lookups {
        let live = lookup.rows();
        for chunk in 0..lookup.chunks() {
            let end = start + live;
            for index in range.start.max(start)..range.end.min(end) {
                let key = lookup.key(witness, index - start)?;
                keys.push(((key >> (chunk * selector::BITS)) & (selector::LANES as u32 - 1)) as u8);
            }
            start = end;
        }
    }
    Ok(keys)
}

impl Segment {
    fn bind_frames(
        &self,
        spans: &[GroupSpan],
        mut emit: impl FnMut(ProtocolSiteId, &[u8]) -> Result<()>,
        include_commitments: bool,
    ) -> Result<()> {
        if self.equations.is_empty() || self.groups.is_empty() {
            return Err("empty segment statement".into());
        }
        let mut bytes = Vec::new();
        append_word(&mut bytes, self.domain.len());
        bytes.extend_from_slice(&self.domain);
        if let Some(Boundary {
            input,
            output,
            tokens,
            hidden,
        }) = self.boundary
        {
            if input == output
                || input >= self.groups.len()
                || output >= self.groups.len()
                || tokens == 0
                || hidden == 0
            {
                return Err("invalid segment boundary commitments".into());
            }
            bytes.push(1);
            append_word(&mut bytes, input);
            append_word(&mut bytes, output);
            append_word(&mut bytes, tokens);
            append_word(&mut bytes, hidden);
        } else {
            bytes.push(0);
        }
        append_word(&mut bytes, self.groups.len());
        for group in &self.groups {
            let layout = group.profile().group;
            if layout.num_polynomials() != 1 || layout.num_vars() >= usize::BITS as usize {
                return Err("invalid packed segment commitment".into());
            }
            let digest = if include_commitments {
                group.digest().as_bytes()
            } else {
                &[0; 32]
            };
            bytes.extend_from_slice(digest);
        }
        append_word(&mut bytes, spans.len());
        for span in spans {
            append_word(&mut bytes, span.shards);
        }
        append_word(&mut bytes, self.selectors.len());
        for group in &self.selectors {
            if group.profile().group.num_polynomials() != 1
                || !(selector::BITS..usize::BITS as usize)
                    .contains(&group.profile().group.num_vars())
            {
                return Err("invalid Shout selector commitment domain".into());
            }
            let digest = if include_commitments {
                group.digest().as_bytes()
            } else {
                &[0; 32]
            };
            bytes.extend_from_slice(digest);
        }
        for count in self.digit_sizes {
            append_word(&mut bytes, count);
        }
        if self
            .lookups
            .iter()
            .filter(|lookup| lookup.packed_address)
            .count()
            > 1
        {
            return Err("multiple packed exponent lookups".into());
        }
        append_word(&mut bytes, self.lookups.len());
        for lookup in &self.lookups {
            let span = spans.get(lookup.group).ok_or("unknown Shout commitment")?;
            lookup.validate(span.len * span.shards)?;
            append_word(&mut bytes, lookup.group);
            append_word(&mut bytes, lookup.rows());
            bytes.push(u8::from(lookup.packed_address));
            append_word(&mut bytes, lookup.table.len());
            for &value in &lookup.table {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            for cell in lookup.output.iter().chain(&lookup.address) {
                append_word(&mut bytes, cell.map_or(0, |i| i + 1));
            }
        }
        append_word(&mut bytes, self.projection_outputs.len());
        for output in &self.projection_outputs {
            output.bind(&mut bytes, &self.digit_sizes)?;
        }
        bytes.push(u8::from(self.silu.is_some()));
        if let Some(gate) = &self.silu {
            gate.bind(
                &mut bytes,
                spans,
                &self.digit_sizes,
                &self.projection_outputs,
            )?;
        }
        append_word(&mut bytes, self.attention.len());
        let exponent_len = self
            .lookups
            .iter()
            .find(|lookup| lookup.packed_address)
            .map_or(0, shout::Lookup::rows);
        for head in &self.attention {
            head.bind(&mut bytes, spans, &self.projection_outputs, exponent_len)?;
        }
        append_word(&mut bytes, self.projections.len());
        for projection in &self.projections {
            projection.bind(
                &mut bytes,
                spans,
                &self.digit_sizes,
                &self.projection_outputs,
            )?;
        }
        let maxima_len = self.maxima.iter().map(|head| head.maxima.len()).sum();
        append_word(&mut bytes, self.maxima.len());
        for maximum in &self.maxima {
            maximum.bind(&mut bytes, spans, &self.digit_sizes, maxima_len)?;
        }
        append_word(&mut bytes, self.equations.len());
        bytes.push(u8::from(self.exponent.is_some()));
        append_word(&mut bytes, self.score_heads.len());
        for head in &self.score_heads {
            head.bind(&mut bytes, spans, &self.projection_outputs)?;
        }
        emit(site(1, 0), &bytes)?;
        if let Some(exponent) = &self.exponent {
            exponent.bind_frames(&mut emit, spans, &self.digit_sizes, maxima_len)?;
        }
        for (i, equation) in self.equations.iter().enumerate() {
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
                        let limit = operand_len_with_outputs(
                            *group,
                            spans,
                            &self.digit_sizes,
                            &self.projection_outputs,
                        )?;
                        append_word(&mut bytes, *group);
                        for cell in indices {
                            match cell {
                                Some(i) if *i < limit => append_word(&mut bytes, *i + 1),
                                Some(_) => return Err("operand outside committed domain".into()),
                                None => append_word(&mut bytes, 0),
                            }
                        }
                    }
                    Operand::Packed { group, layout } => {
                        let live = layout.values.len();
                        if layout.live == 0
                            || layout.stride != equation.inner_len
                            || layout.live > layout.stride
                            || live == 0
                            || live % layout.live != 0
                            || live / layout.live > equation.rows
                        {
                            return Err("invalid compact arithmetic operand shape".into());
                        }
                        bytes.push(3);
                        append_word(&mut bytes, layout.live);
                        bytes.push(u8::from(group.is_some()));
                        if let Some(group) = group {
                            append_word(&mut bytes, *group);
                        }
                        let limit = group
                            .map(|group| {
                                operand_len_with_outputs(
                                    group,
                                    spans,
                                    &self.digit_sizes,
                                    &self.projection_outputs,
                                )
                            })
                            .transpose()?;
                        layout.values.bind(&mut bytes, limit)?;
                    }
                    _ => return Err("operand has the wrong domain".into()),
                }
            }
            let cubic = equation.terms.iter().any(|term| term.third.is_some());
            append_word(&mut bytes, equation.terms.len() | ((cubic as usize) << 31));
            for term in &equation.terms {
                if term.left >= equation.operands.len()
                    || term.right >= equation.operands.len()
                    || term
                        .third
                        .is_some_and(|third| third >= equation.operands.len())
                {
                    return Err("invalid product operands".into());
                }
                bytes.extend_from_slice(&term.coefficient.to_le_bytes());
                append_word(&mut bytes, term.left);
                append_word(&mut bytes, term.right);
                if cubic {
                    append_word(&mut bytes, term.third.unwrap_or(equation.operands.len()));
                }
            }
            emit(site(1, i + 1), &bytes)?;
        }
        Ok(())
    }

    /// Initial public words of the model reduction channel.
    pub fn cuda_reduction_preamble() -> Vec<u8> {
        use spongefish::Encoding;
        let id = spongefish::derive_session_id::<jolt_transcript::Shake128>(
            &akita_transcript::STANDALONE_SESSION_TAG,
        );
        let domain = jolt_transcript::BytesMsg(COMPACT_REDUCTION_DOMAIN);
        let encoded = domain.encode();
        [&id.as_bytes()[..], encoded.as_ref()].concat()
    }

    fn compact_binding(&self, spans: &[GroupSpan]) -> Result<(Vec<u8>, Vec<usize>)> {
        let mut program = Sha3_256::new();
        program.update(PUBLIC_PROGRAM_DOMAIN);
        // Frame boundaries and sites remain part of the public description.
        // Zero placeholders keep dynamic commitments out of the program hash.
        self.bind_frames(
            spans,
            |site, bytes| {
                program.update(site.stage.to_le_bytes());
                program.update(site.round.to_le_bytes());
                program.update(u64::try_from(bytes.len())?.to_le_bytes());
                program.update(bytes);
                Ok(())
            },
            false,
        )?;
        let mut binding = program.finalize().to_vec();
        append_word(&mut binding, self.groups.len());
        append_word(&mut binding, self.selectors.len());
        let mut offsets = Vec::with_capacity(self.groups.len() + self.selectors.len());
        for group in self.groups.iter().chain(&self.selectors) {
            offsets.push(binding.len());
            binding.extend_from_slice(group.digest().as_bytes());
        }
        Ok((binding, offsets))
    }

    /// Export the compact transcript binding and its dynamic commitment slots.
    pub fn write_cuda_binding(&self, mut output: impl std::io::Write) -> Result<Vec<usize>> {
        let spans = group_spans(&self.groups, &self.partitions)?;
        let (binding, offsets) = self.compact_binding(&spans)?;
        output.write_all(&binding)?;
        Ok(offsets)
    }

    /// Export the canonical equation frames for the CUDA product recorder.
    pub fn write_cuda_arithmetic(&self, mut out: impl std::io::Write) -> Result<()> {
        let spans = group_spans(&self.groups, &self.partitions)?;
        out.write_all(b"QW16AR01")?;
        out.write_all(&u64::try_from(self.equations.len())?.to_le_bytes())?;
        self.bind_frames(
            &spans,
            |site, bytes| {
                if site.stage == 1 && site.round != 0 {
                    out.write_all(&u64::try_from(bytes.len())?.to_le_bytes())?;
                    out.write_all(bytes)?;
                }
                Ok(())
            },
            false,
        )?;
        out.flush()?;
        Ok(())
    }

    pub fn write_cuda_projections(&self, mut out: impl std::io::Write) -> Result<()> {
        out.write_all(b"QW16PJ01")?;
        out.write_all(&u64::try_from(self.projections.len())?.to_le_bytes())?;
        for projection in &self.projections {
            let mut frame = Vec::new();
            projection.write_cuda(&mut frame)?;
            out.write_all(&u64::try_from(frame.len())?.to_le_bytes())?;
            out.write_all(&frame)?;
        }
        out.flush()?;
        Ok(())
    }

    pub fn write_cuda_nonlinear(&self, mut out: impl std::io::Write) -> Result<()> {
        let mut bytes = b"QW16NL03".to_vec();
        let exponent = self
            .exponent
            .as_ref()
            .ok_or("missing CUDA exponent relation")?;
        append_word(&mut bytes, exponent.high_bits as usize);
        for head in &self.score_heads {
            for (group, index) in head.groups.iter().zip([head.query[0], head.key[0]]) {
                append_word(&mut bytes, *group);
                append_word(&mut bytes, index.ok_or("missing score input cell")?);
            }
        }
        append_word(&mut bytes, self.attention.len());
        for head in &self.attention {
            for n in [
                head.exponent_start,
                head.value_group,
                head.values[0].ok_or("missing value cells")?,
                head.denominator,
                head.start,
            ] {
                append_word(&mut bytes, n);
            }
            for id in head.rounded {
                append_word(&mut bytes, id);
            }
        }
        let silu = self.silu.as_ref().ok_or("missing CUDA SiLU gate")?;
        append_word(&mut bytes, silu.lookup.direct_rows);
        append_word(&mut bytes, usize::from(silu.activation.is_some()));
        for &(group, start) in silu.sources.iter().chain(silu.activation.iter()) {
            append_word(&mut bytes, group);
            append_word(&mut bytes, start);
        }
        out.write_all(&bytes)?;
        out.flush()?;
        Ok(())
    }

    /// Produce only the algebraic reduction. The returned bytes contain no trace.
    pub fn prove(&self, witness: &Witness) -> Result<(Vec<u8>, Vec<Evaluation>)> {
        self.prove_with_binding(witness, false)
    }

    pub(super) fn prove_compact(&self, witness: &Witness) -> Result<(Vec<u8>, Vec<Evaluation>)> {
        self.prove_with_binding(witness, true)
    }

    fn prove_with_binding(
        &self,
        witness: &Witness,
        compact: bool,
    ) -> Result<(Vec<u8>, Vec<Evaluation>)> {
        if witness.dense.len() != self.groups.len()
            || std::array::from_fn(|width| witness.digits[width].len()) != self.digit_sizes
            || witness
                .dense
                .iter()
                .zip(&self.groups)
                .any(|(source, group)| {
                    Some(source.len())
                        != 1_usize.checked_shl(group.profile().group.num_vars() as u32)
                })
        {
            return Err("witness dimensions differ from the statement".into());
        }
        let domain = if compact {
            COMPACT_REDUCTION_DOMAIN
        } else {
            REDUCTION_DOMAIN
        };
        self.run(
            &mut new_prover_channel(domain),
            Some(witness),
            compact,
            compact,
        )
    }

    /// Verify all local constraints and produce Akita evaluation claims.
    /// A caller must verify these claims against the same public commitments.
    pub fn verify(&self, proof: &[u8]) -> Result<Vec<Evaluation>> {
        self.verify_with_binding(proof, false, false)
    }

    pub fn verify_compact(&self, proof: &[u8]) -> Result<Vec<Evaluation>> {
        self.verify_with_binding(proof, true, true)
    }

    pub(super) fn verify_unbatched_compact(&self, proof: &[u8]) -> Result<Vec<Evaluation>> {
        self.verify_with_binding(proof, true, false)
    }

    fn verify_with_binding(
        &self,
        proof: &[u8],
        compact: bool,
        batched: bool,
    ) -> Result<Vec<Evaluation>> {
        let domain = if batched {
            COMPACT_REDUCTION_DOMAIN
        } else if compact {
            OLD_COMPACT_REDUCTION_DOMAIN
        } else {
            REDUCTION_DOMAIN
        };
        let mut channel = new_verifier_channel(domain, proof);
        let (_, claims) = self.run(&mut channel, None, compact, batched)?;
        channel.check_eof()?;
        Ok(claims)
    }

    fn run<C: SegmentChannel>(
        &self,
        channel: &mut C,
        witness: Option<&Witness>,
        compact: bool,
        batched: bool,
    ) -> Result<(Vec<u8>, Vec<Evaluation>)> {
        let spans = group_spans(&self.groups, &self.partitions)?;
        for lookup in &self.lookups {
            let span = spans.get(lookup.group).ok_or("unknown Shout commitment")?;
            lookup.validate(span.len * span.shards)?;
        }
        let view = witness.map(|witness| WitnessView {
            physical: &witness.dense,
            digits: &witness.digits,
            exponent_addresses: &witness.exponent_addresses,
            silu_addresses: &witness.silu_addresses,
            virtual_outputs: &witness.virtual_outputs,
            causal_scores: &witness.causal_scores,
            maxima: &witness.maxima,
            exponent_table: self
                .lookups
                .iter()
                .find(|lookup| lookup.packed_address)
                .map_or(&[], |lookup| lookup.table.as_slice()),
            spans: &spans,
            projection_outputs: &self.projection_outputs,
        });
        if compact {
            let (binding, _) = self.compact_binding(&spans)?;
            public_bytes(channel, site(0, 0), &binding)?;
        } else {
            self.bind_frames(
                &spans,
                |site, bytes| Ok(public_bytes(channel, site, bytes)?),
                true,
            )?;
        }
        let mut openings = Vec::new();
        let batches = if batched {
            let mut batches = BTreeMap::<(usize, usize, bool), Vec<_>>::new();
            for equation in &self.equations {
                batches
                    .entry((
                        equation.rows,
                        equation.inner_len,
                        equation.terms.iter().any(|term| term.third.is_some()),
                    ))
                    .or_default()
                    .push(equation);
            }
            batches.into_values().collect::<Vec<_>>()
        } else {
            self.equations
                .iter()
                .map(|equation| vec![equation])
                .collect()
        };
        let mut stage = 2 + u32::try_from(batches.len())?;
        for (id, batch) in batches.into_iter().enumerate() {
            let stage = 2 + u32::try_from(id)?;
            let row_vars = batch[0].rows.ilog2() as usize;
            let inner_vars = batch[0].inner_len.ilog2() as usize;
            let anchor: Vec<E> = ext_challenges(channel, site(stage, u32::MAX as usize), row_vars)?;
            // The public equations and their committed inputs were bound above.
            // An independent coefficient prevents cancellation between equations.
            let mixing = if batch.len() > 1 {
                ext_challenges(channel, site(stage, u32::MAX as usize - 1), batch.len())?
            } else {
                vec![E::one()]
            };
            let mut operands = Vec::new();
            let mut terms = Vec::new();
            let mut cubic = false;
            for (equation, mix) in batch.into_iter().zip(mixing) {
                let offset = operands.len();
                operands.extend(&equation.operands);
                for term in &equation.terms {
                    cubic |= term.third.is_some();
                    terms.push((
                        mix * ext(scalar(term.coefficient)),
                        offset + term.left,
                        offset + term.right,
                        term.third.map(|third| offset + third),
                    ));
                }
            }
            let columns = view.map(|witness| {
                operands
                    .iter()
                    .copied()
                    .map(|operand| match operand {
                        Operand::Constant(value) => Column::Constant(ext(scalar(*value))),
                        Operand::Packed {
                            group: None,
                            layout,
                        } if layout.live == layout.stride && layout.values.uniform().is_some() => {
                            Column::Prefix {
                                live: layout.values.len(),
                                value: ext(scalar(layout.values.uniform().unwrap())),
                                tail: E::zero(),
                            }
                        }
                        Operand::Packed { group, layout } => {
                            Column::Packed(layout, *group, witness)
                        }
                        Operand::Public(values) => {
                            Column::Dense(values.iter().map(|&x| ext(scalar(x))).collect())
                        }
                        Operand::Committed { group, indices }
                            if selector::digit_width(*group).is_some() =>
                        {
                            Column::Digits(
                                indices,
                                &witness.digits[selector::digit_width(*group).unwrap()],
                            )
                        }
                        Operand::Committed { group, indices } => Column::Dense(
                            indices
                                .iter()
                                .map(|cell| cell.map_or(E::zero(), |i| ext(witness.get(*group, i))))
                                .collect(),
                        ),
                    })
                    .collect()
            });
            let (point, terminal) = if cubic {
                channel.reduce_cubic(stage, inner_vars, &anchor, &terms, operands.len(), columns)?
            } else {
                let terms = terms
                    .into_iter()
                    .map(|(c, a, b, _)| (c, a, b))
                    .collect::<Vec<_>>();
                channel.reduce(
                    stage,
                    inner_vars,
                    &anchor,
                    E::zero(),
                    &terms,
                    operands.len(),
                    columns,
                )?
            };
            let basis: Rc<[E]> = equality(&point).into();
            for (operand, value) in operands.into_iter().zip(terminal) {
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
                    Operand::Packed {
                        group: Some(group),
                        layout,
                    } => openings.push((
                        *group,
                        &[][..],
                        Basis::Packed {
                            layout: Arc::clone(layout),
                            weights: Rc::clone(&basis),
                        },
                        value,
                    )),
                    Operand::Packed {
                        group: None,
                        layout,
                    } => {
                        if witness.is_none() {
                            let expected = if let Some(value) = layout
                                .values
                                .uniform()
                                .filter(|_| layout.live == layout.stride)
                            {
                                ext(scalar(value))
                                    * selector::prefix_weight(layout.values.len(), &point)
                            } else {
                                (0..layout.values.len()).fold(E::zero(), |acc, cell| {
                                    acc + ext(scalar(layout.values.get(cell)))
                                        * basis[layout.position(cell)]
                                })
                            };
                            if expected != value {
                                return Err(
                                    "compact public operand does not match its evaluation".into()
                                );
                            }
                        }
                    }
                    Operand::Committed { group, indices } => openings.push((
                        *group,
                        indices.as_slice(),
                        Basis::Dense(Rc::clone(&basis)),
                        value,
                    )),
                }
            }
        }

        let mut batches = BTreeMap::<usize, Vec<_>>::new();
        let mut deferred = BTreeMap::<usize, Vec<_>>::new();
        for projection in &self.projections {
            let virtual_output =
                projection::OutputDigits::get(&self.projection_outputs, projection.rounded.group)
                    .is_some_and(projection::OutputDigits::is_virtual);
            let groups = if virtual_output {
                &mut deferred
            } else {
                &mut batches
            };
            groups
                .entry(projection.input.next_power_of_two())
                .or_default()
                .push(projection);
        }
        for projections in batches.values() {
            openings.extend(projection::reduce_batch(
                projections,
                channel,
                stage,
                view,
                None,
            )?);
            stage += 1;
        }
        if let Some(exponent) = &self.exponent {
            openings.extend(exponent.run(channel, &mut stage, view)?);
        }
        let (max_forms, mut openings): (Vec<_>, Vec<_>) = openings
            .into_iter()
            .partition(|form| form.0 == MAXIMUM_GROUP);
        openings.extend(maximum::reduce(
            &self.maxima,
            &max_forms,
            channel,
            &mut stage,
            view,
        )?);
        let (score_forms, mut openings): (Vec<_>, Vec<_>) = openings
            .into_iter()
            .partition(|form| form.0 == scores::GROUP);
        openings.extend(scores::reduce(
            &self.score_heads,
            &score_forms,
            channel,
            &mut stage,
            view,
            batched,
        )?);
        for head in &self.attention {
            openings.extend(head.run(channel, stage, view)?);
            stage += 3;
        }
        let (exponent_forms, mut openings): (Vec<_>, Vec<_>) = openings
            .into_iter()
            .partition(|form| form.0 == EXPONENT_VALUE_GROUP);
        let mut selector_forms = Vec::new();
        for lookup in &self.lookups {
            let (dense, sparse) = if lookup.packed_address && lookup.direct_rows != 0 {
                let weights = batch_weights(channel, stage, usize::MAX, exponent_forms.len())?;
                let expected = exponent_forms
                    .iter()
                    .zip(&weights)
                    .fold(E::zero(), |sum, (form, &weight)| sum + form.3 * weight);
                let (point, value) = virtual_claim::reduce(
                    channel,
                    stage + 1,
                    EXPONENT_VALUE_GROUP,
                    lookup.rows(),
                    &exponent_forms,
                    &weights,
                    expected,
                    view,
                )?;
                stage += 2;
                lookup.run_at(channel, stage, view, point, Some([E::zero(), value]))?
            } else {
                lookup.run(channel, stage, view)?
            };
            openings.extend(dense);
            selector_forms.extend(sparse);
            stage += 1;
        }
        if let Some(gate) = &self.silu {
            let (claims, reads) = gate.run(channel, stage, view)?;
            openings.extend(claims);
            selector_forms.extend(reads);
            stage += 2;
        }
        for projections in deferred.values() {
            let mut evaluations = Vec::with_capacity(projections.len());
            for job in projections {
                let (wanted, rest): (Vec<_>, Vec<_>) = openings
                    .into_iter()
                    .partition(|form| form.0 == job.rounded.group);
                if wanted.is_empty() {
                    return Err("virtual projection has no consumer claims".into());
                }
                openings = rest;
                let mixing = batch_weights(channel, stage, usize::MAX, wanted.len())?;
                evaluations.push(virtual_claim::reduce_projection(
                    channel,
                    stage + 1,
                    job,
                    &wanted,
                    &mixing,
                    view,
                )?);
                stage += 2;
            }
            openings.extend(projection::reduce_batch(
                projections,
                channel,
                stage,
                view,
                Some(&evaluations),
            )?);
            stage += 1;
        }
        let openings = if batched {
            batch_projection_outputs(openings, &self.projection_outputs, channel, stage, view)?
        } else {
            reduce_projection_outputs(openings, &self.projection_outputs, channel, stage, view)?
        };
        stage += 1;
        let (address_forms, openings): (Vec<_>, Vec<_>) = openings
            .into_iter()
            .partition(|form| form.0 == exponent::ADDRESS_GROUP);
        let (digit_forms, openings): (Vec<_>, Vec<_>) = openings
            .into_iter()
            .partition(|form| selector::digit_width(form.0).is_some());
        let address = self
            .lookups
            .iter()
            .enumerate()
            .find(|(_, lookup)| lookup.packed_address)
            .map(|(index, lookup)| selector::AddressClaims {
                start: self.digit_sizes.iter().sum::<usize>()
                    + self.lookups[..index]
                        .iter()
                        .map(shout::Lookup::size)
                        .sum::<usize>(),
                rows: lookup.rows(),
                chunks: lookup.chunks(),
                forms: &address_forms,
            });
        if !address_forms.is_empty() && address.is_none() {
            return Err("missing packed lookup selectors".into());
        }
        let selector_claims = selector::prove(
            channel,
            stage,
            &self.digit_sizes,
            &digit_forms,
            &selector_forms,
            address,
            &self.selectors,
            view.map(|source| {
                move |range| {
                    selector_keys(
                        self.lookups
                            .iter()
                            .chain(self.silu.iter().map(|gate| &gate.lookup)),
                        source,
                        range,
                    )
                }
            }),
        )?;
        stage += 1 + u32::try_from(self.selectors.len())?;
        let mixing = batch_weights(channel, stage, 0, openings.len())?;
        let mut expected = vec![E::zero(); spans.len()];
        let mut runs = vec![Vec::new(); self.groups.len()];
        for (form, ((group, indices, basis, value), &mix)) in
            openings.iter().zip(&mixing).enumerate()
        {
            expected[*group] += *value * mix;
            if witness.is_some() {
                let span = &spans[*group];
                if span.shards == 1 {
                    runs[span.start].push((form, 0..basis.len(indices)));
                } else {
                    let mut current: Option<(usize, usize)> = None;
                    for position in 0..basis.len(indices) {
                        let Some(cell) = basis.cell(indices, position) else {
                            continue;
                        };
                        let shard = span.start + cell / span.len;
                        if current.is_none_or(|(active, _)| active != shard) {
                            if let Some((active, begin)) = current {
                                runs[active].push((form, begin..position));
                            }
                            current = Some((shard, position));
                        }
                    }
                    if let Some((shard, begin)) = current {
                        runs[shard].push((form, begin..basis.len(indices)));
                    }
                }
            }
        }

        let mut claims = Vec::with_capacity(self.groups.len());
        let mut terminal_coefficients = Vec::with_capacity(self.groups.len());
        for (logical, span) in spans.iter().enumerate() {
            let mut shard_sum = E::zero();
            for group in span.start..span.start + span.shards {
                let stage = stage + 1 + u32::try_from(group)?;
                let rounds = self.groups[group].profile().group.num_vars();
                let mut root = expected[logical];
                let columns = witness.map(|witness| {
                    let witness = &witness.dense;
                    let mut coefficients = vec![E::zero(); span.len];
                    let offset = (group - span.start) * span.len;
                    for (form, range) in &runs[group] {
                        let (_, indices, basis, _) = &openings[*form];
                        basis.visit(indices, range.clone(), mixing[*form], |cell, weight| {
                            coefficients[cell - offset] += weight;
                        });
                    }
                    if span.shards != 1 {
                        root = coefficients
                            .iter()
                            .zip(&witness[group])
                            .fold(E::zero(), |sum, (&weight, &value)| {
                                sum + weight.mul_base(value)
                            });
                    }
                    vec![Column::Base(&witness[group]), Column::Dense(coefficients)]
                });
                if span.shards != 1 {
                    // Fix the shard claim before its sumcheck challenges. It
                    // can be sent here because each shard is checked separately.
                    exchange_extension_group::<F, E, _>(
                        channel,
                        site(stage, usize::MAX),
                        std::slice::from_mut(&mut root),
                    )?;
                    shard_sum += root;
                    if group + 1 == span.start + span.shards && shard_sum != expected[logical] {
                        return Err("shard evaluations do not add to the logical opening".into());
                    }
                }
                let (point, terminal) =
                    channel.reduce(stage, rounds, &[], root, &[(E::one(), 0, 1)], 2, columns)?;
                terminal_coefficients.push(terminal[1]);
                claims.push(Evaluation {
                    point,
                    value: terminal[0],
                });
            }
        }

        if witness.is_none() {
            // The verifier only needs the coefficient polynomial at each
            // terminal point. Evaluate the same forms with split equality
            // weights instead of expanding one coefficient vector per shard.
            let split: Vec<_> = claims
                .iter()
                .map(|claim| {
                    let (low, high) = claim.point.split_at(claim.point.len().div_ceil(2));
                    (equality(low), equality(high))
                })
                .collect();
            let mut values = vec![E::zero(); self.groups.len()];
            for ((group, indices, basis, _), mix) in openings.into_iter().zip(mixing) {
                basis.visit(indices, 0..basis.len(indices), mix, |cell, weight| {
                    let (shard, offset) = spans[group].locate(cell);
                    let (low, high) = &split[shard];
                    let chi = low[offset & (low.len() - 1)] * high[offset >> low.len().ilog2()];
                    values[shard] += weight * chi;
                });
            }
            if values != terminal_coefficients {
                return Err("linear form does not match its evaluation".into());
            }
        }
        claims.extend(selector_claims);
        Ok((channel.proof(), claims))
    }
}

trait SegmentChannel: ProofChannel + Sized {
    fn reduce_cubic(
        &mut self,
        stage: u32,
        inner_vars: usize,
        anchor: &[E],
        terms: &[sumcheck::CubicTerm],
        count: usize,
        columns: Option<Vec<Column<'_>>>,
    ) -> Result<(Vec<E>, Vec<E>)>;

    fn reduce(
        &mut self,
        stage: u32,
        inner_vars: usize,
        anchor: &[E],
        claim: E,
        terms: &[(E, usize, usize)],
        count: usize,
        columns: Option<Vec<Column<'_>>>,
    ) -> Result<(Vec<E>, Vec<E>)>;
    fn proof(&self) -> Vec<u8> {
        Vec::new()
    }
}

impl SegmentChannel for akita_transcript::ProverChannel {
    fn reduce_cubic(
        &mut self,
        stage: u32,
        inner_vars: usize,
        anchor: &[E],
        terms: &[sumcheck::CubicTerm],
        _count: usize,
        columns: Option<Vec<Column<'_>>>,
    ) -> Result<(Vec<E>, Vec<E>)> {
        sumcheck::prove_cubic(
            self,
            stage,
            columns.ok_or("missing prover columns")?,
            terms,
            anchor,
            inner_vars,
        )
    }

    fn reduce(
        &mut self,
        stage: u32,
        inner_vars: usize,
        anchor: &[E],
        claim: E,
        terms: &[(E, usize, usize)],
        _count: usize,
        columns: Option<Vec<Column<'_>>>,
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
    fn reduce_cubic(
        &mut self,
        stage: u32,
        inner_vars: usize,
        anchor: &[E],
        terms: &[sumcheck::CubicTerm],
        count: usize,
        _columns: Option<Vec<Column<'_>>>,
    ) -> Result<(Vec<E>, Vec<E>)> {
        let (point, reduced) = sumcheck::verify_degree(
            self,
            stage,
            anchor.len() + inner_vars,
            inner_vars,
            E::zero(),
            3,
        )?;
        let mut terminal = vec![E::zero(); count];
        exchange_extension_group::<F, E, _>(self, site(stage, point.len() + 1), &mut terminal)?;
        let value = terms.iter().fold(E::zero(), |sum, &(c, a, b, d)| {
            sum + c * terminal[a] * terminal[b] * d.map_or(E::one(), |i| terminal[i])
        });
        if reduced != value * product_point(&point[inner_vars..], anchor) {
            return Err("segment cubic sumcheck terminal identity failed".into());
        }
        Ok((point, terminal))
    }

    fn reduce(
        &mut self,
        stage: u32,
        inner_vars: usize,
        anchor: &[E],
        claim: E,
        terms: &[(E, usize, usize)],
        count: usize,
        _columns: Option<Vec<Column<'_>>>,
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
