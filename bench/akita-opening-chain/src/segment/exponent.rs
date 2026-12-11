//! Sumcheck for the shifted exponential lookup relation.
use super::*;
use akita_transcript::ext_challenge;

pub(super) const ADDRESS_GROUP: usize = selector::FIRST_DIGIT_GROUP - 1;

#[derive(Clone, Copy)]
pub(super) struct Row {
    pub max: usize,
    pub low: usize,
    pub low_tail: usize,
    pub high: usize,
    pub high_tail: usize,
}

#[derive(Clone, Copy)]
pub(super) enum Source {
    Maximum,
    Score,
    Address,
    Digits { high: bool, count: usize, tail: u32 },
}

impl Source {
    pub(super) fn count(self) -> usize {
        match self {
            Self::Maximum | Self::Score => 1,
            Self::Address => 1,
            Self::Digits { count, .. } => count,
        }
    }

    pub(super) fn cell(self, row: Row, lane: usize) -> usize {
        match self {
            Self::Maximum => row.max,
            Self::Score => unreachable!("score is the relation row"),
            Self::Address => unreachable!("address is the relation row"),
            Self::Digits { high, tail, .. } => {
                let start = match (high, tail != 0) {
                    (false, false) => row.low,
                    (false, true) => row.low_tail,
                    (true, false) => row.high,
                    (true, true) => row.high_tail,
                };
                start + lane
            }
        }
    }

    pub(super) fn factor(self, lane: usize) -> E {
        match self {
            Self::Digits { .. } => ext(scalar(1 << (4 * lane))),
            _ => E::one(),
        }
    }

    fn group(self, dense: usize) -> usize {
        match self {
            Self::Digits { tail: 0, .. } => selector::FIRST_DIGIT_GROUP + 3,
            Self::Digits { tail, .. } => selector::FIRST_DIGIT_GROUP + tail as usize - 1,
            Self::Address => ADDRESS_GROUP,
            Self::Score => scores::GROUP,
            _ => dense,
        }
    }
}

pub struct Relation {
    pub(super) group: usize,
    pub(super) shift: u32,
    pub(super) high_bits: u32,
    pub(super) sentinel: i64,
    pub(super) rows: Arc<Vec<Row>>,
}

fn limbs(high: bool, bits: u32) -> impl Iterator<Item = (Source, i64)> {
    [
        (bits / 4, 0, 1),
        (u32::from(bits % 4 != 0), bits % 4, 1 << (bits / 4 * 4)),
    ]
    .into_iter()
    .filter(|&(count, _, _)| count != 0)
    .map(move |(count, tail, scale)| {
        (
            Source::Digits {
                high,
                count: count as usize,
                tail,
            },
            scale,
        )
    })
}

impl Relation {
    fn columns(&self) -> Vec<(Source, i64)> {
        [
            (Source::Maximum, 1),
            (Source::Score, 1),
            (Source::Address, 1),
        ]
        .into_iter()
        .chain(limbs(false, self.shift))
        .chain(limbs(true, self.high_bits))
        .collect()
    }

    pub(super) fn bind_frames(
        &self,
        mut emit: impl FnMut(ProtocolSiteId, &[u8]) -> Result<()>,
        spans: &[GroupSpan],
        digit_sizes: &[usize; selector::BITS],
        maxima_len: usize,
    ) -> Result<()> {
        if self.rows.is_empty() || self.shift > 32 || self.high_bits > 62 {
            return Err("invalid shifted exponent layout".into());
        }
        let domains = self
            .columns()
            .into_iter()
            .filter(|(source, _)| !matches!(source, Source::Address | Source::Score))
            .map(|(source, _)| {
                Ok((
                    source,
                    if source.group(self.group) == MAXIMUM_GROUP {
                        maxima_len
                    } else {
                        operand_len(source.group(self.group), spans, digit_sizes)?
                    },
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut bytes = Vec::new();
        for value in [
            self.group,
            self.rows.len(),
            self.shift as usize,
            self.high_bits as usize,
            self.sentinel as usize,
        ] {
            append_word(&mut bytes, value);
        }
        emit(site(0, 0), &bytes)?;
        // Stream each schedule slice into the transcript with a bounded buffer.
        for (i, rows) in self.rows.chunks(4096).enumerate() {
            bytes.clear();
            for &row in rows {
                for &(source, limit) in &domains {
                    let start = source.cell(row, 0);
                    let end = source.cell(row, source.count() - 1);
                    if start >= limit || end >= limit {
                        return Err("shifted exponent operand outside commitment".into());
                    }
                    append_word(&mut bytes, start);
                }
            }
            emit(site(0, i + 1), &bytes)?;
        }
        Ok(())
    }

    pub(super) fn run<'a>(
        &'a self,
        channel: &mut impl SegmentChannel,
        stage: &mut u32,
        witness: Option<WitnessView<'_>>,
    ) -> Result<Vec<OpeningForm<'a>>> {
        let mut openings = Vec::new();
        let columns = self.columns();
        let one = columns.len();
        let shift = ext(scalar(1 << self.shift));
        let sentinel = ext(scalar(self.sentinel));
        let mut start = 0;
        while start < self.rows.len() {
            let live = self.rows.len() - start;
            let rounds = live.ilog2() as usize;
            let size = 1 << rounds;
            let anchor: Vec<E> = ext_challenges(channel, site(*stage, usize::MAX), rounds)?;
            let batch: E = ext_challenge(channel, site(*stage, usize::MAX - 1))?;
            let mut terms = vec![(E::one(), 0, one), (-E::one(), 1, one), (-shift, 2, one)];
            for (i, &(source, scale)) in columns.iter().enumerate().skip(3) {
                let scale = ext(scalar(scale));
                if matches!(source, Source::Digits { high: true, .. }) {
                    terms.push((batch * scale, i, 2));
                    terms.push((-(shift + batch * sentinel) * scale, i, one));
                } else {
                    terms.push((-scale, i, one));
                }
            }
            let load = |source: Source, i: usize| {
                let row = self.rows[start + i];
                let group = source.group(self.group);
                let view = witness.unwrap();
                match source {
                    Source::Maximum => ext(view.get(group, row.max)),
                    Source::Score => ext(view.get(group, start + i)),
                    Source::Address => {
                        ext(F::from_u64(u64::from(view.exponent_addresses[start + i])))
                    }
                    Source::Digits { count, .. } => {
                        let digits = &view.digits[selector::digit_width(group).unwrap()];
                        let start = source.cell(row, 0);
                        let value = (0..count).fold(0, |value, lane| {
                            value | (u64::from(digits.get(start + lane)) << (4 * lane))
                        });
                        ext(F::from_u64(value))
                    }
                }
            };
            let generators = columns
                .iter()
                .map(|&(source, _)| move |i| load(source, i))
                .collect::<Vec<_>>();
            let (point, terminal) = channel.reduce(
                *stage,
                0,
                &anchor,
                E::zero(),
                &terms,
                one + 1,
                witness.map(|_| {
                    generators
                        .iter()
                        .map(|load| Column::Generated(load))
                        .chain([Column::Constant(E::one())])
                        .collect()
                }),
            )?;
            if terminal[one] != E::one() {
                return Err("shifted exponent constant evaluation failed".into());
            }
            let weights: Rc<[E]> = equality(&point).into();
            for (&(source, _), value) in columns.iter().zip(terminal) {
                openings.push((
                    source.group(self.group),
                    &[][..],
                    Basis::Exponent {
                        rows: Arc::clone(&self.rows),
                        start,
                        weights: Rc::clone(&weights),
                        source,
                    },
                    value,
                ));
            }
            start += size;
            *stage += 1;
        }
        Ok(openings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    #[ignore = "measures the CPU exponent reduction at the full 1,024-token shape"]
    fn profile_shifted_exponent() -> Result<()> {
        let tokens = 1024;
        let heads = 16;
        let pairs = heads * tokens * (tokens + 1) / 2;
        let created = Instant::now();
        let mut entries = Vec::with_capacity(pairs);
        let mut dense = Vec::with_capacity(pairs + 1);
        let mut exponent_addresses = Vec::with_capacity(pairs);
        let mut digits: [selector::Digits; selector::BITS] = Default::default();
        let shift = 16;
        let high_bits = 24;
        let sentinel = 2048;
        dense.push(F::zero());
        for i in 0..pairs {
            let address = if i % 16 == 0 {
                sentinel
            } else {
                i as i64 % sentinel
            };
            let high = if address == sentinel {
                (i >> 3) as i64
            } else {
                0
            };
            let low = i as i64 & 0xffff;
            dense.push(scalar(-((address + high) * (1 << shift) + low)));
            exponent_addresses.push(address as u32);
            let low_start = digits[3].len();
            for lane in 0..4 {
                digits[3].push(((low >> (4 * lane)) & 15) as u8);
            }
            let high_start = digits[3].len();
            for lane in 0..6 {
                digits[3].push(((high >> (4 * lane)) & 15) as u8);
            }
            entries.push(Row {
                max: 0,
                low: low_start,
                low_tail: 0,
                high: high_start,
                high_tail: 0,
            });
        }
        let relation = Relation {
            group: 0,
            shift,
            high_bits,
            sentinel,
            rows: Arc::new(entries),
        };
        let metadata = relation.rows.capacity() * std::mem::size_of::<Row>();
        let physical = [dense];
        let spans = [GroupSpan {
            start: 0,
            len: physical[0].len(),
            shards: 1,
        }];
        let digit_sizes = std::array::from_fn(|i| digits[i].len());
        let view = WitnessView {
            virtual_outputs: &[],
            physical: &physical,
            digits: &digits,
            exponent_addresses: &exponent_addresses,
            causal_scores: &physical[0][1..],
            spans: &spans,
            projection_outputs: &[],
            silu_addresses: &[],
            maxima: &[],
            exponent_table: &[],
        };
        eprintln!(
            "exponent rows={pairs} metadata_bytes={metadata} fixture_s={:.3}",
            created.elapsed().as_secs_f64()
        );
        let mut prover = new_prover_channel(b"qwen-exponent-profile");
        let start = Instant::now();
        relation.bind_frames(
            |site, bytes| Ok(akita_transcript::public_bytes(&mut prover, site, bytes)?),
            &spans,
            &digit_sizes,
            0,
        )?;
        let binding = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let opens = relation.run(&mut prover, &mut 1, Some(view))?;
        let proving = start.elapsed().as_secs_f64();
        let proof = prover.proof();
        let mut verifier = new_verifier_channel(b"qwen-exponent-profile", &proof);
        relation.bind_frames(
            |site, bytes| Ok(akita_transcript::public_bytes(&mut verifier, site, bytes)?),
            &spans,
            &digit_sizes,
            0,
        )?;
        let verified = relation.run(&mut verifier, &mut 1, None)?;
        verifier.check_eof()?;
        for ((_, _, _, left), (group, indices, basis, right)) in opens.iter().zip(verified) {
            let mut expected = E::zero();
            basis.visit(indices, 0..basis.len(indices), E::one(), |cell, weight| {
                let value = if group == ADDRESS_GROUP {
                    F::from_u64(u64::from(exponent_addresses[cell]))
                } else {
                    view.get(group, cell)
                };
                expected += weight.mul_base(value);
            });
            assert_eq!(*left, right);
            assert_eq!(expected, right);
        }
        eprintln!(
            "exponent bind_s={binding:.3} reduction_s={proving:.3} reduction_bytes={}",
            proof.len()
        );
        Ok(())
    }
}
