//! Direct handoff from the Q10 SiLU gate to its public-table Shout proof.
use super::*;
use shout::Lookup;

pub struct Gate {
    pub(super) product_shift: u32,
    pub(super) lookup: Lookup,
    // Input, multiplier, overflow magnitude, rounding remainder, quotient.
    pub(super) sources: [(usize, usize); 5],
    pub(super) activation: Option<(usize, usize)>,
}

impl Gate {
    pub(super) fn bind(
        &self,
        bytes: &mut Vec<u8>,
        spans: &[GroupSpan],
        digit_sizes: &[usize; selector::BITS],
        outputs: &[projection::OutputDigits],
    ) -> Result<()> {
        self.lookup.validate(0)?;
        let rows = self.lookup.direct_rows;
        if rows == 0 || !matches!(self.lookup.table.len(), 513 | 32769) {
            return Err("invalid SiLU lookup domain".into());
        }
        append_word(bytes, rows);
        let normal_shift = ((self.lookup.table.len() - 1) / 32).ilog2();
        if self.product_shift != normal_shift {
            append_word(bytes, self.product_shift as usize);
        }
        for &value in &self.lookup.table {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.push(u8::from(self.activation.is_some()));
        for &(group, start) in self.sources.iter().chain(self.activation.iter()) {
            let len = operand_len_with_outputs(group, spans, digit_sizes, outputs)?;
            if start.checked_add(rows).is_none_or(|end| end > len) {
                return Err("SiLU input outside operand domain".into());
            }
            append_word(bytes, group);
            append_word(bytes, start);
        }
        Ok(())
    }

    pub(super) fn run(
        &self,
        channel: &mut impl SegmentChannel,
        stage: u32,
        witness: Option<WitnessView<'_>>,
    ) -> Result<(Vec<OpeningForm<'_>>, Vec<selector::Form>)> {
        const INPUT: usize = 0;
        const MULTIPLIER: usize = 1;
        const MAGNITUDE: usize = 2;
        const REMAINDER: usize = 3;
        const QUOTIENT: usize = 4;
        const ADDRESS: usize = 5;
        const TABLE_VALUE: usize = 6;
        const ACTIVE: usize = 7;
        const ACTIVATION: usize = 8;

        let live = self.lookup.rows();
        let vars = live.next_power_of_two().ilog2() as usize;
        let anchor = ext_challenges(channel, site(stage, usize::MAX), vars)?;
        let mix: Vec<E> = ext_challenges(
            channel,
            site(stage, usize::MAX - 1),
            3 + usize::from(self.activation.is_some()),
        )?;
        let c = ((self.lookup.table.len() - 1) / 2) as i64;
        let scale = 1i64 << self.product_shift;
        let denominator = 2 * c;
        let mut terms = Vec::new();
        let mut term = |relation: usize, coefficient, a, b, third| {
            terms.push((mix[relation] * ext(scalar(coefficient)), a, b, third));
        };
        // A positive overflow is possible only at an endpoint of the public table.
        term(0, c, ADDRESS, ACTIVE, None);
        term(0, -c, INPUT, ACTIVE, None);
        term(0, -c * c, ACTIVE, ACTIVE, None);
        term(0, 1, ADDRESS, MAGNITUDE, None);
        term(0, -c, MAGNITUDE, ACTIVE, None);
        term(1, 1, MAGNITUDE, ADDRESS, Some(ADDRESS));
        term(1, -denominator, MAGNITUDE, ADDRESS, None);
        // Scaling by 2*C avoids division; address*magnitude contributes
        // exactly the upper overflow after that scaling.
        term(2, denominator, TABLE_VALUE, MULTIPLIER, None);
        term(2, 1, ADDRESS, MAGNITUDE, Some(MULTIPLIER));
        term(2, -denominator * scale, QUOTIENT, ACTIVE, None);
        term(2, -denominator, REMAINDER, ACTIVE, None);
        term(2, denominator * (scale / 2), ACTIVE, ACTIVE, None);
        if self.activation.is_some() {
            term(3, denominator, ACTIVATION, ACTIVE, None);
            term(3, -denominator, TABLE_VALUE, ACTIVE, None);
            term(3, -1, ADDRESS, MAGNITUDE, None);
        }

        let key = |row| witness.unwrap().silu_addresses[row] as usize;
        let address = |row| ext(F::from_u64(key(row) as u64));
        let value = |row| ext(scalar(self.lookup.table[key(row)]));
        let read = |group, start| move |row| ext(witness.unwrap().get(group, start + row));
        // Generated columns expose a public zero suffix to the sumcheck.
        let zero_pad = |read: &dyn Fn(usize) -> E, row| {
            if row < live {
                read(row)
            } else {
                E::zero()
            }
        };
        let sources = self.sources.map(|(group, start)| read(group, start));
        let source_reads = sources
            .each_ref()
            .map(|source| move |row| zero_pad(source, row));
        let address = |row| zero_pad(&address, row);
        let value = |row| zero_pad(&value, row);
        let activation = |row| {
            zero_pad(
                &|row| {
                    let (group, start) = self.activation.unwrap();
                    read(group, start)(row)
                },
                row,
            )
        };
        let columns = witness.map(|_| {
            let mut columns: Vec<_> = source_reads
                .iter()
                .map(|source| Column::Generated(source))
                .collect();
            columns.extend([
                Column::Generated(&address),
                Column::Generated(&value),
                Column::Prefix {
                    live,
                    value: E::one(),
                    tail: E::zero(),
                },
            ]);
            if self.activation.is_some() {
                columns.push(Column::Generated(&activation));
            }
            columns
        });
        let (point, values) = channel.reduce_cubic(
            stage,
            0,
            &anchor,
            &terms,
            8 + usize::from(self.activation.is_some()),
            columns,
        )?;
        if values[ACTIVE] != selector::prefix_weight(live, &point) {
            return Err("invalid SiLU live-row mask".into());
        }
        let weights: Rc<[E]> = equality(&point).into();
        let mut claims = Vec::new();
        for (i, &(group, start)) in self
            .sources
            .iter()
            .chain(self.activation.iter())
            .enumerate()
        {
            claims.push((
                group,
                &[][..],
                Basis::Contiguous {
                    start,
                    live,
                    weights: Rc::clone(&weights),
                },
                values[if i < self.sources.len() {
                    i
                } else {
                    ACTIVATION
                }],
            ));
        }
        let (_, reads) = self.lookup.run_at(
            channel,
            stage + 1,
            witness,
            point,
            Some([values[ADDRESS], values[TABLE_VALUE]]),
        )?;
        Ok((claims, reads))
    }
}
