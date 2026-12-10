//! Direct handoff from the Q10 SiLU gate to its public-table Shout proof.
use super::*;
use qwen::{Q, SILU_LIMIT};
use shout::Lookup;

pub struct Gate {
    pub(super) lookup: Lookup,
    // Input, multiplier, lower/upper excess, rounding remainder, quotient.
    pub(super) sources: [(usize, usize); 6],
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
        if rows == 0 || self.lookup.table.len() != 2 * SILU_LIMIT as usize + 1 {
            return Err("invalid SiLU lookup domain".into());
        }
        append_word(bytes, rows);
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
        const LOWER: usize = 2;
        const UPPER: usize = 3;
        const REMAINDER: usize = 4;
        const QUOTIENT: usize = 5;
        const ADDRESS: usize = 6;
        const TABLE_VALUE: usize = 7;
        const ACTIVE: usize = 8;
        const ACTIVATION: usize = 9;

        let live = self.lookup.rows();
        let vars = live.next_power_of_two().ilog2() as usize;
        let anchor = ext_challenges(channel, site(stage, usize::MAX), vars)?;
        let mix: Vec<E> = ext_challenges(
            channel,
            site(stage, usize::MAX - 1),
            4 + usize::from(self.activation.is_some()),
        )?;
        let mut terms = Vec::new();
        let mut term = |relation, coefficient, a, b| {
            terms.push((mix[relation] * ext(scalar(coefficient)), a, b));
        };
        // Address = clipped input + limit. Shout proves it is in [0, 2*limit].
        // Nonnegative excess may be used only at its corresponding endpoint.
        term(0, 1, ADDRESS, ACTIVE);
        term(0, -1, INPUT, ACTIVE);
        term(0, -1, LOWER, ACTIVE);
        term(0, 1, UPPER, ACTIVE);
        term(0, -SILU_LIMIT as i64, ACTIVE, ACTIVE);
        term(1, 1, LOWER, ADDRESS);
        term(2, (2 * SILU_LIMIT) as i64, UPPER, ACTIVE);
        term(2, -1, UPPER, ADDRESS);
        term(3, 1, TABLE_VALUE, MULTIPLIER);
        term(3, 1, UPPER, MULTIPLIER);
        term(3, -(Q as i64), QUOTIENT, ACTIVE);
        term(3, -1, REMAINDER, ACTIVE);
        term(3, (Q / 2) as i64, ACTIVE, ACTIVE);
        if self.activation.is_some() {
            term(4, 1, ACTIVATION, ACTIVE);
            term(4, -1, TABLE_VALUE, ACTIVE);
            term(4, -1, UPPER, ACTIVE);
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
        let (point, values) = channel.reduce(
            stage,
            0,
            &anchor,
            E::zero(),
            &terms,
            9 + usize::from(self.activation.is_some()),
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
