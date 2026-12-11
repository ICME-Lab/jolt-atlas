//! Q10 attention output claims reduced through one weighted-value contraction per head.
use super::*;
use akita_transcript::ext_challenge;

pub struct Head {
    pub(super) tokens: usize,
    pub(super) width: usize,
    pub(super) exponent_start: usize,
    pub(super) window: scores::Window,
    pub(super) value_group: usize,
    pub(super) values: Vec<Option<usize>>,
    pub(super) denominator: usize,
    pub(super) rounded: [usize; 3],
    pub(super) start: usize,
}

impl Head {
    pub(super) fn bind(
        &self,
        bytes: &mut Vec<u8>,
        spans: &[GroupSpan],
        outputs: &[projection::OutputDigits],
        exponent_len: usize,
    ) -> Result<()> {
        let n = self.tokens;
        let len = self
            .tokens
            .checked_mul(self.width)
            .ok_or("attention shape overflow")?;
        if self.width == 0
            || n == 0
            || self.values.len() != len
            || self
                .exponent_start
                .checked_add(self.window.pairs(n))
                .is_none_or(|end| end > exponent_len)
        {
            return Err("invalid virtual attention shape".into());
        }
        let limit =
            operand_len_with_outputs(self.value_group, spans, &[0; selector::BITS], outputs)?;
        for value in [
            n,
            self.width,
            self.exponent_start,
            self.value_group,
            self.denominator,
            self.start,
        ] {
            append_word(bytes, value);
        }
        if projection::OutputDigits::get(outputs, self.denominator)
            .is_none_or(|layout| layout.len != n)
        {
            return Err("invalid attention denominator layout".into());
        }
        for group in self.rounded {
            append_word(bytes, group);
            if projection::OutputDigits::get(outputs, group).is_none_or(|layout| {
                self.start
                    .checked_add(len)
                    .is_none_or(|end| end > layout.len)
            }) {
                return Err("invalid attention division layout".into());
            }
        }
        for cell in &self.values {
            append_word(
                bytes,
                cell.filter(|&i| i < limit)
                    .ok_or("attention value outside commitment")?,
            );
        }
        Ok(())
    }

    pub(super) fn run(
        &self,
        channel: &mut impl SegmentChannel,
        stage: u32,
        witness: Option<WitnessView<'_>>,
    ) -> Result<Vec<OpeningForm<'_>>> {
        let rows = self.tokens;
        let cols = self.width;
        let row_vars = rows.next_power_of_two().ilog2() as usize;
        let col_vars = cols.next_power_of_two().ilog2() as usize;
        let anchor = ext_challenges(channel, site(stage, 0), row_vars + col_vars)?;
        let (col_anchor, row_anchor) = anchor.split_at(col_vars);
        let row_weights = equality(row_anchor);
        let col_weights = equality(col_anchor);
        let mut operands = witness.map(|view| {
            let mut l = vec![E::zero(); 1 << row_vars];
            let mut r = vec![E::zero(); 1 << row_vars];
            let mut offset = self.exponent_start;
            for row in 0..rows {
                for key in self.window.keys(row) {
                    l[key] += row_weights[row].mul_base(view.get(EXPONENT_VALUE_GROUP, offset));
                    offset += 1;
                }
                for col in 0..cols {
                    r[row] += col_weights[col].mul_base(
                        view.get(self.value_group, self.values[row * cols + col].unwrap()),
                    );
                }
            }
            (l, r)
        });
        let sum = |values: &[E]| values.iter().copied().fold(E::zero(), |a, b| a + b);
        let mut values = operands.as_ref().map_or([E::zero(); 2], |(l, r)| {
            [
                l.iter().zip(r).fold(E::zero(), |sum, (&a, &b)| sum + a * b),
                sum(l),
            ]
        });
        exchange_extension_group::<F, E, _>(channel, site(stage, 1), &mut values)?;
        let gamma: E = ext_challenge(channel, site(stage, 2))?;
        let contraction = operands.take().map(|(l, mut r)| {
            for value in &mut r[..rows] {
                *value += gamma;
            }
            vec![Column::Dense(l), Column::Dense(r)]
        });
        let (key_point, factors) = channel.reduce(
            stage + 1,
            row_vars,
            &[],
            values[0] + gamma * values[1],
            &[(E::one(), 0, 1)],
            2,
            contraction,
        )?;
        let key_weights = equality(&key_point);
        let mut forms = vec![
            (
                EXPONENT_VALUE_GROUP,
                &[][..],
                Basis::Triangle {
                    start: self.exponent_start,
                    rows: row_weights[..rows].into(),
                    columns: key_weights[..rows].into(),
                    window: self.window,
                },
                factors[0],
            ),
            (
                self.value_group,
                self.values.as_slice(),
                Basis::Matrix {
                    rows: key_weights[..rows].into(),
                    columns: col_weights[..cols].into(),
                    offsets: None,
                },
                factors[1] - gamma * sum(&key_weights[..rows]),
            ),
            (
                self.denominator,
                &[][..],
                Basis::Contiguous {
                    start: 0,
                    live: rows,
                    weights: row_weights.into(),
                },
                values[1] - selector::prefix_weight(rows, row_anchor),
            ),
        ];

        // The denominator is represented by d - 1. On the live rows prove
        // 2*n = 2*d*q + rem - d and rem + slack = 2*d - 1.
        let k: E = ext_challenge(channel, site(stage + 2, usize::MAX))?;
        let two = ext(scalar(2));
        let one = E::one();
        let terms = [
            (two, 0, 1),
            (two, 4, 1),
            (one - k, 2, 4),
            (two * k - one, 0, 4),
            (k - one, 4, 4),
            (-k, 3, 4),
        ];
        let stride = cols.next_power_of_two();
        let at = |row, col, group| ext(witness.unwrap().get(group, self.start + row * cols + col));
        let denominators = witness.map(|view| {
            (0..rows)
                .map(|row| view.get(self.denominator, row))
                .collect::<Vec<_>>()
        });
        let d = |i| {
            if i / stride < rows && i % stride < cols {
                ext(denominators.as_ref().unwrap()[i / stride])
            } else {
                E::zero()
            }
        };
        let q = |i| {
            if i / stride < rows && i % stride < cols {
                at(i / stride, i % stride, self.rounded[0])
            } else {
                E::zero()
            }
        };
        let r = |i| {
            if i / stride < rows && i % stride < cols {
                at(i / stride, i % stride, self.rounded[1])
            } else {
                E::zero()
            }
        };
        let s = |i| {
            if i / stride < rows && i % stride < cols {
                at(i / stride, i % stride, self.rounded[2])
            } else {
                E::zero()
            }
        };
        let active = |i| {
            ext(F::from_u64(u64::from(
                i / stride < rows && i % stride < cols,
            )))
        };
        let (point, terminal) = channel.reduce(
            stage + 2,
            0,
            &anchor,
            two * values[0],
            &terms,
            5,
            witness.map(|_| {
                vec![
                    Column::Generated(&d),
                    Column::Generated(&q),
                    Column::Generated(&r),
                    Column::Generated(&s),
                    Column::Generated(&active),
                ]
            }),
        )?;
        let (col, row) = point.split_at(col_vars);
        let w_col = equality(col);
        let w_row: Rc<[E]> = equality(row)[..rows].into();
        let col_mass = selector::prefix_weight(cols, col);
        if terminal[4] != selector::prefix_weight(rows, row) * col_mass {
            return Err("invalid attention padding mask".into());
        }
        forms.push((
            self.denominator,
            &[][..],
            Basis::Contiguous {
                start: 0,
                live: rows,
                weights: w_row
                    .iter()
                    .map(|&w| w * col_mass)
                    .collect::<Vec<_>>()
                    .into(),
            },
            terminal[0],
        ));
        let w_col: Rc<[E]> = w_col[..cols].into();
        for (i, &group) in self.rounded.iter().enumerate() {
            forms.push((
                group,
                &[][..],
                Basis::Rectangle {
                    start: self.start,
                    rows: Rc::clone(&w_row),
                    columns: Rc::clone(&w_col),
                },
                terminal[i + 1],
            ));
        }
        Ok(forms)
    }
}
