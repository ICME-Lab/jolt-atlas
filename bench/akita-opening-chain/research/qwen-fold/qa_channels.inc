// I0160. During the seven channel rounds, each ordinary linear form
// only needs a single time contraction. The normalized heads share one
// rotary coefficient table, so contract heads for that term instead.
fn channel_product(msg: &mut [E; 3], a: &[E], b: &[E]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len() % 2, 0);
    for (x, y) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
        msg[0] += x[0] * y[0];
        msg[1] += (twice(x[1]) - x[0]) * (twice(y[1]) - y[0]);
    }
}

impl Book {
    fn project_energy(&mut self, l: &Layer, t: usize) -> std::result::Result<(), &'static str> {
        let mut gram = EnergyWindow::new();
        for j in 0..Y {
            let f = &self.forms[j];
            if f.square.len() != t || f.rot != E::zero() || f.lin.iter().any(|a| a.col.len() != D || a.time.len() != t)
            {
                return Err("unexpected raw energy reader");
            }
            let x = l.full(t, j);
            gram.square::<D>(&x, f.square.iter().copied());
            for a in &f.lin {
                gram.linear::<D>(&x, a.time.iter().copied(), |k| a.col[k]);
            }
        }
        self.window = Some(gram);
        Ok(())
    }

    fn project_channels(&mut self, l: &Layer, t: usize) -> std::result::Result<(), &'static str> {
        // A full signed word, including its correction, has magnitude
        // below 2^23. F0797–F0799 apply at all three contraction lengths.
        let mut heads = vec![[0i128; 2]; t * D];
        for j in Y..U {
            let f = &mut self.forms[j];
            if !f.square.is_empty()
                || (j >= A && f.rot != E::zero())
                || f.lin.is_empty()
                || f.lin.iter().any(|w| w.time.len() != t || w.col.len() != D)
            {
                return Err("unexpected linear channel form");
            }
            let full = l.full(t, j);
            if j < A {
                let scale = coordinates(f.rot);
                for (sum, &word) in heads.iter_mut().zip(&full) {
                    accumulate(sum, scale, i64::from(word));
                }
            }
            // Each contiguous D-vector folds independently down to
            // length one. Keep the public coefficients for the time axis.
            f.folded.reserve_exact(f.lin.len() * D);
            for w in &f.lin {
                let mut sums = [[0i128; 2]; D];
                for (&mass, row) in w.time.iter().zip(full.chunks_exact(D)) {
                    let a = coordinates(mass);
                    for (sum, &word) in sums.iter_mut().zip(row) {
                        accumulate(sum, a, i64::from(word));
                    }
                }
                f.folded.extend(sums.into_iter().map(finish_wide));
            }
        }
        self.head_mix = heads.into_iter().map(finish_wide).collect();
        Ok(())
    }

    fn time_rows(&mut self, l: &Layer, t: usize, eq: &[[u64; 2]]) {
        debug_assert_eq!(eq.len(), D);
        // The channel point has just become known. Time challenges have
        // not started. Restore one time vector per original linear plane.
        self.head_mix = Vec::new();
        for j in Y..U {
            self.forms[j].folded = l
                .full(t, j)
                .chunks_exact(D)
                .map(|row| {
                    let mut v = [0i128; 2];
                    for (&word, &weight) in row.iter().zip(eq) {
                        accumulate(&mut v, weight, i64::from(word));
                    }
                    finish_wide(v)
                })
                .collect();
        }
    }
}

#[cfg(test)]
mod channel_tests {
    use super::*;

    fn e(i: usize) -> E {
        E::new(scalar(67 * i as i64 - 251), scalar(97 - 43 * i as i64))
    }
    #[test]
    fn full_channel_switch() -> Result<()> {
        let t = 64;
        let n = t * D;
        let mut l = Layer::new(vec![]);
        let words = (0..(U + t / 16) * n)
            .map(|i| match i % 7 {
                0 => i16::MAX,
                1 => i16::MIN,
                _ => (i * 1019 + 7) as i16,
            })
            .collect::<Vec<_>>();
        l.words = Arc::new(words);
        for j in Y..U {
            if !(A..ROT).contains(&j) {
                l.high[j] = vec![255, 1 << 8 | 1, ((n as u32 - 1) << 8) | 131];
            }
        }
        let make = || {
            let mut b = Book::new(t);
            b.trig = (0..n).map(|i| e((i * i + 371) % 3457)).collect();
            for j in 0..U {
                if j < Y {
                    b.forms[j].square = (0..t).map(|i| e(i + j)).collect()
                }
                if (Y..A).contains(&j) {
                    b.forms[j].rot = e(j)
                }
                for m in 0..1 + j % 6 {
                    let row = (0..t).map(|i| e(i + 17 * m + j)).collect::<Vec<_>>();
                    let col = (0..D).map(|i| e(i * i + 11 * m + j)).collect::<Vec<_>>();
                    b.add(j, e(m + 2 * j), &row, &col);
                }
            }
            for j in 0..2 {
                let x: Vec<_> = (0..bits(8 * t * t)).map(|i| e(157 * j + i)).collect();
                b.quotient(t, &x, e(347 + j));
            }
            b
        };
        let (mut original, mut cut) = (make(), make());
        original.project_planes(&l, t)?;
        cut.project_planes(&l, t)?;
        cut.project_channels(&l, t)?;
        cut.project_energy(&l, t)?;
        let mut pt = vec![];
        let mut eq = vec![E::one()];
        for k in 0..bits(n) {
            assert_eq!(original.message(&l, t, k, &eq), cut.message(&l, t, k, &eq));
            let p = match k {
                0 | 8 => E::zero(),
                3 | 7 => E::one(),
                _ => e(391 + k),
            };
            pt.push(p);
            if k <= 2 {
                eq = sc::equality(&pt)
            }
            original.advance(&l, t, k, &eq, p);
            cut.advance(&l, t, k, &eq, p);
            if k == 6 {
                let w = sc::equality(&pt).into_iter().map(coordinates).collect::<Vec<_>>();
                cut.time_rows(&l, t, &w);
            }
            if k >= 2 {
                for j in 0..Y {
                    assert_eq!(original.forms[j].folded, cut.forms[j].folded);
                }
            }
            if k >= 6 {
                for j in Y..U {
                    assert_eq!(original.forms[j].folded, cut.forms[j].folded);
                }
            }
        }
        let mut invalid = make();
        invalid.forms[Y].square.push(E::one());
        assert!(invalid.project_channels(&l, t).is_err());
        Ok(())
    }
}
