// I0174. Hold one copy of each public factor per layer. The verifier
// receives every sumcheck message and only needs the factors at the end.
#[derive(Default)]
struct Factors {
    times: Vec<Vec<E>>,
    cols: Vec<Vec<E>>,
    terms: Vec<(usize, usize, usize, E, bool)>,
    rotation: Option<(usize, usize)>,
    compare: bool,
}
type Rotations = Vec<(Vec<E>, Vec<E>, E)>;
impl Factors {
    fn index(v: &mut Vec<Vec<E>>, x: &[E]) -> usize {
        if let Some(i) = v.iter().rposition(|w| w == x) {
            return i;
        }
        v.push(x.to_vec());
        v.len() - 1
    }
    fn record(&mut self, j: usize, k: E, time: &[E], col: &[E], scale: bool) {
        let i = Self::index(&mut self.times, time);
        let h = Self::index(&mut self.cols, col);
        self.terms.push((j, i, h, k, scale));
    }
    fn rotation(&mut self, time: &[E], col: &[E]) {
        if self.rotation.is_none() {
            self.rotation = Some((Self::index(&mut self.times, time), Self::index(&mut self.cols, col)));
        }
    }
}
// Project the two halves of each signed rotation together. The public
// trigonometric coefficients are at most 16 in magnitude. Both time
// weights are needed entry by entry before reduction in the field.
fn projected_rotation(trig: &[i64], time: &[E], col: &[E], a: &[E], c: &[E]) -> E {
    let mut rows = [[0i128; 2]; D];
    for (i, (&x, &y)) in time.iter().zip(a).enumerate() {
        let weight = coordinates(x * y);
        for (j, t) in rows.iter_mut().enumerate() {
            let ix = (j / (D / 2) * time.len() + i) * (D / 2) + j % (D / 2);
            accumulate(t, weight, trig[ix]);
        }
    }
    let mut value = E::zero();
    for j in 0..D / 2 {
        let k = j + D / 2;
        let cosine = finish_wide(rows[j]);
        let sine = finish_wide(rows[k]);
        value += cosine * (col[j] * c[j] + col[k] * c[k]) + sine * (col[j] * c[k] - col[k] * c[j]);
    }
    value
}

impl Book {
    pub(super) fn terminal(t: usize, compare: bool) -> Self {
        let mut b = Self::new(t);
        b.factors = Some(Factors {
            compare,
            ..Default::default()
        });
        b
    }
    fn terminal_only(&self) -> bool {
        self.factors.as_ref().is_some_and(|v| !v.compare)
    }
    fn arrive(
        &mut self,
        time: &[E],
        col: &[E],
        trig: &[i64],
        seen: &mut Rotations,
        counts: &mut [usize; 3],
    ) -> Result<()> {
        let Some(f) = self.factors.take() else { return Ok(()) };
        let (i, h) = f.rotation.ok_or("missing rotation")?;
        let (t, c) = (&f.times[i], &f.cols[h]);
        let rot = match seen.iter().find(|(a, b, _)| a == t && b == c) {
            Some(v) => v.2,
            None => {
                let r = projected_rotation(trig, time, col, t, c);
                seen.push((t.clone(), c.clone(), r));
                r
            }
        };
        if f.compare && self.trig != [rot] {
            return Err("rotation projection".into());
        }
        self.trig = vec![rot];
        counts[0] += f.terms.len();
        counts[1] += f.times.len();
        counts[2] += f.cols.len();
        let times = f.times.iter().map(|x| dot(time, x)).collect::<Vec<_>>();
        let cols = f.cols.iter().map(|x| dot(col, x)).collect::<Vec<_>>();
        let mut linear = [E::zero(); U];
        let mut scaled = [None; Y];
        for (j, t, h, w, scale) in f.terms {
            if scale {
                if j >= Y || scaled[j].replace(w * cols[h]).is_some() {
                    return Err("duplicate scale".into());
                }
            } else {
                linear[j] += w * times[t] * cols[h];
            }
        }
        for (j, q) in self.forms[..U].iter_mut().enumerate() {
            let scale = scaled.get(j).copied().flatten();
            if f.compare {
                let mut expected = E::zero();
                let mut norm = None;
                for (i, v) in q.lin.iter().enumerate() {
                    if q.norm == Some(i) {
                        norm = Some(v.col[0]);
                    } else {
                        expected += v.at(0, 0);
                    }
                }
                if expected != linear[j] || norm != scale {
                    return Err("linear projection".into());
                }
            }
            q.lin = vec![Term {
                time: vec![E::one()],
                col: vec![linear[j]],
            }];
            q.norm = scale.map(|x| {
                q.lin.push(Term {
                    time: vec![],
                    col: vec![x],
                });
                1
            });
        }
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn paired_rotation() {
    let gen = |i: usize| E::new(F::from_u64(i as u64 * 13 + 1), F::from_u64(i as u64 * 5 + 2));
    for t in [64usize, 256, 1024] {
        let y = (0..7 + t.ilog2() as usize).map(gen).collect::<Vec<_>>();
        let co = sc::equality(&y[..7]);
        let ti = sc::equality(&y[7..]);
        let a = (0..t).map(|i| gen(i + 223)).collect::<Vec<_>>();
        let c = (0..D).map(|j| gen(j + 97)).collect::<Vec<_>>();
        let trig = (0..D * t).map(|i| ((i * 19 + 3) % 33) as i64 - 16).collect::<Vec<_>>();
        let mut v = Vec::with_capacity(t * D);
        for (i, &u) in a.iter().enumerate() {
            for k in 0..D {
                let ix = i * 64 + k % 64;
                let si = trig[ix + t * 64] * if k < 64 { 1 } else { -1 };
                v.push(u * (c[k] * el(trig[ix]) + c[k ^ 64] * el(si)));
            }
        }
        for x in &y {
            fold(&mut v, *x);
        }
        assert_eq!(v, [projected_rotation(&trig, &ti, &co, &a, &c)]);
        let (mut unit_t, mut unit_c) = (vec![E::zero(); t], vec![E::zero(); D]);
        unit_t[t - 1] = E::one();
        unit_c[D - 1] = E::one();
        let k = t * 64 - 1;
        assert_eq!(
            projected_rotation(&trig, &unit_t, &unit_c, &a, &c),
            a[t - 1] * (c[D - 1] * el(trig[k]) - c[63] * el(trig[k + t * 64]))
        );
    }
}
