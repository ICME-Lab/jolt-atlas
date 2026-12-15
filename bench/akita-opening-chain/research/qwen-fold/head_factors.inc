// I0197. Only the verifier with committed addresses can remove the
// per-head time vectors. The prover still needs individual numerators.
struct SharedRows {
    u: Vec<E>,
    sum: E,
    s: [E; 16],
    r: [E; 16],
    first: usize,
    mu: E,
}

fn sum_rows(a: &[E]) -> E {
    a.iter().copied().fold(E::zero(), |x, y| x + y)
}

impl Weighted {
    pub(super) fn shared() -> Self {
        let mut w = Self::new(0);
        w.shared = Some(Box::new(SharedRows {
            u: vec![],
            sum: E::zero(),
            s: [E::zero(); 16],
            r: [E::zero(); 16],
            first: 0,
            mu: E::zero(),
        }));
        w
    }
    pub(super) fn layout(&self, t: usize, book: &Book) -> Result<()> {
        if self
            .shared
            .as_ref()
            .is_some_and(|r| r.u.len() != t || book.address.is_none() || !book.terminal_only())
        {
            return Err("incomplete shared time weights".into());
        }
        Ok(())
    }
}

impl SharedRows {
    fn capture(&mut self, a: &[E], real: usize) {
        self.u = a.to_vec();
        self.u[real..].fill(E::zero());
        self.sum = sum_rows(&self.u);
    }
    fn omitted(&self, book: &mut Book, peak: E, col: &[E]) {
        let mut tail = self.u.clone();
        tail[..self.u.len() / 2].fill(E::zero());
        book.goal -= peak * sum_rows(&self.r) * sum_rows(&tail);
        for h in 0..16 {
            book.add(OUT + h, -peak * self.s[h], &tail, col);
        }
    }
    fn authenticate(&self, book: &mut Book, f: &Rect, a: E, col: &[E]) {
        let pull = f.pull(&[], &self.u);
        let out = self.u.iter().zip(&f.mass).map(|(&u, &m)| u * m).collect::<Vec<_>>();
        let sum = sum_rows(&out);
        let pad = self.mu * sum_rows(&f.mass[self.first..]);
        for k in 0..8 {
            let mut gain = E::zero();
            for h in 2 * k..2 * k + 2 {
                let z = a * f.g[h];
                book.goal -= z * (self.r[h] * sum + pad);
                let m = z * self.s[h];
                book.add(OUT + h, -m, &out, col);
                gain += m;
            }
            book.add(V + k, gain, &pull, col);
        }
    }
    fn terminal(&self, pick: &Pick, peak: E, w: &[E], a: &[E], b: &[E]) -> [E; 4] {
        let t = w.len();
        let (f, beta) = pick.frac.as_ref().unwrap();
        let mut z = [E::zero(); 4];
        for i in 0..t {
            let c = w[i] * pick.time[i];
            z[0] += c * pick.score.mass[i];
            if i >= t / 2 {
                z[1] += c * pick.score.a[t - 1 - i];
                let d = w[i] * self.u[i];
                z[2] += d;
                z[3] += d * f.a[t - 1 - i];
            }
        }
        let (mut k, mut v, mut g) = (E::zero(), E::zero(), E::zero());
        for h in 0..16 {
            let j = a[h] * b[h];
            k += j * pick.gain[h];
            let p = j * self.s[h];
            v += p;
            g += p * f.g[h];
        }
        [k * z[0], k * z[1], peak * v * z[2], -*beta * g * z[3]]
    }
}

#[test]
fn shared_reads_against_dense_terms() -> Result<()> {
    let e = |i: usize| E::new(scalar(i as i64 * 17 - 2), scalar(8 - i as i64 * 3));
    for t in [2, 8, 64, 256, 1024] {
        let rect = |start: usize| {
            Rect::new(
                t,
                &(0..bits(8 * t * t))
                    .map(|j| match (j + start) % 7 {
                        0 => E::zero(),
                        1 => E::one(),
                        _ => e(j + start),
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let pick = Pick {
            score: rect(3),
            gain: std::array::from_fn(e),
            col: vec![],
            time: (0..t).map(|i| e(i + 31)).collect(),
            frac: Some((rect(6), e(121))),
        };
        let (f, beta) = pick.frac.as_ref().unwrap();
        let w = (0..t).map(|i| e(2 * i + 9)).collect::<Vec<_>>();
        let a = (0..16).map(|i| e(6 * i)).collect::<Vec<_>>();
        let b = (0..16).map(|i| e(3 * i + 11)).collect::<Vec<_>>();
        let peak = el(127);
        let x = [e(0), e(2)];
        let z = [e(42), e(7)];
        for (rows, first) in [(0, 0), (1, 0), (t / 2, t / 2), (t - 1, t - 1), (t, t)] {
            let mut table = Weighted::shared();
            let mut book = Book::new(t);
            assert!(table.layout(t, &book).is_err());
            let tab = table.shared.as_mut().unwrap();
            tab.capture(&pick.time, rows);
            tab.mu = e(89);
            tab.first = first;
            let mut dense = Weighted::new(t);
            let mut expected = [E::zero(); 4];
            let mut target = E::zero();
            for h in 0..16 {
                let alpha = e(35 + h);
                let gamma = if h % 3 == 0 { alpha } else { e(7 * h + 3) };
                tab.s[h] = twice(alpha - gamma);
                tab.r[h] = alpha + gamma;
                let mut constant = E::zero();
                for i in 0..t {
                    let u = if i < rows { pick.time[i] } else { E::zero() };
                    let at = h * t + i;
                    dense.s[at] = twice(alpha * u) - twice(gamma * u);
                    let r = alpha * u + gamma * u;
                    if i >= t / 2 {
                        target -= peak * r;
                    }
                    dense.r[at] = if i >= first { r + tab.mu } else { r };
                    constant += dense.r[at] * f.mass[i];
                    let source = pick.factors(&dense, peak, h, i);
                    for j in 0..4 {
                        expected[j] += w[i] * a[h] * b[h] * source[j];
                    }
                }
                target -= *beta * f.g[h] * constant;
            }
            assert_eq!(tab.terminal(&pick, peak, &w, &a, &b), expected);
            tab.omitted(&mut book, peak, &x);
            tab.authenticate(&mut book, f, *beta, &x);
            assert_eq!(book.goal, target);
            let at = |j: usize| {
                book.forms[j]
                    .lin
                    .iter()
                    .fold(E::zero(), |v, p| v + dot(&p.time, &w) * dot(&p.col, &z))
            };
            let mut value = [E::zero(); 8];
            for h in 0..16 {
                let s = dense.rows(h).0;
                let k = *beta * f.g[h];
                value[h / 2] += k * dot(&w, &f.pull(&[], s)) * dot(&x, &z);
                let mut out = E::zero();
                for i in 0..t {
                    let r = if i >= t / 2 { peak } else { E::zero() };
                    out -= w[i] * s[i] * (k * f.mass[i] + r);
                }
                assert_eq!(at(OUT + h), out * dot(&x, &z));
            }
            for j in 0..8 {
                assert_eq!(at(V + j), value[j]);
            }
        }
    }
    Ok(())
}
