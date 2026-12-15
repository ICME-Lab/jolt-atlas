// I0204. Price neither a new PCS table nor a separate opening.
// The two terminal linear forms share the channel point. Before the
// time rounds, the existing residual prover has restored both tables.
struct CoverRead {
    reps: Vec<bool>,
    channel: Vec<E>,
    first: Vec<E>,
    last: Vec<[E; 2]>,
    end: [E; 2],
}

impl State {
    pub(super) fn exceptions(
        &mut self,
        ch: &mut impl ProofChannel,
        h: &cover::Evidence,
        a: &[E],
        b: &[E],
    ) -> Result<E> {
        if self.rows != K || self.bits != 20 || self.start != cover::PROMPT - 1 || self.cover.is_some() {
            return Err("cover residual layout".into());
        }
        let start = Instant::now();
        let prover = self.private.is_some();
        let mut reps = vec![false; K];
        for &j in &h.head.reps {
            reps[self.start + j] = true;
        }
        let mut first = vec![E::zero(); K];
        for (&c, &id) in a.iter().zip(&h.ids) {
            first[h.known.slot[id]] += c;
        }
        let mut v = vec![E::zero(); K];
        for i in h.other() {
            v[self.start + i] = b[self.start + i];
        }
        let mut projected = Vec::new();
        let mut f = E::zero();
        if prover {
            projected = self.layers[0].projection(0, &first);
            f = dot(&projected, &self.layers[STAGES - 1].projection(1, &v));
        }
        exchange_extension_group::<F, E, _>(ch, site(18010, 0), std::slice::from_mut(&mut f))?;
        // The hints, linked state, assignment and short score are now fixed.
        let n = h.used.iter().filter(|&&x| x).count() + h.other().count();
        let mix = ext_challenges::<E, _>(ch, site(18010, 1), n)?;
        let mut coins = mix.into_iter();
        let mut goal = f;
        let mut s = vec![E::zero(); K];
        let mut t = vec![E::zero(); K];
        let mut owner = (0..K).collect::<Vec<_>>();
        for (i, &live) in h.used.iter().enumerate() {
            if live {
                let w = coins.next().ok_or("cover diagonal")?;
                s[self.start + i] = w;
                goal += w * el(h.energy[i]);
            }
        }
        for i in h.other() {
            let w = coins.next().ok_or("cover cross")?;
            t[self.start + i] = w;
            goal += w * el(h.cross[i]);
            owner[self.start + i] = self.start + h.owner[i];
        }
        let mut data = vec![];
        if prover {
            let x = self.layers[STAGES - 1].full(1).collect::<Vec<_>>();
            data = vec![[E::zero(); 2]; K * K];
            data.par_chunks_exact_mut(K).enumerate().for_each(|(i, row)| {
                for (k, w) in row.iter_mut().enumerate() {
                    let y = el(i64::from(x[i * K + k]));
                    let other = el(i64::from(x[owner[i] * K + k]));
                    *w = [y, s[i] * y + t[i] * other + v[i] * projected[k]];
                }
            });
        }
        let mut u = Vec::new();
        for k in 0..self.bits {
            let mul = |v: [E; 2]| v[0] * v[1];
            let mut msg = data
                .par_chunks_exact(2)
                .with_min_len(1024)
                .map(|z| [mul(z[0]), mul(sample(z[0], z[1]))])
                .reduce(|| [E::zero(); 2], plus);
            let r = sc::round(ch, 18011, k, &mut msg, &mut goal)?;
            if prover {
                // Fold adjacent pairs in place. The destinations are all
                // behind the next input, including at the final pair.
                for j in 0..data.len() / 2 {
                    data[j] = line(data[2 * j], data[2 * j + 1], r);
                }
                data.truncate(data.len() / 2);
            }
            u.push(r);
        }
        let mut end = data.first().copied().unwrap_or([E::zero(); 2]);
        exchange_extension_group::<F, E, _>(ch, site(18012, 0), &mut end)?;
        if end[0] * end[1] != goal {
            return Err("exception or cover Gram product".into());
        }
        let channel = sc::equality(&u[..10]);
        let time = sc::equality(&u[10..]);
        let mut last = time.iter().map(|&w| [w, E::zero()]).collect::<Vec<_>>();
        for i in 0..K {
            last[i][1] += time[i] * s[i];
            last[owner[i]][1] += time[i] * t[i];
        }
        let bv = dot(&time, &v);
        for w in &mut first {
            *w *= bv;
        }
        self.cover = Some(CoverRead {
            reps,
            channel,
            first,
            last,
            end,
        });
        if std::env::var_os("AKITA_PHASES").is_some() {
            eprintln!(
                "cover Gram {n} short {} labels {} ns {}",
                h.other().count(),
                h.ids.len(),
                start.elapsed().as_nanos()
            );
        }
        Ok(f)
    }

    fn active_head(&self, i: usize) -> bool {
        i >= self.start && self.head.is_empty() && self.cover.as_ref().is_none_or(|r| r.reps[i])
    }
}

struct CoverFold {
    channel: Vec<E>,
    first: Vec<E>,
    last: Vec<E>,
    columns: Vec<E>,
}

impl CoverRead {
    fn begin(&self, s: &State, ch: &mut impl ProofChannel, goal: &mut E) -> Result<CoverFold> {
        let m = ext_challenges::<E, _>(ch, site(18013, 0), 2)?;
        *goal += dot(&self.end, &m);
        let first = self.first.iter().map(|&p| m[1] * p).collect::<Vec<_>>();
        let last = self.last.iter().map(|p| dot(p, &m)).collect::<Vec<_>>();
        let mut columns = Vec::new();
        if s.private.is_some() {
            columns = s.layers[0].projection(0, &first);
            for (x, y) in columns.iter_mut().zip(s.layers[STAGES - 1].projection(1, &last)) {
                *x += y;
            }
        }
        Ok(CoverFold {
            channel: self.channel.clone(),
            first,
            last,
            columns,
        })
    }
}

impl CoverFold {
    fn message(&self, forms: &[Forms]) -> [E; 3] {
        let mut out = [E::zero(); 3];
        let mut add = |a: E, b: E, x: E, y: E| {
            out[0] += a * x;
            out[1] += (b + b - a) * (y + y - x);
            out[2] += (b + b + b - a - a) * (y + y + y - x - x);
        };
        if self.channel.len() > 1 {
            for (q, c) in self.columns.chunks_exact(2).zip(self.channel.chunks_exact(2)) {
                add(q[0], q[1], c[0], c[1]);
            }
        } else {
            for (form, axis, weights) in [(&forms[0], 0, &self.first), (&forms[STAGES - 1], 1, &self.last)] {
                for (w, t) in form.wires.chunks_exact(2).zip(weights.chunks_exact(2)) {
                    add(w[0][axis], w[1][axis], t[0], t[1]);
                }
            }
            for v in &mut out {
                *v *= self.channel[0];
            }
        }
        out
    }
    fn step(&mut self, r: E) {
        let fold = |v: &mut Vec<E>| {
            for j in 0..v.len() / 2 {
                v[j] = v[2 * j] + r * (v[2 * j + 1] - v[2 * j]);
            }
            v.truncate(v.len() / 2);
        };
        if self.channel.len() > 1 {
            fold(&mut self.channel);
            fold(&mut self.columns);
        } else {
            fold(&mut self.first);
            fold(&mut self.last);
        }
    }
    fn close(&self, h: E, x: E) -> E {
        self.channel[0] * (self.first[0] * h + self.last[0] * x)
    }
}
