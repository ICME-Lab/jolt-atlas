// I0565. A product terminal is a linear functional of virtual words.
// For direct words the 1024 low coefficients separate within a chunk.
struct Direct {
    goal: E,
    v: Vec<Pair>,
    low: Vec<Vec<E>>,
    high: Vec<Vec<E>>,
    time: Vec<Vec<E>>,
}
impl Direct {
    fn new(p: &Data, m: &Map, q: &[Chunk], r: Option<&[i32]>) -> Result<Self> {
        let mut goal = E::zero();
        let mut v = vec![];
        let mut low = vec![];
        let mut high = vec![];
        let mut time = vec![];
        let mut first = 0;
        for piece in q {
            let x = &piece.point;
            let l = sc::equality(&x[..10]);
            let t = sc::equality(&x[10..14]);
            let mut h = sc::equality(&x[14..]);
            for a in &mut h {
                *a *= piece.weight;
            }
            let mut radius = [E::zero(); M];
            let mut active = [E::zero(); M];
            for (i, &d) in p.radius.iter().enumerate() {
                radius[i / K] += scale(l[i % K], d as i64);
                active[i / K] += l[i % K];
            }
            goal -= piece.weight * piece.value;
            let mut z = [E::zero(); K];
            for (a, &u) in h.iter().enumerate() {
                let j = first + a;
                let b = j % M;
                for (s, &f) in t.iter().enumerate() {
                    let row = j / M * 16 + s;
                    if row >= p.n {
                        continue;
                    }
                    let w = u * f;
                    goal +=
                        w * (scale(active[b], p.l[row] as i64) - scale(radius[b], p.e[row] as i64));
                    if let Some(r) = r {
                        for (k, c) in z[..K.min(V - b * K)].iter_mut().enumerate() {
                            let id = b * K + k;
                            *c += scale(w, (p.limit(row, id) - r[row * V + id]) as i64);
                        }
                    }
                }
            }
            if r.is_some() {
                v.extend(z.iter().zip(&l).map(|(&x, &y)| [x, y]));
            }
            first += h.len();
            low.push(l);
            high.push(h);
            time.push(t);
        }
        for &(pos, k) in &m.disp {
            let idx = dx(pos);
            let i = idx >> 21;
            let w = low[i][idx % K] * time[i][idx / K % 16] * high[i][(idx % (1 << 21)) / (K * 16)];
            goal -= scale(w, 65536 * k as i64);
        }
        Ok(Self {
            goal,
            v,
            low,
            high,
            time,
        })
    }
    fn finish(self, p: &Data, row: &[E]) -> (E, Vec<E>) {
        let mut coeff = vec![E::zero(); M * K];
        let mut first = 0;
        for ((l, h), t) in self.low.iter().zip(&self.high).zip(&self.time) {
            let g = l.iter().zip(row).fold(E::zero(), |a, (&b, &c)| a + b * c);
            let mut start = usize::MAX;
            let mut q = [E::zero(); K];
            for (a, &v) in h.iter().enumerate() {
                let idx = first + a;
                let block = idx / M;
                let b = idx % M;
                if block * 16 >= p.n {
                    break;
                }
                if start != block {
                    start = block;
                    q.fill(E::zero());
                    for (j, &z) in t.iter().enumerate() {
                        let t = block * 16 + j;
                        if t < p.n {
                            for (x, &u) in q.iter_mut().zip(&p.q[t * K..]) {
                                *x += scale(z, u as i64);
                            }
                        }
                    }
                }
                let z = g * v;
                for (x, &w) in coeff[b * K..].iter_mut().zip(&q) {
                    *x += z * w;
                }
            }
            first += h.len();
        }
        (self.goal, coeff)
    }
}
fn quad(x: i32) -> i64 {
    i64::from(x) * i64::from(x + 1)
}
struct Moments {
    goal: E,
    full: Vec<Pair>,
    diff: Vec<Pair>,
    v: Vec<Cell>,
}
impl Moments {
    fn new(
        ch: &mut impl ProofChannel,
        m: &Map,
        chunks: &[Chunk],
        r: Option<&[i32]>,
    ) -> Result<Self> {
        let mut goal = E::zero();
        let (mut full, mut diff) = (
            Vec::with_capacity(m.nodes.len()),
            Vec::with_capacity(m.edits.len()),
        );
        let mix = ext_challenges::<E, _>(
            ch,
            site(2001, 0),
            1 + m.edits.len().max(1).next_power_of_two().ilog2() as usize,
        )?;
        let tags = sc::equality(&mix[1..]);
        for (k, piece) in chunks.iter().enumerate() {
            goal += (piece.weight + piece.weight) * piece.value;
            let weights = sc::equality(&piece.point);
            for (g, &z) in m.nodes[k << 21..].iter().zip(&weights) {
                let z = z * piece.weight;
                if g.n == 1 {
                    full.push([E::zero(), z + z]);
                    goal += scale(z, 131072 * g.high as i64);
                    continue;
                }
                let (c, mu) = m.centers[g.at as usize / V];
                let mut sum = target(c) - 131072 * g.high as i64 - i64::from(g.n) * quad(mu);
                let f = [-z, scale(z, 2 * mu as i64 + 1)];
                full.push(f);
                for d in m.span(g) {
                    let h = d.b + c;
                    let tag = if d.b < 0 {
                        mix[0] * tags[diff.len()]
                    } else {
                        E::zero()
                    };
                    sum += quad(mu) - quad(h);
                    goal += scale(tag, h as i64);
                    diff.push([
                        scale(z, 1 - i64::from(d.a).pow(2)),
                        scale(z, i64::from(d.a) * (2 * h as i64 + 1)) - f[1] + tag,
                    ]);
                }
                goal -= scale(z, sum);
            }
        }
        ensure(
            full.len() == m.nodes.len() && diff.len() == m.edits.len(),
            "moment layout",
        )?;
        let mut v = vec![];
        if let Some(r) = r {
            v.reserve_exact(r.len());
            for (g, &[a, b]) in m.nodes.iter().zip(&full) {
                let i = g.at as usize;
                for &x in &r[i..][..g.n as usize] {
                    v.push([el(x as i64), a, b]);
                }
            }
            for (d, &[a, b]) in m.edits.iter().zip(&diff) {
                let p = &mut v[d.pos as usize];
                p[1] += a;
                p[2] += b;
            }
        }
        Ok(Self {
            goal,
            full,
            diff,
            v,
        })
    }
    fn pad(&mut self, p: &Data) {
        let t = p.n.next_power_of_two();
        if !self.v.is_empty() {
            let mut cells = vec![Cell::default(); t * 2048];
            for (a, b) in cells.chunks_mut(2048).zip(self.v.chunks_exact(V / 128)) {
                a[..V / 128].copy_from_slice(b);
            }
            self.v = cells;
        }
    }
    fn finish(
        self,
        ch: &mut impl ProofChannel,
        p: &Data,
        m: &Map,
        point: &[E],
    ) -> Result<(E, Vec<E>)> {
        let tile = sc::equality(&point[10..18]);
        let time = sc::equality(&point[18..]);
        let row = sc::equality(&point[..10]);
        let id: Vec<_> = (0..V).map(|i| row[i % K] * tile[i / K]).collect();
        let mut prefix = vec![E::zero(); V + 1];
        let mut radius = E::zero();
        for (i, &v) in id.iter().enumerate() {
            prefix[i + 1] = prefix[i] + v;
            radius += scale(v, p.radius[i] as i64);
        }
        let (mut a, mut b) = (E::zero(), E::zero());
        for (g, &[u, v]) in m.nodes.iter().zip(&self.full) {
            let i = g.at as usize;
            let j = i % V;
            let y = time[i / V] * (prefix[j + g.n as usize] - prefix[j]);
            a += u * y;
            b += v * y;
        }
        for (d, &[u, v]) in m.edits.iter().zip(&self.diff) {
            let i = d.pos as usize;
            let y = time[i / V] * id[i % V];
            a += u * y;
            b += v * y;
        }
        let mut x = [self.v.first().map(|a| a[0]).unwrap_or_default()];
        exchange_extension_group::<F, E, _>(ch, site(3007, 0), &mut x)?;
        ensure(x[0] * (x[0] * a + b) == self.goal, "moment evaluation")?;
        let mut goal = -x[0];
        let mut q = [E::zero(); K];
        for (t, &y) in time[..p.n].iter().enumerate() {
            goal += y * (scale(prefix[V], p.l[t] as i64) - scale(radius, p.e[t] as i64));
            for (u, &d) in q.iter_mut().zip(&p.q[t * K..]) {
                *u += scale(y, d as i64);
            }
        }
        let w = tile[..M]
            .iter()
            .flat_map(|&z| q.iter().map(move |&t| z * t))
            .collect();
        Ok((goal, w))
    }
}
