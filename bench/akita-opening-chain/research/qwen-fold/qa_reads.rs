//! Coefficients on the original time/channel axes. Only the prover
//! materializes matrices of centered keys or a folded private table.
use super::*;
fn twice(x: E) -> E {
    x + x
}
fn bits(t: usize) -> usize {
    t.ilog2() as usize
}
#[derive(Clone)]
pub(super) struct Rect {
    b: Vec<E>,
    a: Vec<E>,
    g: Vec<E>,
    mass: Vec<E>,
}
impl Rect {
    pub(super) fn new(t: usize, x: &[E]) -> Self {
        let k = bits(t);
        let b = sc::equality(&x[..k]);
        let a = sc::equality(&x[k..2 * k - 1]);
        let g = sc::equality(&x[2 * k - 1..]);
        let mut mass = vec![E::zero(); t];
        let (mut lo, mut hi) = (E::zero(), E::zero());
        for i in 0..t {
            lo += b[i];
            mass[i] = if i < t / 2 { a[i] * lo } else { a[t - 1 - i] * hi };
            hi += b[t - 1 - i];
        }
        Self { a, b, g, mass }
    }
    fn delta(&self, i: usize, p: usize) -> E {
        let t = self.b.len();
        if i >= t / 2 && p != i {
            self.a[t - 1 - i] * self.b[t - 1 - p]
        } else {
            E::zero()
        }
    }
    // F0692, F0702 and F0703. The inclusive and exclusive suffixes
    // need different update orders. A scatter can hit a key many times.
    fn pull(&self, p: &[usize], u: &[E]) -> Vec<E> {
        let t = u.len();
        let mut v = vec![E::zero(); t];
        let (mut lo, mut hi) = (E::zero(), E::zero());
        for i in (0..t).rev() {
            if i < t / 2 {
                lo += self.a[i] * u[i]
            }
            v[i] += self.b[i] * lo + self.b[t - 1 - i] * hi;
            if !p.is_empty() {
                let correction = u[i] * self.delta(i, p[i]);
                v[i] += correction;
                v[p[i]] -= correction;
            }
            if i >= t / 2 {
                hi += self.a[t - 1 - i] * u[i]
            }
        }
        v
    }
    fn centered(&self, p: &[usize], u: &[E]) -> Vec<E> {
        let mut v = self.pull(p, u);
        for (i, &key) in p.iter().enumerate() {
            v[key] -= self.mass[i] * u[i]
        }
        for a in &mut v {
            *a = -*a
        }
        v
    }
    // Two ordinary scans of K serve the two triangular halves.
    fn arrays(&self, l: &Layer, h: usize) -> Vec<[E; 2]> {
        let t = self.b.len();
        let p = l.keys(t, h);
        let q = l.full(t, ROT + h);
        let k = l.full(t, ROT + 16 + h / 2);
        let mut a = vec![[E::zero(); 2]; q.len()];
        let mut lo = [E::zero(); D];
        let mut hi = lo;
        for i in 0..t {
            let d = self.delta(i, p[i]);
            for c in 0..D {
                let j = i * D + c;
                let key = el(i64::from(k[j]));
                let peak = el(i64::from(k[p[i] * D + c]));
                if i < t / 2 {
                    lo[c] += self.b[i] * key;
                }
                let scan = if i < t / 2 {
                    self.a[i] * lo[c]
                } else {
                    self.a[t - 1 - i] * hi[c]
                };
                a[j] = [el(i64::from(q[j])), self.mass[i] * peak - scan - d * (key - peak)];
                hi[c] += self.b[t - 1 - i] * key;
            }
        }
        a
    }
    pub(super) fn gap(
        &self,
        ch: &mut impl ProofChannel,
        stage: u32,
        l: &Layer,
        book: &mut Book,
        x: &[E],
        r: Option<E>,
        selected: bool,
    ) -> Result<E> {
        let t = self.b.len();
        let prover = !l.words.is_empty();
        let mut z = [E::zero()];
        if r.is_some() && prover {
            let mut val: Vec<_> = l.words[U * t * D..].iter().map(|&v| el(i64::from(v))).collect();
            for &a in x {
                fold(&mut val, a)
            }
            z[0] = val[0];
        }
        let mut gap = E::zero();
        if let Some(rem) = r {
            exchange_extension_group::<F, E, _>(ch, site(stage, 0), &mut z)?;
            gap = rem + el(65536) * (z[0] + el(H));
        }
        let mut pairs: Vec<_> = if prover {
            (0..16).into_par_iter().map(|h| self.arrays(l, h)).collect()
        } else {
            vec![]
        };
        let (pt, gap, claim) = score_axes(ch, stage, bits(t * D), &mut pairs, &self.g, r.map(|_| gap))?;
        let mut end = [E::zero(); 32];
        for (pair, v) in end.chunks_exact_mut(2).zip(&pairs) {
            pair.copy_from_slice(&v[0]);
        }
        exchange_extension_group::<F, E, _>(ch, site(stage, 50), &mut end)?;
        if end
            .chunks_exact(2)
            .zip(&self.g)
            .fold(E::zero(), |s, (pair, &a)| s + a * pair[0] * pair[1])
            != claim
        {
            return Err("qa centered gap".into());
        }
        let mix = ext_challenges::<E, _>(ch, site(stage, 51), 32 + usize::from(r.is_some()))?;
        let c = sc::equality(&pt[..7]);
        let w = sc::equality(&pt[7..]);
        book.goal += dot(&mix[..32], &end);
        if r.is_some() {
            book.goal += mix[32] * z[0];
            book.quotient(t, x, mix[32]);
        }
        if selected {
            book.address = Some(Pick {
                score: self.clone(),
                gain: std::array::from_fn(|h| mix[2 * h + 1]),
                col: c.clone(),
                time: w.clone(),
                frac: None,
            });
        }
        for h in 0..16 {
            book.add(ROT + h, mix[2 * h], &w, &c);
            let key = self.centered(if selected { &[] } else { l.keys(t, h) }, &w);
            book.add(ROT + 16 + h / 2, mix[2 * h + 1], &key, &c);
        }
        Ok(gap)
    }
}

include!("head_factors.inc");

// s_i (V_j(x) - o_i(x)) + r_i is the common coefficient of one
// exponential. No public denominator and no committed probability.
pub(super) struct Weighted {
    shared: Option<Box<SharedRows>>,
    x: Vec<E>,
    s: Vec<E>,
    r: Vec<E>,
    o: Vec<E>,
    v: Vec<E>,
}
impl Weighted {
    pub(super) fn new(t: usize) -> Self {
        Self {
            shared: None,
            x: vec![],
            s: vec![E::zero(); 16 * t],
            r: vec![E::zero(); 16 * t],
            o: vec![],
            v: vec![],
        }
    }
    pub(super) fn add_shift(&mut self, mu: E, first: usize) {
        if let Some(s) = &mut self.shared {
            s.mu = mu;
            s.first = first;
            return;
        }
        let t = self.r.len() / 16;
        for head in self.r.chunks_exact_mut(t) {
            for v in &mut head[first..] {
                *v += mu;
            }
        }
    }
    fn bracket(&self, h: usize, i: usize, j: usize) -> E {
        let t = self.s.len() / 16;
        let k = h * t + i;
        self.s[k] * (self.v[h / 2 * t + j] - self.o[k]) + self.r[k]
    }
    fn rows(&self, h: usize) -> (&[E], &[E]) {
        let t = self.s.len() / 16;
        (&self.s[h * t..][..t], &self.r[h * t..][..t])
    }
    pub(super) fn bins(&mut self, l: &Layer, hist: &mut [E]) {
        let t = self.s.len() / 16;
        let project = |j: usize| {
            l.full(t, j)
                .chunks_exact(D)
                .map(|v| {
                    v.iter()
                        .zip(&self.x)
                        .fold(E::zero(), |s, (&a, &b)| s + el(i64::from(a)) * b)
                })
                .collect::<Vec<_>>()
        };
        self.v = (V..OUT).flat_map(project).collect();
        self.o = (OUT..U).flat_map(project).collect();
        for (h, word) in l.words[U * t * D..].chunks_exact(t * t / 2).enumerate() {
            for (k, &u) in word.iter().enumerate() {
                let (i, j) = source(t, k / t, k % t, l.keys(t, h));
                hist[(i64::from(u) + H) as usize] += self.bracket(h, i, j);
            }
        }
    }
    pub(super) fn fraction(&self, l: &Layer, z: E, k: usize) -> Frac {
        let t = self.s.len() / 16;
        let h = k / (t * t / 2);
        let (i, j) = source(t, k / t % (t / 2), k % t, l.keys(t, h));
        let u = l.words[U * t * D + k];
        Frac(self.bracket(h, i, j), z - el(i64::from(u) + H))
    }
    pub(super) fn leaves(&self, l: &Layer, z: E) -> Vec<Frac> {
        let t = self.s.len() / 16;
        (0..8 * t * t)
            .into_par_iter()
            .with_min_len(1024)
            .map(|k| self.fraction(l, z, k))
            .collect()
    }
    // Missing selected entries have fixed e(0). Feed their contribution
    // to the exact same linear claim used by the range-tree leaves.
    pub(super) fn restore(&self, l: &Layer, book: &mut Book, peak: E) {
        if let Some(s) = &self.shared {
            return s.omitted(book, peak, &self.x);
        }
        let t = self.s.len() / 16;
        for h in 0..16 {
            let (s, r) = self.rows(h);
            let mut v = vec![E::zero(); t];
            let mut o = v.clone();
            for i in t / 2..t {
                if book.address.is_none() {
                    v[l.keys(t, h)[i]] += s[i];
                }
                o[i] = s[i];
                book.goal -= peak * r[i];
            }
            if book.address.is_none() {
                book.add(V + h / 2, peak, &v, &self.x);
            }
            book.add(OUT + h, -peak, &o, &self.x);
        }
    }
    pub(super) fn authenticate(&self, l: &Layer, book: &mut Book, x: &[E], term: Frac, z: E, coins: [E; 2]) {
        let [a, b] = coins;
        let t = self.shared.as_ref().map_or(self.s.len() / 16, |s| s.u.len());
        let f = Rect::new(t, x);
        book.quotient(t, x, b);
        book.goal += a * term.0 + b * (z - term.1 - el(H));
        if let Some(s) = &self.shared {
            s.authenticate(book, &f, a, &self.x);
            book.address.as_mut().unwrap().frac = Some((f, a));
            return;
        }
        for h in 0..16 {
            let (s, r) = self.rows(h);
            let k = a * f.g[h];
            let val = f.pull(if book.address.is_some() { &[] } else { l.keys(t, h) }, s);
            let out = s.iter().zip(&f.mass).map(|(&v, &u)| v * u).collect::<Vec<_>>();
            book.goal -= k * dot(r, &f.mass);
            book.add(V + h / 2, k, &val, &self.x);
            book.add(OUT + h, -k, &out, &self.x);
        }
        if let Some(pick) = &mut book.address {
            pick.frac = Some((f, a));
        }
    }
}

include!("qa_pairs.inc");
include!("qa_selected.inc");
include!("block_scores.inc");
include!("qa_planes.inc");
include!("qa_channels.inc");

struct Term {
    time: Vec<E>,
    col: Vec<E>,
}
impl Term {
    fn at(&self, i: usize, c: usize) -> E {
        self.time[i] * self.col[c]
    }
    fn advance(&mut self, p: E) {
        if self.col.len() > 1 {
            fold(&mut self.col, p)
        } else {
            fold(&mut self.time, p)
        }
    }
}
#[derive(Default)]
struct Form {
    lin: Vec<Term>,
    norm: Option<usize>,
    square: Vec<E>,
    rot: E,
    folded: Vec<E>,
}
struct Packed {
    weight: Vec<E>,
    base: Term,
}

struct HighRange {
    time: Vec<E>,
    col: Vec<E>,
    planes: Vec<(usize, E)>,
}

include!("terminal.inc");
pub(super) struct Book {
    factors: Option<Factors>,
    pub(super) goal: E,
    address: Option<Pick>,
    high: Vec<HighRange>,
    carry: Option<(Vec<E>, E)>,
    scale_time: [Vec<E>; 2],
    forms: Vec<Form>,
    trig: Vec<E>,
    packed: Vec<Packed>,
    projected: bool,
    head_mix: Vec<E>,
    window: Option<EnergyWindow>,
}
impl Book {
    pub(super) fn new(t: usize) -> Self {
        Self {
            goal: E::zero(),
            factors: None,
            address: None,
            high: vec![],
            carry: None,
            scale_time: Default::default(),
            forms: (0..U + t / 16).map(|_| Form::default()).collect(),
            trig: vec![],
            packed: vec![],
            projected: false,
            head_mix: vec![],
            window: None,
        }
    }
    fn add(&mut self, j: usize, k: E, time: &[E], col: &[E]) {
        if let Some(v) = &mut self.factors {
            let f = &mut self.forms[j];
            let scale = f.norm == Some(f.lin.len());
            v.record(j, k, time, col, scale);
            if !v.compare {
                f.norm = None;
                return;
            }
        }
        self.forms[j].lin.push(Term {
            time: time.to_vec(),
            col: col.iter().map(|&a| a * k).collect(),
        });
    }
    // A flat U read shares one row and one channel vector across all
    // quotient planes. The verifier never builds its T by T weights.
    pub(super) fn quotient(&mut self, t: usize, x: &[E], k: E) {
        let n = bits(t * D);
        self.packed.push(Packed {
            weight: sc::equality(&x[n..]).into_iter().map(|v| v * k).collect(),
            base: Term {
                col: sc::equality(&x[..7]),
                time: sc::equality(&x[7..n]),
            },
        })
    }
    pub(super) fn range(
        &mut self,
        d: &Data,
        l: &Layer,
        offset: usize,
        x: &[E],
        target: E,
        mix: E,
        w: &mut Weighted,
    ) {
        let t = d.t;
        let n = bits(t * D);
        let c = sc::equality(&x[..7]);
        let a = sc::equality(&x[7..n]);
        self.goal += mix * target;
        if d.expanded && offset == 128 {
            self.carry = Some((x.to_vec(), mix));
        }
        let mut planes = vec![];
        for (j, v) in sc::equality(&x[n..]).into_iter().enumerate() {
            let weight = v * mix;
            let j = j + offset;
            match j {
                0..96 | 176..200 => {
                    let h = if j < 96 { j } else { j - 80 };
                    let corr = if d.slots {
                        planes.push((h, weight));
                        E::zero()
                    } else {
                        l.high[h].iter().fold(E::zero(), |s, &e| {
                            s + el(val(e) << 16) * a[idx(e) / D] * c[idx(e) % D]
                        })
                    };
                    self.goal -= weight * (el(H) - corr);
                    self.add(h, weight, &a, &c);
                }
                96..120 => {
                    let h = j - 96;
                    self.goal -= weight * el(32768);
                    self.add(ROT + h, -weight * el(65536), &a, &c);
                    // Transpose the signed half-turn on the coefficient
                    // column. All 24 heads share this one public read.
                    self.forms[Y + h].rot = weight * el(4096);
                    if let Some(f) = &mut self.factors {
                        f.rotation(&a, &c);
                    }
                    if self.trig.is_empty() && !self.terminal_only() {
                        self.trig.reserve(t * D);
                        for (i, &u) in a.iter().enumerate() {
                            for k in 0..D {
                                let ix = i * 64 + k % 64;
                                let sin = d.trig[ix + t * 64] * if k < 64 { 1 } else { -1 };
                                self.trig.push(u * (c[k] * el(d.trig[ix]) + c[k ^ 64] * el(sin)));
                            }
                        }
                    }
                }
                120..144 => {
                    let h = j - 120;
                    if d.norm {
                        if h == 0 || h == 8 {
                            self.scale_time[usize::from(h >= 8)] = a.clone();
                        }
                        self.forms[h].norm = Some(self.forms[h].lin.len());
                    }
                    let sig = if d.norm && l.sigma.is_empty() {
                        vec![E::zero(); t]
                    } else {
                        a.iter()
                            .zip(&l.sigma[h * t..])
                            .map(|(&u, &v)| u * el(v))
                            .collect::<Vec<_>>()
                    };
                    let gain = c
                        .iter()
                        .zip(&l.gain[usize::from(h >= 16) * D..])
                        .map(|(&u, &v)| u * el(v))
                        .collect::<Vec<_>>();
                    self.add(h, weight * el(256), &sig, &gain);
                    self.add(Y + h, -weight * el(1 << 32), &a, &c);
                    self.add(A + h, -weight * el(65536), &a, &c);
                }
                _ => {
                    let h = (j - 144) % 16;
                    if let Some(tab) = &mut w.shared {
                        // Both 16-plane blocks are part of the same call.
                        if j == 144 {
                            w.x = c.clone();
                            tab.capture(&a, d.rows);
                        }
                        tab.r[h] += weight;
                        if j < 160 {
                            tab.s[h] += twice(weight);
                        } else {
                            tab.s[h] -= twice(weight);
                            self.goal += weight * tab.sum;
                        }
                        continue;
                    }
                    w.x = c.clone();
                    for (i, &u) in a.iter().take(d.rows).enumerate() {
                        let r = weight * u;
                        w.r[h * t + i] += r;
                        if j < 160 {
                            w.s[h * t + i] += twice(r)
                        } else {
                            w.s[h * t + i] -= twice(r);
                            self.goal += r;
                        }
                    }
                }
            }
        }
        if !planes.is_empty() {
            self.high.push(HighRange {
                time: a,
                col: c,
                planes,
            });
        }
    }
    pub(super) fn energy(&mut self, h: usize, w: E, target: E) {
        self.forms[h].square.push(w);
        self.goal += target
    }
    pub(super) fn model(&mut self, l: &Layer, j: usize, s: &State, q: &Context, k: E, coins: &[E]) {
        let t = q.d.t;
        for h in 0..32 {
            self.add(
                plane(h),
                k * s.weights[12 * j + h / 8],
                &s.time,
                &s.channel[h % 8 * D..][..D],
            );
        }
        for h in 0..16 {
            self.add(OUT + h, coins[h / 8], &s.time, &s.column[h % 8 * D..][..D]);
        }
        self.goal += dot(&coins[..2], &q.output[2 * j..2 * j + 2]);
        if q.d.bands {
            return;
        }
        let a = sc::equality(&coins[26..]);
        for h in 0..24 {
            let f = &mut self.forms[h];
            for (&u, &v) in a.iter().zip(&l.energy[h * t..]) {
                let w = coins[2 + h] * u;
                f.square.push(w);
                self.goal += w * el(v);
            }
        }
    }

    // Product of one public term and one private table, plus the
    // energy term on raw projections. Keep the first two rounds short.
    fn message(&self, l: &Layer, t: usize, k: usize, eq: &[E]) -> [E; 3] {
        let cols = (D >> k).max(1);
        let mut msg = self.window.as_ref().map_or([E::zero(); 3], EnergyWindow::message);
        if !self.head_mix.is_empty() {
            channel_product(&mut msg, &self.head_mix, &self.trig);
        }
        for (j, f) in self.forms[..self.active_planes()].iter().enumerate() {
            if self.window.is_some() && j < Y {
                continue;
            }
            if !self.head_mix.is_empty() && (Y..U).contains(&j) {
                debug_assert_eq!(f.folded.len(), cols * f.lin.len());
                for (x, w) in f.folded.chunks_exact(cols).zip(&f.lin) {
                    channel_product(&mut msg, x, &w.col);
                }
                continue;
            }
            let temp;
            let v = if !f.folded.is_empty() {
                &f.folded
            } else {
                let full = l.full(t, j);
                temp = full
                    .chunks_exact(eq.len())
                    .map(|chunk| {
                        if k == 0 {
                            el(i64::from(chunk[0]))
                        } else {
                            chunk
                                .iter()
                                .zip(eq)
                                .fold(E::zero(), |s, (&x, &y)| s + el(i64::from(x)) * y)
                        }
                    })
                    .collect::<Vec<_>>();
                &temp
            };
            let at = |idx: usize| {
                let (r, c) = (idx / cols, idx % cols);
                if j >= U {
                    if self.projected {
                        return self.packed[j - U].base.at(r, c);
                    }
                    return self
                        .packed
                        .iter()
                        .fold(E::zero(), |s, b| s + b.weight[j - U] * b.base.at(r, c));
                }
                let init = if (Y..A).contains(&j) {
                    f.rot * self.trig[idx]
                } else {
                    E::zero()
                };
                f.lin.iter().fold(init, |s, v| s + v.at(r, c))
            };
            for (i, pair) in v.chunks_exact(2).enumerate() {
                let (a, b) = (pair[0], pair[1]);
                let z = twice(b) - a;
                let u = at(2 * i);
                let v = at(2 * i + 1);
                msg[0] += a * u;
                msg[1] += z * (twice(v) - u);
                if j < 24 {
                    let p = f.square[2 * i / cols];
                    let q = f.square[(2 * i + 1) / cols];
                    msg[0] += a * a * p;
                    msg[1] += z * z * (twice(q) - p);
                    if cols == 1 {
                        msg[2] += (q - p) * (b - a) * (b - a);
                    }
                }
            }
        }
        msg
    }
    fn advance(&mut self, l: &Layer, t: usize, k: usize, eq: &[E], p: E) {
        let active = self.active_planes();
        let restore = if k == 2 && self.window.is_some() {
            eq.iter().copied().map(coordinates).collect::<Vec<_>>()
        } else {
            vec![]
        };
        for (j, f) in self.forms[..active].iter_mut().enumerate() {
            if self.window.is_some() && j < Y {
                if k == 2 {
                    f.folded = restore_eight(&l.full(t, j), &restore);
                }
            } else if !f.folded.is_empty() {
                fold(&mut f.folded, p);
            } else if !l.words.is_empty() && k == if t >= 1024 { 2 } else { 0 } {
                f.folded = l
                    .full(t, j)
                    .chunks_exact(eq.len())
                    .map(|x| {
                        x.iter()
                            .zip(eq)
                            .fold(E::zero(), |s, (&a, &u)| s + el(i64::from(a)) * u)
                    })
                    .collect();
            }
            for w in &mut f.lin {
                w.advance(p)
            }
            if k >= 7 && !f.square.is_empty() {
                fold(&mut f.square, p)
            }
        }
        if k == 2 {
            self.window = None;
        } else if let Some(window) = &mut self.window {
            window.bind(p);
        }
        for f in &mut self.packed {
            f.base.advance(p)
        }
        if !self.trig.is_empty() {
            fold(&mut self.trig, p);
        }
        if !self.head_mix.is_empty() {
            fold(&mut self.head_mix, p);
        }
    }
    fn close(
        &self,
        l: &Layer,
        time: &[E],
        col: &[E],
        val: &mut [E],
        prover: bool,
        row: Option<&mut RowCheck>,
        high: Option<&[E]>,
        mut coeff: Option<&mut [E]>,
    ) -> E {
        let mut check = E::zero();
        let mut scaled = [E::zero(); 24];
        for (j, (f, v)) in self.forms.iter().zip(val).enumerate() {
            let corr = if j >= U {
                E::zero()
            } else if let Some(v) = high {
                v[j]
            } else {
                l.high[j].iter().fold(E::zero(), |s, &e| {
                    s + el(self::val(e) << 16) * time[idx(e) / D] * col[idx(e) % D]
                })
            };
            if prover {
                *v = f.folded[0] - corr;
            }
            let x = *v + corr;
            // F0853. The coefficient times the authenticated X read
            // multiplies the unknown scale read in the row proof.
            let mut a = E::zero();
            for (i, b) in f.lin.iter().enumerate() {
                if f.norm == Some(i) {
                    scaled[j] = x * b.col[0];
                } else {
                    a += b.at(0, 0);
                }
            }
            if j >= U {
                for u in &self.packed {
                    a += u.weight[j - U] * u.base.at(0, 0)
                }
            }
            if j < 24 {
                a += f.square[0] * x
            }
            if (Y..A).contains(&j) {
                a += f.rot * self.trig[0]
            }
            if let Some(v) = coeff.as_deref_mut() {
                v[j] = a;
            }
            check += a * x;
        }
        if let Some(row) = row {
            row.scales.push(ScaleRead {
                col: scaled,
                time: std::array::from_fn(|k| {
                    time.iter()
                        .zip(&self.scale_time[k])
                        .map(|(&x, &a)| x * a)
                        .collect()
                }),
            });
        }
        check
    }
}

include!("linear_planes.inc");

pub(super) fn finish(
    ch: &mut impl ProofChannel,
    q: &Context,
    mut books: Vec<Book>,
    mut row: Option<&mut RowCheck>,
    slots: Option<&SlotTable>,
) -> Result<(Vec<E>, Vec<E>)> {
    let t = q.d.t;
    let prover = q.private.is_some();
    let project = Instant::now();
    if prover && q.d.grouped {
        books
            .par_iter_mut()
            .zip(&q.layers)
            .try_for_each(|(b, l)| b.project_planes(l, t))?;
    }
    let project_ns = project.elapsed().as_nanos();
    let channels = Instant::now();
    if prover && q.d.grouped {
        books
            .par_iter_mut()
            .zip(&q.layers)
            .try_for_each(|(b, l)| b.project_channels(l, t))?;
    }
    let channel_ns = channels.elapsed().as_nanos();
    if prover && q.d.grouped {
        let start = Instant::now();
        books
            .par_iter_mut()
            .zip(&q.layers)
            .try_for_each(|(b, l)| b.project_energy(l, t))?;
        if std::env::var_os("AKITA_PHASES").is_some() {
            eprintln!("qa window {}", start.elapsed().as_nanos());
        }
    }
    if prover && q.d.grouped && std::env::var_os("AKITA_PHASES").is_some() {
        let terms: usize = books
            .iter()
            .flat_map(|b| &b.forms[Y..U])
            .map(|f| f.lin.len())
            .sum();
        eprintln!("qa terms {terms}");
        columns::footprint("qa_project", 0);
    }
    let mut claim = books.iter().fold(E::zero(), |s, b| s + b.goal);
    if let Some(table) = slots {
        let mut terms = vec![];
        for (i, b) in books.iter_mut().enumerate() {
            claim += table.carry_terms(i, b.carry.as_ref(), &mut terms)?;
            for h in b.high.drain(..) {
                let mut term = SlotTerm::new(&h.time);
                for (j, k) in h.planes {
                    term.add(table, BASE_QA + i * U + j, 0, k, &h.col);
                }
                terms.push(term);
            }
        }
        claim += row
            .as_deref_mut()
            .ok_or("missing QA range reads")?
            .high
            .early(ch, table, terms)?;
    }
    let mut pt = vec![];
    let mut eq = vec![E::one()];
    for k in 0..bits(t * D) {
        let mut msg = if prover {
            books
                .par_iter()
                .zip(&q.layers)
                .map(|(b, l)| b.message(l, t, k, &eq))
                .reduce(|| [E::zero(); 3], plus)
        } else {
            [E::zero(); 3]
        };
        // Third finite difference is six times the leading coefficient.
        // Linear times linear is quadratic even on the time axis.
        if k >= 7 {
            msg[2] = el(6) * msg[2] + el(3) * (msg[1] - (claim - msg[0])) + msg[0];
        }
        let p = sc::round(ch, 9000, k, &mut msg[..if k < 7 { 2 } else { 3 }], &mut claim)?;
        pt.push(p);
        if k <= 2 {
            eq = sc::equality(&pt)
        }
        let bind = Instant::now();
        books
            .par_iter_mut()
            .zip(&q.layers)
            .for_each(|(b, l)| b.advance(l, t, k, &eq, p));
        if prover && q.d.grouped && k == 2 && std::env::var_os("AKITA_PHASES").is_some() {
            eprintln!("qa third {}", bind.elapsed().as_nanos());
        }
        if prover && k < 8 {
            columns::footprint("qa_round", k);
        }
        if prover && q.d.grouped && k == 6 {
            let reload = Instant::now();
            let weights = sc::equality(&pt).into_iter().map(coordinates).collect::<Vec<_>>();
            books
                .par_iter_mut()
                .zip(&q.layers)
                .for_each(|(b, l)| b.time_rows(l, t, &weights));
            eprintln!(
                "qa channels {} reload {}",
                channel_ns,
                reload.elapsed().as_nanos()
            );
        }
    }
    let col = sc::equality(&pt[..7]);
    let time = sc::equality(&pt[7..]);
    if books[0].factors.is_some() {
        let start = Instant::now();
        let mut rotations = vec![];
        let mut counts = [0; 3];
        for b in &mut books {
            b.arrive(&time, &col, &q.d.trig, &mut rotations, &mut counts)?;
        }
        eprintln!(
            "terminal factors {} {} {} rotations {} elapsed {}",
            counts[0],
            counts[1],
            counts[2],
            rotations.len(),
            start.elapsed().as_nanos()
        );
    }
    let width = U + t / 16;
    if prover && q.d.grouped {
        let revisit = Instant::now();
        let weights = sc::equality(&pt).into_iter().map(coordinates).collect::<Vec<_>>();
        books
            .par_iter_mut()
            .zip(&q.layers)
            .for_each(|(b, l)| b.ordered_values(l, t, &weights));
        eprintln!(
            "qa planes {} revisit {}",
            project_ns,
            revisit.elapsed().as_nanos()
        );
    }
    let high = if let Some(table) = slots {
        Some(
            row.as_deref_mut()
                .ok_or("missing QA terminal reads")?
                .high
                .terminal(ch, table, BASE_QA..BASE_QA + BODY * U, &col, &time)?,
        )
    } else {
        None
    };
    let mut val = vec![E::zero(); width * BODY];
    let mut coeff = if q.linear {
        vec![E::zero(); val.len()]
    } else {
        vec![]
    };
    let mut close = |v: &mut [E], a: &mut [E]| {
        books
            .iter()
            .zip(&q.layers)
            .zip(v.chunks_exact_mut(width))
            .enumerate()
            .fold(E::zero(), |s, (i, ((b, l), w))| {
                s + b.close(
                    l,
                    &time,
                    &col,
                    w,
                    prover,
                    row.as_deref_mut(),
                    high.as_ref().map(|v| &v[i * U..][..U]),
                    a.get_mut(i * width..(i + 1) * width),
                )
            })
    };
    if prover {
        claim -= close(&mut val, &mut coeff)
    }
    let values = if q.linear {
        let mut h = if prover {
            header(&val, &coeff, width)
        } else {
            vec![E::zero(); RAW_PLANES * BODY + 1]
        };
        exchange_extension_group::<F, E, _>(ch, site(9001, 0), &mut h)?;
        let l = h.pop().ok_or("missing linear terminal")?;
        if !prover {
            // F1073. The zero suffix leaves the high corrections in
            // close. Add only the missing low contribution.
            for (v, r) in val.chunks_exact_mut(width).zip(h.chunks_exact(RAW_PLANES)) {
                v[..RAW_PLANES].copy_from_slice(r);
            }
            claim -= close(&mut val, &mut coeff) + l;
        }
        let (point, packed) = linear_planes(ch, width, &val, &coeff, l, prover)?;
        pt.extend(point);
        packed
    } else {
        exchange_extension_group::<F, E, _>(ch, site(9001, 0), &mut val)?;
        if !prover {
            claim -= close(&mut val, &mut coeff)
        }
        let high = ext_challenges::<E, _>(ch, site(9001, 1), 2)?;
        let a = sc::equality(&high);
        pt.extend(high);
        val.chunks_exact(4).map(|v| dot(&a, v)).collect()
    };
    if let Some(row) = row {
        row.target = claim;
    } else if claim != E::zero() {
        return Err("qa terminal equation".into());
    }
    Ok((pt, values))
}

#[cfg(test)]
mod tests {
    use super::*;
    // Exercise genuine non-base coordinates, nonuniform coefficients,
    // repeated selections, diagonal winners, and simultaneous maxima.
    fn e(i: usize) -> E {
        E::new(scalar(i as i64 * 373 + 71), scalar(9277 - (i * i) as i64))
    }
    #[test]
    fn mirrors_and_pulls() {
        for t in [2usize, 4, 8, 64, 256, 1024] {
            let x = (0..bits(8 * t * t)).map(e).collect::<Vec<_>>();
            let f = Rect::new(t, &x);
            let u = (0..t).map(|i| e(1 + i)).collect::<Vec<_>>();
            let v = (0..t).map(|i| e(27 + i)).collect::<Vec<_>>();
            for mode in 0..4 {
                let p = (0..t)
                    .map(|i| match mode {
                        0 => 0,
                        1 => i,
                        2 => i / 4,
                        _ => (19 * i + 41) % (i + 1),
                    })
                    .collect::<Vec<_>>();
                let mut seen = vec![false; t * t];
                let mut expected = vec![E::zero(); t];
                let mut value = E::zero();
                let mut gap = E::zero();
                let mut mass = vec![E::zero(); t];
                for r in 0..t / 2 {
                    for s in 0..t {
                        let (i, j) = source(t, r, s, &p);
                        assert!(j <= i && !seen[i * t + j]);
                        seen[i * t + j] = true;
                        let a = f.a[r] * f.b[s];
                        expected[j] += u[i] * a;
                        value += u[i] * a * v[j];
                        gap += u[i] * a * (v[p[i]] - v[j]);
                        mass[i] += a;
                    }
                }
                for i in 0..t {
                    for j in 0..t {
                        assert_eq!(seen[i * t + j], j <= i && (i < t / 2 || p[i] != j))
                    }
                }
                assert_eq!(mass, f.mass);
                let y = f.pull(&p, &u);
                assert_eq!(expected, y);
                assert_eq!(value, dot(&y, &v));
                assert_eq!(gap, dot(&f.centered(&p, &u), &v));
            }
        }
    }
}
