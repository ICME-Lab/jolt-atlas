// I0167. Keep the key side untouched. The table leaves are the same
// shifted u16 words, with a public power for all zero bits (F0878).
const COUNTS_TAG: &[u8] = b"atlas/qwen3-q10/57-norm-product-residual/s16/counts/v1";
const COUNT_BITS: usize = 32;
const PANEL: usize = COUNT_BITS * B;

fn count_polys(n: usize) -> usize {
    (if n == 20 { 6 } else { 3 }) * (PANEL >> n)
}

fn count_digit(v: u32, j: usize, support: bool) -> i16 {
    ((v.saturating_sub(u32::from(support)) >> j) & 1) as i16
}

fn count_words<'a>(hist: impl Iterator<Item = (&'a [u32], bool)>) -> Arc<Vec<i16>> {
    let mut out = Vec::new();
    for (h, bitmap) in hist {
        let k = out.len();
        out.resize(k + PANEL, 0);
        out[k..].par_chunks_exact_mut(B).enumerate().for_each(|(j, a)| {
            for (v, &m) in a.iter_mut().zip(h) {
                *v = count_digit(m, j, bitmap);
            }
        });
    }
    Arc::new(out)
}

fn occupied_bitmap(m: &[u32]) -> Vec<u8> {
    m.chunks_exact(8)
        .map(|v| v.iter().enumerate().fold(0, |a, (k, &n)| a | (u8::from(n != 0) << k)))
        .collect()
}

fn power(mut x: E, mut n: u64) -> E {
    let mut a = E::one();
    while n != 0 {
        if n & 1 != 0 {
            a *= x;
        }
        x *= x;
        n >>= 1;
    }
    a
}

// The first five variables are joined directly from the 32 public
// roots. Preserve the two interpolated endpoints for the first round.
fn join_roots(
    ch: &mut impl ProofChannel,
    first: u32,
    layers: &mut Vec<Vec<E>>,
    prover: bool,
) -> Result<(Vec<E>, E, E, [E; 2])> {
    let mut panel = if prover {
        layers.truncate(16);
        layers.pop().ok_or("missing multiplicity roots")?
    } else {
        vec![E::zero(); COUNT_BITS]
    };
    if panel.len() != COUNT_BITS {
        return Err("multiplicity forest width".into());
    }
    exchange_extension_group::<F, E, _>(ch, site(first, 0), &mut panel)?;
    let x = ext_challenges::<E, _>(ch, site(first, 1), 5)?;
    let y = sc::equality(&x[1..]);
    let mut root = panel[COUNT_BITS - 1];
    for &a in panel[..COUNT_BITS - 1].iter().rev() {
        root = a * (root * root);
    }
    let pair: [E; 2] = std::array::from_fn(|k| {
        y.iter()
            .enumerate()
            .fold(E::zero(), |a, (i, &p)| a + p * panel[2 * i + k])
    });
    let goal = pair[0] + x[0] * (pair[1] - pair[0]);
    Ok((x, goal, root, pair))
}

struct CountRead {
    point: Vec<E>,
    target: E,
    total: usize,
    support: Vec<u8>,
}

impl CountRead {
    fn reduce(
        ch: &mut impl ProofChannel,
        first: u32,
        h: &[u32],
        bitmap: bool,
        total: usize,
        z: E,
        key: E,
        prover: bool,
    ) -> Result<Self> {
        if z == E::zero() || total >= (1 << 28) || h.len() != B {
            return Err("bad multiplicity challenge or dimensions".into());
        }
        let start = Instant::now();
        let mut total = total;
        let mut restore = E::one();
        let mut support = vec![];
        if bitmap {
            support = occupied_bitmap(h);
            for (i, &m) in h.iter().enumerate() {
                if m != 0 {
                    total = total.checked_sub(1).ok_or("too many occupied bins")?;
                    restore *= z - el(i as i64);
                }
            }
        }
        let words = prover.then(|| {
            let mut raw = vec![0u16; PANEL];
            raw.par_chunks_exact_mut(B).enumerate().for_each(|(j, row)| {
                for (i, (a, &m)) in row.iter_mut().zip(h).enumerate() {
                    *a = (i as u16) * count_digit(m, j, bitmap) as u16;
                }
            });
            raw
        });
        let (point, v, root, _) = forest(ch, first, 21, z, words.as_deref(), true, true)?;
        let missing = B as u64 * u64::from(u32::MAX) - total as u64;
        if root * restore != key * power(z, missing) {
            return Err("multiplicity table product".into());
        }
        if std::env::var_os("AKITA_PHASES").is_some() {
            eprintln!("count forest {} {}", first, start.elapsed().as_nanos());
        }
        Ok(Self {
            point,
            target: z - v,
            total,
            support,
        })
    }

    fn off(&self, i: usize) -> bool {
        !self.support.is_empty() && self.support[i / 8] >> (i % 8) & 1 == 0
    }
}

// Low 16 coordinates index the row. Fold the public linear forms once
// per row, instead of expanding them once per bit. The only cross term
// needed is the square of the difference of the bit evaluations.
type CountRow = [E; 6];
type CountBit = [E; 3];

fn count_eval(a: CountRow) -> E {
    a[0] * a[3] + a[1] * a[4] + a[2] * a[5]
}

fn high_eval([v, a, b]: CountBit) -> E {
    v * (a + b * (v - E::one()))
}

fn count_mix(a: CountRow, b: CountRow, d: E, r: E) -> CountRow {
    let mut row = line(a, b, r);
    row[2] += r * (r - E::one()) * d;
    row
}

fn count_samples(a: CountRow, b: CountRow, d: E) -> [E; 4] {
    let mut c = sample(a, b);
    c[2] += d + d;
    let mut e = sample(b, c);
    e[2] += d + d;
    [count_eval(a), count_eval(b), count_eval(c), count_eval(e)]
}

fn count_moment(x: &[E], y: &[E]) -> E {
    let (mut mass, mut moment, mut place) = (E::one(), E::zero(), E::one());
    for (&a, &b) in x.iter().zip(y) {
        let hi = a * b;
        let next = (E::one() - a) * (E::one() - b) + hi;
        moment = next * moment + hi * place * mass;
        mass *= next;
        place += place;
    }
    moment
}

struct Counter {
    read: CountRead,
    cols: [CountBit; 32],
    coins: Vec<E>,
    raw: Vec<[i16; 32]>,
    live: Vec<[E; 32]>,
    rows: Vec<CountRow>,
    cross: Vec<E>,
    high: Vec<CountBit>,
}

impl Counter {
    // Coins 0,1,2 mix the table read, total and off-support sum.
    // A fresh row point and 32 independent scalars test bitness.
    fn new(read: CountRead, coins: Vec<E>, words: Option<&[i16]>) -> Self {
        let jmask = sc::equality(&read.point[16..]);
        let cols: [CountBit; 32] = std::array::from_fn(|j| [coins[0] * jmask[j], el(1i64 << j), coins[19 + j]]);
        let mut raw: Vec<[i16; 32]> = vec![];
        let mut rows = vec![];
        if let Some(words) = words {
            raw = (0..B)
                .into_par_iter()
                .with_min_len(512)
                .map(|i| std::array::from_fn(|j| words[j * B + i]))
                .collect();
            let weight = sc::equality(&read.point[..16]);
            let mask = sc::equality(&coins[3..19]);
            rows = raw
                .par_iter()
                .enumerate()
                .with_min_len(512)
                .map(|(i, v)| {
                    let mut p = [
                        E::zero(),
                        E::zero(),
                        E::zero(),
                        el(i as i64) * weight[i],
                        coins[1] + if read.off(i) { coins[2] } else { E::zero() },
                        mask[i],
                    ];
                    for (&x, &[a, b, c]) in v.iter().zip(&cols) {
                        match x {
                            0 => (),
                            1 => {
                                p[0] += a;
                                p[1] += b;
                            }
                            _ => {
                                let t = el(i64::from(x));
                                p[0] += t * a;
                                p[1] += t * b;
                                p[2] += c * t * (t - E::one());
                            }
                        }
                    }
                    p
                })
                .collect();
        }
        Self {
            read,
            cols,
            coins,
            raw,
            rows,
            live: vec![],
            cross: vec![],
            high: vec![],
        }
    }

    fn goal(&self) -> E {
        self.coins[0] * self.read.target + self.coins[1] * el(self.read.total as i64)
    }

    fn message(&mut self) -> [E; 4] {
        if self.rows.is_empty() {
            return self.high.chunks_exact(2).fold([E::zero(); 4], |a, p| {
                let t = sample(p[0], p[1]);
                plus(
                    a,
                    [
                        high_eval(p[0]),
                        high_eval(p[1]),
                        high_eval(t),
                        high_eval(sample(p[1], t)),
                    ],
                )
            });
        }
        self.cross.resize(self.rows.len() / 2, E::zero());
        let raw = &self.raw;
        let live = &self.live;
        let cols = &self.cols;
        self.rows
            .par_chunks_exact(2)
            .zip(self.cross.par_iter_mut())
            .enumerate()
            .with_min_len(128)
            .map(|(i, (w, d))| {
                let mut s = E::zero();
                if !raw.is_empty() {
                    for (j, c) in cols.iter().enumerate() {
                        let x = i64::from(raw[2 * i][j]) - i64::from(raw[2 * i + 1][j]);
                        if x == 1 || x == -1 {
                            s += c[2];
                        } else if x != 0 {
                            s += c[2] * el(x * x);
                        }
                    }
                } else {
                    for (j, c) in cols.iter().enumerate() {
                        let x = live[2 * i][j] - live[2 * i + 1][j];
                        s += c[2] * (x * x);
                    }
                }
                *d = s;
                count_samples(w[0], w[1], s)
            })
            .reduce(|| [E::zero(); 4], plus)
    }

    fn step(&mut self, p: E) {
        if self.rows.is_empty() {
            let n = self.high.len() / 2;
            for k in 0..n {
                self.high[k] = line(self.high[2 * k], self.high[2 * k + 1], p);
            }
            self.high.truncate(n);
            return;
        }
        self.rows = self
            .rows
            .par_chunks_exact(2)
            .zip(&self.cross)
            .with_min_len(128)
            .map(|(w, &d)| count_mix(w[0], w[1], d, p))
            .collect();
        if !self.raw.is_empty() {
            let bits = [E::zero(), E::one() - p, p, E::one()];
            self.live = self
                .raw
                .par_chunks_exact(2)
                .with_min_len(128)
                .map(|x| {
                    std::array::from_fn(|j| {
                        let (a, b) = (x[0][j], x[1][j]);
                        if (a | b) & !1 == 0 {
                            bits[(a + 2 * b) as usize]
                        } else {
                            el(i64::from(a)) + p * el(i64::from(b) - i64::from(a))
                        }
                    })
                })
                .collect();
            self.raw = vec![];
        } else {
            self.live = self
                .live
                .par_chunks_exact(2)
                .with_min_len(128)
                .map(|x| line(x[0], x[1], p))
                .collect();
        }
        if self.rows.len() == 1 {
            let a = self.rows[0];
            self.high = self
                .cols
                .iter()
                .zip(&self.live[0])
                .map(|(&[r, s, t], &v)| [v, r * a[3] + s * a[4], t * a[5]])
                .collect();
            self.rows.clear();
            self.live.clear();
        }
    }

    fn terminal(&self, x: &[E], values: &[E]) -> E {
        let low = &x[..16];
        let c = count_moment(low, &self.read.point[..16]);
        let m = if self.read.support.is_empty() {
            self.coins[1]
        } else {
            let off =
                sc::equality(low)
                    .into_iter()
                    .enumerate()
                    .fold(E::zero(), |a, (i, v)| if self.read.off(i) { a + v } else { a });
            self.coins[1] + self.coins[2] * off
        };
        let z = low
            .iter()
            .zip(&self.coins[3..19])
            .fold(E::one(), |p, (&a, &b)| p * ((E::one() - a) * (E::one() - b) + a * b));
        let hi = sc::equality(&x[16..]);
        self.cols
            .chunks_exact(hi.len())
            .zip(values)
            .fold(E::zero(), |s, (w, &v)| {
                let [a, b, r] = w
                    .iter()
                    .zip(&hi)
                    .fold([E::zero(); 3], |k, (u, &e)| plus(k, u.map(|p| p * e)));
                s + high_eval([v, a * c + b * m, r * z])
            })
    }
}

struct CountCheck {
    tables: Vec<Counter>,
    prover: bool,
    planes: usize,
}

impl CountCheck {
    fn begin(ch: &mut impl ProofChannel, reads: Vec<CountRead>, words: Option<&[i16]>, n: usize) -> Result<Self> {
        let planes = PANEL >> n;
        if reads.len() * planes != count_polys(n) || words.is_some_and(|w| w.len() != reads.len() * PANEL) {
            return Err("missing count rows".into());
        }
        let coins = ext_challenges::<E, _>(ch, site(3030, 0), 51 * reads.len())?;
        let tables = reads
            .into_iter()
            .enumerate()
            .map(|(i, read)| {
                Counter::new(
                    read,
                    coins[51 * i..][..51].to_vec(),
                    words.map(|w| &w[i * PANEL..][..PANEL]),
                )
            })
            .collect();
        Ok(Self {
            tables,
            prover: words.is_some(),
            planes,
        })
    }

    fn goal(&self) -> E {
        self.tables.iter().fold(E::zero(), |a, b| a + b.goal())
    }
    fn message(&mut self) -> [E; 4] {
        if self.prover {
            self.tables
                .par_iter_mut()
                .map(Counter::message)
                .reduce(|| [E::zero(); 4], plus)
        } else {
            [E::zero(); 4]
        }
    }
    fn step(&mut self, r: E) {
        if self.prover {
            self.tables.par_iter_mut().for_each(|a| a.step(r));
        }
    }
    fn append(&self, out: &mut Vec<E>) {
        for t in &self.tables {
            if self.prover {
                assert_eq!(t.high.len(), self.planes);
                out.extend(t.high.iter().map(|v| v[0]));
            } else {
                out.resize(out.len() + self.planes, E::zero());
            }
        }
    }
    fn close(&self, x: &[E], v: &[E]) -> E {
        assert_eq!(v.len(), self.planes * self.tables.len());
        self.tables
            .iter()
            .zip(v.chunks_exact(self.planes))
            .fold(E::zero(), |a, (t, y)| a + t.terminal(x, y))
    }
}

#[cfg(test)]
#[test]
fn count_reader() {
    // Use real extension points, both Boolean endpoints and nonbinary
    // signed entries. Test column interpolation independently of a PCS.
    let ex = |k: i64| E::new(scalar(k * 17 - 41), scalar(72 - k * k));
    for (j, p) in [E::zero(), E::one(), ex(1), ex(7)].into_iter().enumerate() {
        let a: [E; 32] = std::array::from_fn(|i| ex((j + i) as i64));
        let b: [E; 32] = std::array::from_fn(|i| ex((2 * j + 3 * i) as i64));
        let w: [E; 32] = std::array::from_fn(|i| ex(i as i64 + 23));
        let q = |v: &[E; 32]| (0..32).fold(E::zero(), |s, k| s + w[k] * v[k] * (v[k] - E::one()));
        let d = (0..32).fold(E::zero(), |s, k| s + w[k] * (b[k] - a[k]) * (b[k] - a[k]));
        let mut u = std::array::from_fn(|i| ex(i as i64 + 17));
        let mut v = std::array::from_fn(|i| ex(i as i64 + 66));
        u[2] = q(&a);
        v[2] = q(&b);
        assert_eq!(count_mix(u, v, d, p)[2], q(&line(a, b, p)));
        let grid = count_samples(u, v, d);
        for (l, f) in grid.into_iter().enumerate() {
            let x = el(l as i64);
            let mut direct = line(u, v, x);
            direct[2] = q(&line(a, b, x));
            assert_eq!(count_eval(direct), f);
        }
        let mut x = (2..18).map(ex).collect::<Vec<_>>();
        let y = (26..42).map(ex).collect::<Vec<_>>();
        x[7] = p;
        let direct = sc::equality(&x)
            .into_iter()
            .zip(sc::equality(&y))
            .enumerate()
            .fold(E::zero(), |s, (i, (r, t))| s + el(i as i64) * r * t);
        assert_eq!(count_moment(&x, &y), direct);
    }
    let mut h = vec![0; B];
    for (i, k) in [0, 1, 2, 256, 123456, u32::MAX].into_iter().enumerate() {
        h[i] = k;
    }
    assert_eq!(occupied_bitmap(&h)[0], 62);
    for sub in [true, false] {
        for &v in &h[..8] {
            let n = (0..32).fold(0u32, |a, k| a + ((count_digit(v, k, sub) as u32) << k));
            assert_eq!(n, v.saturating_sub(u32::from(sub)));
        }
    }
    let mut ch = new_prover_channel(b"count guards");
    assert!(CountRead::reduce(&mut ch, 12000, &h, false, 1, E::zero(), E::one(), true).is_err());
    assert!(CountRead::reduce(&mut ch, 12000, &h, false, 1 << 28, E::one(), E::one(), true).is_err());
    assert!(CountRead::reduce(&mut ch, 12000, &h, true, 4, E::one(), E::one(), true).is_err());
}

#[cfg(test)]
#[test]
fn count_forest() -> Result<()> {
    // Independently compare the key product, table leaf and message
    // size. Deliberately exercise the highest supported exponent bit
    // under the < 2^28 bound, row zero and a nontrivial support.
    let z = E::new(scalar(57), scalar(31));
    let mut h = vec![0u32; B];
    h[0] = 161;
    h[1] = 1;
    h[935] = 1 << 27;
    h[B - 1] = 32773;
    let n = h.iter().map(|&v| v as usize).sum::<usize>();
    let key = eval_hist(&h, z);
    let domain = b"count forest";
    for support in [false, true] {
        let mut c = new_prover_channel(domain);
        let r = CountRead::reduce(&mut c, 128, &h, support, n, z, key, true)?;
        let mut v = new_verifier_channel(domain, c.narg_string());
        let check = CountRead::reduce(&mut v, 128, &h, support, n, z, key, false)?;
        v.check_eof()?;
        assert_eq!(c.narg_string().len(), 448 * 16);
        assert_eq!(r.point, check.point);
        assert_eq!(r.target, check.target);
        let (row, col) = (sc::equality(&r.point[..16]), sc::equality(&r.point[16..]));
        let mut want = E::zero();
        for i in [0, 1, 935, B - 1] {
            let count = h[i] - u32::from(support);
            for j in 0..32 {
                if count >> j & 1 != 0 {
                    want += row[i] * col[j] * el(i as i64);
                }
            }
        }
        assert_eq!(r.target, want);
        let mut bad = new_verifier_channel(domain, c.narg_string());
        assert!(CountRead::reduce(&mut bad, 128, &h, support, n, z, key + E::one(), false).is_err());
    }
    Ok(())
}
