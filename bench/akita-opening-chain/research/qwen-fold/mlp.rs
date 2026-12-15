//! Remove the gate and up bridges with one signed table per MLP tile.
//! Gate.lean gives the integer semantics. GateFold.lean gives degree and binding bounds.
use super::*;
use rayon::prelude::*;
#[path = "gates.rs"]
mod gates;

// The original layout keeps 19 lanes and four coefficients. The dense
// layout pairs signed top limbs in lanes 19 and 20 with four more weights.
const LINES: usize = 256;
const EACH: usize = K * LINES;
const ALL: [usize; 21] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20];
const NARROW: [usize; 7] = [0, 1, 2, 13, 15, 19, 20];
type Values<const L: usize> = [E; L];
type Coeff<const C: usize> = [E; C];

fn e(v: i64) -> E {
    ext(scalar(v))
}

fn octal(v: &[E]) -> E {
    v.iter().rev().fold(E::zero(), |acc, &x| acc * e(8) + x)
}

fn range(j: usize, x: E) -> E {
    match j {
        0 | 2 | 15 => x * (x - E::one()),
        1 => x * (x - E::one()) * (x - e(2)) * (x - e(3)) * (x - e(4)),
        13 | 19 | 20 => x * (x - E::one()) * (x - e(2)) * (x - e(3)),
        _ => range_test(x - e(4)),
    }
}

fn evaluate<const L: usize, const C: usize>(
    v: &Values<L>,
    c: Coeff<C>,
    tag: &[E],
    inv: &[E; 3],
    ranges: &[usize],
) -> E {
    let [g, u, d, h] = [c[0], c[1], c[2], c[3]];
    // Keys (k,j) select one of ten rows. Evaluate all charts in the
    // common Newton basis at a possibly non-Boolean sumcheck point.
    let [s, k, j] = [v[0], v[1], v[2]];
    let a = v[3] + e(8) * v[4];
    let b = v[5] + e(8) * v[6];
    let k2 = k * (k - E::one());
    let k3 = k2 * (k - e(2));
    let x = k2 * inv[0];
    let y = k3 * inv[1];
    let t = k3 * (k - e(3)) * inv[2];
    let chart = |p: E, q: E| p + j * (q - p);
    let base = chart(
        k * e(4) + x * e(3) + y * e(25) - t * e(52),
        e(2) + k * e(5) + x * e(24) - y * e(30) + t * e(4050),
    );
    let low = chart(
        k * e(4) + x * e(3) - y * e(7) - t * e(4),
        e(2) + k * e(5) - x * e(8) + y * e(18) - t * e(46),
    );
    let delta = chart(
        k * e(2) - y * e(4) + t * e(8),
        E::one() + k * e(2) - x * e(2) + t * e(3),
    );
    let width = chart(
        E::one() + k + x * e(21) - y * e(55) + t * e(89),
        E::one() + k * e(2) + x * e(4) + y * e(3) - t * e(45),
    );
    let m = base + a + t * (e(64) * b + j * s);
    let gate = (E::one() - s - s) * m;
    let act = (E::one() - s) * m - delta;
    let short = (E::one() - s) * (low + a) - delta;
    let up = octal(&v[7..14]) - e(1 << 19);
    let rem = octal(&v[14..16]) - e(8);
    let carry = octal(&v[16..19]) - e(64);
    let span = (E::one() - t) * (a + b) - width;
    let congruence = short * (v[7] + e(8) * v[8]) - rem - e(16) * carry;
    let mut checks = tag[L] * span + tag[L + 1] * congruence;
    for &i in ranges {
        checks += tag[i] * range(i, v[i])
    }
    let mut sum = g * gate + u * up + d * (act * up - rem) + h * checks;
    // The cubic is inside the round polynomial, not a decomposition of
    // the opened value. Its second coefficient already contains B - 2A.
    for (j, &q) in v[19..].iter().enumerate() {
        let y = q * (q - E::one()) * (e(7) - q - q) * inv[1] - E::one();
        sum += c[4 + 2 * j] * (q - e(3)) + c[5 + 2 * j] * y;
    }
    sum
}

struct Piece<const L: usize, const C: usize> {
    tile: usize,
    block: usize,
    coeff: Vec<Coeff<C>>,
    tag: Vec<E>,
    data: Vec<Values<L>>,
}
impl<const L: usize, const C: usize> Piece<L, C> {
    fn read(&self, raw: &[Arc<Slab>], idx: usize, reader: &Reader) -> Values<L> {
        if self.data.is_empty() {
            let bytes = &raw[self.tile];
            std::array::from_fn(|k| reader.read(&bytes[(self.block * L + k) * (EACH / 8)..], idx) + e(4))
        } else {
            self.data[idx]
        }
    }

    fn advance(&mut self, raw: &[Arc<Slab>], p: E, reader: &Reader) {
        if reader.level + 1 < reader.depth {
            return;
        }
        if self.data.is_empty() {
            self.data = (0..EACH >> reader.depth)
                .map(|i| {
                    let x = self.read(raw, 2 * i, reader);
                    let y = self.read(raw, 2 * i + 1, reader);
                    std::array::from_fn(|k| x[k] + p * (y[k] - x[k]))
                })
                .collect();
        } else {
            fold_rows(&mut self.data, p)
        }
    }
}

fn fold_rows<const N: usize>(v: &mut Vec<[E; N]>, p: E) {
    let half = v.len() / 2;
    for i in 0..half {
        let (x, y) = (v[2 * i], v[2 * i + 1]);
        v[i] = std::array::from_fn(|j| x[j] + p * (y[j] - x[j]));
    }
    v.truncate(half)
}

fn down(l: usize, tile: usize) -> usize {
    l * TILES + 12 + tile
}
pub(super) struct Gate<const L: usize, const C: usize> {
    rows: usize,
    a: Vec<E>,
    eq: Vec<E>,
    pieces: Vec<Piece<L, C>>,
    inv: [E; 3],
    claims: Vec<E>,
    hist: Hist,
    mode: gates::Mode,
}
// Reflection is signed for the five-way key. Central all-two words
// remain at a root for every affine prefix and need no bin.
fn collect(m: &mut [E], n: usize, key: usize, w: E) {
    let other = 2 * m.len() + n % 2 - 1 - key;
    if key < other {
        m[key] += w
    } else if key > other {
        if n == 5 {
            m[other] -= w
        } else {
            m[other] += w
        }
    }
}

#[derive(Default)]
struct Hist {
    mass: [Vec<E>; 3],
    tau: [E; 3],
}
impl Hist {
    fn message(&self, point: &[E]) -> [E; 9] {
        let mut result = [E::zero(); 9];
        for (&(n, lane), m) in [(2usize, 0), (4, 13), (5, 1)].iter().zip(&self.mass) {
            let mut pairs = vec![E::zero(); n * n / 2];
            if point.is_empty() {
                for (k, &w) in m.iter().enumerate() {
                    collect(&mut pairs, n, k % (n * n), w * (E::one() - self.tau[1]));
                    collect(&mut pairs, n, k / (n * n), w * self.tau[1])
                }
            }
            for (v, t) in result.iter_mut().zip(samples()) {
                let pair = |k: usize, r: E| {
                    let x = e((k % n) as i64);
                    x + r * (e((k / n) as i64) - x)
                };
                if let Some(&r) = point.first() {
                    let h = m.iter().enumerate().fold(E::zero(), |s, (k, &w)| {
                        let x = pair(k % (n * n), r);
                        s + w * range(lane, x + t * (pair(k / (n * n), r) - x))
                    });
                    *v += factor(self.tau[0], r) * factor(self.tau[1], t) * h;
                } else {
                    let h = pairs
                        .iter()
                        .enumerate()
                        .fold(E::zero(), |s, (k, &w)| s + w * range(lane, pair(k, t)));
                    *v += factor(self.tau[0], t) * h;
                }
            }
        }
        result
    }
}

impl<const L: usize, const C: usize> Gate<L, C> {
    pub(super) fn prepare(
        &mut self,
        raw: &[Arc<Slab>],
        tau: &[E],
        octal: &mut [E],
        shared: Option<&[E]>,
    ) -> Result<()> {
        self.mode = gates::Mode::read(L == 21 && C == 8)?;
        let owned;
        let weights = if let Some(w) = shared {
            w
        } else {
            owned = sc::equality(&tau[2..18]);
            &owned
        };
        self.hist = Hist {
            tau: [tau[0], tau[1], tau[2]],
            mass: [2usize, 4, 5].map(|n| vec![E::zero(); n.pow(4) / 2]),
        };
        for p in &self.pieces {
            for j in 0..L {
                let (n, which) = match j {
                    0 | 2 | 15 => (2usize, 0),
                    13 | 19 | 20 => (4, 1),
                    1 => (5, 2),
                    _ => (8, 3),
                };
                let mut local = vec![E::zero(); n.pow(4) / 2];
                let start = (p.block * L + j) * (EACH / 8);
                let lane = &raw[p.tile][start..start + EACH / 8];
                for (i, k) in lane.iter().flat_map(|p| p.words()).enumerate() {
                    let key = if n == 8 {
                        k
                    } else {
                        let mut code = 0;
                        for x in Pack::digits(k).into_iter().rev() {
                            let u = (x + 4) as usize;
                            if u >= n {
                                return Err("gate alphabet".into());
                            }
                            code = n * code + u;
                        }
                        code
                    };
                    collect(&mut local, n, key, weights[i])
                }
                let bins = if n == 8 {
                    &mut *octal
                } else {
                    &mut self.hist.mass[which]
                };
                for (m, h) in bins.iter_mut().zip(local) {
                    *m += p.tag[j] * h
                }
            }
        }
        Ok(())
    }
    // Signed partials of each of the active planes, in lane-major order.
    // Unused planes are zero in the registered layout.
    pub(super) fn partial(&self, tile: usize, depth: usize) -> Vec<E> {
        let mut v = Vec::with_capacity(1 << (VARS - depth));
        for piece in &self.pieces[tile * 3..tile * 3 + 3] {
            for j in 0..L {
                v.extend(piece.data.iter().map(|x| x[j] - e(4)));
            }
        }
        v.resize(1 << (VARS - depth), E::zero());
        v
    }
    pub(super) fn capacity(&self) -> usize {
        self.pieces.iter().map(|p| p.data.capacity() * L).sum()
    }
    pub(super) fn new(rows: usize, a: &[E], b: &[E], tau: &[E], matrix: &[E], tags: &[E]) -> Self {
        let factors = sc::equality(&tau[10..18]);
        let scale = e(16).inverse().unwrap();
        let mut pieces = vec![];
        for tile in 0..3 {
            for block in 0..3 {
                let mut coeff = Vec::with_capacity(LINES);
                for (i, &h) in factors.iter().enumerate() {
                    let index = LINES * block + i;
                    let (l, s) = (index / rows, index % rows);
                    let mut c = [E::zero(); C];
                    c[3] = h;
                    if l < BODY {
                        let base = l * 12;
                        c[0] = -e(65536) * matrix[base + 5 + tile] * b[s];
                        c[1] = -e(1024) * matrix[base + 8 + tile] * b[s];
                        c[2] = scale * matrix[base + 11] * b[s];
                        let top = |i: usize| {
                            let power = if (5..8).contains(&i) { 32768 } else { 512 };
                            -e(power) * matrix[base + i] * b[s]
                        };
                        for (j, pair) in c[4..].as_chunks_mut::<2>().0.iter_mut().enumerate() {
                            let i = 4 * tile + 2 * j;
                            pair[0] = top(i);
                            pair[1] = top(i + 1) - pair[0] - pair[0];
                        }
                    }
                    coeff.push(c);
                }
                let start = pieces.len() * (L + 2);
                pieces.push(Piece {
                    tile,
                    block,
                    coeff,
                    tag: tags[start..start + L + 2].to_vec(),
                    data: vec![],
                })
            }
        }
        Self {
            rows,
            a: a.to_vec(),
            eq: sc::equality(&tau[..10]),
            pieces,
            inv: [2, 6, 24].map(|n| e(n).inverse().unwrap()),
            claims: vec![],
            hist: Hist::default(),
            mode: gates::Mode::Stock,
        }
    }

    fn coefficients(&self, piece: &Piece<L, C>, round: usize, idx: usize, w: &[E]) -> Coeff<C> {
        if round >= 10 {
            return piece.coeff[idx];
        }
        let width = 1 << (10 - round);
        let (i, col) = (idx / width, idx % width);
        let l = (piece.block * LINES + i) / self.rows;
        let mut c = piece.coeff[i];
        for (j, x) in c.iter_mut().enumerate() {
            *x *= match j {
                2 if l < BODY => w[down(l, piece.tile) * width + col],
                2 => E::zero(),
                3 => self.eq[col],
                _ => self.a[col],
            }
        }
        c
    }

    pub(super) fn message(&self, point: &[E], w: &[E], raw: &[Arc<Slab>], reader: &Reader) -> Result<[E; 9]> {
        gates::message(self, point, w, raw, reader)
    }
    fn stock_message(&self, point: &[E], w: &[E], raw: &[Arc<Slab>], reader: &Reader) -> [E; 9] {
        let round = point.len();
        let grouped = round == 2 && reader.depth > 2;
        let ranges: &[usize] = if round < 2 {
            &[]
        } else if grouped {
            &NARROW[..L - 14]
        } else {
            &ALL[..L]
        };
        let mut msg = self
            .pieces
            .par_iter()
            .map(|piece| {
                let mut result = [E::zero(); 9];
                for i in 0..(EACH >> (round + 1)) {
                    let mut v = piece.read(raw, 2 * i, reader);
                    let next = piece.read(raw, 2 * i + 1, reader);
                    let dv: Values<L> = std::array::from_fn(|k| next[k] - v[k]);
                    let mut c = self.coefficients(piece, round, 2 * i, w);
                    let right = self.coefficients(piece, round, 2 * i + 1, w);
                    let dc: Coeff<C> = std::array::from_fn(|k| right[k] - c[k]);
                    // Only 0 and 2..9 are sent. The sum fixes the sample at one.
                    result[0] += evaluate(&v, c, &piece.tag, &self.inv, ranges);
                    v = next;
                    c = right;
                    for slot in &mut result[1..] {
                        for (x, y) in v.iter_mut().zip(&dv) {
                            *x += *y
                        }
                        for (x, y) in c.iter_mut().zip(&dc) {
                            *x += *y
                        }
                        *slot += evaluate(&v, c, &piece.tag, &self.inv, ranges);
                    }
                }
                result
            })
            .reduce(|| [E::zero(); 9], |x, y| std::array::from_fn(|i| x[i] + y[i]));
        if round < 2 {
            for (v, h) in msg.iter_mut().zip(self.hist.message(point)) {
                *v += h
            }
        }
        if grouped {
            // The sum of adjacent column selectors removes tau[2].
            // Keep the two previous equality factors and each lane tag.
            let mut m = Moments::new(reader);
            let weights = self
                .eq
                .as_chunks::<2>()
                .0
                .iter()
                .map(|[a, b]| *a + *b)
                .collect::<Vec<_>>();
            for piece in &self.pieces {
                for &lane in &ALL[..L] {
                    if NARROW.contains(&lane) {
                        continue;
                    }
                    let start = (piece.block * L + lane) * (EACH / 8);
                    let cells = &raw[piece.tile][start..start + EACH / 8];
                    for (line, coeff) in cells.as_chunks::<{ K / 8 }>().0.iter().zip(&piece.coeff) {
                        let scale = coeff[3] * piece.tag[lane];
                        for (&p, &x) in line.iter().zip(&weights) {
                            m.add(p, scale * x)
                        }
                    }
                }
            }
            for ((v, t), x) in msg.iter_mut().zip(samples()).zip(m.samples(samples())) {
                *v += x * factor(self.hist.tau[2], t)
            }
        }
        msg
    }

    pub(super) fn advance(&mut self, round: usize, p: E, raw: Option<&[Arc<Slab>]>, reader: &Reader) {
        if let Some(src) = raw {
            self.pieces
                .par_iter_mut()
                .for_each(|piece| piece.advance(src, p, reader));
        }
        if round < 10 {
            fold(&mut self.a, p);
            fold(&mut self.eq, p);
        } else {
            for piece in &mut self.pieces {
                fold_rows(&mut piece.coeff, p)
            }
        }
    }

    // Replace the W_down value in the gate equation and add a fresh
    // check on that same value to the next four weight rounds.
    pub(super) fn columns(
        gates: &mut [Self],
        ch: &mut impl ProofChannel,
        w: &[E],
        xp: &mut [E],
        goal: &mut E,
        compact: bool,
    ) -> Result<()> {
        let index = |i: usize| down(i / 3, i % 3) - if compact { i / 3 } else { 0 };
        let mut claimed = (0..3 * BODY)
            .map(|i| w.get(index(i)).copied().unwrap_or(E::zero()))
            .collect::<Vec<_>>();
        exchange_extension_group::<F, E, _>(ch, site(3, 0), &mut claimed)?;
        let rho = ext_challenges::<E, _>(ch, site(3, 1), claimed.len())?;
        *goal += dot(&claimed, &rho);
        for (i, x) in rho.into_iter().enumerate() {
            xp[index(i)] = x
        }
        // All panels depend on the same 84 values. Bind them once.
        for gate in gates {
            for piece in &mut gate.pieces {
                for (i, c) in piece.coeff.iter_mut().enumerate() {
                    let l = (piece.block * LINES + i) / gate.rows;
                    c[0] *= gate.a[0];
                    c[1] *= gate.a[0];
                    c[3] *= gate.eq[0];
                    if l < BODY {
                        c[2] *= claimed[3 * l + piece.tile]
                    }
                    for x in &mut c[4..] {
                        *x *= gate.a[0];
                    }
                }
            }
        }
        Ok(())
    }

    // Bind the active lanes in each table before the six remaining coordinates.
    pub(super) fn retire(gates: &mut [Self], ch: &mut impl ProofChannel, goal: &mut E) -> Result<()> {
        let mut claims: Vec<E> = gates
            .iter()
            .flat_map(|g| &g.pieces)
            .flat_map(|p| p.data.first().copied().unwrap_or([E::zero(); L]))
            .collect();
        exchange_extension_group::<F, E, _>(ch, site(3, 2), &mut claims)?;
        for (gate, claim) in gates.iter_mut().zip(claims.chunks_exact(9 * L)) {
            gate.claims = claim.to_vec();
            for (piece, values) in gate.pieces.drain(..).zip(claim.as_chunks::<L>().0) {
                *goal -= evaluate(values, piece.coeff[0], &piece.tag, &gate.inv, &ALL[..L]);
            }
        }
        Ok(())
    }

    pub(super) fn bind(&self, u: &[E], ends: &mut Evaluations) {
        let eq = sc::equality(&u[18..]);
        for values in self.claims.chunks_exact(3 * L) {
            let value = eq
                .iter()
                .zip(values)
                .fold(E::zero(), |acc, (&p, &x)| acc + p * (x - e(4)));
            ends.push((u.to_vec(), value))
        }
    }
}

include!("gate_projection.inc");
