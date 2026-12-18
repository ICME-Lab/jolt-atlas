//! F4219 and F5489-F5492. The secondary products in the key slots
//! are scalar head equations, with a different coordinate assignment.
use crate::{
    check,
    linear::{scaled, sum, Linear},
    lookup::Lookup,
    model::*,
    ranges::Ranges,
    wire::{dot, eq, num, scale, Wire},
    Result,
};
use jolt_field::{Field, Zero};
use qwen3_akita::E;

const NQ: usize = L * 8;
const NY: usize = L * 40;
fn times(x: &[E], y: &[E]) -> Vec<E> {
    x.iter().zip(y).map(|(&a, &b)| a * b).collect()
}
struct Moments {
    tag: Vec<E>,
    clock: Vec<E>,
    z: E,
    mix: Vec<E>,
    lane: Vec<E>,
    time: Vec<E>,
    plane: Vec<E>,
}
impl Moments {
    fn weight(&self, j: usize, k: usize) -> E {
        self.plane[NQ + 3 * k + j / K] * self.lane[j % K]
    }
    fn right(&self, j: usize, k: usize) -> E {
        self.mix[1] * self.weight(j, k)
    }
    fn rows(&self, f: &mut Linear, r: &Ranges) {
        let clock = times(&self.time, &self.clock);
        let cs = sum(&self.clock);
        let ct = sum(&clock);
        for p in 0..3 {
            let a = &r.plane[RHEAD + p..];
            let (i, j, k) = (a[0], a[3], a[6]);
            let h = scale(i, 128) - scale(j, 64);
            let limb = [
                h,
                scale(h, BASE),
                h,
                scale(h, BASE),
                -scale(i, BASE),
                -scale(j, BASE),
                E::zero(),
                -k,
                scale(j - i, 65535) + k + k,
                E::zero(),
                scale(i, 65537) - j + k,
                E::zero(),
            ];
            let mut constant = vec![vec![E::zero(); K]; 12];
            let mut timed = constant.clone();
            let mut mask = vec![E::zero(); K];
            for (idx, v) in mask.iter_mut().enumerate() {
                let b = p * K + idx;
                if b >= NY {
                    break;
                }
                *v = r.lane[1][idx];
                let t = &self.tag[7 * b..];
                let x: [E; 7] = std::array::from_fn(|l| self.mix[0] * self.z * self.weight(b, l));
                let y: [E; 7] = std::array::from_fn(|l| self.right(b, l));
                f.goal += cs * (scale(t[1], 32768) + scale(t[6], BASE));
                let m = -y[1] * t[6];
                let h = x[0] + scale(x[3], 64);
                let a = h + x[6];
                let g = y[0] * t[0] - scale(y[2] * t[5], 64);
                let zero = E::zero();
                let u = [
                    a,
                    scale(a, BASE),
                    h,
                    scale(h, BASE),
                    zero,
                    zero,
                    x[4] + x[4],
                    x[3],
                    x[1],
                    zero,
                    x[2] - x[4],
                    x[5],
                ];
                let w = [
                    g,
                    scale(g, BASE),
                    g,
                    scale(g, BASE),
                    zero,
                    zero,
                    m + m + y[2] * t[4],
                    zero,
                    zero,
                    y[1] * t[1],
                    y[1] * t[3] + y[2] * t[2] - m,
                    zero,
                ];
                for j in 0..12 {
                    constant[j][idx] = u[j];
                    timed[j][idx] = w[j]
                }
                f.goal -= x[1] + x[4] - scale(x[6], 4295)
                    + ct * (m
                        + y[2] * (scale(t[6], BASE) - t[2] - t[3])
                        + (y[3] + y[4]) * t[6]
                        + y[5] * (t[5] - t[6])
                        + scale(y[6] * t[0], 4));
            }
            f.goal -= sum(&mask) * (scale(j, BASE) - scale(i, 65537) - k);
            for (i, (x, y)) in constant.into_iter().zip(timed).enumerate() {
                let dst = HEAD + 3 * i + p;
                f.word(dst, r.time[1].clone(), scaled(&mask, limb[i]));
                f.word(dst, self.time.clone(), x);
                f.word(dst, clock.clone(), y);
            }
        }
    }
    fn lanes(&self, f: &mut Linear, r: &Ranges, c: &Registration) {
        let half = num(9223372036854775779);
        let inv = num(BASE).inverse().unwrap();
        let tu = times(&self.time, &r.time[1]);
        let tv = times(&self.time, &r.time[0]);
        f.rotary = [r.time[1].clone(), tv.clone()];
        let su = sum(&tu);
        let sv = sum(&tv);
        for p in 0..L * 10 {
            let layer = p / 10;
            let mut g = vec![E::zero(); K];
            let mut h = g.clone();
            let mut low = g.clone();
            let mut high = g.clone();
            let mut aux = g.clone();
            let u = scaled(&r.lane[1], r.plane[LOW + p]);
            let v = scaled(&r.lane[0], r.plane[AUX + p]);
            f.goal += half * r.plane[LOW + p];
            for a in 0..4 {
                let j = 4 * p + a;
                let s = self.right(j, 2);
                let d = self.right(j, 3);
                let step = self.right(j, 4);
                let z = self.right(j, 5);
                let cols = a * 128..a * 128 + 128;
                f.goal -= su * sum(&u[cols.clone()]) * (s * (half + num(BASE)) + d * half - z)
                    + sv * sum(&v[cols.clone()]) * z * half;
                for k in cols {
                    g[k] = -s * v[k];
                    h[k] = (-s + inv * (z - d - step)) * u[k];
                    aux[k] = s * v[k];
                    low[k] = -d * u[k];
                    high[k] = -z * v[k];
                }
            }
            f.word(AUX + p, r.time[1].clone(), u.clone());
            f.word(AUX + p, r.time[0].clone(), v);
            f.word(AUX + p, tv.clone(), g);
            f.word(AUX + p, tu.clone(), h);
            f.rank(ROT + p, tu.clone(), low);
            f.rank(ROT + p, tv.clone(), high);
            let power = &c.exp[48 * layer + 4 * (p % 10)..];
            let head = &c.head[256 * layer + 128 * usize::from(p % 10 >= 8)..];
            for (index, w) in [u, aux].into_iter().enumerate() {
                for side in 0..2 {
                    let channel = (0..K)
                        .map(|k| {
                            let sign = if side == 1 && k % 128 >= 64 { -1 } else { 1 };
                            scale(
                                w[k ^ (64 * side)],
                                sign * head[k % 128] * (1 << power[k / 128]),
                            )
                        })
                        .collect();
                    f.rope(Y + 12 * layer + p % 10, 2 * index + side, channel);
                }
            }
        }
    }
    fn energy(&self, f: &mut Linear, o: &Lookup, c: &Registration) {
        let clock = times(&self.time, &self.clock);
        let suffix: Vec<_> = o
            .triangle
            .iter()
            .map(|x| f.profile(x.suffix(&self.time)))
            .collect();
        let diagonal = f.profile(times(&self.time, &o.diag));
        for b in 0..10 * L {
            let (l, j) = if b < NQ {
                (b / 8, b % 8)
            } else {
                ((b - NQ) / 2, 8 + b % 2)
            };
            let plane = 10 * l + j;
            let k = self.plane[b];
            let y = Y + 12 * l + j;
            f.rank(y, self.time.clone(), scaled(&self.lane, self.mix[0] * k));
            let coef = self.mix[1] * self.z * k;
            let channels = (0..K)
                .map(|i| {
                    let h = 4 * j + i / 128;
                    scale(
                        coef * self.lane[i] * self.tag[7 * (40 * l + h)],
                        -(128i64 << (2 * c.exp[l * 48 + h])),
                    )
                })
                .collect();
            f.rank(y, clock.clone(), channels);
            if b < NQ {
                f.rank(
                    ROT + plane,
                    self.time.clone(),
                    scaled(&self.lane, self.mix[0] * self.z * k),
                );
                for head in 0..4 {
                    let h = &o.heads[4 * b + head];
                    let w = self.mix[1] * k;
                    f.band(
                        ROT + 10 * l + 8 + j / 4,
                        j % 4 * 128,
                        &self.lane[head * 128..][..128],
                        [(suffix[h.slab], w * h.key), (diagonal, w * h.diag)],
                    );
                }
            }
        }
    }
}
pub fn read(io: &mut Wire, f: &mut Linear, w: &Ranges, o: &Lookup, c: &Registration) -> Result<()> {
    for j in 0..12 * L {
        f.goal -= scale(w.plane[REM + j], 32768);
        f.rank(
            Y + j,
            scaled(&w.time[1], scale(w.plane[REM + j], -BASE)),
            w.lane[1].clone(),
        );
    }
    let tag = io.draw(7 * NY);
    let clock = io.draw(T);
    let v = io.take(3)?;
    f.goal -= v[1];
    let z = io.coin();
    let (p, k) = io.reduce(v[0] + z * (v[1] + z * v[2]), 28, 2)?;
    let x = io.take(2)?;
    check(k == x[0] * x[1], "rotary and causal products")?;
    let mix = io.draw(2);
    f.goal += dot(&mix, &x);
    let m = Moments {
        tag,
        clock,
        z,
        mix,
        lane: eq(&p[..9]),
        time: eq(&p[9..19]),
        plane: eq(&p[19..]),
    };
    m.rows(f, w);
    m.lanes(f, w, c);
    m.energy(f, o, c);
    Ok(())
}
