// Two complete causal heads per rectangle with a dyadic low axis.
use std::sync::OnceLock;
static CASE: OnceLock<(usize, usize)> = OnceLock::new();
fn len() -> usize {
    CASE.get().unwrap().0
}
fn policy() -> usize {
    CASE.get().unwrap().1
}
fn length() -> usize {
    if policy() == 0 {
        len().next_power_of_two()
    } else {
        len()
    }
}
fn configure(args: &[String]) -> Result<()> {
    let t = args.get(5).ok_or("length")?.parse::<usize>()?;
    let mode = args.get(6).ok_or("layout")?.parse::<usize>()?;
    if !(1..=1024).contains(&t) || mode > 2 {
        return Err("case outside experiment".into());
    }
    CASE.set((t, mode)).unwrap();
    Ok(())
}
#[derive(Clone, Copy, Debug)]
struct Tile {
    pair: usize,
    r: usize,
    c: usize,
    d: usize,
    h: usize,
    vertical: bool,
    base: usize,
}
impl Tile {
    fn part(mut self, k: usize, h: usize, base: usize) -> Self {
        if self.vertical {
            self.c += k;
        } else {
            self.r += k;
        }
        self.h = h;
        self.base = base;
        self
    }
    fn position(self, index: usize, n: usize, real: usize) -> Option<(usize, usize, usize)> {
        let j = index - self.base;
        let (a, b) = (j % self.d, j / self.d);
        let (i, c) = if self.vertical {
            (self.r + a, self.c + b)
        } else {
            (self.r + b, self.c + a)
        };
        let x = if c <= i {
            (self.pair * 2, i, c)
        } else {
            (self.pair * 2 + 1, n - 1 - i, n - c)
        };
        (x.1 < real).then_some(x)
    }
}
#[derive(Debug)]
struct Block {
    bits: usize,
    tiles: Vec<Tile>,
}
fn tree_size(n: usize) -> usize {
    (n.ilog2() as usize).min(CAP)
}
fn price(mut n: usize) -> usize {
    let mut total = 0;
    while n > 0 {
        let b = tree_size(n);
        total += b * b + 4 * b + 2;
        n -= 1 << b;
    }
    total
}
fn schedule(t: usize, n: usize, policy: usize) -> Vec<Block> {
    let mut pending = Vec::new();
    for pair in 0..H / 2 {
        let (mut r, mut c) = (0, 0);
        while r < n && c <= n {
            let (x, y) = (n - r, n + 1 - c);
            let vertical = x >= y;
            let d = 1usize << x.max(y).ilog2();
            let h = x.min(y);
            pending.push(Tile {
                pair,
                r,
                c,
                d,
                h,
                vertical,
                base: 0,
            });
            if vertical {
                r += d;
            } else {
                c += d;
            }
        }
    }
    pending.sort_by_key(|a| std::cmp::Reverse(a.d));
    let live = H / 2 * t * (t + 1);
    let mut room = match policy {
        0 => H / 2 * n * n + 256 * n,
        1 => live,
        _ => (0..=CAP)
            .map(|k| live.div_ceil(1usize << k) << k)
            .filter(|&v| 100 * v <= 101 * live)
            .min_by_key(|&n| (price(n), n))
            .unwrap(),
    };
    let mut list: Vec<Block> = Vec::new();
    let mut left = 0;
    for tile in pending {
        let mut h = tile.h;
        while h != 0 {
            if left == 0 {
                let bits = tree_size(room);
                left = 1 << bits;
                room -= left;
                list.push(Block {
                    bits,
                    tiles: Vec::new(),
                });
            }
            let b = list.last_mut().unwrap();
            assert_eq!(left % tile.d, 0);
            let m = h.min(left / tile.d);
            b.tiles.push(tile.part(tile.h - h, m, (1 << b.bits) - left));
            left -= tile.d * m;
            h -= m;
        }
    }
    // At one token the padded control has a wholly vacant final block.
    while room != 0 {
        let bits = tree_size(room);
        list.push(Block {
            bits,
            tiles: Vec::new(),
        });
        room -= 1 << bits;
    }
    list
}
fn blocks(p: &Public) -> Vec<Block> {
    assert!(p.local.is_empty());
    schedule(len(), length(), policy())
}
// Enumerate an arbitrary contiguous subset of equality weights by
// descending only branches intersecting the requested interval.
fn window(x: &[E], i: usize, n: usize) -> Vec<E> {
    fn fill(x: &[E], i: usize, w: E, buf: &mut [E]) {
        if buf.is_empty() {
            return;
        }
        if x.is_empty() {
            assert_eq!(buf.len(), 1);
            buf[0] = w;
            return;
        }
        let k = x.len() - 1;
        let half = 1usize << k;
        let p = w * x[k];
        let (a, b) = buf.split_at_mut(half.saturating_sub(i).min(buf.len()));
        fill(&x[..k], i, w - p, a);
        fill(&x[..k], i.saturating_sub(half), p, b);
    }
    assert!(i + n <= 1 << x.len());
    let mut y = vec![E::zero(); n];
    fill(x, i, E::one(), &mut y);
    y
}
impl Block {
    fn bits(&self) -> usize {
        self.bits
    }
    fn leaves(&self, _: &Public, g: &GapList, d: &Directions) -> Vec<Frac> {
        let (n, t) = (length(), len());
        let mut v = vec![Frac(E::zero(), E::zero()); 1 << self.bits];
        v.par_chunks_mut(8192).enumerate().for_each(|(k, chunk)| {
            let first = k * 8192;
            let a = self.tiles.partition_point(|x| x.base + x.d * x.h <= first);
            for &tile in &self.tiles[a..] {
                if tile.base >= first + chunk.len() {
                    break;
                }
                for i in
                    tile.base.max(first)..(tile.base + tile.h * tile.d).min(first + chunk.len())
                {
                    if let Some((h, r, c)) = tile.position(i, n, t) {
                        let gap = g[h][r * (r + 1) / 2 + c];
                        chunk[i - first] =
                            Frac(d.u + d.a[h * t + r] * d.v[h / 2 * t + c], -el(gap.into()));
                    }
                }
            }
        });
        v
    }
    fn read(&self, p: &Public, d: &Directions, r: &[E], z: E) -> Frac {
        let n = length();
        let t = len();
        let (mu, gap) = self
            .tiles
            .par_iter()
            .map(|tile| {
                let k = tile.d.ilog2() as usize;
                let low = sc::equality(&r[..k]);
                let high = window(&r[k..], tile.base / tile.d, tile.h);
                let (rows, cols) = if tile.vertical {
                    (&low, &high)
                } else {
                    (&high, &low)
                };
                let mut mu = E::zero();
                let mut gap = E::zero();
                for mirror in [false, true] {
                    let h = 2 * tile.pair + usize::from(mirror);
                    let lo = if mirror {
                        n - tile.r - rows.len()
                    } else {
                        tile.r
                    };
                    let mut j = if mirror {
                        n + 1 - tile.c - cols.len()
                    } else {
                        tile.c
                    };
                    let end = j + cols.len();
                    let mut keys = [E::zero(); D];
                    let (mut mass, mut val) = (E::zero(), E::zero());
                    for i in lo..(lo + rows.len()).min(t) {
                        while j < end && j <= i {
                            let b = cols[if mirror { n - j - tile.c } else { j - tile.c }];
                            let at = h / 2 * t + j;
                            mass += b;
                            val += b * d.v[at];
                            for (x, &y) in keys.iter_mut().zip(&p.k[at * D..]) {
                                *x += scale(b, y.into());
                            }
                            j += 1;
                        }
                        let a = rows[if mirror {
                            n - 1 - i - tile.r
                        } else {
                            i - tile.r
                        }];
                        let idx = h * t + i;
                        mu += a * (d.u * mass + d.a[idx] * val);
                        let score = keys
                            .iter()
                            .zip(&p.q[idx * D..])
                            .fold(E::zero(), |s, (&u, &v)| s + scale(u, v.into()));
                        gap += a * (scale(mass, d.max[idx]) - score);
                    }
                }
                (mu, gap)
            })
            .reduce(|| (E::zero(), E::zero()), |(a, b), (c, d)| (a + c, b + d));
        Frac(mu, z - gap)
    }
}
#[test]
fn exact_visits() {
    for t in [1, 2, 3, 7, 10, 15, 16, 19, 31, 64, 65, 129] {
        for variant in 0..3 {
            let n = if variant == 0 {
                usize::next_power_of_two(t)
            } else {
                t
            };
            let list = schedule(t, n, variant);
            let mut cover = vec![false; t * (t + 1)];
            for tile in list.iter().flat_map(|b| &b.tiles).filter(|x| x.pair == 3) {
                for i in tile.base..tile.base + tile.d * tile.h {
                    if let Some((h, q, k)) = tile.position(i, n, t) {
                        assert!(q < t && k <= q);
                        let j = (h % 2) * t * (t + 1) / 2 + q * (q + 1) / 2 + k;
                        assert!(!std::mem::replace(&mut cover[j], true));
                    }
                }
            }
            assert!(cover.iter().all(|&x| x));
        }
    }
    let x = (0..9).map(|i| el(3 * i - 5)).collect::<Vec<_>>();
    let dense = sc::equality(&x);
    assert_eq!(dot(&dense, &vec![el(1); dense.len()]), el(1));
    for i in 0..512 {
        for j in [1, 13, 45, 108] {
            let j = j.min(512 - i);
            assert_eq!(window(&x, i, j), &dense[i..i + j]);
        }
    }
}
