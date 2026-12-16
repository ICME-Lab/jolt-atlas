// Low bits are columns. Each block starts and ends at a head boundary.
#[derive(Clone, Copy, Debug)]
enum Block {
    Full(usize),
    Window(usize),
    Tail,
}

fn blocks(p: &Public) -> Vec<Block> {
    let mut blocks = (0..p.full.len())
        .step_by(1 << (CAP - 19))
        .map(Block::Full)
        .collect::<Vec<_>>();
    if p.local.is_empty() {
        blocks.push(Block::Tail);
    } else {
        blocks.extend(
            (0..p.local.len())
                .step_by(1 << (CAP - 17))
                .map(Block::Window),
        );
    }
    blocks
}
impl Block {
    fn bits(self) -> usize {
        if matches!(self, Block::Tail) {
            18
        } else {
            CAP
        }
    }
    fn slot(self, p: &Public, index: usize) -> Option<(usize, usize, usize)> {
        match self {
            Self::Full(h) => {
                let head = p.full[h + (index >> 19)];
                let (r, c) = ((index >> 10) & 511, index & 1023);
                Some(if c <= r {
                    (head, r, c)
                } else {
                    (head, T - 1 - r, T - 1 - c)
                })
            }
            Self::Window(h) => {
                let a = h + (index >> 17);
                let (i, c) = ((index >> 7) & 1023, index & 127);
                if i >= c {
                    let j = if c < 32 { c } else { c + (i - c) / 96 * 96 };
                    Some((p.local[a], i, j))
                } else if i < 8 && c >= 64 && a < p.full.len() {
                    let j = 512 + i * 64 + c - 64;
                    Some((p.full[a], j, j))
                } else {
                    None
                }
            }
            Self::Tail => {
                let j = 512 + (index & 511);
                p.full.get(index >> 9).map(|&h| (h, j, j))
            }
        }
    }
    fn leaves(self, p: &Public, g: &GapList, d: &Directions) -> Vec<Frac> {
        (0..1 << self.bits())
            .into_par_iter()
            .with_min_len(4096)
            .map(|index| {
                self.slot(p, index)
                    .map_or(Frac(E::zero(), E::zero()), |(h, i, j)| {
                        let local = p.mask[h / 2] != 0;
                        let col = if local && j >= 32 {
                            j - (i + 1).saturating_sub(128)
                        } else {
                            j
                        };
                        let gap = g[h][start(local, i) + col];
                        Frac(d.u + d.a[h * T + i] * d.v[h / 2 * T + j], -el(gap.into()))
                    })
            })
            .collect()
    }
    // This reader uses only the public Q,K,V, the bound advice and the challenges.
    // It never visits a row's full set of keys to evaluate a terminal.
    fn read(self, p: &Public, d: &Directions, r: &[E], z: E) -> Frac {
        assert_eq!(self.bits(), r.len());
        let (low, middle) = match self {
            Self::Tail => (9, 9),
            Self::Window(_) => (7, 17),
            Self::Full(_) => (10, 19),
        };
        let col = sc::equality(&r[..low]);
        let row = sc::equality(&r[low..middle]);
        let high = sc::equality(&r[middle..]);
        let (num, gap) = high
            .par_iter()
            .enumerate()
            .map(|(a, &factor)| {
                let (mut mu, mut key) = (E::zero(), E::zero());
                let mut diagonal = |h: usize, j: usize, w: E| {
                    mu += w * (d.u + d.a[h * T + j] * d.v[h / 2 * T + j]);
                    key += scale(w, d.max[h * T + j] - p.score(h, j, j));
                };
                match self {
                    Self::Full(first) => {
                        let h = p.full[first + a];
                        for reverse in [false, true] {
                            let (m, g) = rectangle(p, d, h, &row, &col, false, reverse);
                            mu += m;
                            key += g;
                        }
                    }
                    Self::Window(first) => {
                        if let Some(&h) = p.full.get(first + a) {
                            for i in 0..512 {
                                diagonal(h, 512 + i, row[i / 64] * col[64 + i % 64]);
                            }
                        }
                        let (m, g) = rectangle(p, d, p.local[first + a], &row, &col, true, false);
                        mu += m;
                        key += g;
                    }
                    Self::Tail => {
                        if let Some(&h) = p.full.get(a) {
                            for (i, &w) in col.iter().enumerate() {
                                diagonal(h, 512 + i, w);
                            }
                        }
                    }
                }
                (mu * factor, key * factor)
            })
            .reduce(|| (E::zero(), E::zero()), |(x, y), (a, b)| (x + a, y + b));
        Frac(num, z - gap)
    }
}

fn rectangle(
    p: &Public,
    d: &Directions,
    h: usize,
    row: &[E],
    col: &[E],
    local: bool,
    reverse: bool,
) -> (E, E) {
    let mut keys = [E::zero(); D];
    let (mut mass, mut val, mut mu, mut gap) = (E::zero(), E::zero(), E::zero(), E::zero());
    for i in 0..if local || reverse { T } else { T / 2 } {
        let update = |keys: &mut [E; D], mass: &mut E, val: &mut E| {
            let c = if reverse {
                T - 1 - i
            } else if local && i >= 32 {
                32 + (i - 32) % 96
            } else {
                i
            };
            let w = col[c];
            let j = h / 2 * T + i;
            if local && i >= 128 {
                *val += w * (d.v[j] - d.v[j - 96]);
                for (k, x) in keys.iter_mut().enumerate() {
                    *x += scale(
                        w,
                        i64::from(p.k[j * D + k]) - i64::from(p.k[(j - 96) * D + k]),
                    );
                }
            } else {
                *mass += w;
                *val += w * d.v[j];
                for (k, x) in keys.iter_mut().enumerate() {
                    *x += scale(w, p.k[j * D + k].into());
                }
            }
        };
        if !reverse {
            update(&mut keys, &mut mass, &mut val);
        }
        if !reverse || i >= T / 2 {
            let v = h * T + i;
            let a = row[if reverse { T - 1 - i } else { i }];
            mu += a * (d.u * mass + d.a[v] * val);
            let mut score = E::zero();
            for (k, &x) in keys.iter().enumerate() {
                score += scale(x, p.q[v * D + k].into());
            }
            gap += a * (scale(mass, d.max[v]) - score);
        }
        if reverse {
            update(&mut keys, &mut mass, &mut val);
        }
    }
    (mu, gap)
}
