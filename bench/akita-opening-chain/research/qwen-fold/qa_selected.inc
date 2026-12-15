// I0166. Combine the shifted key, the diagonal exchange and the
// missing V term before checking the address. Head h uses KV head h/2.
struct Pick {
    score: Rect,
    gain: [E; 16],
    col: Vec<E>,
    time: Vec<E>,
    frac: Option<(Rect, E)>,
}

impl Pick {
    // Coefficients of K[p], B[p](K[p]-K[i]), V[p], C[p](V[p]-V[i]).
    // The last coefficient includes the minus sign in F0858.
    fn factors(&self, w: &Weighted, peak: E, h: usize, i: usize) -> [E; 4] {
        let t = self.time.len();
        let u = self.gain[h] * self.time[i];
        let r = u * self.score.mass[i];
        if i < t / 2 {
            return [r, E::zero(), E::zero(), E::zero()];
        }
        let (f, a) = self.frac.as_ref().unwrap();
        let s = w.s[h * t + i];
        let j = t - 1 - i;
        [r, u * self.score.a[j], peak * s, -*a * f.g[h] * f.a[j] * s]
    }
    fn reversed(&self, j: usize) -> [E; 2] {
        let i = self.time.len() - 1 - j;
        [self.score.b[i], self.frac.as_ref().unwrap().0.b[i]]
    }
}

pub(super) fn address_bits(t: usize, layers: &[Layer]) -> Result<Arc<Vec<i16>>> {
    let d = bits(t);
    if !matches!(d, 6 | 8 | 10) || layers.len() != BODY || t != 1 << d {
        return Err("selected index width".into());
    }
    let mut a = vec![0; (d / 2) * t * K];
    for (layer, l) in layers.iter().enumerate() {
        for h in 0..16 {
            for (i, &p) in l.keys(t, h).iter().enumerate() {
                if p > i {
                    return Err("noncausal witness key".into());
                }
                for j in 0..d {
                    a[(j / 2 * t + i) * K + (j % 2) * HEADS + 16 * layer + h] = ((p >> j) & 1) as i16;
                }
            }
        }
    }
    Ok(Arc::new(a))
}

// F0859. Two sets of three scatter sums on a common key axis.
type ByKey = [E; 10];
fn by_key(x: ByKey) -> E {
    let [k, v, b, c, r, s, sk, w, t, tv] = x;
    k * r + b * (k * s - sk) + v * w + c * (v * t - tv)
}

fn key_weights(q: &Context, books: &[Book], tables: &[Weighted]) -> Vec<ByKey> {
    let t = q.d.t;
    let mut out = vec![[E::zero(); 10]; HEADS * t];
    out.par_chunks_mut(16 * t)
        .zip(&q.layers)
        .zip(books)
        .zip(tables)
        .for_each(|(((y, l), book), w)| {
            let pick = book.address.as_ref().unwrap();
            for kv in 0..8 {
                let k = l.full(t, ROT + 16 + kv);
                for (i, row) in k.chunks_exact(D).enumerate() {
                    let ki = row
                        .iter()
                        .zip(&pick.col)
                        .fold(E::zero(), |s, (&x, &a)| s + el(i64::from(x)) * a);
                    let vi = w.v[kv * t + i];
                    let [b, c] = pick.reversed(i);
                    for h in 2 * kv..2 * kv + 2 {
                        y[h * t + i][..4].copy_from_slice(&[ki, vi, b, c]);
                    }
                }
            }
            let peak = el(q.d.exp[0]);
            for (h, g) in y.chunks_exact_mut(t).enumerate() {
                for (i, &p) in l.keys(t, h).iter().enumerate() {
                    let [r, s, wv, d] = pick.factors(w, peak, h, i);
                    let [k, v, ..] = g[i];
                    let a = &mut g[p];
                    a[4] += r;
                    a[5] += s;
                    a[6] += s * k;
                    a[7] += wv;
                    a[8] += d;
                    a[9] += d * v;
                }
            }
        });
    out
}

// The first two fields will also be authenticated as linear projections
// of the original K,V planes in the common attention reduction.
type ByRow = [E; 18];
fn conditions(q: &Context, book: &Book, w: &Weighted, h: usize, i: usize) -> [E; 4] {
    book.address.as_ref().unwrap().factors(w, el(q.d.exp[0]), h, i)
}
fn row_weights(q: &Context, books: &[Book], tables: &[Weighted], old: &[ByKey], a: &[E], guard: &[E]) -> Vec<ByRow> {
    let t = q.d.t;
    let d = bits(t);
    let words = q.addresses.as_ref().unwrap();
    (0..HEADS * t)
        .into_par_iter()
        .with_min_len(1024)
        .map(|k| {
            let (h, i) = (k / t, k % t);
            let mut x = [E::zero(); 18];
            x[..2].copy_from_slice(&old[k][..2]);
            if h < 16 * BODY {
                let j = h / 16;
                let weights = conditions(q, &books[j], &tables[j], h % 16, i);
                for u in 0..4 {
                    x[2 + u] = a[h] * weights[u];
                }
            }
            x[6] = guard[k];
            x[7] = if i >= q.d.rows || h >= 16 * BODY {
                E::one()
            } else {
                E::zero()
            };
            for j in 0..d {
                x[8 + j] = el(i64::from(words[(j / 2 * t + i) * K + j % 2 * HEADS + h]));
            }
            x
        })
        .collect()
}

struct KeyEnd<'a> {
    point: &'a [E],
    read: [E; 4],
    mix: &'a [E],
}
impl KeyEnd<'_> {
    // F0860, F0863 and F0866. Scan low bits first. Each higher
    // unequal bit overrides the comparison of the lower bits.
    fn query(&self, x: &ByRow, i: &[E]) -> E {
        let [k, v, b, c] = self.read;
        let mut eq = E::one();
        let mut gt = E::zero();
        let mut bad = E::zero();
        let mut value = E::zero();
        let d = self.point.len();
        for j in 0..d {
            let p = x[j + 8];
            let r = self.point[j];
            eq *= E::one() - r + p * (twice(r) - E::one());
            gt = p * (E::one() - i[j]) + (E::one() - i[j] + p * (twice(i[j]) - E::one())) * gt;
            bad += self.mix[j] * p * (p - E::one());
            value += p * el(1 << j);
        }
        let main = k * x[2] + b * x[3] * (k - x[0]) + v * x[4] + c * x[5] * (v - x[1]);
        eq * main + x[6] * (bad + self.mix[d] * gt + self.mix[d + 1] * value * x[7])
    }

    fn message(&self, rows: &[ByRow], pt: &[E]) -> [E; 12] {
        let d = self.point.len();
        let k = pt.len();
        let zero = E::zero();
        let one = E::one();
        rows.par_chunks_exact(2)
            .enumerate()
            .with_min_len(512)
            .map(|(u, y)| {
                let mut pos = [zero; 10];
                let prefix = d.min(k);
                pos[..prefix].copy_from_slice(&pt[..prefix]);
                for j in k + 1..d {
                    if (u >> (j - k - 1)) & 1 != 0 {
                        pos[j] = one;
                    }
                }
                let mut ans = [zero; 12];
                let mut x = y[0];
                let mut diff = [zero; 18];
                for j in 0..8 + d {
                    diff[j] = y[1][j] - x[j];
                }
                for (j, a) in ans[..d + 2].iter_mut().enumerate() {
                    if j != 0 {
                        for r in 0..8 + d {
                            x[r] += diff[r];
                        }
                        if k < d {
                            pos[k] += one;
                        }
                    }
                    *a = self.query(&x, &pos);
                    if j == 0 {
                        x = y[1];
                        if k < d {
                            pos[k] = one;
                        }
                    }
                }
                ans
            })
            .reduce(|| [zero; 12], plus)
    }
}

// The original round helper handles degrees up to four. The address
// guard uses up to twelve. Interpolate at 0,1,...,d by forward differences.
fn key_eval(samples: &mut [E], x: E) -> Result<E> {
    let mut sum = samples[0];
    let mut choose = E::one();
    for j in 1..samples.len() {
        for i in 0..samples.len() - j {
            samples[i] = samples[i + 1] - samples[i];
        }
        let t = el(j as i64);
        choose *= (x - t + E::one()) * t.inverse().ok_or("key interpolation")?;
        sum += choose * samples[0];
    }
    Ok(sum)
}

fn key_round(ch: &mut impl ProofChannel, j: usize, msg: &mut [E], goal: &mut E) -> Result<E> {
    let at = site(9202, j);
    exchange_extension_group::<F, E, _>(ch, at, msg)?;
    let x: E = ext_challenge(ch, at)?;
    let mut samples = [E::zero(); 13];
    samples[0] = msg[0];
    samples[1] = *goal - msg[0];
    samples[2..=msg.len()].copy_from_slice(&msg[1..]);
    *goal = key_eval(&mut samples[..=msg.len()], x)?;
    Ok(x)
}

fn key_fold<const N: usize>(v: &mut Vec<[E; N]>, x: E) {
    if v.len() >= 16384 {
        *v = v
            .par_chunks_exact(2)
            .with_min_len(1024)
            .map(|p| line(p[0], p[1], x))
            .collect();
    } else {
        let n = v.len() / 2;
        for i in 0..n {
            v[i] = line(v[2 * i], v[2 * i + 1], x);
        }
        v.truncate(n);
    }
}

pub(super) fn select(
    ch: &mut impl ProofChannel,
    q: &Context,
    books: &mut [Book],
    tables: &[Weighted],
) -> Result<AddressClaim> {
    let t = q.d.t;
    let d = bits(t);
    let rounds = d + 9;
    let prove = q.private.is_some();
    if !matches!(d, 6 | 8 | 10)
        || books.len() != BODY
        || tables.len() != BODY
        || books
            .iter()
            .any(|b| b.address.as_ref().is_none_or(|p| p.frac.is_none()))
    {
        return Err("missing selected key query".into());
    }
    let original = if prove {
        key_weights(q, books, tables)
    } else {
        Vec::new()
    };
    let mut z = [original.par_iter().map(|&v| by_key(v)).reduce(E::zero, |x, y| x + y)];
    exchange_extension_group::<F, E, _>(ch, site(9200, 0), &mut z)?;
    books[0].goal -= z[0];
    let mut goal = z[0];
    let mut keys = vec![];
    let mut pt = vec![];
    for j in 0..rounds {
        let live = if j == 0 { &original } else { &keys };
        let mut msg = live
            .par_chunks_exact(2)
            .with_min_len(512)
            .map(|v| {
                let third = sample(v[0], v[1]);
                [by_key(v[0]), by_key(third), by_key(sample(v[1], third))]
            })
            .reduce(|| [E::zero(); 3], plus);
        let x = sc::round(ch, 9201, j, &mut msg, &mut goal)?;
        if j == 0 {
            keys = original
                .par_chunks_exact(2)
                .with_min_len(1024)
                .map(|p| line(p[0], p[1], x))
                .collect();
        } else {
            key_fold(&mut keys, x);
        }
        pt.push(x);
    }
    let mut kv = [E::zero(); 2];
    if prove {
        kv.copy_from_slice(&keys[0][..2]);
    }
    exchange_extension_group::<F, E, _>(ch, site(9200, 1), &mut kv)?;
    let col = sc::equality(&pt[..d]);
    let head = sc::equality(&pt[d..]);
    let mut read = [kv[0], kv[1], E::zero(), E::zero()];
    for (l, b) in books.iter().enumerate() {
        let pick = b.address.as_ref().unwrap();
        let w = head[16 * l..16 * l + 16].iter().fold(E::zero(), |s, &x| s + x);
        let [a, c] = col.iter().enumerate().fold([E::zero(); 2], |[x, y], (j, &v)| {
            let [s, t] = pick.reversed(j);
            [x + s * v, y + t * v]
        });
        read[2] += a * w;
        read[3] += c * w;
    }
    let guard = ext_challenges::<E, _>(ch, site(9200, 2), rounds)?;
    let mix = ext_challenges::<E, _>(ch, site(9200, 3), d + 2)?;
    let end = KeyEnd {
        point: &pt[..d],
        read,
        mix: &mix,
    };
    let mut rows = if prove {
        row_weights(q, books, tables, &original, &head, &sc::equality(&guard))
    } else {
        vec![]
    };
    drop(original);
    let mut x = Vec::with_capacity(rounds);
    for j in 0..rounds {
        let mut msg = if prove { end.message(&rows, &x) } else { [E::zero(); 12] };
        let r = key_round(ch, j, &mut msg[..d + 2], &mut goal)?;
        x.push(r);
        key_fold(&mut rows, r);
    }
    let mut last = vec![E::zero(); 2 + d];
    if prove {
        last[..2].copy_from_slice(&rows[0][..2]);
        last[2..].copy_from_slice(&rows[0][8..8 + d]);
    }
    exchange_extension_group::<F, E, _>(ch, site(9200, 4), &mut last)?;
    let time = sc::equality(&x[..d]);
    let heads = sc::equality(&x[d..]);
    let mut y = [E::zero(); 18];
    y[..2].copy_from_slice(&last[..2]);
    y[8..8 + d].copy_from_slice(&last[2..]);
    let peak = el(q.d.exp[0]);
    if tables[0].shared.is_some() {
        for (l, table) in tables.iter().enumerate() {
            let pick = books[l].address.as_ref().unwrap();
            let rows = table.shared.as_ref().ok_or("missing shared rows")?;
            let v = rows.terminal(pick, peak, &time, &head[16 * l..], &heads[16 * l..]);
            for j in 0..4 {
                y[2 + j] += v[j];
            }
        }
    } else {
        for h in 0..16 * BODY {
            let l = h / 16;
            let pick = books[l].address.as_ref().unwrap();
            let r = heads[h] * head[h];
            let a = time.iter().enumerate().fold([E::zero(); 4], |mut s, (i, &p)| {
                let f = pick.factors(&tables[l], peak, h % 16, i);
                for j in 0..4 {
                    s[j] += p * f[j];
                }
                s
            });
            for j in 0..4 {
                y[2 + j] += r * a[j];
            }
        }
    }
    y[6] = x
        .iter()
        .zip(&guard)
        .fold(E::one(), |u, (&s, &w)| u * (E::one() - s - w + twice(s * w)));
    let sum = |a: &[E]| a.iter().fold(E::zero(), |v, &p| v + p);
    y[7] = E::one() - sum(&time[..q.d.rows]) * sum(&heads[..BODY * 16]);
    if end.query(&y, &x[..d]) != goal {
        return Err("selected key terminal".into());
    }
    // Fresh independent weights only after all four scalar claims.
    let coins = ext_challenges::<E, _>(ch, site(9200, 5), 4)?;
    books[0].goal += dot(&coins[..2], &kv) + dot(&coins[2..], &last[..2]);
    for (l, book) in books.iter_mut().enumerate() {
        let pick = book.address.take().unwrap();
        for kv in 0..8 {
            let h = l * 16 + 2 * kv;
            let k = ROT + 16 + kv;
            let v = V + kv;
            let a = head[h] + head[h + 1];
            let u = heads[h] + heads[h + 1];
            book.add(k, coins[0] * a, &col, &pick.col);
            book.add(v, coins[1] * a, &col, &tables[l].x);
            book.add(k, coins[2] * u, &time, &pick.col);
            book.add(v, coins[3] * u, &time, &tables[l].x);
        }
    }
    Ok(AddressClaim {
        words: q.addresses.clone(),
        values: last[2..].to_vec(),
        heads,
        times: time,
        mix: vec![],
        wires: vec![],
    })
}
#[cfg(test)]
mod address_tests {
    use super::*;

    fn e(i: usize) -> E {
        E::new(scalar(17 * i as i64 + 11), scalar(19 - 23 * i as i64))
    }
    #[test]
    fn selected_projection() {
        for t in [2, 4, 8, 64, 256] {
            let mut w = Weighted::new(t);
            w.s.iter_mut().enumerate().for_each(|(i, a)| *a = e(i + 123));
            let rect = |o| Rect::new(t, &(0..bits(8 * t * t)).map(|i| e(o + i)).collect::<Vec<_>>());
            let a = Pick {
                score: rect(21),
                gain: std::array::from_fn(e),
                col: vec![],
                time: (0..t).map(|i| e(i + 9)).collect(),
                frac: Some((rect(33), e(7))),
            };
            let (f, c) = a.frac.as_ref().unwrap();
            let k = (0..t).map(|i| e(i + 47)).collect::<Vec<_>>();
            let v = (0..t).map(|i| e(i + 511)).collect::<Vec<_>>();
            let peak = el(127);
            for h in [0, 7, 15] {
                let s = w.rows(h).0;
                for mode in 0..4 {
                    let p = (0..t)
                        .map(|i| match mode {
                            0 => 0,
                            1 => i,
                            2 => i / 3,
                            _ => (7 * i + 2) % (i + 1),
                        })
                        .collect::<Vec<_>>();
                    let scans = |p: &[usize]| {
                        a.gain[h] * dot(&a.score.centered(p, &a.time), &k) + *c * f.g[h] * dot(&f.pull(p, s), &v)
                    };
                    let old = scans(&p) + peak * (t / 2..t).fold(E::zero(), |acc, i| acc + s[i] * v[p[i]]);
                    let mut grid = vec![[E::zero(); 10]; t];
                    for i in 0..t {
                        let j = p[i];
                        let [b, d] = a.reversed(j);
                        grid[j][..4].copy_from_slice(&[k[j], v[j], b, d]);
                        let [x, y, u, z] = a.factors(&w, peak, h, i);
                        for (value, delta) in grid[j][4..].iter_mut().zip([x, y, y * k[i], u, z, z * v[i]]) {
                            *value += delta;
                        }
                    }
                    let new = scans(&[]) + grid.into_iter().fold(E::zero(), |sum, row| sum + by_key(row));
                    assert_eq!(new, old);
                }
            }
        }
    }

    #[test]
    fn eligibility_and_degree() -> Result<()> {
        for d in [6, 8, 10] {
            let mut mix = [E::zero(); 12];
            mix[d] = E::one();
            let end = KeyEnd {
                point: &mix[..d],
                read: [E::zero(); 4],
                mix: &mix[..d + 2],
            };
            for p in 0..64 {
                for i in 0..64 {
                    let mut x = [E::zero(); 18];
                    x[6] = E::one();
                    let mut pos = [E::zero(); 10];
                    for j in 0..d {
                        x[8 + j] = el((p >> j) & 1);
                        pos[j] = el((i >> j) & 1);
                    }
                    assert_eq!(end.query(&x, &pos), el(i64::from(p > i)));
                }
            }
            let a: ByRow = std::array::from_fn(|i| e(2 * i));
            let b: ByRow = std::array::from_fn(|i| e(2 * i + 1));
            let r = e(131);
            let weights: [E; 12] = std::array::from_fn(|i| e(i + 67));
            let f = KeyEnd {
                point: &weights[..d],
                read: std::array::from_fn(e),
                mix: &weights[..d + 2],
            };
            for k in 0..d + 9 {
                let prefix = (0..k).map(|i| e(i + 900)).collect::<Vec<_>>();
                let msg = f.message(&[a, b], &prefix);
                let query = |t| {
                    let mut bits = [E::zero(); 10];
                    let n = d.min(k);
                    bits[..n].copy_from_slice(&prefix[..n]);
                    if k < d {
                        bits[k] = t;
                    }
                    f.query(&line(a, b, t), &bits)
                };
                let mut samples = vec![query(E::zero()), query(E::one())];
                assert_eq!(samples[0], msg[0]);
                samples.extend_from_slice(&msg[1..d + 2]);
                assert_eq!(key_eval(&mut samples, r)?, query(r));
            }
        }
        Ok(())
    }
}
