// I0451. Keep the first active six-bit blocks of each pole. Move
// back to the ordinary loop before folding into those address bits.
const TILES: usize = 64;
fn retained(c: Shape) -> usize {
    let tile = c.n() / TILES;
    (D * c.t).div_ceil(tile) * tile
}
type Padding<T> = (usize, [T; 2]);
fn restore_tiles<T: Copy>(v: &mut Vec<T>, full: usize, (lanes, tail): Padding<T>) {
    if v.len() == full || full / lanes >= TILES * 4 {
        return;
    }
    let width = full / lanes;
    let keep = v.len() / lanes;
    let mut joined = Vec::with_capacity(full);
    for (i, &c) in tail[..lanes].iter().enumerate() {
        joined.extend_from_slice(&v[i * keep..][..keep]);
        joined.resize((i + 1) * width, c);
    }
    *v = joined;
}

fn lift_layers<T: Copy + Sync + Send>(
    mut v: Vec<T>,
    mut n: usize,
    mut tail: [T; 2],
    combine: impl Fn(T, T) -> T + Sync,
    levels: &mut Vec<Vec<T>>,
    pads: &mut Vec<Padding<T>>,
) -> Vec<T> {
    while n > 2 {
        restore_tiles(&mut v, n, (2, tail));
        let up = v
            .par_chunks_exact(2)
            .with_min_len(2048)
            .map(|a| combine(a[0], a[1]))
            .collect();
        levels.push(v);
        pads.push((2, tail));
        tail = tail.map(|x| combine(x, x));
        v = up;
        n /= 2;
    }
    v
}

fn suffix_msg<T: Copy + Sync>(
    v: &[T],
    x: &[E],
    prefix: E,
    claim: E,
    prior: Option<[E; 2]>,
    (lanes, tail): Padding<T>,
    endpoint: impl Fn(&T, &T) -> E + Sync,
    leading: impl Fn(&[T]) -> E + Sync,
) -> Quadratic {
    let total = 2 << x.len();
    if v.len() == total {
        return tree_message(v, x, prefix, claim, prior, endpoint, leading);
    }
    let stride = total / lanes;
    let group = (stride / TILES).min(1024);
    let blocks = stride / group;
    let used = v.len() / (lanes * group);
    assert_eq!(used * lanes * group, v.len());
    let low = group.ilog2() as usize - 1;
    let inner = sc::equality(&x[1..low]);
    let outer = sc::equality(&x[low..]);
    let at = 2 * usize::from(x[0] == E::zero());
    let block = |i: usize| {
        let mut a = E::zero();
        let mut k = E::zero();
        let w = outer[i / used * blocks + i % used];
        for (&r, q) in inner.iter().zip(v[i * group..][..group].chunks_exact(4)) {
            if prior.is_none() {
                a += r * endpoint(&q[at], &q[at + 1]);
            }
            k += r * leading(q);
        }
        [w * a, w * k]
    };
    let add = |[a, b]: [E; 2], [c, d]: [E; 2]| [a + c, b + d];
    let [mut a, k] = if lanes * used >= 16 && group >= 64 {
        (0..lanes * used)
            .into_par_iter()
            .with_min_len(4)
            .map(block)
            .reduce(|| [E::zero(); 2], add)
    } else {
        (0..lanes * used).map(block).fold([E::zero(); 2], add)
    };
    if prior.is_none() {
        for (i, c) in tail[..lanes].iter().enumerate() {
            a += sum(&outer[i * blocks + used..(i + 1) * blocks]) * endpoint(c, c);
        }
    }
    let end = prefix * a;
    let (a, d) = if let Some([l, r]) = prior {
        (prefix * l, prefix * (r - l))
    } else if x[0] == E::zero() {
        (claim, end - claim)
    } else {
        (
            end,
            (claim - end) * jolt_field::Field::inverse(&x[0]).expect("nonzero"),
        )
    };
    Quadratic {
        a,
        d,
        k: prefix * k,
    }
}

#[cfg(test)]
#[test]
fn suffix_transcript() -> Result<()> {
    let z = [E::new(scalar(7), scalar(11)), E::new(scalar(5), scalar(13))];
    for bits in [10, 14] {
        let n = 1usize << bits;
        for b in [1, 33, 35, 55, 63, 64] {
            let count = b * (n / TILES);
            let trace = |m: usize| -> Result<Vec<u8>> {
                let mut ch = new_prover_channel(TAG);
                let mut v = vec![Frac(E::zero(), E::zero()); m];
                let mut u = vec![[0u16; 2]; m];
                for i in 0..count - 1 {
                    v[i] = Frac(z[1] * el((i + 8) as i64), el(i as i64 - 7));
                    u[i] = [i as u16, 65535 - i as u16];
                }
                paired(&mut ch, 2000, bits, z, Some(v))?;
                product(&mut ch, 5, bits + 1, z, Some(&u))?;
                Ok(ch.narg_string().to_vec())
            };
            assert_eq!(trace(count)?, trace(n)?);
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn weighted_suffix_edges() {
    let z = [el(51), el(73)];
    for b in [1, 2] {
        let kept = 35 * 8;
        let mut short = vec![];
        let mut dense = vec![];
        for &t in &z[..b] {
            let row = (0..kept).map(|i| el(i as i64 - 33)).collect::<Vec<_>>();
            short.extend_from_slice(&row);
            dense.extend(row);
            dense.resize(dense.len() + 512 - kept, t);
        }
        let end = |a: &E, b: &E| *a * *b;
        let lead = |v: &[E]| (v[0] - v[2]) * (v[1] - v[3]);
        let mut x = vec![el(7); dense.len().ilog2() as usize - 1];
        for e in [E::zero(), E::one(), el(7)] {
            x[0] = e;
            for y in [E::zero(), E::one(), el(9)] {
                *x.last_mut().unwrap() = y;
                for prior in [None, Some(z)] {
                    let f = tree_message(&dense, &x, el(9), el(18), prior, end, lead);
                    let g = suffix_msg(&short, &x, el(9), el(18), prior, (b, z), end, lead);
                    assert_eq!([f.a, f.d, f.k], [g.a, g.d, g.k]);
                }
            }
        }
    }
}
