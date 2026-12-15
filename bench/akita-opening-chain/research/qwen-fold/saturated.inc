// I0185. Upper gaps are shifted only in the zero tail of exp.
// The revealed list is ordered by layer and physical rectangle position.
const GAP_SHIFTS: [u32; 4] = [0, 32768, 65536, 1008];

fn check_tail(exp: &[i64]) -> Result<()> {
    if exp.len() != 4096 || exp[63..].iter().any(|&v| v != 0) {
        return Err("nonzero upper exponential".into());
    }
    Ok(())
}

fn write_shifts(layers: &[Layer], d: &Data, out: &mut Vec<u8>) -> Result<()> {
    let size = 8 * d.t * d.t;
    for (j, l) in layers.iter().enumerate() {
        if !l.shifts.is_empty() {
            if !d.expanded {
                return Err("unexpected gap shift".into());
            }
            check_tail(&d.exp)?;
            for &(k, delta) in &l.shifts {
                let code = GAP_SHIFTS.iter().position(|&v| v == delta).ok_or("gap shift")?;
                out.extend_from_slice(&((4 * (j * size + k) + code) as u32).to_le_bytes());
            }
        }
    }
    Ok(())
}

fn read_shifts(layers: &mut [Layer], t: usize, rows: usize, exp: &[i64], bytes: &[u8]) -> Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    check_tail(exp)?;
    if !bytes.len().is_multiple_of(4) {
        return Err("unaligned gap shifts".into());
    }
    let size = 8 * t * t;
    let mut last = None;
    for b in bytes.as_chunks::<4>().0 {
        let v = u32::from_le_bytes(*b) as usize;
        let (id, delta) = (v / 4, GAP_SHIFTS[v % 4]);
        let k = id % size;
        let (r, s) = (k / t % (t / 2), k % t);
        let i = if s <= r { r } else { t - 1 - r };
        if delta == 0 || i >= rows || last.is_some_and(|old| old >= id) {
            return Err("invalid gap shift address".into());
        }
        layers
            .get_mut(id / size)
            .ok_or("gap shift layer")?
            .shifts
            .push((k, delta));
        last = Some(id);
    }
    Ok(())
}

fn chi(x: &[E], i: usize) -> E {
    x.iter().enumerate().fold(E::one(), |w, (j, &u)| {
        w * if i & (1 << j) == 0 { E::one() - u } else { u }
    })
}

fn sparse_read(l: &Layer, x: &[E], shift: bool) -> E {
    l.shifts.iter().fold(E::zero(), |v, &(i, d)| {
        let a = chi(x, i);
        v + if shift { a * el(i64::from(d)) } else { a }
    })
}

// Overlap control: subtract 63 bins on both sides of a true zero
// (or deliberately cross the zero boundary in the wrong case).
fn shift_example(layers: &mut [Layer], d: &Data, counts: &mut [u32]) -> Result<()> {
    let Some(mode) = std::env::var_os("AKITA_GAP_EXAMPLE") else {
        return Ok(());
    };
    let wrong = match mode.to_str() {
        Some("zero") => false,
        Some("wrong") => true,
        _ => return Err("unknown gap example".into()),
    };
    if !d.expanded || layers.iter().any(|l| !l.shifts.is_empty()) {
        return Err("gap control requires an empty support".into());
    }
    let mut used = 0;
    for l in layers {
        let words = Arc::get_mut(&mut l.words).ok_or("shared gap example")?;
        for (k, x) in words[U * d.t * D..].iter_mut().enumerate() {
            let u = (i64::from(*x) + H) as usize;
            if u >= 1008 && (d.exp[(u - 1008) >> 4] != 0) == wrong {
                *x -= 1008;
                if !counts.is_empty() {
                    counts[u] -= 1;
                    counts[u - 1008] += 1;
                }
                l.shifts.push((k, 1008));
                used += 1;
                if wrong || l.shifts.len() == 2 {
                    break;
                }
            }
        }
        if wrong && used == 1 {
            break;
        }
    }
    if used == 0 {
        return Err("no eligible example gap".into());
    }
    eprintln!("gap overlap marks {used}");
    Ok(())
}

// Keep the original fast pair kernel for the unmarked terms. An
// additive numerator change is linear even if both lanes are marked.
struct Marked<'a> {
    inner: &'a dyn FractionPairs,
    layers: &'a [Layer],
    size: usize,
    beta: E,
}

impl FractionPairs for Marked<'_> {
    fn at(&self, i: usize) -> [Frac; 2] {
        let mut v = self.inner.at(i);
        for (lane, pair) in v.iter_mut().enumerate() {
            let l = &self.layers[2 * (i / self.size) + lane];
            if l.shifts.binary_search_by_key(&(i % self.size), |a| a.0).is_ok() {
                pair.0 += self.beta;
            }
        }
        v
    }

    fn leading(&self, suffix: &[E], rho: E) -> E {
        let mut v = self.inner.leading(suffix, rho);
        for (j, l) in self.layers.iter().enumerate() {
            let other = 1 - j % 2;
            for &(k, _) in &l.shifts {
                let i = j / 2 * self.size + k;
                let [a, b] = [i & !1, i | 1].map(|x| self.inner.at(x)[other].1);
                v += chi(suffix, i / 2) * self.beta * if i % 2 == 0 { a - b } else { b - a };
            }
        }
        v
    }

    fn folded(&self, pairs: usize, alpha: E) -> Vec<Frac> {
        let mut v = self.inner.folded(pairs, alpha);
        for (j, l) in self.layers.iter().enumerate() {
            for &(k, _) in &l.shifts {
                let i = j / 2 * self.size + k;
                v[(i & !1) + j % 2].0 += self.beta * if i % 2 == 0 { E::one() - alpha } else { alpha };
            }
        }
        v
    }
}

#[test]
fn shift_order() -> Result<()> {
    let t = 64;
    let mut l = [Layer::new(vec![]), Layer::new(vec![])];
    let v = vec![0; 4096];
    let words = |ids: &[u32]| ids.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    read_shifts(&mut l, t, 64, &v, &words(&[1, 6, 4 * 32768 + 3]))?;
    assert_eq!(l[0].shifts, [(0, 32768), (1, 65536)]);
    assert_eq!(l[1].shifts, [(0, 1008)]);
    let x = (0..15).map(|j| el(2 * j + 3)).collect::<Vec<_>>();
    let w = sc::equality(&x);
    assert_eq!(sparse_read(&l[0], &x, true), w[0] * el(32768) + w[1] * el(65536));
    assert_eq!(sparse_read(&l[0], &x, false), w[0] + w[1]);
    for bad in [
        vec![0],
        words(&[0]),
        words(&[1, 2]),
        words(&[5, 1]),
        words(&[4 * 65536 + 2]),
        words(&[5]),
        words(&[4 * 64 + 1]),
    ] {
        assert!(read_shifts(&mut l, t, 1, &v, &bad).is_err());
    }
    let mut bad = v;
    bad[4095] = 1;
    assert!(read_shifts(&mut l, t, t, &bad, &words(&[1])).is_err());
    Ok(())
}
