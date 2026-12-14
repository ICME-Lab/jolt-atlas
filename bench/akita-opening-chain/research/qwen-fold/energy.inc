fn coordinates(x: E) -> [u64; 2] {
    x.coeffs.map(|v| v.to_canonical_u64())
}

type WidePair = [i128; 2];

fn accumulate(s: &mut WidePair, x: [u64; 2], d: i64) {
    s[0] += i128::from(x[0]) * i128::from(d);
    s[1] += i128::from(x[1]) * i128::from(d);
}

// F0781–F0783 and F0789–F0790. The key pairs stay below 2^105
// and longer dots with 16-bit words stay below 2^96.
// F0817–F0819 extend this reduction to one full weighted Gram plane.
// The first reduction puts the magnitude inside the low-digit bound.
fn finish_wide(v: WidePair) -> E {
    let [a, b] = v.map(|x| {
        let n = x.unsigned_abs();
        debug_assert!(n < 1u128 << 127);
        let y = low::reduce(u128::from(n as u64) + 59 * (n >> 64));
        if x < 0 {
            -y
        } else {
            y
        }
    });
    E::new(a, b)
}

// I0162. The row weights of the energy terms are constant through
// channel binding. Keep three variables in a small matrix of products.
struct EnergyWindow {
    grid: [[E; 8]; 8],
    width: usize,
}

impl EnergyWindow {
    fn new() -> Self {
        Self {
            grid: [[E::zero(); 8]; 8],
            width: 8,
        }
    }

    // F0813 and F0816–F0819. Each reduction covers one plane only.
    // Symmetry applies to the square, before adding linear terms.
    fn square<const D: usize>(&mut self, x: &[i32], w: impl ExactSizeIterator<Item = E>) {
        debug_assert!(matches!(D, 128 | 1024) && w.len() <= 1024);
        debug_assert_eq!(x.len(), D * w.len());
        let mut gram = [[[0_i128; 2]; 8]; 8];
        for (row, weight) in x.chunks_exact(D).zip(w) {
            let mut m = [[0_i64; 8]; 8];
            for block in row.as_chunks::<8>().0 {
                for a in 0..8 {
                    for b in a..8 {
                        m[a][b] += i64::from(block[a]) * i64::from(block[b]);
                    }
                }
            }
            let limbs = coordinates(weight);
            for a in 0..8 {
                for b in a..8 {
                    accumulate(&mut gram[a][b], limbs, m[a][b]);
                }
            }
        }
        for (a, row) in gram.into_iter().enumerate() {
            for (b, v) in row.into_iter().enumerate().skip(a) {
                let u = finish_wide(v);
                self.grid[a][b] += u;
                if a != b {
                    self.grid[b][a] += u;
                }
            }
        }
    }

    // F0814. Aggregate time first, then take an outer product within
    // each group of eight columns. The two factors need not be equal.
    fn linear<const D: usize>(&mut self, x: &[i32], w: impl ExactSizeIterator<Item = E>, col: impl Fn(usize) -> E) {
        debug_assert!(matches!(D, 128 | 1024) && w.len() <= 1024);
        debug_assert_eq!(x.len(), D * w.len());
        let mut v = [[0_i128; 2]; D];
        for (row, weight) in x.chunks_exact(D).zip(w) {
            let limbs = coordinates(weight);
            for (&raw, dst) in row.iter().zip(&mut v) {
                accumulate(dst, limbs, i64::from(raw));
            }
        }
        for (block, words) in v.as_chunks::<8>().0.iter().enumerate() {
            let c: [E; 8] = std::array::from_fn(|b| col(8 * block + b));
            for (row, &z) in self.grid.iter_mut().zip(words) {
                let x = finish_wide(z);
                for (dst, &b) in row.iter_mut().zip(&c) {
                    *dst += x * b;
                }
            }
        }
    }

    fn message(&self) -> [E; 3] {
        let mut out = [E::zero(); 3];
        for i in (0..self.width).step_by(2) {
            let (a, b) = (&self.grid[i], &self.grid[i + 1]);
            let cross = a[i + 1] + b[i];
            let q = b[i + 1] + b[i + 1] - cross;
            out[0] += a[i];
            out[1] += a[i] + q + q;
        }
        out
    }

    fn bind(&mut self, p: E) {
        // Compress towards low addresses. No unconsumed input is overwritten.
        self.width /= 2;
        for i in 0..self.width {
            for j in 0..self.width {
                let at = |a: usize| {
                    let row = &self.grid[a];
                    row[2 * j] + (row[2 * j + 1] - row[2 * j]) * p
                };
                let u = at(2 * i);
                self.grid[i][j] = u + (at(2 * i + 1) - u) * p;
            }
        }
    }
}

// F0815. Recreate the bound plane from its corrected signed words.
// Hold no extension table for that plane before the third challenge.
fn restore_eight(x: &[i32], w: &[[u64; 2]]) -> Vec<E> {
    debug_assert_eq!(w.len(), 8);
    x.as_chunks::<8>()
        .0
        .iter()
        .map(|row| {
            let mut sum = [0_i128; 2];
            for (&word, &limbs) in row.iter().zip(w) {
                accumulate(&mut sum, limbs, i64::from(word));
            }
            finish_wide(sum)
        })
        .collect()
}

impl Forms {
    fn window(&self, s: &Step) -> EnergyWindow {
        let mut grid = EnergyWindow::new();
        for axis in 0..3 {
            let x = s.expanded(axis);
            let mut add = |col: usize, t: usize| {
                grid.linear::<K>(&x, self.t.iter().map(|r| r[t]), |j| self.c[j][col]);
            };
            match axis {
                0 => {
                    add(0, 0);
                    add(2, 2);
                    add(5, 3);
                    if self.t.iter().any(|t| t[4] != E::zero()) {
                        add(6, 4);
                    }
                    grid.square::<K>(&x, self.t.iter().map(|r| r[5]));
                }
                1 => {
                    add(1, 1);
                    add(3, 2);
                }
                _ => add(4, 2),
            }
        }
        grid
    }
    fn restore(&mut self, s: &Step, w: &[[u64; 2]]) {
        self.wires = vec![[E::zero(); 3]; s.plane(0).len() / 8];
        for axis in 0..3 {
            let y = restore_eight(&s.expanded(axis), w);
            for (dst, v) in self.wires.iter_mut().zip(y) {
                dst[axis] = v;
            }
        }
    }
}

impl Step {
    fn expanded(&self, axis: usize) -> Vec<i32> {
        if axis == 2 {
            self.plane(axis).iter().map(|&a| i32::from(a)).collect()
        } else {
            self.full(axis).collect()
        }
    }
}

#[cfg(test)]
#[test]
fn maximum_gram() {
    let x = (1i32 << 23) - 1;
    let weight = E::new(-F::one(), -F::from_u64(2));
    let mut grid = EnergyWindow::new();
    let raw: Vec<i32> = (0..K * 1024).map(|k| if k % 2 == 0 { x } else { -x }).collect();
    grid.square::<K>(&raw, std::iter::repeat_n(weight, 1024));
    let a = el(i64::from(x));
    let want = a * a * weight * el((K * 1024 / 8) as i64);
    for i in 0..8 {
        for j in 0..8 {
            assert_eq!(grid.grid[i][j], if (i + j) % 2 == 0 { want } else { -want });
        }
    }
    let first = want * el(4);
    assert_eq!(grid.message(), [first, first * el(9), E::zero()]);
}
