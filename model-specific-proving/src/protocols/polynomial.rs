use crate::*;

#[derive(Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Shape {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
}

impl Shape {
    pub(crate) fn new(rows: usize, cols: usize) -> Result<Self> {
        let limit = 1..=1 << 20;
        (limit.contains(&rows) && limit.contains(&cols))
            .then_some(Self { rows, cols })
            .ok_or("invalid tensor dimensions")
    }
    pub(crate) fn rows(self) -> usize {
        self.rows.next_power_of_two()
    }
    pub(crate) fn stride(self) -> usize {
        self.cols.next_power_of_two()
    }
    pub(crate) fn row_bits(self) -> usize {
        self.rows().ilog2() as usize
    }
    pub(crate) fn len(self) -> usize {
        self.rows() * self.stride()
    }
    pub(crate) fn vars(self) -> usize {
        self.len().ilog2() as usize
    }
    pub(crate) fn cells(self) -> usize {
        self.rows * self.cols
    }
    pub(crate) fn index(self, i: usize) -> Option<usize> {
        let (r, c) = (i / self.stride(), i % self.stride());
        (r < self.rows && c < self.cols).then_some(r * self.cols + c)
    }
    pub(crate) fn value(self, x: &[i32], i: usize) -> F {
        self.index(i).map_or(F::zero(), |j| F::from_i32(x[j]))
    }
    pub(crate) fn point(self, p: &[F]) -> (&[F], &[F]) {
        p.split_at(self.row_bits())
    }
    pub(crate) fn active(self, p: &[F]) -> F {
        let (r, c) = self.point(p);
        prefix(r, self.rows) * prefix(c, self.cols)
    }
    pub(crate) fn eval(self, x: &[i32], p: &[F]) -> F {
        self.eval_by(p, |r, c| i128::from(x[r * self.cols + c]))
    }
    pub(crate) fn eval_by(self, p: &[F], x: impl Fn(usize, usize) -> i128) -> F {
        let (r, c) = self.point(p);
        let col = basis(c);
        let mut value = F::zero();
        for (i, w) in basis(r).into_iter().take(self.rows).enumerate() {
            let sum: F = col[..self.cols]
                .iter()
                .enumerate()
                .map(|(j, &c)| c.times(x(i, j)))
                .sum();
            value += w * sum;
        }
        value
    }
}

pub(crate) fn basis(p: &[F]) -> Vec<F> {
    scaled_basis(p, F::one())
}

pub(crate) fn scaled_basis(p: &[F], scale: F) -> Vec<F> {
    let mut out = Vec::with_capacity(1 << p.len());
    out.push(scale);
    for &r in p.iter().rev() {
        let split = out.len();
        for i in 0..split {
            let high = out[i] * r;
            out[i] -= high;
            out.push(high);
        }
    }
    out
}

pub(crate) fn prefix(p: &[F], live: usize) -> F {
    basis(p).into_iter().take(live).sum()
}

pub(crate) fn same_point(a: &[F], b: &[F]) -> F {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| x * y + (F::one() - x) * (F::one() - y))
        .product()
}

pub(crate) fn inner(a: &[F], b: &[F]) -> F {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}
pub(crate) fn affine_sum(a: &[F], b: &[i32]) -> F {
    a.iter().zip(b).map(|(&w, &x)| w.times(i128::from(x))).sum()
}

pub(crate) fn merge(a: &mut [F], b: &[F]) {
    a.iter_mut().zip(b).for_each(|(x, &y)| *x += y);
}

pub(crate) fn project_rows(out: &mut [F], matrix: &[i32], width: usize, weights: &[F]) {
    let accumulate = |out: &mut [F], m: &[i32], w: &[F]| {
        for (r, &c) in m.chunks_exact(width).zip(w) {
            out.iter_mut()
                .zip(r)
                .for_each(|(y, &x)| *y += c.times(i128::from(x)));
        }
    };
    let rows = weights.len().min(matrix.len() / width);
    let batch = (32768 / width).max(16);
    if rows <= batch {
        accumulate(out, matrix, weights);
        return;
    }
    let value = matrix[..rows * width]
        .par_chunks(batch * width)
        .zip(weights[..rows].par_chunks(batch))
        .fold(
            || vec![F::zero(); out.len()],
            |mut total, (matrix, weight)| {
                accumulate(&mut total, matrix, weight);
                total
            },
        )
        .reduce_with(|mut a, b| {
            merge(&mut a, &b);
            a
        })
        .unwrap();
    merge(out, &value);
}
