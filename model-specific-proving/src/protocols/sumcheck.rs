use crate::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claim<T> {
    pub point: Vec<T>,
    pub value: T,
}

pub(crate) fn at(point: &[F], value: F) -> Evaluation {
    Evaluation {
        point: point.to_vec(),
        value,
    }
}

pub(crate) type ReadCell<'a, T> = Box<dyn Fn(usize) -> T + Send + Sync + 'a>;
pub(crate) enum Column<'a> {
    Read(usize, ReadCell<'a, F>),
    Repeat(usize, usize, Vec<F>),
    Tensor(Vec<F>, Vec<F>),
    Digit(usize, usize, Vec<F>, ReadCell<'a, usize>),
}

pub(crate) fn bind(values: &mut Vec<F>, r: F, parallel: bool) {
    let n = values.len() / 2;
    let (a, b) = values.split_at_mut(n);
    let fold = |(x, y): (&mut F, &F)| *x += r * (*y - *x);
    if parallel && n >= 4096 {
        a.par_iter_mut().zip(b.par_iter()).for_each(fold);
    } else {
        a.iter_mut().zip(b.iter()).for_each(fold);
    }
    values.truncate(n);
}

impl<'a> Column<'a> {
    pub(crate) fn read(n: usize, f: impl Fn(usize) -> F + Send + Sync + 'a) -> Self {
        Self::Read(n, Box::new(f))
    }
    pub(crate) fn repeat(n: usize, stride: usize, values: Vec<F>) -> Self {
        Self::Repeat(n, stride.ilog2() as usize, values)
    }
    pub(crate) fn eq(p: &[F]) -> Self {
        let (a, b) = p.split_at(p.len() / 2);
        Self::Tensor(basis(a), basis(b))
    }
    pub(crate) fn digit(
        n: usize,
        table: &[F],
        f: impl Fn(usize) -> usize + Send + Sync + 'a,
    ) -> Self {
        Self::Digit(n, table.len(), table.to_vec(), Box::new(f))
    }
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Read(n, _) | Self::Repeat(n, ..) | Self::Digit(n, ..) => *n,
            Self::Tensor(a, b) => a.len() * b.len(),
        }
    }
    pub(crate) fn get(&self, i: usize) -> F {
        match self {
            Self::Read(_, f) => f(i),
            Self::Repeat(_, stride, v) => v[(i >> stride) & (v.len() - 1)],
            Self::Tensor(a, b) => a[i / b.len()] * b[i % b.len()],
            Self::Digit(n, radix, v, f) => {
                let mut sum = v[f(i)];
                if v.len() != *radix {
                    sum += v[radix + f(i + n)];
                }
                sum
            }
        }
    }
    pub(crate) fn fold(&mut self, r: F) {
        let len = self.len() / 2;
        match self {
            Self::Tensor(a, b) => bind(if a.len() > 1 { a } else { b }, r, false),
            Self::Repeat(n, stride, v) => {
                *n = len;
                if len < v.len() << *stride {
                    if v.len() == 1 {
                        *stride = len.ilog2() as usize;
                    } else {
                        bind(v, r, true);
                    }
                }
            }
            Self::Digit(n, radix, v, _) if v.len() == *radix => {
                for i in 0..*radix {
                    let x = r * v[i];
                    v[i] -= x;
                    v.push(x);
                }
                *n = len;
            }
            _ => {
                let eval = |i| {
                    let a = self.get(i);
                    a + r * (self.get(i + len) - a)
                };
                let data = if len >= 4096 {
                    (0..len)
                        .into_par_iter()
                        .with_min_len(1024)
                        .map(eval)
                        .collect()
                } else {
                    (0..len).map(eval).collect()
                };
                *self = Self::repeat(len, 1, data);
            }
        }
    }
}

pub(crate) struct Terms<'a, T> {
    pub(crate) columns: Vec<Column<'a>>,
    pub(crate) degree: usize,
    pub(crate) expression: T,
}
pub(crate) struct Products(pub(crate) Vec<(Vec<F>, Vec<F>)>, pub(crate) usize);

impl<T: Fn(&[F]) -> F + Sync> ProveRounds<F> for Terms<'_, T> {
    fn num_rounds(&self) -> usize {
        self.columns[0].len().ilog2() as usize
    }
    fn finish_rounds(&mut self, r: F) -> Result<(), SumcheckError<F>> {
        let n = self.columns.len();
        let size = self.columns[0].len() / 2;
        if n >= 4 && size >= 256 && size * n >= 8192 {
            self.columns.par_iter_mut().for_each(|x| x.fold(r));
        } else {
            self.columns.iter_mut().for_each(|x| x.fold(r));
        }
        Ok(())
    }
    fn prove_round(
        &mut self,
        last: Option<F>,
        _: usize,
        sum: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        if let Some(r) = last {
            self.finish_rounds(r)?;
        }
        let pairs = self.columns[0].len() / 2;
        let n = self.columns.len();
        let evaluate = |from, until| {
            let mut values = vec![F::zero(); self.degree + 1];
            let mut x = vec![F::zero(); n];
            let mut delta = x.clone();
            for i in from..until {
                for (j, col) in self.columns.iter().enumerate() {
                    x[j] = col.get(i);
                    delta[j] = col.get(i + pairs) - x[j];
                }
                values[0] += (self.expression)(&x);
                merge(&mut x, &delta);
                for value in &mut values[2..] {
                    merge(&mut x, &delta);
                    *value += (self.expression)(&x);
                }
            }
            values
        };
        let split = pairs >= 128 && pairs * n >= 32768 && rayon::current_num_threads() > 1;
        let step = if split {
            (16384 / n).clamp(128, 1024)
        } else {
            1024
        };
        let mut values = if split || pairs >= 4096 {
            (0..pairs.div_ceil(step))
                .into_par_iter()
                .map(|i| evaluate(i * step, ((i + 1) * step).min(pairs)))
                .reduce_with(|mut a, b| {
                    merge(&mut a, &b);
                    a
                })
                .unwrap()
        } else {
            evaluate(0, pairs)
        };
        values[1] = sum - values[0];
        Ok(UnivariatePoly::from_evals(&values))
    }
}

impl ProveRounds<F> for Products {
    fn num_rounds(&self) -> usize {
        self.1
    }
    fn finish_rounds(&mut self, r: F) -> Result<(), SumcheckError<F>> {
        for (a, b) in &mut self.0 {
            bind(a, r, false);
            bind(b, r, false);
        }
        Ok(())
    }
    fn prove_round(
        &mut self,
        last: Option<F>,
        _: usize,
        sum: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        if let Some(r) = last {
            self.finish_rounds(r)?;
        }
        let (mut zero, mut two) = (F::zero(), F::zero());
        for (a, b) in &self.0 {
            let split = a.len() / 2;
            for i in 0..split {
                let (x, y) = (a[i + split], b[i + split]);
                zero += a[i] * b[i];
                two += (x + x - a[i]) * (y + y - b[i]);
            }
        }
        Ok(UnivariatePoly::from_evals(&[zero, sum - zero, two]))
    }
}

pub(crate) fn statement(sum: F, rounds: usize, degree: usize) -> SingleInstance<F> {
    SingleInstance {
        input_claim: sum,
        rounds,
        degree,
        format: SingleFormat::Compressed,
    }
}
