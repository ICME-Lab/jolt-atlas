use crate::*;

#[derive(Serialize, Deserialize)]
pub(crate) struct Residual {
    pub(crate) norm: Normalized,
    #[serde(with = "trace_array")]
    pub(crate) y: Option<Vec<i32>>,
    pub(crate) range: Slot,
}
impl Residual {
    pub(crate) fn record(
        m: &Model<'_>,
        a: &mut Advice,
        p: NormalizationParameters<'_>,
        before: Option<Normalized>,
        x: Option<&[i32]>,
        update: &Rounded,
    ) -> Result<Self> {
        if m.shape != update.shape {
            return Err("invalid residual dimensions");
        }
        let y = x
            .zip(update.values())
            .map(|(a, b)| residual_add(a, b))
            .transpose()?;
        let range = a.column(m.shape, Width::Signed(32), |i| {
            i128::from(y.as_ref().unwrap()[i])
        })?;
        let norm = before.map_or_else(|| m.normalize(a, p, y.as_deref()), Ok)?;
        Ok(Self { norm, y, range })
    }
    pub(crate) fn values(&self, decoder: bool) -> Option<&[i32]> {
        (if decoder { &self.y } else { &self.norm.values }).as_deref()
    }
    pub(crate) fn take(&mut self, decoder: bool) -> Vec<i32> {
        let values = if decoder {
            &mut self.y
        } else {
            &mut self.norm.values
        };
        std::mem::take(values.as_mut().unwrap())
    }
    pub(crate) fn reverse(
        &self,
        io: &mut Channel<'_, '_>,
        req: &mut Requests,
        decoder: bool,
        p: NormalizationParameters<'_>,
        x: Option<&[i32]>,
        mut claims: Vec<Evaluation>,
        f: impl FnOnce(
            &mut Channel<'_, '_>,
            &mut Requests,
            Option<&[i32]>,
            Evaluation,
        ) -> Result<Vec<Evaluation>>,
    ) -> Result<Vec<Evaluation>> {
        let q = if decoder {
            claims.pop().unwrap()
        } else {
            self.norm
                .reverse(io, req, p, self.y.as_deref(), &claims, &[])?
        };
        ask(req, self.range, &q.point, q.value);
        let [skip] = io.values(|| [self.norm.shape.eval(x.unwrap(), &q.point)])?;
        let carry = at(&q.point, skip);
        let update = Evaluation {
            point: q.point,
            value: q.value - skip,
        };
        let input = if decoder { self.norm.values() } else { x };
        let mut q = f(io, req, input, update)?;
        if decoder {
            Ok(vec![self.norm.reverse(io, req, p, x, &q, &[carry])?])
        } else {
            q.push(carry);
            Ok(q)
        }
    }
}

pub(crate) fn residual_add(a: &[i32], b: &[i32]) -> Result<Vec<i32>> {
    if a.len() != b.len() {
        return Err("invalid residual lengths");
    }
    a.iter()
        .zip(b)
        .map(|(&a, &b)| a.checked_add(b).ok_or("residual exceeds i32"))
        .collect()
}

pub fn add(a: &[i32], b: &[i32]) -> crate::Result<Vec<i32>> {
    residual_add(a, b)
}
