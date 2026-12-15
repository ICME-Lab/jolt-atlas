// I0152. The preceding terminal pair already supplies both endpoints
// of the first quadratic. All other rounds only need one endpoint.
// I0154. The weighted round sends d and k, omitting d when the
// preceding pair is known. The original cubic uses the same sums.
#[derive(Clone, Copy)]
struct Quadratic {
    a: E,
    d: E,
    k: E,
}

impl Quadratic {
    fn empty() -> Self {
        Self {
            a: E::zero(),
            d: E::zero(),
            k: E::zero(),
        }
    }

    fn cubic(self, x: E) -> [E; 3] {
        let k2 = self.k + self.k;
        let h = self.a + self.d + self.d;
        let e = E::one() - x;
        let delta = x - e;
        [
            e * self.a,
            (x + delta) * (h + k2),
            (x + delta + delta) * (h + self.d + k2 + k2 + k2),
        ]
    }

    fn round(
        self,
        ch: &mut impl ProofChannel,
        stage: u32,
        index: usize,
        weighted: bool,
        x: E,
        prior: Option<[E; 2]>,
        claim: &mut E,
    ) -> Result<E> {
        if !weighted {
            return sc::round(ch, stage, index, &mut self.cubic(x), claim);
        }
        let mut msg = [self.d, self.k];
        let skip = if let Some([a, b]) = prior {
            if *claim != a + x * (b - a) {
                return Err("inconsistent parent endpoints".into());
            }
            msg[0] = b - a;
            1
        } else {
            0
        };
        // Both sides know the format before sampling. No inverse or
        // equality-prefix multiplier occurs on the verifier.
        let id = site(stage, index);
        exchange_extension_group::<F, E, _>(ch, id, &mut msg[skip..])?;
        let t = ext_challenge(ch, id)?;
        *claim += (t - x) * msg[0] + t * (t - E::one()) * msg[1];
        Ok(t)
    }
}
fn tree_message<T: Sync>(
    v: &[T],
    x: &[E],
    prefix: E,
    claim: E,
    prior: Option<[E; 2]>,
    endpoint: impl Fn(&T, &T) -> E + Sync,
    leading: impl Fn(&[T]) -> E + Sync,
) -> Quadratic {
    debug_assert_eq!(v.len(), 2 << x.len());
    let at = 2 * usize::from(x[0] == E::zero());
    tree_coeffs(x, prefix, claim, prior, |i| {
        let q = &v[4 * i..][..4];
        let a = if prior.is_none() {
            endpoint(&q[at], &q[at + 1])
        } else {
            E::zero()
        };
        [a, leading(q)]
    })
}

// Split the remaining equality factors into short inner products.
fn tree_coeffs(
    x: &[E],
    prefix: E,
    claim: E,
    prior: Option<[E; 2]>,
    terms: impl Fn(usize) -> [E; 2] + Sync,
) -> Quadratic {
    let low = x.len().min(9);
    let inner = sc::equality(&x[1..low]);
    let outer = sc::equality(&x[low..]);
    let group = |block: usize| {
        let (mut a, mut c) = (E::zero(), E::zero());
        for (j, &w) in inner.iter().enumerate() {
            let [u, k] = terms(block * inner.len() + j);
            if prior.is_none() {
                a += w * u;
            }
            c += w * k;
        }
        [a * outer[block], c * outer[block]]
    };
    let add = |a: [E; 2], b: [E; 2]| [a[0] + b[0], a[1] + b[1]];
    let [u, k] = if outer.len() >= 16 {
        (0..outer.len())
            .into_par_iter()
            .with_min_len(4)
            .map(group)
            .reduce(|| [E::zero(); 2], add)
    } else {
        (0..outer.len()).map(group).fold([E::zero(); 2], add)
    };

    let end = prefix * u;
    let (a, slope) = if let Some([a, b]) = prior {
        (prefix * a, prefix * (b - a))
    } else if x[0] == E::zero() {
        (claim, end - claim)
    } else {
        (
            end,
            (claim - end) * jolt_field::Field::inverse(&x[0]).expect("nonzero coordinate"),
        )
    };
    Quadratic {
        a,
        d: slope,
        k: prefix * k,
    }
}

// Fold two adjacent children together across the next Boolean axis.
fn fold_tree<T: Copy + Send + Sync>(v: &mut Vec<T>, line: impl Fn(T, T) -> T + Sync) {
    let n = v.len() / 2;
    if n >= 16384 {
        *v = v
            .par_chunks_exact(4)
            .with_min_len(1024)
            .map(|q| [line(q[0], q[2]), line(q[1], q[3])])
            .collect::<Vec<_>>()
            .into_flattened();
    } else {
        for i in 0..n / 2 {
            v[2 * i] = line(v[4 * i], v[4 * i + 2]);
            v[2 * i + 1] = line(v[4 * i + 1], v[4 * i + 3]);
        }
        v.truncate(n)
    }
}

// I0201. Keep both endpoints until the next weighted update. Only
// that update may consume a deterministic first coordinate.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Edge {
    Line,
    Direct,
    Reduced,
}

impl Edge {
    fn selected() -> Self {
        if !matches!(std::env::var("AKITA_QA").as_deref(), Ok("scores" | "scoresall")) {
            return Self::Line;
        }
        match std::env::var("AKITA_TREE_EDGE").as_deref() {
            Ok("direct") => Self::Direct,
            Ok("reduced") => Self::Reduced,
            _ => Self::Line,
        }
    }

    fn interior(self, weighted: bool, last: bool) -> Self {
        if weighted && !last { self } else { Self::Line }
    }

    fn coordinate(self, ch: &mut impl ProofChannel, stage: u32, j: usize) -> Result<E> {
        if self == Self::Line {
            return Ok(ext_challenge(ch, site(stage, j))?);
        }
        Ok(E::zero())
    }
}
