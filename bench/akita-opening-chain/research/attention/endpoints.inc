// I0152. The preceding terminal pair already supplies both endpoints
// of the first quadratic. All other rounds only need one endpoint.
// This helper is prover-only. The reader checks the original cubic.
fn tree_message<T: Sync>(
    v: &[T],
    x: &[E],
    prefix: E,
    claim: E,
    prior: Option<[E; 2]>,
    endpoint: impl Fn(&T, &T) -> E + Sync,
    leading: impl Fn(&[T]) -> E + Sync,
) -> [E; 3] {
    let low = x.len().min(9);
    let inner = sc::equality(&x[1..low]);
    let outer = sc::equality(&x[low..]);
    let width = 4 * inner.len();
    debug_assert_eq!(v.len(), width * outer.len());
    let at = 2 * usize::from(x[0] == E::zero());
    let group = |data: &[T], weight: E| {
        let (mut a, mut c) = (E::zero(), E::zero());
        for (q, &w) in data.chunks_exact(4).zip(&inner) {
            if prior.is_none() {
                a += w * endpoint(&q[at], &q[at + 1]);
            }
            c += w * leading(q);
        }
        [a * weight, c * weight]
    };
    let add = |a: [E; 2], b: [E; 2]| [a[0] + b[0], a[1] + b[1]];
    let [u, k] = if outer.len() >= 16 {
        v.par_chunks_exact(width)
            .zip(outer.par_iter())
            .with_min_len(4)
            .map(|(block, &w)| group(block, w))
            .reduce(|| [E::zero(); 2], add)
    } else {
        v.chunks_exact(width)
            .zip(outer)
            .map(|(block, w)| group(block, w))
            .fold([E::zero(); 2], add)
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
    let c = prefix * k;
    let c2 = c + c;
    let h = a + slope + slope;
    let e = E::one() - x[0];
    let delta = x[0] - e;
    [
        e * a,
        (x[0] + delta) * (h + c2),
        (x[0] + delta + delta) * (h + slope + c2 + c2 + c2),
    ]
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
