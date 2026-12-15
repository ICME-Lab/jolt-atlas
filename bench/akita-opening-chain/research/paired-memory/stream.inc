// I0221. Two copies address the same words. The high copy bit and
// panel bits are constant within each sixteen-word tile.
struct RawTile<'a> {
    words: &'a [u16],
    bits: u32,
    squares: Vec<(E, E)>,
}

impl<'a> RawTile<'a> {
    fn open(words: &'a [u16], shifts: &[E], count: usize) -> Result<Self> {
        if words.len() != 8 * count || !count.is_power_of_two()
            || !shifts.len().is_power_of_two() || shifts.len() < 2 || shifts.len() > count {
            return Err("unaligned paired tiles".into());
        }
        Ok(Self {
            words,
            bits: (count / shifts.len()).ilog2(),
            squares: shifts.iter().map(|&z| (z, z*z)).collect(),
        })
    }

    #[inline]
    fn cells(&self, i: usize) -> [[E; 2]; 4] {
        let (z, zz) = self.squares[i >> self.bits];
        let p = &self.words[16*i % self.words.len()..][..16];
        let f = |j: usize| shifted_pair(&p[j..], z, zz);
        [[f(0),f(2)], [f(4),f(6)], [f(8),f(10)], [f(12),f(14)]]
    }

    fn four(&self, i: usize) -> [E; 4] {
        self.cells(i).map(|[a,b]| a*b)
    }
}

// F1511. Recreate the four-key products directly from the common words.
fn stream_four(
    ch: &mut impl ProofChannel, stage: u32, words: &[u16], shifts: &[E],
    x: &[E], last: [E; 2], parent: &mut E,
) -> Result<(E, Vec<E>)> {
    let count = 1 << (x.len()-1);
    let src = RawTile::open(words, shifts, count)?;
    let msg = tree_coeffs(x, E::one(), *parent, Some(last), |i| {
        let [a,b,c,d] = src.four(i);
        [E::zero(), (c-a)*(d-b)]
    });
    let r = msg.round(ch, stage, 0, true, x[0], Some(last), parent)?;
    let v = (0..count).into_par_iter().with_min_len(1024).map(|i| {
        let [a,b,c,d] = src.four(i);
        [interpolate(a,c,r), interpolate(b,d,r)]
    }).collect::<Vec<_>>().into_flattened();
    Ok((r,v))
}

// F1512–F1515. Seven weighted field sums suffice for both low rounds.
// The shift is already inside every corner of the grid.
fn stream_pairs(
    ch: &mut impl ProofChannel, stage: u32, words: &[u16], shifts: &[E],
    x: &[E], last: [E; 2], parent: &mut E,
) -> Result<([E;2], Vec<E>)> {
    let count = 1 << (x.len()-2);
    let src = RawTile::open(words, shifts, count)?;
    let cut = x.len().min(10);
    let low = sc::equality(&x[2..cut]);
    let high = sc::equality(&x[cut..]);
    let zero = || [E::zero(); 7];
    let block = |j: usize| {
        let mut sums = zero();
        let delta = |a: [E;2], b: [E;2]| [b[0]-a[0], b[1]-a[1]];
        let mul = |[a,b]: [E;2]| a*b;
        for (k, &w) in low.iter().enumerate() {
            let [a,b,c,d] = src.cells(j * low.len() + k);
            let ab = delta(a,b);
            let cd = delta(c,d);
            let stats = [mul(ab), mul(cd), mul(c)-mul(a), mul(d)-mul(b),
                         mul(delta(a,c)), mul(delta(b,d)), mul(delta(ab,cd))];
            for (s, u) in sums.iter_mut().zip(stats) { *s += w*u; }
        }
        sums.map(|a| a*high[j])
    };
    let [p,q,u,v,h,k,m] = (0..high.len()).into_par_iter().with_min_len(4)
        .map(block).reduce(zero, plus);
    let first = Quadratic { a: last[0], d: last[1]-last[0], k: interpolate(p,q,x[1]) };
    let r = first.round(ch, stage, 0, true, x[0], Some(last), parent)?;
    let b = r * (r-E::one());
    let second = Quadratic {
        a: E::zero(), d: interpolate(u,v,r) + b*(q-p), k: interpolate(h,k,r) + b*m,
    };
    let t = second.round(ch, stage, 1, true, x[1], None, parent)?;
    let out = (0..count).into_par_iter().with_min_len(1024).map(|i| {
        let [a,b,c,d] = src.cells(i);
        std::array::from_fn::<_,2,_>(|k|
            interpolate(interpolate(a[k],b[k],r),interpolate(c[k],d[k],r),t))
    }).collect::<Vec<_>>().into_flattened();
    Ok(([r,t],out))
}

#[test]
fn streamed_checkpoints() -> Result<()> {
    let tag = b"I0221/checkpoints";
    for bits in [8, 15] {
        let words = (0..1<<bits).map(|i| (i*733+137) as u16).collect::<Vec<_>>();
        for panels in [1,2,4] {
            let shifts = (0..2*panels).map(|i| E::new(scalar(i*11-3),scalar(i*5+37)))
                .collect::<Vec<_>>();
            for step in [2,1] {
                let v = if step==2 {
                    twin_cells(&words,&shifts,2)
                } else {
                    (0..words.len()).map(|i| {
                        let at = (2*i) % words.len();
                        let z = shifts[i * shifts.len() / words.len()];
                        (z-el(i64::from(words[at]))) * (z-el(i64::from(words[at+1])))
                    }).collect()
                };
                for y in [el(0),el(1),el(29)] {
                    let mut x = (0..bits-step).map(|i| el(i as i64+31)).collect::<Vec<_>>();
                    x[1] = y;
                    let w = sc::equality(&x[1..]);
                    let last: [E;2] = std::array::from_fn(|j| w.iter().enumerate()
                        .fold(E::zero(), |sum,(i,&a)| sum+a*v[4*i+2*j]*v[4*i+2*j+1]));
                    let mut old = interpolate(last[0],last[1],x[0]);
                    let mut new = old;
                    let mut p = new_prover_channel(tag);
                    let mut q = new_prover_channel(tag);
                    let mut dense = v.clone();
                    let mut rs = vec![];
                    for j in 0..3-step {
                        let prev = (j==0).then_some(last);
                        let msg = tree_message(&dense,&x[j..],E::one(),old,prev,|a,b|*a * *b,
                            |d| (d[2]-d[0])*(d[3]-d[1]));
                        let r = msg.round(&mut p,702,j,true,x[j],prev,&mut old)?;
                        rs.push(r);
                        fold_tree(&mut dense, |a,b| interpolate(a,b,r));
                    }
                    let (coins,out) = if step==2 {
                        let (c,out) = stream_four(&mut q,702,&words,&shifts,&x,last,&mut new)?;
                        (vec![c],out)
                    } else {
                        let (c,out) = stream_pairs(&mut q,702,&words,&shifts,&x,last,&mut new)?;
                        (c.to_vec(),out)
                    };
                    assert_eq!(p.narg_string(), q.narg_string());
                    assert_eq!((rs,dense,old),(coins,out,new));
                }
            }
        }
    }
    Ok(())
}
