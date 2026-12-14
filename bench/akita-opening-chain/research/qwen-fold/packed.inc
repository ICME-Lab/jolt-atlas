// I0169. Keep calls intact within each scalar histogram. An aligned
// dyadic call consumes low coordinates and one public high-bit weight.
const GAP: usize = 200;

#[derive(Clone, Copy)]
struct Call {
    layer: usize,
    start: usize,
    len: usize,
}

fn forest_layout(t: usize, first: usize, count: usize) -> Vec<Vec<Call>> {
    let mut calls = vec![];
    for layer in first..first + count {
        for (start, planes) in SHAPES {
            calls.push(Call {
                layer,
                start,
                len: planes * D * t,
            });
        }
        calls.push(Call {
            layer,
            start: GAP,
            len: 8 * t * t,
        });
    }
    calls.sort_by_key(|c| std::cmp::Reverse(c.len));
    let mut left = count * (GAP * D * t + 8 * t * t);
    let mut trees = vec![];
    let mut it = calls.into_iter();
    while left > 0 {
        let mut cap = 1usize << left.min(65536 * t).ilog2();
        left -= cap;
        let mut calls = vec![];
        while cap > 0 {
            let call = it.next().unwrap();
            debug_assert_eq!(cap % call.len, 0);
            cap -= call.len;
            calls.push(call);
        }
        trees.push(calls);
    }
    trees
}

impl Context {
    fn packed_ranges(
        &self,
        ch: &mut impl ProofChannel,
        roots: &[E],
        acc: &mut [E],
        books: &mut [Book],
        tables: &mut [Weighted],
    ) -> Result<u128> {
        let t = self.d.t;
        let prover = self.private.is_some();
        let block = BODY / roots.len();
        let mut gap_ns = 0;
        let mut stage = 15000;
        for (h, &z) in roots.iter().enumerate() {
            for calls in forest_layout(t, h * block, block) {
                let size = calls.iter().map(|c| c.len).sum::<usize>();
                let words = prover.then(|| {
                    let mut buf = vec![0; size];
                    let mut pos = 0;
                    for c in &calls {
                        let dest = &mut buf[pos..][..c.len];
                        let l = &self.layers[c.layer];
                        if c.start == GAP {
                            dest.copy_from_slice(&l.rem);
                        } else {
                            l.fill_range(&self.d, c.start, dest);
                        }
                        pos += c.len;
                    }
                    buf
                });
                let (x, claim, root, _) = product_tree(ch, stage, size.ilog2() as usize, z, words.as_deref(), true)?;
                drop(words);
                acc[h] *= root;
                // Fix every centered gap before mixing this tree into
                // the linear goal. Reuse the score sumcheck directly.
                let now = Instant::now();
                let mut gaps = vec![];
                for c in calls.iter().filter(|c| c.start == GAP) {
                    let j = c.layer;
                    let pt = &x[..c.len.ilog2() as usize];
                    gaps.push(Rect::new(t, pt).gap(
                        ch,
                        19000 + j as u32,
                        &self.layers[j],
                        &mut books[j],
                        pt,
                        None,
                        true,
                    )?);
                }
                gap_ns += now.elapsed().as_nanos();
                let mix: E = ext_challenge(ch, site(stage + 30, 0))?;
                books[calls[0].layer].goal += mix * (z - claim);
                let mut pos = 0;
                let mut gaps = gaps.into_iter();
                for c in calls {
                    let j = c.layer;
                    let (pt, address) = x.split_at(c.len.ilog2() as usize);
                    let a = mix * sc::equality(address)[pos / c.len];
                    if c.start == GAP {
                        // R = G - 2^16 (Q + 2^15). The later opening
                        // reads signed Q at exactly the same local point.
                        books[j].goal -= a * (gaps.next().unwrap() - el(65536 * H));
                        books[j].quotient(t, pt, -a * el(65536));
                    } else {
                        books[j].range(&self.d, &self.layers[j], c.start, pt, E::zero(), a, &mut tables[j]);
                    }
                    pos += c.len;
                }
                stage += 32;
            }
        }
        Ok(gap_ns)
    }
}

#[test]
fn packed_calls() {
    for (t, groups, depths) in [
        (64, 1, [vec![22; 11], vec![19, 17]].concat()),
        (256, 1, [vec![24; 11], vec![23, 22, 20]].concat()),
        (1024, 4, vec![26, 26, 26, 25, 22, 21, 20]),
    ] {
        let block = BODY / groups;
        for first in (0..BODY).step_by(block) {
            let trees = forest_layout(t, first, block);
            let mut seen = std::collections::BTreeSet::new();
            assert_eq!(trees.len(), depths.len());
            for (tree, &n) in trees.iter().zip(&depths) {
                let mut pos = 0;
                for c in tree {
                    assert!(c.len.is_power_of_two() && pos % c.len == 0);
                    assert!((first..first + block).contains(&c.layer));
                    assert!(seen.insert((c.layer, c.start)));
                    pos += c.len;
                }
                assert_eq!(pos, 1 << n);
            }
            assert_eq!(seen.len(), 4 * block);
        }
    }
}
