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

// I0175. The four equal-size short trees can share the same low
// point. The next-to-largest tree fits twice under the existing cap.
fn block_layout(t: usize, blocks: usize, joined: bool, wide: bool) -> Vec<(usize, usize, Vec<Call>)> {
    let block = BODY / blocks;
    let layout: Vec<_> = (0..blocks).map(|i| forest_layout(t, i * block, block)).collect();
    let mut out = vec![];
    for (h, trees) in layout.iter().enumerate() {
        for (i, calls) in trees.iter().enumerate() {
            let size = calls.iter().map(|c| c.len).sum::<usize>();
            let groups = if joined {
                blocks.min((65536 << usize::from(wide)) * t / size)
            } else {
                1
            };
            if h % groups == 0 {
                let items = layout[h..h + groups]
                    .iter()
                    .flat_map(|a| a[i].iter().copied())
                    .collect();
                out.push((h, groups, items));
            }
        }
    }
    out
}

include!("cut.inc");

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
        let mut gap_ns = 0;
        let mut stage = 15000;
        let blocks = block_layout(t, roots.len(), self.joined, self.wide);
        let restarts = if self.cut {
            let top = 28 - LOCAL_LEVELS;
            let layout = pieces(&blocks, top, LOCAL_LEVELS)?;
            let begin = Instant::now();
            let cells = prover.then(|| self.upper_cells(roots, top, LOCAL_LEVELS));
            let prepared = begin.elapsed().as_nanos();
            let (products, restarts) = upper_proof(ch, top, &layout, cells)?;
            for (dst, p) in acc.iter_mut().zip(products) {
                *dst *= p;
            }
            eprintln!(
                "range cut {} cells {} upper {} units {}",
                LOCAL_LEVELS,
                prepared,
                begin.elapsed().as_nanos() - prepared,
                restarts.len()
            );
            Some(restarts)
        } else {
            None
        };
        let mut shared = if self.pooling() {
            Some(
                self.scalar_tails(ch, &blocks, roots, restarts.as_ref().ok_or("missing cut")?)?
                    .into_iter(),
            )
        } else {
            None
        };
        for (i, (h, groups, calls)) in blocks.into_iter().enumerate() {
            let shifts = &roots[h..h + groups];
            let (x, claim, result, _) = if let Some(tails) = &mut shared {
                let (x, v, pair) = tails.next().ok_or("missing range result")?;
                (x, v, vec![], pair)
            } else {
                let size = calls.iter().map(|c| c.len).sum::<usize>();
                let words = prover.then(|| self.range_buffer(&calls));
                let n = size.ilog2() as usize;
                if let Some(r) = &restarts {
                    lower_proof(ch, stage, n, &r[i], shifts, words.as_deref())?
                } else {
                    forest(ch, stage, n, shifts, words.as_deref(), true, false)?
                }
            };
            for (i, val) in result.into_iter().enumerate() {
                acc[h + i] *= val;
            }
            let z = dot(shifts, &sc::equality(&x[x.len() - groups.ilog2() as usize..]));
            // Fix every centered gap before mixing this tree into
            // the linear goal. Reuse the score sumcheck directly.
            let now = Instant::now();
            let mut gaps = vec![];
            let batch = block_scores();
            let total = if batch {
                reads::scores(
                    ch,
                    20000 + 2 * i as u32,
                    t,
                    &calls,
                    &x,
                    &self.layers,
                    books,
                    prover,
                )?
            } else {
                E::zero()
            };
            for c in calls.iter().filter(|c| !batch && c.start == GAP) {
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
            books[calls[0].layer].goal += mix * (z - claim - total);
            let mut pos = 0;
            let mut gaps = gaps.into_iter();
            for c in calls {
                let j = c.layer;
                let (pt, address) = x.split_at(c.len.ilog2() as usize);
                let a = mix * sc::equality(address)[pos / c.len];
                if c.start == GAP {
                    // R = G - 2^16 (Q + 2^15 + delta). Apply the public
                    // shift at the very same point as the signed read.
                    let shift = sparse_read(&self.layers[j], pt, true);
                    let gap = if batch { E::zero() } else { gaps.next().unwrap() };
                    books[j].goal -= a * (gap - el(65536) * (el(H) + shift));
                    books[j].quotient(t, pt, -a * el(65536));
                } else {
                    books[j].range(
                        &self.d,
                        &self.layers[j],
                        c.start,
                        pt,
                        E::zero(),
                        a,
                        &mut tables[j],
                    );
                }
                pos += c.len;
            }
            stage += 32;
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

#[cfg(test)]
#[test]
fn joined_blocks() {
    for (t, b, n, wide) in [
        (64, 1, 13, false),
        (256, 1, 14, false),
        (1024, 4, 17, false),
        (1024, 4, 10, true),
    ] {
        let blocks = block_layout(t, b, true, wide);
        assert_eq!(blocks.len(), n);
        let mut total = vec![0; b];
        let mut seen = std::collections::BTreeSet::new();
        for (h, g, calls) in blocks {
            let size = calls.iter().map(|c| c.len).sum::<usize>();
            assert!(
                size <= (65536 << usize::from(wide)) * t && size.is_power_of_two() && g.is_power_of_two()
            );
            let mut pos = 0;
            for c in calls {
                let group = c.layer * b / BODY;
                assert!(seen.insert((c.layer, c.start)));
                assert_eq!(pos % c.len, 0);
                assert_eq!(group, h + pos / (size / g));
                total[group] += c.len;
                pos += c.len;
            }
        }
        assert_eq!(seen.len(), 4 * BODY);
        assert_eq!(total, vec![(BODY / b) * (200 * D * t + 8 * t * t); b]);
    }
}
