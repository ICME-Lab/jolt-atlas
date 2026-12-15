// I0186. Global addresses are (low, offset, joined histogram bits,
// remaining histogram bits). Only the first and third occur in a local proof.
const LOCAL_LEVELS: usize = 5;

#[derive(Debug, PartialEq)]
struct Restart {
    point: Vec<E>,
    pair: [E; 2],
}

struct Piece {
    first: usize,
    groups: usize,
    low: usize,
    offset: usize,
}

fn pieces(blocks: &[(usize, usize, Vec<Call>)], top: usize, levels: usize) -> Result<Vec<Piece>> {
    let mut next = [0usize; 4];
    let mut out = vec![];
    // The transcript visits the first histogram pair, then shared
    // tails, then the second pair. Every source histogram is packed
    // by decreasing local span, independent of this traversal.
    let mut order: Vec<_> = blocks.iter().enumerate().collect();
    order.sort_by_key(|(_, (_, g, calls))| {
        std::cmp::Reverse(calls.iter().map(|c| c.len).sum::<usize>() / (*g).max(1))
    });
    for (i, (h, g, calls)) in order {
        let size = calls.iter().map(|c| c.len).sum::<usize>();
        if !size.is_power_of_two() || !g.is_power_of_two() || h % g != 0 || h + g > 4 || (size / g) < 4 << levels {
            return Err("product cut geometry".into());
        }
        let span = (size / g) >> levels;
        let start = next[*h];
        for p in &mut next[*h..h + g] {
            if start % span != 0 || *p != start || start + span > 1 << top {
                return Err("misaligned product tile".into());
            }
            *p += span;
        }
        out.push((i, Piece {
            first: *h,
            groups: *g,
            low: span.ilog2() as usize,
            offset: start / span,
        }));
    }
    out.sort_by_key(|p| p.0);
    Ok(out.into_iter().map(|(_, p)| p).collect())
}

fn write_cells(dest: &mut [E], words: &[u16], z: E, levels: usize) {
    let zz = z * z;
    assert_eq!(dest.len() << levels, words.len());
    dest.par_iter_mut()
        .with_min_len(1024)
        .zip(words.par_chunks_exact(1 << levels))
        .for_each(|(out, a)| {
            *out = a
                .chunks_exact(2)
                .map(|q| shifted_pair(q, z, zz))
                .reduce(|x, y| x * y)
                .unwrap();
        });
}

impl Context {
    fn upper_cells(&self, shifts: &[E], top: usize, levels: usize) -> Vec<E> {
        let mut cells = vec![E::one(); 4 << top];
        for (j, &z) in shifts.iter().enumerate() {
            let mut at = j << top;
            for c in forest_layout(self.d.t, j * (BODY / 4), BODY / 4).into_iter().flatten() {
                let end = at + (c.len >> levels);
                let l = &self.layers[c.layer];
                let mut temp;
                let words = if c.start == GAP {
                    &l.rem
                } else {
                    temp = vec![0; c.len];
                    l.fill_range(&self.d, c.start, &mut temp);
                    &temp
                };
                write_cells(&mut cells[at..end], words, z, levels);
                at = end;
            }
        }
        cells
    }
}

fn upper_proof(
    ch: &mut impl ProofChannel,
    top: usize,
    layout: &[Piece],
    cells: Option<Vec<E>>,
) -> Result<(Vec<E>, Vec<Restart>)> {
    let prover = cells.is_some();
    let n = top + 2;
    let mut levels = cells.map(|a| tree(a).0).unwrap_or_default();
    if prover && n >= 22 {
        columns::footprint("range_cut", n);
    }
    // join_roots counts one implicit leaf level. Here the cells
    // themselves are the first stored level. Descend only n bits.
    let (x, goal, roots, last) = join_roots(ch, 14700, &mut levels, prover, n + 1, 2, false)?;
    // Extract endpoint pairs from the last sumcheck before it folds
    // any offset coordinates. No second scan of a full level is needed.
    let mut taps = vec![[[E::zero(); 2]; 4]; layout.len()];
    let (x, _, last) = descend(
        ch,
        14700,
        n,
        &[],
        None,
        true,
        false,
        prover,
        levels,
        x,
        goal,
        last,
        |depth, v| {
            for (p, slots) in layout.iter().zip(&mut taps) {
                if depth + 1 != p.low {
                    continue;
                }
                for (i, q) in slots[..p.groups].iter_mut().enumerate() {
                    let pos = 2 * (((p.first + i) << (top - p.low)) + p.offset);
                    *q = [v[pos], v[pos + 1]];
                }
            }
        },
    )?;
    let mut pairs = vec![];
    for (p, slots) in layout.iter().zip(taps) {
        let g = p.groups.ilog2() as usize;
        let weights = sc::equality(&x[top..top + g]);
        for b in 0..2 {
            pairs.push(weights.iter().zip(&slots).fold(E::zero(), |s, (w, v)| s + *w * v[b]));
        }
    }
    exchange_extension_group::<F, E, _>(ch, site(14730, 0), &mut pairs)?;
    // The unoccupied suffix has product one. This form also covers
    // selectors with value zero. No quotient of selector weights occurs.
    let mut back = [E::one(); 2];
    let mut out = vec![];
    for (p, q) in layout.iter().zip(pairs.as_chunks::<2>().0) {
        let g = p.groups.ilog2() as usize;
        let w = chi(&x[p.low..top], p.offset) * chi(&x[top + g..], p.first >> g);
        for b in 0..2 {
            back[b] += w * (q[b] - E::one());
        }
        let mut point = x[..p.low].to_vec();
        point.extend_from_slice(&x[top..top + g]);
        out.push(Restart { point, pair: *q });
    }
    if back != last {
        return Err("product cut endpoints".into());
    }
    let u = ext_challenge(ch, site(14730, 1))?;
    for v in &mut out {
        v.point[0] = u;
    }
    Ok((roots, out))
}

fn lower_proof(
    ch: &mut impl ProofChannel,
    stage: u32,
    n: usize,
    cut: &Restart,
    shifts: &[E],
    words: Option<&[u16]>,
) -> Result<(Vec<E>, E, Vec<E>, [E; 2])> {
    scalar_descent(ch, stage, n, cut, shifts, words, false)
}

fn scalar_descent(
    ch: &mut impl ProofChannel,
    stage: u32,
    n: usize,
    cut: &Restart,
    shifts: &[E],
    words: Option<&[u16]>,
    stop: bool,
) -> Result<(Vec<E>, E, Vec<E>, [E; 2])> {
    let d = cut.point.len();
    if d + 3 > n || d < 2 || words.is_some_and(|w| w.len() != 1 << n) {
        return Err("short product restart".into());
    }
    // The pair row is a placeholder, as in upper_tree. The last
    // materialized row has 2^(d+1) entries. Do not rebuild its parents.
    let mut levels = vec![];
    if let Some(w) = words {
        levels.push(vec![]);
        levels.push(quad_products(w, shifts));
        while levels.len() < n - d - 1 {
            levels.push(parent_row(levels.last().unwrap()));
        }
    }
    if words.is_some() && n >= 22 {
        columns::footprint("range_levels", n);
    }
    let [a, b] = cut.pair;
    let (x, claim, last) = descend(
        ch,
        stage,
        if stop { n - 2 } else { n },
        shifts,
        if stop { None } else { words },
        true,
        !stop,
        words.is_some(),
        levels,
        cut.point.clone(),
        a + cut.point[0] * (b - a),
        cut.pair,
        |_, _| {},
    )?;
    Ok((x, claim, vec![], last))
}

#[cfg(test)]
#[test]
fn mixed_depth_cut() -> Result<()> {
    let full = block_layout(1024, 4, true, true);
    let plan = pieces(&full, 28 - LOCAL_LEVELS, LOCAL_LEVELS)?;
    assert_eq!(plan.len(), 10);
    for h in 0..4 {
        let rows = forest_layout(1024, 7 * h, 7);
        let mut start = 0;
        for row in rows {
            let size: usize = row.iter().map(|c| c.len).sum();
            let p = plan.iter().find(|p| {
                p.first <= h && h < p.first + p.groups &&
                    1 << (p.low + LOCAL_LEVELS) == size && p.offset * size == start
            });
            assert!(p.is_some());
            start += size;
        }
        assert_eq!(start, 242_221_056);
    }
    let tag = b"cut heights";
    let shifts = (0..4)
        .map(|i| E::new(scalar(5 + 19 * i), scalar(17 - 11 * i)))
        .collect::<Vec<_>>();
    for (bits, local) in [(8, 3), (11, 5), (12, 6)] {
        let block = 1usize << bits;
        let top = bits - local;
        let mut blocks = vec![];
        for (first, groups, scale) in [(0, 2, 1), (0, 4, 2), (0, 4, 3), (2, 2, 1)] {
            blocks.push((
                first,
                groups,
                vec![Call {
                    layer: 0,
                    start: 0,
                    len: groups * (block >> scale),
                }],
            ));
        }
        let plan = pieces(&blocks, top, local)?;
        let words = (0..4 * block).map(|i| (i * 579 + 12312) as u16).collect::<Vec<_>>();
        let mut cells = vec![E::one(); 4 << top];
        let mut want = vec![];
        for (j, &z) in shifts.iter().enumerate() {
            let len = 7 * block / 8;
            let row = &words[j * block..][..len];
            write_cells(&mut cells[j << top..][..len >> local], row, z, local);
            want.push(row.iter().fold(E::one(), |p, &w| p * (z - el(i64::from(w)))));
        }
        let mut c = new_prover_channel(tag);
        let (roots, rest) = upper_proof(&mut c, top, &plan, Some(cells))?;
        assert_eq!(roots, want);
        let mut length = (top + 2) * (top + 2) + 2 * plan.len();
        assert_eq!(c.narg_string().len(), 16 * length);
        let boundary = 16 * (top + 2) * (top + 2);
        let mut values = vec![];
        for (i, (p, r)) in plan.iter().zip(&rest).enumerate() {
            let size = 1 << (p.low + local);
            let n = p.low + local + p.groups.ilog2() as usize;
            let a = (p.first..p.first + p.groups)
                .flat_map(|j| words[j * block + p.offset * size..][..size].iter().copied())
                .collect::<Vec<_>>();
            let z = &shifts[p.first..p.first + p.groups];
            let (x, val, _, _) = lower_proof(&mut c, 15000 + 32 * i as u32, n, r, z, Some(&a))?;
            let point = sc::equality(&x);
            let direct = point
                .iter()
                .zip(&a)
                .enumerate()
                .fold(E::zero(), |s, (j, (&t, &w))| s + t * (z[j / size] - el(i64::from(w))));
            assert_eq!(direct, val);
            values.push((x, val));
            length += n * n - (n - local) * (n - local);
        }
        assert_eq!(c.narg_string().len(), 16 * length);
        let mut v = new_verifier_channel(tag, c.narg_string());
        let (got, saved) = upper_proof(&mut v, top, &plan, None)?;
        assert_eq!(got, roots);
        assert_eq!(saved, rest);
        for (i, (p, r)) in plan.iter().zip(&rest).enumerate() {
            let n = p.low + local + p.groups.ilog2() as usize;
            let (x, val, _, _) = lower_proof(
                &mut v,
                15000 + 32 * i as u32,
                n,
                r,
                &shifts[p.first..p.first + p.groups],
                None,
            )?;
            assert_eq!(values[i], (x, val));
        }
        v.check_eof()?;
        let mut bad = c.narg_string().to_vec();
        bad[boundary..boundary + 32].rotate_left(16);
        let mut v = new_verifier_channel(tag, &bad);
        assert_eq!(
            upper_proof(&mut v, top, &plan, None).unwrap_err().to_string(),
            "product cut endpoints"
        );
    }
    Ok(())
}
