// I0204. Keep the existing representative and bucket rules. The exceptional
// logits use ordinary signed gaps, including the sparse exact winner check.
pub(super) fn folded() -> bool {
    columns::certified() && std::env::var("AKITA_COVER").as_deref() == Ok("folded")
}

fn map(ids: &[usize]) -> Result<Vec<usize>> {
    if ids.len() != PROMPT + R || ids.iter().any(|&id| id >= VOCAB) {
        return Err("cover token domain".into());
    }
    let mut slot = vec![EMPTY; VOCAB];
    for (i, &w) in ids[..ids.len() - 1].iter().enumerate() {
        if slot[w] == EMPTY {
            slot[w] = i;
        }
    }
    if ids[PROMPT..].iter().any(|&w| slot[w] == EMPTY) {
        return Err("winner not among input tokens".into());
    }
    Ok(slot)
}

fn used(owner: &[usize]) -> Vec<bool> {
    let mut take = vec![false; R];
    for (i, &j) in owner.iter().enumerate() {
        if j != i {
            take[i] = true;
            take[j] = true;
        }
    }
    take
}

pub(super) struct Evidence {
    pub(super) owner: Vec<usize>,
    pub(super) head: Head,
    pub(super) known: Known,
    pub(super) ids: Vec<usize>,
    pub(super) energy: Vec<i64>,
    pub(super) cross: Vec<i64>,
    pub(super) used: Vec<bool>,
}

impl Evidence {
    #[cfg(any(test, feature = "metal"))]
    pub(super) fn write(out: &mut Vec<u8>, owners: &[u8], x: &[i64], known: &Known) -> Result<()> {
        let id = Head::owners(owners)?;
        let rows = x.as_chunks::<K>().0;
        if x.len() != R * K || known.raw.len() != R {
            return Err("cover dimensions".into());
        }
        out.extend_from_slice(owners);
        for &y in &known.raw {
            out.extend_from_slice(&i32::try_from(y)?.to_le_bytes());
        }
        for (i, take) in used(&id).into_iter().enumerate() {
            if take {
                out.extend_from_slice(&dot_int(&rows[i], &rows[i]).to_le_bytes());
            }
        }
        for (i, &j) in id.iter().enumerate() {
            if i != j {
                out.extend_from_slice(&dot_int(&rows[i], &rows[j]).to_le_bytes());
            }
        }
        Ok(())
    }

    pub(super) fn read(data: &[u8], tokens: &[usize]) -> Result<Self> {
        let owner = Head::owners(data.get(..2 * R).ok_or("short cover")?)?;
        let used = used(&owner);
        let roots = owner.iter().enumerate().filter(|(i, j)| *i == **j).count();
        let n = used.iter().filter(|&&x| x).count();
        let max_roots = (D * PLANES - BODY * 42 * K - 9 * R) / (9 * (HEAD_TILES - 1));
        if roots > max_roots || data.len() != 6 * R + 8 * (n + R - roots) {
            return Err("cover length or digit capacity".into());
        }
        let slot = map(tokens)?;
        let ids = (0..VOCAB).filter(|&id| slot[id] != EMPTY).collect::<Vec<_>>();
        if ids.len() > K {
            return Err("exception tile too large".into());
        }
        let raw: Vec<_> = data[2 * R..6 * R]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&v| i64::from(i32::from_le_bytes(v)))
            .collect();
        let targets = raw.iter().copied().map(cutoff).collect();
        let known = Known { slot, targets, raw };
        let mut values = data[6 * R..].as_chunks::<8>().0.iter().map(|&v| i64::from_le_bytes(v));
        let mut energy = vec![0; R];
        for (i, &need) in used.iter().enumerate() {
            if need {
                energy[i] = values.next().ok_or("missing cover norm")?;
                if !(0..=1 << 56).contains(&energy[i]) {
                    return Err("cover norm".into());
                }
            }
        }
        let mut cross = vec![0; R];
        for (i, &j) in owner.iter().enumerate() {
            if i != j {
                cross[i] = values.next().ok_or("missing cover product")?;
                if cross[i].unsigned_abs() > 1 << 56 {
                    return Err("cover product".into());
                }
            }
        }
        let head = Head::from_dots(&owner, &known, |i, j| (energy[j], energy[i], cross[i]))?;
        if head.upper.iter().flatten().any(|u| u.unsigned_abs() > 1 << 52) {
            return Err("cover threshold".into());
        }
        Ok(Self {
            owner,
            head,
            known,
            ids,
            energy,
            cross,
            used,
        })
    }

    pub(super) fn other(&self) -> impl Iterator<Item = usize> + '_ {
        (0..R).filter(|&i| self.owner[i] != i)
    }

    // Only the representative panels see full-vocabulary coefficients.
    // Group the unknown labels once by norm bucket. Known labels use
    // the smallest-ID tie rule, with a prefix inside the winner tile.
    pub(super) fn terms(
        &self,
        bins: &[u8],
        tokens: &[usize],
        a: &[E],
        b: &[E],
        tags: &[E],
        lo: &mut [E],
        quad: &mut [E],
        sparse: &mut Vec<(usize, E)>,
        terminal: Option<&mut digit_reader::Plan>,
        start: usize,
    ) -> Result<(E, usize)> {
        let mut active = vec![E::zero(); HEAD_TILES];
        let mut mass = vec![[E::zero(); GROUPS]; HEAD_TILES];
        let mut before = vec![E::zero(); self.ids.len()];
        let mut k = 0;
        for id in 0..VOCAB {
            let t = id / K;
            if self.known.known(id) {
                before[k] = active[t];
                active[t] += a[id % K];
                k += 1;
            } else {
                mass[t][bins[id] as usize] += a[id % K];
            }
        }
        let mut small = vec![E::zero(); self.ids.len() + 1];
        for (k, &v) in a[..self.ids.len()].iter().enumerate() {
            small[k + 1] = small[k] + v;
        }
        let labels = &tokens[PROMPT..];
        let wins = labels
            .iter()
            .map(|w| self.ids.binary_search(w).map_err(|_| "missing winner"))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let extra = tags[N_OPS + R];
        if let Some(plan) = terminal {
            plan.representatives(
                start,
                self.head.reps.iter().map(|&i| b[PROMPT - 1 + i]).collect(),
                &tags[N_BODY..N_OPS],
            );
            plan.extra(self.other().map(|i| b[PROMPT - 1 + i]).collect(), extra);
        }
        let mut rhs = E::zero();
        let mut index = start;
        let mut panel = |i: usize, m: E, all: E, above: E, own: Option<usize>| {
            let threshold = self.known.targets[i];
            rhs += m * (all * ext(scalar(threshold - BIAS)) + above * ext(scalar(1024)));
            if own.is_some() {
                rhs += tags[N_OPS + i] * ext(scalar(threshold + 1024 - self.known.raw[i] - BIAS));
            }
            for j in 0..9 {
                let limb = ext(scalar(1 << (3 * j)));
                if !lo.is_empty() {
                    lo[index] = m * limb;
                    quad[index] = E::zero();
                }
                if let Some(c) = own {
                    sparse.push((index * K + c, tags[N_OPS + i] * limb));
                }
                index += 1;
            }
        };
        let mut upper = E::zero();
        for t in 0..HEAD_TILES {
            for &i in &self.head.reps {
                let w = labels[i];
                let m = tags[N_BODY + t] * b[PROMPT - 1 + i];
                let above = if t < w / K {
                    E::zero()
                } else if t == w / K {
                    active[t] - before[wins[i]]
                } else {
                    active[t]
                };
                panel(i, m, active[t], above, (t == w / K).then_some(w % K));
                for (&q, &u) in mass[t].iter().zip(&self.head.upper[i]) {
                    upper += m * q * ext(scalar(u - BIAS));
                }
            }
        }
        let all = small[self.ids.len()];
        for i in self.other() {
            panel(i, extra * b[PROMPT - 1 + i], all, all - small[wins[i]], Some(wins[i]));
        }
        Ok((rhs + upper, index))
    }

    #[cfg(feature = "metal")]
    pub(super) fn exceptions(&self, labels: &[usize], embedding: &[i64], x: &[i64]) -> Result<Vec<i64>> {
        use rayon::prelude::*;
        let inputs = embedding.as_chunks::<K>().0;
        let rows = x.as_chunks::<K>().0;
        let targets = self.other().collect::<Vec<_>>();
        let mut out = vec![BIAS; targets.len() * K];
        out.par_chunks_exact_mut(K).zip(&targets).try_for_each(|(r, &i)| {
            for (v, &id) in r.iter_mut().zip(&self.ids) {
                let y = dot_int(&rows[i], &inputs[self.known.slot[id]]);
                *v = self.known.targets[i] + 1024 * i64::from(id >= labels[i]) - y;
                if !(0..1 << 27).contains(v) {
                    return Err("unknown gap width");
                }
            }
            Ok(())
        })?;
        Ok(out)
    }
}

#[test]
fn compact_cover_round_trip_and_rejections() -> Result<()> {
    let mut ids = vec![7; PROMPT + R];
    ids[1] = 4;
    let x = vec![1; R * K];
    let input = vec![1; K * K];
    let known = Known::new(&ids, &x, &input)?;
    let owners = (0..R)
        .flat_map(|i| ((i % 693) as u16).to_le_bytes())
        .collect::<Vec<_>>();
    let mut buf = vec![];
    Evidence::write(&mut buf, &owners, &x, &known)?;
    let check = |v: &[u8]| Evidence::read(v, &ids);
    let h = check(&buf)?;
    assert_eq!(h.known.slot[7], 0);
    assert_eq!(h.ids, [4, 7]);
    assert_eq!(h.known.raw, known.raw);
    assert_eq!(h.head.upper, Head::new(&owners, &x, &known)?.upper);
    assert_eq!(h.energy[0], 1024);
    assert_eq!(h.energy[692], 0);
    assert_eq!(h.cross[693], 1024);
    assert_eq!(h.other().count(), R - 693);
    assert!(check(&buf[..buf.len() - 1]).is_err());
    let mut bad = buf.clone();
    bad[0] = 1;
    bad[2] = 0;
    assert!(check(&bad).is_err());
    let mut bad = buf.clone();
    bad[6 * R..6 * R + 8].copy_from_slice(&(-1i64).to_le_bytes());
    assert!(check(&bad).is_err());
    bad[6 * R..6 * R + 8].copy_from_slice(&((1i64 << 56) + 1).to_le_bytes());
    assert!(check(&bad).is_err());
    let n = buf.len();
    buf[n - 8..].copy_from_slice(&i64::MIN.to_le_bytes());
    assert!(check(&buf).is_err());
    ids[PROMPT + R - 1] = 8;
    assert!(map(&ids).is_err());
    Ok(())
}
