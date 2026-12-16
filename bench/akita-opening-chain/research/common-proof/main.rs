include!("shared.inc");
include!("paired.inc");
include!("endpoints.inc");
include!("fraction.inc");
include!("domain.inc");
include!("ranges.rs");
include!("opening.rs");

const TAG: &[u8] = b"atlas/qwen3-g26/common-projection/v1";
const L: usize = 28;
const N: usize = T * T;
const O: usize = 1024;
const W: usize = 2048;
const HALF: usize = N / 2;
const ACTIVE: usize = L * N;
const ALLOC: usize = ACTIVE + HALF;
const A: i64 = 1 << 20;
const FIX: i64 = 1 << 32;
const COUNT: usize = 65536;
const SOURCE: usize = 1 << 25;

struct Public {
    id: [u8; 32],
    q: Vec<i16>,
    k: Vec<i16>,
    v: Vec<i32>,
    w: Vec<i16>,
    o: Vec<i32>,
    e: Vec<i32>,
    mask: Vec<u8>,
    full: Vec<usize>,
    local: Vec<usize>,
}
fn checked(f: &str, n: usize) -> Result<Vec<u8>> {
    if fs::metadata(f)?.len() != n as u64 {
        return Err("wrong byte length".into());
    }
    let x = fs::read(f)?;
    if x.len() != n {
        return Err("short read".into());
    }
    Ok(x)
}
fn unpack(v: &[u8]) -> Vec<[u16; 2]> {
    v.as_chunks::<4>()
        .0
        .iter()
        .map(|x| {
            [
                u16::from_le_bytes([x[0], x[1]]),
                u16::from_le_bytes([x[2], x[3]]),
            ]
        })
        .collect()
}
fn serialize(words: &[[u16; 2]]) -> Vec<u8> {
    words
        .iter()
        .flat_map(|w| w.iter().flat_map(|s| s.to_le_bytes()))
        .collect()
}
impl Public {
    fn read(prefix: &str, table: &str) -> Result<Self> {
        let read = |name: &str, n| checked(&format!("{prefix}/{name}"), n);
        let mask = read("mask", H / 2)?;
        let raw = read("e", 4 * B)?;
        if content_hash(&raw) != table {
            return Err("table pin".into());
        }
        let q = read("q", 2 * R * D)?;
        let k = read("k", R * D)?;
        let v = read("v", 2 * R * D)?;
        let w = read("w", 2 * L * O * W)?;
        let o = read("o", 4 * ACTIVE)?;
        let id = digest(&[TAG, &mask, &raw, &q, &k, &v, &w, &o]);
        let (full, local): (Vec<_>, Vec<_>) = (0..H).partition(|h| mask[h / 2] == 0);
        if mask.iter().any(|&z| z > 1) || !matches!(local.len(), 0 | 256) {
            return Err("bad mask".into());
        }
        let narrow = |b: Vec<u8>| {
            b.as_chunks::<2>()
                .0
                .iter()
                .map(|&x| i16::from_le_bytes(x))
                .collect::<Vec<_>>()
        };
        let wide = |b: Vec<u8>| {
            b.as_chunks::<4>()
                .0
                .iter()
                .map(|&x| i32::from_le_bytes(x))
                .collect::<Vec<_>>()
        };
        let v = wide(v);
        let w = narrow(w);
        let o = wide(o);
        if v.iter().chain(&o).any(|x| x.unsigned_abs() > 1 << 23) {
            return Err("signed bound".into());
        }
        let e = wide(raw);
        if i64::from(e[0]) != A || e[B - 1] != 0 || e.windows(2).any(|j| j[0] < j[1]) {
            return Err("table order".into());
        }
        let p = Self {
            id,
            q: narrow(q),
            k: narrow(k),
            v,
            w,
            o,
            e,
            mask,
            full,
            local,
        };
        if p.envelope() > (1 << 42) {
            return Err("accumulator envelope".into());
        }
        Ok(p)
    }
    fn envelope(&self) -> i64 {
        (0..L)
            .into_par_iter()
            .map(|l| {
                let mut maxima = [0i64; W];
                for h in 0..16 {
                    for row in self.v[(l * 8 + h / 2) * T * D..][..T * D].chunks_exact(D) {
                        for (x, &v) in maxima[h * D..].iter_mut().zip(row) {
                            *x = (*x).max(i64::from(v).abs());
                        }
                    }
                }
                self.w[l * O * W..][..O * W]
                    .chunks_exact(W)
                    .map(|row| {
                        row.iter()
                            .zip(&maxima)
                            .map(|(&x, &y)| i64::from(x).abs() * y)
                            .sum::<i64>()
                    })
                    .max()
                    .unwrap()
            })
            .max()
            .unwrap()
    }
    fn score(&self, h: usize, i: usize, j: usize) -> i64 {
        self.q[(h * T + i) * D..][..D]
            .iter()
            .zip(&self.k[(h / 2 * T + j) * D..][..D])
            .map(|(&a, &b)| i64::from(a) * i64::from(b))
            .sum()
    }
    fn previous(&self, g: usize) -> i64 {
        if g == 0 {
            A + 1
        } else {
            i64::from(self.e[g - 1])
        }
    }
}

struct Witness {
    g: GapList,
    shifts: Vec<i64>,
    words: Vec<[u16; 2]>,
}
struct Head {
    g: Vec<u32>,
    c: Vec<i64>,
    slack: Vec<[u16; 2]>,
    num: Vec<i64>,
}
impl Public {
    fn compute(&self, h: usize) -> std::result::Result<Head, &'static str> {
        let local = self.mask[h / 2] != 0;
        let mut g = Vec::with_capacity(start(local, T));
        let mut c = vec![0; T];
        let mut slack = vec![[0u16; 2]; T];
        let mut num = vec![0i64; T * D];
        let mut buf = [0i64; T];
        for i in 0..T {
            let n = pairs(local, i);
            let row = &mut buf[..n];
            for (k, x) in row.iter_mut().enumerate() {
                *x = self.score(h, i, position(i, n, k));
            }
            let high = *row.iter().max().unwrap();
            for x in row.iter_mut() {
                *x = high - *x;
            }
            if row.iter().any(|&x| x >= B as i64) {
                return Err("gap width");
            }
            let (mut lo, mut hi) = (-1i64, 32768i64);
            while hi - lo > 1 {
                let m = (lo + hi) / 2;
                let z: i64 = row
                    .iter()
                    .map(|&x| i64::from(self.e[((x + m) as usize).min(B - 1)]))
                    .sum();
                if z > A {
                    lo = m;
                } else {
                    hi = m;
                }
            }
            c[i] = high + hi;
            if i32::try_from(c[i]).is_err() {
                return Err("signed shift");
            }
            let (mut z, mut f) = (0i64, 0i64);
            let y = &mut num[i * D..][..D];
            for (k, &x) in row.iter().enumerate() {
                let idx = (x + hi) as usize;
                let e = i64::from(*self.e.get(idx).ok_or("shifted gap width")?);
                z += e;
                f += self.previous(idx);
                g.push(idx as u32);
                if e != 0 {
                    let j = position(i, n, k);
                    for (a, &v) in y.iter_mut().zip(&self.v[(h / 2 * T + j) * D..]) {
                        *a += e * i64::from(v);
                    }
                }
            }
            let d = A - z;
            slack[i] = [
                u16::try_from(d).map_err(|_| "threshold")?,
                u16::try_from(f - A - 1).map_err(|_| "predecessor")?,
            ];
            for (a, &v) in y.iter_mut().zip(&self.v[(h / 2 * T + i) * D..]) {
                *a += d * i64::from(v);
            }
        }
        Ok(Head { g, c, slack, num })
    }
    fn witness(&self) -> Result<Witness> {
        let mut g = Vec::with_capacity(H);
        let mut shifts = Vec::with_capacity(R);
        let mut words = vec![[0u16; 2]; ALLOC];
        for l in 0..L {
            let heads = (0..16)
                .into_par_iter()
                .map(|h| self.compute(16 * l + h))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            words[l * N..][..N]
                .par_chunks_mut(O)
                .enumerate()
                .try_for_each(|(i, row)| -> std::result::Result<(), &'static str> {
                    let mut v = [0i64; W];
                    for (h, list) in heads.iter().enumerate() {
                        v[h * D..][..D].copy_from_slice(&list.num[i * D..][..D]);
                    }
                    let matrix = &self.w[l * O * W..][..O * W];
                    for (o, (target, w)) in row.iter_mut().zip(matrix.chunks_exact(W)).enumerate() {
                        let a: i64 = v.iter().zip(w).map(|(&x, &y)| x * i64::from(y)).sum();
                        let r = a + FIX / 2 - FIX * i64::from(self.o[l * N + i * O + o]);
                        if !(0..FIX).contains(&r) {
                            return Err("wrong projected output");
                        }
                        *target = [r as u16, (r >> 16) as u16];
                    }
                    Ok(())
                })?;
            for head in heads {
                words[ACTIVE + shifts.len()..][..T].copy_from_slice(&head.slack);
                shifts.extend(head.c);
                g.push(head.g);
            }
        }
        Ok(Witness { g, shifts, words })
    }
}
impl Witness {
    fn side(&self, compact: bool) -> Vec<u8> {
        if compact {
            let mut count = vec![0u32; COUNT];
            for &x in self.words.iter().flatten() {
                count[x as usize] += 1;
            }
            count.into_iter().flat_map(u32::to_le_bytes).collect()
        } else {
            let mut v = serialize(&self.words[..ACTIVE + R]);
            v.extend(self.shifts.iter().flat_map(|&x| (x as i32).to_le_bytes()));
            v
        }
    }
    fn early(&self) -> Vec<i16> {
        let mut a = vec![0i16; SOURCE];
        for (y, x) in a.iter_mut().zip(&self.words[..ACTIVE]) {
            *y = (i32::from(x[1]) - 32768) as i16;
        }
        for (i, &c) in self.shifts.iter().enumerate() {
            a[ACTIVE + i] = ((c & 65535) - 32768) as i16;
            a[ACTIVE + HALF + i] = (c >> 16) as i16;
        }
        a
    }
}

fn main() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() != 7 {
        return Err("need action fixture catalog-pin table-pin mode mask-pin".into());
    }
    if std::env::var_os("AKITA_QA").is_some() {
        return Err("tree variant disallowed".into());
    }
    let compact = match args[5].as_str() {
        "compact" => true,
        "disclose" => false,
        _ => return Err("mode".into()),
    };
    let action = args[1].as_str();
    let t = Instant::now();
    let cat = fs::read(if compact { "pair.akita" } else { "late.akita" })?;
    if content_hash(&cat) != args[3] {
        return Err("schedule pin".into());
    }
    let scheme = AkitaCommitmentScheme::<Config>::new(TrustedScheduleCatalog::from_artifact_bytes(
        &cat, CHUNKS,
    )?);
    let row = scheme.schedules().rows().next().ok_or("catalog row")?;
    let profiles = row.profiles();
    let dp = profiles.final_group;
    if profiles.precommitteds.len() != usize::from(compact) {
        return Err("wrong groups".into());
    }
    let setup = if compact {
        scheme.setup_prover(25, 2)?
    } else {
        scheme.setup_prover(VARS, 1)?
    };
    let setup_s = elapsed(t);
    let t = Instant::now();
    let p = Public::read(&args[2], &args[4])?;
    if content_hash(&p.mask) != args[6] {
        return Err("mask pin".into());
    }
    let read_s = elapsed(t);
    let n: usize = blocks(&p).iter().map(|b| 1usize << b.bits()).sum();
    let live = p.full.len() * start(false, T) + p.local.len() * start(true, T);
    let length = if compact {
        4 * COUNT
    } else {
        4 * (ACTIVE + 2 * R)
    };
    let mode = [compact as u8];
    if action == "verify" {
        let t = Instant::now();
        let side = checked("side", length)?;
        let [early, late, red, proof] = read_frames("packet")?;
        let io = elapsed(t);
        let t = Instant::now();
        let mut groups = Vec::new();
        if compact {
            groups.push(parse(profiles.precommitteds[0], &early)?);
        } else if !early.is_empty() {
            return Err("extra group".into());
        }
        groups.push(parse(dp, &late)?);
        let mut ch = new_verifier_channel(TAG, &red);
        let mut d = directions(&mut ch, &p, &side, &early, compact, None)?;
        let (s, _) = combine(&mut ch, &p, &mut d, None)?;
        let project = elapsed(t);
        let (points, times) = reduce(&mut ch, &p, &d, &late, s, compact, None)?;
        ch.check_eof()?;
        let open = Instant::now();
        let mut claims = Vec::new();
        for (g, (x, y)) in groups.iter().zip(points) {
            claims.push(PolynomialGroupClaims::new(x, vec![y], g)?);
        }
        let st = GroupBatchStatement::new(row.selection(), OpeningClaims::from_groups(claims)?)?;
        let bind = digest(&[TAG, &mode, &p.id, &side, &early, &late, &red]);
        scheme
            .verifier(scheme.setup_verifier(&setup)?)?
            .batched_verify(
                &proof,
                &bind,
                st,
                BasisMode::Lagrange,
                SetupPolicy::Check(None),
            )?;
        let opening = elapsed(open);
        let warm = elapsed(t);
        println!(
            "verify,{setup_s},{read_s},{io},{project},{},{},{},{opening},{warm}",
            times.tree, times.term, times.linear
        );
        return Ok(());
    }
    if action != "prove" {
        return Err("action".into());
    }
    let t = Instant::now();
    let backend = CpuBackend::<F, E>::new(setup.expanded.clone())?;
    let w = p.witness()?;
    assert_eq!(w.g.iter().map(Vec::len).sum::<usize>(), live);
    let side = w.side(compact);
    assert_eq!(side.len(), length);
    let y = if compact { w.early() } else { Vec::new() };
    let prepared = elapsed(t);
    let mut groups = Vec::new();
    let mut early = Vec::new();
    if compact {
        let poly = SignedBlockPoly::i16(y.clone(), 25)?;
        let source = backend.import_source(vec![poly])?;
        let g = backend.commit(
            scheme.schedules(),
            &source,
            GroupContext::explicit(&profiles.precommitteds[0]),
        )?;
        early = coeff(&g.committed_group);
        groups.push(g);
    }
    let precommit = elapsed(t) - prepared;
    let mut ch = new_prover_channel(TAG);
    let clock = Instant::now();
    let mut d = directions(&mut ch, &p, &side, &early, compact, Some(&w))?;
    let projection = elapsed(clock);
    let ranges = ch.narg_string().len();
    let clock = Instant::now();
    let h = histogram(&p, &w.g, &d);
    let (s, c) = combine(&mut ch, &p, &mut d, Some(h))?;
    let c = c.unwrap();
    let histogram = elapsed(clock);
    let clock = Instant::now();
    let signed = SignedBlockPoly::i16(limbs(&c), VARS)?;
    let group = backend.commit(
        scheme.schedules(),
        &backend.import_source(vec![signed])?,
        GroupContext::explicit(&dp),
    )?;
    let late = coeff(&group.committed_group);
    groups.push(group);
    let commit = elapsed(clock);
    let (points, times) = reduce(
        &mut ch,
        &p,
        &d,
        &late,
        s,
        compact,
        Some(State { w, c, early: y }),
    )?;
    let open = Instant::now();
    let red = ch.narg_string().to_vec();
    let mut claims = Vec::new();
    let mut handles = Vec::new();
    for (g, (x, y)) in groups.into_iter().zip(points) {
        claims.push(PolynomialGroupClaims::new(x, vec![y], g.committed_group)?);
        handles.push(g.private_handle);
    }
    let opening = SelectedProverOpeningData::from_committed_claims::<Config>(
        OpeningClaims::from_groups(claims)?,
        handles,
        scheme.schedules(),
    )?;
    let bind = digest(&[TAG, &mode, &p.id, &side, &early, &late, &red]);
    let proof = scheme.batched_prove(&setup, opening, &backend, &bind, BasisMode::Lagrange)?;
    let opening = elapsed(open);
    let warm = elapsed(t);
    let io = Instant::now();
    fs::write("side", &side)?;
    write_frames("packet", &[&early, &late, &red, &proof])?;
    let bytes = fs::metadata("packet")?.len();
    let io = elapsed(io);
    println!("prove,{setup_s},{read_s},{prepared},{precommit},{projection},{histogram},{commit},{},{},{},{opening},{warm},{io},{live},{n},{},{},{},{},{ranges},{},{},{bytes}",times.tree,times.term,times.linear,blocks(&p).len(),side.len(),early.len(),late.len(),red.len(),proof.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn u(i: usize) -> E {
        E::new(scalar(99 * i as i64 - 217), scalar(47 + 18 * i as i64))
    }
    #[test]
    fn two_products() -> Result<()> {
        for n in 3..13 {
            let z = [u(99), u(122)];
            let vals = (0..1usize << (n - 1))
                .map(|i| [i as u16, 65535 - (i % 7) as u16])
                .collect::<Vec<_>>();
            let mut ch = new_prover_channel(TAG);
            let data = product(&mut ch, 5, n, z, Some(&vals))?;
            let mut verifier = new_verifier_channel(TAG, ch.narg_string());
            assert_eq!(product(&mut verifier, 5, n, z, None)?, data);
            verifier.check_eof()?;
            let (roots, (point, expected)) = data;
            let leaves = vals
                .iter()
                .flatten()
                .map(|&v| el(v.into()))
                .collect::<Vec<_>>();
            assert_eq!(expected, dot(&sc::equality(&point), &leaves));
            for j in 0..2 {
                assert_eq!(
                    roots[j],
                    leaves.iter().fold(E::one(), |a, &v| a * (z[j] - v))
                );
            }
            assert_eq!(
                power(z[0], 1 << n),
                leaves.iter().fold(E::one(), |a, _| a * z[0])
            );
        }
        Ok(())
    }
    #[test]
    fn packed_limbs() -> Result<()> {
        let c = (0..B).map(u).collect::<Vec<_>>();
        let r = (0..BITS).map(u).collect::<Vec<_>>();
        let v = dot(&sc::equality(&r), &c);
        let (x, y) = packed(r, v)?;
        assert_eq!(
            y,
            dot(
                &sc::equality(&x),
                &limbs(&c)
                    .into_iter()
                    .map(|a| el(a.into()))
                    .collect::<Vec<_>>()
            )
        );
        Ok(())
    }
    #[test]
    fn linear_and_slack() {
        for k in [0, 1, 1234567] {
            let t = el(k);
            let (hi, lo, o) = (el(65535), el(7), el(-6590));
            let n = scale(o, FIX) - el(FIX / 2) + lo + scale(hi, 65536);
            assert_eq!(
                lo + t * (hi - lo),
                (E::one() - t) * (n + el(FIX / 2) - scale(o, FIX))
                    + (t - scale(E::one() - t, 65536)) * hi
            );
            let (z, y) = (el(A - 4), el(A + 33));
            assert_eq!(
                el(4) + scale(t, 28),
                el(A) - scale(t, 2 * A + 1) + (t - E::one()) * z + t * y
            );
        }
    }
    #[test]
    fn contracted_shifts() {
        let p = Public {
            id: [0; 32],
            q: vec![],
            k: vec![],
            w: vec![],
            v: vec![],
            o: vec![],
            e: vec![],
            mask: vec![],
            full: (0..192).collect(),
            local: (192..448).collect(),
        };
        for b in [
            Block::Full(188),
            Block::Window(48),
            Block::Window(192),
            Block::Tail,
        ] {
            let r = (0..b.bits()).map(u).collect::<Vec<_>>();
            let mut w = vec![E::zero(); R];
            b.shifts(&p, &r, u(33), &mut w);
            let mut dense = vec![E::zero(); R];
            for (i, v) in sc::equality(&r).into_iter().enumerate() {
                if let Some((h, i, _)) = b.slot(&p, i) {
                    dense[h * T + i] += u(33) * v;
                }
            }
            assert_eq!(w, dense);
        }
    }
}
