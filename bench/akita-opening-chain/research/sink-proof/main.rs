include!("shared.inc");
include!("endpoints.inc");
include!("fraction.inc");
include!("domain.rs");

use akita_pcs::custom_source::SignedBlockPoly;
use rayon::prelude::*;
use std::io::{Cursor, Read};
use std::time::Instant;

const TAG: &[u8] = b"atlas/research/qwen3-g26/public-attention/two-poles-17/v1";
const D: usize = 128;
const T: usize = 1024;
const H: usize = 448;
const R: usize = H * T;
const SIDE: usize = 6 + D * 4;
const BITS: usize = 17;
const B: usize = 1 << BITS;
const VARS: usize = BITS + 3;
const CAP: usize = 21;
type Config = Signed<16>;
type GapList = Vec<Vec<u32>>;
type Point = (Vec<E>, E);

fn el(x: i64) -> E {
    ext(scalar(x))
}
fn inv(v: E) -> Result<E> {
    v.inverse().ok_or_else(|| "zero inverse".into())
}
fn as_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[..4].try_into().unwrap())
}
fn elapsed(t: Instant) -> f64 {
    t.elapsed().as_secs_f64()
}

struct Public {
    id: [u8; 32],
    q: Vec<i16>,
    k: Vec<i16>,
    v: Vec<i32>,
    y: Vec<i32>,
    table: Vec<i32>,
    full: Vec<usize>,
    local: Vec<usize>,
    mask: Vec<u8>,
}

impl Public {
    fn read(prefix: &str, pin: &str) -> Result<Self> {
        let from = |name: &str, n: usize| -> Result<Vec<u8>> {
            let f = format!("{prefix}/{name}");
            if fs::metadata(&f)?.len() != n as u64 {
                return Err("public length".into());
            }
            let out = fs::read(f)?;
            if out.len() != n {
                return Err("public size".into());
            }
            Ok(out)
        };
        let mask = from("mask", H / 2)?;
        let e = from("e", B * 4)?;
        if content_hash(&e) != pin {
            return Err("exponential table pin".into());
        }
        let q = from("q", 2 * R * D)?;
        let k = from("k", R * D)?;
        let v = from("v", 2 * R * D)?;
        let y = from("y", 4 * R * D)?;
        let id = digest(&[TAG, &mask, &e, &q, &k, &v, &y]);
        let (full, local): (Vec<_>, Vec<_>) = (0..H).partition(|h| mask[h / 2] == 0);
        if mask.iter().any(|&v| v > 1) || !matches!(local.len(), 0 | 256) {
            return Err("bad policy".into());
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
        let y = wide(y);
        if v.iter().chain(&y).any(|x| x.unsigned_abs() > 1 << 23) {
            return Err("unlifted value".into());
        }
        let table = wide(e);
        if table[0] != 65536 || table.iter().any(|&x| !(0..=65536).contains(&x)) {
            return Err("exponential range".into());
        }
        Ok(Self {
            id,
            q: narrow(q),
            k: narrow(k),
            v,
            y,
            table,
            full,
            local,
            mask,
        })
    }
    fn score(&self, h: usize, i: usize, j: usize) -> i64 {
        let a = (h * T + i) * D;
        let b = (h / 2 * T + j) * D;
        self.q[a..a + D]
            .iter()
            .zip(&self.k[b..b + D])
            .map(|(&x, &y)| i64::from(x) * i64::from(y))
            .sum()
    }
}

fn adjust(m: i64) -> i64 {
    let mut q = ((m - 2) / 65535).max(1);
    for k in [1, 2, 4, 8] {
        q |= q >> k;
    }
    let c = (m - 65536 + q - 1) / (2 * q);
    65536 + (2 * c + 1) * q - m
}
fn start(local: bool, i: usize) -> usize {
    if local && i > 128 {
        128 * i - 128 * 127 / 2
    } else {
        i * (i + 1) / 2
    }
}
fn pairs(local: bool, i: usize) -> usize {
    if local {
        128.min(i + 1)
    } else {
        i + 1
    }
}
fn position(i: usize, n: usize, j: usize) -> usize {
    if j < 32 {
        j
    } else {
        j + i + 1 - n
    }
}
fn advice(p: &Public) -> Result<(Vec<u8>, GapList)> {
    let mut bytes = vec![0u8; R * SIDE];
    let dirs = bytes
        .par_chunks_mut(T * SIDE)
        .enumerate()
        .map(|(h, head)| -> std::result::Result<_, &'static str> {
            let mut out = Vec::with_capacity(start(p.mask[h / 2] != 0, T));
            let mut logits = [0i64; T];
            for (i, row) in head.chunks_exact_mut(SIDE).enumerate() {
                let n = pairs(p.mask[h / 2] != 0, i);
                let mut high = i64::MIN;
                let mut winner = 0u16;
                for (r, s) in logits[..n].iter_mut().enumerate() {
                    let j = position(i, n, r);
                    *s = p.score(h, i, j);
                    if *s > high {
                        winner = j as u16;
                        high = *s;
                    }
                }
                let mut mass = 0i64;
                let mut raw = [0i64; D];
                for (r, &s) in logits[..n].iter().enumerate() {
                    let g = (high - s) as usize;
                    let w = i64::from(*p.table.get(g).ok_or("gap outside domain")?);
                    out.push(g as u32);
                    mass += w;
                    if w != 0 {
                        let a = (h / 2 * T + position(i, n, r)) * D;
                        for (x, &v) in raw.iter_mut().zip(&p.v[a..a + D]) {
                            *x += w * i64::from(v);
                        }
                    }
                }
                let extra = adjust(mass);
                let d = mass + extra;
                row[..2].copy_from_slice(&winner.to_le_bytes());
                row[2..6].copy_from_slice(&(mass as u32).to_le_bytes());
                for (k, b) in row[6..].chunks_exact_mut(4).enumerate() {
                    let z = raw[k] + extra * i64::from(p.v[(h / 2 * T + i) * D + k]) + d / 2
                        - d * i64::from(p.y[(h * T + i) * D + k]);
                    if !(0..d).contains(&z) {
                        return Err("output disagrees with integer model");
                    }
                    b.copy_from_slice(&(z as u32).to_le_bytes());
                }
            }
            Ok(out)
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok((bytes, dirs))
}

// Everything except the gap histogram is fixed from public and disclosed data.
struct Directions {
    a: Vec<E>,
    v: Vec<E>,
    max: Vec<i64>,
    u: E,
    goal: E,
}
fn scale(a: E, x: i64) -> E {
    let f = scalar(x);
    E::new(a.coeffs[0] * f, a.coeffs[1] * f)
}
fn directions(p: &Public, side: &[u8], ch: &mut impl ProofChannel) -> Result<Directions> {
    if side.len() != R * SIDE {
        return Err("row advice size".into());
    }
    public_bytes(ch, site(0, 0), &digest(&[&p.id, side]))?;
    let x = ext_challenges::<E, _>(ch, site(0, 1), 28)?;
    let a = sc::equality(&x[..19]);
    let b = sc::equality(&x[19..26]);
    let (eta, u) = (x[26], x[27]);
    let v =
        p.v.par_chunks_exact(D)
            .map(|w| {
                b.iter()
                    .zip(w)
                    .fold(eta, |s, (&weight, &v)| s + scale(weight, v.into()))
            })
            .collect();
    let mut maxima = vec![0; R];
    let goal = maxima
        .par_chunks_mut(T)
        .enumerate()
        .map(|(h, list)| -> std::result::Result<_, &'static str> {
            let mut goal = E::zero();
            for (i, mx) in list.iter_mut().enumerate() {
                let r = h * T + i;
                let row = &side[r * SIDE..(r + 1) * SIDE];
                let j = u16::from_le_bytes([row[0], row[1]]) as usize;
                if j > i || (p.mask[h / 2] != 0 && j >= 32 && i >= j + 96) {
                    return Err("winner not visible");
                }
                *mx = p.score(h, i, j);
                let mass = i64::from(as_u32(&row[2..]));
                if !(65536..=65536 * T as i64).contains(&mass) {
                    return Err("mass range");
                }
                let extra = adjust(mass);
                let d = mass + extra;
                let mut value = scale(eta, mass);
                for (k, bytes) in row[6..].chunks_exact(4).enumerate() {
                    let rem = i64::from(as_u32(bytes));
                    if rem >= d {
                        return Err("residual range");
                    }
                    let raw = d * i64::from(p.y[r * D + k]) + rem
                        - d / 2
                        - extra * i64::from(p.v[(h / 2 * T + i) * D + k]);
                    value += scale(b[k], raw);
                }
                goal += a[r] * value + scale(u, mass);
            }
            Ok(goal)
        })
        .collect::<std::result::Result<Vec<_>, _>>()?
        .into_iter()
        .fold(E::zero(), |x, y| x + y);
    Ok(Directions {
        a,
        v,
        max: maxima,
        u,
        goal,
    })
}
fn histogram(g: &GapList, d: &Directions, p: &Public) -> Vec<E> {
    let parts = 4usize;
    (0..parts)
        .into_par_iter()
        .map(|s| {
            let mut bins = vec![E::zero(); B];
            for h in (s..H).step_by(parts) {
                let mut it = g[h].iter();
                let v = &d.v[h / 2 * T..];
                for i in 0..T {
                    let n = pairs(p.mask[h / 2] != 0, i);
                    let a = d.a[h * T + i];
                    for r in 0..n {
                        let j = position(i, n, r);
                        bins[*it.next().unwrap() as usize] += d.u + a * v[j];
                    }
                }
                assert_eq!(it.next(), None);
            }
            bins
        })
        .reduce_with(|mut a, b| {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
            a
        })
        .unwrap()
}
fn limbs(c: &[E]) -> Vec<i16> {
    let mut h = vec![0; 8 * B];
    for (j, x) in c.iter().enumerate() {
        for (k, f) in x.coeffs.iter().enumerate() {
            let w = f.to_canonical_u64();
            for l in 0..4 {
                h[(4 * k + l) * B + j] = (((w >> (l * 16)) & 65535) as i32 - 32768) as i16;
            }
        }
    }
    h
}
fn packed(mut r: Vec<E>, value: E) -> Result<Point> {
    let mut factor = E::one();
    for s in [el(1 << 16), el(1i64 << 32), E::new(F::zero(), F::one())] {
        factor *= E::one() + s;
        r.push(s * inv(E::one() + s)?);
    }
    Ok((r, value * inv(factor)? - el(32768)))
}
fn table(
    ch: &mut impl ProofChannel,
    c: Option<Vec<E>>,
    p: &Public,
    z: [E; 2],
    tot: [E; 2],
    goal: E,
) -> Result<Point> {
    let mix = ext_challenges::<E, _>(ch, site(40000, 0), 2)?;
    let mut claim = goal + mix[0] * tot[0] + mix[1] * tot[1];
    let mut weight = Vec::with_capacity(B);
    for (x, &e) in p.table.iter().enumerate() {
        let key = el(x as i64);
        weight.push(el(e.into()) + mix[0] * inv(z[0] - key)? + mix[1] * inv(z[1] - key)?);
    }
    let mut h = c;
    let mut point = Vec::with_capacity(BITS);
    for i in 0..BITS {
        let mut msg = [E::zero(); 2];
        if let Some(v) = &h {
            for (a, b) in v.chunks_exact(2).zip(weight.chunks_exact(2)) {
                msg[0] += a[0] * b[0];
                msg[1] += (a[1] + a[1] - a[0]) * (b[1] + b[1] - b[0]);
            }
        }
        let r = sc::round(ch, 40001, i, &mut msg, &mut claim)?;
        if let Some(v) = &mut h {
            fold(v, r);
        }
        fold(&mut weight, r);
        point.push(r);
    }
    let mut y = [h.map_or(E::zero(), |v| v[0])];
    exchange_extension_group::<F, E, _>(ch, site(40002, 0), &mut y)?;
    if claim != weight[0] * y[0] {
        return Err("weighted table".into());
    }
    packed(point, y[0])
}

// Each block exposes a separate numerator and denominator at both poles.
// Leaf denominators stored in memory start at -gap, including zero on vacant slots.
fn paired(
    ch: &mut impl ProofChannel,
    start: u32,
    bits: usize,
    z: [E; 2],
    leaves: Option<Vec<Frac>>,
) -> Result<([E; 2], Vec<E>, Frac, E)> {
    let prove = leaves.is_some();
    let mut levels = Vec::new();
    let mut roots = [E::zero(); 4];
    let shifted = |x: Frac, z: E| Frac(x.0, z + x.1);
    if let Some(v) = &leaves {
        let n = 1 << bits;
        if v.len() != n {
            return Err("block length".into());
        }
        let mut layer = (0..n)
            .into_par_iter()
            .with_min_len(4096)
            .map(|i| {
                let j = i * 2 & (n - 1);
                let pole = z[i >> (bits - 1)];
                shifted(v[j], pole).merge(shifted(v[j + 1], pole))
            })
            .collect::<Vec<_>>();
        while layer.len() > 2 {
            let parent = layer
                .par_chunks_exact(2)
                .with_min_len(2048)
                .map(|x| x[0].merge(x[1]))
                .collect();
            levels.push(layer);
            layer = parent;
        }
        roots = [layer[0].0, layer[0].1, layer[1].0, layer[1].1];
    }
    exchange_extension_group::<F, E, _>(ch, site(start, 0), &mut roots)?;
    let prior = [Frac(roots[0], roots[1]), Frac(roots[2], roots[3])];
    let values = [roots[0] * inv(roots[1])?, roots[2] * inv(roots[3])?];
    let r = ext_challenge(ch, site(start, 1))?;
    let (mut x, mut claim, mut endpoints) = fraction_rounds(
        ch,
        start,
        bits,
        None,
        true,
        prove,
        levels,
        vec![r],
        prior[0].line(prior[1], r),
        prior,
        |_, _| {},
    )?;
    let t = x.pop().unwrap();
    let delta = z[1] - z[0];
    let correction = t * (E::one() - t) * delta * delta;
    let pole = z[0] + t * delta;
    claim.1 -= correction;
    for e in &mut endpoints {
        e.1 -= correction;
    }
    let mut bottom = Vec::new();
    if let Some(mut v) = leaves {
        v.par_iter_mut().for_each(|x| x.1 += pole);
        bottom.push(v);
    }
    let (point, out, _) = fraction_rounds(
        ch,
        start + 30,
        bits,
        None,
        true,
        prove,
        bottom,
        x,
        claim,
        endpoints,
        |_, _| {},
    )?;
    Ok((values, point, out, pole))
}
struct Times {
    tree: f64,
    term: f64,
    table: f64,
}
fn reduce(
    ch: &mut impl ProofChannel,
    p: &Public,
    d: &Directions,
    commit: &[u8],
    witness: Option<(&GapList, Vec<E>)>,
    audit: bool,
) -> Result<(Point, Times)> {
    public_bytes(ch, site(1, 0), commit)?;
    let zz = ext_challenges::<E, _>(ch, site(1, 1), 2)?;
    let z = [zz[0], zz[1]];
    let mut total = [E::zero(); 2];
    let mut times = Times {
        tree: 0.,
        term: 0.,
        table: 0.,
    };
    for (i, block) in blocks(p).into_iter().enumerate() {
        let clock = Instant::now();
        let v = witness.as_ref().map(|(g, _)| block.leaves(p, g, d));
        let (sum, x, out, pole) = paired(ch, 20 + 100 * i as u32, block.bits(), z, v)?;
        times.tree += elapsed(clock);
        for k in 0..2 {
            total[k] += sum[k];
        }
        if witness.is_none() || audit {
            let clock = Instant::now();
            let expected = block.read(p, d, &x, pole);
            if out != expected {
                return Err(format!("terminal {block:?}").into());
            }
            times.term += elapsed(clock);
        }
    }
    let start = Instant::now();
    let point = table(ch, witness.map(|(_, c)| c), p, z, total, d.goal)?;
    times.table = elapsed(start);
    Ok((point, times))
}

fn main() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    let action = args.get(1).ok_or("action")?.as_str();
    if action == "plan" {
        catalog::<Config>(vec![], "late.akita", VARS)?;
        println!("{}", content_hash(&fs::read("late.akita")?));
        return Ok(());
    }
    if std::env::var_os("AKITA_QA").is_some() {
        return Err("tree variant disallowed".into());
    }
    let t = Instant::now();
    let pin = args.get(3).ok_or("trusted catalog pin")?;
    let cat = fs::read("late.akita")?;
    if &content_hash(&cat) != pin {
        return Err("schedule pin".into());
    }
    let scheme = AkitaCommitmentScheme::<Config>::new(TrustedScheduleCatalog::from_artifact_bytes(
        &cat, CHUNKS,
    )?);
    let row = scheme.schedules().rows().next().ok_or("catalog row")?;
    let dp = row.profiles().final_group;
    let setup = scheme.setup_prover(VARS, 1)?;
    let setup_s = elapsed(t);
    let t = Instant::now();
    let p = Public::read(
        args.get(2).ok_or("public input")?,
        args.get(4).ok_or("registered table pin")?,
    )?;
    let read_s = elapsed(t);
    let n: usize = blocks(&p).iter().map(|b| 1usize << b.bits()).sum();
    let live = p.full.len() * start(false, T) + p.local.len() * start(true, T);
    if action == "verify" {
        let t = Instant::now();
        if fs::metadata("side")?.len() != (R * SIDE) as u64 {
            return Err("advice length".into());
        }
        let side = fs::read("side")?;
        let [commit, red, proof] = read_frames("packet")?;
        let wire = elapsed(t);
        let t = Instant::now();
        let parsed = parse(dp, &commit)?;
        let mut ch = new_verifier_channel(TAG, &red);
        let d = directions(&p, &side, &mut ch)?;
        let projection = elapsed(t);
        let ((point, value), times) = reduce(&mut ch, &p, &d, &commit, None, false)?;
        ch.check_eof()?;
        let open = Instant::now();
        let claim = PolynomialGroupClaims::new(point, vec![value], &parsed)?;
        let st =
            GroupBatchStatement::new(row.selection(), OpeningClaims::from_groups(vec![claim])?)?;
        let bind = digest(&[TAG, &p.id, &side, &commit, &red]);
        let verifier = scheme.verifier(scheme.setup_verifier(&setup)?)?;
        verifier.batched_verify(
            &proof,
            &bind,
            st,
            BasisMode::Lagrange,
            SetupPolicy::Check(None),
        )?;
        let opening = elapsed(open);
        let warm = elapsed(t);
        println!(
            "verify,{setup_s},{read_s},{wire},{projection},{},{},{},{opening},{warm}",
            times.tree, times.term, times.table
        );
        return Ok(());
    }
    let audit = action == "audit";
    if !audit && action != "prove" {
        return Err("choose prove, audit or verify".into());
    }
    let t = Instant::now();
    let backend = CpuBackend::<F, E>::new(setup.expanded.clone())?;
    let (side, g) = advice(&p)?;
    assert_eq!(g.iter().map(Vec::len).sum::<usize>(), live);
    let prepared = elapsed(t);
    let mut ch = new_prover_channel(TAG);
    let d = directions(&p, &side, &mut ch)?;
    let projection = elapsed(t) - prepared;
    let h = histogram(&g, &d, &p);
    let histogram = elapsed(t) - prepared - projection;
    let signed = SignedBlockPoly::i16(limbs(&h), VARS)?;
    let group = backend.commit(
        scheme.schedules(),
        &backend.import_source(vec![signed])?,
        GroupContext::explicit(&dp),
    )?;
    let commit = coeff(&group.committed_group);
    let commitment = elapsed(t) - prepared - projection - histogram;
    let ((point, value), times) = reduce(&mut ch, &p, &d, &commit, Some((&g, h)), audit)?;
    let open = Instant::now();
    let red = ch.narg_string().to_vec();
    let claim = PolynomialGroupClaims::new(point, vec![value], group.committed_group)?;
    let opening = SelectedProverOpeningData::from_committed_claims::<Config>(
        OpeningClaims::from_groups(vec![claim])?,
        vec![group.private_handle],
        scheme.schedules(),
    )?;
    let bind = digest(&[TAG, &p.id, &side, &commit, &red]);
    let proof = scheme.batched_prove(&setup, opening, &backend, &bind, BasisMode::Lagrange)?;
    let opening = elapsed(open);
    let warm = elapsed(t);
    let wire = Instant::now();
    fs::write("side", &side)?;
    write_frames("packet", &[&commit, &red, &proof])?;
    let bytes = fs::metadata("packet")?.len();
    let io = elapsed(wire);
    println!("{action},{setup_s},{read_s},{prepared},{projection},{histogram},{commitment},{},{},{},{opening},{warm},{io},{live},{n},{},{},{},{},{},{}",
            times.tree,times.term,times.table,blocks(&p).len(),side.len(),commit.len(),red.len(),proof.len(),bytes);
    Ok(())
}

#[cfg(test)]
mod checks {
    use super::*;
    fn u(i: usize) -> E {
        E::new(scalar(47 * i as i64 + 17), scalar(109 - 5 * i as i64))
    }
    #[test]
    fn signed_recovery() -> Result<()> {
        let mut h = (0..B).map(u).collect::<Vec<_>>();
        h[3] = E::new(-F::one(), F::zero());
        h[5] = E::zero();
        let x = (3..BITS + 3).map(u).collect::<Vec<_>>();
        let (pt, v) = packed(x.clone(), dot(&sc::equality(&x), &h))?;
        let y = limbs(&h)
            .into_iter()
            .map(|z| el(z.into()))
            .collect::<Vec<_>>();
        assert_eq!(dot(&sc::equality(&pt), &y), v);
        Ok(())
    }
    #[test]
    fn both_roots_and_last_layer() -> Result<()> {
        for n in 3..=11 {
            let z = [u(10001), u(11000)];
            let leaves = (0..1 << n)
                .map(|i| {
                    if i % 5 == 2 {
                        Frac(E::zero(), E::zero())
                    } else {
                        Frac(u(i), -el(i as i64))
                    }
                })
                .collect::<Vec<_>>();
            let mut ch = new_prover_channel(TAG);
            let data = paired(&mut ch, 5, n, z, Some(leaves.clone()))?;
            let mut vr = new_verifier_channel(TAG, ch.narg_string());
            assert_eq!(paired(&mut vr, 5, n, z, None)?, data);
            vr.check_eof()?;
            let (values, r, out, pole) = data;
            for i in 0..2 {
                let mut v = E::zero();
                for a in &leaves {
                    v += a.0 * inv(a.1 + z[i])?;
                }
                assert_eq!(values[i], v);
            }
            let eq = sc::equality(&r);
            let f = leaves
                .iter()
                .zip(eq)
                .fold(Frac(E::zero(), pole), |s, (x, a)| {
                    Frac(s.0 + a * x.0, s.1 + a * x.1)
                });
            assert_eq!(out, f);
        }
        Ok(())
    }
    #[test]
    fn prefix_and_occupied_corner() {
        let mut p = Public {
            id: [0; 32],
            q: vec![0; D * T * 32],
            k: vec![0; D * T * 16],
            y: vec![],
            v: vec![],
            table: vec![],
            full: (0..8).collect(),
            local: (16..32).collect(),
            mask: (0..16).map(|i| u8::from(i >= 8)).collect(),
        };
        let d = Directions {
            a: (0..T * 32).map(u).collect(),
            v: (0..T * 16).map(|j| u(17 + 2 * j)).collect(),
            max: (0..32 * T)
                .map(|i| (i % T + 1).pow(2) as i64 + 1000)
                .collect(),
            u: u(1607),
            goal: E::zero(),
        };
        for h in 0..32 {
            for i in 0..T {
                p.q[(h * T + i) * D + 97] = (i + 1) as i16;
                p.k[(h / 2 * T + i) * D + 97] = i as i16;
                p.q[(h * T + i) * D + 127] = h as i16;
                p.k[(h / 2 * T + i) * D + 127] = h as i16 / 2;
            }
        }
        let g = (0..32)
            .map(|h| {
                let mut keys = vec![];
                for i in 0..T {
                    for j in 0..=i {
                        if h < 16 || j < 32 || i < j + 96 {
                            keys.push(
                                (d.max[h * T + i]
                                    - (i + 1) as i64 * j as i64
                                    - (h * (h / 2)) as i64) as u32,
                            );
                        }
                    }
                }
                keys
            })
            .collect();
        for block in [
            Block::Full(0),
            Block::Full(4),
            Block::Window(0),
            Block::Tail,
        ] {
            let pt = (0..block.bits()).map(|i| u(i + 311)).collect::<Vec<_>>();
            let z = u(9901);
            let leaves = block.leaves(&p, &g, &d);
            let mut literal = Frac(E::zero(), z);
            let mut visits = vec![false; T * T * 32];
            let mut count = 0;
            for (t, (f, w)) in leaves.into_iter().zip(sc::equality(&pt)).enumerate() {
                if let Some((h, i, j)) = block.slot(&p, t) {
                    assert!(j <= i && (h < 16 || j < 32 || i < j + 96));
                    assert!(!std::mem::replace(&mut visits[(h * T + i) * T + j], true));
                    count += 1;
                } else {
                    assert_eq!(f, Frac(E::zero(), E::zero()));
                }
                literal.0 += w * f.0;
                literal.1 += w * f.1;
            }
            let want = match block {
                Block::Full(_) => 4 * 512 * T,
                Block::Window(_) => 16 * start(true, T) + 8 * 512,
                Block::Tail => 8 * 512,
            };
            assert_eq!(count, want);
            assert_eq!(block.read(&p, &d, &pt, z), literal);
        }
    }
}
