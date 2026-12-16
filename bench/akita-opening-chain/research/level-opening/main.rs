// I0535. A single aggregate panel query with the fixed model as public registration.
#![allow(unused_imports)]
include!("shared.inc");
use akita_pcs::custom_source::SignedBlockPoly as Poly;
use rayon::prelude::*;
use std::{io::Read, time::Instant};

const TAG: &[u8] = b"akita/qwen/level-model/v1";
const N: usize = 1 << 22;
const P: usize = 63;
const TESTS: usize = 8;
fn chart() -> Result<E> {
    let pow = |mut x: E, mut n: u64| {
        let mut a = E::one();
        while n > 0 {
            if n & 1 == 1 {
                a *= x;
            }
            x *= x;
            n >>= 1;
        }
        a
    };
    let u = E::new(F::zero(), F::one());
    let p = u64::MAX - 58;
    let d = el(-131) * inv(u * u)?;
    let mut y = pow(d, (p + 3) / 8);
    if y * y != d {
        y *= pow(el(2), (p - 1) / 4);
    }
    let z = (u * y - el(1)) * inv(el(2))?;
    assert_eq!(z * z + z + el(33), E::zero());
    Ok(z)
}
#[derive(Copy, Clone, Eq, PartialEq)]
enum Mode {
    Square,
    Three,
    Split,
    Plain,
}
use Mode::*;

struct Test {
    x: Vec<E>,
    mix: Vec<E>,
    z: E,
    lo: Vec<Dig>,
    hi: Vec<E>,
}
impl Test {
    fn new(pin: &[u8], trial: usize, mode: Mode) -> Result<Self> {
        let mut ch = new_prover_channel(TAG);
        public_bytes(&mut ch, site(0, 0), &digest(&[pin, &(trial as u32).to_le_bytes()]))?;
        let x = ext_challenges::<E, _>(&mut ch, site(0, 1), 22)?;
        let mix = ext_challenges::<E, _>(&mut ch, site(0, 2), P)?;
        let mut z = ext_challenge::<E, _>(&mut ch, site(0, 3))?;
        z = if mode == Plain {
            inv(el(8))?
        } else {
            match trial {
                0 => inv(el(8))?,
                4 => el(-1),
                5 => chart()?,
                6 => E::zero(),
                7 => el(32),
                _ => z,
            }
        };
        let lo = equality(&x[..12]).into_iter().map(split4).collect();
        let hi = equality(&x[12..]);
        Ok(Self { x, mix, z, lo, hi })
    }
    fn dot<T: Copy + Into<i64>>(&self, v: &[T]) -> E {
        assert_eq!(v.len(), N);
        let mut r = E::zero();
        for (row, &h) in v.chunks_exact(4096).zip(&self.hi) {
            let mut a = [0i64; 4];
            for (&d, &m) in self.lo.iter().zip(row) {
                let w = m.into();
                for i in 0..4 {
                    a[i] += d[i] as i64 * w;
                }
            }
            r += h * joined(a);
        }
        r
    }
    fn correction(&self, mode: Mode, side: &[u8]) -> E {
        let mut v = if mode == Square {
            self.mix.iter().copied().sum::<E>() * el(16)
        } else {
            E::zero()
        };
        let lo = equality(&self.x[..12]);
        for s in side.as_chunks::<6>().0 {
            let i = u32::from_le_bytes(s[..4].try_into().unwrap()) as usize;
            let h = i16::from_le_bytes([s[4], s[5]]) as i64;
            v += self.mix[i / N] * self.hi[(i % N) >> 12] * lo[i % 4096] * el(h * 1024);
        }
        v
    }
}
fn raw_model() -> Result<Vec<i32>> {
    let mut f = fs::File::open("fine")?;
    assert_eq!(f.metadata()?.len() as usize, 4 * N * P);
    let mut v = Vec::with_capacity(P * N);
    let mut buf = vec![0; 4 * N];
    for _ in 0..P {
        f.read_exact(&mut buf)?;
        v.extend(buf.as_chunks::<4>().0.iter().map(|x| i32::from_le_bytes(*x)));
    }
    assert!(v.iter().all(|x| x.unsigned_abs() < 5_000_000));
    Ok(v)
}
fn gold(pin: &[u8]) -> Result<()> {
    let rawdata = raw_model()?;
    let mut answers = vec![];
    for t in 0..TESTS {
        let c = Test::new(pin, t, Three)?;
        let z = c.z;
        let sums = rawdata
            .par_chunks(N)
            .zip(&c.mix)
            .map(|(a, &w)| {
                let mut base = Vec::<i32>::with_capacity(N);
                let mut first = Vec::<i8>::with_capacity(N);
                let mut second = Vec::<i8>::with_capacity(N);
                for &u in a {
                    let b = (u + 4).rem_euclid(8) - 4;
                    let m = (u - b) / 8;
                    let d = (m + 4).rem_euclid(8) - 4;
                    base.push((m - d) / 8);
                    first.push(d as i8);
                    second.push(b as i8);
                }
                let p = c.dot(&base);
                let q = c.dot(&first);
                let r = c.dot(&second);
                (w * (p + z * (q + z * r)), w * (el(64) * p + el(8) * q + r))
            })
            .reduce(|| (E::zero(), E::zero()), |(a, b), (u, v)| (a + u, b + v));
        answers.extend(raw(sums.0));
        answers.extend(raw(sums.1 * inv(el(64))?));
    }
    assert_eq!(answers[..16], answers[16..32]);
    fs::write("answers", answers)?;
    Ok(())
}
struct Block {
    w: Vec<i16>,
    d: Vec<i8>,
    h: Vec<u8>,
}
impl Block {
    fn pack(a: &[i32], i: usize, m: Mode) -> Self {
        let mut w = if m == Square { vec![] } else { vec![0; N] };
        let mut d = vec![
            0;
            N * match m {
                Square => 4,
                Plain => 0,
                _ => 2,
            }
        ];
        let mut h = Vec::new();
        for (j, &u) in a.iter().enumerate() {
            let r = (u + 4) >> 3;
            let b = (r + 4) >> 3;
            let (hi, lo) = if m == Plain {
                w[j] = u as i16;
                ((u + 32768) >> 16, 0)
            } else {
                let hi = (b + 512) >> 10;
                let lo = b - (hi << 10);
                let k = if m == Square {
                    d[j] = ((lo & 31) - 16) as i8;
                    d[j + N] = (lo >> 5) as i8;
                    2 * N
                } else {
                    w[j] = lo as i16;
                    0
                };
                d[k + j] = (r - 8 * b) as i8;
                d[k + N + j] = (u - 8 * r) as i8;
                (hi, lo)
            };
            if m != Plain {
                assert_eq!(b, lo + 1024 * hi);
            }
            if hi != 0 {
                h.extend(((i * N + j) as u32).to_le_bytes());
                h.extend(i16::try_from(hi).unwrap().to_le_bytes());
            }
        }
        Self { w, d, h }
    }
    fn at(&self, c: &Test, m: Mode) -> [E; 4] {
        let mut v = [E::zero(); 4];
        if !self.w.is_empty() {
            v[0] = c.dot(&self.w);
        }
        for (i, s) in self.d.chunks_exact(N).enumerate() {
            v[i + if m == Square { 0 } else { 2 }] = c.dot(s);
        }
        v
    }
}
fn total(v: &[[E; 4]], c: &Test) -> [E; 4] {
    let mut a = [E::zero(); 4];
    for (b, &w) in v.iter().zip(&c.mix) {
        for i in 0..4 {
            a[i] += w * b[i];
        }
    }
    a
}
fn unpack(s: &[u8]) -> E {
    let f = |a: &[u8]| F::from_u64(u64::from_le_bytes(a.try_into().unwrap()));
    E::new(f(&s[..8]), f(&s[8..]))
}
fn reduce(
    ch: &mut impl ProofChannel,
    m: Mode,
    c: &Test,
    pin: &[u8],
    goal: E,
    side: &[u8],
    slot: Option<&[[E; 4]]>,
) -> Result<Vec<(Vec<E>, Vec<E>)>> {
    public_bytes(ch, site(1, 0), &digest(&[pin, &raw(goal)]))?;
    let target = goal - c.correction(m, side);
    let z = c.z;
    let mut claims = vec![];
    let sum = |v: &[E]| -> E { v.iter().zip(&c.mix).map(|(a, w)| *a * *w).sum() };
    let mut give = |ch: &mut _, x: Vec<E>, mut values: Vec<E>| -> Result<Vec<E>> {
        exchange_extension_group::<F, E, _>(ch, site(3, claims.len()), &mut values)?;
        claims.push((x, values.clone()));
        Ok(values)
    };
    let mut source = slot.map_or_else(|| vec![[E::zero(); 4]; P], |s| s.to_vec());
    let matched = match m {
        Plain => {
            let y = give(ch, c.x.clone(), source.iter().map(|s| s[0]).collect())?;
            sum(&y) * inv(el(64))? == target
        }
        Three => {
            let y = give(
                ch,
                c.x.clone(),
                source.iter().flat_map(|s| [s[0], s[2], s[3]]).collect(),
            )?;
            let v = y
                .chunks_exact(3)
                .map(|a| a[0] + z * (a[1] + z * a[2]))
                .collect::<Vec<_>>();
            sum(&v) == target
        }
        Split => {
            let mut first = total(&source, c)[2];
            let t = if z == el(-1) {
                exchange_extension_group::<F, E, _>(ch, site(2, 0), std::slice::from_mut(&mut first))?;
                ext_challenge::<E, _>(ch, site(2, 1))?
            } else {
                z * inv(E::one() + z)?
            };
            let mut x = c.x.clone();
            x.push(t);
            let low = give(ch, x, source.iter().map(|s| s[2] + t * (s[3] - s[2])).collect())?;
            let base = give(ch, c.x.clone(), source.iter().map(|s| s[0]).collect())?;
            if z == el(-1) {
                sum(&low) == first + t * (target - sum(&base))
            } else {
                sum(&base) + z * (E::one() + z) * sum(&low) == target
            }
        }
        Square => {
            let r = z + z * z;
            let s = el(32) + z * z;
            let w = el(33) + r;
            let (a, b) = if w == E::zero() {
                (E::zero(), s * inv(r)?)
            } else {
                ((s - r) * inv(w)?, E::one())
            };
            let d = (z * z - a * r) * inv(b)?;
            for p in &mut source {
                let [u, v, j, k] = *p;
                let h = u - v - j + k;
                *p = [u + a * (v - u), j - u + b * (v - u) + a * h, b * h, E::zero()];
            }
            let [g0, g1, g2, _] = total(&source, c);
            let mut y = [if w == E::zero() { g0 } else { g1 }, g2];
            exchange_extension_group::<F, E, _>(ch, site(2, 0), &mut y)?;
            let t = ext_challenge::<E, _>(ch, site(2, 1))?;
            let mut x = c.x.clone();
            x.extend([a + b * t, t]);
            let v = give(ch, x, source.iter().map(|p| p[0] + t * (p[1] + t * p[2])).collect())?;
            let f = target - d * y[1];
            let (l, h) = if w == E::zero() {
                (y[0], f * inv(r)?)
            } else {
                ((f - r * y[0]) * inv(w)?, y[0])
            };
            sum(&v) == l + t * (h + t * y[1])
        }
    };
    if !matched {
        return Err("model target".into());
    }
    Ok(claims)
}
fn bench<const B: u32>(m: Mode, name: &str, pin: &[u8]) -> Result<()> {
    let t = Instant::now();
    let cat = fs::read(format!("{name}.akita"))?;
    let scheme =
        AkitaCommitmentScheme::<Signed<B>>::new(TrustedScheduleCatalog::from_artifact_bytes(&cat, CHUNKS)?);
    let row = scheme.schedules().rows().next().ok_or("catalog")?;
    let f = row.profiles();
    let mut ps = f.precommitteds.to_vec();
    ps.push(f.final_group);
    let setup = scheme.setup_prover(
        ps.iter().map(|x| x.group.num_vars()).max().unwrap(),
        ps.iter().map(|x| x.group.num_polynomials()).sum(),
    )?;
    let backend = CpuBackend::<F, E>::new(setup.expanded.clone())?;
    let verifier = scheme.verifier(scheme.setup_verifier(&setup)?)?;
    let warmup = elapsed(t);
    let t = Instant::now();
    let a = raw_model()?;
    let read = elapsed(t);
    let t = Instant::now();
    let blocks = a
        .par_chunks(N)
        .enumerate()
        .map(|(i, b)| Block::pack(b, i, m))
        .collect::<Vec<_>>();
    drop(a);
    let side = blocks.iter().flat_map(|b| b.h.iter().copied()).collect::<Vec<_>>();
    assert_eq!(side.len(), 6 * if m == Plain { 29810 } else { 29848 });
    let prepare = elapsed(t);
    let reference = fs::read("answers")?;
    let mut trials = vec![];
    let runs = if std::env::var_os("LEVEL_AUDIT").is_some() {
        TESTS
    } else {
        4
    };
    for j in 0..runs {
        let t = Instant::now();
        let c = Test::new(pin, j, m)?;
        let v = blocks.par_iter().map(|b| b.at(&c, m)).collect::<Vec<_>>();
        let i = j * 32 + 16 * usize::from(m == Plain);
        let goal = unpack(&reference[i..i + 16]);
        trials.push((c, v, goal, elapsed(t)));
    }
    let t = Instant::now();
    let mut g = vec![];
    let mut l = vec![];
    for Block { w, mut d, .. } in blocks {
        if m != Square {
            g.push(Poly::i16(w, 22)?);
        }
        match m {
            Plain => (),
            Square => g.push(Poly::i8(d, 24)?),
            Three => {
                let s = d.split_off(N);
                g.extend([Poly::i8(d, 22)?, Poly::i8(s, 22)?]);
            }
            Split => l.push(Poly::i8(d, 23)?),
        }
    }
    let polys = if m == Split { vec![l, g] } else { vec![g] };
    assert_eq!(polys.len(), ps.len());
    let mut handles = vec![];
    let mut anchors = vec![];
    let mut roots = vec![];
    for (v, p) in polys.into_iter().zip(&ps) {
        let a = backend.commit(
            scheme.schedules(),
            &backend.import_source(v)?,
            GroupContext::explicit(p),
        )?;
        handles.push(a.private_handle);
        anchors.push(coeff(&a.committed_group));
        roots.push(a.committed_group);
    }
    let vk = digest(&[TAG, pin, &cat, &anchors.concat(), &side]);
    let registration = elapsed(t);
    for (j, (c, v, goal, project)) in trials.into_iter().enumerate() {
        let reg = digest(&[&vk, &[j as u8]]);
        let t = Instant::now();
        let mut prover = new_prover_channel(TAG);
        let claims = reduce(&mut prover, m, &c, &reg, goal, &side, Some(&v))?;
        let msg = prover.narg_string().to_vec();
        let qs = claims
            .into_iter()
            .zip(&roots)
            .map(|((x, y), a)| PolynomialGroupClaims::new(x, y, a.clone()))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let q = SelectedProverOpeningData::from_committed_claims::<Signed<B>>(
            OpeningClaims::from_groups(qs)?,
            handles.clone(),
            scheme.schedules(),
        )?;
        let domain = digest(&[&reg, &raw(goal), &msg]);
        let reduction = elapsed(t);
        let t = Instant::now();
        let proof = scheme.batched_prove(&setup, q, &backend, &domain, BasisMode::Lagrange)?;
        let open = elapsed(t);
        let check = |goal: E, msg: &[u8], proof: &[u8]| -> Result<()> {
            let c = Test::new(pin, j, m)?;
            let mut ch = new_verifier_channel(TAG, msg);
            let result = reduce(&mut ch, m, &c, &reg, goal, &side, None)?;
            ch.check_eof()?;
            let keys = ps
                .iter()
                .zip(&anchors)
                .map(|(&p, a)| parse(p, a))
                .collect::<Result<Vec<_>>>()?;
            let mut qs = vec![];
            for ((x, y), a) in result.into_iter().zip(&keys) {
                qs.push(PolynomialGroupClaims::new(x, y, a)?);
            }
            let st = GroupBatchStatement::new(row.selection(), OpeningClaims::from_groups(qs)?)?;
            let domain = digest(&[&reg, &raw(goal), msg]);
            verifier.batched_verify(proof, &domain, st, BasisMode::Lagrange, SetupPolicy::Check(None))?;
            Ok(())
        };
        let t = Instant::now();
        check(goal, &msg, &proof)?;
        let verify = elapsed(t);
        if j == 1 || j >= 4 {
            let mut r = msg.clone();
            r[0] ^= 1;
            let mut p = proof.clone();
            p[proof.len() / 2] ^= 1;
            assert!(check(goal + E::one(), &msg, &proof).is_err());
            assert!(check(goal, &r, &proof).is_err());
            assert!(check(goal, &msg, &p).is_err());
        }
        let hex = |a: &[u8]| a.iter().map(|b| format!("{b:02x}")).collect::<String>();
        println!("{name},{j},{warmup},{read},{prepare},{registration},{project},{reduction},{open},{verify},{},{},{},{},{},{},{},{},{}",
            project+reduction+open,anchors.iter().map(Vec::len).sum::<usize>(),side.len(),msg.len(),proof.len(),
            msg.len()+proof.len(),hex(&raw(c.z)),hex(&raw(goal)),hex(&vk));
    }
    Ok(())
}
fn main() -> Result<()> {
    let pin = fs::read("pin")?;
    let s = std::env::args().nth(1).ok_or("mode")?;
    match s.as_str() {
        "gold" => gold(&pin),
        "square5-24" => bench::<5>(Square, &s, &pin),
        "three10-22" => bench::<10>(Three, &s, &pin),
        "split10-22" => bench::<10>(Split, &s, &pin),
        "plain16-22" => bench::<16>(Plain, &s, &pin),
        _ => Err("mode".into()),
    }
}
