//! Internal algebra driver. Only the Python verifier builds the product
//! equations from the pinned model and the public request. Never consume
//! a prover-supplied matrix equation as an inference statement.
include!("shared.inc");
use akita_pcs::custom_source::SignedBlockPoly;
use rayon::prelude::*;
use std::io::{self, Read, Write};
use std::time::Instant;
const VARS: usize = 18;
const COL: usize = 512;
const CELLS: usize = 1 << VARS;
const ROWS: usize = 64;
const MATRICES: usize = 121;
const HEAD: usize = MATRICES - 1;
const DIGITS: usize = 2;
type Weights = Signed<13>;
type Gaps = Signed<3>;
const TAG: &[u8] = b"atlas/research/flashprove/roomy/made-up-blocks/greedy/64/v1";
const PIN: &str = "97fcd50653f8529ca2954349aac062485db411de4a15ece528475606f8f0d8d0";

fn read(r: &mut impl Read, size: usize) -> Result<Vec<u8>> {
    let mut v = vec![0; size];
    r.read_exact(&mut v)?;
    Ok(v)
}
fn words(v: &[u8]) -> impl Iterator<Item = i64> + '_ {
    v.as_chunks::<8>().0.iter().map(|a| i64::from_le_bytes(*a))
}
fn send(w: &mut impl Write, v: &[u8]) -> Result<()> {
    w.write_all(&(v.len() as u64).to_le_bytes())?;
    w.write_all(v)?;
    Ok(())
}
fn receive(r: &mut impl Read) -> Result<Vec<u8>> {
    let n = u64::from_le_bytes(read(r, 8)?.try_into().unwrap());
    if n > 2 << 20 {
        return Err("oversized packet".into());
    }
    read(r, n as usize)
}
struct Head {
    start: usize,
    winners: Vec<usize>,
    values: Vec<i64>,
}
const LIMIT: i64 = 512 * 2047 * 4095;
impl Head {
    fn read(r: &mut impl Read) -> Result<Self> {
        let start = read(r, 1)?[0] as usize;
        let winners = read(r, ROWS * 2)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|x| u16::from_le_bytes(*x) as usize)
            .collect::<Vec<_>>();
        let values = words(&read(r, ROWS * 8)?).collect::<Vec<_>>();
        if start >= ROWS
            || winners.iter().any(|&i| i >= COL)
            || values.iter().any(|&x| x.unsigned_abs() > LIMIT as u64)
        {
            return Err("head dimensions or value".into());
        }
        Ok(Self {
            start,
            winners,
            values,
        })
    }
    fn digits(&self, r: &mut impl Read) -> Result<[Vec<i8>; DIGITS]> {
        let mut d = [vec![0i8; CELLS], vec![0i8; CELLS]];
        let z = read(r, ROWS * COL * 8)?;
        for (p, v) in words(&z).enumerate().skip(self.start * COL) {
            let (t, i) = (p / COL, p % COL);
            let win = self.winners[t];
            if v.unsigned_abs() > LIMIT as u64 || (i == win && v != self.values[t]) {
                return Err("head logit".into());
            }
            let gap = self.values[t] - v - i64::from(i < win);
            if !(0..(1i64 << 33)).contains(&gap) {
                return Err("wrong greedy choice".into());
            }
            for j in 0..11 {
                d[j / 8][(j % 8) * ROWS * COL + p] = ((gap >> (3 * j)) & 7) as i8 - 4;
            }
        }
        Ok(d)
    }
}

// Each binary64 dot has 512 products of signed 13-bit weights by
// unsigned 32-bit limbs. Even the absolute sum is below 2^53.
fn projected(r: &mut impl Read, w: &mut impl Write, a: &[E]) -> Result<Vec<Vec<E>>> {
    for el in a {
        for c in el.coeffs {
            w.write_all(&c.to_canonical_u64().to_le_bytes())?;
        }
    }
    w.flush()?;
    let pieces = read(r, MATRICES * COL * 4 * 8)?;
    let combine = |lo: i64, hi: i64| {
        F::from_u64(((lo as i128 + ((hi as i128) << 32)).rem_euclid((1i128 << 64) - 59)) as u64)
    };
    let mut result = vec![];
    for block in pieces.chunks_exact(COL * 4 * 8) {
        let lane = words(block).collect::<Vec<_>>();
        if lane.iter().any(|v| v.unsigned_abs() >= 1 << 53) {
            return Err("inexact projection".into());
        }
        result.push(
            lane.as_chunks::<4>()
                .0
                .iter()
                .map(|x| E::new(combine(x[0], x[1]), combine(x[2], x[3])))
                .collect(),
        );
    }
    Ok(result)
}

struct Terms {
    goal: E,
    x: Vec<Vec<E>>,
    head: Vec<E>,
}
// r is a private pipe from the local integer model, never a wire format.
fn terms(r: &mut impl Read, h: &Head, a: &[E], b: &[E], tags: &[E]) -> Result<Terms> {
    let mut x = vec![vec![E::zero(); COL]; MATRICES];
    let mut goal = E::zero();
    for (m, v) in x.iter_mut().enumerate() {
        let header = read(r, 4)?;
        let id = header[0] as usize;
        let n = header[1] as usize;
        let width = u16::from_le_bytes([header[2], header[3]]) as usize;
        if n > ROWS || width > COL || id >= MATRICES || (id == HEAD) != (m == HEAD) || (m == HEAD && width != 0)
        {
            return Err("invalid tile".into());
        }
        let rows = read(r, n)?;
        if rows.iter().any(|&i| i as usize >= ROWS) {
            return Err("invalid position".into());
        }
        let xb = read(r, n * COL * 8)?;
        let yb = read(r, n * width * 8)?;
        let mut part = E::zero();
        for (l, &row) in rows.iter().enumerate() {
            let weight = b[row as usize];
            for (out, v) in v.iter_mut().zip(words(&xb[8 * l * COL..8 * (l + 1) * COL])) {
                *out += weight * ext(scalar(v));
            }
            if width > 0 {
                let mut row_sum = E::zero();
                for (&at, y) in a.iter().zip(words(&yb[8 * l * width..8 * (l + 1) * width])) {
                    row_sum += at * ext(scalar(y));
                }
                part += row_sum * weight;
            }
        }
        for el in v {
            *el *= tags[id]
        }
        goal += tags[id] * part;
    }
    let mut head = vec![E::zero(); ROWS * COL];
    for t in h.start..ROWS {
        let win = h.winners[t];
        let z = tags[HEAD] * b[t];
        goal += z * (ext(scalar(h.values[t])) - a[..win].iter().copied().fold(E::zero(), |v, w| v + w));
        for i in 0..COL {
            if i != win {
                head[t * COL + i] = z * a[i];
            }
        }
    }
    Ok(Terms { goal, x, head })
}

fn plane(j: usize) -> E {
    if j < 11 {
        ext(scalar(1i64 << (3 * j)))
    } else {
        E::zero()
    }
}

struct GapTable {
    digits: Vec<E>,
    numeric: Vec<E>,
    ranges: Vec<E>,
}
impl GapTable {
    fn new(k: usize, d: &[i8], linear: &[E], tau: &[E], beta: E) -> Self {
        let digits = d.iter().map(|&v| ext(scalar(v as i64))).collect();
        let mut numeric = Vec::with_capacity(CELLS);
        for j in 0..8 {
            let key = plane(k * 8 + j);
            numeric.extend(linear.iter().map(|&u| u * key));
        }
        let mut ranges = sc::equality(tau);
        for z in &mut ranges {
            *z *= beta;
        }
        Self {
            digits,
            numeric,
            ranges,
        }
    }
    fn message(&self) -> [E; 9] {
        let four = ext(scalar(4));
        (0..self.digits.len() / 2)
            .into_par_iter()
            .fold(
                || [E::zero(); 9],
                |mut msg, i| {
                    let (mut d, mut n, mut eq) = (self.digits[2 * i], self.numeric[2 * i], self.ranges[2 * i]);
                    let (dd, dn, de) = (
                        self.digits[2 * i + 1] - d,
                        self.numeric[2 * i + 1] - n,
                        self.ranges[2 * i + 1] - eq,
                    );
                    for (j, z) in msg.iter_mut().enumerate() {
                        if j == 1 {
                            d += dd;
                            n += dn;
                            eq += de;
                        }
                        *z += (d + four) * n + eq * range_test(d);
                        d += dd;
                        n += dn;
                        eq += de;
                    }
                    msg
                },
            )
            .reduce(|| [E::zero(); 9], |a, b| std::array::from_fn(|i| a[i] + b[i]))
    }
    fn advance(&mut self, p: E) {
        fold(&mut self.digits, p);
        fold(&mut self.numeric, p);
        fold(&mut self.ranges, p);
    }
}

struct Ends {
    wp: Vec<E>,
    wv: Vec<E>,
    dp: Vec<E>,
    dv: Vec<E>,
}
fn reduce(
    ch: &mut impl ProofChannel,
    hash: &[u8],
    h: &Head,
    r: &mut impl Read,
    w: &mut impl Write,
    d: Option<&[Vec<i8>; DIGITS]>,
) -> Result<Ends> {
    public_bytes(ch, site(0, 0), hash)?;
    let coins = ext_challenges::<E, _>(ch, site(0, 1), 9 + 6 + VARS + MATRICES + DIGITS)?;
    let (point, rest) = coins.split_at(9);
    let (time, rest) = rest.split_at(6);
    let (tau, tags) = rest.split_at(VARS);
    let a = sc::equality(point);
    let b = sc::equality(time);
    let mut projected = if d.is_some() { projected(r, w, &a)? } else { vec![] };
    let Terms {
        mut goal,
        mut x,
        head,
    } = terms(r, h, &a, &b, tags)?;
    let mut tables = vec![];
    if let Some(d) = d {
        for (k, v) in d.iter().enumerate() {
            tables.push(GapTable::new(k, v, &head, tau, tags[MATRICES + k]));
        }
    }
    let mut dp = vec![];
    let mut wv = vec![E::zero(); MATRICES];
    for round in 0..VARS {
        let mut samples = [E::zero(); 9];
        if d.is_some() {
            for table in &tables {
                for (z, s) in samples.iter_mut().zip(table.message()) {
                    *z += s
                }
            }
            if round < 9 {
                let (mut lo, mut hi, mut slope) = (E::zero(), E::zero(), E::zero());
                for (u, v) in projected.iter().zip(&x) {
                    for i in 0..u.len() / 2 {
                        let j = 2 * i;
                        lo += u[j] * v[j];
                        hi += u[j + 1] * v[j + 1];
                        slope += (u[j + 1] - u[j]) * (v[j + 1] - v[j]);
                    }
                }
                for (i, z) in samples.iter_mut().enumerate() {
                    let p = ext(scalar(if i == 0 { 0 } else { i as i64 + 1 }));
                    *z += lo + p * (hi - lo + (p - E::one()) * slope);
                }
            }
        }
        let p = high_round(ch, round, &mut samples, &mut goal)?;
        dp.push(p);
        for t in &mut tables {
            t.advance(p);
        }
        if round < 9 {
            for v in &mut projected {
                fold(v, p);
            }
            for u in &mut x {
                fold(u, p);
            }
            if round == 8 {
                for (z, v) in wv.iter_mut().zip(&projected) {
                    *z = v[0];
                }
                exchange_extension_group::<F, E, _>(ch, site(2, 0), &mut wv)?;
                for (v, u) in wv.iter().zip(&x) {
                    goal -= *v * u[0];
                }
            }
        }
    }
    let mut dv = vec![E::zero(); DIGITS];
    for (z, t) in dv.iter_mut().zip(&tables) {
        *z = t.digits[0];
    }
    exchange_extension_group::<F, E, _>(ch, site(2, 1), &mut dv)?;
    let linear = dot(&head, &sc::equality(&dp[..15]));
    let e = sc::equality(&dp[15..]);
    for (k, &digit) in dv.iter().enumerate() {
        let p: Vec<_> = (0..8).map(|j| plane(8 * k + j)).collect();
        goal -= linear * dot(&e, &p) * (digit + ext(scalar(4)))
            + tags[MATRICES + k] * sc::product_point(tau, &dp) * range_test(digit);
    }
    if goal != E::zero() {
        return Err("terminal equation".into());
    }
    let mut wp = dp[..9].to_vec();
    wp.extend_from_slice(point);
    Ok(Ends { wp, wv, dp, dv })
}

fn anchor(cat: &[u8], reg: &[u8]) -> String {
    let v = digest(&[TAG, cat, reg]);
    v.iter().map(|b| format!("{b:02x}")).collect()
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let action = args.get(1).ok_or("missing action")?.as_str();
    if action == "plan" {
        let p = catalog::<Weights>(vec![], "matrix.akita", VARS)?;
        let prev = PrecommittedProducer::try_new(p, Weights::committed_source_contract()?)?;
        catalog::<Gaps>(vec![prev], "joint.akita", VARS)?;
        return Ok(());
    }
    let cat = fs::read("joint.akita")?;
    let reg = if action == "register" {
        vec![]
    } else {
        fs::read("registered")?
    };
    if action != "register" && anchor(&cat, &reg) != PIN {
        return Err("wrong fixed model".into());
    }
    let scheme =
        AkitaCommitmentScheme::<Gaps>::new(TrustedScheduleCatalog::<Gaps>::from_artifact_bytes(&cat, CHUNKS)?);
    let row = scheme.schedules().rows().next().ok_or("empty catalog")?;
    let mp = &row.profiles().precommitteds[0];
    let dp = &row.profiles().final_group;
    let setup = scheme.setup_prover(VARS, MATRICES + DIGITS)?;
    let mut r = io::stdin().lock();
    let mut w = io::stdout().lock();
    if action == "check" {
        let req = read(&mut r, 32)?;
        let h = Head::read(&mut r)?;
        let bits = receive(&mut r)?;
        let red = receive(&mut r)?;
        let proof = receive(&mut r)?;
        let wg = parse(*mp, &reg)?;
        let dg = parse(*dp, &bits)?;
        let bind = digest(&[TAG, PIN.as_bytes(), &req, &bits]);
        let mut ch = new_verifier_channel(TAG, &red);
        let e = reduce(&mut ch, &bind, &h, &mut r, &mut w, None)?;
        ch.check_eof()?;
        if r.read(&mut [0])? != 0 {
            return Err("trailing local input".into());
        }
        let claims = vec![
            PolynomialGroupClaims::new(e.wp, e.wv, &wg)?,
            PolynomialGroupClaims::new(e.dp, e.dv, &dg)?,
        ];
        let st = GroupBatchStatement::new(row.selection(), OpeningClaims::from_groups(claims)?)?;
        let verifier = scheme.verifier(scheme.setup_verifier(&setup)?)?;
        verifier.batched_verify(
            &proof,
            &digest(&[TAG, &bind, &red]),
            st,
            BasisMode::Lagrange,
            SetupPolicy::Check(None),
        )?;
        w.write_all(b"equations")?;
        w.flush()?;
        return Ok(());
    }
    if !matches!(action, "register" | "prove") {
        return Err("action".into());
    }
    let wc = TrustedScheduleCatalog::<Weights>::from_artifact_bytes(&fs::read("matrix.akita")?, CHUNKS)?;
    let backend = CpuBackend::<F, E>::new(setup.expanded.clone())?;
    let start = Instant::now();
    let mut input = fs::File::open("matrix.i16")?;
    let mut polys = Vec::new();
    for _ in 0..MATRICES {
        let v = read(&mut input, CELLS * 2)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|x| i16::from_le_bytes(*x))
            .collect::<Vec<_>>();
        if v.iter().any(|x| x.unsigned_abs() > 4095) {
            return Err("registration range".into());
        }
        polys.push(SignedBlockPoly::i16(v, VARS)?);
    }
    if input.read(&mut [0])? != 0 {
        return Err("trailing weights".into());
    }
    let weights = backend.commit(&wc, &backend.import_source(polys)?, GroupContext::explicit(mp))?;
    let got = coeff(&weights.committed_group);
    eprintln!("registered_ns {}", start.elapsed().as_nanos());
    if action == "register" {
        fs::write("registered", &got)?;
        println!("{}", anchor(&cat, &got));
        return Ok(());
    }
    if reg != got {
        return Err("prover model mismatch".into());
    }
    let jobs: usize = args.get(2).ok_or("job count")?.parse()?;
    w.write_all(b"ready")?;
    w.flush()?;
    for _ in 0..jobs {
        let req = read(&mut r, 32)?;
        let start = Instant::now();
        let h = Head::read(&mut r)?;
        let d = h.digits(&mut r)?;
        let source = d
            .iter()
            .cloned()
            .map(|v| SignedBlockPoly::i8(v, VARS))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let group = backend.commit(
            scheme.schedules(),
            &backend.import_source(source)?,
            GroupContext::explicit(dp),
        )?;
        let bits = coeff(&group.committed_group);
        let bind = digest(&[TAG, PIN.as_bytes(), &req, &bits]);
        let mut ch = new_prover_channel(TAG);
        let commit = start.elapsed();
        let e = reduce(&mut ch, &bind, &h, &mut r, &mut w, Some(&d))?;
        let red = ch.narg_string().to_vec();
        let sum = start.elapsed();
        let claims = vec![
            PolynomialGroupClaims::new(e.wp, e.wv, weights.committed_group.clone())?,
            PolynomialGroupClaims::new(e.dp, e.dv, group.committed_group)?,
        ];
        let open = SelectedProverOpeningData::from_committed_claims::<Gaps>(
            OpeningClaims::from_groups(claims)?,
            vec![weights.private_handle.clone(), group.private_handle],
            scheme.schedules(),
        )?;
        let proof = scheme.batched_prove(
            &setup,
            open,
            &backend,
            &digest(&[TAG, &bind, &red]),
            BasisMode::Lagrange,
        )?;
        let complete = start.elapsed();
        eprintln!(
            "ns {} {} {}",
            commit.as_nanos(),
            (sum - commit).as_nanos(),
            (complete - sum).as_nanos()
        );
        for v in [&bits[..], &red[..], &proof[..]] {
            send(&mut w, v)?;
        }
        w.flush()?;
    }
    Ok(())
}
