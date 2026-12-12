use akita_config::{policy_of, proof_optimized::fp64, CommitmentConfig};
use akita_cpu_backend::{CpuBackend, DensePoly, GroupContext};
use akita_params::{
    lagrange_weights, BasisMode, ChunkedWitnessCfg, CommittedGroupBatchProfile,
    GroupCommitPhaseParams, PolynomialGroupLayout, ScheduleLookupKey,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_prover::SelectedProverOpeningData;
use akita_schedules::ValidatedScheduleCatalog;
use akita_serialization::{AkitaSerialize, Compress};
use akita_types::{GroupBatchStatement, OpeningClaims, PolynomialGroupClaims};
use akita_verifier::SetupPolicy;
use jolt_field::{One, Ring, Zero};
use sha3::{Digest, Sha3_256};
type F = fp64::Field;
type E = fp64::ExtensionField;
type Cfg = fp64::Dense;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn e(x: usize) -> E {
    E::from_u64(x as u64)
}
fn lift(f: F) -> E {
    E::new(f, F::zero())
}
fn absorb(h: &mut Sha3_256, x: E) {
    h.update(x.c0().to_canonical_u64().to_le_bytes());
    h.update(x.c1().to_canonical_u64().to_le_bytes());
}
fn challenge(h: &Sha3_256) -> E {
    let bytes = h.clone().finalize();
    let reduce = |part: &[u8]| {
        part.iter().fold(F::zero(), |v, &b| {
            v * F::from_u64(256) + F::from_u64(b as u64)
        })
    };
    E::new(reduce(&bytes[..16]), reduce(&bytes[16..]))
}
fn draw(h: &mut Sha3_256) -> E {
    let z = challenge(h);
    absorb(h, z);
    z
}
fn enc(out: &mut Vec<u8>, x: E) {
    for f in [x.c0(), x.c1()] {
        out.extend(f.to_canonical_u64().to_le_bytes())
    }
}
fn dot(a: &[E], b: &[E]) -> E {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(e(0), |s, (&x, &y)| s + x * y)
}
fn contract(v: &mut Vec<E>, z: E) {
    for i in 0..v.len() / 2 {
        v[i] = v[2 * i] + z * (v[2 * i + 1] - v[2 * i])
    }
    v.truncate(v.len() / 2)
}
// Local, non-hiding first-layer Q/K statement for FlashProve's 64-token fixture.
use akita_serialization::AkitaDeserialize;
use akita_types::CommittedGroup;
use jolt_field::Field;
use std::{fs, path::Path};
type V = Vec<E>;
const N: usize = 16;
const S: usize = 1 << N;
const COUNTS: [usize; 4] = [1, 6, 1, 71]; // normalized X, per-head W, clamped Y, bits
fn signed(x: i64) -> F {
    let a = F::from_u64(x.unsigned_abs());
    if x < 0 {
        -a
    } else {
        a
    }
}
fn longs(b: &[u8]) -> Vec<i64> {
    b.chunks_exact(8)
        .map(|s| i64::from_le_bytes(s.try_into().unwrap()))
        .collect()
}

fn plan(dir: &Path) -> Result<()> {
    let chunks = ChunkedWitnessCfg::default_non_chunked();
    let policy = policy_of::<Cfg>(chunks);
    let mut rows = vec![];
    for count in [1, 6, 71] {
        let key = ScheduleLookupKey::single(PolynomialGroupLayout::new(N, count));
        let plan = akita_planner::find_schedule(
            &key,
            Cfg::committed_source_contract()?,
            &[],
            &policy,
            Cfg::ring_challenge_config,
        )?;
        let profile =
            GroupCommitPhaseParams::try_from_params(key.final_group, &plan.schedule.root.params)?;
        rows.push((
            CommittedGroupBatchProfile {
                final_group: profile,
                precommitteds: vec![],
            },
            plan.schedule,
        ));
        println!("planned={count}");
    }
    let cat = ValidatedScheduleCatalog::try_new(
        Cfg::schedule_family_name(),
        rows,
        &policy,
        Cfg::ring_challenge_config,
    )?;
    fs::write(dir.join("catalog"), cat.to_artifact_bytes()?)?;
    Ok(())
}

// Each cell is indexed as (head, pair, parity, token) from high bits to low.
struct Witness {
    groups: Vec<Vec<Vec<F>>>,
    raw: Vec<i64>,
}
fn witness(dir: &Path, fault: &str) -> Result<Witness> {
    let a = longs(&fs::read(dir.join("private"))?);
    let (x, a) = a.split_at(64 * 512);
    let (w, a) = a.split_at(768 * 512);
    let (raw, a) = a.split_at(64 * 768);
    let (rot, a) = a.split_at(64 * 768);
    let (wide, out) = a.split_at(64 * 768);
    assert_eq!(out.len(), 64 * 768);
    let mut groups: Vec<_> = COUNTS
        .iter()
        .map(|&n| vec![vec![F::zero(); S]; n])
        .collect();
    for t in 0..64 {
        for k in 0..512 {
            groups[0][0][64 * k + t] = signed(x[512 * t + k]);
        }
    }
    for h in 0..6 {
        for j in 0..128 {
            for k in 0..512 {
                groups[1][h][128 * k + j] = signed(w[(128 * h + j) * 512 + k]);
            }
        }
    }
    for i in 0..S {
        let j = (i % 64) * 768 + i / 64;
        let (q, y, r) = if i < 64 * 768 {
            (wide[j], out[j], rot[j] + (1 << 28) - (wide[j] << 29))
        } else {
            (0, 0, 1 << 28)
        };
        groups[2][0][i] = signed(y);
        let d = q.abs() - y.abs();
        let cap = if q < 0 { 30721 } else { 30592 };
        let mut pos = 0;
        for (value, bits) in [
            (r, 29),
            ((q < 0) as i64, 1),
            (y.abs(), 11),
            (d, 15),
            (cap - d, 15),
        ] {
            assert!(value >= 0 && value < 1 << bits);
            for b in 0..bits {
                groups[3][pos][i] = signed((value >> b) & 1);
                pos += 1;
            }
        }
    }
    match fault {
        "round" => groups[3][0][0] = F::one() - groups[3][0][0],
        "clamp" => groups[2][0][0] += F::one(),
        "weight" => groups[1][0][0] += F::one(),
        "bit" => groups[3][0][0] = signed(2),
        "none" => (),
        _ => return Err("unknown fault".into()),
    }
    Ok(Witness {
        groups,
        raw: raw.to_vec(),
    })
}

fn point(h: &mut Sha3_256, n: usize) -> V {
    (0..n).map(|_| draw(h)).collect()
}
fn eq(z: &[E]) -> V {
    lagrange_weights(z).unwrap()
}
fn equal(a: E, b: E) -> Result<()> {
    if a != b {
        Err("failed algebraic identity".into())
    } else {
        Ok(())
    }
}

// Reconstruct the rounded preimage P = 2^29 q + r - 2^28.
// On Boolean rows m=|Y|, d=|q|-m. Sign selects the exact two-limb bound.
fn relation(v: &[E], a: &[E]) -> E {
    let (y, b) = (v[0], &v[1..]);
    let num = |i: usize, n: usize| b[i..i + n].iter().rev().fold(e(0), |s, &v| s + s + v);
    let (r, s, m, d, c) = (num(0, 29), b[29], num(30, 11), num(41, 15), num(56, 15));
    let sign = e(1) - e(2) * s;
    let mut sum = (y + sign * d) * e(1 << 29) + r - e(1 << 28);
    sum +=
        a[0] * (y - sign * m) + a[1] * (d + c - e(30592) - e(129) * s) + a[2] * d * (m - e(2047));
    for (&u, &z) in b.iter().zip(&a[3..]) {
        sum += z * u * (u - e(1));
    }
    sum
}
fn interp(v: &[E], z: E) -> E {
    // Values at 0, 1, 2 and 3, with the last omitted for degree two.
    let d = v[2] - e(2) * v[1] + v[0];
    let mut y = v[0] + z * (v[1] - v[0]) + z * (z - e(1)) * d * e(2).inverse().unwrap();
    if v.len() == 4 {
        y += z
            * (z - e(1))
            * (z - e(2))
            * (v[3] - e(3) * v[2] + e(3) * v[1] - v[0])
            * e(6).inverse().unwrap()
    }
    y
}

// Transcript scalars are canonical fp64 Ext2 words. The verifier supplies no witness.
struct Tape {
    h: Sha3_256,
    bytes: Vec<u8>,
    cursor: usize,
    prove: bool,
}
impl Tape {
    fn send(&mut self, x: E) -> Result<E> {
        let v = if self.prove {
            enc(&mut self.bytes, x);
            x
        } else {
            let b = self
                .bytes
                .get(self.cursor..self.cursor + 16)
                .ok_or("short scalar")?;
            let word = |s: &[u8]| -> Result<F> {
                let n = u64::from_le_bytes(s.try_into()?);
                let x = F::from_u64(n);
                if x.to_canonical_u64() != n {
                    return Err("noncanonical".into());
                }
                Ok(x)
            };
            self.cursor += 16;
            E::new(word(&b[..8])?, word(&b[8..])?)
        };
        absorb(&mut self.h, v);
        Ok(v)
    }
    fn round(&mut self, sum: &mut E, v: &mut [E]) -> Result<E> {
        for x in v.iter_mut() {
            *x = self.send(*x)?
        }
        if !self.prove {
            equal(*sum, v[0] + v[1])?;
        }
        let z = draw(&mut self.h);
        *sum = interp(v, z);
        Ok(z)
    }
}

fn reduce(t: &mut Tape, rope: &[i64], w: Option<&Witness>) -> Result<[(V, V); 4]> {
    let z = point(&mut t.h, 16);
    let heads = eq(&z[13..]);
    let tz = eq(&z[..6]);
    let jz = eq(&z[6..13]);
    // Pull the public rotation back to the coefficients of the two raw channels.
    let mut coeff = vec![e(0); 8192];
    for pair in 0..64 {
        for i in 0..64 {
            let idx = i * 64 + pair;
            let (c, s) = (lift(signed(rope[idx])), lift(signed(rope[idx + 4096])));
            let (l, r) = (jz[2 * pair], jz[2 * pair + 1]);
            coeff[128 * pair + i] = tz[i] * (l * c + r * s);
            coeff[128 * pair + 64 + i] = tz[i] * (r * c - l * s);
        }
    }
    let mut raw = vec![];
    if let Some(w) = w {
        raw = vec![e(0); 8192];
        for h in 0..6 {
            for j in 0..128 {
                for i in 0..64 {
                    raw[64 * j + i] += heads[h] * lift(signed(w.raw[i * 768 + h * 128 + j]));
                }
            }
        }
    }
    let p = t.send(if t.prove { dot(&raw, &coeff) } else { e(0) })?;
    let alpha = point(&mut t.h, 74);
    let mut data: Vec<V> = vec![];
    if let Some(w) = w {
        data = w.groups[2..]
            .iter()
            .flatten()
            .map(|v| v.iter().copied().map(lift).collect())
            .collect();
    }
    let mut selector = if t.prove { eq(&z) } else { vec![] };
    let mut sum = p;
    let mut o = vec![];
    for _ in 0..N {
        let mut v = [e(0); 4];
        if t.prove {
            let mut row = [e(0); 72];
            for i in (0..selector.len()).step_by(2) {
                for (u, acc) in v.iter_mut().enumerate() {
                    for (x, f) in row.iter_mut().zip(&data) {
                        *x = f[i] + e(u) * (f[i + 1] - f[i]);
                    }
                    *acc += (selector[i] + e(u) * (selector[i + 1] - selector[i]))
                        * relation(&row, &alpha);
                }
            }
        }
        let r = t.round(&mut sum, &mut v)?;
        o.push(r);
        if t.prove {
            contract(&mut selector, r);
            for f in &mut data {
                contract(f, r);
            }
        }
    }
    let mut terminal = vec![];
    for j in 0..72 {
        terminal.push(t.send(if t.prove { data[j][0] } else { e(0) })?)
    }
    let mask = z
        .iter()
        .zip(&o)
        .fold(e(1), |s, (&a, &b)| s * ((e(1) - a) * (e(1) - b) + a * b));
    if !t.prove {
        equal(sum, mask * relation(&terminal, &alpha))?;
    }

    // Sum over token and channel first. Both factors are multilinear tables.
    sum = p;
    let mut r = vec![];
    for _ in 0..13 {
        let mut v = [e(0); 3];
        for (x, y) in raw.chunks_exact(2).zip(coeff.chunks_exact(2)) {
            for (j, a) in v.iter_mut().enumerate() {
                *a += (x[0] + e(j) * (x[1] - x[0])) * (y[0] + e(j) * (y[1] - y[0]));
            }
        }
        let u = t.round(&mut sum, &mut v)?;
        if t.prove {
            contract(&mut raw, u)
        }
        contract(&mut coeff, u);
        r.push(u);
    }
    // Substitute XW at the reduced point, so no raw projection is opened.
    let mut x = vec![];
    let mut weight = vec![];
    if let Some(w) = w {
        let (a, b) = (eq(&r[..6]), eq(&r[6..]));
        for k in 0..512 {
            x.push((0..64).fold(e(0), |s, i| s + a[i] * lift(w.groups[0][0][k * 64 + i])));
            let mut wk = e(0);
            for h in 0..6 {
                for j in 0..128 {
                    wk += heads[h] * b[j] * lift(w.groups[1][h][128 * k + j]);
                }
            }
            weight.push(wk);
        }
    }
    let mut kpoint = vec![];
    for _ in 0..9 {
        let mut v = [e(0); 3];
        for (a, b) in x.chunks_exact(2).zip(weight.chunks_exact(2)) {
            for (j, y) in v.iter_mut().enumerate() {
                *y += coeff[0] * (a[0] + e(j) * (a[1] - a[0])) * (b[0] + e(j) * (b[1] - b[0]));
            }
        }
        let u = t.round(&mut sum, &mut v)?;
        if t.prove {
            contract(&mut x, u);
            contract(&mut weight, u);
        }
        kpoint.push(u);
    }
    let xp = [&r[..6], &kpoint[..], &[e(0)]].concat();
    let wp = [&r[6..], &kpoint[..]].concat();
    let xv = t.send(if t.prove { x[0] } else { e(0) })?;
    let mut wv = vec![];
    let ew = if t.prove { eq(&wp) } else { vec![] };
    for h in 0..6 {
        let q = if let Some(w) = w {
            ew.iter()
                .zip(&w.groups[1][h])
                .fold(e(0), |s, (&a, &v)| s + a * lift(v))
        } else {
            e(0)
        };
        wv.push(t.send(q)?);
    }
    if !t.prove {
        equal(sum, coeff[0] * xv * dot(&heads[..6], &wv))?;
    }
    Ok([
        (xp, vec![xv]),
        (wp, wv),
        (o.clone(), vec![terminal[0]]),
        (o, terminal[1..].to_vec()),
    ])
}
fn put(out: &mut Vec<u8>, b: &[u8]) {
    out.extend((b.len() as u32).to_le_bytes());
    out.extend(b)
}
fn get<'a>(b: &mut &'a [u8]) -> Result<&'a [u8]> {
    let n = u32::from_le_bytes(b.get(..4).ok_or("missing length")?.try_into()?) as usize;
    let data = b.get(4..4 + n).ok_or("truncated")?;
    *b = &b[4 + n..];
    Ok(data)
}
// Preserve all existing statement profiles when adapting the final bit group.
fn batch_plan(dir: &Path, scheme: &AkitaCommitmentScheme<Cfg>) -> Result<()> {
    use akita_planner::emit::{GroupedGenerationRequest, PrecommittedProducer};
    let catalog = scheme.schedules();
    let policy = policy_of::<Cfg>(ChunkedWitnessCfg::default_non_chunked());
    let contract = Cfg::committed_source_contract()?;
    let layout = |n| PolynomialGroupLayout::new(N, n);
    let mut producers = vec![];
    for &n in &COUNTS[..3] {
        let row = catalog.resolve_key(&ScheduleLookupKey::single(layout(n)))?;
        producers.push(PrecommittedProducer::try_new(
            row.profiles().final_group,
            contract,
        )?);
    }
    let base = catalog.resolve_key(&ScheduleLookupKey::single(layout(71)))?;
    let request = GroupedGenerationRequest::new(layout(71), producers);
    let mut adapted = policy.clone();
    adapted.opening_basis_range.0 = adapted
        .opening_basis_range
        .0
        .max(base.profiles().final_group.outer.digits.log_basis);
    let schedule = akita_planner::find_adapted_schedule(
        base,
        &request,
        contract,
        &adapted,
        Cfg::ring_challenge_config,
    )?
    .schedule;
    let final_group = GroupCommitPhaseParams::try_from_params(layout(71), &schedule.root.params)?;
    let profiles = CommittedGroupBatchProfile {
        final_group,
        precommitteds: request.key().precommitteds,
    };
    let mut rows: Vec<_> = catalog
        .rows()
        .map(|r| (r.profiles().clone(), r.schedule().clone()))
        .collect();
    rows.push((profiles, schedule));
    let combined = ValidatedScheduleCatalog::try_new(
        Cfg::schedule_family_name(),
        rows,
        &policy,
        Cfg::ring_challenge_config,
    )?;
    fs::write(dir.join("combined"), combined.to_artifact_bytes()?)?;
    println!(
        "same_bit_profile={}",
        final_group == base.profiles().final_group
    );
    Ok(())
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let dir = Path::new(&args[2]);
    let mode = args[1].as_str();
    if mode == "plan" {
        return plan(dir);
    }
    let prove = mode == "prove";
    if !prove && !matches!(mode, "verify" | "setup" | "batch-plan") {
        return Err("expected plan, prove or verify".into());
    }
    let catalog = fs::read(dir.join("catalog"))?;
    let scheme = AkitaCommitmentScheme::<Cfg>::from_schedule_artifact(
        &catalog,
        ChunkedWitnessCfg::default_non_chunked(),
    )?;
    if mode == "batch-plan" {
        return batch_plan(dir, &scheme);
    }
    let grouped = args.iter().any(|s| s == "--batch");
    let max = if scheme.schedules().rows().len() > 3 {
        79
    } else {
        71
    };
    if mode == "setup" {
        let setup = scheme.setup_prover(N, max)?;
        let vk = scheme.setup_verifier(&setup)?;
        println!("vk_bytes={}", vk.serialized_size(Compress::Yes));
        let mut file = std::io::BufWriter::new(fs::File::create(dir.join("vk"))?);
        vk.serialize_with_mode(&mut file, Compress::Yes)?;
        std::io::Write::flush(&mut file)?;
        return Ok(());
    }
    let setup = if prove {
        Some(scheme.setup_prover(N, max)?)
    } else {
        None
    };
    let verifier =
        if prove {
            None
        } else {
            let file = std::io::BufReader::new(fs::File::open(dir.join("vk"))?);
            Some(scheme.verifier(
                akita_types::AkitaVerifierSetup::<F>::deserialize_compressed(file, &())?,
            )?)
        };
    let clock = std::time::Instant::now();
    let batch = if grouped {
        Some(
            scheme
                .schedules()
                .rows()
                .find(|r| r.profiles().precommitteds.len() == 3)
                .ok_or("missing grouped schedule")?,
        )
    } else {
        None
    };
    let rope = fs::read(dir.join("rope"))?;
    if rope.len() != 65536 {
        return Err("wrong rotation table size".into());
    }
    let mut h = Sha3_256::new();
    h.update(b"atlas-qk-v1/fp64-ext2/64/512/6x128/k29");
    h.update(Sha3_256::digest(&catalog));
    h.update(&rope);
    let rope = longs(&rope);
    let fault = args
        .get(3)
        .map(String::as_str)
        .filter(|s| *s != "--batch")
        .unwrap_or("none");
    let w = if prove {
        Some(witness(dir, fault)?)
    } else {
        None
    };
    let mut public = vec![];
    let mut proof = vec![];
    let mut outputs = vec![];
    let backend = if prove {
        Some(CpuBackend::new(setup.as_ref().unwrap().expanded.clone())?)
    } else {
        None
    };
    let mut gs = vec![];
    let mut messages = vec![];
    let mut pcs = vec![];
    if let (Some(w), Some(b)) = (&w, &backend) {
        for (i, group) in w.groups.iter().enumerate() {
            let v = group
                .iter()
                .map(|x| DensePoly::from_field_evals(N, x))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let src = b.import_source(v)?;
            let c = b.commit(
                scheme.schedules(),
                &src,
                match (i, batch) {
                    (3, Some(row)) => GroupContext::explicit(&row.profiles().final_group),
                    _ => GroupContext::scheduler_without_precommitted_groups(),
                },
            )?;
            let mut buf = vec![];
            c.committed_group
                .serialize_with_mode(&mut buf, Compress::Yes)?;
            put(if i < 3 { &mut public } else { &mut proof }, &buf);
            gs.push(c.committed_group.clone());
            outputs.push(c);
        }
    } else {
        public = fs::read(dir.join("statement"))?;
        proof = fs::read(dir.join("proof"))?;
        let mut b = public.as_slice();
        for _ in 0..3 {
            gs.push(decode(get(&mut b)?)?);
        }
        if !b.is_empty() {
            return Err("extra statement".into());
        }
        let mut b = proof.as_slice();
        gs.push(decode(get(&mut b)?)?);
        messages = get(&mut b)?.to_vec();
        for _ in 0..if grouped { 1 } else { 4 } {
            pcs.push(get(&mut b)?.to_vec())
        }
        if !b.is_empty() {
            return Err("extra proof".into());
        }
    }
    for g in &gs {
        let mut b = vec![];
        g.serialize_with_mode(&mut b, Compress::Yes)?;
        h.update((b.len() as u64).to_le_bytes());
        h.update(b);
    }
    let mut tape = Tape {
        h,
        bytes: messages,
        cursor: 0,
        prove,
    };
    let terms = reduce(&mut tape, &rope, w.as_ref())?;
    if prove {
        put(&mut proof, &tape.bytes)
    } else if tape.cursor != tape.bytes.len() {
        return Err("extra scalar".into());
    }
    let mut sizes = vec![];
    let width = if grouped { 4 } else { 1 };
    for (i, ts) in terms.chunks(width).enumerate() {
        let range = i * width..(i + 1) * width;
        let selection = if let Some(row) = batch {
            row.selection()
        } else {
            let key = ScheduleLookupKey::single(PolynomialGroupLayout::new(N, COUNTS[i]));
            scheme.schedules().resolve_key(&key)?.selection()
        };
        let mut hash = tape.h.clone();
        hash.update([width as u8, i as u8]);
        let session = hash.finalize().to_vec();
        if let Some(b) = &backend {
            let claims = OpeningClaims::from_groups(
                ts.iter()
                    .zip(&gs[range.clone()])
                    .map(|((z, v), g)| PolynomialGroupClaims::new(z.clone(), v.clone(), g.clone()))
                    .collect::<std::result::Result<Vec<_>, _>>()?,
            )?;
            let handles = outputs[range]
                .iter()
                .map(|o| o.private_handle.clone())
                .collect();
            let opening = SelectedProverOpeningData::from_committed_claims::<Cfg>(
                claims,
                handles,
                scheme.schedules(),
            )?;
            let bytes = scheme.batched_prove(
                setup.as_ref().unwrap(),
                opening,
                b,
                &session,
                BasisMode::Lagrange,
            )?;
            sizes.push(bytes.len());
            put(&mut proof, &bytes);
        } else {
            let claims = OpeningClaims::from_groups(
                ts.iter()
                    .zip(&gs[range])
                    .map(|((z, v), g)| PolynomialGroupClaims::new(z.clone(), v.clone(), g))
                    .collect::<std::result::Result<Vec<_>, _>>()?,
            )?;
            verifier.as_ref().unwrap().batched_verify(
                &pcs[i],
                &session,
                GroupBatchStatement::new(selection, claims)?,
                BasisMode::Lagrange,
                SetupPolicy::Check(None),
            )?;
            sizes.push(pcs[i].len());
        }
    }
    println!(
        "online_ms={:.2} grouped={grouped}",
        clock.elapsed().as_secs_f64() * 1000.
    );
    if prove {
        fs::write(dir.join("statement"), &public)?;
        fs::write(dir.join("proof"), &proof)?;
    }
    println!(
        "mode={mode} fault={fault} statement={} proof={} scalar_bytes={} openings={sizes:?}",
        public.len(),
        proof.len(),
        tape.bytes.len()
    );
    Ok(())
}

fn decode(mut b: &[u8]) -> Result<CommittedGroup<F>> {
    let c = CommittedGroup::<F>::deserialize_compressed(&mut b, &())?;
    if !b.is_empty() {
        return Err("extra commitment".into());
    }
    Ok(c)
}
