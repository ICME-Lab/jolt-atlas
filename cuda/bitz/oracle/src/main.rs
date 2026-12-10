use std::{
    error::Error,
    fs,
    io::{BufReader, Read, Write},
    time::Instant,
};

use common::{BitZParams, Fold, LinearClaim, SecurityLevel, Shape};
use common::fold::{COLUMN_FOLD_BINDING_LEN, column_fold_binding};
use field::{F128, FqDefault, gf128::smallest_generator};
use poly::eq_table;
use prover::BitZProver;
use spongefish::Encoding;
use transcript::{PROTOCOL_LABEL, Proof, build_prover, build_verifier};

// Compile the same parameter derivation and transcript adapter as World.
#[path = "../../reference/upstream/crates/pcs/src/profiles.rs"]
mod profiles;
#[allow(dead_code)]
#[path = "../../reference/upstream/crates/pcs/src/bridge.rs"]
mod bridge;
#[allow(dead_code)]
#[path = "../../reference/upstream/crates/pcs/src/challenger.rs"]
mod challenger;
mod ligerito;

use pcs::ConfigError;

const SESSION: [u8; 9] = *b"gkr-cuda!";
const INSTANCE: [u8; 16] = *b"bitz-cuda-oracle";
const ZERO: F128 = F128::new(0, 0);
const ONE: F128 = F128::new(1, 0);
const TRAILER: [F128; 2] = [F128::new(1, 0), F128::new(2, 0)];

fn mix(value: u64) -> u64 {
    let value = value.wrapping_add(0x9e3779b97f4a7c15);
    let value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    let value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
    value ^ (value >> 31)
}

#[derive(Clone, Copy)]
struct Fixture {
    t: usize,
    s: usize,
    pattern: u32,
}

impl Fixture {
    fn new(t: u32, s: u32, pattern: u32) -> Result<Self, Box<dyn Error>> {
        if !(7..=28).contains(&t)
            || !(7..=28).contains(&s)
            || !(20..=35).contains(&(t + s))
            || pattern > 4
        {
            return Err("invalid World BitZ shape or fixture pattern".into());
        }
        Ok(Self {
            t: t as usize,
            s: s as usize,
            pattern,
        })
    }

    fn word(self, index: usize) -> u32 {
        match self.pattern {
            0 => mix(index as u64) as u32,
            1 => 0,
            2 | 4 => u32::MAX,
            _ => 0x5555_5555,
        }
    }

    fn set_rows(self, column: usize) -> impl Iterator<Item = usize> {
        let words = (1 << self.t) / 32;
        (0..words).flat_map(move |word| {
            let mut bits = self.word(column * words + word);
            std::iter::from_fn(move || {
                if bits == 0 {
                    return None;
                }
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                Some(32 * word + bit)
            })
        })
    }

    fn packed_word(self, i: usize) -> F128 {
        let word = |offset| u64::from(self.word(4 * i + offset));
        F128::new(word(0) | (word(1) << 32), word(2) | (word(3) << 32))
    }

    fn packed(self) -> Vec<F128> {
        (0usize..(1 << (self.t + self.s - 7)))
            .map(|i| self.packed_word(i))
            .collect()
    }

    fn row_weights(self) -> Vec<FqDefault> {
        (0..(1 << self.t))
            .map(|row| {
                let low = u128::from(mix(row));
                let high = if self.pattern == 4 { 1u128 << 99 } else { 0 };
                FqDefault::from(high | low)
            })
            .collect()
    }

    fn prepare_columns(self, path: &str, compact: bool) -> Result<(), Box<dyn Error>> {
        let destination = std::path::Path::new(path);
        let temp = destination.with_extension("partial");
        let mut output = std::io::BufWriter::new(fs::File::create(&temp)?);
        for value in [self.t as u32, self.s as u32, self.pattern] {
            output.write_all(&value.to_le_bytes())?;
        }
        output.write_all(if compact { b"CLS2" } else { b"COL2" })?;
        let mut base = smallest_generator();
        for _ in 0..16 {
            let mut value = ONE;
            for _ in 0..256 {
                output.write_all(&value.to_bytes())?;
                value *= base;
            }
            for _ in 0..8 {
                base = base.square();
            }
        }
        if !compact {
            let shape = Shape::new(self.t, self.s).map_err(|e| format!("{e:?}"))?;
            let zero = FqDefault::from(0u128);
            let claim = LinearClaim::from_shape(&shape, self.row_weights(), vec![zero; 1 << self.s], zero)
                .map_err(|e| format!("{e:?}"))?;
            for exp in claim.row_exponents() {
                output.write_all(&exp.to_le_bytes())?;
            }
        }
        output.write_all(&fixture_domain())?;
        output.flush()?;
        drop(output);
        fs::rename(temp, destination)?;
        Ok(())
    }

    fn fold(self) -> Result<(Fold<u128>, Proof), Box<dyn Error>> {
        let shape = Shape::new(self.t, self.s).map_err(|e| format!("{e:?}"))?;
        let params = BitZParams::<FqDefault>::new(shape, smallest_generator())
            .map_err(|e| format!("{e:?}"))?;
        let prover = BitZProver::new(params, 8);
        let packed = self.packed();
        let table = prover
            .params()
            .table(&packed)
            .map_err(|e| format!("{e:?}"))?;
        let weights = self.row_weights();
        let zero = FqDefault::from(0u128);
        let claim = LinearClaim::from_shape(&shape, weights, vec![zero; 1 << self.s], zero)
            .map_err(|e| format!("{e:?}"))?;
        let mut transcript = build_prover(&SESSION, &INSTANCE);
        let fold = prover
            .send_fold(&claim, &table, &mut transcript, SecurityLevel::Bits100)
            .map_err(|e| format!("{e:?}"))?;
        Ok((fold, transcript.finish()))
    }

    fn prepare(self, path: &str) -> Result<(), Box<dyn Error>> {
        let (fold, transcript) = self.fold()?;
        self.write_fixture(path, &fold, &transcript)
    }

    fn write_fixture(
        self,
        path: &str,
        fold: &Fold<u128>,
        transcript: &Proof,
    ) -> Result<(), Box<dyn Error>> {
        let destination = std::path::Path::new(path);
        let temp = destination.with_extension("partial");
        let mut output = std::io::BufWriter::new(fs::File::create(&temp)?);
        for value in [self.t as u32, self.s as u32, self.pattern] {
            output.write_all(&value.to_le_bytes())?;
        }
        for value in &fold.row_images {
            output.write_all(&value.to_bytes())?;
        }
        output.write_all(&fixture_domain())?;
        output.write_all(&column_binding(self.s, &transcript.hints))?;
        output.flush()?;
        drop(output);
        fs::rename(temp, destination)?;
        Ok(())
    }
}

fn fixture_domain() -> Vec<u8> {
    let id = spongefish::protocol_id(format_args!("{PROTOCOL_LABEL}"));
    let mut bytes = vec![0u8; 168];
    bytes[..id.len()].copy_from_slice(&id);
    bytes.extend_from_slice(&SESSION);
    bytes.extend_from_slice(&INSTANCE);
    bytes
}

fn read_fixture(fixture: Fixture, path: &str) -> Result<(Vec<F128>, Vec<u8>), Box<dyn Error>> {
    let mut input = BufReader::new(fs::File::open(path)?);
    let mut word = [0; 4];
    for expected in [fixture.t as u32, fixture.s as u32, fixture.pattern] {
        input.read_exact(&mut word)?;
        if u32::from_le_bytes(word) != expected {
            return Err("prepared fixture has a different shape or pattern".into());
        }
    }
    let mut images = Vec::with_capacity(1 << fixture.t);
    let mut element = [0; 16];
    for _ in 0..(1 << fixture.t) {
        input.read_exact(&mut element)?;
        images.push(F128::from_bytes(element));
    }
    let domain = fixture_domain();
    let mut header = vec![0; domain.len()];
    input.read_exact(&mut header)?;
    if header != domain {
        return Err("prepared fixture has a different World transcript domain".into());
    }
    let mut prefix = Vec::new();
    input.read_to_end(&mut prefix)?;
    if prefix.len() != COLUMN_FOLD_BINDING_LEN {
        return Err("prepared fixture has an incorrect column binding length".into());
    }
    Ok((images, prefix))
}

fn column_binding(column_log: usize, columns: &[u8]) -> [u8; COLUMN_FOLD_BINDING_LEN] {
    column_fold_binding(1 << column_log, columns.chunks_exact(16))
}

fn verify(bytes: &[u8], column_bytes: Option<&[u8]>) -> Result<(), Box<dyn Error>> {
    let read_u32 = |offset| -> Result<u32, Box<dyn Error>> {
        Ok(u32::from_le_bytes(
            bytes
                .get(offset..offset + 4)
                .ok_or("short header")?
                .try_into()?,
        ))
    };
    let fixture = Fixture::new(read_u32(0)?, read_u32(4)?, read_u32(8)?)?;
    let zero_point = match read_u32(12)? {
        0 => false,
        1 => true,
        _ => return Err("invalid coordinate mode".into()),
    };
    let Fixture { t, s, .. } = fixture;
    let message_end = 16 + 16 * t * (2 * s + t + 1);
    let field_count = 2 + s + (t + s) + (1 << t) + (1 << s);
    if bytes.len() != message_end + 16 * field_count {
        return Err("incorrect GKR export length".into());
    }
    let proof = Proof {
        narg_string: bytes[16..message_end].to_vec(),
        hints: Vec::new(),
    };
    let mut fields = bytes[message_end..]
        .chunks_exact(16)
        .map(|chunk| F128::from_bytes(chunk.try_into().unwrap()));
    let target = fields.next().unwrap();
    let next_challenge = fields.next().unwrap();
    let gpu_prefix: Vec<_> = fields.by_ref().take(s).collect();
    let gpu_point: Vec<_> = fields.by_ref().take(t + s).collect();

    let (fold, prefix) = fixture.fold()?;
    if let Some(gpu_columns) = column_bytes
        && gpu_columns != prefix.hints.as_slice()
    {
        return Err("CUDA integer column sums differ from World BitZ".into());
    }
    let mut transcript = build_verifier(&SESSION, &INSTANCE, &proof);
    transcript.public_message(&column_binding(fixture.s, &prefix.hints));
    let mut point: Vec<F128> = (0..s).map(|_| transcript.verifier_message()).collect();
    if point != fold.zeta {
        return Err("column transcript differs from World BitZ".into());
    }
    let root = if zero_point {
        point[s - 2..].fill(ZERO);
        eq_table(&point)
            .into_iter()
            .enumerate()
            .fold(ZERO, |sum, (column, weight)| {
                let product = fixture
                    .set_rows(column)
                    .fold(ONE, |acc, row| acc * fold.row_images[row]);
                sum + weight * product
            })
    } else {
        fold.e0
    };
    if gpu_prefix != point {
        return Err("CUDA column challenge mismatch".into());
    }
    let (point, leaf) = gkr::gpgkr_verify(&mut transcript, root, &point, t, SecurityLevel::Bits100)
        .ok_or("World BitZ rejected the CUDA GKR proof")?;
    if gpu_point != point {
        return Err("CUDA final GKR point mismatch".into());
    }
    transcript.public_message(&TRAILER);
    if next_challenge != transcript.verifier_message::<F128>() {
        return Err("CUDA transcript handoff mismatch".into());
    }
    transcript
        .check_eof()
        .map_err(|_| "extra GKR transcript data")?;

    let row_weights: Vec<_> = eq_table(&point[s..])
        .into_iter()
        .zip(fold.row_images)
        .map(|(weight, image)| weight * (image + ONE))
        .collect();
    let column_weights = eq_table(&point[..s]);
    if !fields.by_ref().take(1 << t).eq(row_weights.iter().copied()) {
        return Err("CUDA row weight mismatch".into());
    }
    if !fields.eq(column_weights.iter().copied()) {
        return Err("CUDA column weight mismatch".into());
    }
    let mut expected = ZERO;
    for (column, weight) in column_weights.into_iter().enumerate() {
        let row_sum = fixture
            .set_rows(column)
            .fold(ZERO, |acc, row| acc + row_weights[row]);
        expected += weight * row_sum;
    }
    if leaf != ONE + expected || target != expected {
        return Err("GKR leaf claim or post-GKR target disagrees with the bit table".into());
    }
    println!("World BitZ accepted the CUDA GKR proof and handoff");
    Ok(())
}

fn post_statement(t: usize, s: usize, security: SecurityLevel) -> Result<Vec<u8>, Box<dyn Error>> {
    let shape = Shape::new(t, s).map_err(|e| format!("{e:?}"))?;
    let pcs = pcs::Pcs::new(&shape, security).map_err(|e| format!("{e:?}"))?;
    let mut bytes = b"bitz/pcs/bit-inner-product/v3".to_vec();
    bytes.extend([0x42; 32]);
    bytes.extend_from_slice(pcs.encode().as_ref());
    for len in [1u64 << t, 1u64 << s] {
        bytes.extend_from_slice(len.encode().as_ref());
    }
    Ok(bytes)
}

fn native_post(fixture: Fixture, security: SecurityLevel)
    -> Result<(transcript::ProverState, Vec<F128>, F128), Box<dyn Error>>
{
    let (fold, prefix) = fixture.fold()?;
    let shape = Shape::new(fixture.t, fixture.s).map_err(|e| format!("{e:?}"))?;
    let params =
        BitZParams::<FqDefault>::new(shape, smallest_generator()).map_err(|e| format!("{e:?}"))?;
    let packed = fixture.packed();
    let table = params.table(&packed).map_err(|e| format!("{e:?}"))?;
    let (_, witnesses) = gkr::grand_product(&fold.row_images, &table);
    let mut transcript = build_prover(&SESSION, &INSTANCE);
    transcript.public_message(&column_binding(fixture.s, &prefix.hints));
    let zeta: Vec<F128> = (0..fixture.s).map(|_| transcript.verifier_message()).collect();
    let (point, leaf) =
        gkr::gpgkr_prove(&mut transcript, &zeta, witnesses, security);
    let rows = eq_table(&point[fixture.s..])
        .into_iter()
        .zip(&fold.row_images)
        .map(|(weight, image)| weight * (*image + ONE))
        .collect();
    let cols = eq_table(&point[..fixture.s]);
    let claim = LinearClaim::from_shape(&shape, rows, cols, leaf + ONE)
        .map_err(|e| format!("{e:?}"))?;
    transcript.public_message(post_statement(fixture.t, fixture.s, security)?.as_slice());
    let mut hash = blake3::Hasher::new_derive_key("bitz/pcs/bit-inner-product-weights/v1");
    for weight in claim.row_weights().iter().chain(claim.column_weights()) {
        hash.update(&weight.to_bytes());
    }
    transcript.public_message(hash.finalize().as_bytes());
    transcript.public_message(&claim.target());
    transcript.public_message(b"bitz/pcs/inner-product-sumcheck/v2".as_slice());

    let query = post_gkr::prove(&claim, &packed, security, &mut transcript)
        .map_err(|e| format!("{e:?}"))?;
    let common::OpeningQuery::Mle { point, target } = query else {
        return Err("World post-GKR did not emit an MLE claim".into());
    };
    Ok((transcript, point, target))
}

fn post_reference_for(fixture: Fixture, security: SecurityLevel) -> Result<Vec<u8>, Box<dyn Error>> {
    let (mut transcript, point, _) = native_post(fixture, security)?;
    transcript.public_message(&TRAILER);
    let next: F128 = transcript.verifier_message();
    let proof = transcript.finish();
    let count = 16 * (2 * (fixture.t + fixture.s) + 1);
    let mut bytes = proof.narg_string[proof.narg_string.len() - count..].to_vec();
    for value in point.into_iter().chain([next]) {
        bytes.extend_from_slice(&value.to_bytes());
    }
    Ok(bytes)
}

fn post_reference(fixture: Fixture) -> Result<Vec<u8>, Box<dyn Error>> {
    post_reference_for(fixture, SecurityLevel::Bits100)
}

fn verified_fixture(path: &str) -> Result<Fixture, Box<dyn Error>> {
    let gkr = fs::read(path)?;
    let columns_path = format!("{path}.columns");
    let columns = match fs::read(columns_path) {
        Ok(bytes) => Some(bytes),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => return Err(error.into()),
    };
    verify(&gkr, columns.as_deref())?;
    let mut header = gkr.chunks_exact(4);
    let mut word = || u32::from_le_bytes(header.next().unwrap().try_into().unwrap());
    let fixture = Fixture::new(word(), word(), word())?;
    if word() != 0 {
        return Err("post-GKR check requires ordinary GKR challenges".into());
    }
    Ok(fixture)
}

fn verify_post_for(path: &str, fixture: Fixture, security: SecurityLevel) -> Result<(), Box<dyn Error>> {
    let actual = fs::read(format!("{path}.post"))?;
    let expected = post_reference_for(fixture, security)?;
    if actual != expected {
        let first = actual.iter().zip(&expected).position(|(a, b)| a != b);
        return Err(format!("World post-GKR export differs at byte {first:?} ({} versus {} bytes)",
                           actual.len(), expected.len()).into());
    }
    println!("World BitZ matched all CUDA post-GKR coefficients, challenges, and the handoff");
    Ok(())
}

fn verify_post(path: &str) -> Result<(), Box<dyn Error>> {
    verify_post_for(path, verified_fixture(path)?, SecurityLevel::Bits100)
}

fn profile(value: &str) -> Result<SecurityLevel, Box<dyn Error>> {
    match value {
        "100" => Ok(SecurityLevel::Bits100),
        "128" => Ok(SecurityLevel::Bits128),
        _ => Err("PCS profile must be 100 or 128".into()),
    }
}

fn ring_statement(fixture: Fixture, security: SecurityLevel) -> Result<Vec<u8>, Box<dyn Error>> {
    let shape = Shape::new(fixture.t, fixture.s).map_err(|e| format!("{e:?}"))?;
    let pcs = pcs::Pcs::new(&shape, security).map_err(|e| format!("{e:?}"))?;
    let mut bytes = b"bitz/pcs/mle-opening/v1".to_vec();
    bytes.extend([0x42; 32]);
    bytes.extend_from_slice(pcs.encode().as_ref());
    bytes.extend_from_slice(((fixture.t + fixture.s) as u64).encode().as_ref());
    Ok(bytes)
}

fn ring_fixture(fixture: Fixture, security: SecurityLevel) -> Result<Vec<u8>, Box<dyn Error>> {
    let prefix = ring_statement(fixture, security)?;
    let suffix = fixture.t + fixture.s - 7;
    let has_ood = security == SecurityLevel::Bits100;
    let mut bytes = b"RNG1".to_vec();
    bytes.extend_from_slice(&(prefix.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&(if has_ood { suffix as u32 } else { 0 }).to_le_bytes());
    bytes.extend(prefix);
    if has_ood {
        // An actual packed-witness evaluation with four non-Boolean coordinates.
        // Keeping the remaining fixture coordinates Boolean makes local setup small.
        let free = [F128::new(2, 7), F128::new(3, 6), F128::new(10, 5), F128::new(11, 0)];
        let fixed = (1 << suffix) - 16;
        let value: F128 = eq_table(&free).into_iter().enumerate()
            .map(|(i,w)| w * fixture.packed_word(fixed+i)).sum();
        for i in 0..suffix {
            let q = if i<4 { free[i] } else { ONE };
            bytes.extend_from_slice(&q.to_bytes());
        }
        bytes.extend_from_slice(&value.to_bytes());
    }
    Ok(bytes)
}

struct Reduced {
    security: SecurityLevel,
    transcript: transcript::ProverState,
    claims: Vec<F128>,
    batch: Vec<F128>,
    ood_coefficient: F128,
    target: F128,
    basis: Vec<flock_core::field::F128>,
}

fn ring_reduction(fixture: Fixture, input: &[u8]) -> Result<Reduced, Box<dyn Error>> {
    use flock_core::field::F128 as K;
    use flock_core::pcs::ring_switch::{fold_1b_rows_naive, fold_b128_elems, tensor_algebra_transpose};
    let to_k = |x: F128| K { lo: x.lo, hi: x.hi };
    let from_k = |x: K| F128::new(x.lo,x.hi);

    if input.len() < 12 || &input[..4] != b"RNG1" {
        return Err("Invalid ring fixture magic".into());
    }
    let prefix_len = u32::from_le_bytes(input[4..8].try_into()?) as usize;
    let count = u32::from_le_bytes(input[8..12].try_into()?) as usize;
    let suffix = fixture.t + fixture.s - 7;
    if (count != 0 && count != suffix) ||
        input.len() != 12 + prefix_len + if count == 0 { 0 } else { 16*(count+1) } {
        return Err("Invalid ring fixture lengths".into());
    }
    let security = if count == 0 { SecurityLevel::Bits128 } else { SecurityLevel::Bits100 };
    let prefix = &input[12..12+prefix_len];
    if prefix != ring_statement(fixture, security)? {
        return Err("Invalid World ring statement".into());
    }
    let (mut transcript, point, target) = native_post(fixture, security)?;
    let suffix_weights = eq_table(&point[7..]);
    let packed: Vec<_> = fixture.packed().into_iter().map(to_k).collect();
    let suffix_weights: Vec<_> = suffix_weights.into_iter().map(to_k).collect();
    let claims = fold_1b_rows_naive(&packed, &suffix_weights);
    let rebuilt: F128 = eq_table(&point[..7]).into_iter()
        .zip(&claims).map(|(w,&v)| w*from_k(v)).sum();
    assert_eq!(rebuilt,target);
    transcript.public_message(prefix);
    for q in &point { transcript.public_message(q); }
    transcript.public_message(&target);
    transcript.public_message(b"bitz/pcs/mle-claims/v1".as_slice());
    for &claim in &claims { transcript.prover_message(&from_k(claim)); }
    transcript.public_message(b"bitz/pcs/ring-switch-challenges/v1".as_slice());
    let batch: Vec<F128> = (0..7).map(|_| transcript.verifier_message()).collect();
    let weights = eq_table(&batch);
    let reordered = tensor_algebra_transpose(&claims);
    let mut reduced_target: F128 = reordered.into_iter().zip(&weights)
        .map(|(x,w)| from_k(x)* *w).sum();
    let mut basis = fold_b128_elems(&suffix_weights, &weights.into_iter().map(to_k).collect::<Vec<_>>());
    let mut ood_coefficient=ZERO;
    if count != 0 {
        transcript.public_message(b"bitz/pcs/ood-batching/v1".as_slice());
        ood_coefficient=transcript.verifier_message();
        let ood: Vec<_> = input[12+prefix_len..].chunks_exact(16)
            .map(|chunk| F128::from_bytes(chunk.try_into().unwrap())).collect();
        reduced_target+=ood_coefficient*ood[count];
        for (basis,w) in basis.iter_mut().zip(eq_table(&ood[..count])) {
            *basis=to_k(from_k(*basis)+ood_coefficient*w);
        }
    }
    let basis_evaluation: F128 = packed.into_iter().zip(&basis)
        .map(|(p,b)| from_k(p)*from_k(*b)).sum();
    if basis_evaluation != reduced_target {
        return Err("Packed basis does not open to its ring-switch target".into());
    }
    Ok(Reduced {
        security, transcript, claims: claims.into_iter().map(from_k).collect(),
        batch, ood_coefficient, target: reduced_target, basis,
    })
}

fn ring_reference(fixture: Fixture, input: &[u8]) -> Result<(SecurityLevel, Vec<u8>), Box<dyn Error>> {
    let Reduced { security, mut transcript, claims, batch, ood_coefficient, target, basis } =
        ring_reduction(fixture, input)?;
    transcript.public_message(&TRAILER);
    let next: F128 = transcript.verifier_message();
    let mut export = Vec::with_capacity(16 * (128 + 10 + basis.len()));
    for v in claims.into_iter().chain(batch).chain([ood_coefficient, target, next])
        .chain(basis.into_iter().map(bridge::from_flock_f128))
    {
        export.extend_from_slice(&v.to_bytes());
    }
    Ok((security, export))
}

fn verify_ring(path: &str, statement_path: &str) -> Result<(), Box<dyn Error>> {
    let fixture=verified_fixture(path)?;
    let (security,reference)=ring_reference(fixture,&fs::read(statement_path)?)?;
    verify_post_for(path,fixture,security)?;
    let actual=fs::read(format!("{path}.ring"))?;
    if actual!=reference {
        let first=actual.iter().zip(&reference).position(|(a,b)|a!=b);
        return Err(format!("World ring export differs at byte {first:?} ({} versus {} bytes)",
                           actual.len(),reference.len()).into());
    }
    println!("World and Flock matched all ring claims, packed basis, target, and continuation");
    Ok(())
}

fn milliseconds(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn bench_cpu(
    fixture: Fixture,
    input: &str,
    output: &str,
    runs: usize,
) -> Result<(), Box<dyn Error>> {
    if runs == 0 {
        return Err("measurement requires at least one sample".into());
    }
    let (images, prefix) = match read_fixture(fixture, input) {
        Ok(prepared) => prepared,
        Err(error) => match error.downcast_ref::<std::io::Error>() {
            Some(error) if error.kind() == std::io::ErrorKind::NotFound => {
                let (fold, prefix) = fixture.fold()?;
                fixture.write_fixture(input, &fold, &prefix)?;
                (fold.row_images, column_binding(fixture.s, &prefix.hints).to_vec())
            }
            _ => return Err(error),
        },
    };
    let shape = Shape::new(fixture.t, fixture.s).map_err(|e| format!("{e:?}"))?;
    let params =
        BitZParams::<FqDefault>::new(shape, smallest_generator()).map_err(|e| format!("{e:?}"))?;
    let packed = fixture.packed();
    let table = params.table(&packed).map_err(|e| format!("{e:?}"))?;

    for sample in 0..=runs {
        let mut transcript = build_prover(&SESSION, &INSTANCE);
        transcript.public_message(prefix.as_slice());
        let zeta: Vec<F128> = (0..fixture.s)
            .map(|_| transcript.verifier_message())
            .collect();
        let start = Instant::now();
        let (_, witnesses) = gkr::grand_product(&images, &table);
        let tree_ms = milliseconds(start);
        let round_start = Instant::now();
        let (point, leaf) =
            gkr::gpgkr_prove(&mut transcript, &zeta, witnesses, SecurityLevel::Bits100);
        let rounds_ms = milliseconds(round_start);
        let weights_start = Instant::now();
        let mut rows = eq_table(&point[fixture.s..]);
        for (weight, image) in rows.iter_mut().zip(&images) {
            *weight *= *image + ONE;
        }
        let columns = eq_table(&point[..fixture.s]);
        let target = leaf + ONE;
        std::hint::black_box((&rows, &columns, target));
        let weights_ms = milliseconds(weights_start);
        let wall_ms = milliseconds(start);
        println!(
            "cpu_sample={} wall_ms={wall_ms:.6} tree_ms={tree_ms:.6} rounds_ms={rounds_ms:.6} weights_ms={weights_ms:.6}",
            sample
        );

        if sample == runs {
            transcript.public_message(&TRAILER);
            let next: F128 = transcript.verifier_message();
            let proof = transcript.finish();
            let mut export = std::io::BufWriter::new(fs::File::create(output)?);
            for value in [fixture.t as u32, fixture.s as u32, fixture.pattern, 0] {
                export.write_all(&value.to_le_bytes())?;
            }
            export.write_all(&proof.narg_string)?;
            for value in [target, next]
                .into_iter()
                .chain(zeta)
                .chain(point)
                .chain(rows)
                .chain(columns)
            {
                export.write_all(&value.to_bytes())?;
            }
            export.flush()?;
        }
    }
    Ok(())
}

fn verify_commitment(path: &str, fixture: Fixture, security: SecurityLevel)
    -> Result<(), Box<dyn Error>> {
    let bytes = fs::read(path)?;
    let shape = Shape::new(fixture.t, fixture.s).map_err(|err| format!("{err:?}"))?;
    let pcs = pcs::Pcs::new(&shape, security).map_err(|err| format!("{err:?}"))?;
    let coordinates = if security == SecurityLevel::Bits100 { pcs.packed_len().ilog2() as usize } else { 0 };
    let message_len = 16 * usize::from(coordinates != 0);
    let message_start = 32 + 16 * coordinates;
    if bytes.len() != message_start + message_len + 16 {
        return Err("unexpected CUDA commitment record length".into());
    }

    let mut native = build_prover(&SESSION, &INSTANCE);
    let (root, _) = pcs.commit(&fixture.packed(), &mut native).map_err(|err| format!("{err:?}"))?;
    if root.0 != bytes[..32] {
        return Err("CUDA Merkle root differs from World BitZ".into());
    }
    native.public_message(&TRAILER);
    let next: F128 = native.verifier_message();
    let narg = &bytes[message_start..message_start + message_len];
    if native.finish().narg_string != narg || next.to_bytes() != bytes[message_start + message_len..] {
        return Err("CUDA commitment message or transcript continuation differs from World BitZ".into());
    }
    if coordinates != 0 {
        let mut point = build_prover(&SESSION, &INSTANCE);
        point.public_message(b"bitz/pcs/commit/v1" as &[u8]);
        point.public_message(&root.0);
        point.public_message(&pcs);
        point.public_message(b"bitz/pcs/ood/v1" as &[u8]);
        for record in bytes[32..message_start].chunks_exact(16) {
            let challenge: F128 = point.verifier_message();
            if challenge.to_bytes() != record {
                return Err("CUDA commitment OOD point differs from World BitZ".into());
            }
        }
    }
    let proof = Proof { narg_string: narg.to_vec(), hints: Vec::new() };
    let mut verifier = build_verifier(&SESSION, &INSTANCE, &proof);
    pcs.receive_commitment(root, &mut verifier).map_err(|err| format!("{err:?}"))?;
    verifier.public_message(&TRAILER);
    if verifier.verifier_message::<F128>() != next || verifier.check_eof().is_err() {
        return Err("World BitZ verifier rejected the CUDA commitment transcript".into());
    }
    println!("CUDA commitment root, messages and continuation match World BitZ");
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [mode, path] if mode == "prepare-commitment-domain" => {
            fs::write(path, fixture_domain())?;
            Ok(())
        }
        [mode, path, t, s, pattern, security] if mode == "verify-commitment" =>
            verify_commitment(path, Fixture::new(t.parse()?, s.parse()?, pattern.parse()?)?, profile(security)?),
        [mode, path, t, s, pattern] if mode == "prepare" => {
            Fixture::new(t.parse()?, s.parse()?, pattern.parse()?)?.prepare(path)
        }
        [mode, path, t, s, pattern]
            if mode == "prepare-columns" || mode == "prepare-columns-compact" =>
        {
            Fixture::new(t.parse()?, s.parse()?, pattern.parse()?)?
                .prepare_columns(path, mode == "prepare-columns-compact")
        }
        [mode, path, t, s] if mode == "prepare-post-statement" => {
            fs::write(path, post_statement(t.parse()?, s.parse()?, SecurityLevel::Bits100)?)?;
            Ok(())
        }
        [mode, path, t, s, security] if mode == "prepare-post-statement" => {
            fs::write(path, post_statement(t.parse()?, s.parse()?, profile(security)?)?)?;
            Ok(())
        }
        [mode, path, t, s, pattern, security] if mode == "prepare-ring-statement" => {
            let fixture=Fixture::new(t.parse()?,s.parse()?,pattern.parse()?)?;
            fs::write(path,ring_fixture(fixture,profile(security)?)?)?;
            Ok(())
        }
        [mode, path, t, s, pattern, security] if mode == "prepare-ring-reference" => {
            let fixture=Fixture::new(t.parse()?,s.parse()?,pattern.parse()?)?;
            let input=ring_fixture(fixture,profile(security)?)?;
            let (_,reference)=ring_reference(fixture,&input)?;
            fs::write(path,reference)?;
            Ok(())
        }
        [mode, path, statement] if mode == "verify-ring" => verify_ring(path,statement),
        [mode, path, t, s, pattern, security] if mode == "prepare-ligerito" || mode == "prepare-ligerito-config" =>
            ligerito::prepare(path, Fixture::new(t.parse()?, s.parse()?, pattern.parse()?)?, profile(security)?, mode == "prepare-ligerito-config"),
        [mode, path, t, s, pattern, statement] if mode == "prepare-ligerito-reference" =>
            ligerito::prepare_reference(path, Fixture::new(t.parse()?, s.parse()?, pattern.parse()?)?, statement),
        [mode, path, statement] if mode == "verify-ligerito" =>
            ligerito::verify(path, statement),
        [mode, path, t, s, pattern] if mode == "prepare-post-reference" => {
            let fixture = Fixture::new(t.parse()?, s.parse()?, pattern.parse()?)?;
            fs::write(path, post_reference(fixture)?)?;
            Ok(())
        }
        [mode, path] if mode == "verify-post" => verify_post(path),
        [mode, input, output, t, s, pattern, runs] if mode == "bench-cpu" => {
            bench_cpu(Fixture::new(t.parse()?, s.parse()?, pattern.parse()?)?,
                      input, output, runs.parse()?)
        }
        [mode, path] if mode == "verify" => verify(&fs::read(path)?, None),
        [mode, path] if mode == "verify-columns" => {
            verify(&fs::read(path)?, Some(&fs::read(format!("{path}.columns"))?))
        }
        _ => Err(
            "usage: bitz-cuda-oracle prepare-commitment-domain FILE | verify-commitment EXPORT ROW_LOG COLUMN_LOG PATTERN PROFILE | prepare FIXTURE ROW_LOG COLUMN_LOG PATTERN | bench-cpu FIXTURE EXPORT ROW_LOG COLUMN_LOG PATTERN RUNS | prepare-columns[-compact] FIXTURE ROW_LOG COLUMN_LOG PATTERN | verify PROOF | verify-columns PROOF | prepare-post-statement FILE ROW_LOG COLUMN_LOG [100|128] | prepare-post-reference FILE ROW_LOG COLUMN_LOG PATTERN | verify-post PROOF | prepare-ring-statement FILE ROW_LOG COLUMN_LOG PATTERN PROFILE | prepare-ring-reference FILE ROW_LOG COLUMN_LOG PATTERN PROFILE | verify-ring PROOF STATEMENT | prepare-ligerito[-config] FILE ROW_LOG COLUMN_LOG PATTERN PROFILE | prepare-ligerito-reference FILE ROW_LOG COLUMN_LOG PATTERN STATEMENT | verify-ligerito PROOF STATEMENT"
                .into(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_post_reference_covers_both_factor_orders() {
        for fixture in [Fixture::new(8, 12, 0).unwrap(), Fixture::new(13, 7, 0).unwrap()] {
            let statement = post_statement(fixture.t, fixture.s, SecurityLevel::Bits100).unwrap();
            assert!(statement.starts_with(b"bitz/pcs/bit-inner-product/v3"));
            let bytes = post_reference(fixture).unwrap();
            assert_eq!(bytes.len(), 16 * (3 * (fixture.t + fixture.s) + 2));
            assert_ne!(&bytes[0..16], &[0; 16]);
        }
    }

    #[test]
    fn ring_reference_matches_flock_with_and_without_ood() {
        for (fixture, security) in [
            (Fixture::new(8, 12, 0).unwrap(), SecurityLevel::Bits100),
            (Fixture::new(15, 7, 0).unwrap(), SecurityLevel::Bits128),
        ] {
            let input=ring_fixture(fixture,security).unwrap();
            let (used,reference)=ring_reference(fixture,&input).unwrap();
            assert_eq!(security,used);
            assert_eq!(reference.len(),16*(128+10+(1<<(fixture.t+fixture.s-7))));
        }
    }

    #[test]
    fn native_proof_matches_cuda_export_contract() {
        let fixture = Fixture::new(8, 12, 0).unwrap();
        let (fold, prefix) = fixture.fold().unwrap();
        let shape = Shape::new(fixture.t, fixture.s).unwrap();
        let params = BitZParams::<FqDefault>::new(shape, smallest_generator()).unwrap();
        let packed = fixture.packed();
        let table = params.table(&packed).unwrap();
        for zero_point in [false, true] {
            let (_, witnesses) = gkr::grand_product(&fold.row_images, &table);
            let mut transcript = build_prover(&SESSION, &INSTANCE);
            transcript.public_message(&column_binding(fixture.s, &prefix.hints));
            let mut zeta: Vec<F128> = (0..fixture.s)
                .map(|_| transcript.verifier_message())
                .collect();
            if zero_point {
                zeta[fixture.s - 2..].fill(ZERO);
            }
            let (point, leaf) =
                gkr::gpgkr_prove(&mut transcript, &zeta, witnesses, SecurityLevel::Bits100);
            transcript.public_message(&TRAILER);
            let next: F128 = transcript.verifier_message();
            let proof = transcript.finish();
            let mut export = Vec::new();
            for value in [
                fixture.t as u32,
                fixture.s as u32,
                fixture.pattern,
                u32::from(zero_point),
            ] {
                export.extend_from_slice(&value.to_le_bytes());
            }
            export.extend(proof.narg_string);
            let rows = eq_table(&point[fixture.s..])
                .into_iter()
                .zip(&fold.row_images)
                .map(|(weight, image)| weight * (*image + ONE));
            let columns = eq_table(&point[..fixture.s]);
            for value in [leaf + ONE, next]
                .into_iter()
                .chain(zeta)
                .chain(point.iter().copied())
                .chain(rows)
                .chain(columns)
            {
                export.extend_from_slice(&value.to_bytes());
            }
            verify(&export, Some(&prefix.hints)).unwrap();
            let mut changed = prefix.hints.clone();
            let (first, rest) = changed.split_at_mut(16);
            let different = rest.chunks_exact_mut(16).find(|column| *column != first).unwrap();
            first.swap_with_slice(different);
            assert!(verify(&export, Some(&changed)).is_err());
        }
    }
}
