// Diagnostic module in a private copy of the Q10 verifier.
// The ordinary descend, Quadratic::round and Akita channel remain unchanged.
use super::*;

const LABEL: &[u8] = b"atlas/q10/device-product-level/v1";
const FIRST: u32 = 17000;
type Output = (Vec<E>, E, [E; 2]);

fn generate(j: u32, salt: u32) -> u32 {
    match salt {
        0 => u32::MAX,
        1 if j & 4 != 0 => {
            if j & 2 != 0 {
                u32::MAX
            } else {
                0
            }
        }
        1 => {
            if j & 1 != 0 {
                0xffff0000
            } else {
                65535
            }
        }
        _ => {
            let mut v = j ^ salt;
            v = (v ^ (v >> 16)).wrapping_mul(0x7feb352d);
            v = (v ^ (v >> 15)).wrapping_mul(0x846ca68b);
            v ^ (v >> 16)
        }
    }
}

fn input(n: usize, salt: u32) -> Vec<u16> {
    (0..1u32 << (n - 1))
        .flat_map(|j| {
            let v = generate(j, salt);
            [v as u16, (v >> 16) as u16]
        })
        .collect()
}

fn encode(v: &[E]) -> Vec<u8> {
    v.iter()
        .flat_map(|&x| coordinates(x))
        .flat_map(u64::to_le_bytes)
        .collect()
}
fn read_u64(p: &[u8]) -> u64 {
    u64::from_le_bytes(p[..8].try_into().unwrap())
}

struct Public {
    n: usize,
    salt: u32,
    x: Vec<E>,
    z: Vec<E>,
    prior: [E; 2],
}

impl Public {
    fn read(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 24 {
            return Err("short header".into());
        }
        let n = read_u64(bytes) as usize;
        let groups = read_u64(&bytes[8..]) as usize;
        let salt = read_u64(&bytes[16..]).try_into()?;
        if !(13..=28).contains(&n)
            || !matches!(groups, 1 | 2 | 4)
            || 8192 * groups > 1 << n
            || bytes.len() != 24 + (n + groups + 1) * 16
        {
            return Err("shape".into());
        }
        let fields: Vec<_> = bytes[24..]
            .chunks_exact(16)
            .map(|p| E::new(F::from_u64(read_u64(p)), F::from_u64(read_u64(&p[8..]))))
            .collect();
        if encode(&fields) != bytes[24..] {
            return Err("noncanonical statement".into());
        }
        Ok(Self {
            n,
            salt,
            x: fields[..n - 1].to_vec(),
            z: fields[n - 1..n - 1 + groups].to_vec(),
            prior: fields[n - 1 + groups..].try_into()?,
        })
    }

    // Direct sum on the original columns. No product grid, shortened dot
    // or transcript-derived proof values enter the initial endpoints.
    fn direct(&self, words: &[u16], point: &[E], parent: bool) -> [E; 2] {
        let stride = if parent { 4 } else { 2 };
        let lo = sc::equality(&point[..10]);
        let hi = sc::equality(&point[10..]);
        assert_eq!(words.len(), stride * lo.len() * hi.len());
        let run = hi.len() / self.z.len();
        words
            .par_chunks_exact(stride * lo.len())
            .enumerate()
            .map(|(k, b)| {
                let z = self.z[k / run];
                let mut s = [E::zero(); 2];
                for (p, &w) in b.chunks_exact(stride).zip(&lo) {
                    let at = |i: usize| z - el(i64::from(p[i]));
                    if parent {
                        s[0] += w * (at(0) * at(1));
                        s[1] += w * (at(2) * at(3));
                    } else {
                        s[0] += w * at(0);
                        s[1] += w * at(1);
                    }
                }
                [s[0] * hi[k], s[1] * hi[k]]
            })
            .reduce(|| [E::zero(); 2], |a, b| [a[0] + b[0], a[1] + b[1]])
    }

    fn run(
        &self,
        channel: &mut impl ProofChannel,
        header: &[u8],
        words: Option<&[u16]>,
    ) -> Result<Output> {
        public_bytes(channel, site(FIRST, 0), header)?;
        let [a, b] = self.prior;
        let c = a + self.x[0] * (b - a);
        descend(
            channel,
            FIRST,
            self.n,
            &self.z,
            words,
            true,
            false,
            words.is_some(),
            vec![],
            self.x.clone(),
            c,
            self.prior,
            |_, _| {},
        )
    }
}

fn verify(header: &[u8], proof: &[u8]) -> Result<Output> {
    let p = Public::read(header)?;
    let mut ch = new_verifier_channel(LABEL, proof);
    let out = p.run(&mut ch, header, None)?;
    ch.check_eof()?;
    Ok(out)
}
fn receipt(out: &Output) -> Vec<u8> {
    let mut v = encode(&out.0[1..]);
    v.extend(encode(&[out.0[0], out.1]));
    v
}

pub(crate) fn probe(args: &[String]) -> Result<()> {
    use jolt_transcript::{BytesMsg, Shake128};
    use spongefish::Encoding;
    let root = Path::new(&args[1]);
    if args[0] == "prefix" {
        let id =
            spongefish::derive_session_id::<Shake128>(&akita_transcript::STANDALONE_SESSION_TAG);
        let mut prefix = id.as_bytes().to_vec();
        prefix.extend_from_slice(BytesMsg(LABEL).encode().as_ref());
        assert_eq!(prefix.len() % 8, 0);
        fs::write(root.join("prefix.bin"), prefix)?;
        return Ok(());
    }
    let mut header = fs::read(root.join("statement"))?;
    let p = Public::read(&header)?;
    let data = input(p.n, p.salt);
    let prior = p.direct(&data, &p.x[1..], true);
    if args[0] == "prepare" {
        header.truncate(header.len() - 32);
        header.extend(encode(&prior));
        fs::write(root.join("statement"), &header)?;
        let p = Public::read(&header)?;
        let mut writer = new_prover_channel(LABEL);
        let reference = p.run(&mut writer, &header, Some(&data))?;
        let proof = writer.narg_string();
        assert_eq!(proof.len(), 16 * (2 * p.n - 1));
        let result = verify(&header, proof)?;
        assert_eq!(reference, result);
        assert_eq!(result.2, p.direct(&data, &result.0[1..], false));
        fs::write(root.join("ordinary"), proof)?;
        fs::write(root.join("reader"), receipt(&result))?;
        return Ok(());
    }
    assert_eq!(args[0], "check");
    if p.prior != prior {
        return Err("wrong public anchors".into());
    }
    let proof = fs::read(root.join("cuda"))?;
    let out = verify(&header, &proof)?;
    assert_eq!(p.direct(&data, &out.0[1..], false), out.2);
    assert_eq!(proof, fs::read(root.join("ordinary"))?);
    assert_eq!(receipt(&out), fs::read(root.join("device"))?);
    assert_eq!(receipt(&out), fs::read(root.join("reader"))?);
    let mut rejected = 0;
    let mut pair_rejections = 0;
    let mut statement_rejections = 0;
    let mut check = |b: &[u8], t: &[u8]| {
        let Ok(v) = verify(b, t) else { return true };
        if b != header {
            statement_rejections += 1;
            return true;
        }
        // The product equation cannot distinguish a swap, or a
        // changed child multiplied by zero. Bind both ordered reads.
        let expected = if v.0[1..] == out.0[1..] {
            out.2
        } else {
            p.direct(&data, &v.0[1..], false)
        };
        if v.2 != expected {
            pair_rejections += 1;
            true
        } else {
            false
        }
    };
    for j in 0..2 * p.n - 1 {
        for k in [0, 8] {
            let mut test = proof.clone();
            test[16 * j + k] ^= 1;
            if !check(&header, &test) {
                return Err(format!("passed field {j} coordinate {k}").into());
            }
            rejected += 1;
        }
    }
    if out.2[0] != out.2[1] {
        let mut swap = proof.clone();
        let end = swap.len();
        swap[end - 32..].rotate_left(16);
        if !check(&header, &swap) {
            return Err("accepted reversed children".into());
        }
        rejected += 1;
    }
    let mut trailing = proof.clone();
    trailing.push(0);
    let mut noncanonical = proof.clone();
    noncanonical[..8].copy_from_slice(&(u64::MAX - 58).to_le_bytes());
    for test in [&proof[..proof.len() - 1], &trailing, &noncanonical] {
        if !check(&header, test) {
            return Err("accepted invalid encoding".into());
        }
        rejected += 1;
    }
    let mut other = header.clone();
    let at = other.len() - 32;
    other[at] ^= 1;
    if !check(&other, &proof) {
        return Err("accepted changed incoming endpoint".into());
    }
    rejected += 1;
    // Constant products can be independent of their evaluation point.
    // Test a different session input only for the nonconstant controls.
    if p.salt > 1 {
        let mut changed = header.clone();
        changed[16] ^= 1;
        if !check(&changed, &proof) {
            return Err("accepted changed public seed".into());
        }
        rejected += 1;
    }
    println!(
        "{},{},{},{},{},{},{},{}",
        p.n,
        p.z.len(),
        p.salt,
        proof.len(),
        p.n,
        rejected,
        pair_rejections,
        statement_rejections
    );
    Ok(())
}
