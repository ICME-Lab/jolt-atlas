//! Reader for the device transcript. The CPU mixed author uses a different domain.
use crate::{
    check,
    pcs::{Group, Query, E, F, P},
    policy::{Policy, Request},
    wire::{dot, eq, Wire, MAX_PACKET},
    Result,
};
use jolt_field::Ring;
use rayon::prelude::*;
use sha3::digest::{ExtendableOutput, XofReader};
use sha3::{Digest, Sha3_256};
use shake::Shake256;
pub const MAGIC: &[u8; 8] = b"Q3cuda01";
const VECTOR: &[u8; 8] = b"Q3cuda02";
const SECOND: &[u8; 8] = b"Q3twin02";
const PAIR: &[u8; 8] = b"Q3pair02";

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Lane {
    Original,
    First,
    Second,
}

pub(crate) fn split(proof: &[u8]) -> Result<(usize, &[u8], &[u8])> {
    check(
        (16..=MAX_PACKET).contains(&proof.len()) && proof.starts_with(PAIR),
        "pair format",
    )?;
    let lead = u32::from_le_bytes(proof[8..12].try_into()?) as usize;
    let first = u32::from_le_bytes(proof[12..16].try_into()?) as usize;
    check(
        8 < lead && lead < first && first < proof.len() - 16,
        "pair lengths",
    )?;
    Ok((lead, &proof[16..16 + first], &proof[16 + first..]))
}

pub const STRIPES: usize = 1024;

pub fn input(r: &Request) -> Vec<u8> {
    let (p, s, k) = match r.policy {
        Policy::Greedy => (0, 0, 0),
        Policy::Sample { seed, key } => (1, seed, key),
    };
    let mut v: Vec<u8> = [
        r.prompt.len() as u32,
        r.response.len() as u32,
        r.limit as u32,
        p,
        s,
        k,
    ]
    .into_iter()
    .chain(r.prompt.iter().chain(&r.response).copied())
    .flat_map(u32::to_le_bytes)
    .collect();
    v.resize(v.len().next_multiple_of(8), 0);
    v
}

pub fn start(pin: &str, r: &Request, proof: &[u8]) -> Result<[u8; 32]> {
    init(pin, r, proof, Lane::Original)
}
pub(crate) fn init(pin: &str, r: &Request, proof: &[u8], lane: Lane) -> Result<[u8; 32]> {
    let tag = match lane {
        Lane::Original => MAGIC,
        Lane::First => VECTOR,
        Lane::Second => SECOND,
    };
    // Both vector lanes parse the same prefix, including its magic.
    check(
        proof.len() <= MAX_PACKET
            && proof.starts_with(if lane == Lane::Original {
                MAGIC
            } else {
                VECTOR
            }),
        "device proof format",
    )?;
    let mut h = Sha3_256::new();
    h.update(tag);
    h.update(pin.as_bytes());
    h.update(input(r));
    Ok(h.finalize().into())
}

fn seal(bytes: &[u8], vectors: bool) -> [u8; 32] {
    let stride = 8 * bytes.len().div_ceil(8 * STRIPES);
    let leaves: Vec<_> = (0..STRIPES)
        .into_par_iter()
        .map(|i| {
            let j = (i * stride).min(bytes.len());
            let mut h = Sha3_256::new();
            if vectors {
                h.update(b"Q3leaf02");
            }
            h.update(&bytes[j..(j + stride).min(bytes.len())]);
            h.finalize()
        })
        .collect();
    let mut h = Sha3_256::new();
    h.update(if vectors { b"Q3lead02" } else { b"Q3lead01" });
    h.update((bytes.len() as u64).to_le_bytes());
    for v in leaves {
        h.update(v)
    }
    h.finalize().into()
}

fn expand(parts: &[&[u8]]) -> impl XofReader {
    let mut h = Shake256::default();
    for p in parts {
        sha3::digest::Update::update(&mut h, p)
    }
    h.finalize_xof()
}
fn sample(mut stream: impl XofReader, out: &mut [E]) {
    let mut valid = || loop {
        let mut raw = [0; 8];
        stream.read(&mut raw);
        let v = u64::from_le_bytes(raw);
        if v < P {
            break F::from_u64(v);
        }
    };
    for elem in out {
        *elem = E::new(valid(), valid())
    }
}
pub fn draw(seed: &mut [u8; 32], data: &[u8], first: bool, count: usize) -> Vec<E> {
    challenge(seed, data, first, count, false)
}

pub(crate) fn challenge(
    seed: &mut [u8; 32],
    data: &[u8],
    first: bool,
    count: usize,
    vectors: bool,
) -> Vec<E> {
    let digest;
    let msg = if first {
        digest = seal(data, vectors);
        &digest[..]
    } else {
        data
    };
    let mut s = expand(&[
        if vectors { b"Q3step02" } else { b"" },
        seed,
        &(count as u64).to_le_bytes(),
        &(msg.len() as u64).to_le_bytes(),
        msg,
    ]);
    s.read(seed);
    let mut out = vec![E::new(F::from_u64(0), F::from_u64(0)); count];
    if count <= 6 {
        sample(s, &mut out)
    } else {
        out.par_chunks_mut(8).enumerate().for_each(|(i, o)| {
            let domain = if vectors { b"Q3bulk02" } else { b"Q3bulk01" };
            let index = i as u64 + u64::from(vectors);
            sample(expand(&[domain, seed, &index.to_le_bytes()]), o)
        });
    }
    out
}

// All three ordered evaluation vectors are fixed before any of these 27 coins.
// The registered order is late histogram, signed trace, then model.
pub fn stacked(io: &mut Wire, groups: [(&Group, &[u8], Query); 3]) -> Result<()> {
    let high = io.draw(27);
    let sessions = io.draw(6);
    let mut offset = 0;
    for (i, (g, root, mut q)) in groups.into_iter().enumerate() {
        let width = [8, 9, 10][i];
        let h = &high[offset..offset + width];
        offset += width;
        check(q.values.len() == [200, 451, 737][i], "plane count")?;
        q.values
            .resize(1 << width, E::new(F::from_u64(0), F::from_u64(0)));
        q.values = vec![dot(&eq(h), &q.values)];
        q.point.extend_from_slice(h);
        let binding: Vec<u8> = sessions[2 * i..2 * i + 2]
            .iter()
            .flat_map(|x| x.coeffs)
            .flat_map(|z| z.to_canonical_u64().to_le_bytes())
            .collect();
        let proof = io.frame(&[], 1 << 23)?;
        g.verify(root, q, &binding, &proof)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lane_domains() {
        let r = Request {
            prompt: vec![1],
            response: vec![2],
            limit: 1,
            policy: Policy::Greedy,
        };
        let mut a = init("pin", &r, VECTOR, Lane::First).unwrap();
        let mut b = init("pin", &r, VECTOR, Lane::Second).unwrap();
        assert_ne!(a, b);
        assert!(start("pin", &r, VECTOR).is_err());
        assert!(init("pin", &r, MAGIC, Lane::First).is_err());
        assert!(init("pin", &r, SECOND, Lane::Second).is_err());
        assert_ne!(
            challenge(&mut a, VECTOR, true, 9, true),
            challenge(&mut b, VECTOR, true, 9, true)
        );
        let mut c = a;
        assert_ne!(
            draw(&mut a, &[], false, 1),
            challenge(&mut c, &[], false, 1, true)
        );
    }

    #[test]
    fn pair_frame() {
        let p = [
            &PAIR[..],
            &9_u32.to_le_bytes(),
            &10_u32.to_le_bytes(),
            VECTOR,
            &[0, 1, 2],
        ]
        .concat();
        let (lead, a, b) = split(&p).unwrap();
        assert_eq!((lead, a.len(), b), (9, 10, &[2][..]));
        for n in 0..p.len() {
            assert!(split(&p[..n]).is_err());
        }
        for (i, n) in [(8, 8u32), (8, 10), (12, 9), (12, 11), (12, u32::MAX)] {
            let mut bad = p.clone();
            bad[i..i + 4].copy_from_slice(&n.to_le_bytes());
            assert!(split(&bad).is_err());
        }
    }
}
