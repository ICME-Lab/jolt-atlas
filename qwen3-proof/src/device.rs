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
    check(
        proof.len() <= MAX_PACKET && proof.starts_with(MAGIC),
        "device proof format",
    )?;
    let mut h = Sha3_256::new();
    h.update(MAGIC);
    h.update(pin.as_bytes());
    h.update(input(r));
    Ok(h.finalize().into())
}

fn seal(bytes: &[u8]) -> [u8; 32] {
    let stride = 8 * bytes.len().div_ceil(8 * STRIPES);
    let leaves: Vec<_> = (0..STRIPES)
        .into_par_iter()
        .map(|i| {
            let j = (i * stride).min(bytes.len());
            Sha3_256::digest(&bytes[j..(j + stride).min(bytes.len())])
        })
        .collect();
    let mut h = Sha3_256::new();
    h.update(b"Q3lead01");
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
    let digest;
    let msg = if first {
        digest = seal(data);
        &digest[..]
    } else {
        data
    };
    let mut s = expand(&[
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
        out.par_chunks_mut(8)
            .enumerate()
            .for_each(|(i, o)| sample(expand(&[b"Q3bulk01", seed, &(i as u64).to_le_bytes()]), o));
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
