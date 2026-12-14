//! I0151. A public normalization label and two virtual R16 keys per row.
//! The commitment and all the model-facing reads use the I0150 layout.
use super::*;

const ESC: i64 = (1 << 24) - 1;
const HALF: i64 = 1 << 20;
pub(super) const DOMAIN: &[u8] = b"atlas/qwen3-q10/qa-root-interval/v1";

#[derive(Clone, Copy)]
pub(super) struct Window {
    left: i64,
    right: i64,
    sigma: i64,
}
fn code(s: i64) -> i64 {
    (32 * s + 4295).isqrt() + (s >> 16)
}
fn decode(c: i64) -> Result<Window> {
    if !(65..=code(1 << 53)).contains(&c) {
        return Err("qa root label".into());
    }
    // F0709. Even the largest permitted input fits here in i64.
    let h = (HALF * HALF + 2 * HALF * (c + 1) + 4295).isqrt() - HALF;
    let k = c - h;
    let left = (k * 65536).max((h * h - 4295 + 31).div_euclid(32));
    let right = (k * 65536 + 65535)
        .min(((h + 1) * (h + 1) - 4296).div_euclid(32))
        .min(1 << 53);
    if h < 65 || left < 0 || left > right {
        return Err("empty qa interval".into());
    }
    Ok(Window {
        left,
        right,
        sigma: ((1 << 31) + h) / (2 * h),
    })
}
fn write(dst: &mut Vec<u8>, c: i64) {
    dst.extend_from_slice(&c.min(ESC).to_le_bytes()[..3]);
    if c >= ESC {
        dst.extend_from_slice(&c.to_le_bytes()[..5])
    }
}
fn read(src: &mut &[u8]) -> Result<Window> {
    let mut x = [0u8; 8];
    x[..3].copy_from_slice(&pop::<3>(src)?);
    if i64::from_le_bytes(x) == ESC {
        x[..5].copy_from_slice(&pop::<5>(src)?);
        if i64::from_le_bytes(x) < ESC {
            return Err("noncanonical qa label".into());
        }
    }
    decode(i64::from_le_bytes(x))
}

pub(super) fn encode(s: &Layer, wire: &mut Vec<u8>) {
    for &x in &s.energy {
        write(wire, code(x))
    }
}
pub(super) fn parse(s: &mut Layer, src: &mut &[u8], t: usize) -> Result<()> {
    for _ in 0..24 * t {
        let w = read(src)?;
        s.sigma.push(w.sigma);
        s.bounds.push(w)
    }
    Ok(())
}
pub(super) fn span(blocks: usize, t: usize) -> usize {
    (24 * BODY / blocks).next_power_of_two() * t
}
pub(super) fn fill(layers: &mut [Layer], hist: &mut [Vec<u32>], t: usize) -> Result<()> {
    let blocks = hist.len();
    let count = BODY / blocks;
    for (chunk, m) in layers.chunks_exact_mut(count).zip(hist) {
        m[0] += (2 * (span(blocks, t) - 24 * t * count)) as u32;
        for l in chunk {
            for (&s, &sigma) in l.energy.iter().zip(&l.sigma) {
                let b = decode(code(s))?;
                if b.sigma != sigma {
                    return Err("interval changed QK multiplier".into());
                }
                m[u16::try_from(s - b.left)? as usize] += 1;
                m[u16::try_from(b.right - s)? as usize] += 1;
                l.bounds.push(b);
            }
        }
    }
    Ok(())
}
pub(super) fn distances(
    q: &Context,
    ch: &mut impl ProofChannel,
    roots: &[E],
    acc: &mut [E],
    books: &mut [Book],
) -> Result<()> {
    let blocks = roots.len();
    let t = q.d.t;
    let len = BODY / blocks;
    let half = span(blocks, t);
    for block in 0..blocks {
        let z = roots[block];
        let l = &q.layers[len * block..][..len];
        let leaves = q.private.is_some().then(|| {
            let mut a = vec![0u16; 2 * half];
            for (j, layer) in l.iter().enumerate() {
                for (i, (&s, b)) in layer.energy.iter().zip(&layer.bounds).enumerate() {
                    let k = 24 * t * j + i;
                    a[k] = u16::try_from(s - b.left).expect("checked lower distance");
                    a[half + k] = u16::try_from(b.right - s).expect("checked upper distance");
                }
            }
            a
        });
        let stage = 10000 + 32 * block as u32;
        let (x, claim, root, _) = product_tree(
            ch,
            stage,
            (2 * half).ilog2() as usize,
            z,
            leaves.as_deref(),
            q.d.weighted,
        )?;
        acc[block] *= root;
        let mix: E = ext_challenge(ch, site(stage + 30, 0))?;
        books[len * block].goal += mix * (z - claim);
        let (time, head) = x.split_at(t.ilog2() as usize);
        let a = sc::equality(time);
        let w = sc::equality(head);
        for (j, layer) in l.iter().enumerate() {
            let b = &mut books[block * len + j];
            for h in 0..24 {
                let k = 24 * j + h;
                let low = mix * w[k];
                let high = mix * w[half / t + k];
                for (i, &u) in a.iter().enumerate() {
                    let bound = layer.bounds[h * t + i];
                    b.energy(h, (low - high) * u, u * (low * el(bound.left) - high * el(bound.right)));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn edges_and_gaps() {
        let check = |s: i64| {
            let mut wire = vec![];
            let c = code(s);
            write(&mut wire, c);
            assert_eq!(wire.len(), if c >= ESC { 8 } else { 3 });
            let mut src = wire.as_slice();
            let b = read(&mut src).unwrap();
            assert!(src.is_empty() && b.left <= s && s <= b.right && b.right - b.left <= 65535);
            for x in [b.left, s, b.right] {
                assert_eq!(code(x), c);
                assert_eq!(scale(x).unwrap(), b.sigma);
            }
            if b.left > 0 {
                assert_ne!(code(b.left - 1), c)
            }
            if b.right < 1 << 53 {
                assert_ne!(code(b.right + 1), c)
            }
        };
        for i in 0..=53 {
            let x = 1i64 << i;
            for s in [x - 1, x, (x + 1).min(1 << 53)] {
                check(s)
            }
        }
        let mut seed = 99u64;
        for _ in 0..50000 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            check((seed >> 11) as i64);
        }
        assert!(decode(64).is_err());
        assert!(decode(code(1 << 53) + 1).is_err());
        assert!(read(&mut &[255, 255, 255, 65, 0, 0, 0, 0][..]).is_err());
        assert!(read(&mut &[255, 255, 255][..]).is_err());
    }
}
