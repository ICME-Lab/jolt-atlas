// I0516. Byte buckets for all 128 half-sign responses and their transpose.
use akita_transcript::{ProtocolContextRecord, ProtocolMessageKind};
fn supports(ch: &mut impl ProofChannel, c: Shape) -> Result<Vec<u8>> {
    let size = 16 * 2 * S * K * c.blocks();
    ch.context(ProtocolContextRecord::new(
        site(1, 0).to_bytes(),
        ProtocolMessageKind::Challenge as u32,
        0,
        0,
        size as u64,
    ));
    Ok(ch.challenge_message(size, |x| Ok(x.to_vec()))?)
}
// Order supports by stage, channel, physical time block, X or Y.
fn answers(p: &Input, w: &Witness, support: &[u8], parity: &[u8]) -> Result<(Vec<u8>, i64)> {
    let c = p.c;
    let m = c.lanes();
    let split = (0..16)
        .into_par_iter()
        .map(|chunk| {
            let mut bucket = vec![0i64; 256 * m];
            for i in 0..S * K {
                for k in 0..2 {
                    let loc = p.flat(i, k);
                    let low = &w.cols[loc / K][loc % K * c.t..][..c.t];
                    let h = p.hi(i, k);
                    for b in 0..c.blocks() {
                        let key = support[16 * (2 * (i * c.blocks() + b) + k) + chunk] as usize;
                        let dest = &mut bucket[key * m..][..m];
                        let a = &low[b * m..][..m];
                        if h == UNKNOWN {
                            for (d, &v) in dest.iter_mut().zip(a) {
                                *d += v as i64
                            }
                        } else {
                            let q = &w.cols[c.cols() * S + h / K][h % K * c.t + b * m..][..m];
                            for j in 0..m {
                                dest[j] += a[j] as i64 + B * (q[j] as i64)
                            }
                        }
                    }
                }
            }
            let mut out = vec![0i64; 8 * m];
            for bit in 0..8 {
                let (left, right) = bucket.split_at_mut(m << (7 - bit));
                let bitout = &mut out[(7 - bit) * m..][..m];
                for v in right[..left.len()].chunks_exact(m) {
                    for j in 0..m {
                        bitout[j] += v[j]
                    }
                }
                for (l, &r) in left.iter_mut().zip(right.iter()) {
                    *l += r
                }
            }
            for a in out.chunks_exact_mut(m) {
                for j in 0..m {
                    let b = ((parity[j / 8] >> (j % 8)) & 1) as i64;
                    let d = bucket[j] + b;
                    assert_eq!(d % 2, 0);
                    a[j] -= d / 2;
                }
            }
            out
        })
        .collect::<Vec<_>>();
    let peak = split.iter().flatten().map(|x| x.abs()).max().unwrap();
    let response = if peak <= CAP {
        split
            .iter()
            .flatten()
            .flat_map(|&x| (x as i32).to_le_bytes())
            .collect()
    } else {
        vec![]
    };
    Ok((response, peak))
}
fn parse_answers(c: Shape, v: &[u8]) -> Result<Vec<i64>> {
    if v.len() != if c.direct { 0 } else { 4 * c.lanes() * NOS } {
        return Err("answers length".into());
    }
    let z = v
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| i32::from_le_bytes(*w) as i64)
        .collect::<Vec<_>>();
    if z.iter().any(|x| x.abs() > CAP) {
        return Err("answer magnitude".into());
    }
    Ok(z)
}
fn transpose(bits: &[u8], w: &[E]) -> Vec<[E; 2]> {
    let mut table = vec![[E::zero(); 256]; 16];
    for i in 0..16 {
        let a = &mut table[i];
        for b in 0..8 {
            let h = w[i * 8 + b];
            for j in 0..1 << b {
                a[j + (1 << b)] = a[j] + h;
                a[j] -= h;
            }
        }
    }
    bits.par_chunks_exact(32)
        .with_min_len(2048)
        .map(|bytes| {
            std::array::from_fn(|k| {
                (0..16).fold(E::zero(), |z, i| z + table[i][bytes[16 * k + i] as usize])
            })
        })
        .collect()
}
fn join(
    ch: &mut impl ProofChannel,
    claim: &mut E,
    bits: &[u8],
    z: &[i64],
    p: &[u8],
    point: &[E],
) -> Result<Vec<[E; 2]>> {
    let lane = sc::equality(point);
    let weights = ext_challenges::<E, _>(ch, site(180, 0), NOS)?;
    let m = lane.len();
    let offset = (0..m).fold(E::zero(), |v, j| {
        v + scale(lane[j], ((p[j / 8] >> (j % 8)) & 1) as i64)
    });
    for (u, &w) in weights.iter().enumerate() {
        let resp = (0..m).fold(E::zero(), |v, j| v + scale(lane[j], z[u * m + j]));
        *claim += w * (resp + resp + offset);
    }
    Ok(transpose(bits, &weights))
}
