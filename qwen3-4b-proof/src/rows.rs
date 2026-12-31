//! I0730. One cubic reduction over time and stage. The public row
//! polynomials factor over the two axes up to sorted sparse corrections.
use crate::{
    check,
    lead::Advice,
    linear::{sum, Linear},
    model::*,
    prefix::Prefix,
    ranges::Ranges,
    wire::{dot, eq, eq_at, num, scale, Wire},
    Result,
};
use jolt_field::{Field, One, Zero};
use qwen3_akita::E;

const M24: i64 = 1 << 24;
const EPS: i64 = (H as i64 * 4295) << 24;
const HALF: i64 = 9223372036854775779;
const N: usize = 47;
const TERMS: usize = 32;

fn polynomial(x: &[E; N], z: E, rho: E, eta: E, k: &[E]) -> E {
    let mut test = E::zero();
    let mut select = E::zero();
    let mut m = E::zero();
    let mut first = E::zero();
    for (i, &v) in x[..13].iter().enumerate() {
        let w = 1i64 << (8 + i);
        select += v;
        m += scale(v, w);
        first += scale(v, 1 + (w * BASE / 2 - BASE + w - 2) / (w - 1));
        test += k[i] * v * (v - E::one());
    }
    let [j, gap, q, d, inv, slack, v, w, h, l, y, r, h1, l1, y1, r1, ch, lh, lc, regular, beta, out, half, tr_alpha, tr, tr_sc, tr_dc, add, b, axis, probe, target, cap, live] =
        <[E; 34]>::try_from(&x[13..]).unwrap();
    let step = m - regular;
    let c = j + regular;
    let bit = c - scale(q, 2);
    let a = d - step;
    let n = cap - slack;
    let upper = scale(h, M24) + l;
    let lower = scale(h1, M24) + l1;
    let zero = j + q + slack + v + w + h + l + h1 + l1;
    let tests = [
        select - regular,
        j - first - gap,
        d - scale(regular, BASE) - c * step,
        bit * (bit - E::one()),
        inv * (beta + c) - live,
        d * h + y - scale(regular, EPS),
        d * l - scale(y, M24) - r,
        a * h1 + y1 - scale(regular, EPS),
        scale(y1, M24) - a * l1 - r1 - regular,
        v + w - step * (n + target) - lower + upper,
        (E::one() - regular) * zero,
    ];
    test += dot(&k[13..], &tests);
    let cross = scale(d * (target - n) - upper - v, HALF);
    let floor = scale(d - c, HALF) + q + half;
    probe * test
        + b * (cross + z * n)
        + add * m
        + inv * (tr * z * lh + tr_alpha * lc - tr_sc * floor - tr_dc)
        - axis * (rho * b + eta * (d + out - z)) * ch
}

fn transpose(tags: &[E]) -> [E; 56] {
    let mut w = [E::zero(); 56];
    w[..16].copy_from_slice(&tags[..16]);
    let mut set = |start: usize, idx: usize, wt: &[i64]| {
        for (i, &s) in wt.iter().enumerate() {
            w[start + i] = scale(tags[idx], s);
        }
    };
    set(16, 16, &[1, BASE, 1 << 32]);
    set(19, 17, &[1, BASE, 1 << 32, 1 << 48]);
    set(23, 18, &[1, 1024]);
    for i in 0..2 {
        set(25 + 4 * i, 19 + i, &[1, BASE, 1 << 32, 1 << 44]);
        for j in 0..2 {
            set(33 + i * 10 + 2 * j, 21 + i * 4 + j, &[1, 511]);
            set(37 + i * 10 + 3 * j, 23 + i * 4 + j, &[1, BASE, 1 << 20]);
        }
    }
    w
}
pub fn read(
    io: &mut Wire,
    f: &mut Linear,
    a: &Advice,
    r: &Ranges,
    p: &Prefix,
    eta: E,
) -> Result<()> {
    let tests = io.draw(41);
    let total = io.field()?;
    f.goal += total;
    let (point, final_claim) = io.reduce(total, 17, 3)?;
    let mut x = [E::zero(); N];
    io.fields(&mut x[..TERMS])?;
    let tags = io.draw(TERMS);
    let time = eq(&point[..10]);
    let stage = eq(&point[10..]);
    let live = sum(&stage[..ST]);
    let rt = &r.time[1];
    let tr = dot(rt, &time);
    let overlap = rt
        .iter()
        .zip(&time)
        .zip(&p.time)
        .fold(E::zero(), |s, ((&u, &v), &w)| s + u * v * w);
    x[32] = live;
    x[36] = tr * live;
    x[37] = tr * live;
    x[41] = p.b * dot(&time, &p.axis) * dot(&stage[..ST], &p.stage[..ST]);
    x[42] = dot(&time, &p.time) * dot(&stage[..ST], &p.level[..ST]);
    x[43] = eq_at(&tests[..17], &point);
    x[46] = live;
    let scale_plane = |i| r.plane[WIDE + i] + r.plane[WIDE + 365 + i];
    let energy = |s: usize| {
        if s & 1 == 0 {
            ((H as i64) << 20, 2686977279)
        } else {
            ((H as i64) << 16, 168428799)
        }
    };
    let read = p
        .channel
        .as_chunks::<K>()
        .0
        .iter()
        .map(|col| dot(col, &r.lane[1]))
        .collect::<Vec<_>>();
    for (s, &layer) in stage[..ST].iter().enumerate() {
        let coeff = std::array::from_fn::<_, 5, _>(|i| scale_plane(5 * s + i));
        let below = sum(&r.plane[WIDE + 365 + 5 * s..][..5]);
        x[38] += layer * tr * sum(&coeff);
        x[39] += layer * overlap * p.rho * p.level[s] * dot(&coeff, &read);
        x[40] += layer * tr * below;
        let (target, cap) = energy(s);
        x[44] += scale(layer, target);
        x[45] += scale(layer, cap);
        f.goal -= scale(below, RAD);
    }
    let mut bank = vec![vec![E::zero(); T]; 10];
    for (u, d) in &a.dirs {
        let (s, t) = (u / T, u % T);
        let mask = stage[s] * time[t];
        let (target, cap) = energy(s);
        x[32] -= mask;
        x[33] += scale(mask, d.beta);
        x[34] += scale(mask, d.d);
        x[35] += scale(mask, d.d / 2);
        x[36] += scale(mask * rt[t], d.alpha - 1);
        x[44] -= scale(mask, target);
        x[45] -= scale(mask, cap);
        let w = p.level[s] * p.time[t];
        let row = p.axis[t] * p.stage[s];
        let g = p.g * row;
        f.goal += p.b * row * (num(d.cross) + scale(p.z, d.norm)) + scale(g, d.improve);
        f.goal += scale(rt[t] * sum(&r.plane[WIDE + 365 + 5 * s..][..5]), d.cap);
        if let Some(m) = d.bank {
            let high = scale(-rt[t] * num(d.beta).inverse().ok_or("bank scale")?, d.alpha);
            for k in 0..5 {
                let j = m / T * 5 + k;
                let tag = r.plane[RBANK + j] * rt[m % T];
                f.goal -= scale(tag, BASE - 16);
                bank[j][m % T] = tag + scale(high * scale_plane(5 * s + k), BASE);
            }
        }
        for &(j, v) in &d.jumps {
            let h = scale(g, 2 * v);
            f.goal += scale(g, d.a * v * v) - p.rho * w * p.channel[j] * h;
            let weight = h * (num(d.d - d.a) - p.z);
            f.sparse(5 * s + j / K, t * K + j % K, weight);
            for &(tt, k, delta) in &a.edits[s] {
                if tt == t && k == j {
                    f.goal -= scale(weight, delta)
                }
            }
        }
    }
    check(
        polynomial(&x, p.z, p.rho, eta, &tests[17..]) == final_claim,
        "private direction rows",
    )?;
    for (j, t) in bank.into_iter().enumerate() {
        f.word(BANK + j, t, r.lane[1].clone())
    }

    // All three channel reads belong to the same earlier signed trace.
    f.goal += dot(&x[..TERMS], &tags);
    let lane = f.grid(&time, &r.lane[1]);
    let channel: Vec<_> = p
        .channel
        .as_chunks::<K>()
        .0
        .iter()
        .map(|v| f.grid(&time, v))
        .collect();
    for (s, &layer) in stage[..ST].iter().enumerate() {
        for (k, &id) in channel.iter().enumerate() {
            let i = 5 * s + k;
            let lambda = layer * scale_plane(i);
            f.signed(id, i, [tags[29] * layer; 4]);
            f.signed(lane, i, [tags[30] * lambda; 4]);
            f.unsigned(lane, 365 + i, [tags[31] * lambda; 4]);
        }
        for &(t, j, d) in &a.edits[s] {
            let weight =
                tags[29] * p.channel[j] + tags[30] * scale_plane(5 * s + j / K) * r.lane[1][j % K];
            f.goal -= scale(weight * layer * time[t], d);
        }
    }
    for (i, w) in transpose(&tags).as_chunks::<4>().0.iter().enumerate() {
        let mut c = vec![E::zero(); K];
        for (v, &tag) in c.as_chunks_mut::<128>().0.iter_mut().zip(w) {
            for (z, &l) in v.iter_mut().zip(&stage[..ST]) {
                *z = l * tag
            }
        }
        f.word(BAND + i, time.clone(), c);
    }
    Ok(())
}
