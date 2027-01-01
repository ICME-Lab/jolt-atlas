//! Check the implicit states' ladder and the posted exact candidates before
//! any evaluation point is sampled. Arithmetic here is over the integers.
use crate::{
    check,
    model::*,
    policy::{choose, Policy, Report, Request},
    wire::Wire,
    Result,
};
use std::cmp::Reverse;
pub struct Direction {
    pub d: i64,
    pub a: i64,
    pub norm: i64,
    pub cross: i64,
    pub improve: i64,
    pub alpha: i64,
    pub beta: i64,
    pub cap: i64,
    pub bank: Option<usize>,
    pub jumps: Vec<(usize, i64)>,
}
impl Direction {
    fn read(io: &mut Wire, stage: usize, banks: &mut usize) -> Result<Self> {
        let k = io.u8()?;
        let c = io.u32()? as i64;
        check(k <= 24 && c <= BASE, "ladder band")?;
        let m = 1i64 << k;
        let (d, a) = if k == 0 {
            check(c == 0, "base index")?;
            (BASE, 0)
        } else {
            let step = m - 1;
            let left = m * BASE / 2;
            let first = (left - BASE + step - 1) / step + 1;
            check((first..=BASE).contains(&c), "band index")?;
            let d = BASE + step * c;
            check(d < 1 << 40, "state scale")?;
            (d, if c == first { left } else { d - step })
        };
        let (alpha, beta, cap, bank) = if k <= 20 {
            (1, c.max(1), m, None)
        } else {
            let slot = *banks;
            *banks += 1;
            check(slot < 2 * T, "normalization bank")?;
            let t = m / RAD;
            (t * c, 1, BASE + (t - 1) * c, Some(slot))
        };
        let norm = io.u32()? as i64;
        let cross = io.i64()?;
        let improve = io.i64()?;
        let large = stage & 1 == 0;
        check(
            norm <= if large { 2686977279 } else { 168428799 }
                && cross.unsigned_abs() < (1 << 61)
                && improve.unsigned_abs() < (1 << 54),
            "moment lift",
        )?;
        let target = H as i128 * if large { 1024 * 1024 } else { 256 * 256 };
        let eps = (H as i128 * 4295) << 48;
        let (n, r, p, h) = (norm as i128, cross as i128, d as i128, a as i128);
        check(
            p * p * (n - target) + 2 * p * r + eps <= 0,
            "direction crossing",
        )?;
        check(
            h == 0 || 2 * h * (p * n + r) - h * h * (n + target) + eps + h * improve as i128 > 0,
            "predecessor crossing",
        )?;
        let count = io.u8()? as usize;
        check(
            count <= 64 && (count == 0 || a != 0) && (count != 0 || improve == 0),
            "jump count",
        )?;
        check(
            !(8..=20).contains(&k)
                || c == (m * BASE / 2 - BASE + m - 2) / (m - 1) + 1
                || count != 0,
            "redundant fallback",
        )?;
        Ok(Self {
            d,
            a,
            norm,
            cross,
            improve,
            alpha,
            beta,
            cap,
            bank,
            jumps: vec![(0, 0); count],
        })
    }
    fn fill(&mut self, io: &mut Wire) -> Result<()> {
        let mut lo = 0;
        for p in &mut self.jumps {
            let i = io.u16()? as usize;
            let j = io.u8()? as i8 as i64;
            check(
                (lo..H).contains(&i) && (1..=2).contains(&j.abs()),
                "predecessor jump",
            )?;
            lo = i + 1;
            *p = (i, j);
        }
        Ok(())
    }
}
#[derive(Default)]
pub struct Screen {
    pub cut: i64,
    pub step: i64,
    pub e: i64,
    pub norm: i64,
    pub error: i64,
    pub entries: Vec<(usize, i64)>,
}
pub struct Advice {
    pub ones: [u32; 32],
    pub trace: Vec<u8>,
    pub dirs: Vec<(usize, Direction)>,
    pub edits: [Vec<(usize, usize, i64)>; ST],
    pub screens: Vec<Screen>,
    pub ids: Vec<usize>,
    pub first: usize,
    pub end: usize,
    pub report: Report,
}
impl Advice {
    pub fn read(io: &mut Wire, request: &Request) -> Result<Self> {
        let size = io.u32()? as usize;
        check(size <= 64 << 20, "public size")?;
        let trace = io.bytes(256)?.to_vec();
        let outside = io.u32()? as usize;
        let changes = io.u32()? as usize;
        check(
            outside <= ST * T && changes <= 2 * ST * T,
            "direction counts",
        )?;
        let mut ones = [0u32; 32];
        let mut total = 0u64;
        for (j, v) in ones.iter_mut().enumerate() {
            *v = io.u32()?;
            check(*v <= (BASE + RAD) as u32, "column capacity")?;
            total += u64::from(*v) << j;
        }
        check(total == 1 << 31, "column mass")?;
        let mut banks = 0;
        let mut next = 0;
        let mut dirs = Vec::with_capacity(outside);
        for _ in 0..outside {
            let u = io.u32()? as usize;
            check((next..ST * T).contains(&u), "fallback order")?;
            dirs.push((u, Direction::read(io, u / T, &mut banks)?));
            next = u + 1;
        }
        for (_, d) in &mut dirs {
            d.fill(io)?
        }
        let mut edits: [Vec<(usize, usize, i64)>; ST] = std::array::from_fn(|_| Vec::new());
        let mut prev = None;
        let mut run = 0;
        for _ in 0..changes {
            let rec = io.u32()? as usize;
            let u = rec & ((1 << 17) - 1);
            let j = (rec >> 17) & 4095;
            check(
                rec >> 30 == 0 && u < ST * T && j < H && prev.is_none_or(|p| p < (u, j)),
                "height edit",
            )?;
            run = if prev.is_some_and(|p: (usize, usize)| p.0 == u) {
                run + 1
            } else {
                1
            };
            check(run <= 2, "height edit count")?;
            edits[u / T].push((u % T, j, if rec >> 29 != 0 { -BASE } else { BASE }));
            prev = Some((u, j));
        }
        let first = request.prompt.len() - 1;
        let end = request.live();
        let keep = if request.policy == Policy::Greedy {
            1
        } else {
            20
        };
        let mut screens: Vec<Screen> = (0..T).map(|_| Screen::default()).collect();
        let mut used = 0;
        for s in &mut screens[first..end] {
            let step = i64::from(io.u16()?) * 8192;
            let e = i64::from(io.u8()?);
            let norm = io.u32()? as i64;
            let error = io.i64()?;
            let count = io.u32()? as usize;
            check(
                (8192..=8192 * 256).contains(&step) && e <= 26,
                "screen scale",
            )?;
            let cap = 32767i64.min((4294967295 - 517540608) / step);
            check(
                norm <= cap * cap && (0..=(step * e).pow(2)).contains(&error),
                "coarse projection",
            )?;
            used += count;
            check(
                (keep..=V).contains(&count) && used <= 1 << 19,
                "exact list length",
            )?;
            *s = Screen {
                cut: 0,
                step,
                e,
                norm,
                error,
                entries: vec![(0, 0); count],
            };
        }
        let mut predictions = Vec::with_capacity(end - first);
        for (pos, s) in screens[first..end].iter_mut().enumerate() {
            let mut lo = 0;
            let mut leaders = Vec::with_capacity(s.entries.len());
            for slot in &mut s.entries {
                let id = io.u32()? as usize;
                let raw = io.i64()?;
                check(
                    (lo..V).contains(&id) && raw.unsigned_abs() <= 6575 * 517540608u64,
                    "exact edge",
                )?;
                *slot = (id, raw);
                lo = id + 1;
                let score = (raw + UNIT / 2) >> 22;
                leaders.push((id as u32, score as i32));
            }
            leaders.sort_unstable_by_key(|&(i, v)| (Reverse(v), i));
            s.cut = i64::from(leaders[keep - 1].1) * UNIT - UNIT / 2 - 1;
            predictions.push(choose(request.policy, pos, &leaders[..keep]));
        }
        check(size == io.position(), "inconsistent header")?;
        let mut ids: Vec<usize> = request.ids().map(|x| x as usize).collect();
        ids.resize(T, 0);
        Ok(Self {
            ones,
            trace,
            dirs,
            edits,
            screens,
            ids,
            first,
            end,
            report: request.report(predictions)?,
        })
    }
}
