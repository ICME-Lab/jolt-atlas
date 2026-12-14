//! I0157. Offline experiment on already verified side files. No change to
//! the transcript or trusted parser. Each table starts with an active
//! channel count. The list for one value uses positions or a bitset.
use akita_config::proof_optimized::fp64::{ExtensionField as E, Field as F};
use jolt_field::{Ring, Zero};
use std::{collections::BTreeMap, env, fs, hint::black_box, time::Instant};

const ZERO: u8 = 128;
struct Column {
    index: usize,
    default: u8,
    groups: BTreeMap<u8, Vec<u16>>,
}
type Plane = Vec<Column>;

fn group(raw: &[u32], t: usize, width: usize, majority: bool) -> Plane {
    let mut channels: BTreeMap<usize, BTreeMap<u8, Vec<u16>>> = BTreeMap::new();
    for &w in raw {
        let p = (w >> 8) as usize;
        let value = w as u8;
        assert!(p < t * width && value != 0 && value != ZERO);
        channels
            .entry(p % width)
            .or_default()
            .entry(value)
            .or_default()
            .push((p / width) as u16);
    }
    channels
        .into_iter()
        .map(|(index, mut groups)| {
            let mut default = ZERO;
            if majority {
                if let Some((&v, _)) = groups.iter().find(|(_, r)| 2 * r.len() > t) {
                    default = v;
                    // Allocate a mask only for a column with more than T/2
                    // nonzeros. Explicit zeros must override the new default.
                    let mut seen = vec![false; t];
                    for &r in groups.values().flatten() {
                        seen[r as usize] = true
                    }
                    let zero = (0..t).filter(|&i| !seen[i]).map(|i| i as u16).collect::<Vec<_>>();
                    if !zero.is_empty() {
                        groups.insert(ZERO, zero);
                    }
                    groups.remove(&v);
                }
            }
            Column { index, default, groups }
        })
        .collect()
}

fn push(v: &mut Vec<u8>, x: usize) {
    v.extend_from_slice(&u16::try_from(x).unwrap().to_le_bytes());
}
fn emit(v: &mut Vec<u8>, t: usize, plane: &Plane) {
    push(v, plane.len());
    for c in plane {
        push(v, c.index);
        v.extend([c.default, c.groups.len() as u8]);
        for (&a, list) in &c.groups {
            v.push(a);
            push(v, list.len());
            if 2 * list.len() <= t / 8 {
                for &r in list {
                    push(v, r as usize);
                }
            } else {
                let start = v.len();
                v.resize(start + t / 8, 0);
                for &r in list {
                    v[start + r as usize / 8] |= 1 << (r % 8);
                }
            }
        }
    }
}
fn take<'a>(src: &mut &'a [u8], n: usize) -> &'a [u8] {
    let (a, b) = src.split_at(n);
    *src = b;
    a
}
fn short(src: &mut &[u8]) -> usize {
    u16::from_le_bytes(take(src, 2).try_into().unwrap()) as usize
}

fn restore(src: &mut &[u8], t: usize, width: usize, dst: &mut Vec<u8>) {
    let mut records = vec![];
    for _ in 0..short(src) {
        let col = short(src);
        let d = take(src, 1)[0];
        assert!(col < width && d != 0);
        let mut column = if d == ZERO { vec![] } else { vec![d; t] };
        let encode = |i: usize, a: u8| (((i * width + col) as u32) << 8) | u32::from(a);
        for _ in 0..take(src, 1)[0] {
            let a = take(src, 1)[0];
            let n = short(src);
            assert!(a != 0 && a != d && n <= t);
            let mut add = |i: usize| {
                assert!(i < t);
                if d == ZERO {
                    records.push(encode(i, a))
                } else {
                    column[i] = a
                }
            };
            if 2 * n <= t / 8 {
                for _ in 0..n {
                    add(short(src));
                }
            } else {
                let mut count = 0;
                for (k, &byte) in take(src, t / 8).iter().enumerate() {
                    let mut b = byte;
                    while b != 0 {
                        add(8 * k + b.trailing_zeros() as usize);
                        b &= b - 1;
                        count += 1;
                    }
                }
                assert_eq!(count, n);
            }
        }
        for (i, a) in column.into_iter().enumerate() {
            if a != ZERO {
                records.push(encode(i, a));
            }
        }
    }
    records.sort_unstable();
    dst.extend_from_slice(&(records.len() as u32).to_le_bytes());
    for x in records {
        dst.extend_from_slice(&x.to_le_bytes());
    }
}

fn map_planes(mut src: &[u8], state: bool, mode: &str, t: usize, mut step: impl FnMut(&mut &[u8], &mut Vec<u8>)) -> Vec<u8> {
    let tables = if state {
        1
    } else if t == 1024 {
        5
    } else {
        2
    };
    let header = match mode {
        "count-state" => 0,
        "counts" => 8192,
        _ => tables * 65536 * 4,
    };
    let mut out = take(&mut src, header).to_vec();
    for _ in 0..if state { 57 } else { 28 } {
        if state {
            out.extend_from_slice(take(&mut src, 8 * t));
        } else {
            for _ in 0..if matches!(mode,"rows"|"selected"|"counts") { 0 } else { 24 * t } {
                let label = take(&mut src, 3);
                out.extend_from_slice(label);
                if label == [255; 3] {
                    out.extend_from_slice(take(&mut src, 5));
                }
            }
            if !matches!(mode, "selected" | "counts") {
                out.extend_from_slice(take(&mut src, 32 * t));
            }
        }
        for _ in 0..if state { 2 } else { 120 } {
            step(&mut src, &mut out);
        }
    }
    // Preserve the fixed commitment and any cover-specific head.
    out.extend_from_slice(src);
    out
}

fn scale(v: i64) -> E {
    let w = F::from_u64(v.unsigned_abs() << 16);
    E::new(if v < 0 { -w } else { w }, F::zero())
}
fn direct(a: &[u32], time: &[E], col: &[E]) -> E {
    a.iter().fold(E::zero(), |s, &w| {
        let i = (w >> 8) as usize;
        s + scale(i64::from(w as u8) - 128) * time[i / col.len()] * col[i % col.len()]
    })
}
fn grouped(p: &Plane, time: &[E], col: &[E], mass: E) -> E {
    p.iter().fold(E::zero(), |s, c| {
        let d = i64::from(c.default);
        let mut x = if c.default == ZERO {
            E::zero()
        } else {
            scale(d - 128) * mass
        };
        for (&a, rows) in &c.groups {
            let weight = rows.iter().fold(E::zero(), |t, &i| t + time[i as usize]);
            x += scale(i64::from(a) - d) * weight;
        }
        s + col[c.index] * x
    })
}

fn main() {
    let args = env::args().collect::<Vec<_>>();
    let t: usize = args[1].parse().unwrap();
    assert!(matches!(t, 64 | 256 | 1024));
    let state = matches!(args[2].as_str(), "state" | "count-state");
    let mode = &args[2];
    let width = if state { 1024 } else { 128 };
    let bytes = fs::read(&args[3]).unwrap();
    let majority = match args[4].as_str() {
        "restore" => {
            let start = Instant::now();
            let old = map_planes(&bytes, state, mode, t, |src, dst| restore(src, t, width, dst));
            println!("{}", start.elapsed().as_nanos());
            return fs::write(&args[5], old).unwrap();
        }
        "majority" => true,
        "zero" => false,
        _ => unreachable!(),
    };
    let mut tables = vec![];
    let mut events = 0;
    let mut active = 0;
    let mut defaults = 0;
    let mut classes = 0;
    let mut exceptions = 0;
    let mut zeros = 0;
    let start = Instant::now();
    let out = map_planes(&bytes, state, mode, t, |src, dst| {
        let n = u32::from_le_bytes(take(src, 4).try_into().unwrap()) as usize;
        let raw = take(src, 4 * n)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|a| u32::from_le_bytes(*a))
            .collect::<Vec<_>>();
        let plane = group(&raw, t, width, majority);
        emit(dst, t, &plane);
        tables.push((raw, plane));
    });
    let build = start.elapsed().as_nanos();
    for (raw, p) in &tables {
        events += raw.len();
        active += p.len();
        for c in p {
            defaults += usize::from(c.default != ZERO);
            classes += c.groups.len();
            exceptions += c.groups.values().map(Vec::len).sum::<usize>();
            zeros += c.groups.get(&ZERO).map_or(0, Vec::len);
        }
    }
    assert!(exceptions + defaults <= events);
    let mut direct_ns = 0;
    let mut grouped_ns = 0;
    for seed in [317u64, 4789] {
        // Deterministic field probes, independent of the proof transcript.
        let draw = |i: usize| {
            let k = (i as u64 + seed).wrapping_mul(0x9e3779b97f4a7c15);
            E::new(F::from_u64(k), F::from_u64(k.wrapping_mul(k).rotate_left(31)))
        };
        let mut time = (0..t).map(draw).collect::<Vec<_>>();
        if seed == 4789 {
            time[t / 2..].fill(E::zero());
        }
        let mass = time.iter().fold(E::zero(), |s, &w| s + w);
        let col = (t..t + width).map(draw).collect::<Vec<_>>();
        let start = Instant::now();
        let old = tables
            .iter()
            .map(|(a, _)| direct(black_box(a), &time, &col))
            .collect::<Vec<_>>();
        direct_ns += start.elapsed().as_nanos();
        let start = Instant::now();
        let new = tables
            .iter()
            .map(|(_, p)| grouped(black_box(p), &time, &col, mass))
            .collect::<Vec<_>>();
        grouped_ns += start.elapsed().as_nanos();
        assert_eq!(old, new);
    }
    fs::write(&args[5], out).unwrap();
    println!(
        "{},{events},{active},{defaults},{classes},{exceptions},{zeros},{build},{direct_ns},{grouped_ns}",
        tables.len()
    );
}
