//! Diagnostic. Products and projections in .ref have no authenticated opening.
use jolt_field::{One, Zero};
use qwen3_4b_proof::{
    check,
    gkr::{forest, range_tree},
    wire::Wire,
    Result,
};
use qwen3_akita::{E, F};
use std::{env, fs, path::Path, time::Instant};

// Run 122 wrote s instead of s*u in its .ref triangle. Apply the
// public difference once to the comparison only. Never touch the tape.
fn orientation(n: usize, x: &[E]) -> E {
    let k = n.ilog2() as usize;
    let mut v = E::zero();
    for (&r, &c) in x[..k].iter().zip(&x[k..2 * k]) {
        v = (E::one() - r) * c + ((E::one() - r) * (E::one() - c) + r * c) * v;
    }
    v
}

fn verify(n: usize, pooled: bool, legacy: bool, packet: &[u8], data: &[u8]) -> Result<usize> {
    check(matches!(n, 1024 | 4096 | 8192 | 16384), "width")?;
    let h = (65536 / n).min((1 << 29) / (n * n));
    let groups = 1152 / h;
    let width = h / 2 * n * n;
    let column = h / 2 * n;
    let d = width.ilog2() as usize;
    let c = column.ilog2() as usize;
    let span = groups.min(i32::MAX as usize / (width + column));
    let parts = groups.div_ceil(span);
    let mut io = Wire::slab(packet, true)?;
    let mut reference = Wire::slab(data, false)?;
    let z = io.guarded(true)?[0];
    let s = io.coin();
    let delta = if legacy {
        s * (E::new(F::zero(), F::one()) - E::one())
    } else {
        E::zero()
    };
    let expected = reference.take(parts)?;
    let mut roots = vec![E::one(); parts];
    let mut j = 0;
    while j < groups {
        let batch = if pooled {
            forest(&mut io, z, 16.min(groups - j), d, c)?
        } else {
            let (a, x) = range_tree(&mut io, z, d)?;
            let (b, y) = range_tree(&mut io, z, c)?;
            vec![(a[0] * a[1] * b[0] * b[1], [x.v, y.v], x.x)]
        };
        for (root, tags, x) in batch {
            roots[j / span] *= root;
            check(
                tags[0] == reference.field()? + delta * orientation(n, &x),
                "square projection",
            )?;
            check(
                tags[1] == reference.field()? + delta,
                "extra column projection",
            )?;
            j += 1;
        }
    }
    check(roots == expected, "oriented products")?;
    check(reference.bytes(32)? == io.slab_state(), "final digest")?;
    reference.finish()?;
    io.finish()?;
    Ok(groups)
}

fn tiny(dir: &str) -> Result<()> {
    for m in [1, 2, 8, 15, 16] {
        let file = Path::new(dir).join(format!("tiny-{m}"));
        let packet = fs::read(file.with_extension("bin"))?;
        let data = fs::read(file.with_extension("ref"))?;
        let mut io = Wire::slab(&packet, true)?;
        let mut reference = Wire::slab(&data, false)?;
        for (v, [x, y], _) in forest(&mut io, E::default(), m, 9, 5)? {
            check(v == reference.field()?, "tiny roots")?;
            check(x == reference.field()?, "tiny square")?;
            check(y == reference.field()?, "tiny column")?;
        }
        check(io.slab_state() == reference.bytes(32)?, "tiny digest")?;
        io.finish()?;
        reference.finish()?;
        println!("tiny checked {m}");
    }
    Ok(())
}

fn main() -> Result<()> {
    let dir = env::args().nth(1).ok_or("directory")?;
    if env::args().nth(2).as_deref() == Some("tiny") {
        return tiny(&dir);
    }
    let legacy = env::args().nth(2).as_deref() == Some("unit-reference");
    for n in [1024usize, 4096, 8192, 16384] {
        for mode in ["direct", "forest", "cache"] {
            let path = Path::new(&dir).join(format!("{mode}-{n}"));
            let mut packet = fs::read(path.with_extension("bin"))?;
            let mut refs = fs::read(path.with_extension("ref"))?;
            let pooled = mode != "direct";
            check(
                verify(n, pooled, !legacy, &packet, &refs).is_err(),
                "opposite reference convention",
            )?;
            let start = Instant::now();
            let groups = verify(n, pooled, legacy, &packet, &refs)?;
            let ms = start.elapsed().as_secs_f64() * 1000.;
            println!(
                "checked {n} {mode} {groups} {} {} {ms:.4}",
                packet.len(),
                refs.len()
            );
            let mut edits = 0;
            for idx in [
                0,
                32,
                47,
                48,
                64,
                128,
                256,
                4096,
                packet.len() / 2,
                packet.len() - 1,
            ] {
                packet[idx] ^= 1;
                check(
                    verify(n, pooled, legacy, &packet, &refs).is_err(),
                    "packet edit",
                )?;
                packet[idx] ^= 1;
                edits += 1;
            }
            for idx in [0, 16, 32, refs.len() - 64, refs.len() - 48, refs.len() - 1] {
                refs[idx] ^= 1;
                check(
                    verify(n, pooled, legacy, &packet, &refs).is_err(),
                    "oracle edit",
                )?;
                refs[idx] ^= 1;
                edits += 1;
            }
            check(
                verify(n, !pooled, legacy, &packet, &refs).is_err(),
                "cross mode",
            )?;
            check(
                verify(n, pooled, legacy, &packet[..packet.len() - 1], &refs).is_err(),
                "truncation",
            )?;
            packet.push(0);
            check(
                verify(n, pooled, legacy, &packet, &refs).is_err(),
                "trailing packet",
            )?;
            println!("edits {n} {mode} {}", edits + 4);
        }
    }
    Ok(())
}
