//! Independent reader of the conditional causal-tree trial.
//! The .ref file is a reference computation. It is not an authenticated input.
use jolt_field::Zero;
use qwen3_4b_proof::{
    check,
    gkr::{fraction_tree, lower},
    wire::{eq, Wire},
    Result,
};
use qwen3_akita::E;
use std::{env, fs, path::Path, time::Instant};

fn verify(n: usize, packet: &[u8], data: &[u8]) -> Result<usize> {
    check(matches!(n, 1024 | 4096 | 8192 | 16384), "width")?;
    let h = if n == 1024 {
        128
    } else {
        (1usize << 28) / (n * n / 2)
    };
    let groups = 1152 / h;
    let bits = (h * n * (n / 2)).ilog2() as usize;
    let tail = (1152 * n / 2).next_power_of_two().ilog2() as usize;
    let mut io = Wire::slab(packet, true)?;
    let mut reference = Wire::slab(data, false)?;
    let k = groups.next_power_of_two().ilog2() as usize;
    let z = io.guarded_width(false, k + 2)?[0];
    let sum = reference.field()?;
    let (total, top) = fraction_tree(&mut io, z, bits)?;
    let beta = eq(&top.x[bits - k..]);
    let (mut num, mut den) = (E::zero(), E::zero());
    for &b in &beta[..groups] {
        let (v, end) = lower(&mut io, z, top.x[..bits - k].to_vec(), bits)?;
        num += b * v[0];
        den += b * v[1];
        check(end.key == reference.field()?, "key projection")?;
        check(end.weight == reference.field()?, "weight projection")?;
    }
    for &b in &beta[groups..] {
        den += b;
    }
    check(
        num == top.weight && den == z - top.key,
        "both cell components",
    )?;
    let (v, end) = fraction_tree(&mut io, z, tail)?;
    check(end.key == reference.field()?, "diagonal key")?;
    check(end.weight == reference.field()?, "diagonal weight")?;
    check(total + v == sum, "signed slot sum")?;
    check(reference.bytes(32)? == io.slab_state(), "final digest")?;
    reference.finish()?;
    io.finish()?;
    Ok(groups + 1)
}

fn run() -> Result<()> {
    let dir = env::args().nth(1).ok_or("directory")?;
    for n in [1024, 4096, 8192, 16384] {
        let path = Path::new(&dir).join(format!("causal-{n}"));
        let mut packet = fs::read(path.with_extension("bin"))?;
        let mut reference = fs::read(path.with_extension("ref"))?;
        let start = Instant::now();
        let count = verify(n, &packet, &reference)?;
        let ms = start.elapsed().as_secs_f64() * 1000.;
        println!(
            "checked {n} {count} {} {} {ms:.3}",
            packet.len(),
            reference.len()
        );
        let mut edits = 0;
        let d = if n == 1024 { 26 } else { 28 };
        let seam = (3 + d * d + 2 * d + 3) * 16;
        for j in [
            0,
            32,
            47,
            48,
            128,
            seam,
            seam + 16,
            seam + 32,
            seam + 48,
            packet.len() / 2,
            packet.len() - 1,
        ] {
            packet[j] ^= 1;
            check(
                verify(n, &packet, &reference).is_err(),
                "accepted changed packet",
            )?;
            packet[j] ^= 1;
            edits += 1;
        }
        for j in [0, 16, 32, reference.len() - 48, reference.len() - 1] {
            reference[j] ^= 1;
            check(
                verify(n, &packet, &reference).is_err(),
                "accepted changed reference",
            )?;
            reference[j] ^= 1;
            edits += 1;
        }
        check(
            verify(n, &packet[..packet.len() - 1], &reference).is_err(),
            "truncation",
        )?;
        packet.push(0);
        check(verify(n, &packet, &reference).is_err(), "trailing")?;
        println!("edits {n} {}", edits + 2);
    }
    Ok(())
}
fn main() -> Result<()> {
    run()
}
