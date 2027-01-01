//! Independent offline registration from signed little-endian tiles.
use qwen3_akita::Group;
use sha2::{Digest, Sha256};
use std::io::{self, Read};
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let dest = PathBuf::from(std::env::args_os().nth(1).ok_or("expected output path")?);
    let mut input = io::stdin().lock();
    let group = Group::new(32, 1)?;
    let mut sha = Sha256::new();
    let mut buf = vec![0u8; 8 << 20];

    let mut words = Vec::with_capacity(1usize << 32);
    for _ in 0..1024 {
        input.read_exact(&mut buf)?;
        sha.update(&buf);
        words.extend(
            buf.as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(i16::from_le_bytes),
        );
    }
    let public = group.commit(vec![words])?.bytes();
    if public.len() != 256 {
        return Err("unexpected native root".into());
    }

    let mut record = b"AkitaQ4B-root32\0".to_vec();
    record.extend(sha.finalize());
    let mut constants = Vec::new();
    input.take(2 << 20).read_to_end(&mut constants)?;
    if constants.len() != CONSTANT_BYTES {
        return Err("wrong public data size".into());
    }
    record.extend(constants);
    record.extend(public);
    let pin: String = Sha256::digest(&record)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if pin != "7d186eb754fc37d88da405c70c0f9340747ab92f0e16c21c861bc5348563b153" {
        return Err("unrecognized 4B registration".into());
    }
    println!("{} {pin}", record.len());
    std::fs::write(dest, record)?;
    Ok(())
}
const CONSTANT_BYTES: usize = 2560 * 2
    + 36 * 48
    + 36 * 256 * 2
    + 1024 * 128 * 2
    + 131072 * 2
    + 152064 * 2
    + 54 * 8
    + 4769 * 12;
