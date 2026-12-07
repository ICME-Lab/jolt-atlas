use std::{error::Error, fs};

use common::SecurityLevel;
use field::F128;
use poly::eq_table;
use transcript::{PROTOCOL_LABEL, Proof, build_verifier};

const SESSION: [u8; 8] = *b"gkr-cuda";
const INSTANCE: [u8; 16] = *b"bitz-cuda-oracle";
const ZERO: F128 = F128::new(0, 0);
const ONE: F128 = F128::new(1, 0);

fn mix(value: u64) -> u64 {
    let value = value.wrapping_add(0x9e3779b97f4a7c15);
    let value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    let value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
    value ^ (value >> 31)
}

fn set_rows(column: usize, rows: usize) -> impl Iterator<Item = usize> {
    let words = rows / 32;
    (0..words).flat_map(move |word| {
        let mut bits = mix((column * words + word) as u64) as u32;
        std::iter::from_fn(move || {
            if bits == 0 {
                return None;
            }
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            Some(32 * word + bit)
        })
    })
}

fn verify(path: &str) -> Result<(), Box<dyn Error>> {
    let bytes = fs::read(path)?;
    let [row_bytes, column_bytes] = [
        bytes.get(..4).ok_or("missing row logarithm")?,
        bytes.get(4..8).ok_or("missing column logarithm")?,
    ];
    let t = u32::from_le_bytes(row_bytes.try_into()?) as usize;
    let s = u32::from_le_bytes(column_bytes.try_into()?) as usize;
    if !(7..=28).contains(&t) || !(7..=28).contains(&s) || !(20..=35).contains(&(t + s)) {
        return Err("invalid World BitZ shape".into());
    }
    let message_end = 8 + 16 * t * (2 * s + t + 1);
    if bytes.len() != message_end + 16 {
        return Err("incorrect GKR message length".into());
    }
    let proof = Proof {
        narg_string: bytes[8..message_end].to_vec(),
        hints: Vec::new(),
    };
    let target = F128::from_bytes(bytes[message_end..].try_into()?);

    let mut transcript = build_verifier(&SESSION, &INSTANCE, &proof);
    let point: Vec<F128> = (0..s).map(|_| transcript.verifier_message()).collect();
    let rows = 1 << t;
    let images: Vec<_> = (0..rows)
        .map(|row| F128::new(mix(2 * row as u64) | 1, mix(2 * row as u64 + 1)))
        .collect();
    let mut root = ZERO;
    for (column, weight) in eq_table(&point).into_iter().enumerate() {
        let product = set_rows(column, rows).fold(ONE, |p, row| p * images[row]);
        root += weight * product;
    }
    let (point, leaf) =
        gkr::gpgkr_verify(&mut transcript, root, &point, t, SecurityLevel::Bits100)
            .ok_or("World BitZ rejected the CUDA GKR proof")?;
    transcript.check_eof().map_err(|_| "extra GKR transcript data")?;

    let mut row_weights = eq_table(&point[s..]);
    for (weight, image) in row_weights.iter_mut().zip(images) {
        *weight *= image + ONE;
    }
    let mut expected = ZERO;
    for (column, weight) in eq_table(&point[..s]).into_iter().enumerate() {
        let row_sum = set_rows(column, rows).fold(ZERO, |sum, row| sum + row_weights[row]);
        expected += weight * row_sum;
    }
    if leaf != ONE + expected || target != expected {
        return Err("GKR leaf claim or post-GKR target disagrees with the bit table".into());
    }
    println!("World BitZ accepted the CUDA GKR proof and target");
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [mode, path] if mode == "prepare" => {
            let id = spongefish::protocol_id(format_args!("{PROTOCOL_LABEL}"));
            // Spongefish initializes SHAKE128 with the ID padded to its 168-byte rate.
            let mut prefix = [0u8; 192];
            prefix[..id.len()].copy_from_slice(&id);
            prefix[168..176].copy_from_slice(&SESSION);
            prefix[176..].copy_from_slice(&INSTANCE);
            fs::write(path, prefix)?;
            Ok(())
        }
        [mode, path] if mode == "verify" => verify(path),
        _ => Err("usage: bitz-cuda-oracle prepare PREFIX | verify PROOF".into()),
    }
}
