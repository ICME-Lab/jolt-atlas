use crate::{hash::Sha3, Field, MODULUS};

const PAGE: usize = 4096;

/// Expand the q128 Akita public stream from coefficient zero in canonical wire order.
pub fn setup_prefix(seed: [u8; 32], output: &mut [[u8; 16]]) {
    let pages = output.len().div_ceil(PAGE);
    let workers = std::thread::available_parallelism().map_or(1, usize::from);
    let pages_per_worker = pages.div_ceil(workers).max(1);
    std::thread::scope(|scope| {
        for (group, chunk) in output.chunks_mut(pages_per_worker * PAGE).enumerate() {
            scope.spawn(move || {
                for (index, page) in chunk.chunks_mut(PAGE).enumerate() {
                    let number = group * pages_per_worker + index;
                    let mut modulus = [0; 32];
                    modulus[16..].copy_from_slice(&MODULUS.to_be_bytes());
                    let mut hash = Sha3::default();
                    for (label, value) in [
                        (
                            b"domain".as_slice(),
                            b"akita/commitment/public-field-stream".as_slice(),
                        ),
                        (b"derivation", b"shake256-paged-v1"),
                        (b"page_field_elements", &(PAGE as u64).to_le_bytes()),
                        (b"seed", &seed),
                        (b"field", &modulus),
                        (b"page", &(number as u64).to_le_bytes()),
                    ] {
                        for bytes in [label, value] {
                            hash.write(&(bytes.len() as u64).to_le_bytes());
                            hash.write(bytes);
                        }
                    }
                    let mut reader = hash.shake();
                    for coefficient in page {
                        loop {
                            reader.read(coefficient);
                            if Field::from_bytes(*coefficient).is_some() {
                                break;
                            }
                        }
                    }
                }
            });
        }
    });
}
