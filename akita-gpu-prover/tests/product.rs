#![cfg(target_os = "macos")]
use akita_gpu_prover::{Metal, MODULUS};

#[test]
fn parallel_and_single_group_rounds_share_one_transcript() {
    let a: Vec<_> = (0..4096u128).map(|i| MODULUS - 1 - i * i).collect();
    let b: Vec<_> = (0..4096u128).map(|i| i.pow(5) + 1).collect();
    let gpu = Metal::new().unwrap();
    let proof = gpu
        .product(&a, &b, std::array::from_fn(|i| i as u8))
        .unwrap();
    assert_eq!(proof.rounds.len(), 12);
    // Independently computed with Python integers and hashlib.sha3_256.
    assert_eq!(
        proof.digest,
        [
            154, 4, 189, 137, 25, 55, 180, 12, 239, 91, 238, 203, 167, 198, 120, 145, 5, 24, 40,
            171, 69, 250, 170, 22, 125, 166, 20, 238, 59, 180, 165, 29
        ]
    );
    assert_eq!(
        proof.evaluations,
        [
            294415201248338437839365879004183826226,
            143146810867005934908186669261939474194
        ]
    );
}
