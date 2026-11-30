use super::Metal;

#[test]
fn replay_multibyte_fold_nonce() {
    let gpu = Metal::new().unwrap();
    let key = gpu.prepare_akita_root(13, 2, [7; 32]).unwrap();
    let committed = key.commit_resident(&[16; 1024]).unwrap();
    let point = [3u128; 13];
    let opening = committed
        .open_at(&gpu.upload(&point).unwrap(), b"retry", 130)
        .unwrap();
    assert_eq!(opening.fold_nonce, 130);
    let mut proof = opening.root_prefix();
    let reduce = |bytes: &[u8]| {
        crate::reduce_root_range(
            [7; 32],
            b"retry",
            &committed.payload(),
            &point,
            &opening.values,
            bytes,
        )
    };
    reduce(&proof).unwrap();
    let mut at = 256;
    while proof[at] >= 128 {
        at += 1;
    }
    at += 1;
    assert_eq!(&proof[at..at + 2], &[130, 1]);
    proof[at + 1] = 32;
    assert_eq!(
        reduce(&proof).unwrap_err(),
        "fold response nonce out of range"
    );
}
