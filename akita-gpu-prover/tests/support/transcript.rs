use super::*;

#[test]
fn matches_akita_standalone_keccak_known_answer() {
    let mut transcript = Transcript::standalone(b"kat/session", b"kat/descriptor");
    transcript.absorb(b"public-message\0\0");
    transcript.absorb(&7u64.to_le_bytes());
    let mut extension_pool = [0; 64];
    transcript.squeeze(&mut extension_pool);
    assert_eq!(
        u32::from_le_bytes(extension_pool[..4].try_into().unwrap()),
        1538086018
    );
    let mut challenge = [0; 32];
    transcript.squeeze(&mut challenge);
    assert_eq!(
        challenge,
        [
            54, 72, 90, 56, 239, 211, 128, 30, 12, 80, 158, 176, 19, 198, 95, 96, 222, 120, 215,
            81, 16, 223, 98, 231, 87, 39, 214, 184, 63, 131, 16, 17
        ]
    );
}

#[test]
fn packed_root_order_checks_work_and_continues_the_squeeze() {
    let mut t = Transcript::standalone(b"gpu-standalone", &[17; 48]);
    t.absorb(&commitment_digest(&[12; 80], &[38; 256]));
    for coordinate in [9u128, 8, 7, 3, 4] {
        t.absorb(&coordinate.to_le_bytes());
    }
    let mut argument = vec![74; 256];
    t.absorb(&argument);
    t.work(4, &mut argument).unwrap();
    let fields = t.field_challenges(2).unwrap();
    assert_eq!(
        fields[0].to_bytes(),
        [163, 26, 128, 77, 137, 41, 222, 90, 200, 59, 35, 32, 204, 208, 70, 54]
    );
    assert_eq!(
        fields[1].to_bytes(),
        [37, 225, 112, 101, 87, 239, 194, 159, 123, 138, 50, 80, 45, 167, 244, 149]
    );

    t.absorb(&300u64.to_le_bytes());
    append_nonce(&mut argument, 300);
    t.work(5, &mut argument).unwrap();
    let mut group = [0; 56];
    let mut next = [0; 32];
    t.squeeze(&mut group);
    t.squeeze(&mut next);
    assert_eq!(&argument[256..], &[16, 172, 2, 6]);
    assert_eq!(
        group,
        [
            36, 87, 143, 110, 73, 212, 62, 163, 21, 25, 49, 135, 89, 137, 108, 94, 120, 87, 195,
            103, 131, 49, 105, 221, 32, 189, 44, 14, 176, 63, 82, 238, 29, 139, 106, 216, 83, 120,
            16, 27, 227, 167, 173, 104, 90, 67, 208, 13, 55, 184, 210, 190, 142, 21, 96, 201
        ]
    );
    assert_eq!(
        next,
        [
            249, 184, 194, 114, 177, 112, 134, 75, 139, 239, 44, 232, 55, 60, 188, 113, 136, 47,
            49, 95, 157, 16, 139, 64, 237, 167, 37, 152, 65, 39, 179, 49
        ]
    );
}
