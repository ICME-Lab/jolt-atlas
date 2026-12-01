use super::*;

#[test]
fn fixed_sparse_messages_match_independent_colex_vectors() {
    use crate::hash::Sha3;
    for (dimension, ones, twos, slots, width, expected) in [
        (
            64,
            7,
            9,
            13,
            78,
            [
                62, 116, 84, 131, 224, 38, 178, 70, 86, 253, 245, 49, 73, 246, 223, 69, 84, 201,
                153, 235, 122, 117, 140, 174, 21, 149, 100, 10, 69, 44, 85, 76,
            ],
        ),
        (
            64,
            0,
            16,
            3,
            64,
            [
                224, 187, 174, 249, 52, 77, 86, 39, 0, 131, 219, 55, 145, 98, 41, 78, 234, 157, 58,
                172, 236, 29, 149, 3, 199, 88, 3, 131, 48, 106, 94, 180,
            ],
        ),
        (
            128,
            17,
            12,
            11,
            149,
            [
                236, 26, 118, 133, 101, 62, 87, 71, 119, 0, 22, 236, 132, 122, 44, 101, 65, 223,
                146, 175, 121, 83, 67, 166, 15, 198, 139, 65, 30, 47, 1, 76,
            ],
        ),
        (
            64,
            1,
            0,
            7,
            7,
            [
                13, 20, 19, 223, 107, 9, 27, 85, 36, 249, 228, 111, 35, 251, 163, 189, 218, 29, 66,
                42, 21, 141, 189, 167, 137, 120, 162, 131, 115, 226, 130, 82,
            ],
        ),
        (
            128,
            0,
            128,
            2,
            128,
            [
                165, 28, 157, 233, 34, 215, 25, 29, 49, 20, 56, 75, 61, 121, 165, 182, 91, 109, 65,
                106, 50, 147, 37, 1, 72, 215, 80, 120, 123, 61, 118, 45,
            ],
        ),
    ] {
        let family = SparseFamily { ones, twos };
        let shell = family.shell(dimension).unwrap();
        assert_eq!(shell.rank_bits + shell.weight(), width);
        let bytes = family.message_len(dimension, slots).unwrap();
        let mut message = vec![0u8; bytes];
        let mut hash = Sha3::default();
        hash.write(b"Akita sparse group known-answer");
        hash.shake().read(&mut message);
        let (end, words) = shell.decode(slots, &message).unwrap();
        let mut hash = Sha3::default();
        for word in &words {
            hash.write(&word.to_le_bytes());
        }
        assert_eq!(hash.finish(), expected);
        assert_eq!(end[slots] as usize, (ones + twos) * slots);
        assert!(shell.decode(slots, &message[..bytes - 1]).is_none());
        for bit in slots * width..bytes * 8 {
            message[bit / 8] ^= 1 << (bit % 8);
        }
        assert_eq!(shell.decode(slots, &message).unwrap().1, words);
    }
    assert!(SparseFamily { ones: 128, twos: 0 }
        .message_len(1024, 1)
        .is_none());
}
