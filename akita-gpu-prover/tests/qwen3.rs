use super::*;

#[test]
#[ignore = "requires the pinned Qwen3-0.6B BF16 checkpoint"]
fn qwen3_matches_independent_fixed_point_forward() {
    let path = std::env::var_os("QWEN3_CHECKPOINT").expect("set QWEN3_CHECKPOINT");
    let metal = Metal::new().unwrap();
    let model = Qwen3::load(&metal, std::path::Path::new(&path)).unwrap();
    let tokens = [
        151644, 8948, 198, 2610, 525, 264, 11190, 18328, 13, 151645, 198, 151644, 872, 198, 3923,
        279, 3410, 4723, 304, 279, 21437, 13, 151645, 198, 151644, 77091, 198, 151667, 271, 151668,
        271, 32,
    ];
    let trace = model.trace(&tokens, &[7, 31]).unwrap();
    assert_eq!(trace.selected, [198, 3974]);
    let bytes: Vec<_> = trace
        .residuals
        .iter()
        .flat_map(|buf| buf.read().into_iter().flat_map(u32::to_le_bytes))
        .collect();
    // SHA3 of the embedding and all layer outputs from the independent
    // NumPy evaluation of the stated Q14 equations on checkpoint c1899de.
    assert_eq!(
        sha3_digest(&bytes),
        [
            0x30, 0xe1, 0x34, 0x3d, 0x2b, 0x77, 0x44, 0xf9, 0x71, 0x0b, 0x12, 0xb5, 0x8e, 0x78,
            0x41, 0x1e, 0xdc, 0xaa, 0x52, 0x75, 0x53, 0x04, 0x2f, 0x5c, 0x3e, 0x25, 0x55, 0xbf,
            0x4b, 0xdd, 0x06, 0x16,
        ]
    );
    let prefix = model.trace(&tokens[..8], &[7]).unwrap();
    assert_eq!(prefix.selected, [198]);
    for (short, long) in prefix.residuals.iter().zip(&trace.residuals) {
        assert_eq!(short.read(), long.read()[..8 * QWEN_WIDTH]);
    }
}
