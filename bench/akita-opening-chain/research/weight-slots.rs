// Use the original scalar catalog to check complete-block ownership of each selected column.
use akita_config::{policy_of, proof_optimized::fp64::Dense, TrustedScheduleCatalog};
use akita_params::{ChunkedWitnessCfg, PolynomialGroupLayout, ScheduleLookupKey};
use akita_schedules::expanded_schedule_proof_bound;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let chunks = ChunkedWitnessCfg::default_non_chunked();
    let policy = policy_of::<Dense>(chunks);
    let cat = TrustedScheduleCatalog::<Dense>::from_artifact_bytes(
        &std::fs::read("artifacts/schedules/fp64_dense.aks")?,
        chunks,
    )?;
    println!("log_n,slots,D_A,P,blocks,blocks_per_slot,inner_digits,D_B,B_rank,B_slices,B_digits,B_cols_per_block,raw_bytes_per_slot,raw_stack_bytes,inner_bytes_per_slot,root_next_coeffs,all_nonterminal_outputs,proof_bound");
    for n in [26, 28, 29, 30] {
        let k = 1usize << (n - 22);
        let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(n));
        let row = cat.resolve_key(&key)?;
        let p = row.profiles().final_group;
        p.outer_compression_plan()?;
        let s = row.schedule();
        let a = p.inner.matrix;
        let b = p.outer.matrix;
        let g = p.derive_slice_geometry()?;
        let (d, positions, blocks) = (
            a.ring_dimension(),
            p.blocks.positions_per_block,
            p.blocks.live_blocks,
        );
        assert_eq!(d * positions * blocks, 1usize << n);
        assert_eq!(blocks % k, 0);
        let count = blocks / k;
        assert_eq!(d * positions * count, 1 << 22);
        let cols = g.ring_elements_per_block_per_polynomial();
        let mut seen = std::collections::BTreeSet::new();
        for slot in 0..k {
            let (slice, _) = g.block_coordinates(slot * count)?;
            for block in slot * count..(slot + 1) * count {
                let (idx, local) = g.block_coordinates(block)?;
                assert_eq!(slice, idx);
                for col in local * cols..(local + 1) * cols {
                    assert!(col < b.input_width() && seen.insert((idx, col)));
                }
            }
        }
        assert_eq!(seen.len(), g.logical_input_width());
        let total = s.root.output_witness_len
            + s.recursive_folds
                .iter()
                .map(|r| r.output_witness_len)
                .sum::<usize>();
        println!(
            "{n},{k},{d},{positions},{blocks},{count},{},{},{},{},{},{cols},{},{},{},{},{total},{}",
            p.inner.digits.num_digits,
            b.ring_dimension(),
            b.output_rank(),
            p.outer_slice_count.get(),
            p.outer.digits.num_digits,
            8 * b.output_rank() * b.ring_dimension(),
            8 * g.complete_source_coefficients(b.output_rank())?,
            8 * d * a.output_rank() * count,
            s.root.output_witness_len,
            expanded_schedule_proof_bound(&key, s, &policy)?
        );
    }
    Ok(())
}
