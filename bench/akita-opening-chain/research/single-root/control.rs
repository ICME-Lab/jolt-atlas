// F1564 through F1569. The control input covers exactly one full polynomial.
use akita_challenges::{Challenges, SparseChallengeStream};
use akita_cpu_backend::CpuBackend;
use akita_params::{BasisMode, SubringCoefficientPackingGeometry};
use akita_pcs::{custom_source::*, AkitaCommitmentScheme};
use akita_types::{PreparedSubringCoefficientPackingPoint, SubringCoefficientPackingTables};
use jolt_field::{One, Ring, Zero};
use rayon::prelude::*;
use sha3::{Digest, Sha3_256};
use std::{fs, time::Instant};
type F = fp64::Field;
type E = fp64::ExtensionField;
const D: usize = 1024;
const P: usize = 32768;

fn word(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}
fn input(i: usize) -> i16 {
    (word(i as u32 ^ 0x230aa55a) % 8191) as i16 - 4095
}
fn eq(point: &[E]) -> Vec<E> {
    let mut w = vec![E::one()];
    for &r in point {
        let n = w.len();
        w.resize(2 * n, E::zero());
        for i in 0..n {
            let a = w[i] * r;
            w[i + n] = a;
            w[i] -= a;
        }
    }
    w
}
fn little(v: &[E]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| {
            x.coeffs
                .iter()
                .flat_map(|f| f.to_canonical_u64().to_le_bytes())
        })
        .collect()
}
fn digest(label: &str, bytes: &[u8]) {
    let h = Sha3_256::digest(bytes);
    print!("{label} {} ", bytes.len());
    for b in h {
        print!("{b:02x}");
    }
    println!();
}
fn control(bytes: Vec<u8>, stream: SparseChallengeStream, bounds: (u128, u128)) -> Result<()> {
    let clk = Instant::now();
    assert_eq!(bounds, (76695844, 57521883));
    assert_eq!(
        (stream.candidates(), stream.candidate_bits()),
        (373 * 32, 129)
    );
    println!(
        "limits -{} {} Linf message_bytes {}",
        bounds.0,
        bounds.1,
        stream.message_len()
    );
    let schedules = TrustedScheduleCatalog::<Signed<13>>::from_artifact_bytes(&bytes, CHUNKS)?;
    fs::write("model.akita", bytes)?;
    let setup = AkitaCommitmentScheme::<Signed<13>>::new(schedules).setup_prover(30, 373)?;
    let backend = CpuBackend::<F, E>::new(setup.expanded.clone())?;
    eprintln!("setup expanded at {:?}", clk.elapsed());
    let scalar =
        |i: u32| F::from_u64((u64::from(word(i + 991)) << 32) | u64::from(word(i + 10567)));
    let point = (0..30)
        .map(|i| E::new(scalar(i), scalar(i + 50)))
        .collect::<Vec<_>>();
    let (a, r) = point.split_at(10);
    let row = eq(a);
    let physical = [&r[..3], &r[8..15], a, &r[3..8], &r[15..]].concat();
    let prepare = |x: &[E]| {
        let geo = SubringCoefficientPackingGeometry::try_new(2, D, 128)?;
        SubringCoefficientPackingTables::<E>::new(PreparedSubringCoefficientPackingPoint::new(
            geo,
            BasisMode::Lagrange,
            1 << 20,
            P,
            30,
            x,
        )?)
    };
    let tables = prepare(&physical)?;
    let mut wrong = physical.clone();
    wrong.swap(2, 10);
    assert_ne!(tables.packing_weights(), prepare(&wrong)?.packing_weights());
    fs::write("point.bin", little(&point))?;
    fs::write("row.bin", little(&row))?;
    let src: Vec<i16> = (0..1usize << 30).into_par_iter().map(input).collect();
    assert_eq!(src.iter().copied().min(), Some(-4095));
    assert_eq!(src.iter().copied().max(), Some(4095));
    let blocks = || SignedBlocks::i16(&src, 30);
    // LLM order. Retain all 1024 natural columns of each 1024 by 1024 slab.
    let lookup = (-4095i64..=4095)
        .map(|i| {
            let x = F::from_u64(i.unsigned_abs());
            E::new(if i < 0 { -x } else { x }, F::zero())
        })
        .collect::<Vec<_>>();
    let mut v = vec![E::zero(); 1 << 20];
    v.par_chunks_mut(D).enumerate().for_each(|(s, o)| {
        for (i, &w) in row.iter().enumerate() {
            let start = (s * D + i) * D;
            for (x, &y) in o.iter_mut().zip(&src[start..start + D]) {
                *x += w * lookup[(i32::from(y) + 4095) as usize];
            }
        }
    });
    digest("projected", &little(&v));
    // Consume low u then v, leaving the ring tail j and high blocks b.
    let mut folded = (0..1usize << 20)
        .map(|i| v[(i & 7) + ((i >> 8) & 127) * 8 + ((i >> 3) & 31) * 1024 + (i >> 15) * 32768])
        .collect::<Vec<_>>();
    for (depth, &z) in r.iter().enumerate() {
        let n = folded.len() / 2;
        for j in 0..n {
            let x = folded[2 * j];
            folded[j] = x + z * (folded[2 * j + 1] - x);
        }
        folded.truncate(n);
        if depth == 7 {
            let mut coords = Vec::new();
            for chunk in folded.chunks_exact(128) {
                for c in 0..2 {
                    coords.extend(chunk.iter().map(|x| x.coeffs[c]));
                }
            }
            let got=<CpuBackend<F,E> as SubringCoefficientPackingBatchKernel<_,F,E,D>>::coefficient_packing_partials_batch(
                &backend,None,vec![blocks()?],SubringCoefficientPackingPlan{tables:&tables})?;
            assert_eq!(got.len(), 1);
            assert_eq!(got[0].as_ref(), coords.as_slice());
            coords.swap(0, 128);
            assert_ne!(got[0].as_ref(), coords.as_slice());
            digest("partials", &little(&folded));
            eprintln!("all partials matched at {:?}", clk.elapsed());
        }
    }
    digest("terminal", &little(&folded));
    // Deterministic diagnostic bytes after the partial check. No transcript claim.
    let msg = (0..)
        .flat_map(|i| word(i ^ 0xb77002df).to_le_bytes())
        .take(stream.message_len())
        .collect::<Vec<_>>();
    let sampled = stream.decode(&msg)?.ok_or("candidate rejected")?;
    let packed = Challenges::from_sparse(sampled, 32, 373)?;
    let expanded = packed.embed_subring_positions(128, 8, D)?;
    let mut offsets = Vec::new();
    for c in packed.as_slice() {
        assert_eq!((c.positions.len(), c.coeffs.len()), (31, 31));
        for (&i, &s) in c.positions.iter().zip(&c.coeffs) {
            assert!(i < 128 && s.abs() == 1);
            offsets.push((i as u8) | ((s < 0) as u8) << 7);
        }
    }
    fs::write("shifts.bin", &offsets)?;
    digest("shifts", &offsets);
    let mut z = vec![0i32; P * D];
    z.par_chunks_mut(D).enumerate().for_each(|(pos, dst)| {
        for b in 0..32 {
            let start = (b * P + pos) * D;
            let x = &src[start..start + D];
            for &c in &offsets[b * 31..b * 31 + 31] {
                let shift = 8 * usize::from(c & 127);
                let sign = if c < 128 { 1 } else { -1 };
                let (lo, hi) = dst.split_at_mut(shift);
                for (a, &y) in lo.iter_mut().zip(&x[D - shift..]) {
                    *a -= sign * i32::from(y);
                }
                for (a, &y) in hi.iter_mut().zip(x) {
                    *a += sign * i32::from(y);
                }
            }
        }
    });
    let (lo, hi) = (*z.iter().min().unwrap(), *z.iter().max().unwrap());
    assert!(lo < 0 && hi > 0 && lo >= -76695844 && hi <= 57521883);
    println!("response_min_max {lo} {hi}");
    let mut h = Sha3_256::new();
    for x in &z {
        h.update(x.to_le_bytes());
    }
    print!("response {} ", z.len() * 4);
    for b in h.finalize() {
        print!("{b:02x}");
    }
    println!();
    let stock = <CpuBackend<F, E> as OpeningBatchKernel<_, F, D>>::decompose_fold_batch(
        &backend,
        None,
        vec![blocks()?],
        DecomposeFoldBatchPlan::Sparse {
            challenges: &expanded.as_slice()[..32],
            num_positions_per_block: P,
            num_digits: 1,
            log_basis: 13,
        },
    )?;
    let first = z[0];
    z[0] = -first;
    assert_ne!(first, z[0]);
    assert!(
        stock
            != CpuFoldResponses::sparse(DecomposeFoldWitness::from_centered_flat::<D>(z.clone())?)
    );
    z[0] = first;
    assert!(stock == CpuFoldResponses::sparse(DecomposeFoldWitness::from_centered_flat::<D>(z)?));
    println!(
        "passed polynomial=0 coefficients=1073741824 partials=4096 response=33554432 negatives=3"
    );
    eprintln!("all response entries matched at {:?}", clk.elapsed());
    Ok(())
}
