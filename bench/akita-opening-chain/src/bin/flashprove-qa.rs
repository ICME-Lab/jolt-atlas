//! FlashProve TIE matrix term only. No smallness proof or hiding.
//! Three column chunks, row index in the low bits. No implicit padded cells.
#[path = "flashprove-qa/mixed.rs"]
mod mixed;
use akita_config::{policy_of, proof_optimized::fp64, CommitmentConfig, TrustedScheduleCatalog};
use akita_cpu_backend::{CpuBackend, DensePoly, GroupContext};
use akita_params::{
    lagrange_weights, BasisMode, ChunkedWitnessCfg, CommittedGroupBatchProfile,
    GroupCommitPhaseParams, PolynomialGroupLayout, ScheduleLookupKey,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_prover::SelectedProverOpeningData;
use akita_schedules::ValidatedScheduleCatalog;
use akita_serialization::{AkitaSerialize, Compress};
use akita_types::{GroupBatchStatement, OpeningClaims, PolynomialGroupClaims};
use akita_verifier::SetupPolicy;
use jolt_field::{Field, One, Ring, Zero};
use sha3::{Digest, Sha3_256};
type F = fp64::Field;
type E = fp64::ExtensionField;
type Cfg = fp64::Dense;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const ROW_BITS: usize = 7;
const COL_BITS: usize = 9;
const R: usize = 1 << ROW_BITS;
const K: usize = 1 << COL_BITS;
const N: usize = ROW_BITS + COL_BITS;
const GROUP: usize = 3;

fn absorb(h: &mut Sha3_256, x: E) {
    h.update(x.c0().to_canonical_u64().to_le_bytes());
    h.update(x.c1().to_canonical_u64().to_le_bytes());
}
fn challenge(h: &Sha3_256) -> E {
    let bytes = h.clone().finalize();
    let reduce = |part: &[u8]| {
        part.iter().fold(F::zero(), |v, &b| {
            v * F::from_u64(256) + F::from_u64(b as u64)
        })
    };
    E::new(reduce(&bytes[..16]), reduce(&bytes[16..]))
}
struct Query {
    hash: Sha3_256,
    row: Vec<E>,
    scale: E,
    weights: Vec<E>,
    x: E,
}
fn query(commit: &[u8], segment: u8) -> Result<Query> {
    let mut hash = Sha3_256::new();
    hash.update(b"qa-tie-prototype-v1");
    hash.update([ROW_BITS as u8, COL_BITS as u8, GROUP as u8, segment]);
    hash.update(commit);
    // Synthetic ternary coefficient streams derived before chi.
    let mut theta = Vec::new();
    for j in 0..GROUP * K {
        for t in 0..4u8 {
            let mut seed = hash.clone();
            seed.update((j as u64).to_le_bytes());
            seed.update([t]);
            theta.extend(seed.finalize().iter().map(|v| v % 3));
        }
    }
    hash.update(&theta);
    let chi = challenge(&hash);
    absorb(&mut hash, chi);
    let weights = theta
        .chunks_exact(128)
        .map(|col| {
            col.iter().rev().fold(E::zero(), |a, &b| {
                a * chi + E::from_u64(b as u64) - E::one()
            })
        })
        .collect();
    let mut x = chi;
    for _ in 0..7 {
        x *= x;
    }
    let (mut row, mut scale, mut a) = (Vec::new(), E::one(), x);
    for _ in 0..ROW_BITS {
        scale *= E::one() + a;
        row.push(a * (E::one() + a).inverse().ok_or("singular row point")?);
        a *= a;
    }
    Ok(Query {
        hash,
        row,
        scale,
        weights,
        x,
    })
}
#[derive(Clone)]
struct Reduction {
    rounds: [[E; 2]; COL_BITS],
    values: [E; GROUP],
}
fn next(hash: &mut Sha3_256, round: [E; 2]) -> E {
    for x in round {
        absorb(hash, x);
    }
    let z = challenge(hash);
    absorb(hash, z);
    z
}
fn prove(q: &Query, data: &[Vec<F>], target: E) -> Result<Reduction> {
    let rw = lagrange_weights(&q.row)?;
    let mut h = q.hash.clone();
    absorb(&mut h, target);
    let mut p: Vec<E> = data
        .iter()
        .flat_map(|m| m.chunks_exact(R))
        .map(|col| {
            col.iter()
                .zip(&rw)
                .fold(E::zero(), |v, (&a, &w)| v + w * E::new(a, F::zero()))
        })
        .collect();
    let mut l = q.weights.clone();
    let mut rounds = [[E::zero(); 2]; COL_BITS];
    for (bit, msg) in rounds.iter_mut().enumerate() {
        let n = K >> bit;
        for b in 0..GROUP {
            for k in (b * K..b * K + n).step_by(2) {
                msg[0] += q.scale * p[k] * l[k];
                msg[1] += q.scale * (p[k + 1] - p[k]) * (l[k + 1] - l[k]);
            }
        }
        let z = next(&mut h, *msg);
        for v in [&mut p, &mut l] {
            for b in 0..GROUP {
                for j in 0..n / 2 {
                    let k = b * K + 2 * j;
                    v[b * K + j] = v[k] + z * (v[k + 1] - v[k]);
                }
            }
        }
    }
    Ok(Reduction {
        rounds,
        values: std::array::from_fn(|b| p[b * K]),
    })
}
// No source or private handle. Authenticate the returned claims before accepting.
fn reduce(q: Query, mut target: E, p: &Reduction) -> Result<(Vec<E>, Vec<u8>)> {
    let mut hash = q.hash;
    absorb(&mut hash, target);
    let mut point = q.row;
    for [g0, lead] in p.rounds {
        let z = next(&mut hash, [g0, lead]);
        point.push(z);
        target = g0 + z * (target - g0 - g0 + (z - E::one()) * lead);
    }
    let cw = lagrange_weights(&point[ROW_BITS..])?;
    let mut sum = E::zero();
    for (col, &v) in q.weights.chunks_exact(K).zip(&p.values) {
        absorb(&mut hash, v);
        sum += v * col
            .iter()
            .zip(&cw)
            .fold(E::zero(), |acc, (&l, &w)| acc + l * w);
    }
    if q.scale * sum != target {
        return Err("incorrect TIE reduction".into());
    }
    Ok((point, hash.finalize().to_vec()))
}

fn main() -> Result<()> {
    let chunks = ChunkedWitnessCfg::default_non_chunked();
    let policy = policy_of::<Cfg>(chunks);
    let full = std::env::args().nth(1).as_deref() == Some("--plan-full");
    let row_bits = if full { 15 } else { ROW_BITS };
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::new(row_bits + COL_BITS, GROUP));
    let plan = akita_planner::find_schedule(
        &key,
        Cfg::committed_source_contract()?,
        &[],
        &policy,
        Cfg::ring_challenge_config,
    )?;
    let profile =
        GroupCommitPhaseParams::try_from_params(key.final_group, &plan.schedule.root.params)?;
    let d = profile.inner.matrix.ring_dimension();
    let positions = profile.blocks.positions_per_block;
    println!("row_bits={row_bits} col_bits={COL_BITS} polynomials={GROUP} D={d} P={positions} blocks={} live_rings={}",profile.blocks.live_blocks,profile.blocks.live_ring_elements_per_claim);
    let inside = (d * positions).ilog2() as usize;
    let rounds = inside.saturating_sub(row_bits).min(COL_BITS);
    println!(
        "C low_column_bits={rounds} remaining_column_bits={}",
        COL_BITS - rounds
    );
    let profiles = CommittedGroupBatchProfile {
        final_group: profile,
        precommitteds: vec![],
    };
    let catalog = TrustedScheduleCatalog::<Cfg>::new(
        ValidatedScheduleCatalog::try_new(
            Cfg::schedule_family_name(),
            [(profiles, plan.schedule)],
            &policy,
            Cfg::ring_challenge_config,
        )?,
        chunks,
    )?;
    let selection = catalog.resolve_key(&key)?.selection();
    if full {
        println!("full_shape_schedule_validated=true pcs_proof=false");
        return Ok(());
    }
    let scheme = AkitaCommitmentScheme::new(catalog);
    let setup = scheme.setup_prover(N, GROUP)?;
    let backend = CpuBackend::new(setup.expanded.clone())?;
    let verifier = scheme.verifier(scheme.setup_verifier(&setup)?)?;
    let mut state = 423u64;
    let door = std::env::args().nth(1).as_deref() == Some("--door");
    let data: Vec<Vec<F>> = if door {
        mixed::witness()?
    } else {
        (0..GROUP)
            .map(|_| {
                (0..R * K)
                    .map(|_| {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                        F::from_u64(state >> 6)
                    })
                    .collect()
            })
            .collect()
    };
    let polys = data
        .iter()
        .map(|m| DensePoly::from_field_evals(N, m))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let output = backend.commit(
        scheme.schedules(),
        &backend.import_source(polys)?,
        GroupContext::scheduler_without_precommitted_groups(),
    )?;
    let group = output.committed_group;
    let mut bytes = vec![];
    group.serialize_with_mode(&mut bytes, Compress::No)?;
    if door || std::env::args().nth(1).as_deref() == Some("--mixed") {
        return mixed::run(
            door,
            &bytes,
            &data,
            |point, values, session| {
                let claims = OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
                    point,
                    values,
                    group.clone(),
                )?])?;
                let opening = SelectedProverOpeningData::from_committed_claims::<Cfg>(
                    claims,
                    vec![output.private_handle.clone()],
                    scheme.schedules(),
                )?;
                Ok(scheme
                    .batched_prove(&setup, opening, &backend, session, BasisMode::Lagrange)?
                    .to_vec())
            },
            |point, values, session, proof| {
                let claims = OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
                    point, values, &group,
                )?])?;
                verifier.batched_verify(
                    proof,
                    session,
                    GroupBatchStatement::new(selection, claims)?,
                    BasisMode::Lagrange,
                    SetupPolicy::Check(None),
                )?;
                Ok(())
            },
        );
    }
    for segment in 0..2 {
        let q = query(&bytes, segment)?;
        // Stand-in public target. The complete protocol combines it with the other masked terms.
        let mut target = E::zero();
        for (j, col) in data.iter().flat_map(|m| m.chunks_exact(R)).enumerate() {
            target += q.weights[j]
                * col
                    .iter()
                    .rev()
                    .fold(E::zero(), |v, &f| v * q.x + E::new(f, F::zero()));
        }
        let red = prove(&q, &data, target)?;
        let (point, session) = reduce(query(&bytes, segment)?, target, &red)?;
        let claims = OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
            point.clone(),
            red.values.to_vec(),
            group.clone(),
        )?])?;
        let opening = SelectedProverOpeningData::from_committed_claims::<Cfg>(
            claims,
            vec![output.private_handle.clone()],
            scheme.schedules(),
        )?;
        let proof =
            scheme.batched_prove(&setup, opening, &backend, &session, BasisMode::Lagrange)?;
        let verify = |segment: u8, target: E, red: &Reduction, proof: &[u8]| -> Result<()> {
            let (point, session) = reduce(query(&bytes, segment)?, target, red)?;
            let claims = OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
                point,
                red.values.to_vec(),
                &group,
            )?])?;
            verifier.batched_verify(
                proof,
                &session,
                GroupBatchStatement::new(selection, claims)?,
                BasisMode::Lagrange,
                SetupPolicy::Check(None),
            )?;
            Ok(())
        };
        verify(segment, target, &red, &proof)?;
        assert!(verify(segment ^ 1, target, &red, &proof).is_err());
        assert!(verify(segment, target + E::one(), &red, &proof).is_err());
        let mut wrong = red.clone();
        wrong.rounds[2][1] += E::one();
        assert!(verify(segment, target, &wrong, &proof).is_err());
        let mut broken = proof.clone();
        broken[proof.len() / 2] ^= 1;
        assert!(verify(segment, target, &red, &broken).is_err());
        // Preserve the final scalar equation while changing two claimed evaluations.
        let cw = lagrange_weights(&point[ROW_BITS..])?;
        let l = |b: usize| (0..K).fold(E::zero(), |v, j| v + cw[j] * q.weights[b * K + j]);
        let mut forged = red.clone();
        forged.values[0] += l(1);
        forged.values[1] -= l(0);
        assert!(reduce(query(&bytes, segment)?, target, &forged).is_ok());
        assert!(verify(segment, target, &forged, &proof).is_err());
        println!("segment={segment} commitment_bytes={} reduction_bytes={} opening_bytes={} verified=true rejected=5",bytes.len(),16*(2*COL_BITS+GROUP),proof.len());
        // Hybrid: sumcheck only the column bits inside a block. The higher
        // column bits then index arbitrary public block coefficients.
        let low = 1usize << rounds;
        let inner_eq = lagrange_weights(&point[ROW_BITS..ROW_BITS + rounds])?;
        let mut partial = target;
        for (msg, &z) in red.rounds.iter().zip(&point[ROW_BITS..]).take(rounds) {
            partial = msg[0] + z * (partial - msg[0] - msg[0] + (z - E::one()) * msg[1]);
        }
        let mut contraction = E::zero();
        for (b, m) in data.iter().enumerate() {
            for (high, block) in m.chunks_exact(low * R).enumerate() {
                let start = b * K + high * low;
                let block_coeff =
                    (0..low).fold(E::zero(), |acc, j| acc + inner_eq[j] * q.weights[start + j]);
                let projected =
                    block
                        .chunks_exact(R)
                        .zip(&inner_eq)
                        .fold(E::zero(), |acc, (column, &e)| {
                            acc + e * column
                                .iter()
                                .rev()
                                .fold(E::zero(), |v, &f| v * q.x + E::new(f, F::zero()))
                        });
                contraction += block_coeff * projected;
            }
        }
        assert_eq!(partial, contraction);
        println!("hybrid rounds={rounds} scalar_identity=true");
        // C: rank-one test across the physical block boundary for each polynomial.
        let width = d * positions;
        let mut weights = Vec::new();
        let mut power = E::one();
        for _ in 0..R {
            weights.push(power);
            power *= q.x;
        }
        for b in 0..GROUP {
            let coeff = |i: usize| weights[i % R] * q.weights[b * K + i / R];
            let failure = (0..R * K)
                .find(|&i| coeff(i) * coeff(0) != coeff(i % width) * coeff(i / width * width));
            println!("C polynomial={b} block_width={width} first_nonzero_minor={failure:?}");
        }
    }
    Ok(())
}
