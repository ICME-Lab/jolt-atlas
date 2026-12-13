// Only called on locally generated replay records. X and W come from
// the verifier's integer program. Y is the public intermediate message.
use super::*;
#[path = "cubic.rs"]
mod cubic;
const BITS: usize = 22;

struct Product {
    start: usize,
    rows: usize,
    cols: usize,
    inner: usize,
    x: Vec<F>,
    w: Vec<F>,
}

fn project(data: &[F], c: &[E], width: usize) -> Vec<E> {
    assert_eq!(data.len(), c.len() * width);
    let mut v = vec![e(0); width];
    for (row, &a) in data.chunks_exact(width).zip(c) {
        for (z, &b) in v.iter_mut().zip(row) {
            *z += a * lift(b)
        }
    }
    v
}

// Bit order matches contract(). Align to a whole row so the point for
// each rectangular block factors even for a non-power-of-two expert load.
fn reduce(products: &[Product], point: &[E]) -> Result<(Vec<Vec<E>>, Vec<Vec<E>>)> {
    let mut left = vec![];
    let mut right = vec![];
    for p in products {
        let n = p.cols.ilog2() as usize;
        let col = lagrange_weights(&point[..n])?;
        let row = lagrange_weights(&point[n..])?;
        let offset = p.start / p.cols;
        left.push(project(&p.x, &row[offset..offset + p.rows], p.inner));
        right.push(project(&p.w, &col, p.inner));
    }
    Ok((left, right))
}

fn round(h: &mut Sha3_256, [a, b]: [E; 2]) -> E {
    absorb(h, a);
    absorb(h, b);
    draw(h)
}

// The public factors also allow direct verification without sumcheck.
fn sumcheck(h: &Sha3_256, l: &[Vec<E>], r: &[Vec<E>], target: E) -> Result<()> {
    let mut transcript = h.clone();
    let (mut x, mut w) = (l.to_vec(), r.to_vec());
    let width = x.iter().map(Vec::len).max().unwrap();
    for v in x.iter_mut().chain(&mut w) {
        v.resize(width, e(0))
    }
    let mut msgs = vec![];
    for _ in 0..width.ilog2() {
        let mut m = [e(0); 2];
        for (a, b) in x.iter().zip(&w) {
            for (u, v) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
                m[0] += u[0] * v[0];
                m[1] += (u[1] - u[0]) * (v[1] - v[0]);
            }
        }
        let z = round(&mut transcript, m);
        msgs.push(m);
        for v in x.iter_mut().chain(&mut w) {
            contract(v, z)
        }
    }
    let check = |messages: &[[E; 2]]| -> Result<()> {
        let mut vh = h.clone();
        let mut s = target;
        let mut point = vec![];
        for &m in messages {
            let z = round(&mut vh, m);
            point.push(z);
            s = m[0] + z * (s - m[0] - m[0] + (z - e(1)) * m[1]);
        }
        let weights = lagrange_weights(&point)?;
        let mut rhs = e(0);
        for (a, b) in l.iter().zip(r) {
            rhs += dot(&weights[..a.len()], a) * dot(&weights[..b.len()], b);
        }
        if s != rhs {
            return Err("product sumcheck mismatch".into());
        }
        Ok(())
    };
    check(&msgs)?;
    for i in 0..msgs.len() * 2 {
        let mut bad = msgs.clone();
        bad[i / 2][i % 2] += e(1);
        assert!(check(&bad).is_err());
    }
    println!(
        "inner_rounds={} changed_coefficients_rejected={}",
        msgs.len(),
        2 * msgs.len()
    );
    Ok(())
}

// Each public table is tagged by the call and group. A count-preserving
// transfer gives an independently checkable failure in each product.
struct Call {
    keys: Vec<u64>,
    table: Vec<u64>,
    counts: Vec<u64>,
}

fn calls(path: &std::path::Path, h: &mut Sha3_256, y: &mut Vec<F>) -> Result<Vec<Call>> {
    let bytes = std::fs::read(path)?;
    h.update(&bytes);
    let mut data = bytes.as_slice();
    let mut calls = vec![];
    while !data.is_empty() {
        let n = u32::from_le_bytes(data[..4].try_into()?) as usize;
        let m = u32::from_le_bytes(data[4..8].try_into()?) as usize;
        data = &data[8..];
        let mut take = |k: usize| {
            let (a, b) = data.split_at(8 * k);
            data = b;
            a.chunks_exact(8)
                .map(|x| u64::from_le_bytes(x.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let keys = take(n);
        let table = take(m);
        let counts = take(m);
        assert_eq!(counts.iter().sum::<u64>(), n as u64);
        y.extend(counts.iter().map(|&x| F::from_u64(x)));
        calls.push(Call {
            keys,
            table,
            counts,
        });
    }
    assert_eq!(calls.len(), 24);
    Ok(calls)
}

fn check_calls(calls: &[Call], h: &mut Sha3_256) {
    let shift = draw(h);
    let alpha = draw(h);
    let mut keys = 0;
    for (i, c) in calls.iter().enumerate() {
        let factor = |v: u64| alpha - shift * e(i) - E::from_u64(v);
        let lhs = c.keys.iter().fold(e(1), |a, &v| a * factor(v));
        let product = |counts: &[u64]| {
            c.table
                .iter()
                .zip(counts)
                .fold(e(1), |a, (&v, &n)| a * pow(factor(v), n as usize))
        };
        assert_eq!(lhs, product(&c.counts));
        let mut bad = c.counts.clone();
        let at = bad.iter().position(|&n| n > 0).unwrap();
        bad[at] -= 1;
        bad[at ^ 1] += 1;
        assert_ne!(lhs, product(&bad));
        keys += c.keys.len();
    }
    println!(
        "ga_calls={} active_keys={keys} count_transfers_rejected={}",
        calls.len(),
        calls.len()
    );
}

pub fn run(dir: &str) -> Result<()> {
    let cubic = std::env::var_os("MODEL_CUBIC").is_some();
    let grouped = std::env::var_os("MODEL_GROUPED").is_some();
    assert!(!grouped || cubic);
    let bits = if grouped { 19 } else { BITS };
    let groups = if grouped { 13 } else { 1 };
    let chunks = ChunkedWitnessCfg::default_non_chunked();
    let policy = policy_of::<Cfg>(chunks);
    let mut key = ScheduleLookupKey::single(PolynomialGroupLayout::new(bits, 1));
    let plan = akita_planner::find_schedule(
        &key,
        Cfg::committed_source_contract()?,
        &[],
        &policy,
        Cfg::ring_challenge_config,
    )?;
    let profile =
        GroupCommitPhaseParams::try_from_params(key.final_group, &plan.schedule.root.params)?;
    let rows = vec![(
        CommittedGroupBatchProfile {
            final_group: profile,
            precommitteds: vec![],
        },
        plan.schedule,
    )];
    let catalog = TrustedScheduleCatalog::<Cfg>::new(
        ValidatedScheduleCatalog::try_new(
            Cfg::schedule_family_name(),
            rows,
            &policy,
            Cfg::ring_challenge_config,
        )?,
        chunks,
    )?;
    let catalog = if grouped {
        use akita_planner::emit::{GroupedGenerationRequest, PrecommittedProducer};
        let base = catalog.resolve_key(&key)?;
        let contract = Cfg::committed_source_contract()?;
        let request = GroupedGenerationRequest::new(
            key.final_group,
            (1..groups)
                .map(|_| PrecommittedProducer::try_new(profile, contract))
                .collect::<std::result::Result<Vec<_>, _>>()?,
        );
        let mut adapted = policy.clone();
        adapted.opening_basis_range.0 = adapted
            .opening_basis_range
            .0
            .max(profile.outer.digits.log_basis);
        let schedule = akita_planner::find_adapted_schedule(
            base,
            &request,
            contract,
            &adapted,
            Cfg::ring_challenge_config,
        )?
        .schedule;
        let final_group =
            GroupCommitPhaseParams::try_from_params(key.final_group, &schedule.root.params)?;
        key = request.key();
        let mut rows: Vec<_> = catalog
            .rows()
            .map(|r| (r.profiles().clone(), r.schedule().clone()))
            .collect();
        rows.push((
            CommittedGroupBatchProfile {
                final_group,
                precommitteds: key.precommitteds.clone(),
            },
            schedule,
        ));
        TrustedScheduleCatalog::<Cfg>::new(
            ValidatedScheduleCatalog::try_new(
                Cfg::schedule_family_name(),
                rows,
                &policy,
                Cfg::ring_challenge_config,
            )?,
            chunks,
        )?
    } else {
        catalog
    };
    let selection = catalog.resolve_key(&key)?.selection();
    let catalog_profile = catalog.resolve_key(&key)?.profiles().final_group;
    let scheme = AkitaCommitmentScheme::new(catalog);
    let setup = scheme.setup_prover(bits, groups)?;
    let backend = CpuBackend::new(setup.expanded.clone())?;
    let verifier = scheme.verifier(scheme.setup_verifier(&setup)?)?;
    for file in ["trace.bin", "changed.bin"] {
        let bytes = std::fs::read(std::path::Path::new(dir).join(file))?;
        let mut h = Sha3_256::new();
        h.update(b"atlas-public-integer-replay-v1");
        if cubic {
            h.update(b"native-psc-direct-v1");
        }
        h.update(&bytes);
        let mut data = bytes.as_slice();
        let mut products = vec![];
        let mut y = vec![];
        let mut cells = 0;
        while !data.is_empty() {
            let mut dim = || {
                let (a, b) = data.split_at(4);
                data = b;
                u32::from_le_bytes(a.try_into().unwrap()) as usize
            };
            let (rows, cols, inner) = (dim(), dim(), dim());
            assert!(cols.is_power_of_two() && inner.is_power_of_two() && rows > 0);
            let mut take = |n| {
                let (a, b) = data.split_at(8 * n);
                data = b;
                a.chunks_exact(8)
                    .map(|v| {
                        let t = i64::from_le_bytes(v.try_into().unwrap());
                        assert!(t.unsigned_abs() < 1 << 53);
                        let f = F::from_u64(t.unsigned_abs());
                        if t < 0 {
                            -f
                        } else {
                            f
                        }
                    })
                    .collect::<Vec<_>>()
            };
            let start = y.len().next_multiple_of(cols);
            y.resize(start, F::zero());
            products.push(Product {
                start,
                rows,
                cols,
                inner,
                x: take(rows * inner),
                w: take(cols * inner),
            });
            cells += rows * cols;
            y.extend(take(rows * cols));
        }
        drop(bytes);
        let end = y.len();
        let calls = calls(
            &std::path::Path::new(dir).join(format!("{file}.calls")),
            &mut h,
            &mut y,
        )?;
        println!("count_slots={}", y.len() - end);
        assert!(y.len() <= 1 << BITS);
        let end = if grouped {
            let owners =
                std::fs::read(std::path::Path::new(dir).join(file.replace(".bin", ".owners")))?;
            assert_eq!(owners.len(), products.len());
            h.update(b"13-owners-v1");
            h.update(&owners);
            let mut packed = vec![F::zero(); 1 << 23];
            let offsets: [usize; 6] = [0, 3, 4, 7, 8, 9];
            let mut cursors = offsets.map(|x| x << bits);
            for (p, &owner) in products.iter_mut().zip(&owners) {
                let g = owner as usize;
                let pos = cursors[g].next_multiple_of(p.cols);
                let n = p.rows * p.cols;
                assert!(pos + n <= offsets[g + 1] << bits);
                packed[pos..pos + n].copy_from_slice(&y[p.start..p.start + n]);
                p.start = pos;
                cursors[g] = pos + n;
            }
            for (j, range) in [(0..8), (16..20), (8..16), (20..24)]
                .into_iter()
                .enumerate()
            {
                let mut pos = (9 + j) << bits;
                for call in &calls[range] {
                    for &v in &call.counts {
                        packed[pos] = F::from_u64(v);
                        pos += 1
                    }
                }
                assert!(pos <= (10 + j) << bits);
            }
            y = packed;
            9 << bits
        } else {
            y.resize(1 << BITS, F::zero());
            end
        };
        let timer = std::time::Instant::now();
        let mut gs = vec![];
        let mut binding = vec![];
        for (i, chunk) in y.chunks_exact(1 << bits).take(groups).enumerate() {
            let src = backend.import_source(vec![DensePoly::from_field_evals(bits, chunk)?])?;
            let p = if i + 1 == groups {
                &catalog_profile
            } else {
                &profile
            };
            let g = backend.commit(scheme.schedules(), &src, GroupContext::explicit(p))?;
            AkitaSerialize::serialize_with_mode(&g.committed_group, &mut binding, Compress::No)?;
            gs.push(g)
        }
        h.update(&binding);
        let commit_ms = timer.elapsed().as_millis();
        check_calls(&calls, &mut h);
        let (point, value, session, counts) = if cubic {
            match cubic::bridge(dir, &products, &y, end, &mut h)? {
                Some((z, v, s)) => {
                    assert_eq!(file, "trace.bin");
                    (z, v, s, e(0))
                }
                None => {
                    assert_eq!(file, "changed.bin");
                    println!("recommitted_bad_product_rejected=1 stage=cubic_identity");
                    continue;
                }
            }
        } else {
            let point: Vec<_> = (0..BITS).map(|_| draw(&mut h)).collect();
            let eq = lagrange_weights(&point)?;
            let counts = eq[end..]
                .iter()
                .zip(&y[end..])
                .fold(e(0), |s, (&a, &b)| s + a * lift(b));
            let value = eq.iter().zip(&y).fold(e(0), |s, (&a, &b)| s + a * lift(b));
            absorb(&mut h, value);
            let session = h.clone().finalize().to_vec();
            (point, value, session, counts)
        };
        let timer = std::time::Instant::now();
        let head = point[..bits].to_vec();
        let weights = lagrange_weights(&head)?;
        let tail = lagrange_weights(&point[bits..])?;
        let values: Vec<_> = y
            .chunks_exact(1 << bits)
            .take(groups)
            .map(|c| {
                weights
                    .iter()
                    .zip(c)
                    .fold(e(0), |s, (&a, &b)| s + a * lift(b))
            })
            .collect();
        assert_eq!(dot(&tail[..groups], &values), value);
        let claims = OpeningClaims::from_groups(
            gs.iter()
                .zip(&values)
                .map(|(g, &v)| {
                    PolynomialGroupClaims::new(head.clone(), vec![v], g.committed_group.clone())
                })
                .collect::<std::result::Result<Vec<_>, _>>()?,
        )?;
        let opening = SelectedProverOpeningData::from_committed_claims::<Cfg>(
            claims,
            gs.iter().map(|g| g.private_handle.clone()).collect(),
            scheme.schedules(),
        )?;
        let proof =
            scheme.batched_prove(&setup, opening, &backend, &session, BasisMode::Lagrange)?;
        let open_ms = timer.elapsed().as_millis();
        let verify_claims = |vs: &[E], swap: bool| -> Result<()> {
            let claims = OpeningClaims::from_groups(
                gs.iter()
                    .enumerate()
                    .map(|(i, g)| {
                        PolynomialGroupClaims::new(
                            head.clone(),
                            vec![vs[i]],
                            if swap && i < 2 {
                                &gs[1 - i].committed_group
                            } else {
                                &g.committed_group
                            },
                        )
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()?,
            )?;
            verifier.batched_verify(
                &proof,
                &session,
                GroupBatchStatement::new(selection, claims)?,
                BasisMode::Lagrange,
                SetupPolicy::Check(None),
            )?;
            Ok(())
        };
        let timer = std::time::Instant::now();
        let check = |x: E| {
            let mut v = values.clone();
            v[0] += x - value;
            verify_claims(&v, false)
        };
        check(value)?;
        let verify_ms = timer.elapsed().as_millis();
        if grouped {
            let mut v = values.clone();
            v[0] += tail[1];
            v[1] -= tail[0];
            assert_eq!(dot(&tail[..groups], &v), value);
            assert!(verify_claims(&v, false).is_err());
            assert!(verify_claims(&values, true).is_err());
            println!("groups={groups} joint_opening=1 compensating_changes_rejected=1 owner_swap_rejected=1 endpoint_bytes={}",groups*16);
        }
        if cubic {
            assert!(check(value + e(1)).is_err());
            println!("products={} cells={cells} commit_ms={commit_ms} open_ms={open_ms} verify_ms={verify_ms} commitment_bytes={} pcs_bytes={} verified=1 altered_opening_rejected=1",products.len(),binding.len(),proof.len());
            continue;
        }
        let value = value - counts;
        assert!(check(value + counts + e(1)).is_err());
        let (l, r) = reduce(&products, &point)?;
        let projected = l.iter().zip(&r).fold(e(0), |s, (a, b)| s + dot(a, b));
        println!("file={file} products={} cells={cells} commitment_bytes={} pcs_bytes={} pcs_ok=1 changed_opening_rejected=1 direct_ok={}",products.len(),binding.len(),proof.len(),projected==value);
        if file == "trace.bin" {
            assert_eq!(projected, value);
            sumcheck(&h, &l, &r, value)?;
        } else {
            assert_ne!(projected, value);
            assert!(sumcheck(&h, &l, &r, value).is_err());
            println!("recommitted_bad_product_rejected=1");
        }
    }
    Ok(())
}
