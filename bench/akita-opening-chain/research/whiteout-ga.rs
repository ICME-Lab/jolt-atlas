// Temporary child of jolt-akita's Whiteout tests. This is an algebra and
// transport experiment, not a FlashProve-compatible proof or a ZK audit.
use super::*;
use crate::adapters::serialize_akita;
use jolt_algebra::{Field, One, Zero};
use jolt_transcript::FieldTranscript;

const CELLS: usize = 64 * 128;
const ROWS: usize = 4096;
const LIVE: usize = 48;
#[derive(Clone, Copy, Debug, PartialEq)]
enum Route {
    Base,
    Index,
    Reduce,
}
impl Route {
    fn rounds(self) -> usize {
        match self {
            Self::Base => 16,
            Self::Index => 9,
            Self::Reduce => 11,
        }
    }
}
const ROUNDS: usize = 16;
type V = Vec<F>;
fn num(n: usize) -> F {
    F::from_u64(n as u64)
}
fn signed(n: i32) -> F {
    if n < 0 {
        -num((-n) as usize)
    } else {
        num(n as usize)
    }
}

struct Public {
    route: Route,
    shape: Arc<WhiteoutShape>,
    commitment: CommittedGroup<F>,
    cf: Vec<i8>,
    early: Option<CommittedGroup<F>>,
    u3: Option<CommittedGroup<F>>,
}
struct Private {
    handle: AkitaBackendHint,
    polys: Vec<OneHotPolynomial>,
    early: Option<(AkitaBackendHint, V)>,
    u3: Option<(AkitaBackendHint, V)>,
}
#[derive(Clone)]
struct Packet {
    rounds: V,
    claims: V,
    auxiliary: V,
    narg: Vec<u8>,
}

// Nibble planes for qa+50, Z_G+2^17 and Z_A+2^17. Read only the public
// trits, packed qa and the matching digit columns from synthetic replay files.
fn inputs() -> (Vec<i8>, Vec<OneHotPolynomial>, Vec<usize>) {
    let dir = std::env::var("GA_DIR").unwrap();
    let mut cf = vec![];
    let mut values = vec![vec![0usize; CELLS]; 3];
    for (seg, mu, nm, off) in [(0, 6, 9, 160), (1, 4, 5, 192)] {
        let bytes = std::fs::read(format!("{dir}/ga{seg}.bin")).unwrap();
        let begin = 16 + mu * 128 * 128;
        cf.extend(bytes[begin..begin + 128 * 128].iter().map(|&x| x as i8));
        let base = 16 + nm * 128 * (128 + 16);
        assert_eq!(bytes.len(), base + 12 * 65536 * 16 + 54 * 16 + 32);
        let word = |p: usize, i: usize| {
            let at = base + 16 * (65536 * p + i);
            u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
        };
        for i in 0..64 {
            for j in 0..128 {
                let v = word(0, j * 64 + i / 3);
                let mut n = if v > u64::MAX / 2 {
                    -((u64::MAX - 58 - v) as i64)
                } else {
                    v as i64
                };
                let mut digit = 0;
                for _ in 0..=i % 3 {
                    digit = ((n + (1 << 19)) & ((1 << 20) - 1)) - (1 << 19);
                    n = (n - digit) >> 20
                }
                assert!((-50..=50).contains(&digit));
                let q = (digit + 50) as usize;
                if seg == 1 {
                    assert_eq!(values[0][i * 128 + j], q)
                }
                values[0][i * 128 + j] = q;
                let z = j * 512 + off + i;
                values[1 + seg][i * 128 + j] = (word(2, z) + 1024 * word(2, z + 256)) as usize;
            }
        }
    }
    assert!(cf.iter().all(|&x| (-1..=1).contains(&x)));
    for s in 0..2 {
        for i in 0..64 {
            for u in 0..128 {
                let v = (0..128)
                    .map(|j| {
                        (values[0][128 * i + j] as i32 - 50) * cf[s * 16384 + j * 128 + u] as i32
                    })
                    .sum::<i32>();
                assert_eq!(v + (1 << 17), values[1 + s][128 * i + u] as i32);
            }
        }
    }
    (cf, encode(&values, false), values.remove(0))
}
fn encode(values: &[Vec<usize>], early: bool) -> Vec<OneHotPolynomial> {
    let mut polys = vec![];
    if early {
        polys.resize_with(3, || OneHotPolynomial::new(16, vec![None; ROWS]));
    }
    for (k, vs) in values.iter().enumerate().skip(usize::from(early)) {
        for d in 0..if k == 0 { 2 } else { 5 } {
            for h in 0..4 {
                let mut hot = vec![None; ROWS];
                for i in 0..64 {
                    for j in 0..32 {
                        hot[i * 32 + j] = Some(((vs[128 * i + 32 * h + j] >> (4 * d)) & 15) as u8);
                    }
                }
                polys.push(OneHotPolynomial::new(16, hot));
            }
        }
    }
    assert_eq!(polys.len(), if early { 43 } else { LIVE });
    polys.resize_with(NUM_POLYS, || OneHotPolynomial::new(16, vec![None; ROWS]));
    polys
}

impl Public {
    fn count(&self) -> usize {
        NUM_POLYS + usize::from(self.early.is_some()) + usize::from(self.u3.is_some())
    }
    fn groups(&self, point: V) -> Vec<(CommittedGroup<F>, V)> {
        self.early
            .iter()
            .chain(self.u3.iter())
            .chain(std::iter::once(&self.commitment))
            .map(|g| (g.clone(), point.clone()))
            .collect()
    }
}
// Local order for the 74 qa reads. Each entry gives one scalar per column.
// G has one full projection and 64 length-one reads. A has nine full projections.
fn read_vectors(qa: &CommittedGroup<F>) -> Vec<(usize, V)> {
    let mut t = new_verifier_transcript(&[]);
    t.append_bytes(b"atlas-qa-before-reads-v1");
    t.append_bytes(&serialize_akita(qa.commitment()).unwrap());
    let mut out = vec![];
    for k in 0..10 {
        let z: V = t.challenge_vector(6).unwrap();
        let phi = jolt_poly::EqPolynomial::new(z).evaluations();
        out.push((usize::from(k != 0), phi));
        if k == 0 {
            for i in 0..64 {
                let mut unit = vec![F::zero(); 64];
                unit[i] = F::one();
                out.push((0, unit))
            }
        }
    }
    assert_eq!(out.len(), 74);
    out
}
// Dedicated challenge subtranscript. Discard the high 64 bits and map bit
// pairs as R6.7. Low words are near-uniform for this experiment.
fn draw_trits(g: &CommittedGroup<F>, u3: Option<&CommittedGroup<F>>) -> Vec<i8> {
    let mut t = new_verifier_transcript(&[]);
    t.append_bytes(b"ga-qa-before-zz-v1");
    t.append_bytes(&serialize_akita(g.commitment()).unwrap());
    if let Some(u) = u3 {
        t.append_bytes(&serialize_akita(u.commitment()).unwrap())
    }
    let mut out = vec![];
    for label in [b"G", b"A"] {
        t.append_bytes(label);
        let words: V = t.challenge_vector(512).unwrap();
        for v in words {
            let word = v.to_canonical_u128() as u64;
            for j in 0..32 {
                out.push(match (word >> (2 * j)) & 3 {
                    1 => 1,
                    3 => -1,
                    _ => 0,
                })
            }
        }
    }
    out
}
fn bind(t: &mut impl Transcript, p: &Public) {
    t.append_bytes(b"atlas-ga-whiteout-fp128-v2");
    t.append(&(p.route.rounds() as u64));
    if let Some(g) = &p.early {
        t.append_bytes(&serialize_akita(g.commitment()).unwrap());
    }
    if let Some(u) = &p.u3 {
        t.append_bytes(&serialize_akita(u.commitment()).unwrap())
    }
    t.append_bytes(&serialize_akita(p.commitment.commitment()).unwrap());
    t.append_bytes(&p.cf.iter().map(|&x| x as u8).collect::<Vec<_>>());
}
// The reserved high bit selects the live half. The other address bits
// are six row bits, five within-block columns and four one-hot digits.
fn coefficients(t: &mut impl FieldTranscript<F>, p: &Public) -> (Vec<V>, F, V, V) {
    let a = t.challenge_powers(64).unwrap();
    let b = t.challenge_powers(128).unwrap();
    let rho = t.challenge().unwrap();
    let mut col = vec![vec![F::zero(); 128]; 3];
    let mut colw = vec![vec![F::zero(); 128]; 2];
    for s in 0..2 {
        let mix = if s == 0 { F::one() } else { rho };
        for j in 0..128 {
            for u in 0..128 {
                colw[s][j] += signed(p.cf[16384 * s + j * 128 + u] as i32) * b[u];
                col[0][j] -= mix * signed(p.cf[16384 * s + j * 128 + u] as i32) * b[u]
            }
            col[s + 1][j] = mix * b[j];
        }
    }
    let scale = a.iter().fold(F::zero(), |v, &x| v + x);
    let mut point = vec![];
    if p.route != Route::Base {
        point.push(F::zero());
        for k in (0..6).rev() {
            let u = a[1 << k];
            point.push(u * (F::one() + u).inverse().expect("singular row challenge"));
        }
    }
    let mut target = F::zero();
    let mut w = vec![];
    for (k, vs) in col.iter().enumerate() {
        for &x in vs {
            target += scale * x * num(if k == 0 { 50 } else { 1 << 17 })
        }
        if k == 0 && p.early.is_some() {
            // One dense early column family, zero-extended to four block slots.
            let mut lane = vec![F::zero(); 512];
            lane[..128].copy_from_slice(vs);
            if p.route == Route::Base {
                let mut all = Vec::with_capacity(65536);
                for &ai in &a {
                    all.extend(lane.iter().map(|&v| v * ai))
                }
                all.resize(65536, F::zero());
                w.push(all);
            } else {
                w.push(lane.into_iter().map(|x| x * scale).collect())
            }
            for _ in 0..3 {
                w.push(vec![F::zero(); w[0].len()])
            }
            continue;
        }
        for d in 0..if k == 0 { 2 } else { 5 } {
            for chunk in vs.chunks_exact(32) {
                let mut lane = vec![];
                for &x in chunk {
                    for nibble in 0..16 {
                        lane.push(x * num(nibble << (4 * d)))
                    }
                }
                if p.route == Route::Base {
                    let mut all = Vec::with_capacity(65536);
                    for &ai in &a {
                        all.extend(lane.iter().map(|&v| v * ai))
                    }
                    all.resize(65536, F::zero());
                    w.push(all);
                } else {
                    w.push(lane.into_iter().map(|x| x * scale).collect());
                }
            }
        }
    }
    if p.u3.is_some() {
        // READ introduces row vectors unrelated to the geometric TIE weights.
        assert_eq!(p.route, Route::Base);
        let beta: F = t.challenge().unwrap();
        let mut power = beta;
        let mut reads = vec![F::zero(); 65536];
        let mut rows = vec![vec![F::zero(); 64]; 2];
        for (q, (s, phi)) in read_vectors(p.early.as_ref().unwrap())
            .into_iter()
            .enumerate()
        {
            for i in 0..64 {
                rows[s][i] += power * phi[i]
            }
            for j in 0..128 {
                reads[128 * q + j] -= power * colw[s][j]
            }
            power *= beta;
        }
        for s in 0..2 {
            for i in 0..64 {
                for u in 0..128 {
                    let coeff = rows[s][i] * b[u];
                    target += coeff * num(1 << 17);
                    for d in 0..5 {
                        let lane = 4 + s * 20 + 4 * d + u / 32;
                        let index = 512 * i + 16 * (u % 32);
                        for digit in 0..16 {
                            w[lane][index + digit] += coeff * num(digit << (4 * d))
                        }
                    }
                }
            }
        }
        w.insert(1, reads);
    }
    (w, target, point, a)
}
// Fold the four polynomial addresses in pairs within each digit plane.
fn pairs(v: &[V], width: usize) -> Vec<V> {
    v.chunks_exact(width)
        .flat_map(|chunk| {
            (0..width / 2)
                .map(move |j| [chunk[j].as_slice(), chunk[j + width / 2].as_slice()].concat())
        })
        .collect()
}
fn terminal(w: &[V], mix: &[F]) -> V {
    w.iter()
        .flat_map(|v| mix.iter().map(move |&m| m * v[0]))
        .collect()
}

fn shrink(v: &mut V, z: F) {
    let half = v.len() / 2;
    for j in 0..half {
        v[j] = v[j] + z * (v[j + half] - v[j])
    }
    v.truncate(half)
}
fn pad_layout(p: &Public) -> PadLayout {
    let zeros = vec![0u8; 1 << 22];
    let mut t = new_verifier_transcript(&zeros);
    let mut view = CommittedPadsView::counting();
    let _ = view.take(2 * p.route.rounds()).unwrap();
    let claims = vec![F::zero(); p.count()];
    t.append_values(&claims);
    let slots = view.take(p.count()).unwrap();
    let prefix = p
        .shape
        .row()
        .count_masked(
            &p.groups(vec![F::zero(); ROUNDS]),
            own_pads(&claims, slots.start),
            &mut view,
            &mut t,
        )
        .unwrap();
    let mut shape = OperandShapeDomain::new(view.used());
    prefix.shape(&mut shape).unwrap();
    shape.layout().unwrap()
}

fn reconstruct(
    p: &Public,
    l: &PadLayout,
    msg: &Packet,
    t: &mut AkitaVerifierTranscript<'_>,
) -> Result<
    (
        MaskedPrefix<F, F>,
        CommittedPadsView<LatticePadPayload<F>>,
        ResidualRelation<F>,
    ),
    ZkError,
> {
    if msg.rounds.len() != 2 * p.route.rounds()
        || msg.claims.len() != p.count()
        || msg.auxiliary.len() != l.auxiliary.len()
    {
        return Err(ZkError::InvalidLayout {
            reason: "GA message count",
        });
    }
    if let Some(g) = &p.early {
        if draw_trits(g, p.u3.as_ref()) != p.cf {
            return Err(ZkError::InvalidLayout {
                reason: "wrong trits",
            });
        }
    }
    bind(t, p);
    let mut pads = p.shape.tail().receive_pads(l.clone(), t)?;
    let (mut w, target, mut point, _) = coefficients(t, p);
    let mut row = AffineRow::constant(target);
    let mut mix = vec![F::one()];
    for (i, pair) in msg.rounds.chunks_exact(2).enumerate() {
        let block = p.route == Route::Reduce && i < 2;
        if block {
            w = pairs(&w, 4 >> i)
        }
        let slots = pads.take(2)?;
        let f = own_pads(pair, slots.start);
        t.append_values(pair);
        let r: F = t.challenge().unwrap();
        row = row
            .scale(r)
            .add_scaled(&f[0], F::one() - r - r)
            .add_scaled(&f[1], r * (r - F::one()));
        for v in &mut w {
            shrink(v, r)
        }
        if block {
            mix = mix
                .iter()
                .flat_map(|&m| [m * (F::one() - r), m * r])
                .collect()
        } else {
            point.push(r)
        }
    }
    t.append_values(&msg.claims);
    let forms = own_pads(&msg.claims, pads.take(p.count())?.start);
    for (v, f) in terminal(&w, &mix).into_iter().zip(&forms) {
        row = row.add_scaled(f, -v)
    }
    let prefix =
        p.shape
            .row()
            .verify_masked(&p.groups(reverse_point(&point)), forms, &mut pads, t)?;
    t.append_values(&msg.auxiliary);
    let _ = pads.take(msg.auxiliary.len())?;
    pads.finish()?;
    let mut relation = ResidualRelation::new(l.clone(), 1);
    relation.affine.push(row);
    prefix.rows(&msg.auxiliary).append_rows(&mut relation)?;
    Ok((prefix, pads, relation))
}
fn make(p: &Public, private: &Private, l: &PadLayout) -> Packet {
    let mut rng = StdRng::from_entropy();
    let mut t = new_prover_transcript();
    bind(&mut t, p);
    let mut pads = p
        .shape
        .tail()
        .commit_pads(l.clone(), &mut t, &mut rng)
        .unwrap();
    let (mut w, mut claim, mut point, a) = coefficients(&mut t, p);
    let mut mix = vec![F::one()];
    let inv_scale = a.iter().fold(F::zero(), |v, &x| v + x).inverse().unwrap();
    let mut x: Vec<V> = private.polys[..if p.early.is_some() { 43 } else { LIVE }]
        .iter()
        .map(|poly| {
            let mut v = vec![F::zero(); w[0].len()];
            for (i, &val) in poly.indices().iter().enumerate() {
                if let Some(d) = val {
                    let j = 16 * i + d as usize;
                    if p.route == Route::Base {
                        v[j] = F::one()
                    } else {
                        v[j % 512] += a[i / 32] * inv_scale
                    }
                }
            }
            v
        })
        .collect();
    if let Some((_, qa)) = &private.early {
        let mut base = qa.clone();
        for &r in &point {
            shrink(&mut base, r)
        }
        x.insert(0, base);
    }
    if let Some((_, u3)) = &private.u3 {
        x.insert(1, u3.clone());
    }
    let mut rounds = vec![];
    for i in 0..p.route.rounds() {
        let block = p.route == Route::Reduce && i < 2;
        if block {
            w = pairs(&w, 4 >> i);
            x = pairs(&x, 4 >> i)
        }
        let mut c0 = F::zero();
        let mut c2 = F::zero();
        for (a, b) in x.iter().zip(&w) {
            let n = a.len() / 2;
            for j in 0..n {
                c0 += a[j] * b[j];
                c2 += (a[j + n] - a[j]) * (b[j + n] - b[j])
            }
        }
        let (_, masked) = pads.mask(&[c0, c2]).unwrap();
        t.append_values(&masked);
        rounds.extend(masked);
        let r: F = t.challenge().unwrap();
        if block {
            mix = mix
                .iter()
                .flat_map(|&m| [m * (F::one() - r), m * r])
                .collect()
        } else {
            point.push(r)
        }
        claim = c0 + r * (claim - c0 - c0 + (r - F::one()) * c2);
        for v in x.iter_mut().chain(w.iter_mut()) {
            shrink(v, r)
        }
    }
    let mut values: V = private
        .polys
        .iter()
        .map(|poly| poly.evaluate(&point))
        .collect();
    let mut groups = vec![];
    if let Some((handle, qa)) = &private.early {
        let mut eval = qa.clone();
        for &r in &point {
            shrink(&mut eval, r)
        }
        groups.push(ProverGroup {
            commitment: p.early.clone().unwrap(),
            handle: handle.clone(),
            point: reverse_point(&point),
            evaluations: eval.clone(),
        });
        values.insert(0, eval[0]);
    }
    if let Some((handle, u3)) = &private.u3 {
        let mut eval = u3.clone();
        for &r in &point {
            shrink(&mut eval, r)
        }
        groups.push(ProverGroup {
            commitment: p.u3.clone().unwrap(),
            handle: handle.clone(),
            point: reverse_point(&point),
            evaluations: eval.clone(),
        });
        values.insert(1, eval[0]);
    }
    assert_eq!(
        claim,
        terminal(&w, &mix)
            .into_iter()
            .zip(&values)
            .fold(F::zero(), |a, (v, &y)| a + v * y)
    );
    let (slots, claims) = pads.mask(&values).unwrap();
    t.append_values(&claims);
    let forms = own_pads(&claims, slots.start);
    let compression = p.shape.tail().compression(l).unwrap();
    groups.push(ProverGroup {
        commitment: p.commitment.clone(),
        handle: private.handle.clone(),
        point: reverse_point(&point),
        evaluations: values[p.count() - NUM_POLYS..].to_vec(),
    });
    let (residual, aux) = p
        .shape
        .row()
        .prove_masked(groups, &forms, &mut pads, &mut t, compression.as_ref())
        .unwrap();
    let (_, auxiliary) = pads.mask(&aux).unwrap();
    t.append_values(&auxiliary);
    pads.finish().unwrap();
    let mut msg = Packet {
        claims,
        rounds,
        auxiliary,
        narg: t.narg_string().to_vec(),
    };
    let mut replayed = new_verifier_transcript(&msg.narg);
    let (_, _, relation) = reconstruct(p, l, &msg, &mut replayed).unwrap();
    p.shape
        .tail()
        .prove(&relation, &residual, &pads, &mut t, &mut rng)
        .unwrap();
    msg.narg = t.narg_string().to_vec();
    msg
}
fn check(p: &Public, l: &PadLayout, msg: &Packet) -> Result<(), ZkError> {
    let mut t = new_verifier_transcript(&msg.narg);
    let (prefix, pads, relation) = reconstruct(p, l, msg, &mut t)?;
    p.shape.tail().verify(&relation, &prefix, &pads, &mut t)?;
    t.check_eof()?;
    Ok(())
}
#[test]
fn atlas_ga_masked() {
    run_ga(false, false);
    run_ga(true, false);
    run_ga(true, true);
}
fn run_ga(early: bool, read: bool) {
    use crate::schedule_registry::DenseGroupLayout;
    let (mut cf, mut polys, qa) = inputs();
    let mut spec = opening();
    let first = PrecommittedShape {
        num_vars: 16,
        source: DenseSource::Bounded,
    };
    let second = PrecommittedShape {
        num_vars: 16,
        source: DenseSource::FullField,
    };
    let setup = if early {
        spec.precommitted.push(first);
        let mut layouts = vec![DenseGroupLayout::Bounded { num_vars: 16 }];
        if read {
            spec.precommitted.push(second);
            layouts.push(DenseGroupLayout::FullWidth { num_vars: 16 })
        }
        let grouping = GroupedScheduleParams::new(
            None,
            None,
            layouts,
            PolynomialGroupLayout::new(16, NUM_POLYS),
        );
        let mut s = WhiteoutSetup::new(
            Some(grouping),
            WhiteoutSource::Plan,
            Some((NUM_VARS, NUM_POLYS)),
            Some(response_catalog()),
        )
        .unwrap();
        s.set_capacity(WhiteoutCapacity {
            pad: 1 << 20,
            v: 1 << 20,
        })
        .unwrap();
        s
    } else {
        fresh()
    };
    let shape = setup.shape(&spec).unwrap();
    let backend = shape.row().catalog().backend().unwrap();
    let (mut ucommit, mut usecret) = (None, None);
    let mut initial = None;
    let mut secret = None;
    if early {
        let mut dense = vec![F::zero(); 65536];
        for i in 0..64 {
            for j in 0..128 {
                dense[512 * i + j] = num(qa[128 * i + j]);
            }
        }
        let source = backend
            .import_source(vec![
                akita_pcs::DensePoly::from_field_evals(16, &dense).unwrap()
            ])
            .unwrap();
        let (g, handle) = shape
            .row()
            .catalog()
            .commit_precommitted(first, &source)
            .unwrap();
        if read {
            let mut table = vec![F::zero(); 65536];
            for (q, (_, phi)) in read_vectors(&g).iter().enumerate() {
                for j in 0..128 {
                    table[128 * q + j] = (0..64).fold(F::zero(), |v, i| {
                        v + phi[i] * (dense[i * 512 + j] - num(50))
                    });
                }
            }
            let src = backend
                .import_source(vec![
                    akita_pcs::DensePoly::from_field_evals(16, &table).unwrap()
                ])
                .unwrap();
            let (u, uh) = shape
                .row()
                .catalog()
                .commit_precommitted(second, &src)
                .unwrap();
            ucommit = Some(u);
            usecret = Some((uh, table));
        }
        cf = draw_trits(&g, ucommit.as_ref());
        let mut v = vec![qa, vec![0; CELLS], vec![0; CELLS]];
        for s in 0..2 {
            for i in 0..64 {
                for u in 0..128 {
                    let z = (0..128)
                        .map(|j| {
                            (v[0][128 * i + j] as i32 - 50) * cf[16384 * s + 128 * j + u] as i32
                        })
                        .sum::<i32>()
                        + (1 << 17);
                    assert!((0..1 << 18).contains(&z));
                    v[s + 1][128 * i + u] = z as usize;
                }
            }
        }
        polys = encode(&v, true);
        initial = Some(g);
        secret = Some((handle, dense));
    }
    let source = backend
        .import_source(
            polys
                .iter()
                .map(|poly| one_hot_polynomial(poly, 16).unwrap().unwrap())
                .collect(),
        )
        .unwrap();
    let (commitment, handle) = shape.row().commit_hiding(&source).unwrap();
    let mut p = Public {
        route: Route::Base,
        shape,
        commitment,
        cf,
        early: initial,
        u3: ucommit,
    };
    let private = Private {
        handle,
        polys,
        early: secret,
        u3: usecret,
    };
    for route in [Route::Base, Route::Index, Route::Reduce] {
        if read && route != Route::Base {
            continue;
        }
        p.route = route;
        let l = pad_layout(&p);
        let msg = make(&p, &private, &l);
        check(&p, &l, &msg).unwrap();
        // Force a wrong terminal relation without changing transcript bytes.
        let mut verifier = new_verifier_transcript(&msg.narg);
        let (prefix, pads, mut relation) = reconstruct(&p, &l, &msg, &mut verifier).unwrap();
        relation.affine[0].constant += F::one();
        assert!(p
            .shape
            .tail()
            .verify(&relation, &prefix, &pads, &mut verifier)
            .is_err());
        let mut bad = msg.clone();
        let _ = bad.rounds.pop();
        assert!(check(&p, &l, &bad).is_err());
        let mut bad = msg.clone();
        bad.rounds[0] += F::one();
        assert!(check(&p, &l, &bad).is_err());
        let mut bad = msg.clone();
        bad.claims[0] += F::one();
        assert!(check(&p, &l, &bad).is_err());
        let mut bad = msg.clone();
        *bad.narg.last_mut().unwrap() ^= 1;
        assert!(check(&p, &l, &bad).is_err());
        let old = p.cf[0];
        p.cf[0] = if p.cf[0] == 0 { 1 } else { 0 };
        assert!(check(&p, &l, &msg).is_err());
        p.cf[0] = old;
        if read {
            let mut bad = msg.clone();
            bad.claims[1] += F::one();
            assert!(check(&p, &l, &bad).is_err());
            println!("qa_reads=74 G=65 A=9 U3_entries=9472 altered_u3_claim_rejected=true");
        }
        let bytes =
            msg.narg.len() + 16 * (msg.auxiliary.len() + msg.claims.len() + msg.rounds.len());
        println!("early={early} read={read} route={route:?} field=fp128 tie_cells=16384 trace_polys={NUM_POLYS} masked_round_scalars={} masked_claims={} auxiliary={} narg={} packet_bytes={bytes} verified=1 rejected=6",msg.rounds.len(),msg.claims.len(),msg.auxiliary.len(),msg.narg.len());
    }
}
