//! A short greedy continuation, with tied embeddings.
//! The verifier selects the public request and a model registration.
#[path = "aligned.rs"]
mod aligned;
#[path = "attention.rs"]
mod attention;
#[path = "basis.rs"]
mod basis;
#[path = "columns.rs"]
pub(super) mod columns;
#[path = "cover.rs"]
mod cover;
#[path = "hold.rs"]
mod hold;
#[path = "low.rs"]
mod low;
#[path = "mlp.rs"]
mod mlp;
#[path = "pair.rs"]
mod pair;
#[cfg(any(test, feature = "metal"))]
#[path = "rational.rs"]
mod rational;
#[path = "resident.rs"]
mod resident;
#[path = "residual.rs"]
mod residual;
#[cfg(test)]
#[path = "rotation.rs"]
mod rotation;
#[path = "rows.rs"]
mod rows;
#[cfg(feature = "metal")]
#[path = "trace.rs"]
mod trace;
use super::*;
use akita_pcs::custom_source::{SignedBlockDecoder, SignedBlockPoly};
use std::io::Read;
use std::sync::Arc;
const CHAT: &[u8] = b"atlas/research/qwen3-s13/causal-28/first-eos-151645/v1";
const DOMAIN: &[u8] = b"atlas/research/qwen3-s13/causal-28/greedy-4/v1";
const BODY: usize = 28;
const VOCAB: usize = 151936;
const SHARDS: usize = 38;
const VARS: usize = 24;
const TILES: usize = 16;
type Cfg = Signed<3>;

fn live(l: usize) -> usize {
    if l < BODY {
        15 * K * K
    } else {
        (VOCAB - (l - BODY) * AREA).min(AREA) * K
    }
}
fn weights(l: usize) -> Result<Vec<i16>> {
    let bytes = fs::read(format!("w{l:02}.i16"))?;
    if bytes.len() != 2 << VARS {
        return Err("weight bytes".into());
    }
    let w: Vec<_> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| i16::from_le_bytes(*b))
        .collect();
    let real = live(l);
    if w.iter().any(|x| !(-2048..2048).contains(x)) || w[real..].iter().any(|x| *x != 0) {
        return Err("registered range or padding".into());
    }
    Ok(w)
}
fn fingerprint(domain: &[u8], cat: &[u8], model: &[u8], reg: &[u8]) -> String {
    let h = digest(&[domain, b"model", cat, model, reg]);
    h.iter().map(|x| format!("{x:02x}")).collect()
}
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Mode {
    Short,
    Chat,
    Mlp,
    Rows,
    Aligned,
    Pair,
    Bundle,
    Columns,
    Six,
    Duo,
}
impl Mode {
    fn paired(self) -> bool {
        matches!(self, Self::Six | Self::Duo)
    }
    fn width(self) -> usize {
        if self.paired() {
            columns::layout().width()
        } else {
            7
        }
    }
}
fn plan(count: usize, path: &str) -> Result<()> {
    let m = catalog::<W>(vec![], "matrix.akita", VARS)?;
    let desc = PrecommittedProducer::try_new(m, W::committed_source_contract()?)?;
    let mut producers = vec![desc; SHARDS];
    if count > 1 {
        let d = catalog::<Cfg>(vec![], "digit.akita", VARS)?;
        assert_eq!(d.inner.digits.num_digits, 1);
        let desc = PrecommittedProducer::try_new(d, Cfg::committed_source_contract()?)?;
        producers.extend(vec![desc; count - 1]);
    }
    let p = catalog::<Cfg>(producers, path, VARS)?;
    assert_eq!(p.inner.digits.num_digits, 1);
    Ok(())
}

fn parse_groups(
    reg: &[u8],
    bits: &[u8],
    profiles: &CommittedGroupBatchProfile,
    anchors: usize,
) -> Result<Vec<CommittedGroup<F>>> {
    if reg.len() != anchors * 256 || anchors > profiles.precommitteds.len() {
        return Err("anchor count".into());
    }
    let mut groups = Vec::new();
    for (a, &p) in reg.as_chunks::<256>().0.iter().zip(&profiles.precommitteds) {
        groups.push(parse(p, a)?)
    }
    let mut online = bits;
    for p in profiles.precommitteds[anchors..].iter().chain([&profiles.final_group]) {
        let n = 8 * p.outer_compression_plan()?.terminal_coefficients();
        let (head, tail) = online.split_at_checked(n).ok_or("short digit commitments")?;
        groups.push(parse(*p, head)?);
        online = tail;
    }
    if !online.is_empty() {
        return Err("extra digit commitment".into());
    }
    Ok(groups)
}

pub(super) fn run(kind: Mode) -> Result<()> {
    let chat = kind != Mode::Short;
    let domain: &[u8] = match kind {
        Mode::Pair | Mode::Bundle | Mode::Duo => return pair::run(kind),
        Mode::Columns | Mode::Six => return columns::run(kind),
        Mode::Short => DOMAIN,
        Mode::Chat => CHAT,
        Mode::Aligned => b"atlas/research/qwen3-s13/causal-28/first-eos-151645/swiglu/aligned/v1",
        Mode::Rows => b"atlas/research/qwen3-s13/causal-28/first-eos-151645/swiglu/rows/v1",
        Mode::Mlp => b"atlas/research/qwen3-s13/causal-28/first-eos-151645/swiglu/v1",
    };
    let count = match kind {
        Mode::Short => 1,
        Mode::Chat => 4,
        Mode::Pair | Mode::Bundle | Mode::Columns | Mode::Six | Mode::Duo => unreachable!(),
        Mode::Mlp | Mode::Rows | Mode::Aligned => 7,
    };
    let mode = std::env::args().nth(1).ok_or("missing action")?;
    if mode == "plan" {
        return plan(count, "joint.akita");
    }
    let cat = fs::read("joint.akita")?;
    let model = fs::read("model")?;
    let register = mode == "register";
    let req = if register {
        vec![]
    } else {
        let path = std::env::args()
            .nth(3)
            .ok_or("expected public prompt and response file")?;
        fs::read(path)?
    };
    let streaming = chat && mode == "stream";
    let reg = if register { vec![] } else { fs::read("registered")? };
    let pin = if kind == Mode::Aligned {
        "57eef24203e2836c4c7c6d71041161a9e723590ee93a3b1cad54d7b6df4277a3"
    } else if kind == Mode::Rows {
        "0523795f8a88fe422be47f0f4435ee088d4e3c2b6c3be96f58650d772af19924"
    } else if kind == Mode::Mlp {
        "9a28d16a667c2cc555541f0a93236e77174b41cadc699e5b36d83d7acb37a528"
    } else if chat {
        "001035f9bd7f9724c8013a423c8709fa087bcb8570c3dcaa9356d2cb1dc49619"
    } else {
        "6ec9339ea83aacd3d219b2ce287d522b84758bd0b2d5e80da89c2e65637f9873"
    };
    if !register && fingerprint(domain, &cat, &model, &reg) != pin {
        return Err("wrong model registration".into());
    }
    let scheme = AkitaCommitmentScheme::<Cfg>::new(TrustedScheduleCatalog::<Cfg>::from_artifact_bytes(&cat, CHUNKS)?);
    let row = scheme.schedules().rows().next().ok_or("schedule")?;
    let profiles = row.profiles();
    let setup = scheme.setup_prover(VARS, SHARDS + count)?;
    if register || mode == "prove" || streaming {
        let wc = TrustedScheduleCatalog::<W>::from_artifact_bytes(&fs::read("matrix.akita")?, CHUNKS)?;
        let backend = CpuBackend::<F, E>::new(setup.expanded.clone())?;
        let mut anchors = vec![];
        let mut groups = vec![];
        let mut handles = vec![];
        let cache = aligned::Cache::new(kind == Mode::Aligned && !register, SHARDS + 7)?;
        let mut jobs = vec![(std::path::PathBuf::from("."), req)];
        if matches!(kind, Mode::Rows | Mode::Aligned) && mode == "prove" {
            for dir in std::env::args().skip(4).map(std::path::PathBuf::from) {
                let q = fs::read(dir.join("request"))?;
                jobs.push((dir, q));
            }
        }
        for (dir, req) in jobs {
            let ready = handles.len() == SHARDS;
            // A trusted anchor already exists. Prepare each handle while consuming
            // that shard for the row contraction, after the online commitment.
            let mut retain = |l: usize, w: Vec<i16>| -> Result<()> {
                let p = &profiles.precommitteds[l];
                // The checked padding is canonical zero. Akita zero-extends
                // short signed polynomials to the full Boolean domain.
                let mut w = w;
                w.truncate(live(l));
                w.shrink_to_fit();
                if kind == Mode::Aligned {
                    w = aligned::weights(w);
                }
                let source = aligned::import_weight(&backend, w, l, cache.as_ref())?;
                let c = backend.commit(&wc, &source, GroupContext::explicit(p))?;
                anchors.extend(coeff(&c.committed_group));
                if !register {
                    groups.push(c.committed_group);
                    handles.push(c.private_handle)
                }
                Ok(())
            };
            if register {
                for l in 0..SHARDS {
                    retain(l, weights(l)?)?
                }
                fs::write("registered", &anchors)?;
                println!(
                    "shards {} registered {} bytes, model {}",
                    SHARDS,
                    anchors.len(),
                    fingerprint(domain, &cat, &model, &anchors)
                );
                return Ok(());
            }
            let early = if chat {
                Some(TrustedScheduleCatalog::<Cfg>::from_artifact_bytes(
                    &fs::read("digit.akita")?,
                    CHUNKS,
                )?)
            } else {
                None
            };
            let mut input: Box<dyn Read> = if streaming {
                Box::new(std::io::stdin().lock())
            } else {
                Box::new(fs::File::open(dir.join("digits.i8"))?)
            };
            let mut bits = Vec::new();
            let mut digits = Vec::new();
            let mut online = Vec::new();
            // Only the registered schedule is needed before each slab is complete.
            // Delay all verifier randomness until the last bridge has arrived.
            for i in 0..count {
                let slab = Slab::load(&mut input, streaming)?;
                let (family, profile) = if i + 1 == count {
                    (scheme.schedules(), &profiles.final_group)
                } else {
                    (
                        early.as_ref().ok_or("early schedule")?,
                        &profiles.precommitteds[SHARDS + i],
                    )
                };
                digits.push(slab.clone());
                let poly = if kind == Mode::Aligned {
                    aligned::digit(SHARDS + i, SHARDS + 7, slab)?
                } else {
                    SignedBlockPoly::decoded_i8(slab, 1 << VARS, VARS)?
                };
                let source = aligned::import(&backend, poly, SHARDS + i, cache.as_ref())?;
                let c = backend.commit(family, &source, GroupContext::explicit(profile))?;
                bits.extend(coeff(&c.committed_group));
                online.push(c);
                eprintln!("committed table {}", i + 1);
            }
            let hints = if streaming {
                let mut h = Vec::new();
                input.take(64 << 20).read_to_end(&mut h)?;
                h
            } else {
                if input.read(&mut [0])? != 0 {
                    return Err("trailing digit source".into());
                }
                fs::read(dir.join("hints"))?
            };
            let bind = digest(&[domain, &cat, &model, &reg, &req, &hints, &bits]);
            let mut ch = new_prover_channel(domain);
            let ends = reduce_all(
                &mut ch,
                &bind,
                &model,
                &req,
                &hints,
                kind,
                Some(Raw {
                    retained: hold::Retained::default(),
                    ready,
                    cells: &digits,
                    cache: cache.as_deref(),
                    shared: None,
                    offset: 0,
                    retain: &mut retain,
                }),
            )?;
            drop(digits);
            if anchors != reg {
                return Err("weights differ from registration".into());
            }
            // Fresh online groups and Fiat-Shamir state on each request.
            // Weight handles are immutable and share their underlying storage.
            let (mut groups, mut handles) = (groups.clone(), handles.clone());
            for c in online {
                groups.push(c.committed_group);
                handles.push(c.private_handle);
            }
            let red = ch.narg_string().to_vec();
            let domain = digest(&[domain, &bind, &red]);
            let mut claims = Vec::new();
            for ((p, y), g) in ends.into_iter().zip(groups) {
                claims.push(PolynomialGroupClaims::new(p, vec![y], g)?)
            }
            let sel = SelectedProverOpeningData::from_committed_claims::<Cfg>(
                OpeningClaims::from_groups(claims)?,
                handles,
                scheme.schedules(),
            )?;
            eprintln!("joint reduction passed, opening {} groups", SHARDS + count);
            let pcs = scheme.batched_prove(&setup, sel, &backend, &domain, BasisMode::Lagrange)?;
            if let Some(cache) = &cache {
                cache.finish()?;
            }
            if streaming {
                fs::write(dir.join("hints"), &hints)?;
            }
            fs::write(dir.join("bits"), &bits)?;
            fs::write(dir.join("reduction"), &red)?;
            fs::write(dir.join("opening"), &pcs)?;
            let body = bits.len() + red.len() + pcs.len();
            println!(
                "commitment {} reduction {} opening {} core {body} bridges {} proof bytes {}",
                bits.len(),
                red.len(),
                pcs.len(),
                hints.len(),
                body + hints.len()
            );
        }
        return Ok(());
    }
    if mode != "verify" {
        return Err("expected plan, register, prove, stream or verify".into());
    }
    let hints = fs::read("hints")?;
    let bits = fs::read("bits")?;
    let red = fs::read("reduction")?;
    let pcs = fs::read("opening")?;
    let v = scheme.verifier(scheme.setup_verifier(&setup)?)?;
    let bind = digest(&[domain, &cat, &model, &reg, &req, &hints, &bits]);
    let mut ch = new_verifier_channel(domain, &red);
    let ends = reduce_all(&mut ch, &bind, &model, &req, &hints, kind, None)?;
    ch.check_eof()?;
    let domain = digest(&[domain, &bind, &red]);
    let groups = parse_groups(&reg, &bits, profiles, SHARDS)?;
    let mut claims = Vec::new();
    for ((p, y), g) in ends.into_iter().zip(&groups) {
        claims.push(PolynomialGroupClaims::new(p, vec![y], g)?)
    }
    let st = GroupBatchStatement::new(row.selection(), OpeningClaims::from_groups(claims)?)?;
    v.batched_verify(&pcs, &domain, st, BasisMode::Lagrange, SetupPolicy::Check(None))?;
    if chat {
        println!("verified first generated stop 151645");
    }
    let answer = u32::from_le_bytes(req[4..8].try_into()?);
    println!("accepted {answer} greedy prediction(s), {BODY} layers, {VOCAB} candidates each, one Akita batch of {} openings",SHARDS+count);
    Ok(())
}

use block::{checked, norm, rotate, take};

// Each 1024-channel bridge has one rounded output per row. Activation
// ranges are accepted only where the experiment's integer bounds apply.
fn bridge(src: &mut &[u8], width: u32, rows: usize) -> Result<Vec<i64>> {
    let mut values = Vec::with_capacity(rows * K);
    for _ in 0..rows * K {
        let x = i16::from_le_bytes(src.get(..2).ok_or("truncated bridge")?.try_into()?);
        *src = &src[2..];
        let y = if x == i16::MIN {
            let z = i32::from_le_bytes(src.get(..4).ok_or("truncated escape")?.try_into()?);
            *src = &src[4..];
            if (-32767..32768).contains(&z) {
                return Err("non-canonical escape".into());
            }
            i64::from(z)
        } else {
            i64::from(x)
        };
        values.push(checked(y, width)?);
    }
    Ok(values)
}
fn concat_rows(v: &[Vec<i64>]) -> Vec<i64> {
    let rows = v[0].len() / K;
    let mut a = Vec::with_capacity(rows * K * v.len());
    for i in 0..rows {
        for x in v {
            a.extend_from_slice(&x[i * K..(i + 1) * K])
        }
    }
    a
}
fn attention(bridges: &[Vec<i64>], gq: &[i64], gk: &[i64], trig: &[i64], exp: &[i64]) -> Result<Vec<i64>> {
    let q = norm(&concat_rows(&bridges[..2]), gq)?;
    let k = norm(&bridges[2], gk)?;
    let v = &bridges[3];
    let rows = v.len() / K;
    let mut out = vec![0; rows * 2 * K];
    for kv in 0..8 {
        let keys = (0..rows)
            .map(|s| rotate(&k[s * K + 128 * kv..], trig, s))
            .collect::<Result<Vec<_>>>()?;
        for h in 2 * kv..2 * kv + 2 {
            for s in 0..rows {
                let qr = rotate(&q[s * 2 * K + h * 128..], trig, s)?;
                let scores = keys[..=s]
                    .iter()
                    .map(|row| row.iter().zip(qr).map(|(&u, a)| u * a).sum::<i64>())
                    .collect::<Vec<_>>();
                let max = *scores.iter().max().unwrap();
                let wt = scores
                    .iter()
                    .map(|&score| exp[((max - score) >> 20).min(4095) as usize])
                    .collect::<Vec<_>>();
                let den = wt.iter().sum::<i64>();
                if den <= 0 {
                    return Err("attention denominator".into());
                }
                for i in 0..128 {
                    let num = wt
                        .iter()
                        .enumerate()
                        .map(|(j, &c)| c * v[j * K + kv * 128 + i])
                        .sum::<i64>();
                    out[s * 2 * K + h * 128 + i] = checked((2 * num + den).div_euclid(2 * den), 24)?;
                }
            }
        }
    }
    Ok(out)
}

const HEAD_TILES: usize = VOCAB.div_ceil(K);
const N_BODY: usize = BODY * 12;
const N_OPS: usize = N_BODY + HEAD_TILES;
const BIAS: i64 = 4 * ((1 << 27) - 1) / 7;
const AREA: usize = TILES * K;
const PLANES: usize = 1 << (VARS - 10);

include!("digit_reader.inc");

struct Check<const L: usize, const C: usize> {
    projected: Vec<E>,
    ids: Vec<usize>,
    a: Vec<E>,
    sel: Vec<E>,
    h: Vec<E>,
    xp: Vec<E>,
    selector: basis::Selector,
    goal: E,
    tables: Vec<Table>,
    terminal: Option<digit_reader::Plan>,
    gates: Vec<mlp::Gate<L, C>>,
}
struct Table {
    a: Vec<E>,
    lo: Vec<E>,
    offsets: Vec<E>,
    quad: Vec<E>,
    sparse: Vec<(usize, E)>,
    beta: E,
    tau: Vec<E>,
}

fn statement(model: &[u8], req: &[u8], capacity: usize, chat: bool) -> Result<Vec<usize>> {
    if model.len() != 267266 + capacity * 128 + usize::from(columns::certified()) * VOCAB
        || req.len() < 16
        || req.len() > 12 + capacity * 4
        || !req.len().is_multiple_of(4)
    {
        return Err("instance length".into());
    }
    let ids = req
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b) as usize)
        .collect::<Vec<_>>();
    let (prompt, answer) = (ids[0], ids[1]);
    if prompt == 0 || answer == 0 || prompt + answer + 2 != ids.len() || ids[2..].iter().any(|i| *i >= VOCAB) {
        return Err("prompt boundary or ID".into());
    }
    if columns::next_only() {
        if (prompt, answer) != (1024, 1) {
            return Err("expected exactly 1024 prompt tokens and one prediction".into());
        }
    } else if columns::prefix() {
        if (prompt, answer) != (24, 1001) || ids[2 + prompt..ids.len() - 1].contains(&151645) {
            return Err("wrong fixed prefix or early stop".into());
        }
    } else if chat && (ids.last() != Some(&151645) || ids[2 + prompt..ids.len() - 1].contains(&151645)) {
        return Err("first generated stop".into());
    }
    Ok(ids)
}

fn inputs<const L: usize, const C: usize>(
    ch: &mut impl ProofChannel,
    model: &[u8],
    req: &[u8],
    mut data: &[u8],
    kind: Mode,
    mut witness: Option<&mut Raw<'_>>,
    mut state: Option<&mut residual::State>,
) -> Result<(Check<L, C>, Vec<E>)> {
    let proving = witness.is_some();
    let mut retained = witness
        .as_deref_mut()
        .map(|r| std::mem::take(&mut r.retained))
        .unwrap_or_default();
    let chat = kind != Mode::Short;
    let compress = matches!(
        kind,
        Mode::Mlp | Mode::Rows | Mode::Aligned | Mode::Pair | Mode::Bundle | Mode::Columns | Mode::Six | Mode::Duo
    );
    let layout = columns::layout();
    let count = if kind.paired() {
        layout.d
    } else if chat {
        4
    } else {
        1
    };
    let row_bits = if layout.long() {
        layout.positions.next_power_of_two().ilog2() as usize
    } else if chat {
        5
    } else {
        3
    };
    let capacity = 1 << row_bits;
    let ids = statement(model, req, capacity, chat)?;
    let (prompt, answer) = (ids[0], ids[1]);
    let rows = prompt + answer - 1;
    let fits = if kind.paired() {
        rows <= layout.positions && answer <= layout.replies
    } else if chat {
        rows <= 30 && answer <= 12
    } else {
        BODY * rows * 54 + answer * HEAD_TILES * 9 <= PLANES
    };
    let linked = state.as_deref().is_some_and(residual::State::linked);
    let input_size = if linked { 0 } else { rows * K };
    if !fits || (compress && rows > layout.positions) || data.len() < input_size * 2 {
        return Err("witness capacity".into());
    }
    let ids = ids[2..].to_vec();
    let mut gains = &model[..BODY * 9216];
    let mut tables = &model[BODY * 9216..];
    let final_gain = take(&mut tables, 4, K);
    let trig = take(&mut tables, 1, 2 * capacity * 64);
    let exp = take(&mut tables, 1, 4096);
    let silu = take(&mut tables, 2, 513);
    let mut hidden = take(&mut data, 2, input_size);
    let input_rows = if columns::certified() {
        hidden.clone()
    } else {
        Vec::new()
    };
    let first = if matches!(
        kind,
        Mode::Rows | Mode::Aligned | Mode::Pair | Mode::Bundle | Mode::Columns | Mode::Six | Mode::Duo
    ) {
        Some(rows::first(
            ch,
            &ids[..rows],
            &hidden,
            witness,
            state.as_deref_mut().filter(|s| s.linked()),
        )?)
    } else {
        None
    };
    let r = if let Some(f) = &first {
        f.r.clone()
    } else {
        ext_challenges::<E, _>(ch, site(0, 1), 10)?
    };
    let time = ext_challenges::<E, _>(ch, site(0, 2), row_bits)?;
    let b = sc::equality(&time);
    let tau = ext_challenges::<E, _>(ch, site(0, 3), VARS)?;
    let tag_at = if cover::folded() {
        N_OPS + answer + 1
    } else if columns::certified() {
        N_OPS
    } else {
        N_OPS + answer
    };
    let key_count = tag_at + (if first.is_some() { 1 } else { rows }) + count + 1;
    let all = ext_challenges::<E, _>(
        ch,
        site(0, 4),
        key_count + if compress { layout.panels * 9 * (L + 2) } else { 0 },
    )?;
    let (tags, more) = all.split_at(key_count);
    let a = sc::equality(&r);
    let (sel, h) = if first.is_some() {
        (vec![], vec![])
    } else {
        (
            tags[N_OPS + answer..N_OPS + answer + rows].to_vec(),
            sc::equality(&ext_challenges::<E, _>(ch, site(0, 5), 10)?),
        )
    };
    let beta = &tags[tags.len() - count - 1..tags.len() - 1];
    let gamma = tags[tags.len() - 1];
    let gates = more
        .chunks_exact(9 * (L + 2))
        .enumerate()
        .map(|(j, panel_tags)| {
            // Never restart b at the beginning of a panel. For unused
            // panels the zero selector leaves only the gate checks.
            let start = 27 * j;
            let used = rows.saturating_sub(start).min(27);
            if used == 0 {
                mlp::Gate::new(1, &a, &[E::zero()], &tau, tags, panel_tags)
            } else {
                mlp::Gate::new(used, &a, &b[start..start + used], &tau, tags, panel_tags)
            }
        })
        .collect();
    let tag = tags[tag_at];
    let mut goal = if let Some(f) = &first {
        tag * f.claim
    } else {
        dot(&weighted(&hidden, &sel, K), &h)
    };
    let (mut selector, mut xp) = basis::Selector::new(kind.paired())?;
    let mut terminal = digit_reader::Plan::new(kind.paired(), proving, &time, gamma)?;
    let dense = terminal.as_ref().is_none_or(|p| p.compare);
    let cells = if dense { PLANES * count } else { 0 };
    let mut lo = vec![E::zero(); cells];
    let mut offsets = lo.clone();
    let mut quad = vec![gamma; cells]; // zero padding, except where overridden below
    let mut sparse = vec![];
    if let Some(s) = state.as_deref_mut() {
        goal += ext(scalar(1024)) * s.initial(ch, &a, &b, tags)?;
    }
    let qa = state.as_deref().is_some_and(residual::State::shared_qa);
    let live_mass = b[..rows].iter().copied().fold(E::zero(), |x, y| x + y);
    let mut u = 0;
    for l in 0..BODY {
        if chat && !kind.paired() && (l == 10 || l == 20) {
            u = l / 10 * PLANES;
        }
        let gi = take(&mut gains, 4, K);
        let gq = take(&mut gains, 4, 128);
        let gk = take(&mut gains, 4, 128);
        let go = take(&mut gains, 4, K);
        let mut y = Vec::new();
        for c in 0..12 {
            let gate = (5..8).contains(&c);
            let width = if gate {
                14
            } else if (8..11).contains(&c) {
                20
            } else {
                24
            };
            let omitted =
                (qa && c < 4) || (compress && (5..11).contains(&c)) || (state.is_some() && matches!(c, 4 | 11));
            let row = if omitted {
                vec![]
            } else {
                bridge(&mut data, width, rows)?
            };
            let (n, shift, bias) = if gate { (6, 16, 18724) } else { (4, 10, 292) };
            if let Some(plan) = terminal.as_mut() {
                plan.push(u, n - 1, 0, rows, -tags[l * 12 + c]);
                if omitted && !dense {
                    goal += tags[l * 12 + c] * live_mass * ext(scalar(bias));
                    u += (n - 1) * rows;
                    y.push(row);
                    continue;
                }
            }
            for (s, &mass) in b.iter().take(rows).enumerate() {
                let w = tags[l * 12 + c] * mass;
                goal += w * ext(scalar(bias));
                if !omitted {
                    let z = row[s * K..(s + 1) * K]
                        .iter()
                        .zip(&a)
                        .fold(E::zero(), |acc, (&y, &p)| acc + p * ext(scalar(y)));
                    goal += w * ext(scalar(1 << shift)) * z;
                }
                // The signed high limb in the dense layout contributes
                // the same tagged 512 or 32768 factor through the gate.
                for j in 0..n - usize::from(kind.paired()) {
                    if !dense {
                        u += 1;
                        continue;
                    }
                    lo[u] = -w * ext(scalar(1 << (3 * j)));
                    if j + 1 == n {
                        offsets[u] = gamma
                    } else {
                        quad[u] = E::zero()
                    }
                    u += 1;
                }
            }
            y.push(row)
        }
        let x = if let Some(s) = state.as_deref_mut() {
            s.projected(2 * l, &mut retained)?
        } else {
            retained.project(&b, rows, K, || norm(&hidden, &gi))?
        };
        selector.input(&mut xp, l * TILES, &x, &tags[l * 12..l * 12 + 4]);
        let mut timer = columns::Clock::start();
        let att = if qa {
            state.as_deref_mut().unwrap().attention(l, &mut retained)?
        } else {
            retained.project(&b, rows, 2 * K, || {
                let v = attention::replay(&y, &gq, &gk, &trig, &exp)?;
                timer.step("attention", l);
                Ok(v)
            })?
        };
        timer.step("attention_projection", l);
        for t in 0..2 {
            selector.input(
                &mut xp,
                l * TILES + 4 + t,
                &att[t * K..][..K],
                &tags[12 * l + 4..12 * l + 5],
            )
        }
        for (v, &o) in hidden.iter_mut().zip(&y[4]) {
            *v = checked(*v + o, 24)?
        }
        let post = if let Some(s) = state.as_deref_mut() {
            s.projected(2 * l + 1, &mut retained)?
        } else {
            retained.project(&b, rows, K, || norm(&hidden, &go))?
        };
        selector.input(&mut xp, l * TILES + 6, &post, &tags[l * 12 + 5..l * 12 + 11]);
        if !compress {
            let mut gated = vec![0; rows * 3 * K];
            for t in 0..3 {
                for i in 0..rows * K {
                    let g = y[5 + t][i];
                    let f = silu[(g.clamp(-256, 256) + 256) as usize] + (g - 256).max(0);
                    gated[(i / K * 3 + t) * K + i % K] = checked((f * y[8 + t][i] + 8) >> 4, 30)?;
                }
            }
            let down = weighted(&gated, &b, 3 * K);
            for t in 0..3 {
                selector.input(
                    &mut xp,
                    l * TILES + 12 + t,
                    &down[t * K..][..K],
                    &tags[12 * l + 11..12 * l + 12],
                )
            }
        }
        for (v, &d) in hidden.iter_mut().zip(&y[11]) {
            *v = checked(*v + d, 24)?
        }
    }
    retained.finish()?;
    let head_rows = if cover::folded() {
        let h = cover::Evidence::read(data, &ids)?;
        let s = state.as_deref_mut().ok_or("missing cover state")?;
        let f = s.exceptions(ch, &h, &a, &b)?;
        let output = s.projected(BODY * 2, &mut hold::Retained::default())?;
        selector.input(&mut xp, BODY * TILES, &output, &tags[N_BODY..N_OPS]);
        let (y, next) = h.terms(
            cover::buckets(model)?,
            &ids,
            &a,
            &b,
            tags,
            &mut lo,
            &mut quad,
            &mut sparse,
            terminal.as_mut(),
            u,
        )?;
        goal += y - tags[N_OPS + answer] * f;
        u = next;
        h.head.reps.len()
    } else if columns::certified() {
        let x = if let Some(s) = state.as_deref() {
            s.final_rows().to_vec()
        } else {
            norm(&hidden[(prompt - 1) * K..], &final_gain)?
        };
        let known = cover::Known::new(&ids, &x, &input_rows)?;
        let h = cover::Head::new(data, &x, &known)?;
        let output = h.project(&x, &b);
        selector.input(&mut xp, BODY * TILES, &output, &tags[N_BODY..N_OPS]);
        if let Some(plan) = terminal.as_mut() {
            let weights = h.reps.iter().map(|&i| b[cover::PROMPT - 1 + i]).collect();
            plan.representatives(u, weights, &tags[N_BODY..N_OPS]);
        }
        let mut terms = cover::Terms {
            bins: cover::buckets(model)?,
            ids: &ids,
            inputs: &input_rows,
            x: &x,
            a: &a,
            b: &b,
            tags,
            lo: &mut lo,
            quad: &mut quad,
        };
        let (y, next) = terms.append(&known, &h, u)?;
        goal += y;
        u = next;
        h.reps.len()
    } else {
        if data.len() != answer * 4 {
            return Err("winner bytes".into());
        }
        if chat && !kind.paired() {
            u = 3 * PLANES;
        }
        let wins = take(&mut data, 4, answer);
        let output = if let Some(s) = state.as_deref_mut() {
            s.projected(BODY * 2, &mut hold::Retained::default())?
        } else {
            weighted(
                &norm(&hidden[(prompt - 1) * K..], &final_gain)?,
                &b[prompt - 1..rows],
                K,
            )
        };
        let mut pref = vec![E::zero(); K + 1];
        for i in 0..K {
            pref[i + 1] = pref[i] + a[i]
        }
        selector.input(&mut xp, BODY * TILES, &output, &tags[N_BODY..N_BODY + HEAD_TILES]);
        for t in 0..HEAD_TILES {
            if let Some(plan) = terminal.as_mut() {
                plan.push(u, 9, prompt - 1, rows, tags[N_BODY + t]);
            }
            let col = t * K;
            let n = K.min(VOCAB - col);
            for s in 0..answer {
                let m = tags[N_BODY + t] * b[prompt - 1 + s];
                let label = ids[prompt + s];
                let bound = ((wins[s] + 512) >> 10) * 1024 + 511;
                let below = label.saturating_sub(col).min(n);
                goal += m * (ext(scalar(bound - BIAS)) * pref[n] - ext(scalar(1024)) * pref[below]);
                if label / K == t {
                    goal += tags[N_OPS + s] * ext(scalar(bound - wins[s] - BIAS))
                }
                for k in 0..9 {
                    let limb = ext(scalar(1 << (3 * k)));
                    if dense {
                        lo[u] = m * limb;
                        quad[u] = E::zero();
                    }
                    if label / K == t {
                        sparse.push((u * K + label % K, tags[N_OPS + s] * limb))
                    }
                    u += 1;
                }
            }
        }
        answer
    };
    debug_assert_eq!(
        u,
        (if kind.paired() {
            BODY * rows * 42
        } else if chat {
            3 * PLANES
        } else {
            BODY * rows * 54
        }) + head_rows * HEAD_TILES * 9
            + if cover::folded() { 9 * (answer - head_rows) } else { 0 }
    );
    let projected = if let Some(f) = first {
        selector.tied(&mut xp, &f, &a, tag);
        f.rows
    } else {
        vec![]
    };
    if let Some(plan) = terminal.as_ref() {
        plan.check_size(u, count * PLANES)?;
    }
    let tables = beta
        .iter()
        .enumerate()
        .map(|(j, &beta)| {
            let range = if dense { j * PLANES..(j + 1) * PLANES } else { 0..0 };
            Table {
                a: if dense { a.clone() } else { vec![] },
                lo: lo[range.clone()].to_vec(),
                offsets: offsets[range.clone()].to_vec(),
                quad: quad[range].to_vec(),
                sparse: sparse
                    .iter()
                    .filter(|(k, _)| k >> VARS == j)
                    .map(|(k, c)| (k % (1 << VARS), *c))
                    .collect(),
                beta,
                tau: tau.clone(),
            }
        })
        .collect();
    Ok((
        Check {
            projected,
            ids,
            a,
            sel,
            h,
            xp,
            selector,
            goal,
            tables,
            terminal,
            gates,
        },
        r,
    ))
}

// First eliminate the shared input index j. The initial term for a tied
// embedding read can use just the rows selected by the public IDs.
struct Raw<'a> {
    retained: hold::Retained,
    ready: bool,
    cells: &'a [Arc<Slab>],
    cache: Option<&'a aligned::Cache>,
    shared: Option<&'a rows::Shared>,
    offset: usize,
    retain: &'a mut dyn FnMut(usize, Vec<i16>) -> Result<()>,
}
fn contract(ids: &[usize], sel: &[E], a: &[E], source: &mut Raw<'_>) -> Result<(Vec<E>, Vec<E>)> {
    let mut full = Vec::with_capacity(SHARDS * AREA);
    let mut embed = vec![E::zero(); K];
    for l in 0..SHARDS {
        let w = weights(l)?;
        if l >= BODY {
            for (&id, &c) in ids.iter().zip(sel) {
                if id / AREA == l - BODY {
                    let start = (id % AREA) * K;
                    for j in 0..K {
                        embed[j] += c * ext(scalar(i64::from(w[start + j])))
                    }
                }
            }
        }
        for t in w.as_chunks::<{ K * K }>().0 {
            let mut y = vec![E::zero(); K];
            for (row, &c) in t.as_chunks::<K>().0.iter().zip(a) {
                for (z, &x) in y.iter_mut().zip(row) {
                    *z += c * ext(scalar(i64::from(x)))
                }
            }
            full.extend(y);
        }
        (source.retain)(l, w)?;
    }
    Ok((full, embed))
}

fn value(v: &[E], u: &[E], p: E) -> E {
    (0..v.len() / 2).fold(E::zero(), |s, i| s + get(v, i, p) * get(u, i, p))
}
fn cell_weight(point: &[E], i: usize) -> E {
    point.iter().enumerate().fold(E::one(), |s, (j, &x)| {
        s * if i >> j & 1 == 1 { x } else { E::one() - x }
    })
}
// The range test alone is invariant under complementing every cell
// of a word (d -> -d-1). The signed linear read cannot use that quotient.
// See Akita.WordFold for the two exact contributions.
struct Prefix {
    matrix: [[E; 4]; 4],
    mass: Vec<E>,
}
// One immutable three-bit source serves both the reduction and Akita.
struct Slab(Vec<Pack>, usize);
impl std::ops::Deref for Slab {
    type Target = [Pack];
    fn deref(&self) -> &[Pack] {
        &self.0[self.1..]
    }
}
impl SignedBlockDecoder for Slab {
    fn decode_i8(&self, start: usize, out: &mut [i8]) {
        let mut offset = 0;
        while offset < out.len() {
            let i = start + offset;
            let [x, y] = self[i / 8].words();
            let mut d = [0; 8];
            d[..4].copy_from_slice(&Pack::digits(x));
            d[4..].copy_from_slice(&Pack::digits(y));
            let n = (out.len() - offset).min(8 - i % 8);
            out[offset..offset + n].copy_from_slice(&d[i % 8..i % 8 + n]);
            offset += n;
        }
    }
}
impl Slab {
    fn load(input: &mut dyn Read, packed: bool) -> Result<Arc<Self>> {
        // Three is coprime to 16384, so the aligned sub-slice
        // starts within one page worth of Pack elements.
        let extra = if cfg!(feature = "metal") { 16384 } else { 0 };
        let mut words = Vec::<Pack>::with_capacity((1 << (VARS - 3)) + extra);
        let start = if extra == 0 {
            0
        } else {
            words.as_ptr().align_offset(extra)
        };
        if start > extra {
            return Err("digit alignment".into());
        }
        words.resize(start, Pack([0; 3]));
        let mut buf = [0u8; 8192];
        for _ in 0..(1 << (VARS - 13)) {
            if packed {
                let dst = &mut buf[..3072];
                input.read_exact(dst)?;
                words.extend(dst.as_chunks::<3>().0.iter().copied().map(Pack))
            } else {
                input.read_exact(&mut buf)?;
                for v in buf.as_chunks::<8>().0 {
                    let d = v.map(|b| b as i8);
                    if d.iter().any(|x| !(-4..4).contains(x)) {
                        return Err("digit source".into());
                    }
                    words.push(Pack::new(&d))
                }
            }
        }
        Ok(Arc::new(Self(words, start)))
    }
}
#[derive(Clone, Copy)]
#[repr(transparent)]
struct Pack([u8; 3]);
impl Pack {
    fn new(v: &[i8; 8]) -> Self {
        let word = |x: &[i8]| x.iter().rev().fold(0u16, |s, &x| 8 * s + (x + 4) as u16);
        let (x, y) = (word(&v[..4]), word(&v[4..]));
        Self([x as u8, ((x >> 8) | (y << 4)) as u8, (y >> 4) as u8])
    }
    fn words(self) -> [usize; 2] {
        let [a, b, c] = self.0.map(usize::from);
        [a + 256 * (b & 15), (b >> 4) + 16 * c]
    }
    fn digits(key: usize) -> [i8; 4] {
        std::array::from_fn(|i| ((key >> (3 * i)) & 7) as i8 - 4)
    }
}

// At depth j >= 2 the h-th piece of the address table contains
// eq(r[2..j],h) times all possible four-cell reads at r[0..2].
// Only the prover uses this table. No future challenge is assumed.
struct Reader {
    level: usize,
    depth: usize,
    lut: Vec<E>,
}
impl Reader {
    fn new(prover: bool) -> Result<Self> {
        let mut depth = 7;
        if prover {
            if let Ok(v) = std::env::var("AKITA_DIGIT_DEPTH") {
                depth = v.parse()?;
            }
            if !(2..=10).contains(&depth) {
                return Err("digit depth must be 2..10".into());
            }
        }
        Ok(Self {
            level: 0,
            depth,
            lut: vec![],
        })
    }
    fn advance(&mut self, r: E) {
        self.level += 1;
        match self.level {
            j if j >= self.depth => self.lut = vec![],
            1 => self.lut = pair_table(r).to_vec(),
            2 => {
                self.lut = (0..4096)
                    .map(|k| {
                        let x = self.lut[k % 64];
                        x + (self.lut[k / 64] - x) * r
                    })
                    .collect()
            }
            _ => {
                let n = self.lut.len();
                self.lut.resize(2 * n, E::zero());
                for i in 0..n {
                    let high = self.lut[i] * r;
                    self.lut[n + i] = high;
                    self.lut[i] -= high;
                }
            }
        }
    }
    #[inline]
    fn read(&self, src: &[Pack], idx: usize) -> E {
        let j = self.level;
        if j < 3 {
            let i = idx << j;
            let w = src[i / 8].words()[(i / 4) & 1];
            return match j {
                0 => ext(scalar(((w >> (3 * (i % 4))) & 7) as i64 - 4)),
                1 => self.lut[(w >> (3 * (i % 4))) & 63],
                _ => self.lut[w],
            };
        }
        let size = 1 << (j - 3);
        let data = &src[idx * size..(idx + 1) * size];
        data.iter().enumerate().fold(E::zero(), |s, (i, p)| {
            let [x, y] = p.words();
            s + self.lut[8192 * i + x] + self.lut[8192 * i + 4096 + y]
        })
    }
}

fn pair_table(r: E) -> [E; 64] {
    std::array::from_fn(|i| {
        let a = ext(scalar((i % 8) as i64 - 4));
        a + (ext(scalar((i / 8) as i64 - 4)) - a) * r
    })
}
impl Prefix {
    fn new(raw: &[Pack], z: &Table, planes: &[E]) -> Self {
        let suffix = sc::equality(&z.tau[2..10]);
        // Marginalize the shared row selector on both sides of the
        // four-cell boundary. No division by a challenge is required.
        let mut lane = [E::zero(); 4];
        let tail =
            z.a.as_chunks::<4>()
                .0
                .iter()
                .map(|q| {
                    let mut total = E::zero();
                    for (a, &b) in lane.iter_mut().zip(q) {
                        *a += b;
                        total += b
                    }
                    total
                })
                .collect::<Vec<_>>();
        let mut matrix = [[E::zero(); 4]; 4];
        let mut mass = vec![E::zero(); 2048];
        for (u, plane) in raw.as_chunks::<{ K / 8 }>().0.iter().enumerate() {
            let mut sums = [0i64; 4];
            let mut gram = [[0i64; 4]; 4];
            let mut reads = [E::zero(); 4];
            for (i, key) in plane.iter().flat_map(|p| p.words()).enumerate() {
                let d = Pack::digits(key);
                mass[key.min(4095 - key)] += planes[u] * suffix[i];
                for (a, &x) in d.iter().enumerate() {
                    let x = i64::from(x);
                    reads[a] += tail[i] * ext(scalar(x));
                    if z.quad[u] != E::zero() {
                        sums[a] += x;
                        for (b, &y) in d.iter().enumerate() {
                            gram[a][b] += x * i64::from(y)
                        }
                    }
                }
            }
            for a in 0..4 {
                let v = reads[a] * z.lo[u];
                let w = z.offsets[u] * ext(scalar(sums[a]));
                for (b, &c) in lane.iter().enumerate() {
                    matrix[a][b] += v * c + w + z.quad[u] * ext(scalar(gram[a][b]))
                }
            }
        }
        for &(k, c) in &z.sparse {
            for (a, row) in matrix.iter_mut().enumerate() {
                row[k % 4] += c * ext(scalar(i64::from(Pack::digits(raw[k / 8].words()[(k / 4) & 1])[a])))
            }
        }
        Self { matrix, mass }
    }
    fn merge(&mut self, next: Self) {
        for (a, b) in self.matrix.iter_mut().flatten().zip(next.matrix.into_iter().flatten()) {
            *a += b
        }
        for (a, b) in self.mass.iter_mut().zip(next.mass) {
            *a += b
        }
    }
    fn bilinear(&self, v: [E; 4]) -> E {
        v.iter()
            .zip(&self.matrix)
            .fold(E::zero(), |s, (&x, row)| s + x * dot(&v, row))
    }
    fn message(&self, z: &Table, point: &[E]) -> [E; 9] {
        let mut result = [E::zero(); 9];
        if point.is_empty() {
            let mut pair_mass = [E::zero(); 32];
            for (k, &w) in self.mass.iter().enumerate() {
                let (lo, hi) = (k % 64, k / 64);
                pair_mass[lo.min(63 - lo)] += w * (E::one() - z.tau[1]);
                pair_mass[hi] += w * z.tau[1];
            }
            for (v, t) in result.iter_mut().zip(samples()) {
                let x = E::one() - t;
                let zero = E::zero();
                let eval = pair_table(t);
                let h = pair_mass
                    .iter()
                    .zip(eval)
                    .fold(zero, |s, (&m, a)| s + m * range_test(a));
                *v = self.bilinear([x, t, zero, zero]) + self.bilinear([zero, zero, x, t]) + factor(z.tau[0], t) * h
            }
        } else {
            let r = point[0];
            let eval = pair_table(r);
            let p = factor(z.tau[0], r);
            for (v, t) in result.iter_mut().zip(samples()) {
                let h = self.mass.iter().enumerate().fold(E::zero(), |s, (k, &m)| {
                    let x = eval[k % 64];
                    let y = eval[k / 64];
                    s + m * range_test(x + (y - x) * t)
                });
                let x = E::one() - r;
                let y = E::one() - t;
                *v = self.bilinear([x * y, r * y, x * t, r * t]) + p * factor(z.tau[1], t) * h
            }
        }
        result
    }
}

// Akita.Moments. One row per four-cell key. The 25 mixed moments
// replace the range polynomial only, never the signed numerical read.
struct Moments {
    powers: Vec<[E; 9]>,
    rows: Vec<[E; 9]>,
}
impl Moments {
    fn new(reader: &Reader) -> Self {
        debug_assert_eq!(reader.lut.len(), 4096);
        let powers = reader
            .lut
            .iter()
            .map(|&x| {
                let mut values = [E::one(); 9];
                values[1] = x + x + E::one();
                for i in 2..9 {
                    values[i] = values[i - 1] * values[1]
                }
                values
            })
            .collect();
        Self {
            powers,
            rows: vec![[E::zero(); 9]; 4096],
        }
    }
    #[inline]
    fn add(&mut self, p: Pack, w: E) {
        let [x, y] = p.words();
        if x == y && x.is_multiple_of(585) {
            return;
        }
        let row = &mut self.rows[x];
        row[0] += w;
        for (v, &q) in row[1..].iter_mut().zip(&self.powers[y][1..]) {
            *v += w * q;
        }
    }
    fn samples(self, pts: [E; 9]) -> [E; 9] {
        let mut sums = [E::zero(); 25];
        for (p, row) in self.powers.iter().zip(self.rows) {
            for r in 0..=4 {
                for j in 0..=2 * r {
                    sums[r * r + j] += p[j] * row[2 * r - j];
                }
            }
        }
        let div = ext(scalar(256)).inverse().unwrap();
        pts.map(|t| {
            let mut z = E::zero();
            let mut u = [E::one(); 9];
            let mut v = u;
            for j in 1..=8 {
                u[j] = u[j - 1] * (E::one() - t);
                v[j] = v[j - 1] * t;
            }
            for (r, c) in [11025, -12916, 1974, -84, 1].into_iter().enumerate() {
                let mut choose = 1;
                for j in 0..=2 * r {
                    z += sums[r * r + j] * u[j] * v[2 * r - j] * ext(scalar(c * choose));
                    choose = choose * (2 * r - j) as i64 / (j + 1) as i64;
                }
            }
            z * div
        })
    }
}

// A pair of three-bit cells has only 64 possible folded values, for
// every first challenge. Four consecutive cells have 4,096 keys. The
// actual row weights remain in full precision and can differ at every cell.
struct DigitFold<'a> {
    low: low::Mode,
    projected: Vec<E>,
    raw: &'a [Pack],
    classes: Vec<E>,
    prior: E,
    grid: [E; 10],
    data: Vec<E>,
    column: Vec<E>,
    planes: Vec<E>,
    tail: Vec<E>,
    quad: Vec<E>,
}
fn samples() -> [E; 9] {
    [0, 2, 3, 4, 5, 6, 7, 8, 9].map(|i| ext(scalar(i)))
}
fn factor(y: E, x: E) -> E {
    E::one() - y + x * (y + y - E::one())
}
impl<'a> DigitFold<'a> {
    fn new(raw: &'a [Pack], z: &Table, low: low::Mode) -> Self {
        let planes = sc::equality(&z.tau[10..]);
        Self {
            low,
            projected: vec![],
            raw,
            classes: vec![],
            prior: E::zero(),
            grid: [E::zero(); 10],
            data: Vec::new(),
            column: z.a.clone(),
            planes,
            tail: Vec::new(),
            quad: z.quad.clone(),
        }
    }
    fn read(&self, reader: &Reader, i: usize) -> E {
        if self.data.is_empty() {
            reader.read(self.raw, i)
        } else {
            self.data[i]
        }
    }
    fn message(&mut self, z: &Table, point: &[E], reader: &Reader) -> Result<[E; 9]> {
        let j = point.len();
        debug_assert!(j >= 2);
        let mut msg = [E::zero(); 9];
        let pts = samples();
        if j >= 10 {
            for (dst, t) in msg.iter_mut().zip(pts) {
                for i in 0..self.data.len() / 2 {
                    *dst += polynomial(
                        get(&self.data, i, t),
                        get(&self.tail, i, t),
                        get(&self.quad, i, t),
                        get(&self.planes, i, t),
                        true,
                    )
                }
            }
            return Ok(msg);
        }
        let weight = z.beta * sc::product_point(&z.tau[..j], point);
        let (mut msg, mut numbers) = if !self.projected.is_empty() && self.low.gpu() {
            #[cfg(feature = "metal")]
            {
                let m = low::range(self, z, reader, j, self.low != low::Mode::Direct)?;
                if self.low == low::Mode::Check
                    && j == 2
                    && reader.depth > 2
                    && m[..8] != low::range(self, z, reader, j, false)?[..8]
                {
                    return Err("third-round grid disagreement".into());
                }
                (m, [E::zero(); 3])
            }
            #[cfg(not(feature = "metal"))]
            return Err("low range grid unavailable".into());
        } else {
            self.statistics(z, j, reader, self.projected.is_empty())
        };
        if !self.projected.is_empty() {
            numbers = low::numeric(&self.projected, &self.column);
            if self.low == low::Mode::Check {
                let (reference, expected) = self.statistics(z, j, reader, true);
                if numbers != expected || msg[..8] != reference[..8] {
                    return Err(format!("low range or numeric mismatch at round {}", j + 1).into());
                }
            }
        }
        let [f0, f1, f2] = numbers;
        let g = &mut self.grid;
        let t = z.tau[j];
        if t == E::zero() {
            g[0] = self.prior;
            g[1] = msg[0];
            msg[0] = self.prior;
        } else {
            g[0] = msg[0];
            g[1] = (self.prior - (E::one() - t) * g[0]) * t.inverse().unwrap()
        }
        g[2..9].copy_from_slice(&msg[1..8]);
        // Vanishing ninth difference before multiplying by eq(tau_j,t).
        g[9] = g[0]
            + ext(scalar(9)) * (g[8] - g[1])
            + ext(scalar(36)) * (g[2] - g[7])
            + ext(scalar(84)) * (g[6] - g[3])
            + ext(scalar(126)) * (g[4] - g[5]);
        msg[8] = g[9];
        for (dst, t) in msg.iter_mut().zip(pts) {
            *dst = (*dst) * weight * factor(z.tau[j], t) + f0 + (f1 - f0) * t + f2 * t * (t - E::one());
            for &(k, c) in &z.sparse {
                let ii = (k >> j) & !1;
                let x = self.read(reader, ii);
                let y = self.read(reader, ii + 1);
                let select = if k >> j & 1 == 1 { t } else { E::one() - t };
                *dst += c * cell_weight(point, k) * select * (x + (y - x) * t)
            }
        }
        Ok(msg)
    }

    fn statistics(&self, z: &Table, j: usize, reader: &Reader, numeric: bool) -> ([E; 9], [E; 3]) {
        let mut msg = [E::zero(); 9];
        let pts = samples();
        let width = 1 << (9 - j);
        let suffix = sc::equality(&z.tau[j + 1..10]);
        let mut moments = (j == 2 && reader.depth > 2).then(|| Moments::new(reader));
        let [mut f0, mut f1, mut f2] = [E::zero(); 3];
        for u in 0..PLANES {
            let (lo, b, q) = (z.lo[u], z.offsets[u], self.quad[u]);
            for (i, &c) in suffix.iter().enumerate() {
                let idx = 2 * (u * width + i);
                let scale = c * self.planes[u];
                let (x, y) = (self.read(reader, idx), self.read(reader, idx + 1));
                if let Some(m) = &mut moments {
                    m.add(self.raw[idx / 2], scale);
                } else {
                    // Evaluate eight samples of the octal term only.
                    msg[0] += scale * range_test(if z.tau[j] == E::zero() { y } else { x });
                    let delta = y - x;
                    let mut at = y;
                    for dst in &mut msg[1..8] {
                        at += delta;
                        *dst += scale * range_test(at);
                    }
                }
                if !numeric {
                    continue;
                }
                let left = self.column[2 * i] * lo + b + q * x;
                let right = self.column[2 * i + 1] * lo + b + q * y;
                f0 += x * left;
                f1 += y * right;
                f2 += (y - x) * (right - left)
            }
        }
        if let Some(m) = moments {
            let mut grid = pts;
            if z.tau[j] == E::zero() {
                grid[0] = E::one();
            }
            msg = m.samples(grid);
        }
        (msg, [f0, f1, f2])
    }
    fn advance(&mut self, z: &Table, point: &[E], reader: &Reader) {
        let j = point.len() - 1;
        let t = point[j];
        if j == 1 {
            // The per-slab four-cell histogram predates merging with H.
            let pairs = pair_table(point[0]);
            for (k, m) in std::mem::take(&mut self.classes).into_iter().enumerate() {
                let x = pairs[k % 64];
                self.prior += m * range_test(x + (pairs[k / 64] - x) * t);
            }
        } else if (2..9).contains(&j) {
            let mut v = self.grid;
            self.prior = v[0];
            let mut coeff = E::one();
            for d in 1..=8 {
                for i in 0..9 - d {
                    v[i] = v[i + 1] - v[i]
                }
                coeff *= (t - ext(scalar(d as i64 - 1))) * ext(scalar(d as i64)).inverse().unwrap();
                self.prior += coeff * v[0]
            }
        }
        if j + 1 == reader.depth {
            self.data = (0..(1 << (VARS - reader.depth)))
                .map(|i| {
                    let x = reader.read(self.raw, 2 * i);
                    x + t * (reader.read(self.raw, 2 * i + 1) - x)
                })
                .collect();
        } else if j >= reader.depth {
            fold(&mut self.data, t)
        }
        if j < 10 {
            fold(&mut self.column, t);
            if !self.projected.is_empty() {
                fold(&mut self.projected, t);
            }
        }
        if j == 9 {
            let scale = z.beta * sc::product_point(&z.tau[..10], point);
            for i in 0..PLANES {
                self.planes[i] *= scale;
                self.tail.push(self.column[0] * z.lo[i] + z.offsets[i])
            }
            for &(k, c) in &z.sparse {
                self.tail[k / K] += c * cell_weight(point, k)
            }
        }
        if j >= 10 {
            fold(&mut self.planes, t);
            fold(&mut self.quad, t);
            fold(&mut self.tail, t);
        }
    }
}

type Evaluations = Vec<(Vec<E>, E)>;
fn reduce_all(
    ch: &mut impl ProofChannel,
    bind: &[u8],
    model: &[u8],
    req: &[u8],
    hints: &[u8],
    kind: Mode,
    digits: Option<Raw<'_>>,
) -> Result<Evaluations> {
    if kind.paired() {
        reduce_layout::<21, 8>(ch, bind, model, req, hints, kind, digits, None)
    } else {
        reduce_layout::<19, 4>(ch, bind, model, req, hints, kind, digits, None)
    }
}

fn reduce_layout<const L: usize, const C: usize>(
    ch: &mut impl ProofChannel,
    bind: &[u8],
    model: &[u8],
    req: &[u8],
    hints: &[u8],
    kind: Mode,
    mut digits: Option<Raw<'_>>,
    mut state: Option<&mut residual::State>,
) -> Result<Evaluations> {
    let mut clock = columns::Clock::start();
    public_bytes(ch, site(0, 0), bind)?;
    let (mut z, r) = inputs::<L, C>(ch, model, req, hints, kind, digits.as_mut(), state.as_deref_mut())?;
    clock.step("inputs", 0);
    let count = z.tables.len();
    let mut goal = z.goal;
    let mut xp = std::mem::take(&mut z.xp);
    let mut hx = std::mem::take(&mut z.h);
    let active = z.ids[..z.sel.len()]
        .iter()
        .map(|id| BODY + *id / AREA)
        .collect::<BTreeSet<_>>();
    let compact = matches!(kind, Mode::Columns | Mode::Bundle | Mode::Six | Mode::Duo);
    let nw = if compact { columns::NW } else { SHARDS };
    if compact && !active.is_empty() {
        return Err("separate embedding not allowed".into());
    }
    let ordinary = (0..nw).filter(|l| !active.contains(l)).collect::<Vec<_>>();
    let mut reader = Reader::new(digits.is_some())?;
    let offset = digits.as_ref().map_or(0, |d| d.offset);
    let cache = digits.as_ref().and_then(|d| d.cache);
    let aux = digits.as_ref().map(|d| &d.cells[count..]);
    let shared = digits.as_ref().and_then(|d| d.shared);
    let (mut private_w, mut e, mut witness) = if let Some(mut src) = digits {
        let (w, e) = if matches!(
            kind,
            Mode::Rows | Mode::Aligned | Mode::Pair | Mode::Bundle | Mode::Columns | Mode::Six | Mode::Duo
        ) {
            (std::mem::take(&mut z.projected), vec![])
        } else {
            contract(&z.ids, &z.sel, &z.a, &mut src)?
        };
        let mode = low::Mode::read(kind.paired())?;
        let mut folds = src
            .cells
            .iter()
            .zip(&z.tables)
            .map(|(cells, table)| DigitFold::new(cells, table, mode))
            .collect::<Vec<_>>();
        use rayon::prelude::*;
        let (parallel, bins) = low::bins(&z.tables[0].tau, kind.paired())?;
        let build = |(fold, table): (&mut DigitFold<'_>, &Table)| -> std::result::Result<Prefix, &'static str> {
            let candidate = if mode == low::Mode::Stock {
                None
            } else {
                low::prefix(fold.raw, table, &fold.planes, bins.as_ref())
            };
            let mut q = if let Some((q, s)) = candidate {
                if mode == low::Mode::Check {
                    let reference = Prefix::new(fold.raw, table, &fold.planes);
                    if reference.matrix != q.matrix || reference.mass != q.mass {
                        return Err("low prefix disagreement");
                    }
                }
                fold.projected = s;
                q
            } else {
                Prefix::new(fold.raw, table, &fold.planes)
            };
            fold.classes = q.mass.clone();
            for m in &mut q.mass {
                *m *= table.beta
            }
            Ok(q)
        };
        let partials: std::result::Result<Vec<_>, _> = if parallel {
            folds.par_iter_mut().zip(&z.tables).map(build).collect()
        } else {
            folds.iter_mut().zip(&z.tables).map(build).collect()
        };
        let mut prefix = partials?
            .into_iter()
            .reduce(|mut sum, piece| {
                sum.merge(piece);
                sum
            })
            .ok_or("empty digit tables")?;
        if mode != low::Mode::Stock {
            eprintln!(
                "low projections {} tables {} check {}",
                folds.iter().filter(|d| !d.projected.is_empty()).count(),
                folds.len(),
                mode == low::Mode::Check
            );
        }
        clock.step("prefix_d", 0);
        if let Some(raw) = aux {
            if raw.len() != z.gates.len() * 3 {
                return Err("panel input count".into());
            }
            let tau = &z.tables[0].tau;
            if parallel {
                let pieces = z
                    .gates
                    .par_iter_mut()
                    .zip(raw.as_chunks::<3>().0)
                    .map(|(gate, cells)| {
                        let mut mass = vec![E::zero(); 2048];
                        gate.prepare(cells, tau, &mut mass, bins.as_ref().map(|b| b.inner.as_slice()))
                            .map_err(|e| e.to_string())?;
                        Ok(mass)
                    })
                    .collect::<std::result::Result<Vec<_>, String>>()?;
                for piece in pieces {
                    for (x, y) in prefix.mass.iter_mut().zip(piece) {
                        *x += y;
                    }
                }
            } else {
                for (gate, cells) in z.gates.iter_mut().zip(raw.as_chunks::<3>().0) {
                    gate.prepare(cells, tau, &mut prefix.mass, None)?
                }
            }
        }
        if let Some(dir) = std::env::var_os("AKITA_PROBE_DIR") {
            // Offline GPU differential test only, never passed to the verifier.
            let bytes =
                z.a.iter()
                    .chain(&w)
                    .flat_map(|x| x.coeffs)
                    .flat_map(|x| x.to_canonical_u64().to_le_bytes())
                    .collect::<Vec<_>>();
            fs::write(std::path::PathBuf::from(dir).join("projection.bin"), bytes)?;
        }
        (w, e, Some((prefix, folds)))
    } else {
        Default::default()
    };
    let mut common = shared.map(|s| s.at(&[])).transpose()?;
    let mut u = Vec::with_capacity(VARS);
    let mut transfer: Option<mlp::Transfer> = None;
    let mut ends = vec![(vec![], E::zero()); nw + count];
    let probe = std::env::var_os("AKITA_PROBE_DIR").filter(|_| witness.is_some());
    let mut range_check = z.tables[0].tau.clone();
    clock.step("prefix_h", 0);
    for j in 0..VARS {
        let w = common.as_deref().unwrap_or(&private_w);
        let mut msg = [E::zero(); 9];
        if let Some((prefix, ds)) = &mut witness {
            if j < 2 {
                msg = prefix.message(&z.tables[0], &u);
            } else {
                for (d, table) in ds.iter_mut().zip(&z.tables) {
                    for (x, y) in msg.iter_mut().zip(d.message(table, &u, &reader)?) {
                        *x += y
                    }
                }
            }
            if probe.is_some() && (2..10).contains(&j) {
                range_check.push(ds[0].prior);
                range_check.extend(ds[0].grid);
            }
            clock.step("digits", j);
            if !e.is_empty() {
                for (v, t) in msg.iter_mut().zip(samples()) {
                    *v += value(&e, &hx, t)
                }
            }
            if j < 14 {
                for (v, t) in msg.iter_mut().zip(z.selector.message(j, w, &xp)?) {
                    *v += t
                }
            }
        }
        clock.step("weights", j);
        if j < 18 {
            if let Some(raw) = aux {
                for (gate, cells) in z.gates.iter().zip(raw.as_chunks::<3>().0) {
                    for (a, x) in msg.iter_mut().zip(gate.message(&u, w, cells, &reader)?) {
                        *a += x
                    }
                }
            }
        }
        if let Some(t) = &transfer {
            t.add(&mut msg);
        }
        clock.step("gate", j);
        if j < 14 {
            common = None;
        }
        let p = high_round(ch, j, &mut msg, &mut goal)?;
        if let Some(t) = &mut transfer {
            t.advance(p);
        }
        u.push(p);
        if j < 14 {
            z.selector.advance(j, &mut xp, p)?
        }
        fold(&mut hx, p);
        if let Some((_, ds)) = &mut witness {
            if j < 14 {
                if let Some(s) = shared {
                    common = Some(s.at(&u)?)
                } else {
                    fold(&mut private_w, p)
                }
            }
            fold(&mut e, p);
            for (d, table) in ds.iter_mut().zip(&z.tables) {
                d.advance(table, &u, &reader)
            }
        }
        // The ten within-tile coordinates are fixed. The same
        // injection now acts on the weights and all 84 down tags.
        if compact && j == 9 {
            if let Some(s) = state.as_deref_mut() {
                s.lift(ch, &u, &mut xp)?;
            }
            columns::prune(&mut xp, 1);
            if witness.is_some() && shared.is_none() {
                columns::prune(&mut private_w, 1);
            }
        }
        let w = common.as_deref().unwrap_or(&private_w);
        if !z.gates.is_empty() {
            if j < 18 {
                for (i, gate) in z.gates.iter_mut().enumerate() {
                    gate.advance(j, p, aux.map(|s| &s[3 * i..3 * i + 3]), &reader)
                }
            }
            if j == 9 {
                mlp::Gate::columns(&mut z.gates, ch, w, &mut xp, &mut goal, compact)?
            }
            if j == 17 {
                if mlp::projected() {
                    transfer = Some(mlp::Transfer::start(&mut z.gates, witness.is_some(), ch, &mut goal)?);
                } else {
                    mlp::Gate::retire(&mut z.gates, ch, &mut goal)?
                }
            }
        }
        if let Some((_, ds)) = &witness {
            if let Some(cache) = cache {
                if compact {
                    if j == 3 && offset == 0 {
                        columns::save_weights(cache, w, &u, &r)?;
                    }
                    if j + 1 == cache.digit_depth(offset) {
                        let k = nw + offset;
                        for (i, d) in ds.iter().enumerate() {
                            cache.save(k + i, &u, &d.data)?;
                        }
                        for (panel, gate) in z.gates.iter().enumerate() {
                            for i in 0..3 {
                                cache.save(k + count + 3 * panel + i, &u, &gate.partial(i, j + 1))?;
                            }
                        }
                    }
                } else {
                    match j + 1 {
                        1 if offset == 0 => {
                            let prefix = [&u[..1], &r[7..], &r[..7]].concat();
                            for (l, v) in w.as_chunks::<{ AREA / 2 }>().0.iter().enumerate() {
                                cache.save(l, &prefix, v)?;
                            }
                        }
                        12 => {
                            for (l, d) in ds.iter().enumerate() {
                                cache.save(SHARDS + offset + l, &u, &d.data)?;
                            }
                            let gate = z.gates.first().ok_or("missing gate")?;
                            let last = if kind == Mode::Pair && offset == 0 { 3 } else { 2 };
                            for tile in 0..last {
                                cache.save(SHARDS + offset + 4 + tile, &u, &gate.partial(tile, 12))?;
                            }
                        }
                        13 if kind != Mode::Pair || offset != 0 => cache.save(
                            SHARDS + offset + 6,
                            &u,
                            &z.gates.first().ok_or("missing gate")?.partial(2, 13),
                        )?,
                        _ => (),
                    }
                }
            }
            if j + 1 == reader.depth {
                let folds = ds.iter().map(|d| d.data.capacity()).sum::<usize>()
                    + z.gates.iter().map(mlp::Gate::capacity).sum::<usize>();
                let keys = (count + aux.map_or(0, |a| a.len())) * (1 << (VARS - 3)) * size_of::<Pack>();
                eprintln!(
                    "digit depth {} packed {} expanded {} lookup {} bytes",
                    reader.depth,
                    keys,
                    folds * size_of::<E>(),
                    reader.lut.capacity() * size_of::<E>()
                );
            }
            reader.advance(p)
        }
        if j == 9 && !active.is_empty() {
            // At the new column point a dense row check and the selected
            // row check become two linear forms on the same 16,384 values.
            let hv = hx[0];
            hx.clear();
            e.clear();
            let col = sc::equality(&u);
            for &l in &active {
                let from = hx.len();
                for c in &mut xp[l * TILES..(l + 1) * TILES] {
                    hx.extend(z.a.iter().map(|&a| a * *c));
                    *c = E::zero();
                }
                for (&id, &s) in z.ids.iter().zip(&z.sel) {
                    if id / AREA == l - BODY {
                        hx[from + id % AREA] += s * hv
                    }
                }
                if witness.is_some() {
                    for row in weights(l)?.as_chunks::<K>().0 {
                        e.push(
                            row.iter()
                                .zip(&col)
                                .fold(E::zero(), |sum, (&v, &a)| sum + a * ext(scalar(i64::from(v)))),
                        );
                    }
                }
            }
        }
        if j == 13 {
            let w = common.as_deref().unwrap_or(&private_w);
            let mut claim = ordinary
                .iter()
                .map(|&l| w.get(l).copied().unwrap_or(E::zero()))
                .collect::<Vec<_>>();
            exchange_extension_group::<F, E, _>(ch, site(2, 0), &mut claim)?;
            let wp = [&u[..10], &r[..], &u[10..14]].concat();
            for (&l, &y) in ordinary.iter().zip(&claim) {
                goal -= y * xp[l];
                ends[l] = (wp.clone(), y)
            }
        }
        clock.step("advance", j);
    }
    if let Some(dir) = probe {
        let dest = std::path::PathBuf::from(dir);
        if let Some(cache) = cache {
            cache.export(&dest)?;
        }
        for (name, values) in [("point.bin", &u), ("range.bin", &range_check)] {
            let bytes = values
                .iter()
                .flat_map(|x| x.coeffs)
                .flat_map(|x| x.to_canonical_u64().to_le_bytes())
                .collect::<Vec<_>>();
            fs::write(dest.join(name), bytes)?;
        }
    }
    let mut claim = vec![E::zero(); active.len() + count];
    if let Some((_, ds)) = witness {
        claim[..active.len()].copy_from_slice(&e);
        for (v, d) in claim[active.len()..].iter_mut().zip(ds) {
            *v = d.data[0]
        }
    }
    exchange_extension_group::<F, E, _>(ch, site(2, 1), &mut claim)?;
    for (i, &l) in active.iter().enumerate() {
        goal -= claim[i] * hx[i];
        ends[l] = (u.clone(), claim[i])
    }
    let plane = sc::equality(&u[10..]);
    let row = sc::equality(&u[..10]);
    let digit_values = z
        .terminal
        .as_ref()
        .map(|p| p.eval(&u[10..], &plane, z.tables.len()))
        .transpose()?;
    let projected = dot(&z.a, &row);
    for (i, table) in z.tables.iter().enumerate() {
        let y = claim[active.len() + i];
        let dense = || {
            let mut linear = dot(&table.lo, &plane) * dot(&table.a, &row) + dot(&table.offsets, &plane);
            for &(k, c) in &table.sparse {
                linear += c * cell_weight(&u, k)
            }
            (linear, dot(&table.quad, &plane))
        };
        let (linear, quad) = if let Some(ref values) = digit_values {
            let [low, quad] = values[i];
            let mut linear = low * projected;
            for &(k, c) in &table.sparse {
                linear += c * plane[k / K] * row[k % K]
            }
            if z.terminal.as_ref().unwrap().compare
                && (low != dot(&table.lo, &plane)
                    || table.offsets.iter().any(|x| !x.is_zero())
                    || (linear, quad) != dense())
            {
                return Err("terminal digit coefficient".into());
            }
            (linear, quad)
        } else {
            dense()
        };
        goal -= polynomial(y, linear, quad, table.beta * sc::product_point(&table.tau, &u), true);
        ends[nw + i] = (u.clone(), y);
    }
    if let Some(t) = transfer {
        t.finish(ch, &u, &mut goal, &mut ends)?;
    } else {
        for gate in z.gates {
            gate.bind(&u, &mut ends)
        }
    }
    if goal != E::zero() {
        return Err("terminal identity".into());
    }
    if matches!(kind, Mode::Aligned | Mode::Columns | Mode::Six) {
        for (i, (point, _)) in ends.iter_mut().enumerate() {
            *point = aligned::permute(i, point, nw + kind.width());
        }
    }
    clock.step("terminal", 0);
    Ok(ends)
}
