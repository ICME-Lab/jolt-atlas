//! End-to-end public evaluation. Both roles execute this function,
//! including all integer checks and transcript operations.
use crate::{
    check,
    dictionary::Alphabet,
    forward::{self, Engine, Trace},
    joint::{self, Instance},
    linear::Linear,
    matrix,
    model::*,
    moments,
    pcs::{Group, Query, Registration, Secret},
    policy::{Report, Request},
    ranges::Range,
    trace::{self, Advice, PLANES},
    vocab::Top,
    wire::Wire,
    Result,
};
use serde::Serialize;
use std::time::Instant;

#[derive(Serialize)]
pub struct Profile {
    pub phase: &'static str,
    pub seconds: f64,
    pub bytes: usize,
    #[serde(skip_serializing_if = "serde_json::Value::is_null")]
    pub device: serde_json::Value,
}
struct Meter {
    last: Instant,
    pos: usize,
    rows: Vec<Profile>,
    verbose: bool,
}
impl Meter {
    fn new() -> Self {
        Self {
            last: Instant::now(),
            pos: 0,
            rows: vec![],
            verbose: std::env::var_os("Q3_PROGRESS").is_some(),
        }
    }
    fn tick(&mut self, phase: &'static str, io: &Wire) {
        let device = crate::device_counters();
        let seconds = self.last.elapsed().as_secs_f64();
        let bytes = io.position() - self.pos;
        if self.verbose {
            eprintln!("{phase} {seconds:.4}s {bytes} B")
        }
        self.rows.push(Profile {
            device,
            phase,
            seconds,
            bytes,
        });
        self.pos = io.position();
        self.last = Instant::now();
    }
}
pub struct Output {
    pub report: Report,
    pub bytes: Vec<u8>,
    pub profile: Vec<Profile>,
}
pub struct Author<'a> {
    pub engine: &'a dyn Engine,
    pub key: &'a Secret,
}

fn opening(
    io: &mut Wire,
    group: &Group,
    secret: Option<&Secret>,
    commitment: &[u8],
    q: Query,
    tag: &[u8],
) -> Result<()> {
    let binding = io.bind(tag);
    if let Some(key) = secret {
        let proof = group.open(key, q, &binding)?;
        io.frame(&proof, 1 << 23)?;
    } else {
        let proof = io.frame(&[], 1 << 23)?;
        group.verify(commitment, q, &binding, &proof)?;
    }
    Ok(())
}
pub fn prove(r: &Registration, req: &Request, prover: &Author<'_>) -> Result<Output> {
    let mut meter = Meter::new();
    let io = Wire::new(&r.pin, &req.bytes(), None)?;
    let trace = forward::run(prover.engine, req)?;
    meter.tick("inference", &io);
    run(r, req, io, Some((prover, trace)), meter)
}
pub fn verify(r: &Registration, req: &Request, proof: Vec<u8>) -> Result<Output> {
    req.validate()?;
    let io = if r.device {
        Wire::device(&r.pin, req, proof)?
    } else {
        Wire::new(&r.pin, &req.bytes(), Some(proof))?
    };
    run(r, req, io, None, Meter::new())
}

pub fn verify_vectors(
    r: &Registration,
    req: &Request,
    proof: Vec<u8>,
    paired: bool,
) -> Result<Output> {
    use crate::device::{split, Lane};
    req.validate()?;
    check(r.device, "device registration required")?;
    let read = |data, lane, lead| {
        let io = Wire::lane(&r.pin, req, data, lane, lead)?;
        run(r, req, io, None, Meter::new())
    };
    if !paired {
        return read(proof, Lane::First, None);
    }
    let (lead, first, suffix) = split(&proof)?;
    let mut a = read(first.to_vec(), Lane::First, Some(lead))?;
    a.bytes = Vec::new();
    let b = read([&first[..lead], suffix].concat(), Lane::Second, Some(lead))?;
    check(a.report == b.report, "different lane decisions")?;
    a.profile.extend(b.profile);
    a.bytes = proof;
    Ok(a)
}

fn run(
    r: &Registration,
    req: &Request,
    mut io: Wire,
    owned: Option<(&Author<'_>, Trace)>,
    mut timer: Meter,
) -> Result<Output> {
    let source = owned.as_ref().map(|(a, t)| (*a, t));
    let t = source.map(|(_, tr)| tr);
    let w = source.map(|(u, tr)| (u.engine, tr));
    let matrix_source = source.map(|(u, tr)| (u.engine.model(), tr));
    let route = trace::byte(
        &mut io,
        if std::env::var_os("Q3_IMPLICIT").is_some() {
            1
        } else {
            0
        },
    )?;
    check(
        route == 0 || route == if io.device { 2 } else { 1 },
        "unknown residual route",
    )?;
    let implicit = route == 1;
    let advice = Advice::exchange(&mut io, req, t)?;
    let alphabet = Alphabet::exchange(&mut io, advice.shape, t)?;
    timer.tick("row_advice", &io);
    let (top, output) = Top::exchange(&mut io, r, &advice, req.policy, w, route == 2)?;
    let report = forward::decide(req, &top.leaders)?;
    timer.tick("vocabulary", &io);
    let ids: Vec<_> = (0..PLANES)
        .filter(|i| !implicit || !(trace::LO..trace::Y).contains(i))
        .collect();
    let early = if io.device {
        Group::new(advice.shape.vars() + 9, 1)?
    } else {
        Group::new(advice.shape.vars(), ids.len())?
    };
    let mut planes = None;
    let mut trace_key = None;
    let mut trace_root = vec![];
    if let Some(tr) = t {
        let z: Vec<Tile> = trace::planes(&r.c, &advice, tr)?
            .into_iter()
            .map(Tile::new)
            .collect();
        let key = early.commit_shared(ids.iter().map(|&i| z[i].clone()).collect())?;
        trace_root = key.bytes();
        trace_key = Some(key);
        planes = Some(z);
    }
    let trace_root = io.fixed(early.bytes()?, &trace_root)?.to_vec();
    timer.tick("trace_commitment", &io);
    let keys = w.zip(planes.as_deref()).map(|((e, t), z)| (e, t, z));
    let range = Range::exchange(&mut io, &advice, keys, output)?;
    timer.tick("range_inputs", &io);
    let mut f = Linear::default();
    let mut terms = vec![];
    if let Some(end) = io.expected_lead {
        check(io.position() == end, "pair seal boundary")?;
    }
    f.prescribed(&mut io, &advice);
    range.reduce(&mut io, r, &advice, &top, &mut f, &mut terms)?;
    timer.tick("range_products", &io);
    top.exact(&mut io, w.map(|(e, _)| e.model()), &mut f, &mut terms)?;
    timer.tick("exact_scores", &io);
    let prefix = if implicit {
        let x = f.prefix(&mut io, &r.c, &advice, planes.as_deref())?;
        if let Some(z) = &mut planes {
            for u in &mut z[trace::LO..trace::Y] {
                *u = Tile::default()
            }
        }
        timer.tick("prefix", &io);
        Some(x)
    } else {
        None
    };
    let inst = Instance {
        prefix,
        c: &r.c,
        request: req,
        advice: &advice,
        source: w,
    };
    let lookup = joint::run(&mut io, &inst, &alphabet, &mut f, &mut terms)?;
    timer.tick("weighted_lookup", &io);
    moments::run(&mut io, &mut f, &advice, t, &lookup.scores, implicit)?;
    timer.tick("moments", &io);
    let mq = matrix::finish(&mut io, &mut f, &r.c, &terms, matrix_source)?;
    timer.tick("weight_reduction", &io);
    drop(terms);
    let author = source.map(|(u, _)| u);
    drop(owned);
    let tq = f.finish(&mut io, &r.c, &advice, planes.as_deref(), &ids)?;
    timer.tick("trace_reduction", &io);
    drop(planes);
    drop(f);
    let table = lookup.table;
    if io.device {
        crate::device::stacked(
            &mut io,
            [
                (&table.group, &table.root, lookup.query),
                (&early, &trace_root, tq),
                (&r.group, &r.root, mq),
            ],
        )?;
        timer.tick("stacked_openings", &io);
        return Ok(Output {
            report,
            bytes: io.finish()?,
            profile: timer.rows,
        });
    }
    opening(
        &mut io,
        &table.group,
        table.secret.as_ref(),
        &table.root,
        lookup.query,
        b"late/once24",
    )?;
    drop(table);
    timer.tick("late_opening", &io);
    opening(
        &mut io,
        &early,
        trace_key.as_ref(),
        &trace_root,
        tq,
        b"trace/once24",
    )?;
    drop(trace_key);
    timer.tick("trace_opening", &io);
    check(mq.values.len() == M, "model count")?;
    opening(
        &mut io,
        &r.group,
        author.map(|u| u.key),
        &r.root,
        mq,
        b"model/once24",
    )?;
    timer.tick("model_opening", &io);
    Ok(Output {
        report,
        bytes: io.finish()?,
        profile: timer.rows,
    })
}
