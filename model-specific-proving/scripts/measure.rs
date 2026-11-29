use crate::*;
use std::{env, path::Path, time::Instant};

#[test]
fn measure_greedy_cost() {
    let model_path = env::var("COST_MODEL").unwrap();
    let out = std::path::PathBuf::from(env::var("COST_DATA").unwrap());
    let weights = models::ModelWeights::from_safetensors(Path::new(&model_path), 14).unwrap();
    let rows: usize = env::var("COST_TOTAL")
        .ok()
        .map(|n| n.parse().unwrap())
        .unwrap_or(1024);
    let model = weights.model(rows).unwrap();
    let shape = model.shape;
    let vocab = model.vocab_size();
    let cfg = GreedyConfig { positions: 0..rows };
    let head = model.greedy(&cfg).unwrap();
    if env::var("COST_PREPARE").is_ok() {
        let ids: Vec<usize> = std::fs::read_to_string(
            std::path::PathBuf::from(env::var("BASE_DATA").unwrap())
                .join(format!("tokens-{rows}.txt")),
        )
        .unwrap()
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
        let start = Instant::now();
        let hidden = prepare_hidden(&model, &ids).unwrap();
        println!("PREP_TRACE {:.6}", start.elapsed().as_secs_f64());
        let start = Instant::now();
        let bias = vec![0; vocab];
        let projection = Projection {
            weights: model.embedding.tokens,
            bias: &bias,
        };
        let mut selected = Vec::new();
        for (batch, x) in hidden.chunks(32 * shape.cols).enumerate() {
            let (values, remainders) = project(
                x,
                Shape::new(x.len() / shape.cols, shape.cols).unwrap(),
                14,
                projection,
            )
            .unwrap();
            for (scores, rem) in values
                .chunks_exact(vocab)
                .zip(remainders.chunks_exact(vocab))
            {
                let id = (0..vocab)
                    .max_by_key(|&i| {
                        (
                            i128::from(scores[i]) * (1 << 14) + i128::from(rem[i]),
                            std::cmp::Reverse(i),
                        )
                    })
                    .unwrap();
                selected.push(id);
            }
            println!("PREP_SELECTED {}", (batch + 1) * 32);
        }
        assert_eq!(selected.len(), rows);
        std::fs::write(out.join("hidden.bin"), bytemuck::cast_slice(&hidden)).unwrap();
        std::fs::write(
            out.join("selected.txt"),
            selected
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(" "),
        )
        .unwrap();
        println!("PREP_HEAD {:.6}", start.elapsed().as_secs_f64());
        return;
    }
    let count: usize = env::var("COST_ROWS").unwrap().parse().unwrap();
    let cfg = GreedyConfig {
        positions: rows - count - 1..rows - 1,
    };
    let head = model.greedy(&cfg).unwrap();
    let hidden_bytes = std::fs::read(out.join("hidden.bin")).unwrap();
    let mut hidden: Vec<i32> = bytemuck::allocation::pod_collect_to_vec(&hidden_bytes);
    hidden.truncate(rows * shape.cols);
    let chosen: Vec<usize> = std::fs::read_to_string(out.join("selected.txt"))
        .unwrap()
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    let ids: Vec<_> = std::iter::once(0)
        .chain(chosen[..rows - 1].iter().copied())
        .collect();
    let next = None;
    let started = Instant::now();
    let mut advice = Advice::new(true).unwrap();
    let margins = head.record(&mut advice, &ids, next, Some(&hidden)).unwrap();
    advice.layers = vec![0, 0];
    advice.seal().unwrap();
    let record = started.elapsed().as_secs_f64();
    let start = Instant::now();
    let plan = Plan::new(&advice).unwrap();
    let roots: Vec<_> = plan.windows[0]
        .groups
        .iter()
        .map(|g| g.commit(&advice).unwrap().root)
        .collect();
    let commit = start.elapsed().as_secs_f64();
    let tag = protocol_tag(b"greedy output cost");
    let mut t = prover_transcript::<Keccak>(&tag, b"");
    let widths = advice.widths();
    let stmt = Statement::greedy(&ids, &cfg, next);
    stmt.append(&mut t, &model.key, &widths);
    for root in &roots {
        t.append_bytes(root);
    }
    let mut messages = Messages::default();
    let start = Instant::now();
    let mut io = Channel::Send(&mut t, &mut messages, &advice);
    let mut requests = Vec::new();
    let claims = head
        .reverse(&mut io, &mut requests, &margins, &ids, next, Some(&hidden))
        .unwrap();
    assert_eq!(claims[0].value, shape.eval(&hidden, &claims[0].point));
    let reduce = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let mut file = tempfile::tempfile().unwrap();
    let mut archive = Archive::new(&mut file).unwrap();
    plan.windows[0]
        .prove(
            &advice,
            &roots,
            plan.group(0, requests).unwrap(),
            &mut t,
            &AtomicBool::new(true),
            |p| archive.write(&p),
        )
        .unwrap();
    archive
        .end(&Header {
            widths,
            messages,
            transcript: t.narg_string().to_vec(),
            roots,
        })
        .unwrap();
    let open = start.elapsed().as_secs_f64();
    let prove = started.elapsed().as_secs_f64();
    let size = file.metadata().unwrap().len();
    let slots = advice.slots.len();
    drop(plan);
    drop(advice);
    let start = Instant::now();
    let mut advice = Advice::new(false).unwrap();
    let margins = head.record(&mut advice, &ids, next, None).unwrap();
    advice.layers = vec![0, 0];
    let (header, mut proofs) = footer(&mut file, &mut advice).unwrap();
    let plan = Plan::new(&advice).unwrap();
    let mut t = verifier_transcript::<Keccak>(&tag, b"", &header.transcript);
    stmt.append(&mut t, &model.key, &header.widths);
    for root in &header.roots {
        t.append_bytes(root);
    }
    let mut io = Channel::Check(
        &mut t,
        header
            .messages
            .0
            .cursor(&header.messages.1, &header.messages.2),
    );
    let mut requests = Vec::new();
    let claims = head
        .reverse(&mut io, &mut requests, &margins, &ids, next, None)
        .unwrap();
    assert_eq!(claims[0].value, shape.eval(&hidden, &claims[0].point));
    io.used().unwrap();
    drop(io);
    for ((g, root), q) in plan.windows[0]
        .groups
        .iter()
        .zip(&header.roots)
        .zip(plan.group(0, requests).unwrap())
    {
        g.verify(*root, q, decode(&mut proofs).unwrap(), &mut t)
            .unwrap();
    }
    assert_eq!(proofs.limit(), 0);
    t.check_eof().unwrap();
    println!("RESULT rows={count} record={record:.6} commit={commit:.6} reduce={reduce:.6} open={open:.6} prove={prove:.6} verify={:.6} bytes={size} slots={slots} roots={}", start.elapsed().as_secs_f64(), header.roots.len());
}

#[test]
fn prepare_baselines() {
    let root = std::path::PathBuf::from(env::var("COST_MODEL").unwrap());
    let out = std::path::PathBuf::from(env::var("BASE_DATA").unwrap());
    let weights = models::ModelWeights::from_safetensors(&root, 14).unwrap();
    let original: Vec<usize> = std::fs::read_to_string(root.join("tokens-1024"))
        .unwrap()
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    for n in [env::var("COST_TOTAL").unwrap().parse::<usize>().unwrap()] {
        let start = Instant::now();
        let mut ids = original
            .iter()
            .copied()
            .cycle()
            .take(n - 1)
            .collect::<Vec<_>>();
        let model = weights.model(n - 1).unwrap();
        let hidden = prepare_hidden(&model, &ids).unwrap();
        let cfg = GreedyConfig {
            positions: n - 2..n - 1,
        };
        let next = model.greedy(&cfg).unwrap().next(&hidden).unwrap();
        ids.push(next);
        std::fs::write(
            out.join(format!("tokens-{n}.txt")),
            ids.iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(" "),
        )
        .unwrap();
        println!(
            "PREPARED n={n} generated={next} seconds={:.6}",
            start.elapsed().as_secs_f64()
        );
    }
}

#[test]
fn measure_full_baseline() {
    let n: usize = env::var("COST_TOTAL").unwrap().parse().unwrap();
    let root = std::path::PathBuf::from(env::var("COST_MODEL").unwrap());
    let out = std::path::PathBuf::from(env::var("BASE_DATA").unwrap());
    let clock = SpanClock::default();
    tracing::subscriber::set_global_default(clock.clone()).unwrap();
    let weights = models::ModelWeights::from_safetensors(&root, 14).unwrap();
    let ids: Vec<usize> = std::fs::read_to_string(out.join(format!("tokens-{n}.txt")))
        .unwrap()
        .split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect();
    let model = weights.model(n).unwrap();
    let cfg = GreedyConfig {
        positions: n - 2..n - 1,
    };
    let mut file = tempfile::tempfile().unwrap();
    let start = Instant::now();
    let next = model.prove_greedy_to(&ids, &cfg, &mut file).unwrap();
    let prove = start.elapsed().as_secs_f64();
    clock.print(start);
    assert_eq!(next, None);
    let start = Instant::now();
    model
        .verify_greedy_from(&ids, &cfg, next, &mut file)
        .unwrap();
    println!(
        "FULL n={n} prompt={} reply=1 prove={prove:.6} verify={:.6} bytes={}",
        n - 1,
        start.elapsed().as_secs_f64(),
        file.metadata().unwrap().len()
    );
}

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use tracing::{
    span::{Attributes, Id, Record},
    Event, Metadata, Subscriber,
};

#[derive(Default)]
struct SpanData {
    next: u64,
    active: HashMap<Id, (usize, &'static str, Instant)>,
    done: Vec<(&'static str, Instant, Instant)>,
}

#[derive(Default, Clone)]
struct SpanClock(Arc<Mutex<SpanData>>);

impl Subscriber for SpanClock {
    fn enabled(&self, m: &Metadata<'_>) -> bool {
        m.is_span()
            && matches!(
                m.name(),
                "trace"
                    | "ONNXProof::commit_witness_polynomials"
                    | "ONNXProof::iop"
                    | "ONNXProof::prove_reduced_openings"
                    | "bitz_projection"
                    | "bitz_grand_product"
                    | "bitz_ligerito"
                    | "atlas forward"
                    | "atlas commit"
                    | "atlas lookup"
                    | "atlas open"
                    | "atlas attention reverse"
                    | "atlas mlp reverse"
                    | "atlas chain end"
                    | "Prove GKR"
                    | "Prove PCS opening"
                    | "Fold columns for GKR"
                    | "Commit witness"
            )
    }
    fn new_span(&self, a: &Attributes<'_>) -> Id {
        let mut state = self.0.lock().unwrap();
        state.next += 1;
        let id = Id::from_u64(state.next);
        state
            .active
            .insert(id.clone(), (1, a.metadata().name(), Instant::now()));
        id
    }
    fn record(&self, _: &Id, _: &Record<'_>) {}
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn event(&self, _: &Event<'_>) {}
    fn enter(&self, _: &Id) {}
    fn exit(&self, _: &Id) {}
    fn clone_span(&self, id: &Id) -> Id {
        self.0.lock().unwrap().active.get_mut(id).unwrap().0 += 1;
        id.clone()
    }
    fn try_close(&self, id: Id) -> bool {
        let mut state = self.0.lock().unwrap();
        let (count, name, start) = state.active.get_mut(&id).unwrap();
        *count -= 1;
        if *count != 0 {
            return false;
        }
        let done = (*name, *start, Instant::now());
        state.active.remove(&id);
        state.done.push(done);
        true
    }
}

impl SpanClock {
    fn print(&self, start: Instant) {
        for &(name, a, b) in &self.0.lock().unwrap().done {
            if a >= start {
                println!(
                    "SPAN {:.6} {:.6} {name}",
                    (a - start).as_secs_f64(),
                    (b - start).as_secs_f64()
                );
            }
        }
    }
}

// Preparation only: reuse arithmetic without witness files or PCS workers.
fn prepare_hidden(model: &Model<'_>, ids: &[usize]) -> Result<Vec<i32>> {
    let mut hidden = model.input(ids, None)?;
    if !model.decoder {
        hidden = model
            .normalize(&mut Advice::default(), model.norm, Some(&hidden))?
            .values()
            .unwrap()
            .to_vec();
    }
    for i in 0..model.layers.len() {
        let mut layer = model.forward_layer(i, &mut Advice::default(), Some(&hidden))?;
        hidden = layer.after_mlp.take(model.decoder);
    }
    if model.decoder {
        hidden = model
            .normalize(&mut Advice::default(), model.norm, Some(&hidden))?
            .values()
            .unwrap()
            .to_vec();
    }
    Ok(hidden)
}

#[test]
fn check_preparation() {
    let root = std::path::PathBuf::from(env::var("COST_MODEL").unwrap());
    let weights = models::ModelWeights::from_safetensors(&root, 14).unwrap();
    let ids: Vec<usize> = std::fs::read_to_string(root.join("tokens-1024"))
        .unwrap()
        .split_whitespace()
        .take(2)
        .map(|v| v.parse().unwrap())
        .collect();
    let model = weights.model(ids.len()).unwrap();
    let prepared = prepare_hidden(&model, &ids).unwrap();
    let run = model.forward(&ids, None, true).unwrap();
    assert_eq!(prepared, run.norm.values().unwrap());
    println!(
        "PREPARATION_MATCH rows={} layers={}",
        ids.len(),
        model.layers.len()
    );
}
