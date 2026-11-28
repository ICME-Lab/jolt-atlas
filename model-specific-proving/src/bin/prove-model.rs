use model_specific_proving::{models::ModelWeights, ops::TopKConfig};
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [model, bits, ids @ ..] = &args[..] else {
        return Err(
            "usage: prove-model MODEL_DIR FRACTIONAL_BITS [--check-range R:E] TOKEN_ID...".into(),
        );
    };
    let (positions, ids) = match ids {
        [flag, range, rest @ ..] if flag == "--check-range" => {
            let (start, end) = range.split_once(':').ok_or("invalid check range")?;
            let start = start.parse::<usize>().map_err(|_| "invalid check range")?;
            let end = end.parse::<usize>().map_err(|_| "invalid check range")?;
            (Some(start..end), rest)
        }
        _ => (None, ids),
    };
    let tokens: Vec<usize> = ids.iter().map(|id| id.parse()).collect::<Result<_, _>>()?;
    let weights = ModelWeights::from_safetensors(Path::new(model), bits.parse()?)?;
    let model = weights.model(tokens.len())?;
    let vocab = model.vocab_size();
    let mut proof = tempfile::tempfile()?;
    let mut stdout = std::io::stdout().lock();
    if model.is_decoder() {
        let positions = positions.ok_or("decoder requires --check-range R:E")?;
        if positions.is_empty() || positions.end > tokens.len() {
            return Err("check range must satisfy 0 <= R < E <= input length".into());
        }
        let cfg = TopKConfig {
            positions,
            k: 8.min(vocab),
            rows_per_block: 4,
            vocab_per_block: 1 << 14,
        };
        let output = model.prove_top_k_to(&tokens, &cfg, &mut proof)?;
        model.verify_top_k_from(&tokens, &cfg, &output, proof)?;
        serde_json::to_writer(&mut stdout, &output)?;
    } else {
        if positions.is_some() {
            return Err("--check-range applies to decoder models".into());
        }
        let output = model.prove_to(&tokens, None, &mut proof)?;
        model.verify_from(&tokens, None, &output, proof)?;
        serde_json::to_writer(&mut stdout, &output)?;
    }
    println!();
    Ok(())
}
