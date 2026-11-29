use std::{error::Error, path::Path, time::Instant};

use jolt_akita::AkitaScheme;
use model_specific_proving_akita::{
    protocol::{AkitaAdviceSetup, TopKConfig},
    weights::ModelWeights,
};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1).peekable();
    let metal = args.peek().is_some_and(|s| s == "--metal");
    if metal {
        args.next();
    }
    let directory = args.next().ok_or("usage: prove-model [--metal] MODEL_DIR FRACTIONAL_BITS [--check-range START:END] TOKEN_ID...")?;
    let bits = args.next().ok_or("missing fractional bits")?.parse()?;
    let range = if args.peek().is_some_and(|s| s == "--check-range") {
        args.next();
        let text = args.next().ok_or("missing START:END")?;
        let (a, b) = text.split_once(':').ok_or("expected START:END")?;
        Some(a.parse()?..b.parse()?)
    } else {
        None
    };
    let tokens = args.map(|s| s.parse()).collect::<Result<Vec<usize>, _>>()?;
    if tokens.is_empty() {
        return Err("empty token sequence".into());
    }
    let weights = ModelWeights::from_safetensors(Path::new(&directory), bits)?;
    let model = weights.model(tokens.len())?;
    let setup = AkitaAdviceSetup::standard()?;
    #[cfg(all(feature = "metal", target_os = "macos"))]
    let setup = if metal { setup.with_metal()? } else { setup };
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    if metal {
        return Err("--metal requires macOS and the metal feature".into());
    }
    if let Some(vocab) = weights.decoder_vocabulary() {
        let cfg = TopKConfig {
            positions: range.unwrap_or(tokens.len() - 1..tokens.len()),
            k: 8.min(vocab),
            rows_per_block: 1,
            vocab_per_block: 1024.min(vocab.next_power_of_two()),
        };
        let start = Instant::now();
        let (candidates, proof) = model.prove_top_k::<AkitaScheme>(&tokens, &cfg, &setup)?;
        println!("prove: {:.3} s", start.elapsed().as_secs_f64());
        let start = Instant::now();
        model.verify_top_k(&tokens, &cfg, &candidates, &proof, &setup)?;
        println!("verify: {:.3} s", start.elapsed().as_secs_f64());
        println!("{:?}", candidates);
    } else {
        if range.is_some() {
            return Err("--check-range requires a decoder".into());
        }
        let start = Instant::now();
        let (output, proof) = model.prove::<AkitaScheme>(&tokens, None, &setup)?;
        println!("prove: {:.3} s", start.elapsed().as_secs_f64());
        let start = Instant::now();
        model.verify(&tokens, None, &output, &proof, &setup)?;
        println!("verify: {:.3} s", start.elapsed().as_secs_f64());
        println!("{}", serde_json::to_string(&output)?);
    }
    Ok(())
}
