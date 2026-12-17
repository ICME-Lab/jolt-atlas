use qwen3_proof::{
    forward::{decide, run, Host},
    model::Model,
    policy::Request,
    Result,
};
use serde_json::json;
use std::{env, path::Path};

fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("register") if args.len() == 4 => {
            println!(
                "{}",
                qwen3_proof::pcs::Registration::create(Path::new(&args[2]), Path::new(&args[3]))?
            );
        }
        Some("infer") if args.len() >= 4 => {
            let e = Host(Model::load(Path::new(&args[2]))?);
            for f in &args[3..] {
                let req = Request::read(Path::new(f))?;
                let t = run(&e, &req)?;
                let a = decide(&req, &t.leaders)?;
                println!(
                    "{}",
                    json!({"report":a,"leaders":t.leaders,"final_h":&t.stages[56].h[(req.prompt.len()-1)*1024..]})
                );
            }
        }
        _ => return Err("usage: qwen3-proof infer MODEL REQUEST...".into()),
    }
    Ok(())
}
