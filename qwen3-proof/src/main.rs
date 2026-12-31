use qwen3_proof::{
    check,
    forward::{decide, run, Engine, Host},
    model::Model,
    pcs::Registration,
    policy::Request,
    protocol::{self, Author},
    read_file,
    wire::MAX_PACKET,
    Result,
};
use serde_json::json;
use std::{env, fs::File, io::Write, path::Path, time::Instant};

const HELP:&str="qwen3-proof 0.1
  register MODEL-DIR REG
  register-device MODEL-DIR REG
  encode REQUEST BINARY
  infer MODEL-DIR REQUEST...
  prove MODEL-DIR REG PIN REQUEST PACKET [REQUEST PACKET ...]
  verify REG PIN REQUEST PACKET [REQUEST PACKET ...]
  check REG PIN REQUEST PACKET [REQUEST PACKET ...]
  verify-vectors|check-vectors REG PIN REQUEST PACKET [REQUEST PACKET ...]
  verify-pair|check-pair REG PIN REQUEST PACKET [REQUEST PACKET ...]
verify reports every decision. check additionally requires exact reproduction and a valid boundary.";

fn author_engine(m: Model) -> Box<dyn Engine> {
    #[cfg(feature = "cuda")]
    if env::var_os("Q3_CPU").is_none() {
        return Box::new(qwen3_proof::cuda::Device::new(m));
    }
    Box::new(Host(m))
}
fn command() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    let start = Instant::now();
    let op = args.get(1).map(String::as_str).unwrap_or("--help");
    match op {
        "--help" | "-h" => println!("{HELP}"),
        "register" if args.len() == 4 => println!(
            "{}",
            Registration::create(Path::new(&args[2]), Path::new(&args[3]))?
        ),
        "register-device" if args.len() == 4 => println!(
            "{}",
            Registration::create_for(Path::new(&args[2]), Path::new(&args[3]), true)?
        ),
        "encode" if args.len() == 4 => {
            let r = Request::read(Path::new(&args[2]))?;
            File::create_new(&args[3])?.write_all(&qwen3_proof::device::input(&r))?;
        }
        "infer" if args.len() >= 4 => {
            let e = author_engine(Model::load(Path::new(&args[2]))?);
            for path in &args[3..] {
                let req = Request::read(Path::new(path))?;
                let t = run(&*e, &req)?;
                let a = decide(&req, &t.leaders)?;
                println!(
                    "{}",
                    json!({"report":a,"leaders":t.leaders,"final_h":&t.stages[56].h[(req.prompt.len()-1)*1024..]})
                );
            }
        }
        "prove" | "verify" | "check" | "verify-vectors" | "check-vectors" | "verify-pair"
        | "check-pair" => {
            let author = op == "prove";
            let n = 2 + usize::from(author);
            check(
                args.len() >= n + 4 && (args.len() - n).is_multiple_of(2),
                HELP,
            )?;
            let reg = Registration::load(Path::new(&args[n]), &args[n + 1])?;
            let reader_setup = start.elapsed().as_secs_f64();
            let mut engine = None;
            let mut secret = None;
            if author {
                let m = Model::load(Path::new(&args[2]))?;
                let read = start.elapsed().as_secs_f64();
                let key = reg.author(&m)?;
                if env::var_os("Q3_PROGRESS").is_some() {
                    eprintln!("model loaded and committed")
                }
                let commit = start.elapsed().as_secs_f64();
                engine = Some(author_engine(m));
                let device = qwen3_proof::device_counters();
                secret = Some(key);
                eprintln!(
                    "{}",
                    json!({"load_s":read-reader_setup,"commit_s":commit-read,"device":device,"device_s":start.elapsed().as_secs_f64()-commit})
                );
            }
            let prep = start.elapsed().as_secs_f64();
            for pair in args[n + 2..].as_chunks::<2>().0 {
                let start = Instant::now();
                let req = Request::read(Path::new(&pair[0]))?;
                let path = Path::new(&pair[1]);
                let result = if let (Some(e), Some(key)) = (&engine, &secret) {
                    check(!path.exists(), "packet output already exists")?;
                    let out = protocol::prove(&reg, &req, &Author { engine: &**e, key })?;
                    let mut f = File::create_new(path)?;
                    f.write_all(&out.bytes)?;
                    f.flush()?;
                    out
                } else {
                    let proof = read_file(path, MAX_PACKET as u64)?;
                    match op {
                        "verify-pair" | "check-pair" => {
                            protocol::verify_vectors(&reg, &req, proof, true)?
                        }
                        "verify-vectors" | "check-vectors" => {
                            protocol::verify_vectors(&reg, &req, proof, false)?
                        }
                        _ => protocol::verify(&reg, &req, proof)?,
                    }
                };
                let seconds = start.elapsed().as_secs_f64();
                println!(
                    "{}",
                    json!({"operation":op,"seconds":seconds,"setup_s":prep,"registration_s":reader_setup,
                    "pin":reg.pin,"sources":req.live(),"targets":req.response.len(),"packet_bytes":result.bytes.len(),
                    "report":result.report,"profile":result.profile})
                );
                if op.starts_with("check") {
                    check(
                        result.report.generated,
                        "response does not reproduce under this policy and limit",
                    )?;
                }
            }
        }
        _ => return Err(HELP.into()),
    }
    Ok(())
}
fn main() {
    if let Err(e) = command() {
        eprintln!("qwen3-proof: {e}");
        std::process::exit(1)
    }
}
