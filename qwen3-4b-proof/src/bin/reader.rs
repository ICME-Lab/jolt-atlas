use qwen3_4b_proof::{
    check, inspect, model::Registration, policy::Request, read_file, wire, Result,
};
use std::{io::Write, path::Path, time::Instant};
fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() == 4 && args[1] == "encode" {
        let req = Request::read(Path::new(&args[2]))?;
        let mut out = std::fs::File::create_new(&args[3])?;
        out.write_all(&wire::input(&req))?;
        println!(
            "{} {} {}",
            req.live(),
            req.response.len(),
            if req.policy == qwen3_4b_proof::policy::Policy::Greedy {
                1
            } else {
                20
            }
        );
        return Ok(());
    }
    check(args.len()>=5&&args.len()%2==1,
        "reader encode REQUEST INPUT | reader check[-pair]|report[-pair] REG REQUEST PROOF [REQUEST PROOF ...]")?;
    let mode = args[1].strip_suffix("-pair").unwrap_or(&args[1]);
    check(matches!(mode, "check" | "report"), "verification mode")?;
    let start = Instant::now();
    let reg = Registration::read(Path::new(&args[2]))?;
    eprintln!(
        "registration_ms {:.3}",
        start.elapsed().as_secs_f64() * 1000.
    );
    for a in args[3..].as_chunks::<2>().0.iter() {
        let req = Request::read(Path::new(&a[0]))?;
        let b = read_file(Path::new(&a[1]), wire::MAX_PACKET as u64)?;
        let start = Instant::now();
        let report = inspect(&reg, &req, &b, args[1].ends_with("-pair"))?;
        eprintln!(
            "verified {:.3} ms {} bytes {}/{} matches boundary={} generated={}",
            start.elapsed().as_secs_f64() * 1000.,
            b.len(),
            report.matches,
            req.response.len(),
            report.boundary,
            report.generated
        );
        if mode == "report" {
            println!("{}", serde_json::to_string(&report)?)
        } else {
            check(report.generated, "response or boundary mismatch")?
        }
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("rejected {e}");
        std::process::exit(1)
    }
}
