//! Independent Q40 packet reader. Registration is immutable across requests.
pub mod column;
pub mod gkr;
pub mod lead;
pub mod linear;
pub mod lookup;
pub mod matrix;
pub mod model;
pub mod moments;
pub mod policy;
pub mod prefix;
pub mod ranges;
pub mod screen;
pub mod wire;
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
pub fn check(test: bool, message: &'static str) -> Result<()> {
    if !test {
        return Err(message.into());
    }
    Ok(())
}

pub fn read_file(path: &std::path::Path, cap: u64) -> Result<Vec<u8>> {
    use std::io::Read;
    let file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    check(len <= cap, "file too large")?;
    let mut out = Vec::with_capacity(len as usize);
    file.take(cap + 1).read_to_end(&mut out)?;
    check(out.len() as u64 <= cap, "file too large")?;
    Ok(out)
}

use model::Registration;
use policy::{Report, Request};

fn lane(r: &Registration, request: &Request, bytes: &[u8], second: bool) -> Result<Report> {
    let mut io = wire::Wire::open(&r.pin, request, bytes, second)?;
    let a = lead::Advice::read(&mut io, request)?;
    let mut f = linear::Linear::start();
    let w = ranges::Ranges::read(&mut io, &mut f)?;
    let p = prefix::Prefix::read(&mut io, &mut f, &a, &w)?;
    let e = screen::Exact::read(&mut io, &mut f, r, &a, &w)?;
    let o = lookup::Lookup::read(&mut io, &mut f, r, &a, &p)?;
    moments::read(&mut io, &mut f, &w, &o, r)?;
    let weights = matrix::Reads {
        model: r,
        advice: &a,
        words: &w,
        prefix: &p,
        exact: &e,
        lookup: &o,
    }
    .check(&mut io, &mut f)?;
    let trace = f.finish(&mut io, r)?;
    let mut queries = weights
        .into_iter()
        .zip(r.roots.as_chunks::<256>().0.iter())
        .map(|(q, k)| (&r.large, &k[..], q));
    io.verify_groups([
        (&r.small, &o.root, o.query),
        (&r.large, &a.trace, trace),
        queries.next().unwrap(),
        queries.next().unwrap(),
        queries.next().unwrap(),
        queries.next().unwrap(),
    ])?;
    io.finish()?;
    Ok(a.report)
}
/// Verify the fixed request and return its predictions including any differences.
/// A valid proof may show that the requested response is inconsistent.
pub fn inspect(r: &Registration, request: &Request, b: &[u8], pair: bool) -> Result<Report> {
    request.validate()?;
    check(b.len() <= wire::MAX_PACKET, "large packet")?;
    if !pair {
        return lane(r, request, b, false);
    }
    check(b.len() >= 28 && b.starts_with(wire::PAIR), "paired domain")?;
    let word = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize;
    let n = word(8);
    let m = word(12);
    check(
        n >= 12 && n == word(24) && m > n && m < b.len() - 16,
        "paired frame",
    )?;
    let first = lane(r, request, &b[16..16 + m], false)?;
    let second = lane(r, request, &[&b[16..16 + n], &b[16 + m..]].concat(), true)?;
    check(first == second, "different predictions")?;
    Ok(first)
}
/// Accept exactly the response and stopping boundary requested.
pub fn verify(r: &Registration, request: &Request, b: &[u8], pair: bool) -> Result<()> {
    check(
        inspect(r, request, b, pair)?.generated,
        "response or boundary mismatch",
    )
}
