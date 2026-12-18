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
