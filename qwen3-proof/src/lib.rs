//! Integer Qwen3-0.6B once24, with a separate author and public reader.
pub mod arithmetic;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod device;
pub fn device_counters() -> serde_json::Value {
    #[cfg(feature = "cuda")]
    {
        cuda::report()
    }
    #[cfg(not(feature = "cuda"))]
    {
        serde_json::Value::Null
    }
}
pub mod forward;
pub mod model;
pub mod policy;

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
pub mod batch;
pub mod dictionary;
pub mod gkr;
pub mod joint;
pub mod linear;
pub mod matrix;
pub mod moments;
pub mod pcs;
pub mod protocol;
pub mod ranges;
pub mod trace;
pub mod vocab;
pub mod wire;
