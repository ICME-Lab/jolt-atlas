fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let data = qwen3_akita::Group::catalog()?;
    std::fs::write(std::env::args().nth(1).ok_or("output path")?, data)?;
    Ok(())
}
