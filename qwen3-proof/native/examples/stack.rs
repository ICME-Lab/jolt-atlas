use jolt_field::Ring;
use qwen3_akita::{Group, Query, E, F, P};
use std::{env, fs, io::BufWriter, path::PathBuf};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let task = args.next().ok_or("task")?;
    let path = PathBuf::from(args.next().ok_or("directory")?);
    fs::create_dir_all(&path)?;
    if task == "plan" {
        fs::write(path.join("stacks.pack"), Group::stacks()?)?;
        return Ok(());
    }
    for arg in args {
        let n = arg.to_str().ok_or("number")?.parse::<usize>()?;
        assert!((23..=32).contains(&n));
        let g = Group::new(n, 1)?;
        if task == "setup" {
            g.device_setup(BufWriter::new(fs::File::create(
                path.join(format!("{n}.setup")),
            )?))?;
        } else if task == "check" {
            let b = fs::read(path.join(format!("{n}.opening")))?;
            let (binding, b) = b.split_at(32);
            let (root, b) = b.split_at(g.bytes()?);
            let (claim, b) = b.split_at((n + 1) * 16);
            let mut q = vec![];
            for pair in claim.as_chunks::<16>().0 {
                let [a, d]: [[u8; 8]; 2] = pair.as_chunks::<8>().0.try_into().unwrap();
                let a = u64::from_le_bytes(a);
                let d = u64::from_le_bytes(d);
                assert!(a < P && d < P);
                q.push(E::new(F::from_u64(a), F::from_u64(d)));
            }
            let v = q.pop().unwrap();
            let verify = |bytes: &[u8], s: &[u8], v| {
                g.verify(
                    root,
                    Query {
                        point: q.clone(),
                        values: vec![v],
                    },
                    s,
                    bytes,
                )
            };
            verify(b, binding, v)?;
            let mut altered = b.to_vec();
            altered[b.len() / 2] ^= 128;
            assert!(verify(&altered, binding, v).is_err());
            assert!(verify(b, binding, v + E::new(F::from_u64(1), F::from_u64(0))).is_err());
            let mut wrong = binding.to_vec();
            wrong[31] ^= 1;
            assert!(verify(b, &wrong, v).is_err());
            println!(
                "verified 2^{n} opening {} bytes and rejected 3 mutations",
                b.len()
            );
        } else {
            return Err("usage: stack plan|setup|check DIR [VARS ...]".into());
        }
    }
    Ok(())
}
