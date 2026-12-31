//! Pinned model registration and the exact encoding shared by the CPU reader.
use crate::{
    check,
    model::{self, Constants, Model, EMB, INFO_LEN, K, M, V},
    read_file, Result,
};
pub use qwen3_akita::{Group, Query, Secret, E, F, P};
use rayon::prelude::*;
use std::{fs, path::Path};

const MAGIC: &[u8] = b"Q3once24-reg-1\0";
pub const DEVICE_REG: &[u8] = b"Q3once24-reg-G\0";
pub struct Registration {
    pub device: bool,
    pub c: Constants,
    pub group: Group,
    pub root: Vec<u8>,
    pub radii: Vec<u16>,
    pub pin: String,
}
impl Registration {
    pub fn create(dir: &Path, out: &Path) -> Result<String> {
        Self::create_for(dir, out, false)
    }
    pub fn create_for(dir: &Path, out: &Path, device: bool) -> Result<String> {
        let model = Model::load(dir)?;
        let group = if device {
            Group::new(30, 1)?
        } else {
            Group::new(20, M)?
        };
        let secret = if device {
            let mut data = Vec::with_capacity(1 << 30);
            for w in &model.w {
                data.extend_from_slice(w)
            }
            data.resize(1 << 30, 0);
            group.commit(vec![data])?
        } else {
            group.commit_shared(model.w.clone())?
        };
        let mut bytes = if device { DEVICE_REG } else { MAGIC }.to_vec();
        bytes.extend_from_slice(model::WEIGHTS_HASH.as_bytes());
        let info = read_file(&dir.join("constants.bin"), INFO_LEN as u64)?;
        Constants::decode(&info)?;
        bytes.extend(info);
        let radii: Vec<u16> = model.w[..EMB]
            .par_iter()
            .flat_map_iter(|v| v.as_chunks::<K>().0.iter())
            .map(|row| {
                let s = row.iter().map(|&x| i64::from(x).pow(2)).sum::<i64>();
                if s == 0 {
                    0
                } else {
                    ((s - 1).isqrt() + 1) as u16
                }
            })
            .collect();
        check(
            radii[..V].iter().all(|&r| r <= 2048) && radii[V..].iter().all(|&r| r == 0),
            "embedding radii",
        )?;
        bytes.extend(radii.iter().flat_map(|x| x.to_le_bytes()));
        bytes.extend(secret.bytes());
        let pin = model::sha(&bytes);
        fs::write(out, bytes)?;
        Ok(pin)
    }
    pub fn load(path: &Path, pin: &str) -> Result<Self> {
        let bytes = read_file(path, 1 << 23)?;
        check(model::sha(&bytes) == pin, "untrusted registration")?;
        let device = bytes.starts_with(DEVICE_REG);
        let rest = bytes
            .strip_prefix(if device { DEVICE_REG } else { MAGIC })
            .and_then(|s| s.strip_prefix(model::WEIGHTS_HASH.as_bytes()))
            .ok_or("model version")?;
        let group = if device {
            Group::new(30, 1)?
        } else {
            Group::new(20, M)?
        };
        let n = 2 * EMB * K;
        check(
            rest.len() == INFO_LEN + n + group.bytes()?,
            "registration size",
        )?;
        let c = Constants::decode(&rest[..INFO_LEN])?;
        let radii = rest[INFO_LEN..INFO_LEN + n]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&x| u16::from_le_bytes(x))
            .collect::<Vec<_>>();
        check(
            radii.iter().all(|&r| r <= 2048) && radii[V..].iter().all(|&r| r == 0),
            "radius",
        )?;
        let root = rest[INFO_LEN + n..].to_vec();
        Ok(Self {
            device,
            c,
            group,
            root,
            radii,
            pin: pin.to_owned(),
        })
    }
    pub fn author(&self, model: &Model) -> Result<Secret> {
        check(
            !self.device,
            "use the CUDA graph author for this registration",
        )?;
        let key = self.group.commit_shared(model.w.clone())?;
        check(key.bytes() == self.root, "registration commitment mismatch")?;
        Ok(key)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{eq, num, scale};
    use jolt_field::{One, Zero};
    #[test]
    #[ignore = "real Akita commitment and opening"]
    fn native_group() {
        let (n, m) = (14, 3);
        let g = Group::new(n, m).unwrap();
        let x: Vec<_> = (0..n).map(|i| num(i as i64 * 7 - 3)).collect();
        let chi = eq(&x);
        let tables: Vec<Vec<i16>> = (0..m)
            .map(|j| {
                (0..1usize << n)
                    .map(|i| ((i + 17 * j) * 193) as i16)
                    .collect()
            })
            .collect();
        let y = tables
            .iter()
            .map(|a| {
                a.iter()
                    .zip(&chi)
                    .fold(E::zero(), |s, (&w, &u)| s + scale(u, i64::from(w)))
            })
            .collect::<Vec<_>>();
        let key = g.commit(tables).unwrap();
        let make = || Query {
            point: x.clone(),
            values: y.clone(),
        };
        let proof = g.open(&key, make(), b"test").unwrap();
        g.verify(&key.bytes(), make(), b"test", &proof).unwrap();
        assert!(g.verify(&key.bytes(), make(), b"changed", &proof).is_err());
        let mut q = make();
        q.values[0] += E::one();
        assert!(g.verify(&key.bytes(), q, b"test", &proof).is_err());
        let mut trailing = proof.clone();
        trailing.push(0);
        assert!(g.verify(&key.bytes(), make(), b"test", &trailing).is_err());
    }
}
