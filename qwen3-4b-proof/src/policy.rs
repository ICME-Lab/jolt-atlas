//! Token IDs are the public input. The public random tape is deterministic.
use crate::{
    check,
    model::{MAX_T, V},
    Result,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase", deny_unknown_fields)]
pub enum Policy {
    Greedy,
    Sample { seed: u32, key: u32 },
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub prompt: Vec<u32>,
    pub response: Vec<u32>,
    pub policy: Policy,
    pub limit: usize,
}

pub fn stop(id: u32) -> bool {
    matches!(id, 151643 | 151645)
}

impl Request {
    pub fn read(file: &Path) -> Result<Self> {
        let a: Self = serde_json::from_slice(&crate::read_file(file, 1 << 18)?)?;
        a.validate()?;
        Ok(a)
    }
    pub fn validate(&self) -> Result<()> {
        check(
            !self.prompt.is_empty() && !self.response.is_empty(),
            "empty prompt or response",
        )?;
        check(
            self.limit >= self.response.len() && self.limit <= MAX_T && self.live() <= MAX_T,
            "request length",
        )?;
        check(
            self.prompt
                .iter()
                .chain(&self.response)
                .all(|&x| (x as usize) < V),
            "token ID",
        )
    }
    pub fn live(&self) -> usize {
        self.prompt.len() + self.response.len() - 1
    }
    pub fn ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.prompt
            .iter()
            .chain(&self.response)
            .copied()
            .take(self.live())
    }
    pub fn bytes(&self) -> Vec<u8> {
        serde_json::to_vec(self).unwrap()
    }
    pub fn report(&self, predictions: Vec<u32>) -> Result<Report> {
        check(predictions.len() == self.response.len(), "target count")?;
        let first_difference = predictions
            .iter()
            .zip(&self.response)
            .position(|(a, b)| a != b);
        let matches = predictions
            .iter()
            .zip(&self.response)
            .filter(|(a, b)| a == b)
            .count();
        let (&last, prior) = self.response.split_last().ok_or("empty response")?;
        let boundary =
            !prior.iter().copied().any(stop) && (stop(last) || self.limit == self.response.len());
        Ok(Report {
            matches,
            first_difference,
            boundary,
            generated: first_difference.is_none() && boundary,
            predictions,
        })
    }
}
#[derive(Debug, Serialize, PartialEq, Eq)]
pub struct Report {
    pub predictions: Vec<u32>,
    pub matches: usize,
    pub first_difference: Option<usize>,
    pub boundary: bool,
    pub generated: bool,
}
pub type Leader = (u32, i32);

pub fn choose(policy: Policy, pos: usize, list: &[Leader]) -> u32 {
    let Policy::Sample { seed, key } = policy else {
        return list[0].0;
    };
    assert_eq!(list.len(), 20);
    let logits: [f64; 20] =
        std::array::from_fn(|i| (list[i].1 as f64 - list[0].1 as f64) / 1024.0 / 0.7);
    let p = logits.map(libm::exp);
    let target = p.iter().sum::<f64>() * 0.8;
    let mut c = 0.0;
    let mut best = f64::NEG_INFINITY;
    let mut selected = list[0].0;
    for i in 0..20 {
        let id = list[i].0;
        let mut h = Sha256::new();
        for x in [seed, key, pos as u32, id] {
            h.update(x.to_le_bytes());
        }
        let code = u64::from_le_bytes(h.finalize()[..8].try_into().unwrap()) >> 12;
        let u = (code as f64 + 0.5) / ((1u64 << 52) as f64);
        let score = logits[i] - libm::log(-libm::log(u));
        if score > best {
            best = score;
            selected = id
        }
        c += p[i];
        if c >= target {
            break;
        }
    }
    selected
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strict_boundary() {
        let mut r = Request {
            prompt: vec![7],
            response: vec![4, 5],
            limit: 3,
            policy: Policy::Greedy,
        };
        assert!(!r.report(vec![4, 5]).unwrap().generated);
        r.limit = 2;
        assert!(r.report(vec![4, 5]).unwrap().generated);
        assert!(!r.report(vec![3, 5]).unwrap().generated);
        r.response[0] = 151645;
        assert!(!r.report(r.response.clone()).unwrap().generated);
        assert_eq!(r.ids().collect::<Vec<_>>(), [7, 151645]);
    }
    #[test]
    fn rejects_invalid_ids_and_split() {
        let mut r = Request {
            prompt: vec![7],
            response: vec![V as u32],
            limit: 1,
            policy: Policy::Greedy,
        };
        assert!(r.validate().is_err());
        r.prompt.clear();
        r.response[0] = 1;
        assert!(r.validate().is_err());
    }
}
