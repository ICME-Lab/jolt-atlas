//! Compact public descriptions of arithmetic operands, including zero padding.
use super::{append_word, Result};

// The stride can change at a tensor boundary. Keeping one descriptor per
// block lets later regular regions stay compact even after an irregular block.
const BLOCK: usize = 256;

#[derive(PartialEq, Eq)]
enum Block {
    Stride { first: i64, step: i64 },
    Explicit(Vec<i64>),
}

#[derive(Default, PartialEq, Eq)]
pub struct Sequence {
    blocks: Vec<Block>,
    len: usize,
}

impl Sequence {
    pub(super) fn len(&self) -> usize {
        self.len
    }

    pub(super) fn push(&mut self, value: i64) {
        let offset = self.len % BLOCK;
        self.len += 1;
        if offset == 0 {
            self.blocks.push(Block::Stride {
                first: value,
                step: 0,
            });
            return;
        }
        let block = self.blocks.last_mut().expect("started sequence block");
        match block {
            Block::Stride { first, step } if offset == 1 => *step = value.wrapping_sub(*first),
            Block::Stride { first, step } => {
                let at = |i| first.wrapping_add(step.wrapping_mul(i as i64));
                if at(offset) != value {
                    let mut values = Vec::with_capacity(BLOCK);
                    values.extend((0..offset).map(at));
                    values.push(value);
                    *block = Block::Explicit(values);
                }
            }
            Block::Explicit(values) => values.push(value),
        }
    }

    pub(super) fn get(&self, i: usize) -> i64 {
        let offset = i % BLOCK;
        match &self.blocks[i / BLOCK] {
            Block::Stride { first, step } => first.wrapping_add(step.wrapping_mul(offset as i64)),
            Block::Explicit(values) => values[offset],
        }
    }

    pub(super) fn uniform(&self) -> Option<i64> {
        let first = self.get(0);
        self.blocks
            .iter()
            .all(
                |block| matches!(block, Block::Stride { first: value, step: 0 } if *value == first),
            )
            .then_some(first)
    }

    pub(super) fn bind(&self, bytes: &mut Vec<u8>, limit: Option<usize>) -> Result<()> {
        append_word(bytes, self.len);
        let valid = |value: i128| limit.is_none_or(|limit| (0..limit as i128).contains(&value));
        for (block, values) in self.blocks.iter().enumerate() {
            match values {
                Block::Stride { first, step } => {
                    let last = (self.len - block * BLOCK).min(BLOCK) - 1;
                    if !valid(i128::from(*first))
                        || !valid(i128::from(*first) + i128::from(*step) * last as i128)
                    {
                        return Err("arithmetic operand outside committed domain".into());
                    }
                    bytes.push(0);
                    bytes.extend_from_slice(&first.to_le_bytes());
                    bytes.extend_from_slice(&step.to_le_bytes());
                }
                Block::Explicit(values) => {
                    bytes.push(1);
                    for &value in values {
                        if !valid(i128::from(value)) {
                            return Err("arithmetic operand outside committed domain".into());
                        }
                        bytes.extend_from_slice(&value.to_le_bytes());
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(PartialEq, Eq)]
pub struct Packed {
    pub(super) values: Sequence,
    pub(super) live: usize,
    pub(super) stride: usize,
}

impl Packed {
    pub(super) fn value_at(&self, position: usize) -> Option<i64> {
        let lane = position % self.stride;
        let cell = position / self.stride * self.live + lane;
        (lane < self.live && cell < self.values.len()).then(|| self.values.get(cell))
    }

    pub(super) fn position(&self, cell: usize) -> usize {
        cell / self.live * self.stride + cell % self.live
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_columns_keep_live_order_and_skip_padding() {
        let mut values = Sequence::default();
        let expected: Vec<i64> = (0..2 * BLOCK + 1)
            .map(|i| match i {
                i if i < BLOCK => 2 * i as i64,
                i if i < 2 * BLOCK => (i % 5) as i64,
                _ => 42,
            })
            .collect();
        for &entry in &expected {
            values.push(entry);
        }
        assert!(matches!(&values.blocks[0], Block::Stride { step: 2, .. }));
        assert!(matches!(&values.blocks[1], Block::Explicit(_)));
        assert_eq!(
            (0..values.len()).map(|i| values.get(i)).collect::<Vec<_>>(),
            expected
        );
        let column = Packed {
            values,
            live: 3,
            stride: 4,
        };
        for (i, value) in expected.into_iter().enumerate() {
            assert_eq!(column.value_at(column.position(i)), Some(value));
        }
        assert_eq!(column.value_at(3), None);
        assert_eq!(column.value_at(1024), None);
    }
}
