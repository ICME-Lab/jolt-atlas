/// Magnitude counts of an Akita sparse challenge with no operator-norm filter.
#[derive(Clone, Copy)]
pub struct SparseFamily {
    pub ones: usize,
    pub twos: usize,
}

pub(super) struct Shell {
    table: Vec<u128>,
    stride: usize,
    dimension: usize,
    family: SparseFamily,
    ones_rank: u128,
    rank_bits: usize,
}

impl SparseFamily {
    /// Length of a group squeeze, in bytes, rounded to a Spongefish word.
    pub fn message_len(self, dimension: usize, pairs: usize) -> Option<usize> {
        self.shell(dimension)?.message_len(pairs)
    }

    pub(super) fn shell(self, dimension: usize) -> Option<Shell> {
        let weight = self.ones.checked_add(self.twos)?;
        if !dimension.is_power_of_two()
            || dimension > 1024
            || !(1..=128).contains(&weight)
            || weight > dimension
        {
            return None;
        }
        let stride = self.ones.max(self.twos) + 1;
        let mut table = vec![0u128; (dimension + 1) * stride];
        table[0] = 1;
        for n in 1..=dimension {
            table[n * stride] = 1;
            for k in 1..=n.min(stride - 1) {
                let a = (n - 1) * stride + k;
                table[n * stride + k] = table[a].saturating_add(table[a - 1]);
            }
        }
        let ones_rank = table[dimension * stride + self.ones];
        let twos_rank = table[(dimension - self.ones) * stride + self.twos];
        // A saturated entry at a rank-space endpoint cannot be decoded exactly.
        if ones_rank == u128::MAX || twos_rank == u128::MAX {
            return None;
        }
        let rank_bits = ones_rank.checked_mul(twos_rank)?.ilog2() as usize;
        Some(Shell {
            table,
            stride,
            dimension,
            family: self,
            ones_rank,
            rank_bits,
        })
    }
}

impl Shell {
    fn weight(&self) -> usize {
        self.family.ones + self.family.twos
    }

    pub(super) fn message_len(&self, pairs: usize) -> Option<usize> {
        let bits = pairs.checked_mul(self.weight() + self.rank_bits)?;
        let bytes = bits.div_ceil(64) * 8;
        (pairs != 0 && bytes <= (1 << 24)).then_some(bytes)
    }

    fn subset(&self, output: &mut [usize], mut rank: u128, mut limit: usize) {
        for (i, position) in output.iter_mut().enumerate().rev() {
            let k = i + 1;
            while self.table[(limit - 1) * self.stride + k] > rank {
                limit -= 1;
            }
            *position = limit - 1;
            rank -= self.table[*position * self.stride + k];
            limit = *position;
        }
    }

    pub(super) fn decode(&self, pairs: usize, message: &[u8]) -> Option<(Vec<u32>, Vec<u32>)> {
        if Some(message.len()) != self.message_len(pairs)
            || pairs.checked_mul(self.weight())? > i32::MAX as usize / 2
        {
            return None;
        }
        let weight = self.weight();
        let slot_bits = weight + self.rank_bits;
        let words: Vec<_> = message
            .chunks_exact(8)
            .map(|bytes| u64::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        let mut terms = vec![0u32; pairs * weight];
        let mut positions = [0usize; 128];
        for (slot, output) in terms.chunks_exact_mut(weight).enumerate() {
            let offset = slot * slot_bits;
            let signs = read_bits(&words, offset, weight);
            let rank = read_bits(&words, offset + weight, self.rank_bits);
            let (ones, twos) = positions[..weight].split_at_mut(self.family.ones);
            self.subset(ones, rank % self.ones_rank, self.dimension);
            self.subset(twos, rank / self.ones_rank, self.dimension - ones.len());
            // The second rank is over the complement of the first subset.
            let mut skip = 0;
            for position in twos {
                while skip < ones.len() && ones[skip] <= *position + skip {
                    skip += 1;
                }
                *position += skip;
            }
            for (i, (&position, word)) in positions.iter().zip(output).enumerate() {
                let magnitude = if i < self.family.ones { 1i16 } else { 2 };
                let sign = if (signs >> i) & 1 == 0 { 1 } else { -1 };
                *word = position as u32 | (u32::from((sign * magnitude) as u16) << 16);
            }
        }
        let end = (0..=pairs).map(|slot| (slot * weight) as u32).collect();
        Some((end, terms))
    }
}

fn read_bits(words: &[u64], mut start: usize, width: usize) -> u128 {
    let mut value = 0u128;
    let mut written = 0;
    while written < width {
        let shift = start % 64;
        let count = (64 - shift).min(width - written);
        let chunk = (words[start / 64] >> shift) & (u64::MAX >> (64 - count));
        value |= u128::from(chunk) << written;
        start += count;
        written += count;
    }
    value
}

#[cfg(test)]
#[path = "../tests/support/sparse.rs"]
mod tests;
