//! A binary Merkle tree over the rows of a matrix, with BLAKE3.
//!
//! A leaf is the hash of one row's symbols; leaf and node hashes are domain-separated so a row
//! cannot be passed off as an inner node.

use super::gf128::Gf128;
use rayon::prelude::*;

pub type Digest = [u8; 32];

const LEAF_TAG: u8 = 0;
const NODE_TAG: u8 = 1;

fn hash_row(row: &[Gf128]) -> Digest {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&[LEAF_TAG]);
    for symbol in row {
        hasher.update(&symbol.0.to_le_bytes());
    }
    *hasher.finalize().as_bytes()
}

fn hash_node(left: &Digest, right: &Digest) -> Digest {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&[NODE_TAG]);
    hasher.update(left);
    hasher.update(right);
    *hasher.finalize().as_bytes()
}

/// The tree over `2^depth` rows: `layers[0]` holds the leaf hashes and the last layer the root.
#[derive(Clone, Debug)]
pub struct Tree {
    layers: Vec<Vec<Digest>>,
}

impl Tree {
    /// Commits to the rows of a row-major matrix of `width` symbols per row. The number of
    /// rows is a power of two.
    pub fn commit(matrix: &[Gf128], width: usize) -> Self {
        assert!(
            width > 0 && matrix.len().is_multiple_of(width),
            "matrix shape"
        );
        let rows = matrix.len() / width;
        assert!(
            rows.is_power_of_two(),
            "the tree is over a power of two rows"
        );
        let mut layers = vec![matrix.par_chunks(width).map(hash_row).collect::<Vec<_>>()];
        while layers[layers.len() - 1].len() > 1 {
            let below = &layers[layers.len() - 1];
            let above = below
                .par_chunks(2)
                .map(|pair| hash_node(&pair[0], &pair[1]))
                .collect();
            layers.push(above);
        }
        Self { layers }
    }

    pub fn root(&self) -> Digest {
        self.layers[self.layers.len() - 1][0]
    }

    /// The sibling hashes from row `index` up to the root.
    pub fn open(&self, index: usize) -> Vec<Digest> {
        let mut position = index;
        let mut path = Vec::with_capacity(self.layers.len() - 1);
        for layer in &self.layers[..self.layers.len() - 1] {
            path.push(layer[position ^ 1]);
            position >>= 1;
        }
        path
    }

    /// The deduplicated Merkle multi-proof authenticating every row in `sorted_unique_indices`
    /// (strictly ascending, in range) against [`Self::root`].
    pub fn open_multi(&self, sorted_unique_indices: &[usize]) -> Vec<Digest> {
        assert!(
            !sorted_unique_indices.is_empty(),
            "multi-proof requires at least one leaf"
        );
        let depth = self.layers.len() - 1;
        let mut proof = Vec::new();
        let mut current = sorted_unique_indices.to_vec();
        let mut next = Vec::with_capacity(current.len());
        for layer in &self.layers[..depth] {
            next.clear();
            let mut i = 0;
            while i < current.len() {
                let idx = current[i];
                if idx & 1 == 0 && i + 1 < current.len() && current[i + 1] == idx + 1 {
                    next.push(idx >> 1);
                    i += 2;
                } else {
                    proof.push(layer[idx ^ 1]);
                    next.push(idx >> 1);
                    i += 1;
                }
            }
            std::mem::swap(&mut current, &mut next);
        }
        proof
    }
}

/// Whether `rows` (concatenated, `width` symbols per row) are the rows at `sorted_unique_indices`
/// of the matrix committed to by `root`, a tree of `2^depth` rows, authenticated by the
/// deduplicated Merkle multi-proof `proof`.
pub fn verify_multi(
    root: &Digest,
    depth: usize,
    sorted_unique_indices: &[usize],
    rows: &[Gf128],
    width: usize,
    proof: &[Digest],
) -> bool {
    if width == 0 || sorted_unique_indices.is_empty() {
        return false;
    }
    let Some(expected_len) = sorted_unique_indices.len().checked_mul(width) else {
        return false;
    };
    if rows.len() != expected_len {
        return false;
    }
    let mut prev: Option<usize> = None;
    for &idx in sorted_unique_indices {
        if depth < usize::BITS as usize && idx >> depth != 0 {
            return false;
        }
        if prev.is_some_and(|p| idx <= p) {
            return false;
        }
        prev = Some(idx);
    }

    let mut current: Vec<(usize, Digest)> = sorted_unique_indices
        .iter()
        .zip(rows.chunks_exact(width))
        .map(|(&idx, row)| (idx, hash_row(row)))
        .collect();
    let mut next: Vec<(usize, Digest)> = Vec::with_capacity(current.len());
    let mut proof_pos = 0usize;

    for _ in 0..depth {
        next.clear();
        let mut i = 0usize;
        while i < current.len() {
            let Some(&(idx, digest)) = current.get(i) else {
                return false;
            };
            let parent = if idx & 1 == 0
                && current
                    .get(i + 1)
                    .is_some_and(|&(next_idx, _)| next_idx == idx + 1)
            {
                let Some(&(_, right)) = current.get(i + 1) else {
                    return false;
                };
                i += 2;
                hash_node(&digest, &right)
            } else {
                let Some(sibling) = proof.get(proof_pos) else {
                    return false;
                };
                proof_pos += 1;
                i += 1;
                if idx & 1 == 0 {
                    hash_node(&digest, sibling)
                } else {
                    hash_node(sibling, &digest)
                }
            };
            next.push((idx >> 1, parent));
        }
        std::mem::swap(&mut current, &mut next);
    }

    proof_pos == proof.len() && current.len() == 1 && current.first() == Some(&(0, *root))
}

/// Whether `row` is row `index` of the matrix committed to by `root`, a tree of `2^depth` rows.
pub fn verify_row(
    root: &Digest,
    depth: usize,
    index: usize,
    row: &[Gf128],
    path: &[Digest],
) -> bool {
    if path.len() != depth || (depth < usize::BITS as usize && index >> depth != 0) {
        return false;
    }
    let mut position = index;
    let mut digest = hash_row(row);
    for sibling in path {
        digest = if position & 1 == 0 {
            hash_node(&digest, sibling)
        } else {
            hash_node(sibling, &digest)
        };
        position >>= 1;
    }
    digest == *root
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(rows: usize, width: usize) -> Vec<Gf128> {
        (0..rows * width)
            .map(|i| Gf128(i as u128 * 0x9e37_79b9 + 1))
            .collect()
    }

    #[test]
    fn every_row_opens_and_nothing_else_does() {
        for (rows, width) in [(1usize, 3usize), (2, 1), (16, 4)] {
            let m = matrix(rows, width);
            let tree = Tree::commit(&m, width);
            let (root, depth) = (tree.root(), rows.trailing_zeros() as usize);
            for index in 0..rows {
                let row = &m[index * width..(index + 1) * width];
                let path = tree.open(index);
                assert!(verify_row(&root, depth, index, row, &path));
                let mut wrong = row.to_vec();
                wrong[0] += Gf128::ONE;
                assert!(!verify_row(&root, depth, index, &wrong, &path));
                assert!(!verify_row(&root, depth, index + rows, row, &path));
                if rows > 1 {
                    assert!(!verify_row(&root, depth, index ^ 1, row, &path));
                    let mut bad_path = path.clone();
                    bad_path[0][0] ^= 1;
                    assert!(!verify_row(&root, depth, index, row, &bad_path));
                    assert!(!verify_row(&root, depth, index, row, &path[1..]));
                }
            }
        }
    }

    #[test]
    fn a_row_is_not_an_inner_node() {
        // Two leaf hashes, presented as a one-row matrix of their bytes, do not reproduce the
        // root of the two-row tree.
        let m = matrix(2, 2);
        let tree = Tree::commit(&m, 2);
        let as_symbols: Vec<Gf128> = tree.layers[0]
            .iter()
            .flat_map(|d| {
                [
                    Gf128(u128::from_le_bytes(d[..16].try_into().unwrap())),
                    Gf128(u128::from_le_bytes(d[16..].try_into().unwrap())),
                ]
            })
            .collect();
        assert_ne!(Tree::commit(&as_symbols, 4).root(), tree.root());
    }

    #[test]
    fn multi_proof_verifies_subsets_and_rejects_tampering() {
        for (rows, width) in [(1usize, 3usize), (2, 1), (16, 4), (64, 2)] {
            let m = matrix(rows, width);
            let tree = Tree::commit(&m, width);
            let (root, depth) = (tree.root(), rows.trailing_zeros() as usize);
            let subsets: Vec<Vec<usize>> = if rows == 1 {
                vec![vec![0]]
            } else if rows == 2 {
                vec![vec![0], vec![1], vec![0, 1]]
            } else {
                vec![
                    vec![0],
                    vec![rows - 1],
                    vec![0, 1],
                    vec![1, 2, 5, 7, rows - 1],
                    (0..rows).step_by(3).collect(),
                    (0..rows).collect(),
                ]
            };
            for indices in subsets {
                let proof = tree.open_multi(&indices);
                let flat: Vec<Gf128> = indices
                    .iter()
                    .flat_map(|&idx| &m[idx * width..(idx + 1) * width])
                    .copied()
                    .collect();
                assert!(
                    verify_multi(&root, depth, &indices, &flat, width, &proof),
                    "rows={rows} indices={indices:?}"
                );
                if indices.len() == rows {
                    assert!(proof.is_empty(), "full-tree opening needs zero siblings");
                }
                // Mutate a row symbol.
                let mut bad_flat = flat.clone();
                bad_flat[0] += Gf128::ONE;
                assert!(!verify_multi(
                    &root, depth, &indices, &bad_flat, width, &proof
                ));
                // Mutate, truncate, or append to proof.
                if !proof.is_empty() {
                    let mut bad_proof = proof.clone();
                    bad_proof[0][0] ^= 1;
                    assert!(!verify_multi(
                        &root, depth, &indices, &flat, width, &bad_proof
                    ));
                    assert!(!verify_multi(
                        &root,
                        depth,
                        &indices,
                        &flat,
                        width,
                        &proof[..proof.len() - 1]
                    ));
                }
                let mut extra_proof = proof.clone();
                extra_proof.push([0u8; 32]);
                assert!(!verify_multi(
                    &root,
                    depth,
                    &indices,
                    &flat,
                    width,
                    &extra_proof
                ));
                // Unsorted / duplicate indices rejected.
                if indices.len() >= 2 {
                    let mut rev = indices.clone();
                    rev.reverse();
                    assert!(!verify_multi(&root, depth, &rev, &flat, width, &proof));
                    let mut dup = indices.clone();
                    dup[1] = dup[0];
                    assert!(!verify_multi(&root, depth, &dup, &flat, width, &proof));
                }
                // Out-of-range index rejected.
                let mut oob = indices.clone();
                *oob.last_mut().unwrap() = rows;
                assert!(!verify_multi(&root, depth, &oob, &flat, width, &proof));
            }
            // Empty indices rejected.
            assert!(!verify_multi(&root, depth, &[], &[], width, &[]));
        }
    }
}
