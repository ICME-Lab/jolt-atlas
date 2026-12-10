/// A finished transcript. Host serialization of the pair lives in `host`.
///
/// Hints ride beside the narg string. The protocol authenticates them against
/// an absorbed value (such as a Merkle root), or absorbs a binding to the hint
/// data before any challenge that depends on it (such as the column folds).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Proof {
    pub narg_string: Vec<u8>,
    pub hints: Vec<u8>,
}
