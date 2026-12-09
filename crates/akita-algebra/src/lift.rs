//! Branch-free signed integer lifts.

use crate::{CanonicalEncoding, Field};

/// The offset of [`lift_biased`].
pub const LIFT_BIAS: u64 = 1 << 63;

/// `x + 2^63` as a field element, by flipping `x`'s top bit: an unsigned
/// value that is nonzero for every `x > i64::MIN` (in a field with
/// `p > 2^64`). Its top bit is still `x`'s inverted sign, but the multiplier
/// never sees a zero or a 0/1 sign selector.
///
/// For a product with a secret integer, multiply this and subtract
/// `F(LIFT_BIAS)` times the factor: the multiplier then never sees a zero or
/// sign-selected operand in fields with `p > 2^64`, except at `i64::MIN`.
///
/// Control flow and addresses are independent of `x` when field arithmetic
/// and `F::from_u64` are data independent for inputs below
/// `2^min(F::MODULUS_BITS, 64)`. In the pinned Solinas prime fields, this
/// bound makes the conversion's reduction loop execute zero iterations.
#[inline]
pub fn lift_biased<F: Field + CanonicalEncoding>(x: i64) -> F {
    let biased = (x as u64) ^ LIFT_BIAS;
    let bits = F::MODULUS_BITS;
    if bits >= 64 {
        return F::from_u64(biased);
    }
    // The radix and number of chunks depend only on the public modulus width.
    let radix = 1u64 << bits;
    let mask = radix - 1;
    let radix = F::from_u64(radix);
    let mut shift = (63 / bits) * bits;
    let mut lifted = F::from_u64(biased >> shift);
    while shift != 0 {
        shift -= bits;
        lifted = F::from_u64((biased >> shift) & mask) + lifted * radix;
    }
    lifted
}

/// `x` as a field element with no branch on `x`, unlike
/// [`Ring::from_i64`](crate::Ring::from_i64): [`lift_biased`] minus the
/// constant bias. Fields with moduli at least 64 bits wide need no
/// multiplication. Smaller fields use the fixed radix assembly in
/// [`lift_biased`]. Use this for masks and response digits.
///
/// Control flow and addresses are independent of `x` under the arithmetic
/// assumptions of [`lift_biased`], including data-independent field subtraction.
#[inline]
pub fn lift_ct<F: Field + CanonicalEncoding>(x: i64) -> F {
    lift_biased::<F>(x) - F::from_u64(LIFT_BIAS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{Fp32, Ring};

    #[test]
    fn signed_lift_supports_narrow_fp32() {
        type F = Fp32<251>;
        for x in [i64::MIN, i64::MIN + 256, -1, 0, 1, i64::MAX] {
            assert_eq!(lift_ct::<F>(x), F::from_i64(x));
        }
    }
}
