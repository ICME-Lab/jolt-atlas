use crate::*;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct F(pub(crate) u128);

#[inline]
pub(crate) fn canonical(x: u128) -> u128 {
    if x >= MODULUS {
        x - MODULUS
    } else {
        x
    }
}

#[inline]
pub(crate) fn reduce(x: u128) -> u128 {
    canonical((x & MASK) + 69 * (x >> 119))
}

jolt_field::impl_ring_ops!(impl[] F {
    add(a,b): Self(canonical(a.0 + b.0)),
    sub(a,b): Self(canonical(a.0 + MODULUS - b.0)),
    mul(a,b): a.product(b),
    neg(a): Self(canonical(MODULUS - a.0)),
    zero: Self(0),
    one: Self(1),
});
jolt_field::impl_serde_bytes!(impl[] F, 16);

impl std::fmt::Display for F {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(out)
    }
}

impl F {
    #[inline]
    pub(crate) fn product(self, b: Self) -> Self {
        let [a0, a1] = [(self.0 as u64) as u128, self.0 >> 64];
        let [b0, b1] = [(b.0 as u64) as u128, b.0 >> 64];
        let lo = a0 * b0;
        let mid = a0 * b1 + a1 * b0 + (lo >> 64);
        let hi = a1 * b1 + (mid >> 64);
        let low = ((mid & ((1 << 55) - 1)) << 64) | (lo as u64) as u128;
        let high = (hi << 9) | ((mid as u64 >> 55) as u128);
        Self(reduce(low + 69 * high))
    }

    #[inline]
    pub(crate) fn times(self, x: i128) -> Self {
        let Ok(abs) = u64::try_from(x.unsigned_abs()) else {
            return self * Self::from_i128(x);
        };
        let abs = u128::from(abs);
        let lo = u128::from(self.0 as u64) * abs;
        let hi = (self.0 >> 64) * abs + (lo >> 64);
        let value = Self(reduce(
            (lo as u64 as u128 | ((hi & ((1 << 55) - 1)) << 64)) + 69 * (hi >> 55),
        ));
        if x < 0 {
            -value
        } else {
            value
        }
    }

    pub(crate) fn scalar(self) -> Scalar {
        Scalar::from(self.0)
    }
}

impl Ring for F {
    fn from_u64(x: u64) -> Self {
        Self(x.into())
    }
    fn from_i64(x: i64) -> Self {
        let a = Self(u128::from(x.unsigned_abs()));
        if x < 0 {
            -a
        } else {
            a
        }
    }
    fn from_u128(x: u128) -> Self {
        Self(reduce(x))
    }
    fn from_i128(x: i128) -> Self {
        let a = Self(reduce(x.unsigned_abs()));
        if x < 0 {
            -a
        } else {
            a
        }
    }
}

impl Field for F {
    fn inverse(&self) -> Option<Self> {
        (self.0 != 0).then(|| Self(Scalar::META.pow(self.0, MODULUS - 2)))
    }
    fn random<R: rand_core::RngCore>(rng: &mut R) -> Self {
        loop {
            let mut bytes = [0u8; 16];
            rng.fill_bytes(&mut bytes);
            if let Some(x) = challenge(bytes) {
                return x;
            }
        }
    }
}

impl CanonicalBytes for F {
    const NUM_BYTES: usize = 16;
    fn to_bytes_le(&self, out: &mut [u8]) {
        out.copy_from_slice(&self.0.to_le_bytes());
    }
}

impl CanonicalEncoding for F {
    const MODULUS_BITS: u32 = 119;
    const CHALLENGE_SET_LIMBS: [u64; 4] = [MODULUS as u64, (MODULUS >> 64) as u64, 0, 0];
    fn from_bytes_le_checked(bytes: &[u8]) -> Option<Self> {
        Self::from_u128_checked(u128::from_le_bytes(bytes.try_into().ok()?))
    }
    fn from_bytes_le_reduced(bytes: &[u8]) -> Self {
        bytes
            .iter()
            .rev()
            .fold(Self::zero(), |sum, &b| sum.times(256) + Self(u128::from(b)))
    }
    fn num_bits(&self) -> u32 {
        128 - self.0.leading_zeros()
    }
    fn to_u128_checked(&self) -> Option<u128> {
        Some(self.0)
    }
    fn from_u128_checked(x: u128) -> Option<Self> {
        (x < MODULUS).then_some(Self(x))
    }
    fn from_u128_reduced(x: u128) -> Self {
        Self(reduce(x))
    }
}

impl Encoding for F {
    fn encode(&self) -> impl AsRef<[u8]> {
        self.0.to_le_bytes()
    }
}
