use std::ops::{Add, Mul, Sub};

const OFFSET: u128 = 0xffff_a7f7;
pub const MODULUS: u128 = u128::MAX - (OFFSET - 1);

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Field(u128);

impl Field {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);

    pub const fn from_u128(value: u128) -> Self {
        if value >= MODULUS {
            Self(value - MODULUS)
        } else {
            Self(value)
        }
    }

    pub fn from_bytes(bytes: [u8; 16]) -> Option<Self> {
        let value = u128::from_le_bytes(bytes);
        (value < MODULUS).then_some(Self(value))
    }

    pub fn to_bytes(self) -> [u8; 16] {
        self.0.to_le_bytes()
    }
}

impl Add for Field {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        let (low, carry) = self.0.overflowing_add(rhs.0);
        if carry {
            Self(low + OFFSET)
        } else {
            Self::from_u128(low)
        }
    }
}

impl Sub for Field {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        if self.0 >= rhs.0 {
            Self(self.0 - rhs.0)
        } else {
            Self(MODULUS - (rhs.0 - self.0))
        }
    }
}

impl Mul for Field {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        let (a, b) = (u128::from(self.0 as u64), self.0 >> 64);
        let (c, d) = (u128::from(rhs.0 as u64), rhs.0 >> 64);
        let ac = a * c;
        let ad = a * d;
        let bc = b * c;
        let middle = (ac >> 64) + u128::from(ad as u64) + u128::from(bc as u64);
        let high = b * d + (ad >> 64) + (bc >> 64) + (middle >> 64);
        let low = (middle << 64) | u128::from(ac as u64);

        // The upper half has weight OFFSET in the field. After the first
        // fold, the remaining carry is at most OFFSET.
        let tail = u128::from(high as u64) * OFFSET;
        let head = (high >> 64) * OFFSET + (tail >> 64);
        let folded = (head << 64) | u128::from(tail as u64);
        let (sum, carry) = low.overflowing_add(folded);
        Self::from_u128(sum) + Self(((head >> 64) + u128::from(carry)) * OFFSET)
    }
}
