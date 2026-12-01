//! Native Metal arithmetic for sparse K16 negacyclic ring products.

pub const MODULUS: u128 = u128::MAX - 0xffff_a7f6;

#[repr(transparent)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Field([u32; 4]);

impl Field {
    pub fn new(value: u128) -> Self {
        let value = value % MODULUS;
        Self(std::array::from_fn(|i| (value >> (32 * i)) as u32))
    }

    pub fn value(self) -> u128 {
        self.0
            .into_iter()
            .rev()
            .fold(0, |value, limb| (value << 32) | u128::from(limb))
    }
}

#[cfg(target_os = "macos")]
mod metal;
#[cfg(target_os = "macos")]
pub use metal::K16Product;
