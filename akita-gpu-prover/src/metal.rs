use super::Field;
use std::{
    ffi::{c_char, c_void, CStr, CString},
    ptr::NonNull,
};

const SHADER: &str = include_str!("k16.metal");
const ERROR_LEN: usize = 1024;

extern "C" {
    fn akita_k16_create(
        source: *const c_char,
        key: *const Field,
        key_bytes: usize,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
    fn akita_k16_destroy(state: *mut c_void);
    fn akita_k16_run(
        state: *mut c_void,
        selectors: *const u8,
        selector_bytes: usize,
        result: *mut Field,
        result_bytes: usize,
        shape: *const u32,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
}

/// A public key uploaded once as a list of polynomials with equal ring dimension.
pub struct K16Product {
    state: NonNull<c_void>,
    degree: usize,
    terms: usize,
}

impl K16Product {
    pub fn new(degree: usize, key: &[Field]) -> Result<Self, String> {
        if !matches!(degree, 128 | 512)
            || key.is_empty()
            || !key.len().is_multiple_of(degree)
            || key.len() > u32::MAX as usize
        {
            return Err("invalid K16 key geometry".to_owned());
        }
        let source = CString::new(SHADER).map_err(|err| err.to_string())?;
        let mut error = [0; ERROR_LEN];
        // The bridge copies the key. A non-null pointer transfers one retained
        // Objective-C object to this plan.
        let pointer = unsafe {
            akita_k16_create(
                source.as_ptr(),
                key.as_ptr(),
                std::mem::size_of_val(key),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        let state = NonNull::new(pointer).ok_or_else(|| message(&error))?;
        Ok(Self {
            state,
            degree,
            terms: key.len() / degree,
        })
    }

    /// The layout is [output group][key term][degree / 16]. Selectors 0–15
    /// identify a monomial and 16 denotes the zero row.
    pub fn accumulate(&mut self, selectors: &[u8]) -> Result<Vec<Field>, String> {
        let per_group = self.terms * (self.degree / 16);
        if selectors.is_empty()
            || !selectors.len().is_multiple_of(per_group)
            || selectors.len() > u32::MAX as usize
            || selectors.iter().any(|&s| s > 16)
        {
            return Err("invalid K16 selector geometry".to_owned());
        }
        let count = (selectors.len() / per_group)
            .checked_mul(self.degree)
            .filter(|&len| len <= u32::MAX as usize)
            .ok_or_else(|| "K16 result exceeds Metal indices".to_owned())?;
        let mut result = Vec::new();
        result
            .try_reserve_exact(count)
            .map_err(|err| err.to_string())?;
        result.resize(count, Field::default());
        let shape = [self.degree as u32, self.terms as u32, count as u32];
        let mut error = [0; ERROR_LEN];
        // The driver waits for GPU completion before touching the output.
        let ok = unsafe {
            akita_k16_run(
                self.state.as_ptr(),
                selectors.as_ptr(),
                selectors.len(),
                result.as_mut_ptr(),
                std::mem::size_of_val(result.as_slice()),
                shape.as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if ok {
            Ok(result)
        } else {
            Err(message(&error))
        }
    }
}

impl Drop for K16Product {
    fn drop(&mut self) {
        unsafe { akita_k16_destroy(self.state.as_ptr()) };
    }
}

fn message(buffer: &[c_char; ERROR_LEN]) -> String {
    // The native bridge NUL-terminates the error buffer.
    unsafe { CStr::from_ptr(buffer.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}
