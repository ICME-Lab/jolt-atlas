use super::{bind_batch, digest, scalar, setup_prefix, Batch, Field, Reduction, Round};
use std::{
    ffi::{c_char, c_void, CStr},
    ptr::NonNull,
};

#[path = "commitment.rs"]
mod commitment;
pub use crate::transcript::Transcript;
use commitment::Shape;
pub use commitment::{
    CommittedK16, CommittedWitness, FoldLayout, Folded, K16Key, K16Layout, OpeningKey,
    OpeningLayout, PreparedOpening, RootFold, RootSchedule, Selectors, SparseFamily, Stage1,
    Stage1Schedule, SuccessorKey, Witness,
};

const CODE: &str = concat!(
    include_str!("field.metal"),
    include_str!("reduction.metal"),
    include_str!("compression.metal"),
    include_str!("commitment.metal"),
    include_str!("opening.metal"),
    include_str!("fold.metal"),
    include_str!("witness.metal"),
    include_str!("range.metal"),
);
const ERROR_LEN: usize = 512;

#[repr(C)]
struct Bytes {
    ptr: *const u8,
    len: usize,
}

impl Bytes {
    fn new<T>(data: &[T]) -> Self {
        Self {
            ptr: data.as_ptr().cast(),
            len: std::mem::size_of_val(data),
        }
    }
}

extern "C" {
    fn akita_metal_new(code: Bytes, error: *mut c_char, capacity: usize) -> *mut c_void;
    fn akita_metal_columns(metal: *mut c_void, data: Bytes) -> *mut c_void;
    fn akita_metal_release(handle: *mut c_void);
    fn akita_metal_setup(
        metal: *mut c_void,
        bytes: usize,
        contents: *mut *mut [u8; 16],
    ) -> *mut c_void;
    fn akita_metal_compress(
        metal: *mut c_void,
        source: *mut c_void,
        prefix: *mut c_void,
        count: u32,
        prepared: *mut c_void,
        shape: *const Shape,
        inner: *mut c_void,
        inner_shape: *const Shape,
        encoding: *const u32,
        root: *mut u8,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut c_void;
    fn akita_metal_reduce(
        metal: *mut c_void,
        columns: *mut c_void,
        input: *const Bytes,
        shape: *const u32,
        messages: *mut u8,
        terminal: *mut u8,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
}

struct Object(NonNull<c_void>);
impl Drop for Object {
    fn drop(&mut self) {
        // Both constructors transfer one retained Objective-C object.
        unsafe { akita_metal_release(self.0.as_ptr()) };
    }
}

pub struct Metal(Object);

pub struct Columns<'a> {
    owner: &'a Metal,
    buffer: Object,
    width: usize,
    variables: usize,
}

pub struct Setup<'a> {
    owner: &'a Metal,
    count: usize,
    prefix: Object,
}

pub struct Compressed {
    root: [u8; 256],
    _state: Object,
}

impl Compressed {
    pub fn root(&self) -> &[u8; 256] {
        &self.root
    }
}

pub struct Records {
    rounds: Vec<Round>,
    evaluations: Vec<Field>,
}

impl Records {
    pub fn reduction(&self) -> Reduction<'_> {
        Reduction {
            rounds: &self.rounds,
            evaluations: &self.evaluations,
        }
    }
}

impl Metal {
    pub fn new() -> Result<Self, String> {
        let mut error = [0; ERROR_LEN];
        // The bridge only borrows the source while compiling it.
        let handle = unsafe {
            akita_metal_new(Bytes::new(CODE.as_bytes()), error.as_mut_ptr(), error.len())
        };
        NonNull::new(handle)
            .map(|object| Self(Object(object)))
            .ok_or_else(|| message(&error))
    }

    /// Upload column-major evaluations once. The reduction leaves this
    /// immutable buffer available for the commitment and other consumers.
    pub fn upload(
        &self,
        width: usize,
        variables: usize,
        data: &[Field],
    ) -> Result<Columns<'_>, String> {
        if width == 0
            || variables >= u32::BITS as usize
            || (1usize << variables).checked_mul(width) != Some(data.len())
            || data.len() > u32::MAX as usize
        {
            return Err("invalid device column dimensions".into());
        }
        Ok(Columns {
            owner: self,
            buffer: self.upload_fields(data)?,
            width,
            variables,
        })
    }

    fn upload_fields(&self, data: &[Field]) -> Result<Object, String> {
        let bytes: Vec<_> = data.iter().flat_map(|&value| value.to_bytes()).collect();
        self.upload_bytes(Bytes::new(&bytes))
    }

    fn upload_bytes(&self, data: Bytes) -> Result<Object, String> {
        // The driver copies the initialized bytes before the bridge returns.
        let handle = unsafe { akita_metal_columns(self.0 .0.as_ptr(), data) };
        NonNull::new(handle)
            .map(Object)
            .ok_or_else(|| "allocate field coefficients on Metal".into())
    }

    /// Expand the common Akita matrix prefix into its resident Metal allocation.
    pub fn setup(&self, seed: [u8; 32], count: usize) -> Result<Setup<'_>, String> {
        if !((1..=u32::MAX as usize).contains(&count)) {
            return Err("invalid Akita public prefix length".into());
        }
        let bytes = count
            .checked_mul(16)
            .ok_or("Akita public prefix size overflow")?;
        let mut contents = std::ptr::null_mut();
        // The shared allocation is retained by this object, and only this call mutates it.
        let handle = unsafe { akita_metal_setup(self.0 .0.as_ptr(), bytes, &mut contents) };
        let prefix = NonNull::new(handle)
            .map(Object)
            .ok_or("allocate Akita setup on Metal")?;
        setup_prefix(seed, unsafe {
            std::slice::from_raw_parts_mut(contents, count)
        });
        Ok(Setup {
            owner: self,
            count,
            prefix,
        })
    }

    /// Compress the resident B image in slice, polynomial and coefficient order.
    #[cfg(test)]
    pub(crate) fn compress(
        &self,
        image: &Columns<'_>,
        setup: &Setup<'_>,
    ) -> Result<Compressed, String> {
        let count = image.width << image.variables;
        if !std::ptr::eq(self, image.owner)
            || !std::ptr::eq(self, setup.owner)
            || count > 512
            || count % 32 != 0
            || count * 128 > setup.count
        {
            return Err("invalid Akita B image or public prefix".into());
        }
        self.root(&image.buffer, setup, count as u32, None, None)
    }

    fn root(
        &self,
        source: &Object,
        setup: &Setup<'_>,
        count: u32,
        key: Option<(&Object, &Shape)>,
        dense: Option<(&Object, &Shape, &[u32; 3])>,
    ) -> Result<Compressed, String> {
        let (prepared, shape) = key
            .map_or((std::ptr::null_mut(), std::ptr::null()), |(key, shape)| {
                (key.0.as_ptr(), shape as *const Shape)
            });
        let (inner, inner_shape, encoding) = dense.map_or(
            (std::ptr::null_mut(), std::ptr::null(), std::ptr::null()),
            |(key, geometry, encoding)| {
                (key.0.as_ptr(), geometry as *const Shape, encoding.as_ptr())
            },
        );
        let mut root = [0; 256];
        let mut error = [0; ERROR_LEN];
        // Both stages finish before the bridge writes the root on the host.
        let state = unsafe {
            akita_metal_compress(
                self.0 .0.as_ptr(),
                source.0.as_ptr(),
                setup.prefix.0.as_ptr(),
                count,
                prepared,
                shape,
                inner,
                inner_shape,
                encoding,
                root.as_mut_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        let state = NonNull::new(state)
            .map(Object)
            .ok_or_else(|| message(&error))?;
        Ok(Compressed {
            root,
            _state: state,
        })
    }

    pub fn reduce(&self, batch: &Batch<'_>, columns: &Columns<'_>) -> Result<Records, String> {
        if !std::ptr::eq(self, columns.owner)
            || batch.columns != columns.width
            || batch.variables != columns.variables
        {
            return Err("evaluation requests and device columns disagree".into());
        }
        self.reduce_device(batch, &columns.buffer, 0)
    }

    fn reduce_device(
        &self,
        batch: &Batch<'_>,
        input: &Object,
        selector_rows: u32,
    ) -> Result<Records, String> {
        let n = batch.variables;
        if n >= u32::BITS as usize
            || batch
                .columns
                .checked_mul(1usize << n)
                .is_none_or(|len| len > u32::MAX as usize)
            || batch.commitment.is_empty()
            || batch.requests.is_empty()
            || batch.requests.len() > u32::MAX as usize
            || batch
                .requests
                .iter()
                .any(|r| r.column >= batch.columns || r.point.len() != n)
        {
            return Err("evaluation requests exceed the device group shape".into());
        }
        let low = n / 2;
        let stride = (2usize << low) + (2usize << (n - low));
        if batch
            .requests
            .len()
            .checked_mul(stride)
            .is_none_or(|n| n > u32::MAX as usize)
        {
            return Err("public equality factors exceed device indices".into());
        }
        let seed = bind_batch(batch);
        let mix = scalar(&digest(b"segment/mix/v1", &[&seed]));
        let initial = digest(b"segment/sumcheck/v1", &[&seed]);
        let mut order: Vec<_> = (0..batch.requests.len()).collect();
        order.sort_unstable_by_key(|&i| batch.requests[i].column);
        let mut ends = vec![0u32; batch.columns + 1];
        let mut powers = Vec::with_capacity(order.len());
        let mut power = Field::ONE;
        for request in batch.requests {
            powers.push(power.to_bytes());
            power = power * mix;
            ends[request.column + 1] += 1;
        }
        for i in 0..batch.columns {
            ends[i + 1] += ends[i];
        }
        let mut factors = Vec::with_capacity(order.len() * stride);
        let mut coordinates = Vec::with_capacity(order.len() * n);
        let mut weights = Vec::with_capacity(order.len());
        for index in order {
            let point = batch.requests[index].point;
            weights.push(powers[index]);
            coordinates.extend(point.iter().map(|&r| r.to_bytes()));
            suffixes(&point[n - low..], &mut factors);
            suffixes(&point[..n - low], &mut factors);
        }
        let inputs = [
            Bytes::new(&ends),
            Bytes::new(&coordinates),
            Bytes::new(&factors),
            Bytes::new(&weights),
            Bytes::new(&initial),
        ];
        let shape = [
            n as u32,
            batch.columns as u32,
            low as u32,
            stride as u32,
            selector_rows,
        ];
        let mut messages = vec![[0u8; 64]; n];
        let mut terminal = vec![[0u8; 16]; batch.columns];
        let mut error = [0; ERROR_LEN];
        // All rounds are encoded using the validated dimensions above. The
        // bridge waits once and only copies the round records and terminal values.
        let ok = unsafe {
            akita_metal_reduce(
                self.0 .0.as_ptr(),
                input.0.as_ptr(),
                inputs.as_ptr(),
                shape.as_ptr(),
                messages.as_mut_ptr().cast(),
                terminal.as_mut_ptr().cast(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if !ok {
            return Err(message(&error));
        }
        let read = |bytes: [u8; 16]| {
            Field::from_bytes(bytes).ok_or("noncanonical field output from Metal")
        };
        let rounds = messages
            .into_iter()
            .map(|bytes| {
                Ok::<_, &str>(Round {
                    coefficients: [
                        read(bytes[..16].try_into().unwrap())?,
                        read(bytes[16..32].try_into().unwrap())?,
                        read(bytes[32..48].try_into().unwrap())?,
                    ],
                    nonce: u64::from_le_bytes(bytes[48..56].try_into().unwrap()),
                })
            })
            .collect::<Result<_, _>>()?;
        let evaluations = terminal.into_iter().map(read).collect::<Result<_, _>>()?;
        Ok(Records {
            rounds,
            evaluations,
        })
    }
}

// Store a tree of suffix weights for one half of a point. A suffix of length
// k occupies [2^k, 2^(k+1)). No per-column equality table is materialized.
fn suffixes(point: &[Field], output: &mut Vec<[u8; 16]>) {
    let start = output.len();
    output.push([0; 16]);
    let mut row = vec![Field::ONE];
    output.push(Field::ONE.to_bytes());
    for &coordinate in point.iter().rev() {
        row = [Field::ONE - coordinate, coordinate]
            .into_iter()
            .flat_map(|weight| row.iter().map(move |&prior| prior * weight))
            .collect();
        output.extend(row.iter().map(|&weight| weight.to_bytes()));
    }
    debug_assert_eq!(output.len() - start, 2 << point.len());
}

fn message(error: &[c_char; ERROR_LEN]) -> String {
    // The native bridge NUL-terminates the supplied buffer.
    unsafe { CStr::from_ptr(error.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

#[cfg(test)]
fn read_state(metal: &Metal, state: &Object, digits: &mut [i8], rows: &mut [[u8; 16]]) {
    extern "C" {
        fn akita_metal_fold_bytes(
            metal: *mut c_void,
            state: *mut c_void,
            digits: *mut i8,
            digit_len: usize,
            rows: *mut u8,
            row_len: usize,
        ) -> bool;
    }
    assert!(unsafe {
        akita_metal_fold_bytes(
            metal.0 .0.as_ptr(),
            state.0.as_ptr(),
            digits.as_mut_ptr(),
            digits.len(),
            rows.as_mut_ptr().cast(),
            std::mem::size_of_val(rows),
        )
    });
}
