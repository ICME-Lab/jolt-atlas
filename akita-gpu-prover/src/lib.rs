//! GPU kernels for the standalone Akita model prover.
pub const METAL_SOURCE: &str = include_str!("prover.metal");
// Per token: mixed-row RMS statistics; then for each inner block 16 masses,
// with a key index in each high word, and 16 signed QK dot products.
const NORM_ROWS: usize = 27 * 26 + 8;
const ATTENTION_WORDS: usize = 16 + 16;
fn silu_groups(rows: usize) -> usize {
    (4 * rows).div_ceil(47)
}
fn row_words(rows: usize) -> usize {
    ROW_WORDS * rows + 27 + (27 * silu_root_slots(rows) + 4 * (11 * rows).div_ceil(47)) * 32
}
fn attention_tiles(live: usize, prefix: usize) -> usize {
    (16 * live.next_power_of_two() * prefix).div_ceil(4096)
}
const ROUNDING_INPUTS: usize = 25;
const ARCHIVE_SLOTS: usize = ROUNDING_INPUTS + 2;
fn archive_slot(layer: usize, kind: usize) -> usize {
    ARCHIVE_SLOTS * layer + kind - 4 + kind.saturating_sub(27)
}
const LOOKUP_INPUTS: usize = 4 + ROUNDING_INPUTS;
fn lookup_point_offset(row: usize, layer: usize, input: usize) -> usize {
    (row * (27 * LOOKUP_INPUTS + 64) + layer * LOOKUP_INPUTS + input) * 256
}
fn lookup_groups(live: usize, prefix: usize, m: u64) -> [usize; LOOKUP_INPUTS] {
    let tiles = attention_tiles(live, prefix);
    let mut counts = [(11 * prefix).div_ceil(47); LOOKUP_INPUTS];
    counts[27..].fill((13 * prefix).div_ceil(47));
    counts[..4].copy_from_slice(&[
        silu_groups(prefix),
        (prefix * (m as u32).count_ones() as usize).div_ceil(47),
        (4 * tiles).div_ceil(47),
        (tiles * (52 + (m >> 32).count_ones() as usize)).div_ceil(47),
    ]);
    counts
}
fn layer_groups(layer: usize, live: usize, prefix: usize, mask: u64) -> [usize; LOOKUP_INPUTS] {
    if layer < 27 {
        return lookup_groups(live, prefix, mask);
    }
    let mut counts = [0; LOOKUP_INPUTS];
    counts[4..8].fill((11 * prefix).div_ceil(47));
    counts
}
fn silu_root_slots(rows: usize) -> usize {
    lookup_groups(rows, rows, 0x0000_ffff_0fff_ffff)
        .iter()
        .sum()
}
fn silu_offsets(live: usize, stats: &[u64]) -> std::io::Result<[usize; 29]> {
    let masks = stats
        .get(ROW_WORDS * live..ROW_WORDS * live + 27)
        .ok_or_else(wire_error)?;
    let mut slots = [0; 29];
    for (l, &m) in masks.iter().enumerate() {
        if m & !0x0000ffff0fffffffu64 != 0 {
            return Err(wire_error());
        }
        slots[l + 1] = slots[l] + lookup_groups(live, live, m).iter().sum::<usize>();
    }
    slots[28] = slots[27] + 4 * (11 * live).div_ceil(47);
    Ok(slots)
}
fn stored_words(live: usize, slots: &[usize; 29]) -> usize {
    ROW_WORDS * live + 27 + slots[28] * 32
}
const ROW_WORDS: usize = NORM_ROWS + 27 * ATTENTION_WORDS;
const FOLD_ATTEMPTS: u32 = 1 << 12;
const INV_1448: u128 = 240406672210027657543530541020928972259;
pub const MODULUS: u128 = u128::MAX - 0xffff_a7f6;

#[cfg(target_os = "macos")]
mod metal {
    use super::{
        archive_slot, lookup_point_offset, HeadProof, MarginProof, ProductProof, RmsSquare,
        ARCHIVE_SLOTS, ATTENTION_WORDS, LOOKUP_INPUTS, NORM_ROWS, ROW_WORDS,
    };
    #[cfg(test)]
    mod retry {
        include!("../tests/retry.rs");
    }
    #[cfg(test)]
    mod norm {
        include!("../tests/norm.rs");
    }
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::ptr::{null_mut, NonNull};

    type Id = *mut c_void;
    #[repr(C)]
    struct Size(usize, usize, usize);

    #[link(name = "Metal", kind = "framework")]
    extern "C" {
        fn MTLCreateSystemDefaultDevice() -> Id;
    }
    #[link(name = "objc")]
    extern "C" {
        fn objc_msgSend();
        fn sel_registerName(name: *const c_char) -> Id;
        fn objc_getClass(name: *const c_char) -> Id;
        fn objc_retain(obj: Id) -> Id;
        fn objc_release(obj: Id);
        fn objc_autoreleasePoolPush() -> Id;
        fn objc_autoreleasePoolPop(pool: Id);
    }
    macro_rules! send {
        ($obj:expr,$sel:literal $(,$ty:ty => $arg:expr)* ; $ret:ty) => {{
            let call = std::mem::transmute::<unsafe extern "C" fn(),unsafe extern "C" fn(Id, Id $(,$ty)*) -> $ret>(objc_msgSend);
            call($obj,sel_registerName(concat!($sel,"\0").as_ptr().cast()) $(,$arg)*)
        }}
    }
    struct Pool(Id);
    impl Pool {
        fn new() -> Self {
            unsafe { Self(objc_autoreleasePoolPush()) }
        }
    }
    impl Drop for Pool {
        fn drop(&mut self) {
            unsafe { objc_autoreleasePoolPop(self.0) }
        }
    }
    struct Object(NonNull<c_void>);
    impl Object {
        fn take(ptr: Id) -> Result<Self, String> {
            NonNull::new(ptr)
                .map(Self)
                .ok_or_else(|| "Metal resource allocation failed".into())
        }
        fn id(&self) -> Id {
            self.0.as_ptr()
        }
    }
    impl Drop for Object {
        fn drop(&mut self) {
            unsafe { objc_release(self.id()) }
        }
    }
    unsafe fn string(s: &str) -> Id {
        let bytes = CString::new(s).expect("static Metal name or source");
        send!(objc_getClass(c"NSString".as_ptr()),"stringWithUTF8String:",*const c_char=>bytes.as_ptr();Id)
    }
    unsafe fn error(obj: Id) -> String {
        if obj.is_null() {
            return "Metal returned no diagnostic".into();
        }
        let text = send!(obj,"localizedDescription";Id);
        let bytes = send!(text,"UTF8String";*const c_char);
        if bytes.is_null() {
            return "Metal error".into();
        }
        CStr::from_ptr(bytes).to_string_lossy().into_owned()
    }

    pub struct Metal {
        device: Object,
        queue: Object,
        pipes: Vec<Object>,
        max_buffer: usize,
        working_set: usize,
    }
    impl Metal {
        pub fn new() -> Result<Self, String> {
            let _pool = Pool::new();
            unsafe {
                let device = Object::take(MTLCreateSystemDefaultDevice())?;
                let queue = Object::take(send!(device.id(),"newCommandQueue";Id))?;
                let mut err = null_mut();
                let lib = send!(device.id(),"newLibraryWithSource:options:error:",Id=>string(super::METAL_SOURCE),Id=>null_mut(),*mut Id=>&mut err;Id);
                let lib = Object::take(lib).map_err(|_| error(err))?;
                let mut pipes = Vec::new();
                for name in [
                    "product_parts",
                    "product_round",
                    "product_fold",
                    "product_tail",
                    "row_weights",
                    "project_inputs",
                    "project_weights",
                    "project_sum",
                    "setup_pages",
                    "sparse_image",
                    "balanced_digits",
                    "outer_tiles",
                    "outer_sum",
                    "compress_bits",
                    "sparse_at_point",
                    "eval_rows",
                    "load_q14",
                    "embedding",
                    "rms",
                    "q14_matmul",
                    "rotate_qk",
                    "causal_scores",
                    "weighted_values",
                    "residual",
                    "gate_product",
                    "select_tokens",
                    "greedy_id",
                    "greedy_addresses",
                    "opening_bind",
                    "opening_mix",
                    "fold_draw",
                    "binomials",
                    "sparse_coins",
                    "root_response",
                    "fold_quotients",
                    "successor_witness",
                    "matrix_tiles",
                    "matrix_sum",
                    "successor_decompose",
                    "channel_fields",
                    "range_basis",
                    "range_terms",
                    "range_message",
                    "range_bind",
                    "head_absorb",
                    "head_draw",
                    "head_margins",
                    "head_weight_tiles",
                    "head_factors",
                    "head_total",
                    "margin_seed",
                    "margin_weights",
                    "margin_nibbles",
                    "margin_address_round",
                    "margin_rows",
                    "margin_row_round",
                    "margin_row_bind",
                    "margin_round_end",
                    "margin_terminal",
                    "opening_basis",
                    "relation_start",
                    "relation_digit_terms",
                    "relation_digit_round",
                    "relation_scalars",
                    "relation_key",
                    "relation_coins",
                    "relation_linear",
                    "relation_linear_terms",
                    "relation_first_message",
                    "relation_first_bind",
                    "successor_evaluation",
                    "rms_square",
                    "norm_total",
                    "norm_seal",
                    "norm_coefficients",
                    "down_start",
                    "down_factors",
                    "down_end",
                    "down_digits",
                    "gated_sum",
                    "gate_digits",
                    "gate_up_matmul",
                    "up_digits",
                    "up_start",
                    "up_end",
                    "projection_pair",
                    "silu_clear",
                    "silu_scatter",
                    "silu_table",
                    "silu_end",
                    "silu_select",
                    "silu_select_rounds",
                    "terminal_images",
                    "terminal_bind",
                    "terminal_candidates",
                    "terminal_choose",
                    "terminal_response",
                    "terminal_pack",
                    "copy_channel",
                    "recursive_response",
                    "recursive_quotients",
                    "recursive_range_table",
                    "recursive_range_weights",
                    "recursive_range_terms",
                    "recursive_range_fold",
                    "attention_factors",
                    "attention_product",
                    "value_basis",
                    "value_factors",
                    "value_product",
                    "attention_digits",
                    "attention_coefficients",
                    "exp_keys",
                    "exp_bins",
                    "exp_table_pairs",
                    "exp_sumcheck",
                    "exp_select",
                    "exp_mix",
                    "exp_interval",
                    "score_product",
                    "rotation_factors",
                    "rotation_product",
                    "query_norm",
                    "projection_factors",
                    "head_projection",
                    "norm_rows",
                    "key_division",
                    "key_square_factors",
                    "key_squares",
                    "middle_norm",
                    "input_seed",
                    "input_basis",
                    "input_pairs",
                    "input_result",
                    "input_division",
                    "input_squares",
                    "input_square_terms",
                    "input_square_fold",
                    "residual_rows",
                    "residual_projection_seed",
                    "block_gate_terms",
                    "block_gate_seed",
                    "block_gate_fold",
                    "mlp_projection_rows",
                    "mlp_projection_bind",
                    "mlp_projection_weights",
                    "join_point",
                    "causal_division_rows",
                    "causal_division",
                    "causal_pv_rows",
                    "causal_pv_sum",
                    "value_channel",
                    "value_projection_seed",
                    "exp_hist_clear",
                    "causal_exp_hist",
                    "causal_exp_bind",
                    "causal_exp_pairs",
                    "causal_qk_remainders",
                    "causal_qk_seed",
                    "causal_qk_pairs",
                    "causal_qk_end",
                    "causal_key_suffix",
                    "causal_key_pairs",
                    "point_snapshot",
                    "block_rope_pairs",
                    "block_rope_seed",
                    "qkv_remainders",
                    "qkv_seed",
                    "qkv_pairs",
                    "block_silu_hist",
                    "block_silu_bind",
                    "block_silu_pairs",
                    "address_basis",
                    "address_terms",
                    "address_challenge",
                    "address_fold",
                    "recursive_linear",
                    "recursive_coin_values",
                    "reduced_rotations",
                    "reduced_linear",
                    "response_norm",
                    "physical_rows",
                    "physical_terms",
                    "physical_message",
                    "physical_fold",
                    "terminal_commit",
                    "row_leaves",
                    "silu_digit_counts",
                    "silu_digit_reduce",
                    "silu_capture",
                    "silu_columns",
                    "lookup_onehot_weights",
                    "lookup_query_values",
                    "exp_head_terms",
                    "exp_head_rows",
                    "exp_digit_counts",
                    "attention_capture",
                    "attention_gaps",
                    "attention_columns",
                    "attention_points",
                    "final_qk_digits",
                    "post_columns",
                    "post_point",
                    "selected_projection_digits",
                    "projection_archive",
                    "mlp_rounding_archive",
                    "rounding_head_values",
                    "input_square_tail",
                    "terminal_image_sum",
                ] {
                    let f =
                        Object::take(send!(lib.id(),"newFunctionWithName:",Id=>string(name);Id))?;
                    let pipe = send!(device.id(),"newComputePipelineStateWithFunction:error:",Id=>f.id(),*mut Id=>&mut err;Id);
                    pipes.push(Object::take(pipe).map_err(|_| error(err))?);
                }
                Ok(Self {
                    max_buffer: send!(device.id(),"maxBufferLength";usize),
                    working_set: send!(device.id(),"recommendedMaxWorkingSetSize";usize),
                    device,
                    queue,
                    pipes,
                })
            }
        }
        fn admit(&self, bytes: usize) -> Result<(), String> {
            let used = unsafe { send!(self.device.id(),"currentAllocatedSize";usize) };
            if bytes > self.working_set.saturating_sub(used) {
                return Err(format!("Metal working set: {used} bytes allocated, {bytes} more requested, device recommends at most {} bytes", self.working_set));
            }
            Ok(())
        }
        fn buffer(&self, n: usize, private: bool) -> Result<Object, String> {
            let n = n.max(32);
            if n > self.max_buffer {
                return Err(format!(
                    "Metal buffer requires {n} bytes, device limit is {}",
                    self.max_buffer
                ));
            }
            self.admit(n)?;
            unsafe {
                Object::take(
                    send!(self.device.id(),"newBufferWithLength:options:",usize=>n,usize=>if private {32} else {0};Id),
                )
            }
        }
        unsafe fn contents<T>(buf: &Object) -> *mut T {
            send!(buf.id(),"contents";*mut T)
        }

        unsafe fn dispatch<P: Copy>(
            &self,
            encoder: Id,
            pipe: usize,
            buffers: &[(&Object, usize)],
            count: P,
            groups: usize,
        ) {
            send!(encoder,"setComputePipelineState:",Id=>self.pipes[pipe].id();());
            for (i, (b, offset)) in buffers.iter().enumerate() {
                send!(encoder,"setBuffer:offset:atIndex:",Id=>b.id(),usize=>*offset,usize=>i;());
            }
            send!(encoder,"setBytes:length:atIndex:",*const P=>&count,usize=>std::mem::size_of::<P>(),usize=>buffers.len();());
            send!(encoder,"dispatchThreadgroups:threadsPerThreadgroup:",Size=>Size(groups,1,1),Size=>Size(128,1,1);());
            send!(encoder,"memoryBarrierWithScope:",usize=>1;());
        }
        // Buffers passed here are already resident. The caller owns submission.
        unsafe fn record_product(
            &self,
            encoder: Id,
            a: &Object,
            b: &Object,
            chain: &Object,
            messages: &Object,
            parts: &Object,
            mut n: u32,
        ) {
            let coords = n.ilog2() as usize * 32;
            let mut offset = 0;
            while n > 1024 {
                let h = n / 2;
                let groups = h.div_ceil(512);
                self.dispatch(
                    encoder,
                    0,
                    &[(a, 0), (b, 0), (parts, 0)],
                    h,
                    groups as usize,
                );
                self.dispatch(
                    encoder,
                    1,
                    &[
                        (parts, 0),
                        (messages, offset),
                        (chain, 0),
                        (messages, coords + offset / 2),
                    ],
                    groups,
                    1,
                );
                self.dispatch(
                    encoder,
                    2,
                    &[(a, 0), (b, 0), (chain, 0)],
                    h,
                    h.div_ceil(128) as usize,
                );
                n = h;
                offset += 32;
            }
            self.dispatch(
                encoder,
                3,
                &[
                    (a, 0),
                    (b, 0),
                    (messages, offset),
                    (chain, 0),
                    (messages, coords + offset / 2),
                ],
                n,
                1,
            );
        }
        /// Reduce a public dot-product claim. The caller binds the statement and
        /// commitments into seed and must authenticate the two final evaluations.
        pub fn product(
            &self,
            left: &[u128],
            right: &[u128],
            seed: [u8; 32],
        ) -> Result<ProductProof, String> {
            let n = u32::try_from(left.len()).map_err(|_| "domain exceeds u32")?;
            if !n.is_power_of_two()
                || right.len() != left.len()
                || left.iter().chain(right).any(|&v| v >= super::MODULUS)
            {
                return Err("invalid field vector or domain".into());
            }
            self.run_product(
                n,
                seed,
                self.upload(left)?,
                self.upload(right)?,
                |_, _, _| {},
            )
        }
        fn upload<T: Copy>(&self, values: &[T]) -> Result<Object, String> {
            let buffer = self.buffer(std::mem::size_of_val(values), false)?;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    values.as_ptr(),
                    Self::contents(&buffer),
                    values.len(),
                )
            }
            Ok(buffer)
        }
        /// Reduce the raw matrix product evaluated at (token_point, output_point).
        /// Rows are contiguous; columns form the shared, power-of-two inner axis.
        pub fn projection(
            &self,
            width: u32,
            inputs: &[i32],
            weights: &[i16],
            token_point: &[u128],
            output_point: &[u128],
            context: [u8; 32],
            claim: u128,
        ) -> Result<ProductProof, String> {
            if !width.is_power_of_two() {
                return Err("invalid projection width".into());
            }
            let prepare = |point: &[u128], len: usize| -> Result<_, String> {
                let rows = 1u32
                    .checked_shl(point.len().try_into().map_err(|_| "point too long")?)
                    .ok_or("invalid row count")?;
                if len != rows as usize * width as usize
                    || point.iter().any(|&x| x >= super::MODULUS)
                {
                    return Err("invalid projection rows or point".into());
                }
                Ok((
                    rows,
                    self.upload(point)?,
                    self.buffer(rows as usize * 16, true)?,
                ))
            };
            let (tokens, p, ep) = prepare(token_point, inputs.len())?;
            let (outputs, q, eq) = prepare(output_point, weights.len())?;
            let x = self.upload(inputs)?;
            let w = self.upload(weights)?;
            let a = self.buffer(width as usize * 16, false)?;
            let b = self.buffer(width as usize * 16, false)?;
            let max_tiles = tokens.max(outputs).div_ceil(32) as usize;
            let tiles = max_tiles * width as usize;
            if tiles > u32::MAX as usize {
                return Err("projection exceeds Metal grid".into());
            }
            let scratch = self.buffer(if max_tiles > 1 { tiles * 16 } else { 0 }, true)?;
            let record = |encoder, a: &Object, b: &Object| unsafe {
                for (pipe, rows, point, eq, mat, out) in
                    [(5, tokens, &p, &ep, &x, a), (6, outputs, &q, &eq, &w, b)]
                {
                    self.dispatch(
                        encoder,
                        4,
                        &[(point, 0), (eq, 0)],
                        rows,
                        rows.div_ceil(128) as usize,
                    );
                    self.dispatch(
                        encoder,
                        pipe,
                        &[
                            (mat, 0),
                            (eq, 0),
                            (if rows <= 32 { out } else { &scratch }, 0),
                        ],
                        [rows, width],
                        (rows.div_ceil(32) as usize * width as usize).div_ceil(128),
                    );
                    if rows > 32 {
                        self.dispatch(
                            encoder,
                            7,
                            &[(&scratch, 0), (out, 0)],
                            [rows.div_ceil(32), width],
                            width.div_ceil(128) as usize,
                        );
                    }
                }
            };
            if claim >= super::MODULUS {
                return Err("noncanonical projection claim".into());
            }
            self.run_product(
                width,
                super::projection_seed(context, width, token_point, output_point, claim),
                a,
                b,
                record,
            )
        }
        fn enqueue(&self, record: impl FnOnce(Id) -> Result<(), String>) -> Result<Object, String> {
            let _pool = Pool::new();
            unsafe {
                let cmd = Object::take(objc_retain(send!(self.queue.id(),"commandBuffer";Id)))?;
                let encoder = send!(cmd.id(),"computeCommandEncoder";Id);
                if encoder.is_null() {
                    return Err("cannot create compute encoder".into());
                }
                let encoded = record(encoder);
                send!(encoder,"endEncoding";());
                encoded?;
                send!(cmd.id(),"commit";());
                Ok(cmd)
            }
        }
        fn finish(cmd: &Object) -> Result<f64, String> {
            let _pool = Pool::new();
            unsafe {
                send!(cmd.id(),"waitUntilCompleted";());
                if send!(cmd.id(),"status";usize) != 4 {
                    return Err(error(send!(cmd.id(),"error";Id)));
                }
                Ok(send!(cmd.id(),"GPUEndTime";f64) - send!(cmd.id(),"GPUStartTime";f64))
            }
        }
        fn submit(&self, record: impl FnOnce(Id) -> Result<(), String>) -> Result<f64, String> {
            Self::finish(&self.enqueue(record)?)
        }
        fn run_product(
            &self,
            n: u32,
            seed: [u8; 32],
            a: Object,
            b: Object,
            prepare: impl FnOnce(Id, &Object, &Object),
        ) -> Result<ProductProof, String> {
            let _pool = Pool::new();
            unsafe {
                let chain = self.buffer(32, false)?;
                std::ptr::copy_nonoverlapping(seed.as_ptr(), Self::contents(&chain), 32);
                let rounds = n.ilog2() as usize;
                let messages = self.buffer(rounds.max(1) * 48, false)?;
                let parts = self.buffer((n as usize).div_ceil(1024) * 32, true)?;
                let gpu_seconds = self.submit(|encoder| {
                    prepare(encoder, &a, &b);
                    self.record_product(encoder, &a, &b, &chain, &messages, &parts, n);
                    Ok(())
                })?;
                Ok(ProductProof {
                    rounds: std::slice::from_raw_parts(Self::contents(&messages), rounds).to_vec(),
                    digest: Self::contents::<[u8; 32]>(&chain).read(),
                    evaluations: [
                        Self::contents::<u128>(&a).read(),
                        Self::contents::<u128>(&b).read(),
                    ],
                    gpu_seconds,
                })
            }
        }
    }
    pub struct RootKey<'m> {
        metal: &'m Metal,
        key: Object,
        layout: [u32; 6],
        descriptor: [u8; 320],
        header: Object,
        binomials: Object,
        scratch: [Object; 2],
        spans: Object,
        witness_size: u32,
        span_groups: u32,
        span_count: u32,
        vars: usize,
    }
    pub struct Committed<'k, 'm> {
        key: &'k RootKey<'m>,
        addresses: Object,
        margin_point: Option<Object>,
        images: Object,
        root: Object,
        pub gpu_seconds: Option<f64>,
    }
    pub struct PreparedOpening {
        _channel: Object,
        weights: Object,
        polys: usize,
        pub mix_nonce: u32,
        pub fold_work: u32,
        fold_nonce: u32,
        coins: Object,
        coin_count: usize,
        response: Object,
        response_len: usize,
        quotients: Object,
        quotient_len: usize,
        pub values: Vec<u128>,
        eval_root: Object,
        successor: Object,
        successor_len: usize,
        successor_root: Object,
        recursive_witness: Object,
        recursive_len: usize,
        recursive_root: Object,
        recursive_range: Vec<u8>,
        recursive_relation: Vec<u8>,
        trace_range: Vec<u8>,
        suffix: Vec<u8>,
        third_range: Vec<u8>,
        third_relation: Vec<u8>,
        trace_relation: Vec<u8>,
        trace_payload: Object,
        next_payload: Object,
        next_root: Object,
        next_witness: Object,
        next_len: usize,
        next_nonces: [u32; 2],
        trace_witness: Object,
        trace_len: usize,
        trace_root: Object,
        trace_nonces: [u32; 2],
        trace_digit_count: usize,
        recursive_joint: Object,
        recursive_response: Object,
        recursive_response_len: usize,
        recursive_coins: Object,
        recursive_blocks: usize,
        pub recursive_nonces: [u32; 2],
        successor_evaluation: Object,
        range_messages: Object,
        range_nonces: Object,
        range_end: Object,
        relation_points: Object,
        relation_messages: Object,
        relation_work: Object,
        relation_end: Object,
        pub relation_nonces: [u32; 3],
        rounds: usize,
        pub payload: [u8; 256],
        pub gpu_seconds: f64,
    }
    impl RootKey<'_> {
        // Called with the authenticated transcript after the final recursive reduction.
        fn terminal(
            &self,
            w: &Object,
            point: &Object,
            value: &Object,
            prior: &Object,
        ) -> Result<(Vec<u8>, Vec<u8>, f64), String> {
            let m = self.metal;
            let eq = m.buffer(256 * 16, true)?;
            let images = m.buffer(1920 * 16, false)?;
            let parts = m.buffer(16 * 1920 * 16, true)?;
            let digests = m.buffer(64, false)?;
            let bound = m.buffer(208, true)?;
            let ch = m.buffer(208, true)?;
            let status = m.buffer(16, false)?;
            let bits = m.buffer(670 * 8, true)?;
            let pool = m.buffer(327 * 64, true)?;
            let valid = m.buffer(327 * 4, true)?;
            let coins = m.buffer(6 * 64, true)?;
            let z = m.buffer(16384 * 4, true)?;
            let stats = m.buffer(128 * 16, true)?;
            let packed = m.buffer(24576, false)?;
            let choose = m.upload(&super::terminal_binomials())?;
            let trig = m.upload(super::TERMINAL_COS)?;
            let mut seconds = m.submit(|e| unsafe {
                m.dispatch(e, 59, &[(point, 0), (&eq, 0)], [256u32, 6, 0, 1], 2);
                m.dispatch(
                    e,
                    92,
                    &[(w, 0), (&self.key, 0), (&eq, 0), (&parts, 0)],
                    93696u32,
                    16 * 15,
                );
                m.dispatch(e, 208, &[(&parts, 0), (&images, 0)], 16u32, 15);
                m.dispatch(
                    e,
                    93,
                    &[
                        (&images, 0),
                        (prior, 0),
                        (&bound, 0),
                        (point, 0),
                        (value, 0),
                        (&digests, 0),
                    ],
                    0u32,
                    1,
                );
                Ok(())
            })?;
            for nonce in 0..super::FOLD_ATTEMPTS {
                seconds += m.submit(|e| unsafe {
                    m.dispatch(e, 98, &[(&bound, 0), (&ch, 0)], 0u32, 1);
                    m.dispatch(
                        e,
                        30,
                        &[(&ch, 0), (&status, 0), (&bits, 0)],
                        [3u32, 670, nonce, 0],
                        1,
                    );
                    m.dispatch(
                        e,
                        94,
                        &[
                            (&bits, 0),
                            (&choose, 0),
                            (&trig, 0),
                            (&pool, 0),
                            (&valid, 0),
                        ],
                        [327u32, 11],
                        3,
                    );
                    m.dispatch(
                        e,
                        95,
                        &[(&valid, 0), (&pool, 0), (&coins, 0), (&status, 0)],
                        [327u32, 6],
                        1,
                    );
                    m.dispatch(
                        e,
                        96,
                        &[(w, 0), (&coins, 0), (&z, 0), (&stats, 0)],
                        93696u32,
                        128,
                    );
                    m.dispatch(
                        e,
                        97,
                        &[(&z, 0), (&stats, 0), (&packed, 0), (&status, 0)],
                        0u32,
                        1,
                    );
                    Ok(())
                })?;
                unsafe {
                    let status = Metal::contents::<[u32; 4]>(&status).read();
                    if status[1] == u32::MAX || status[2] != 0 {
                        continue;
                    }
                    let data =
                        std::slice::from_raw_parts(Metal::contents::<u8>(&images), 1920 * 16);
                    let dig = Metal::contents::<[u8; 64]>(&digests).read();
                    let mut commitment = Vec::new();
                    let mut proof = Vec::new();
                    for block in data.chunks_exact(320 * 16).take(5) {
                        proof.extend(&block[..64 * 16]);
                        commitment.extend(&block[64 * 16..]);
                    }
                    commitment.extend(&dig[32..]);
                    proof.extend(&dig[..32]);
                    varint(&mut proof, nonce);
                    varint(&mut proof, status[1]);
                    proof.extend(status[3].to_le_bytes());
                    proof.extend(std::slice::from_raw_parts(
                        Metal::contents::<u8>(&packed),
                        status[3] as usize,
                    ));
                    return Ok((commitment, proof, seconds));
                }
            }
            Err("terminal response exhausted the Akita retry bound".into())
        }
    }
    impl Metal {
        pub fn prepare_akita_root(
            &self,
            vars: usize,
            polys: usize,
            seed: [u8; 32],
        ) -> Result<RootKey<'_>, String> {
            let layout: [u32; 6] = match (vars, polys) {
                (13, 2) => [2, 8, 4, 1, 2, 512],
                (16, 47) => [47, 2, 2, 3, 256, 128],
                _ => return Err("no supported Akita root schedule".into()),
            };
            let [p, b, s, r, c, d] = layout;
            let len = (p * b * d * 43)
                .max(p * b / s * r * d * 43)
                .max(r * c * d)
                .max(if vars == 13 { 8 } else { 5 } * 1024 * 64)
                .max(s * 128 * 128);
            let prefix = super::setup_prefix(seed);
            let header = self.upload(&prefix)?;
            let key = self.buffer(len as usize * 16, true)?;
            let terms = if d == 512 { 19 } else { 31 };
            let binomials = self.buffer((d * (terms + 1) * 16) as usize, true)?;
            self.submit(|e| unsafe {
                self.dispatch(e, 31, &[(&binomials, 0)], [d, terms], 1);
                self.dispatch(
                    e,
                    8,
                    &[(&header, 0), (&key, 0)],
                    [prefix.len() as u32, len],
                    len.div_ceil(4096 * 128) as usize,
                );
                Ok(())
            })?;
            let images = p * b * r * d;
            let commit_tiles = (images / 128 * 43 / s).div_ceil(16) * s;
            let eval_tiles = (p * b * d / 128 * 43).div_ceil(16);
            let scratch = [
                self.buffer(images as usize * 43, true)?,
                self.buffer(commit_tiles.max(eval_tiles) as usize * 128 * 32, true)?,
            ];
            let (descriptor, profile) = super::profile(vars, seed);
            let (spans, witness_size, span_groups) = super::witness_spans(layout);
            Ok(RootKey {
                witness_size,
                span_groups,
                span_count: spans.len() as u32,
                spans: self.upload(&spans)?,
                binomials,
                descriptor,
                header: self.upload(profile)?,
                metal: self,
                key,
                vars,
                layout,
                scratch,
            })
        }
    }
    impl<'m> RootKey<'m> {
        // Dispatches share one command encoder. Intermediate coefficients remain on device.
        fn compression(
            &self,
            e: Id,
            input: &Object,
            n: u32,
            slices: u32,
            root: &Object,
        ) -> Result<(), String> {
            let m = self.metal;
            let rings = n / 128 * 43 / slices;
            let tiles = rings.div_ceil(16);
            let [digits, parts] = &self.scratch;
            let outer_offset = (16 + slices * 128 + 48) as usize * 16;
            let mid_offset = outer_offset + slices as usize * 128 * 16;
            unsafe {
                m.dispatch(
                    e,
                    10,
                    &[(input, 0), (&digits, 0)],
                    n,
                    n.div_ceil(128) as usize,
                );
                m.dispatch(
                    e,
                    11,
                    &[(&digits, 0), (&self.key, 0), (&parts, 0)],
                    [rings, tiles],
                    (slices * tiles) as usize,
                );
                m.dispatch(
                    e,
                    12,
                    &[(&parts, 0), (root, outer_offset), (root, 256)],
                    [tiles, slices],
                    slices as usize,
                );
                for (src, dst, len, degree) in [
                    (outer_offset, mid_offset, slices * 128, 32),
                    (mid_offset, 0, 32, 16),
                ] {
                    m.dispatch(
                        e,
                        13,
                        &[
                            (root, src),
                            (&self.key, 0),
                            (root, dst),
                            (
                                root,
                                256 + 16
                                    * ((slices * 128 + if degree == 16 { 32 } else { 0 }) as usize),
                            ),
                        ],
                        [len, degree],
                        degree as usize,
                    );
                }
            }
            Ok(())
        }
        fn committed(&self, addresses: Object) -> Result<Committed<'_, 'm>, String> {
            let [p, b, _, r, _, d] = self.layout;
            Ok(Committed {
                key: self,
                addresses,
                margin_point: None,
                images: self.metal.buffer((p * b * r * d * 16) as usize, true)?,
                root: self
                    .metal
                    .buffer(16 * (96 + 2 * self.layout[2] as usize * 128), false)?,
                gpu_seconds: None,
            })
        }
        fn record_commit(&self, e: Id, group: &Committed<'_, '_>) -> Result<(), String> {
            let [p, b, s, r, _, d] = self.layout;
            let n = p * b * r * d;
            let (addresses, images, root) = (&group.addresses, &group.images, &group.root);
            unsafe {
                self.metal.dispatch(
                    e,
                    9,
                    &[(addresses, 0), (&self.key, 0), (&images, 0)],
                    self.layout,
                    n.div_ceil(128) as usize,
                );
            }
            self.compression(e, &images, n, s, root)
        }
        pub fn commit_resident(&self, input: &[u8]) -> Result<Committed<'_, '_>, String> {
            let [p, b, _, _, c, d] = self.layout;
            if input.len() != (p * b * c * d / 16) as usize || input.iter().any(|&v| v > 16) {
                return Err("invalid one-hot addresses".into());
            }
            let m = self.metal;
            let mut group = self.committed(m.upload(input)?)?;
            group.gpu_seconds = Some(m.submit(|e| self.record_commit(e, &group))?);
            Ok(group)
        }
        pub fn commit(&self, input: &[u8]) -> Result<[u8; 256], String> {
            Ok(self.commit_resident(input)?.payload())
        }
    }
    fn varint(bytes: &mut Vec<u8>, mut n: u32) {
        while n >= 128 {
            bytes.push(n as u8 | 128);
            n >>= 7;
        }
        bytes.push(n as u8);
    }
    impl PreparedOpening {
        pub fn compression_quotients(&self) -> &[u128] {
            unsafe {
                std::slice::from_raw_parts(Metal::contents::<u128>(&self.eval_root).add(16), 176)
            }
        }
        /// Coefficients in ascending order for the digit constraints in relation round zero.
        pub fn relation_digit_round(&self) -> [u128; 4] {
            unsafe {
                Metal::contents::<u128>(&self.range_end)
                    .add(2)
                    .cast::<[u128; 4]>()
                    .read()
            }
        }
        pub fn relation_round(&self) -> [u128; 4] {
            let digit = self.relation_digit_round();
            let linear = unsafe {
                Metal::contents::<u128>(&self.range_end)
                    .add(6)
                    .cast::<[u128; 4]>()
                    .read()
            };
            std::array::from_fn(|i| super::add(digit[i], linear[i]))
        }
        pub fn relation_claim(&self) -> u128 {
            unsafe { Metal::contents::<u128>(&self.range_end).add(1).read() }
        }
        pub fn relation_challenges(&self) -> &[u128] {
            unsafe {
                std::slice::from_raw_parts(Metal::contents(&self.relation_points), self.rounds + 5)
            }
        }
        pub fn root_prefix(&self) -> Vec<u8> {
            let mut out = self.payload.to_vec();
            varint(&mut out, self.mix_nonce);
            varint(&mut out, self.fold_nonce);
            if self.polys == 47 {
                varint(&mut out, self.fold_work);
            }
            out.extend(self.successor_commitment());
            for n in self.relation_nonces {
                varint(&mut out, n);
            }
            unsafe {
                let messages = Metal::contents::<[u8; 64]>(&self.range_messages);
                let nonces = Metal::contents::<u32>(&self.range_nonces);
                for i in 0..self.rounds {
                    out.extend(messages.add(i).read());
                    varint(&mut out, nonces.add(i).read());
                }
                out.extend(Metal::contents::<[u8; 16]>(&self.range_end).read());
                for i in self.rounds..self.rounds + 2 {
                    varint(&mut out, nonces.add(i).read());
                }
            }
            out
        }
        pub fn root_relation_prefix(&self) -> Vec<u8> {
            let mut bytes = self.root_prefix();
            unsafe {
                for j in 0..self.rounds {
                    bytes.extend(
                        Metal::contents::<[u8; 64]>(&self.relation_messages)
                            .add(j)
                            .read()[..48]
                            .iter(),
                    );
                    varint(
                        &mut bytes,
                        Metal::contents::<u32>(&self.relation_work).add(j).read(),
                    );
                }
                bytes.extend(Metal::contents::<[u8; 16]>(&self.relation_end).read());
            }
            bytes
        }
        pub fn recursive_witness(&self) -> &[i8] {
            unsafe {
                std::slice::from_raw_parts(
                    Metal::contents(&self.recursive_witness),
                    self.recursive_len,
                )
            }
        }
        pub fn recursive_commitment(&self) -> [u8; 256] {
            unsafe { Metal::contents::<[u8; 256]>(&self.recursive_root).read() }
        }
        pub fn recursive_response_digits(&self) -> &[i8] {
            unsafe {
                std::slice::from_raw_parts(
                    Metal::contents(&self.recursive_response),
                    self.recursive_response_len,
                )
            }
        }
        pub fn recursive_challenges(&self) -> &[[i8; 64]] {
            unsafe {
                std::slice::from_raw_parts(
                    Metal::contents(&self.recursive_coins),
                    self.recursive_blocks,
                )
            }
        }
        /// Wire prefix through the first recursive signed-witness commitment.
        pub fn recursive_fold_prefix(&self) -> Vec<u8> {
            let mut out = self.root_relation_prefix();
            out.extend(self.successor_evaluation_commitment());
            for nonce in self.recursive_nonces {
                varint(&mut out, nonce);
            }
            out.extend(self.recursive_commitment());
            out
        }
        pub fn recursive_relation_claim(&self) -> u128 {
            unsafe { Metal::contents::<u128>(&self.recursive_joint).read() }
        }
        pub fn recursive_range_prefix(&self) -> Vec<u8> {
            let mut wire = self.recursive_fold_prefix();
            wire.extend(&self.recursive_range);
            wire
        }
        pub fn recursive_relation_prefix(&self) -> Vec<u8> {
            let mut wire = self.recursive_range_prefix();
            wire.extend(&self.recursive_relation);
            wire
        }
        /// Compressed D payload of the second recursion (evaluation-trace opening).
        pub fn trace_payload(&self) -> [u8; 256] {
            unsafe { Metal::contents::<[u8; 256]>(&self.trace_payload).read() }
        }
        pub fn next_evaluation_commitment(&self) -> [u8; 256] {
            unsafe { Metal::contents::<[u8; 256]>(&self.next_payload).read() }
        }
        pub fn third_fold_prefix(&self) -> Vec<u8> {
            let mut wire = self.trace_relation_prefix();
            wire.extend(self.next_evaluation_commitment());
            for nonce in self.next_nonces {
                varint(&mut wire, nonce);
            }
            unsafe {
                wire.extend_from_slice(std::slice::from_raw_parts(
                    Metal::contents(&self.next_root),
                    128 * 16,
                ));
            }
            wire
        }
        pub fn proof(&self) -> Vec<u8> {
            let mut wire = self.third_relation_prefix();
            wire.extend(&self.suffix);
            wire
        }
        pub fn third_range_prefix(&self) -> Vec<u8> {
            let mut out = self.third_fold_prefix();
            out.extend(&self.third_range);
            out
        }
        pub fn third_relation_prefix(&self) -> Vec<u8> {
            let mut wire = self.third_range_prefix();
            wire.extend(&self.third_relation);
            wire
        }
        pub fn third_witness(&self) -> &[i8] {
            unsafe {
                std::slice::from_raw_parts(Metal::contents(&self.next_witness), self.next_len)
            }
        }
        pub fn trace_fold_prefix(&self) -> Vec<u8> {
            let mut wire = self.recursive_relation_prefix();
            wire.extend(self.trace_payload());
            for nonce in self.trace_nonces {
                varint(&mut wire, nonce);
            }
            wire.extend(self.trace_commitment());
            wire
        }
        pub fn trace_range_prefix(&self) -> Vec<u8> {
            let mut wire = self.trace_fold_prefix();
            wire.extend(&self.trace_range);
            wire
        }
        pub fn trace_relation_prefix(&self) -> Vec<u8> {
            let mut wire = self.trace_range_prefix();
            wire.extend(&self.trace_relation);
            wire
        }
        pub fn trace_commitment(&self) -> [u8; 256] {
            unsafe { Metal::contents::<[u8; 256]>(&self.trace_root).read() }
        }
        pub fn trace_witness(&self) -> &[i8] {
            unsafe {
                std::slice::from_raw_parts(Metal::contents(&self.trace_witness), self.trace_len)
            }
        }
        pub fn trace_response_digits(&self) -> &[i8] {
            &self.trace_witness()[..self.trace_digit_count]
        }
        pub fn successor_evaluation_commitment(&self) -> [u8; 256] {
            unsafe { Metal::contents::<[u8; 256]>(&self.successor_evaluation).read() }
        }
        pub fn successor_commitment(&self) -> [u8; 256] {
            unsafe { Metal::contents::<[u8; 256]>(&self.successor_root).read() }
        }
        pub fn successor_digits(&self) -> &[i8] {
            unsafe {
                std::slice::from_raw_parts(Metal::contents(&self.successor), self.successor_len)
            }
        }
        pub fn response_digits(&self) -> &[i8] {
            unsafe {
                std::slice::from_raw_parts(Metal::contents(&self.response), self.response_len)
            }
        }
        pub fn fold_quotients(&self) -> &[u128] {
            unsafe {
                std::slice::from_raw_parts(Metal::contents(&self.quotients), self.quotient_len)
            }
        }
        pub fn sparse_challenges(&self) -> &[i16] {
            unsafe { std::slice::from_raw_parts(Metal::contents(&self.coins), self.coin_count) }
        }
        pub fn mixing_weights(&self) -> &[u128] {
            unsafe { std::slice::from_raw_parts(Metal::contents(&self.weights), self.polys) }
        }
    }
    impl Committed<'_, '_> {
        pub fn compression_quotients(&self) -> &[u128] {
            unsafe {
                std::slice::from_raw_parts(
                    Metal::contents::<u128>(&self.root).add(16),
                    self.key.layout[2] as usize * 128 + 48,
                )
            }
        }
        pub fn payload(&self) -> [u8; 256] {
            unsafe { Metal::contents::<[u8; 256]>(&self.root).read() }
        }
        pub fn prepare_opening(
            &self,
            point: &[u128],
            session: &[u8],
        ) -> Result<PreparedOpening, String> {
            let key = self.key;
            let m = key.metal;
            if point.len() != key.vars || point.iter().any(|&v| v >= super::MODULUS) {
                return Err("invalid opening point".into());
            }
            self.open_at(&m.upload(point)?, session, 0, &|_| Ok(()))
        }
        pub fn prepare_margin_opening(&self, session: &[u8]) -> Result<PreparedOpening, String> {
            self.open_at(
                self.margin_point
                    .as_ref()
                    .ok_or("missing greedy sumcheck point")?,
                session,
                0,
                &|_| Ok(()),
            )
        }
        fn open_at(
            &self,
            evaluation_point: &Object,
            session: &[u8],
            mut fold_nonce: u32,
            record_query: &dyn Fn(Id) -> Result<(), String>,
        ) -> Result<PreparedOpening, String> {
            let key = self.key;
            let m = key.metal;
            let [p, b, _, _, c, d] = key.layout;
            let instance = super::public_instance(&key.descriptor, session);
            let words = u32::try_from(instance.len() / 8).map_err(|_| "session too long")?;
            let instance = m.upload(&instance)?;
            let channel = m.buffer(208, true)?;
            let weights = m.buffer(p as usize * 16, false)?;
            let nonce = m.buffer(20, false)?;
            let rounds = key.witness_size.next_power_of_two().ilog2();
            let range_messages = m.buffer(rounds as usize * 64, false)?;
            let range_nonces = m.buffer((rounds + 2) as usize * 4, false)?;
            let range_points = m.buffer((rounds + 2) as usize * 16, true)?;
            let range_end = m.buffer(160, false)?;
            let scalars = m.buffer(572 * 16, true)?;
            let matrix = m.buffer(10498 * 16, true)?;
            let folded_coins = m.buffer((p * b) as usize * 16, true)?;
            let linear = m.buffer(key.witness_size.next_multiple_of(128) as usize * 16, true)?;
            let domain = 1usize << rounds;
            // The base-64 range tree folds eight lanes on a domain twice the root size.
            let row_bytes = if d == 512 { domain * 128 } else { domain * 32 };
            let relation_rows = [m.buffer(row_bytes, true)?, m.buffer(row_bytes / 2, true)?];
            let relation_messages = m.buffer(rounds as usize * 64, false)?;
            let relation_work = m.buffer(rounds as usize * 4, false)?;
            let relation_point = m.buffer(rounds as usize * 16, false)?;
            let relation_end = m.buffer(64, false)?;
            let range_buffers = [m.buffer(domain * 8, true)?, m.buffer(domain * 4, true)?];
            let range_parts = m.buffer(
                domain.div_ceil(1024) * if d == 512 { 128 } else { 64 },
                true,
            )?;
            let basis_slots = (2usize << (rounds - rounds / 2)) + (2usize << (rounds / 2));
            let range_basis = m.buffer(16 * basis_slots, true)?;
            let relation_points = m.buffer((rounds + 5) as usize * 16, false)?;
            let (terms, rank_bits, work) = if d == 512 { (19, 113, 0) } else { (31, 98, 6) };
            let fold_words = (p * b * (terms + rank_bits)).div_ceil(64);
            let bits = m.buffer(fold_words as usize * 8, true)?;
            let coin_count = (p * b * terms) as usize;
            let response_len = (8 * c * d * if d == 512 { 2 } else { 3 }) as usize;
            let response = m.buffer(response_len, false)?;
            let coeff = m.buffer((b * c * d * 4) as usize, true)?;
            let quotient_len = ((key.layout[3] + 1) * d) as usize;
            let quotients = m.buffer(quotient_len * 16, false)?;
            let successor = m.buffer(key.witness_size as usize, false)?;
            let (sd, sc, sr, sb, ss, base, depth) = if d == 512 {
                (128u32, 256u32, 3u32, 30u32, 1u32, 6u32, 22u32)
            } else {
                (64, 512, 6, 92, 2, 3, 43)
            };
            let ni = sd * sr * sb;
            let outer_columns = sr * sb * depth / ss;
            let next_inner = m.buffer(ni as usize * 16, true)?;
            let next_digits = m.buffer((ni * depth) as usize, true)?;
            let commit_aux = m.buffer((2 * ss * sd + 80) as usize * 16, true)?;
            let eval_aux = m.buffer((2 * sd + 80) as usize * 16, true)?;
            let eval_rows = m.buffer((sb * 64) as usize * 16, true)?;
            let successor_root = m.buffer(256, false)?;
            let successor_evaluation = m.buffer(256, false)?;
            let parts = m.buffer(
                (ni * sc.div_ceil(16))
                    .max(2 * ss * sd * outer_columns.div_ceil(16))
                    .max(if sd == 128 {
                        18 * 8 * 64 * 64
                    } else {
                        46 * 5 * 64 * 64
                    }) as usize
                    * 16,
                true,
            )?;
            let bounds = m.upload(&[0u32])?;
            let coins = m.buffer(coin_count * 2, false)?;
            let ce = m.buffer(c as usize * 16, true)?;
            let be = m.buffer((b * d) as usize * 16, true)?;
            let n = p * b * d;
            let rows = m.buffer(n as usize * 16, true)?;
            let values = m.buffer(p as usize * 16, false)?;
            let root = m.buffer(16 * (96 + 2 * 128), false)?;
            let mat = |e, src: &Object, dst: &Object, offset: usize, shape: [u32; 5]| unsafe {
                let [degree, columns, ranks, blocks, _] = shape;
                let n = degree * ranks * blocks;
                m.dispatch(
                    e,
                    36,
                    &[(src, 0), (&key.key, 0), (&parts, 0)],
                    shape,
                    (n * columns.div_ceil(16)).div_ceil(128) as usize,
                );
                m.dispatch(
                    e,
                    37,
                    &[(&parts, 0), (dst, 16 * offset)],
                    shape,
                    n.div_ceil(128) as usize,
                );
            };
            let compress = |e, src: &Object, aux: &Object, root: &Object, mut shape: [u32; 5]| unsafe {
                let n = (shape[0] * shape[2] * shape[3]) as usize;
                let outer = n + 48;
                let mid = outer + n;
                shape[4] |= 1 << 31;
                mat(e, src, aux, 0, shape);
                m.dispatch(
                    e,
                    13,
                    &[
                        (aux, outer * 16),
                        (&key.key, 0),
                        (aux, mid * 16),
                        (aux, n * 16),
                    ],
                    [n as u32, 32],
                    32,
                );
                m.dispatch(
                    e,
                    13,
                    &[
                        (aux, mid * 16),
                        (&key.key, 0),
                        (root, 0),
                        (aux, (n + 32) * 16),
                    ],
                    [32u32, 16],
                    16,
                );
            };
            let bind_opening = |e,
                                witness: &Object,
                                point: &Object,
                                value: &Object,
                                payload: &Object,
                                bits: u32,
                                sd: u32,
                                sc: u32,
                                sb: u32,
                                live: u32,
                                radix: u32,
                                planes: u32| unsafe {
                // The next PCS instance binds the reduced public point and scalar.
                m.dispatch(e, 39, &[(&channel, 0), (point, 0)], bits, 1);
                m.dispatch(e, 39, &[(&channel, 0), (value, 0)], 1u32, 1);
                m.dispatch(
                    e,
                    59,
                    &[(point, 0), (&range_basis, 0)],
                    [sc, sd.ilog2(), 0, 1],
                    sc.div_ceil(128) as usize,
                );
                m.dispatch(
                    e,
                    70,
                    &[(witness, 0), (&range_basis, 0), (point, 0), (&eval_rows, 0)],
                    [sd, sc, live, 0],
                    (sb * 64) as usize,
                );
                m.dispatch(
                    e,
                    38,
                    &[(&eval_rows, 0), (&range_buffers[0], 0)],
                    [sb * 64, 64, radix, planes],
                    (sb * 64).div_ceil(128) as usize,
                );
                compress(
                    e,
                    &range_buffers[0],
                    &eval_aux,
                    payload,
                    [64, sb * planes, sd / 64, 1, sb * 64 * planes],
                );
                m.dispatch(e, 39, &[(&channel, 0), (payload, 0)], 16u32, 1);
            };
            // Both reductions use the same digit and linear relation; only their public weights differ.
            let record_relation = |e,
                                   witness: &Object,
                                   linear: &Object,
                                   spans: &Object,
                                   span_count: u32,
                                   live: u32,
                                   coords: &Object,
                                   basis: &Object,
                                   first: (&Object, usize),
                                   messages: &Object,
                                   nonces: &Object,
                                   point: &Object,
                                   end: &Object| unsafe {
                let domain = live.next_power_of_two();
                let rounds = domain.ilog2();
                let low = 1u32 << (rounds / 2);
                for (n, offset, bit) in [
                    (low, 0, 1),
                    (domain / 2 / low, low as usize * 16, 1 + rounds / 2),
                ] {
                    m.dispatch(
                        e,
                        59,
                        &[(coords, 0), (basis, offset)],
                        [n, bit, 0, 1],
                        n.div_ceil(128) as usize,
                    );
                }
                let groups = live.div_ceil(1024);
                let second = (first.0, first.1 + 64);
                m.dispatch(
                    e,
                    61,
                    &[
                        (witness, 0),
                        (spans, 0),
                        (basis, 0),
                        (coords, rounds as usize * 16),
                        (&range_parts, 0),
                    ],
                    [live, span_count, low, 0],
                    groups as usize,
                );
                m.dispatch(e, 42, &[(&range_parts, 0), first], groups, 1);
                m.dispatch(e, 62, &[first, (coords, 0)], 0u32, 1);
                m.dispatch(
                    e,
                    67,
                    &[(witness, 0), (linear, 0), (&range_parts, 0)],
                    live,
                    groups as usize,
                );
                m.dispatch(e, 42, &[(&range_parts, 0), second], groups, 1);
                for j in 0..rounds as usize {
                    let pairs = domain >> (j + 1);
                    let groups = pairs.div_ceil(512);
                    let msg = (messages, 64 * j);
                    let x = (point, 16 * j);
                    if j == 0 {
                        m.dispatch(e, 68, &[first, second, msg], 0u32, 1);
                    } else {
                        m.dispatch(
                            e,
                            55,
                            &[(&relation_rows[(j - 1) % 2], 0), (&range_parts, 0)],
                            pairs,
                            groups as usize,
                        );
                        m.dispatch(e, 42, &[(&range_parts, 0), msg], groups, 1);
                    }
                    m.dispatch(e, 39, &[(&channel, 0), msg], 3u32, 1);
                    m.dispatch(e, 29, &[(&channel, 0), (nonces, 4 * j), x], [1u32, 2], 1);
                    if j == 0 {
                        m.dispatch(
                            e,
                            69,
                            &[
                                (witness, 0),
                                (linear, 0),
                                (spans, 0),
                                (basis, 0),
                                (coords, 0),
                                x,
                                (&relation_rows[0], 0),
                            ],
                            [live, span_count, low, rounds],
                            pairs.div_ceil(128) as usize,
                        );
                    } else {
                        let dst = if pairs == 1 {
                            end
                        } else {
                            &relation_rows[j % 2]
                        };
                        m.dispatch(
                            e,
                            56,
                            &[(&relation_rows[(j - 1) % 2], 0), (dst, 0), x],
                            pairs,
                            pairs.div_ceil(128) as usize,
                        );
                    }
                }
                m.dispatch(e, 39, &[(&channel, 0), (end, 0)], 1u32, 1);
            };
            let first_nonce = fold_nonce;
            let attempt = |candidate| {
                m.submit(|e| unsafe {
                    if candidate == first_nonce {
                        record_query(e)?;
                    }
                    for (target, size, column) in [(&ce, c, 1), (&be, b * d, 0)] {
                        m.dispatch(
                            e,
                            59,
                            &[(evaluation_point, 0), (target, 0)],
                            [size, d.ilog2(), c.ilog2(), column],
                            size.div_ceil(128) as usize,
                        );
                    }
                    m.dispatch(
                        e,
                        14,
                        &[(&self.addresses, 0), (&ce, 0), (&rows, 0)],
                        key.layout,
                        n.div_ceil(128) as usize,
                    );
                    m.dispatch(
                        e,
                        15,
                        &[(&rows, 0), (&be, 0), (&values, 0)],
                        key.layout,
                        p as usize,
                    );
                    key.compression(e, &rows, n, 1, &root)?;
                    m.dispatch(
                        e,
                        28,
                        &[
                            (&key.header, 0),
                            (&self.root, 0),
                            (&instance, 0),
                            (evaluation_point, 0),
                            (&values, 0),
                            (&root, 0),
                            (&channel, 0),
                        ],
                        [247, words, key.vars as u32, p],
                        1,
                    );
                    m.dispatch(
                        e,
                        29,
                        &[(&channel, 0), (&nonce, 0), (&weights, 0)],
                        [p, p.ilog2() + 1],
                        1,
                    );
                    m.dispatch(
                        e,
                        30,
                        &[(&channel, 0), (&nonce, 0), (&bits, 0)],
                        [work, fold_words, candidate, 0],
                        1,
                    );
                    m.dispatch(
                        e,
                        32,
                        &[(&bits, 0), (&key.binomials, 0), (&coins, 0)],
                        [p * b, d, terms, rank_bits],
                        (p * b).div_ceil(128) as usize,
                    );
                    m.dispatch(
                        e,
                        33,
                        &[
                            (&self.addresses, 0),
                            (&coins, 0),
                            (&response, 0),
                            (&coeff, 0),
                            (&bounds, 0),
                        ],
                        key.layout,
                        (8 * c) as usize,
                    );
                    m.dispatch(
                        e,
                        34,
                        &[
                            (&coins, 0),
                            (&rows, 0),
                            (&self.images, 0),
                            (&key.key, 0),
                            (&coeff, 0),
                            (&quotients, 0),
                        ],
                        key.layout,
                        quotient_len,
                    );
                    m.dispatch(
                        e,
                        35,
                        &[
                            (&key.spans, 0),
                            (&response, 0),
                            (&rows, 0),
                            (&self.images, 0),
                            (&quotients, 0),
                            (&self.root, 0),
                            (&root, 0),
                            (&successor, 0),
                        ],
                        [key.span_count, 3, 43, 0],
                        key.span_groups as usize,
                    );
                    mat(
                        e,
                        &successor,
                        &next_inner,
                        0,
                        [sd, sc, sr, sb, key.witness_size],
                    );
                    m.dispatch(
                        e,
                        38,
                        &[(&next_inner, 0), (&next_digits, 0)],
                        [ni, sd, base, depth],
                        ni.div_ceil(128) as usize,
                    );
                    compress(
                        e,
                        &next_digits,
                        &commit_aux,
                        &successor_root,
                        [sd, outer_columns, 1, ss, ni * depth],
                    );
                    m.dispatch(e, 39, &[(&channel, 0), (&successor_root, 0)], 16u32, 1);
                    for (i, (bits, count, offset)) in
                        [(d.ilog2() + 1, 1, 0), (5, rounds, 1), (3, 4, 1 + rounds)]
                            .into_iter()
                            .enumerate()
                    {
                        m.dispatch(
                            e,
                            29,
                            &[
                                (&channel, 0),
                                (&nonce, (2 + i) * 4),
                                (&relation_points, offset as usize * 16),
                            ],
                            [count, bits],
                            1,
                        );
                    }
                    m.dispatch(
                        e,
                        40,
                        &[(&relation_points, 16), (&range_basis, 0)],
                        [rounds, 7],
                        basis_slots.div_ceil(128),
                    );
                    for j in 0..rounds as usize {
                        let pairs = domain >> (1 + j);
                        let groups = pairs.div_ceil(512);
                        let src = &range_buffers[(j + 1) % 2];
                        let dst = if pairs == 1 {
                            &range_end
                        } else {
                            &range_buffers[j % 2]
                        };
                        m.dispatch(
                            e,
                            41,
                            &[
                                (&successor, 0),
                                (src, 0),
                                (&range_basis, 0),
                                (&range_parts, 0),
                            ],
                            [pairs as u32, rounds, j as u32, key.witness_size],
                            groups,
                        );
                        m.dispatch(
                            e,
                            42,
                            &[(&range_parts, 0), (&range_messages, j * 64)],
                            groups as u32,
                            1,
                        );
                        m.dispatch(e, 39, &[(&channel, 0), (&range_messages, j * 64)], 4u32, 1);
                        m.dispatch(
                            e,
                            29,
                            &[
                                (&channel, 0),
                                (&range_nonces, j * 4),
                                (&range_points, j * 16),
                            ],
                            [1u32, 3],
                            1,
                        );
                        m.dispatch(
                            e,
                            43,
                            &[(&successor, 0), (src, 0), (dst, 0), (&range_points, j * 16)],
                            [pairs as u32, j as u32, key.witness_size, 0],
                            pairs.div_ceil(128),
                        );
                    }
                    m.dispatch(e, 39, &[(&channel, 0), (&range_end, 0)], 1u32, 1);
                    for i in rounds as usize..rounds as usize + 2 {
                        m.dispatch(
                            e,
                            29,
                            &[
                                (&channel, 0),
                                (&range_nonces, i * 4),
                                (&range_points, i * 16),
                            ],
                            [1u32, 1],
                            1,
                        );
                    }
                    m.dispatch(
                        e,
                        60,
                        &[
                            (&relation_points, 0),
                            (&range_points, (rounds as usize + 1) * 16),
                            (&self.root, 0),
                            (&root, 0),
                            (&values, 0),
                            (&weights, 0),
                            (&range_end, 0),
                            (&range_end, 16),
                        ],
                        [rounds, p, key.layout[2] + key.layout[3] + 6, 0],
                        1,
                    );
                    m.dispatch(e, 63, &[(&relation_points, 0), (&scalars, 0)], rounds, 5);
                    let [_, _, s, r, _, _] = key.layout;
                    let n128 = (p * b * d / 128 * 43)
                        .max(p * b / s * r * d / 128 * 43)
                        .max(if d == 128 { r * c } else { 0 });
                    for (degree, count, off) in [
                        (128, n128, 0),
                        (32, s * 128 * 4, 8192),
                        (16, 256, 10240),
                        (512, if d == 512 { r * c } else { 0 }, 10496),
                    ] {
                        if count > 0 {
                            m.dispatch(
                                e,
                                64,
                                &[(&key.key, 0), (&scalars, 0), (&matrix, off * 16)],
                                [degree, count],
                                count.div_ceil(128) as usize,
                            );
                        }
                    }
                    m.dispatch(
                        e,
                        65,
                        &[(&coins, 0), (&scalars, 0), (&folded_coins, 0)],
                        [p * b, terms],
                        (p * b).div_ceil(128) as usize,
                    );

                    m.dispatch(
                        e,
                        66,
                        &[
                            (&key.spans, 0),
                            (&scalars, 0),
                            (&matrix, 0),
                            (&folded_coins, 0),
                            (&weights, 0),
                            (&ce, 0),
                            (&be, 0),
                            (&linear, 0),
                        ],
                        [p, b, s, r, c, d, key.span_count],
                        key.witness_size.div_ceil(128) as usize,
                    );
                    record_relation(
                        e,
                        &successor,
                        &linear,
                        &key.spans,
                        key.span_count,
                        key.witness_size,
                        &range_points,
                        &range_basis,
                        (&range_end, 32),
                        &relation_messages,
                        &relation_work,
                        &relation_point,
                        &relation_end,
                    );
                    bind_opening(
                        e,
                        &successor,
                        &relation_point,
                        &relation_end,
                        &successor_evaluation,
                        rounds,
                        sd,
                        sc,
                        sb,
                        key.witness_size,
                        base,
                        depth,
                    );
                    Ok(())
                })
            };
            let mut gpu_seconds = 0.;
            loop {
                gpu_seconds += attempt(fold_nonce)?;
                if unsafe { Metal::contents::<u32>(&nonce).read() } == u32::MAX {
                    return Err("Akita mixing challenge sampling exhausted".into());
                }
                if unsafe {
                    Metal::contents::<u32>(&bounds).read() == 0
                        && Metal::contents::<u32>(&nonce).add(1).read() != u32::MAX
                } {
                    break;
                }
                fold_nonce += 1;
                if fold_nonce == super::FOLD_ATTEMPTS {
                    return Err("Akita fold response sampling exhausted".into());
                }
                unsafe { Metal::contents::<u32>(&bounds).write(0) };
            }
            unsafe {
                let mix_nonce = Metal::contents::<u32>(&nonce).read();
                let fold_work = Metal::contents::<u32>(&nonce).add(1).read();
                let relation_nonces = Metal::contents::<u32>(&nonce)
                    .add(2)
                    .cast::<[u32; 3]>()
                    .read();
                if relation_nonces.contains(&u32::MAX) {
                    return Err("Akita relation challenge sampling exhausted".into());
                }
                if std::slice::from_raw_parts(
                    Metal::contents::<u32>(&range_nonces),
                    (rounds + 2) as usize,
                )
                .contains(&u32::MAX)
                {
                    return Err("Akita range challenge sampling exhausted".into());
                }
                if std::slice::from_raw_parts(
                    Metal::contents::<u32>(&relation_work),
                    rounds as usize,
                )
                .contains(&u32::MAX)
                {
                    return Err("Akita relation round sampling exhausted".into());
                }
                let (chunks, depth2) = if sd == 64 {
                    ([0u32, 3, 6, 9, 44, 47, 50, 53, 92], 4)
                } else {
                    ([0u32, 3, 6, 9, 12, 15, 18, 21, 30], 2)
                };
                let response_count = 8 * sc * sd;
                let choose = m.upload(&super::terminal_binomials())?;
                let fold = |witness: &Object,
                            live,
                            sd: u32,
                            sc: u32,
                            depth2: u32,
                            radix: u32,
                            cap: u32,
                            chunks: &[u32]|
                 -> Result<_, String> {
                    let sb = *chunks.last().unwrap();
                    let count = (chunks.len() as u32 - 1) * sc * sd;
                    let recursive_response = m.buffer((count * depth2) as usize, false)?;
                    let recursive_coins = m.buffer(sb as usize * 64, false)?;
                    let raw = m.buffer(count as usize * 4 + 16, true)?;
                    let ends = m.upload(chunks)?;

                    let snapshot = m.buffer(208, true)?;
                    let candidates = if cap == 0 {
                        sb
                    } else {
                        match sb {
                            16 => 478,
                            9 => 373,
                            4 => 297,
                            _ => return Err("unsupported filtered fold shape".into()),
                        }
                    };
                    let words = if cap == 0 {
                        sb * 2
                    } else {
                        (candidates * 131).div_ceil(64)
                    };
                    let rng = m.buffer(words as usize * 8, true)?;
                    let pool = m.buffer(candidates as usize * 64, true)?;
                    let trig = m.upload(super::TERMINAL_COS)?;
                    let flags = m.buffer(candidates as usize * 4, true)?;
                    let recursive_nonces = m.upload(&[0u32; 3])?;
                    let mut seconds = 0.;
                    let mut retry = 0;
                    loop {
                        Metal::contents::<u32>(&bounds).write(0);
                        seconds += m.submit(|e| {
                            if retry == 0 {
                                m.dispatch(e, 98, &[(&channel, 0), (&snapshot, 0)], 0u32, 1);
                            } else {
                                m.dispatch(e, 98, &[(&snapshot, 0), (&channel, 0)], 0u32, 1);
                            }
                            m.dispatch(
                                e,
                                30,
                                &[(&channel, 0), (&recursive_nonces, 0), (&rng, 0)],
                                [sb.next_power_of_two().ilog2(), words, retry, 0],
                                1,
                            );
                            m.dispatch(
                                e,
                                94,
                                &[
                                    (&rng, 0),
                                    (&choose, 0),
                                    (&trig, 0),
                                    (if cap == 0 { &recursive_coins } else { &pool }, 0),
                                    (&flags, 0),
                                ],
                                [candidates, if cap == 0 { 10 } else { 11 }],
                                candidates.div_ceil(128) as usize,
                            );
                            if cap != 0 {
                                m.dispatch(
                                    e,
                                    95,
                                    &[
                                        (&flags, 0),
                                        (&pool, 0),
                                        (&recursive_coins, 0),
                                        (&recursive_nonces, 0),
                                    ],
                                    [candidates, sb],
                                    1,
                                );
                            }
                            m.dispatch(
                                e,
                                99,
                                &[
                                    (witness, 0),
                                    (&recursive_coins, 0),
                                    (&recursive_response, 0),
                                    (&raw, 0),
                                    (&bounds, 0),
                                    (&ends, 0),
                                ],
                                [sd, sc, radix | (depth2 << 8), live],
                                count.div_ceil(128) as usize,
                            );
                            if cap != 0 {
                                m.dispatch(
                                    e,
                                    180,
                                    &[(&raw, 0), (&bounds, 0), (&raw, count as usize * 4)],
                                    [count, cap],
                                    1,
                                );
                            }
                            Ok(())
                        })?;
                        if Metal::contents::<u32>(&bounds).read() == 0
                            && Metal::contents::<u32>(&recursive_nonces).add(2).read() == 0
                            && Metal::contents::<u32>(&recursive_nonces).add(1).read() != u32::MAX
                        {
                            break;
                        }
                        retry += 1;
                        if retry >= super::FOLD_ATTEMPTS {
                            return Err("recursive fold response sampling exhausted".into());
                        }
                    }
                    let nonces = [
                        retry,
                        Metal::contents::<u32>(&recursive_nonces).add(1).read(),
                    ];
                    Ok((recursive_response, recursive_coins, raw, nonces, seconds))
                };
                let (recursive_response, recursive_coins, raw, recursive_nonces, seconds) = fold(
                    &successor,
                    key.witness_size,
                    sd,
                    sc,
                    depth2,
                    base,
                    0,
                    &chunks,
                )?;
                gpu_seconds += seconds;
                let (mapping, live, groups) =
                    super::recursive_spans(sd, sr, depth, sc * sd * depth2, &chunks);
                let map = m.upload(&mapping)?;
                let recursive_witness = m.buffer(live as usize, false)?;
                let recursive_root = m.buffer(256, false)?;
                let quot = m.buffer((64 + sr * sd) as usize * 16, true)?;
                let ranks = if sd == 128 { 8 } else { 5 };
                let blocks = live.div_ceil(65536);
                let inner_n = blocks * ranks * 64;
                let columns = blocks * ranks * depth;
                let outer_ranks = if sd == 128 { 2 } else { 1 };
                let images = m.buffer(inner_n as usize * 16, true)?;
                let digits = m.buffer((inner_n * depth) as usize, true)?;
                let aux = m.buffer((2 * outer_ranks * 64 + 80) as usize * 16, true)?;
                let h = live.next_power_of_two().ilog2() as usize;
                let slots = 16 + 3 * (6 * h + 12);
                let records = m.buffer(slots * 16, false)?;
                let points = m.buffer((h + 8) * 16, true)?;
                let table = m.buffer(32 * 11 * 16, true)?;
                let tree_weights = m.buffer(8 * 16, true)?;
                let levels = &relation_rows;
                let switches = m.buffer((h + 5) * 16, true)?;
                let recursive_joint = m.buffer(16, false)?;
                let unity = m.upload(&[1u128])?;
                let basis_n: usize = (2 << (h / 2)) + (2 << (h - h / 2));
                let basis = m.buffer(basis_n * 16, true)?;
                let parts = &range_parts;
                let first_message = m.buffer(128, true)?;
                let coeff = m.buffer(live as usize * 16, true)?;
                let setup = m.buffer(
                    (sr * sc + outer_columns + sb * depth * (sd / 64) + 512 + 256 + 2 * sb)
                        as usize
                        * 16,
                    true,
                )?;
                let opening_basis =
                    m.buffer((sc + sb.next_power_of_two() * 64) as usize * 16, true)?;
                let recursive_messages = m.buffer(h * 64, false)?;
                let recursive_work = m.buffer(h * 4, false)?;
                let trace_payload = m.buffer(256, false)?;
                let recursive_end = m.buffer(64, false)?;
                let mut layout = Vec::new();
                let range = |e,
                             witness: &Object,
                             live: u32,
                             sd: u32,
                             selector_bits: usize,
                             compressed: bool,
                             radix: u32,
                             physical: Option<(&Object, u32)>,
                             layout: &mut Vec<(usize, usize)>| {
                    let domain = live.next_power_of_two() as usize;
                    let h = domain.ilog2() as usize;
                    let basis_n: usize = (2 << (h / 2)) + (2 << (h - h / 2));
                    let mut offset = 0;
                    let mut reserve = |fields: usize| {
                        let at = offset;
                        layout.push((at, fields));
                        offset += 16 * fields.max(1);
                        at
                    };
                    for (bits, count, start) in [
                        (sd.ilog2() + 1, 1, 0),
                        (5, h, 1),
                        (selector_bits.ilog2() + 1, selector_bits, 1 + h),
                    ] {
                        m.dispatch(
                            e,
                            29,
                            &[
                                (&channel, 0),
                                (&records, reserve(0)),
                                (&switches, start * 16),
                            ],
                            [count as u32, bits],
                            1,
                        );
                    }
                    let mut gamma = 0;
                    let mut last = 0;
                    if radix >= 5 {
                        m.dispatch(e, 101, &[(&table, 0)], 0u32, 1);
                    }
                    let start = match radix {
                        6 => 0,
                        5 => 1,
                        _ => 2,
                    };
                    for stage in start..3u32 {
                        let first = stage == start;
                        let arity = if stage == 0 { 2 } else { 4 };
                        let children = if radix == 5 && stage == 1 {
                            4
                        } else {
                            [2, 8, 1][stage as usize]
                        };
                        m.dispatch(
                            e,
                            40,
                            &[
                                if first { (&switches, 16) } else { (&points, 0) },
                                (&basis, 0),
                            ],
                            [h as u32, if first { 6 } else { 0 }],
                            basis_n.div_ceil(128),
                        );
                        if radix >= 5 {
                            m.dispatch(
                                e,
                                102,
                                &[(&points, gamma), (&tree_weights, 0)],
                                if stage == 2 && radix == 5 { 3 } else { stage },
                                1,
                            );
                        }
                        if let Some((z, count)) = physical.filter(|_| stage == 2) {
                            let norm = reserve(1);
                            m.dispatch(
                                e,
                                181,
                                &[
                                    (witness, 0),
                                    (z, 0),
                                    (&basis, 0),
                                    (&levels[0], 0),
                                    (&records, norm),
                                ],
                                [h as u32, live, count],
                                domain.div_ceil(128),
                            );
                            m.dispatch(e, 39, &[(&channel, 0), (&records, norm)], 1u32, 1);
                            let merge = (&points, (h + 4) * 16);
                            m.dispatch(
                                e,
                                29,
                                &[(&channel, 0), (&records, reserve(0)), merge],
                                [1u32, 1],
                                1,
                            );
                            for j in 0..h {
                                let pairs = domain >> (j + 1);
                                let groups = pairs.div_ceil(512);
                                m.dispatch(
                                    e,
                                    182,
                                    &[(&levels[j % 2], 0), (&tree_weights, 0), merge, (parts, 0)],
                                    pairs as u32,
                                    groups,
                                );
                                let msg = reserve(5);
                                m.dispatch(
                                    e,
                                    183,
                                    &[(parts, 0), (&records, msg)],
                                    groups as u32,
                                    1,
                                );
                                m.dispatch(e, 39, &[(&channel, 0), (&records, msg)], 5u32, 1);
                                let x = (&points, j * 16);
                                m.dispatch(
                                    e,
                                    29,
                                    &[(&channel, 0), (&records, reserve(0)), x],
                                    [1u32, 3],
                                    1,
                                );
                                let end = if pairs == 1 { reserve(2) } else { 0 };
                                m.dispatch(
                                    e,
                                    184,
                                    &[
                                        (&levels[j % 2], 0),
                                        (&levels[(j + 1) % 2], 0),
                                        x,
                                        (&records, end),
                                    ],
                                    pairs as u32,
                                    pairs.div_ceil(128),
                                );
                                if pairs == 1 {
                                    m.dispatch(e, 39, &[(&channel, 0), (&records, end)], 2u32, 1);
                                    last = end + 16;
                                }
                            }
                            m.dispatch(
                                e,
                                29,
                                &[
                                    (&channel, 0),
                                    (&records, reserve(0)),
                                    (&points, (h + 3) * 16),
                                ],
                                [1u32, 1],
                                1,
                            );
                            continue;
                        }
                        for j in 0..h {
                            let pairs = domain >> (1 + j);
                            let groups = pairs.div_ceil(512);
                            let src = &levels[(j + 1) % 2];
                            let cfg = [pairs as u32, live, j as u32, (children << 8) | stage];
                            if radix >= 5 {
                                m.dispatch(
                                    e,
                                    103,
                                    &[
                                        (witness, 0),
                                        (&table, 0),
                                        (src, 0),
                                        (&basis, 0),
                                        (&tree_weights, 0),
                                        (parts, 0),
                                    ],
                                    cfg,
                                    groups,
                                );
                            } else {
                                m.dispatch(
                                    e,
                                    41,
                                    &[(witness, 0), (src, 0), (&basis, 0), (parts, 0)],
                                    [pairs as u32, h as u32, j as u32, live],
                                    groups,
                                );
                            }
                            let msg = reserve(arity);
                            m.dispatch(e, 42, &[(parts, 0), (&records, msg)], groups as u32, 1);
                            m.dispatch(e, 39, &[(&channel, 0), (&records, msg)], arity as u32, 1);
                            let x = (&points, j * 16);
                            m.dispatch(
                                e,
                                29,
                                &[(&channel, 0), (&records, reserve(0)), x],
                                [1u32, if arity == 2 { 2 } else { 3 }],
                                1,
                            );
                            let dst = if pairs == 1 {
                                (&records, reserve(children as usize))
                            } else {
                                (&levels[j % 2], 0)
                            };
                            if radix >= 5 {
                                m.dispatch(
                                    e,
                                    104,
                                    &[(witness, 0), (&table, 0), (src, 0), dst, x],
                                    cfg,
                                    pairs.div_ceil(128),
                                );
                            } else {
                                m.dispatch(
                                    e,
                                    43,
                                    &[(witness, 0), (src, 0), dst, x],
                                    [pairs as u32, j as u32, live, 0],
                                    pairs.div_ceil(128),
                                );
                            }
                            if pairs == 1 {
                                m.dispatch(e, 39, &[(&channel, 0), dst], children, 1);
                                last = dst.1;
                            }
                        }
                        if stage != 2 {
                            gamma = h * 16;
                            m.dispatch(
                                e,
                                29,
                                &[(&channel, 0), (&records, reserve(0)), (&points, gamma)],
                                [1u32, if arity == 2 { 1 } else { 3 }],
                                1,
                            );
                        }
                    }
                    for i in usize::from(!compressed)..2 {
                        m.dispatch(
                            e,
                            29,
                            &[
                                (&channel, 0),
                                (&records, reserve(0)),
                                (&points, (h + i) * 16),
                            ],
                            [1u32, 1],
                            1,
                        );
                    }
                    last
                };
                gpu_seconds += m.submit(|e| {
                    m.dispatch(
                        e,
                        100,
                        &[
                            (&recursive_coins, 0),
                            (&eval_rows, 0),
                            (&next_inner, 0),
                            (&key.key, 0),
                            (&raw, 0),
                            (&quot, 0),
                        ],
                        [sd, sc, sr, sb],
                        (64 + sr * sd) as usize,
                    );
                    m.dispatch(
                        e,
                        35,
                        &[
                            (&map, 0),
                            (&recursive_response, 0),
                            (&eval_rows, 0),
                            (&next_inner, 0),
                            (&quot, 0),
                            (&commit_aux, 0),
                            (&eval_aux, 0),
                            (&recursive_witness, 0),
                        ],
                        [mapping.len() as u32, base, depth, 0],
                        groups as usize,
                    );
                    mat(
                        e,
                        &recursive_witness,
                        &images,
                        0,
                        [64, 1024, ranks, blocks, live],
                    );
                    m.dispatch(
                        e,
                        38,
                        &[(&images, 0), (&digits, 0)],
                        [inner_n, 64, base, depth],
                        inner_n.div_ceil(128) as usize,
                    );
                    compress(
                        e,
                        &digits,
                        &aux,
                        &recursive_root,
                        [64, columns, outer_ranks, 1, inner_n * depth],
                    );
                    m.dispatch(e, 39, &[(&channel, 0), (&recursive_root, 0)], 16u32, 1);
                    let last = range(
                        e,
                        &recursive_witness,
                        live,
                        sd,
                        4,
                        true,
                        base,
                        None,
                        &mut layout,
                    );
                    m.dispatch(
                        e,
                        60,
                        &[
                            (&switches, 0),
                            (&points, (h + 1) * 16),
                            (&successor_root, 0),
                            (&successor_evaluation, 0),
                            (&relation_end, 0),
                            (&unity, 0),
                            (&records, last),
                            (&recursive_joint, 0),
                        ],
                        [h as u32, 1, sr + ss + sd / 64 + 5, 0],
                        1,
                    );
                    let off = sc as usize * 16;
                    m.dispatch(
                        e,
                        59,
                        &[(&relation_point, 0), (&opening_basis, 0)],
                        [sc, sd.ilog2(), 0, 1],
                        sc.div_ceil(128) as usize,
                    );
                    // Low six coordinates of the retained ring, followed by block coordinates.
                    m.dispatch(
                        e,
                        59,
                        &[
                            (&relation_point, (sd / 64).ilog2() as usize * 16),
                            (&opening_basis, off),
                        ],
                        [sb.next_power_of_two() * 64, 6, sc.ilog2(), 0],
                        (sb.next_power_of_two() * 64).div_ceil(128) as usize,
                    );
                    m.dispatch(e, 63, &[(&switches, 0), (&scalars, 0)], h as u32, 5);
                    let mut key_at = 0;
                    for (degree, count) in [
                        (sd, sr * sc),
                        (sd, outer_columns),
                        (64, (sd / 64) * sb * depth),
                        (32, 512),
                        (16, 256),
                    ] {
                        m.dispatch(
                            e,
                            64,
                            &[(&key.key, 0), (&scalars, 0), (&setup, key_at * 16)],
                            [degree, count],
                            count.div_ceil(128) as usize,
                        );
                        key_at += count as usize;
                    }
                    m.dispatch(
                        e,
                        177,
                        &[(&recursive_coins, 0), (&scalars, 0), (&setup, key_at * 16)],
                        [sd, sb],
                        (2 * sb).div_ceil(128) as usize,
                    );
                    m.dispatch(
                        e,
                        176,
                        &[
                            (&map, 0),
                            (&scalars, 0),
                            (&setup, 0),
                            (&recursive_coins, 0),
                            (&relation_point, 0),
                            (&opening_basis, 0),
                            (&opening_basis, off),
                            (&coeff, 0),
                        ],
                        [sd, mapping.len() as u32, 0, live],
                        live.div_ceil(128) as usize,
                    );
                    record_relation(
                        e,
                        &recursive_witness,
                        &coeff,
                        &map,
                        mapping.len() as u32,
                        live,
                        &points,
                        &basis,
                        (&first_message, 0),
                        &recursive_messages,
                        &recursive_work,
                        &switches,
                        &recursive_end,
                    );
                    bind_opening(
                        e,
                        &recursive_witness,
                        &switches,
                        &recursive_end,
                        &trace_payload,
                        h as u32,
                        64,
                        1024,
                        blocks,
                        live,
                        base,
                        depth,
                    );
                    Ok(())
                })?;
                let read_range = |layout: &[(usize, usize)]| -> Result<Vec<u8>, String> {
                    let mut recursive_range = Vec::new();

                    let bytes = Metal::contents::<u8>(&records);
                    for &(at, n) in layout {
                        let wire = &mut recursive_range;
                        if n == 0 {
                            let v = bytes.add(at).cast::<u32>().read();
                            if v == u32::MAX {
                                return Err("recursive range challenge exhausted".into());
                            }
                            varint(wire, v);
                        } else {
                            wire.extend_from_slice(std::slice::from_raw_parts(
                                bytes.add(at),
                                16 * n,
                            ));
                        }
                    }
                    Ok(recursive_range)
                };
                let recursive_range = read_range(&layout)?;
                let read_relation = |rounds| -> Result<Vec<u8>, String> {
                    let mut recursive_relation = Vec::new();
                    for j in 0..rounds {
                        recursive_relation.extend_from_slice(std::slice::from_raw_parts(
                            Metal::contents::<u8>(&recursive_messages).add(64 * j),
                            48,
                        ));
                        let nonce = Metal::contents::<u32>(&recursive_work).add(j).read();
                        if nonce == u32::MAX {
                            return Err("recursive relation challenge exhausted".into());
                        }
                        varint(&mut recursive_relation, nonce);
                    }
                    recursive_relation.extend_from_slice(std::slice::from_raw_parts(
                        Metal::contents::<u8>(&recursive_end),
                        16,
                    ));
                    Ok(recursive_relation)
                };
                let recursive_relation = read_relation(h)?;
                let fold_depth = if sd == 128 { 3 } else { 4 };
                let (trace_digits, trace_coins, _, trace_nonces, seconds) = fold(
                    &recursive_witness,
                    live,
                    64,
                    1024,
                    fold_depth,
                    base,
                    0,
                    &[0, blocks],
                )?;
                gpu_seconds += seconds;
                // The reduced evaluation relation needs Z/E/T and the two compressed
                // image bit-decompositions. Quotient witnesses stop at the preceding level.
                let (layout, dst, count) =
                    super::trace_spans(1024, blocks, ranks, outer_ranks, depth, fold_depth);
                let map = m.upload(&layout)?;
                let trace_witness = m.buffer(dst as usize, false)?;
                let trace_root = m.buffer(256, false)?;
                let next_payload = m.buffer(256, false)?;
                let (rank, radix, planes) = if sd == 128 { (5, 6, 22) } else { (4, 5, 26) };
                let blocks = dst.div_ceil(65536);
                let inner = blocks * rank * 64;
                let reduced = |e,
                               witness: &Object,
                               map: &Object,
                               coins: &Object,
                               dst: u32,
                               source_blocks: u32,
                               cols: u32,
                               outer_ranks: u32,
                               ranks: u32,
                               depth: u32,
                               fold: u32,
                               base: u32,
                               selector: u32,
                               physical: Option<(&Object, u32)>,
                               log: &mut Vec<(usize, usize)>| {
                    let blocks64 = source_blocks.next_power_of_two() * 64;
                    let eq = &range_buffers[1];
                    for (off, n, bit, skip, sequential) in
                        [(0, cols, 6, 0, 1), (cols, blocks64, 6, cols.ilog2(), 0)]
                    {
                        m.dispatch(
                            e,
                            59,
                            &[(&switches, 0), (eq, off as usize * 16)],
                            [n, bit, skip, sequential],
                            n.div_ceil(128) as usize,
                        );
                    }
                    range(
                        e,
                        witness,
                        dst,
                        64,
                        selector.ilog2() as usize,
                        cols == 1024,
                        base,
                        physical,
                        log,
                    );
                    let rounds = dst.next_power_of_two().ilog2();
                    m.dispatch(
                        e,
                        63,
                        &[(&switches, 0), (&scalars, 0)],
                        rounds | (base << 8),
                        5,
                    );

                    m.dispatch(
                        e,
                        59,
                        &[(&switches, 0), (eq, (cols + blocks64) as usize * 16)],
                        [selector, rounds + 1, 0, 1],
                        1,
                    );
                    if physical.is_some() {
                        let off = cols + blocks64 + selector;
                        for (at, n, bit) in [(off, 256u32, 0u32), (off + 256, 1 << (rounds - 8), 8)]
                        {
                            m.dispatch(
                                e,
                                59,
                                &[(&points, 0), (eq, at as usize * 16)],
                                [n, bit, 0, 1],
                                n.div_ceil(128) as usize,
                            );
                        }
                    }
                    let large = (ranks * cols).max(outer_ranks * ranks * source_blocks * depth);
                    let weights = dst as usize * 16;
                    let mut offset = weights;
                    for (degree, n, coin) in [
                        (64, large, 0),
                        (32, 512, 0),
                        (16, 256, 0),
                        (64, source_blocks, 1),
                    ] {
                        if cols == 512 && degree != 64 {
                            continue;
                        }
                        m.dispatch(
                            e,
                            178,
                            &[(&key.key, 0), (coins, 0), (&scalars, 0), (&coeff, offset)],
                            [degree, n, coin],
                            n.div_ceil(128) as usize,
                        );
                        offset += (degree * n * 16) as usize;
                    }
                    m.dispatch(
                        e,
                        179,
                        &[
                            (map, 0),
                            (&scalars, 0),
                            (&coeff, weights),
                            (eq, 0),
                            (&coeff, 0),
                            (&points, (rounds as usize + 3) * 16),
                        ],
                        [
                            source_blocks,
                            ranks,
                            outer_ranks,
                            dst,
                            depth,
                            fold,
                            u32::from(physical.is_some()),
                            selector,
                            cols,
                        ],
                        dst.div_ceil(128) as usize,
                    );
                    record_relation(
                        e,
                        witness,
                        &coeff,
                        map,
                        if cols == 512 { 3 } else { 7 },
                        dst,
                        &points,
                        &basis,
                        (&first_message, 0),
                        &recursive_messages,
                        &recursive_work,
                        &switches,
                        &recursive_end,
                    );
                };
                let mut trace_layout = Vec::new();
                gpu_seconds += m.submit(|e| {
                    m.dispatch(
                        e,
                        35,
                        &[
                            (&map, 0),
                            (&trace_digits, 0),
                            (&eval_rows, 0),
                            (&images, 0),
                            (&quot, 0),
                            (&aux, 0),
                            (&eval_aux, 0),
                            (&trace_witness, 0),
                        ],
                        [layout.len() as u32, base, depth, 0],
                        count as usize,
                    );
                    mat(e, &trace_witness, &images, 0, [64, 1024, rank, blocks, dst]);
                    m.dispatch(
                        e,
                        38,
                        &[(&images, 0), (&digits, 0)],
                        [inner, 64, radix, planes],
                        inner.div_ceil(128) as usize,
                    );
                    compress(
                        e,
                        &digits,
                        &aux,
                        &trace_root,
                        [64, blocks * rank * planes, outer_ranks, 1, inner * planes],
                    );
                    m.dispatch(e, 39, &[(&channel, 0), (&trace_root, 0)], 16u32, 1);
                    reduced(
                        e,
                        &trace_witness,
                        &map,
                        &trace_coins,
                        dst,
                        live.div_ceil(65536),
                        1024,
                        outer_ranks,
                        ranks,
                        depth,
                        fold_depth,
                        base,
                        if sd == 128 { 32 } else { 16 },
                        None,
                        &mut trace_layout,
                    );
                    let rounds = dst.next_power_of_two().ilog2();
                    bind_opening(
                        e,
                        &trace_witness,
                        &switches,
                        &recursive_end,
                        &next_payload,
                        rounds,
                        64,
                        1024,
                        blocks,
                        dst,
                        radix,
                        planes,
                    );
                    Ok(())
                })?;
                let trace_range = read_range(&trace_layout)?;
                let trace_relation = read_relation(dst.next_power_of_two().ilog2() as usize)?;
                let mut third_layout = Vec::new();
                let cap = if sd == 128 { 0 } else { 402091717 };
                let (response3, coins3, raw3, next_nonces, dt) =
                    fold(&trace_witness, dst, 64, 1024, 2, radix, cap, &[0, blocks])?;
                gpu_seconds += dt;
                let (spans, next_len, count) =
                    super::trace_spans(1024, blocks, rank, outer_ranks, planes, 2);
                let next_map = m.upload(&spans)?;
                let next_witness = m.buffer(next_len as usize, false)?;
                let next_root = m.buffer(128 * 16, false)?;
                let next_blocks = next_len.div_ceil(32768);
                let next_rank = if sd == 128 { 5 } else { 4 };
                let inner = next_blocks * next_rank * 64;
                gpu_seconds += m.submit(|e| {
                    m.dispatch(
                        e,
                        35,
                        &[
                            (&next_map, 0),
                            (&response3, 0),
                            (&eval_rows, 0),
                            (&images, 0),
                            (&quot, 0),
                            (&aux, 0),
                            (&eval_aux, 0),
                            (&next_witness, 0),
                        ],
                        [spans.len() as u32, radix, planes, 0],
                        count as usize,
                    );
                    mat(
                        e,
                        &next_witness,
                        &images,
                        0,
                        [64, 512, next_rank, next_blocks, next_len],
                    );
                    m.dispatch(
                        e,
                        38,
                        &[(&images, 0), (&digits, 0)],
                        [inner, 64, 6, 22],
                        inner.div_ceil(128) as usize,
                    );
                    mat(
                        e,
                        &digits,
                        &next_root,
                        0,
                        [64, next_blocks * next_rank * 22, 2, 1, inner * 22],
                    );
                    m.dispatch(e, 39, &[(&channel, 0), (&next_root, 0)], 128u32, 1);
                    reduced(
                        e,
                        &next_witness,
                        &next_map,
                        &coins3,
                        next_len,
                        blocks,
                        1024,
                        outer_ranks,
                        rank,
                        planes,
                        2,
                        radix,
                        16,
                        (cap != 0).then_some((&raw3, 65536)),
                        &mut third_layout,
                    );
                    Ok(())
                })?;
                let third_range = read_range(&third_layout)?;
                let third_relation = read_relation(next_len.next_power_of_two().ilog2() as usize)?;
                let bytes =
                    |b: &Object, n: usize| std::slice::from_raw_parts(Metal::contents::<u8>(b), n);
                let mut suffix = Vec::new();
                let mut source = None;
                let mut length = next_len;
                for final_fold in [false, true] {
                    let witness = source.as_ref().unwrap_or(&next_witness);
                    let blocks = length.div_ceil(32768);
                    let rank = if final_fold { 4 } else { next_rank };
                    let outer = if final_fold { 1 } else { 2 };
                    let cap = match (final_fold, sd) {
                        (true, 128) => 2489788259,
                        (true, _) => 2562482807,
                        (false, 128) => 0,
                        _ => 1348418954,
                    };
                    let h = length.next_power_of_two().ilog2();
                    let payload = m.buffer(64 * 16, false)?;
                    gpu_seconds += m.submit(|e| {
                        m.dispatch(e, 39, &[(&channel, 0), (&switches, 0)], h, 1);
                        m.dispatch(e, 39, &[(&channel, 0), (&recursive_end, 0)], 1u32, 1);
                        m.dispatch(
                            e,
                            59,
                            &[(&switches, 0), (&range_basis, 0)],
                            [512u32, 6, 0, 1],
                            4,
                        );
                        m.dispatch(
                            e,
                            70,
                            &[
                                (witness, 0),
                                (&range_basis, 0),
                                (&switches, 0),
                                (&eval_rows, 0),
                            ],
                            [64, 512, length, 0],
                            blocks as usize * 64,
                        );
                        m.dispatch(
                            e,
                            38,
                            &[(&eval_rows, 0), (&digits, 0)],
                            [blocks * 64, 64, 6, 22],
                            (blocks * 64).div_ceil(128) as usize,
                        );
                        mat(
                            e,
                            &digits,
                            &payload,
                            0,
                            [64, blocks * 22, 1, 1, blocks * 22 * 64],
                        );
                        m.dispatch(e, 39, &[(&channel, 0), (&payload, 0)], 64u32, 1);
                        Ok(())
                    })?;
                    let (z, coins, raw, nonces, dt) =
                        fold(witness, length, 64, 512, 2, 6, cap, &[0, blocks])?;
                    gpu_seconds += dt;
                    let (layout, len, groups) = super::trace_spans(512, blocks, rank, outer, 22, 2);
                    let map = m.upload(&layout)?;
                    let w = m.buffer(len as usize, false)?;
                    let root = m.buffer(if final_fold { 1536 * 16 } else { 64 * 16 }, false)?;
                    let root_fields = if final_fold { 1282u32 } else { 64 };
                    let mut log = Vec::new();
                    gpu_seconds += m.submit(|e| {
                        m.dispatch(
                            e,
                            35,
                            &[
                                (&map, 0),
                                (&z, 0),
                                (&eval_rows, 0),
                                (&images, 0),
                                (&quot, 0),
                                (&aux, 0),
                                (&eval_aux, 0),
                                (&w, 0),
                            ],
                            [3u32, 6, 22, 0],
                            groups as usize,
                        );
                        if final_fold {
                            mat(e, &w, &root, 0, [64, 256, 4, 6, len]);
                            m.dispatch(e, 185, &[(&root, 0)], 0u32, 1);
                        } else {
                            mat(e, &w, &images, 0, [64, 512, 4, 4, len]);
                            m.dispatch(
                                e,
                                38,
                                &[(&images, 0), (&digits, 0)],
                                [1024u32, 64, 6, 22],
                                8,
                            );
                            mat(e, &digits, &root, 0, [64, 352, 1, 1, 22528]);
                        }
                        m.dispatch(e, 39, &[(&channel, 0), (&root, 0)], root_fields, 1);
                        reduced(
                            e,
                            &w,
                            &map,
                            &coins,
                            len,
                            blocks,
                            512,
                            outer,
                            rank,
                            22,
                            2,
                            6,
                            if final_fold { 8 } else { 16 },
                            (cap != 0).then_some((&raw, 32768)),
                            &mut log,
                        );
                        Ok(())
                    })?;
                    suffix.extend(bytes(&payload, 1024));
                    for n in nonces {
                        varint(&mut suffix, n);
                    }
                    suffix.extend(bytes(&root, root_fields as usize * 16));
                    suffix.extend(read_range(&log)?);
                    suffix.extend(read_relation(len.next_power_of_two().ilog2() as usize)?);
                    if final_fold {
                        let (bound, proof, dt) =
                            key.terminal(&w, &switches, &recursive_end, &channel)?;
                        if bound != bytes(&root, 1282 * 16) {
                            return Err("terminal commitment mismatch".into());
                        }
                        gpu_seconds += dt;
                        suffix.extend(proof);
                    }
                    source = Some(w);
                    length = len;
                }
                Ok(PreparedOpening {
                    trace_relation,
                    trace_range,
                    third_range,
                    third_relation,
                    suffix,
                    trace_payload,
                    next_payload,
                    next_root,
                    next_witness,
                    next_len: next_len as usize,
                    next_nonces,
                    trace_witness,
                    trace_len: dst as usize,
                    trace_root,
                    trace_nonces,
                    trace_digit_count: (65536 * fold_depth) as usize,
                    recursive_relation,
                    recursive_range,
                    recursive_joint,
                    recursive_root,
                    recursive_witness,
                    recursive_len: live as usize,
                    recursive_nonces,
                    recursive_response,
                    recursive_response_len: (response_count * depth2) as usize,
                    recursive_coins,
                    recursive_blocks: sb as usize,
                    range_messages,
                    range_end,
                    range_nonces,
                    relation_points,
                    relation_messages,
                    relation_work,
                    relation_end,
                    relation_nonces,
                    rounds: rounds as usize,
                    response,
                    response_len,
                    quotients,
                    quotient_len,
                    _channel: channel,
                    weights,
                    polys: p as usize,
                    mix_nonce,
                    fold_work,
                    fold_nonce,
                    coins,
                    coin_count,
                    values: std::slice::from_raw_parts(Metal::contents(&values), p as usize)
                        .to_vec(),
                    payload: Metal::contents::<[u8; 256]>(&root).read(),
                    eval_root: root,
                    successor_root,
                    successor_evaluation,
                    successor,
                    successor_len: key.witness_size as usize,
                    gpu_seconds,
                })
            }
        }
    }
    pub struct Qwen3<'m> {
        metal: &'m Metal,
        weights: Vec<Object>,
        exp: Object,
        silu: Object,
    }
    struct BlockTrace {
        rotary: [Object; 2],
        head_norm: [Object; 2],
        projected: [Object; 2],
        projection_rem: [Object; 2],
        qk_rem: Object,
        keys: Object,
        masses: Object,
        numerators: Object,
        values: Object,
        value_rem: Object,
        normalized: Object,
        attention: Object,
        attention_rem: Object,
        skip: Object,
        activated: Object,
        down_rem: Object,
        gate: Object,
        up: Object,
        hidden: Object,
        rem: Object,
    }
    pub struct ProvingTimes {
        pub forward_gpu: f64,
        pub lookup_commit_gpu: f64,
        pub reverse_and_head_gpu: f64,
        pub model: std::time::Duration,
        pub greedy: std::time::Duration,
        pub lookup: std::time::Duration,
        pub lookup_groups: usize,
    }
    pub struct Trace {
        silu: Option<(Object, Object, Vec<u32>)>,
        attention: Option<Object>,
        norm_archive: Option<Object>,
        pub head_proof: Option<HeadProof<'static>>,
        residuals: Vec<Object>,
        pub selected: Vec<u32>,
        pub scores: Vec<i32>,
        pub gpu_seconds: f64,
        forward_gpu: f64,
        lookup_commit_gpu: f64,
        count: usize,
    }
    impl Trace {
        fn write_lookups(
            &self,
            key: &RootKey<'_>,
            out: &mut impl std::io::Write,
        ) -> Result<usize, String> {
            let (keys, points, positions) = self.silu.as_ref().ok_or("missing SiLU trace")?;
            let head = self.head_proof.as_ref().ok_or("missing model proof")?;
            let live = 1 + *positions.iter().max().unwrap() as usize;
            if key.vars != 16
                || head.row_statistics.len()
                    != super::stored_words(
                        live,
                        &super::silu_offsets(live, &head.row_statistics)
                            .map_err(|e| e.to_string())?,
                    )
            {
                return Err("wrong SiLU commitment layout".into());
            }
            let m = key.metal;
            let group = key.committed(m.buffer(47 * 4096, true)?)?;
            let saved = self.attention.as_ref().ok_or("missing attention archive")?;
            let gaps = m.buffer(64 * live * (live + 2), true)?;
            let point = m.buffer(256, true)?;
            const N: usize = 47 * 4096;
            let hash = m.upload(&super::hash(b"akita/silu/onehot/v1"))?;
            let chain = m.buffer(32, true)?;
            let anchors = m.buffer(204 * 16, true)?;
            let round_point = m.buffer(256, true)?;
            let lut = m.buffer(16 * 5 * 16, true)?;
            let weights = m.buffer(64 * N, true)?;
            let work = [m.buffer(64 * N, true)?, m.buffer(32 * N, true)?];
            let parts = m.buffer(64 * N.div_ceil(512), true)?;
            let basis = m.buffer(4096 * 16, true)?;
            let query = m.buffer(4096 * 16, true)?;
            let original = m.buffer(47 * 16, false)?;
            let heads = m.buffer(47 * 8 * 16, false)?;
            let head_domain = m.upload(&super::hash(b"akita/rounding/heads/v1"))?;
            let rounds = m.buffer(16 * 48, false)?;
            let masks = m.upload(
                &head.row_statistics[super::ROW_WORDS * live..super::ROW_WORDS * live + 27],
            )?;
            let mut count_written = 0;
            for (i, &pos) in positions.iter().enumerate() {
                for (layer, h) in (0..27).map(|l| (l, 0)).chain((0..16).map(|h| (27, h))) {
                    let mask = head.row_statistics[super::ROW_WORDS * live + layer.min(26)];
                    let counts = super::layer_groups(layer, live, live, mask);
                    for (kind, count) in super::layer_groups(layer, live, pos as usize + 1, mask)
                        .into_iter()
                        .enumerate()
                    {
                        // All final V queries share their channel point. Authenticate the eight
                        // KV-head evaluations together and reuse them for the sixteen query heads.
                        let final_value = layer == 27 && kind == 5;
                        if final_value && h != 0 {
                            continue;
                        }
                        let by_head = kind >= 24 || final_value;
                        let range = kind >= 4 || kind % 2 == 1;
                        let width = match kind {
                            1 => (mask as u32).count_ones(),
                            3 => 52 + (mask >> 32).count_ones(),
                            27.. => 13,
                            4.. => 11,
                            _ => 4,
                        };
                        for j in 0..count {
                            let query_layout = [
                                (47 * j) as u32,
                                if kind >= 4 { 1 } else { kind as u32 },
                                width,
                                (16 * live.next_power_of_two() * (pos as usize + 1)) as u32,
                            ];
                            let record_query = |e| unsafe {
                                if kind == 2 && j == 0 {
                                    m.dispatch(
                                        e,
                                        197,
                                        &[(saved, layer * live * 3088 * 4), (&gaps, 0)],
                                        live as u32,
                                        live * 16,
                                    );
                                }
                                m.dispatch(
                                    e,
                                    if kind >= 4 {
                                        201
                                    } else if kind >= 2 {
                                        198
                                    } else {
                                        190
                                    },
                                    &[
                                        if kind >= 4 {
                                            (
                                                self.norm_archive.as_ref().unwrap(),
                                                archive_slot(layer, kind) * live * 2056 * 4,
                                            )
                                        } else if kind >= 2 {
                                            (&gaps, 0)
                                        } else {
                                            (keys, layer * live * 3072 * 4)
                                        },
                                        (&group.addresses, 0),
                                        (&masks, layer.min(26) * 8),
                                    ],
                                    [
                                        (j * 47) as u32,
                                        live as u32,
                                        if kind >= 27 {
                                            3
                                        } else if kind >= 24 || layer == 27 && kind == 6 {
                                            2
                                        } else {
                                            range as u32
                                        },
                                    ],
                                    47 * 32,
                                );
                                m.dispatch(
                                    e,
                                    163,
                                    &[
                                        (
                                            points,
                                            lookup_point_offset(
                                                i,
                                                layer,
                                                if layer == 27 { 4 * h + kind - 4 } else { kind },
                                            ),
                                        ),
                                        (&point, 0),
                                    ],
                                    16u32,
                                    1,
                                );
                                key.record_commit(e, &group)?;
                                if by_head {
                                    m.dispatch(
                                        e,
                                        59,
                                        &[(&point, 64), (&query, 0)],
                                        [4096u32, 0, 0, 1],
                                        32,
                                    );
                                    m.dispatch(
                                        e,
                                        206,
                                        &[(&group.addresses, 0), (&query, 0), (&heads, 0)],
                                        0u32,
                                        47 * 8,
                                    );
                                    m.dispatch(e, 163, &[(&head_domain, 0), (&chain, 0)], 2u32, 1);
                                    for (buf, words) in
                                        [(&group.root, 32u32), (&point, 32), (&heads, 47 * 8 * 2)]
                                    {
                                        m.dispatch(
                                            e,
                                            44,
                                            &[(&chain, 0), (buf, 0), (buf, 0)],
                                            [words, 0],
                                            1,
                                        );
                                    }
                                    m.dispatch(e, 45, &[(&chain, 0), (&point, 11 * 16)], 3u32, 1);
                                }
                                // Evaluate the model's query and bind all 47 values before drawing batching coefficients.
                                m.dispatch(
                                    e,
                                    59,
                                    &[(&point, 64), (&query, 0)],
                                    [4096u32, 0, 0, 1],
                                    32,
                                );
                                m.dispatch(
                                    e,
                                    192,
                                    &[
                                        (&group.addresses, 0),
                                        (&point, 0),
                                        (&query, 0),
                                        (&original, 0),
                                    ],
                                    query_layout,
                                    47,
                                );
                                m.dispatch(e, 163, &[(&hash, 0), (&chain, 0)], 2u32, 1);
                                for (src, words) in
                                    [(&group.root, 32u32), (&point, 32), (&original, 94)]
                                {
                                    m.dispatch(
                                        e,
                                        44,
                                        &[(&chain, 0), (src, 0), (src, 0)],
                                        [words, 0],
                                        1,
                                    );
                                }
                                m.dispatch(e, 45, &[(&chain, 0), (&anchors, 0)], 204u32, 2);
                                {
                                    m.dispatch(
                                        e,
                                        59,
                                        &[(&anchors, 4 * 16), (&basis, 0)],
                                        [4096u32, 0, 0, 1],
                                        32,
                                    );
                                }
                                m.dispatch(
                                    e,
                                    191,
                                    &[(&anchors, 0), (&basis, 0), (&query, 0), (&weights, 0)],
                                    query_layout,
                                    N / 128,
                                );
                                for rd in 0..16 {
                                    let pairs: usize = if rd < 4 { 4096 } else { 2048 >> (rd - 4) };
                                    let groups = (47 * pairs).div_ceil(512usize);
                                    if rd <= 4 {
                                        m.dispatch(
                                            e,
                                            52,
                                            &[(&round_point, 0), (&anchors, 0), (&lut, 0)],
                                            (if range {
                                                0
                                            } else if kind == 2 {
                                                16
                                            } else {
                                                8
                                            }) | rd as u32,
                                            1,
                                        );
                                        if rd == 4 {
                                            m.dispatch(
                                                e,
                                                54,
                                                &[
                                                    (&group.addresses, 0),
                                                    (&weights, 0),
                                                    (&lut, 0),
                                                    (&work[0], 0),
                                                    (&point, 0),
                                                    (&round_point, 0),
                                                ],
                                                [0u32; 3],
                                                N / 128,
                                            );
                                        }
                                    }
                                    if rd < 4 {
                                        m.dispatch(
                                            e,
                                            53,
                                            &[
                                                (&group.addresses, 0),
                                                (&weights, 0),
                                                (&lut, 0),
                                                (&parts, 0),
                                                (&point, 0),
                                                (&round_point, 0),
                                            ],
                                            [
                                                rd as u32,
                                                0,
                                                0,
                                                if kind >= 4 { 1 } else { kind as u32 },
                                            ],
                                            groups,
                                        );
                                    } else {
                                        m.dispatch(
                                            e,
                                            55,
                                            &[(&work[rd % 2], 0), (&parts, 0)],
                                            (47 * pairs) as u32,
                                            groups,
                                        );
                                    }
                                    let x = (&round_point, rd * 16);
                                    m.dispatch(
                                        e,
                                        57,
                                        &[(&parts, 0), (&rounds, rd * 48), (&chain, 0), x],
                                        groups as u32,
                                        1,
                                    );
                                    if rd >= 4 {
                                        m.dispatch(
                                            e,
                                            56,
                                            &[(&work[rd % 2], 0), (&work[(rd + 1) % 2], 0), x],
                                            (47 * pairs) as u32,
                                            (47 * pairs).div_ceil(128),
                                        );
                                    }
                                }
                                Ok(())
                            };
                            let opening = group.open_at(&round_point, b"silu", 0, &record_query)?;
                            if group.payload()
                                != head.silu_root(
                                    live,
                                    layer,
                                    j + counts[..kind].iter().sum::<usize>(),
                                )
                            {
                                return Err("lookup commitment differs from forward pass".into());
                            }
                            super::DigitOpening {
                                heads: if by_head {
                                    unsafe {
                                        std::slice::from_raw_parts(
                                            Metal::contents::<[u128; 8]>(&heads),
                                            47,
                                        )
                                    }
                                    .to_vec()
                                } else {
                                    Vec::new()
                                },
                                original: unsafe {
                                    Metal::contents::<[u128; 47]>(&original).read()
                                },
                                rounds: unsafe {
                                    Metal::contents::<[[u128; 3]; 16]>(&rounds).read()
                                },
                                values: opening.values.as_slice().try_into().unwrap(),
                                proof: opening.proof().into(),
                            }
                            .write_to(out)
                            .map_err(|e| e.to_string())?;
                            count_written += 1;
                        }
                    }
                }
            }
            Ok(count_written)
        }
        pub fn residual(&self, layer: usize) -> Option<&[i32]> {
            let buffer = self.residuals.get(layer)?;
            Some(unsafe { std::slice::from_raw_parts(Metal::contents(buffer), self.count * 1024) })
        }
    }
    impl<'m> Qwen3<'m> {
        pub fn load(m: &'m Metal, path: &std::path::Path) -> Result<Self, String> {
            use std::io::Read;
            let _pool = Pool::new();
            let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
            let mut size = [0; 8];
            file.read_exact(&mut size).map_err(|e| e.to_string())?;
            let bytes = u64::from_le_bytes(size);
            if bytes > 100_000_000 {
                return Err("invalid safetensors header length".into());
            }
            let mut header = vec![0; bytes as usize];
            file.read_exact(&mut header).map_err(|e| e.to_string())?;
            let data_len = file
                .metadata()
                .map_err(|e| e.to_string())?
                .len()
                .checked_sub(8 + bytes)
                .ok_or("truncated checkpoint")? as usize;
            let raw = m.buffer(data_len, false)?;
            unsafe {
                file.read_exact(std::slice::from_raw_parts_mut(
                    Metal::contents(&raw),
                    data_len,
                ))
                .map_err(|e| e.to_string())?;
            }
            let mut specs = vec![
                ("model.embed_tokens.weight".to_owned(), vec![151936, 1024]),
                ("model.norm.weight".into(), vec![1024]),
                ("lm_head.weight".into(), vec![151936, 1024]),
            ];
            for l in 0..28 {
                for (name, shape) in [
                    ("input_layernorm", vec![1024]),
                    ("self_attn.q_proj", vec![2048, 1024]),
                    ("self_attn.k_proj", vec![1024, 1024]),
                    ("self_attn.v_proj", vec![1024, 1024]),
                    ("self_attn.q_norm", vec![128]),
                    ("self_attn.k_norm", vec![128]),
                    ("self_attn.o_proj", vec![1024, 2048]),
                    ("post_attention_layernorm", vec![1024]),
                    ("mlp.gate_proj", vec![3072, 1024]),
                    ("mlp.up_proj", vec![3072, 1024]),
                    ("mlp.down_proj", vec![1024, 3072]),
                ] {
                    specs.push((format!("model.layers.{l}.{name}.weight"), shape));
                }
            }
            let mut weights = Vec::new();
            let mut jobs = Vec::new();
            unsafe {
                let data = send!(objc_getClass(c"NSData".as_ptr()),"dataWithBytes:length:",*const u8=>header.as_ptr(),usize=>header.len();Id);
                let json = send!(objc_getClass(c"NSJSONSerialization".as_ptr()),"JSONObjectWithData:options:error:",Id=>data,usize=>0,*mut Id=>null_mut();Id);
                let class = |obj: Id, name: &CStr| {
                    !obj.is_null()
                        && send!(obj,"isKindOfClass:",Id=>objc_getClass(name.as_ptr());bool)
                };
                let get = |obj: Id, name: &str| send!(obj,"objectForKey:",Id=>string(name);Id);
                if !class(json, c"NSDictionary") {
                    return Err("invalid safetensors JSON".into());
                }
                let numbers = |obj: Id, count: usize| -> Result<Vec<usize>, String> {
                    if !class(obj, c"NSArray") || send!(obj,"count";usize) != count {
                        return Err("invalid tensor dimensions or offsets".into());
                    }
                    (0..count)
                        .map(|i| {
                            let num = send!(obj,"objectAtIndex:",usize=>i;Id);
                            if !class(num, c"NSNumber") {
                                return Err("invalid tensor integer".into());
                            }
                            let repr =
                                CStr::from_ptr(send!(num,"objCType";*const c_char)).to_bytes();
                            if !matches!(
                                repr,
                                b"i" | b"I" | b"q" | b"Q" | b"s" | b"S" | b"l" | b"L"
                            ) {
                                return Err("invalid tensor integer type".into());
                            }
                            Ok(send!(num,"unsignedLongLongValue";usize))
                        })
                        .collect()
                };
                for (name, shape) in specs {
                    let entry = get(json, &name);
                    if !class(entry, c"NSDictionary") {
                        return Err(format!("missing {name}"));
                    }
                    let dtype = get(entry, "dtype");
                    if !class(dtype, c"NSString")
                        || !send!(dtype,"isEqualToString:",Id=>string("BF16");bool)
                        || numbers(get(entry, "shape"), shape.len())? != shape
                    {
                        return Err(format!("unsupported tensor {name}"));
                    }
                    let offsets = numbers(get(entry, "data_offsets"), 2)?;
                    let n: usize = shape.iter().product();
                    let elem = if shape.len() == 1 { 4 } else { 2 };
                    if offsets[1] > data_len
                        || offsets[0] % 2 != 0
                        || offsets[1].checked_sub(offsets[0]) != Some(n * 2)
                    {
                        return Err(format!("invalid data offsets for {name}"));
                    }
                    weights.push(m.buffer(n * elem, true)?);
                    jobs.push((offsets[0], [n as u32, elem as u32]));
                }
                let error = m.upload(&[0u32])?;
                m.submit(|e| {
                    for ((offset, shape), dst) in jobs.into_iter().zip(&weights) {
                        m.dispatch(
                            e,
                            16,
                            &[(&raw, offset), (dst, 0), (&error, 0)],
                            shape,
                            shape[0].div_ceil(128) as usize,
                        );
                    }
                    Ok(())
                })?;
                if Metal::contents::<u32>(&error).read() != 0 {
                    return Err("checkpoint weight outside Q14 range".into());
                }
            }
            let exp: Vec<_> = (0..4096)
                .map(|i| ((-(i as f64) / 256.).exp() * 16777216.).round() as u32)
                .collect();
            let silu: Vec<_> = (-4096..=4096)
                .map(|i| {
                    let x = i as f64 / 256.;
                    (16384. * x / (1. + (-x).exp())).round() as i32
                })
                .collect();
            Ok(Self {
                metal: m,
                weights,
                exp: m.upload(&exp)?,
                silu: m.upload(&silu)?,
            })
        }
        pub fn trace(&self, tokens: &[u32], positions: &[u32]) -> Result<Trace, String> {
            Ok(self.forward(tokens, positions, None)?.0)
        }
        /// Write the proof and return the selected IDs and timings for the three GPU phases.
        pub fn prove(
            &self,
            tokens: &[u32],
            positions: &[u32],
            key: &RootKey<'m>,
            checkpoint_digest: [u8; 32],
            writer: impl std::io::Write,
        ) -> Result<(Vec<u32>, ProvingTimes), String> {
            use super::Wire;
            use std::io::Write;
            let start = std::time::Instant::now();
            let (trace, groups) =
                self.trace_and_commit(tokens, positions, key, checkpoint_digest)?;
            let model = start.elapsed();
            let head = trace.head_proof.as_ref().ok_or("missing model proof")?;
            let mut out = std::io::BufWriter::new(writer);
            let io = |e: std::io::Error| e.to_string();
            out.write_all(b"AKQRED24").map_err(io)?;
            for score in &trace.scores {
                out.write_all(&score.to_le_bytes()).map_err(io)?;
            }
            for group in groups {
                out.write_all(&group.payload()).map_err(io)?;
                let opening = group.prepare_margin_opening(b"greedy")?;
                super::write_blob(&mut out, &opening.proof()).map_err(io)?;
            }
            let greedy = start.elapsed() - model;
            for x in &head.row_statistics {
                x.put(&mut out).map_err(io)?;
            }
            let lookup_groups = trace.write_lookups(key, &mut out)?;
            let lookup = start.elapsed() - model - greedy;
            head.write_relations(&mut out).map_err(io)?;
            out.flush().map_err(io)?;
            Ok((
                trace.selected,
                ProvingTimes {
                    forward_gpu: trace.forward_gpu,
                    lookup_commit_gpu: trace.lookup_commit_gpu,
                    reverse_and_head_gpu: trace.gpu_seconds
                        - trace.forward_gpu
                        - trace.lookup_commit_gpu,
                    model,
                    greedy,
                    lookup,
                    lookup_groups,
                },
            ))
        }

        /// Reduce greedy selection through all blocks to the input embeddings on Metal.
        pub fn trace_and_commit<'k>(
            &self,
            tokens: &[u32],
            positions: &[u32],
            key: &'k RootKey<'m>,
            context: [u8; 32],
        ) -> Result<(Trace, Vec<Committed<'k, 'm>>), String> {
            if !std::ptr::eq(key.metal, self.metal) || key.vars != 16 {
                return Err("wrong Akita key for greedy columns".into());
            }
            self.forward(tokens, positions, Some((key, context)))
        }
        fn forward<'k>(
            &self,
            tokens: &[u32],
            positions: &[u32],
            commit: Option<(&'k RootKey<'m>, [u8; 32])>,
        ) -> Result<(Trace, Vec<Committed<'k, 'm>>), String> {
            let m = self.metal;
            let n = tokens.len();
            let k = positions.len();
            if n == 0
                || n > 40960
                || k == 0
                || tokens.iter().any(|&t| t >= 151936)
                || positions.iter().any(|&p| p as usize >= n)
            {
                return Err("invalid Qwen3 token or position".into());
            }
            if n * n * 16 > u32::MAX as usize || k * 151936 > u32::MAX as usize {
                return Err("trace exceeds Metal index range".into());
            }
            let live = 1 + *positions.iter().max().unwrap() as usize;
            let archive_bytes = (27 * ARCHIVE_SLOTS + 4) * live * 2056 * 4;
            let (_, groups) = super::model_shape(positions).map_err(|e| e.to_string())?;
            if commit.is_some() {
                if groups > u32::MAX as usize / (47 * 4096) {
                    return Err("greedy address count exceeds Metal index range".into());
                }
                // These archives, residuals, attention scores and logits coexist in the forward pass.
                // Check their lower bound before allocating. Each later allocation also checks the live total.
                m.admit(
                    archive_bytes
                        + 27 * live * (3088 + 3072) * 4
                        + 29 * n * 1024 * 4
                        + 64 * n * n
                        + k * 151936 * 8,
                )?;
            }
            let tok = m.upload(tokens)?;
            let pos = m.upload(positions)?;
            let error = m.upload(&[0u32])?;
            let rope = m.upload(&super::rope_table(n))?;
            let buf = |width: usize| m.buffer(n * width * 4, true);
            let residuals = (0..29)
                .map(|_| m.buffer(n * 1024 * 4, false))
                .collect::<Result<Vec<_>, _>>()?;
            let h = buf(1024)?;
            let query = buf(2048)?;
            let key = buf(1024)?;
            let value = buf(1024)?;
            let scores = buf(n * 16)?;
            let att = buf(2048)?;
            let mid = buf(1024)?;
            let gate = buf(3072)?;
            let up = buf(3072)?;
            let up_rem = commit.map(|_| buf(3072)).transpose()?;
            let gate_output = commit.map(|_| buf(3072)).transpose()?;
            let norm_archive = commit.map(|_| m.buffer(archive_bytes, true)).transpose()?;
            let attention_archive = commit
                .map(|_| m.buffer(27 * live * 3088 * 4, true))
                .transpose()?;
            let gap_scratch = commit
                .map(|_| m.buffer(64 * live * (live + 2), true))
                .transpose()?;
            let table_rows = live;
            let row_words = super::row_words(live);
            let silu_witness = commit
                .map(|(key, _)| -> Result<_, String> {
                    Ok((
                        m.buffer(27 * live * 3072 * 4, true)?,
                        m.buffer(k * (27 * LOOKUP_INPUTS + 64) * 256, true)?,
                        key.committed(m.buffer(47 * 4096, true)?)?,
                    ))
                })
                .transpose()?;
            let row_tables = commit
                .map(|_| -> Result<_, String> {
                    Ok((
                        m.buffer(row_words * 8, false)?,
                        m.buffer(row_words.div_ceil(256) * 32, true)?,
                    ))
                })
                .transpose()?;
            let previous = commit
                .map(|_| -> Result<_, String> {
                    Ok(BlockTrace {
                        rotary: [buf(2048)?, buf(1024)?],
                        head_norm: [buf(2048)?, buf(1024)?],
                        projected: [buf(2048)?, buf(1024)?],
                        projection_rem: [buf(2048)?, buf(1024)?],
                        qk_rem: m.buffer(32 * live * (live + 1), true)?,
                        keys: m.buffer(32 * live * (live + 1), true)?,
                        masses: m.buffer(16 * live * 16, true)?,
                        numerators: m.buffer(2048 * live * 8, true)?,
                        values: buf(1024)?,
                        value_rem: buf(1024)?,
                        normalized: buf(1024)?,
                        attention: buf(2048)?,
                        attention_rem: buf(1024)?,
                        skip: buf(1024)?,
                        activated: buf(3072)?,
                        down_rem: buf(1024)?,
                        gate: buf(3072)?,
                        up: buf(3072)?,
                        hidden: buf(1024)?,
                        rem: buf(3072)?,
                    })
                })
                .transpose()?;
            let head = m.buffer(k * 1024 * 4, true)?;
            let logits = m.buffer(k * 151936 * 8, true)?;
            let scores_out = m.buffer(k * 4, false)?;
            let time_bound = (*positions.iter().max().unwrap() as usize + 1).next_power_of_two();
            const GROUP: usize = 47 * 4096;
            let mut roots = Vec::new();
            if let Some((key, _)) = commit {
                for _ in 0..groups {
                    let mut root = key.committed(m.buffer(GROUP, true)?)?;
                    root.margin_point = Some(m.buffer(16 * 16, true)?);
                    roots.push(root);
                }
            }
            let row_bits = k.next_power_of_two().ilog2() as usize;
            let domain = 1024usize << row_bits;

            let tile_count = 151936usize.div_ceil(256);
            let tiles = GROUP.div_ceil(512);
            let head_prover = commit
                .map(|(key, context)| -> Result<_, String> {
                    let seed = super::head_context(context, &key.descriptor, tokens, positions);
                    Ok((
                        m.upload(&seed)?,
                        m.buffer((row_bits + 19) * 16, true)?,
                        m.buffer((1 << row_bits) * 16, true)?,
                        m.buffer((1 << 18) * 16, true)?,
                        m.buffer(
                            (tile_count * 1024)
                                .max(8192 * time_bound)
                                .max(4 * time_bound * time_bound)
                                .max(time_bound * 16 + (2 * 8192 * 16).max(384 * time_bound))
                                * 16,
                            true,
                        )?,
                        m.buffer(1024 * 16, true)?,
                        m.buffer(tiles * roots.len() * 16, true)?,
                        m.buffer(16, false)?,
                        m.buffer(domain * 16, false)?,
                        m.buffer((domain + 1) * 16, false)?,
                        m.buffer(domain.ilog2() as usize * 48, false)?,
                        m.buffer(domain.div_ceil(1024) * 32, true)?,
                    ))
                })
                .transpose()?;
            // One scratch allocation serves every commitment, regardless of the reply length.
            let margin = commit
                .map(|_| -> Result<_, String> {
                    Ok((
                        m.buffer(32, true)?,
                        m.buffer(110 * 16, true)?,
                        m.buffer(4096 * 16, true)?,
                        m.buffer(16 * 80, true)?,
                        m.buffer(tiles * 64, true)?,
                        [m.buffer(GROUP * 64, true)?, m.buffer(GROUP * 64, true)?],
                        m.buffer(roots.len() * (1 + 48 + 47) * 16, false)?,
                    ))
                })
                .transpose()?;
            let rounding = commit
                .map(|_| -> Result<_, String> {
                    Ok((
                        m.buffer(k * (702464 + 1152 * time_bound), true)?,
                        m.buffer(k * 1024 * 21 * 16, true)?,
                        m.buffer(32, true)?,
                    ))
                })
                .transpose()?;
            let selector = commit
                .map(|_| m.buffer(k * (4128 + 16 * (45 + 2 * time_bound)) * 16, true))
                .transpose()?;
            let gate_basis = commit
                .map(|_| m.buffer(k * (3 * 3079 + 4) * 16, true))
                .transpose()?;
            let rms_rows = commit.map(|_| m.buffer(k * 35 * 16, false)).transpose()?;
            let mut slots = vec![u32::MAX; n];
            for (i, &position) in positions.iter().enumerate() {
                slots[position as usize] = i as u32;
            }
            let score_ranges = commit
                .map(|_| -> Result<_, String> {
                    Ok((m.upload(&slots)?, m.buffer(k * 16 * time_bound * 4, true)?))
                })
                .transpose()?;
            let saved_q = commit.map(|_| m.buffer(k * 2048 * 4, true)).transpose()?;
            let down_rem = commit.map(|_| buf(1024)).transpose()?;
            let pre_rotation = commit
                .map(|_| -> Result<_, String> { Ok([buf(2048)?, buf(1024)?]) })
                .transpose()?;
            let projected_q = commit.map(|_| m.buffer(k * 2048 * 4, true)).transpose()?;
            let projected_k = commit.map(|_| buf(1024)).transpose()?;
            let pv_stride = 318
                + 20 * (1 + *positions.iter().max().unwrap())
                    .next_power_of_two()
                    .ilog2() as usize;

            let exp_depth = 4 + 2 * time_bound.ilog2() as usize;
            let exp_stride = 6 * exp_depth + 20;
            let exp_address = commit
                .map(|_| -> Result<_, String> {
                    Ok((
                        m.buffer(k * 27 * exp_stride * 16, false)?,
                        m.buffer((81 + exp_depth + 2 * time_bound) * 16, true)?,
                        m.buffer(5 * (8 * time_bound * time_bound).div_ceil(512) * 16, true)?,
                    ))
                })
                .transpose()?;
            let exp_bins = commit
                .map(|_| m.buffer(16 * (8192 + time_bound) * 4, true))
                .transpose()?;
            let v_input = commit.map(|_| buf(1024)).transpose()?;
            let v_remainder = commit.map(|_| buf(1024)).transpose()?;
            let division = commit
                .map(|_| m.buffer(k * 72 * 135 * 16, true))
                .transpose()?;
            let pv = commit
                .map(|_| m.buffer(k * 16 * pv_stride * 16, false))
                .transpose()?;
            let input_rounds = 10 + time_bound.ilog2() as usize;
            let silu_fields = 37 + 6 * (input_rounds + 2) + 16;
            let input_stride = 7 * input_rounds
                + 4 * (input_rounds - 10)
                + 11
                + 27
                + 4 * (input_rounds + 2)
                + 3
                + 25
                + 25
                + 4 * (input_rounds - 10)
                + 9
                + 4 * input_rounds
                + 1
                + 8 * (input_rounds - 6)
                + 7
                + 22
                + 34
                + 6
                + 2 * (input_rounds + 1)
                + 2 * input_rounds
                + 4 * input_rounds
                + 8
                + 2 * (4 * (input_rounds - 10 + 4) + 9 + 4 * (input_rounds + 1) + 1)
                + 8
                + 2 * input_rounds
                + 4 * (input_rounds - 10)
                + 9
                + 4 * input_rounds
                + 1
                + 10
                + silu_fields;
            let input_records = commit
                .map(|_| m.buffer(k * 27 * input_stride * 16, false))
                .transpose()?;
            let down = commit
                .map(|_| -> Result<_, String> {
                    Ok((
                        m.buffer(16384.max(time_bound * 2048) * 16, true)?,
                        m.buffer(16384.max(time_bound * 1024) * 16, true)?,
                        m.buffer(14.max(input_rounds + 1) * 48, true)?,
                        m.buffer(16.max(2 * time_bound) * 32, true)?,
                        m.buffer(32, true)?,
                        m.buffer(k * 247 * 16, false)?,
                    ))
                })
                .transpose()?;
            let ids = m.buffer(k * 4, false)?;
            let commit_lookups = |e: Id, root_offsets: &[usize; 29], masks: &[u64]| unsafe {
                if let Some((keys, _, group)) = &silu_witness {
                    let stats = &row_tables.as_ref().unwrap().0;
                    for layer in 0..28 {
                        let counts = super::layer_groups(layer, live, live, masks[layer.min(26)]);
                        for j in 0..root_offsets[layer + 1] - root_offsets[layer] {
                            let mut first = j;
                            let kind = counts
                                .iter()
                                .position(|&n| {
                                    if first < n {
                                        true
                                    } else {
                                        first -= n;
                                        false
                                    }
                                })
                                .unwrap();
                            let gaps = gap_scratch.as_ref().unwrap();
                            if kind == 2 && first == 0 {
                                m.dispatch(
                                    e,
                                    197,
                                    &[
                                        (
                                            attention_archive.as_ref().unwrap(),
                                            layer * live * 3088 * 4,
                                        ),
                                        (gaps, 0),
                                    ],
                                    live as u32,
                                    16 * live,
                                );
                            }
                            m.dispatch(
                                e,
                                if kind >= 4 {
                                    201
                                } else if kind >= 2 {
                                    198
                                } else {
                                    190
                                },
                                &[
                                    if kind >= 4 {
                                        (
                                            norm_archive.as_ref().unwrap(),
                                            archive_slot(layer, kind) * live * 2056 * 4,
                                        )
                                    } else if kind >= 2 {
                                        (gaps, 0)
                                    } else {
                                        (keys, layer * live * 3072 * 4)
                                    },
                                    (&group.addresses, 0),
                                    (stats, (ROW_WORDS * live + layer) * 8),
                                ],
                                [
                                    (first * 47) as u32,
                                    live as u32,
                                    if kind >= 27 {
                                        3
                                    } else if kind >= 24 || layer == 27 && kind == 6 {
                                        2
                                    } else {
                                        (kind % 2) as u32
                                    },
                                ],
                                47 * 32,
                            );
                            group.key.record_commit(e, group)?;
                            m.dispatch(
                                e,
                                163,
                                &[
                                    (&group.root, 0),
                                    (
                                        stats,
                                        (ROW_WORDS * live + 27) * 8
                                            + (root_offsets[layer] + j) * 256,
                                    ),
                                ],
                                16u32,
                                1,
                            );
                        }
                    }
                }
                Ok(())
            };
            let stage = |e: Id, forward: bool, root_offsets: &[usize; 29]| unsafe {
                let run = |pipe, args: &[&Object], arg: u32, groups: usize| {
                    let bindings: Vec<_> = args.iter().map(|v| (*v, 0)).collect();
                    m.dispatch(e, pipe, &bindings, arg, groups)
                };
                let mm = |input: &Object,
                          w: &Object,
                          out: &Object,
                          rows: usize,
                          inner: u32,
                          cols: usize,
                          rem: Option<&Object>| {
                    m.dispatch(
                        e,
                        19,
                        &[
                            (input, 0),
                            (w, 0),
                            (out, 0),
                            (&error, 0),
                            (rem.unwrap_or(&att), 0),
                        ],
                        [
                            rows as u32,
                            inner,
                            cols as u32,
                            if rem.is_some() {
                                2
                            } else {
                                u32::from(cols == 151936)
                            },
                        ],
                        rows.div_ceil(8) * (cols / 16),
                    )
                };
                let norm = |input: &Object,
                            w: &Object,
                            out: &Object,
                            width: u32,
                            rows: usize,
                            record: u32,
                            table: Option<(usize, usize)>| {
                    let digits = rounding.as_ref().map(|r| &r.0).unwrap_or(out);
                    let records = rms_rows.as_ref().unwrap_or(out);
                    m.dispatch(
                        e,
                        18,
                        &[
                            (input, 0),
                            (w, 0),
                            (out, 0),
                            (&error, 0),
                            if record >= 5 {
                                let layer = table.unwrap().0 / 26;
                                (
                                    norm_archive.as_ref().unwrap(),
                                    (ARCHIVE_SLOTS * layer
                                        + if record == 5 {
                                            20
                                        } else if record == 6 {
                                            22
                                        } else {
                                            2
                                        })
                                        * live
                                        * 2056
                                        * 4,
                                )
                            } else if record == 3 {
                                (
                                    norm_archive.as_ref().unwrap(),
                                    (ARCHIVE_SLOTS * (table.unwrap().0 / 26)
                                        + usize::from(table.unwrap().0 % 26 == 25))
                                        * live
                                        * 2056
                                        * 4,
                                )
                            } else {
                                (
                                    digits,
                                    if record == 2 {
                                        k * 486400
                                    } else if record == 4 {
                                        k * 524288
                                    } else {
                                        0
                                    },
                                )
                            },
                            (records, 0),
                            row_tables
                                .as_ref()
                                .zip(table)
                                .map_or((out, 0), |((sums, _), (col, _))| (sums, col * live * 8)),
                            (score_ranges.as_ref().map_or(out, |v| &v.0), 0),
                        ],
                        [
                            width,
                            record,
                            if row_tables.is_some() {
                                table.map_or(0, |(_, heads)| (live * heads) as u32)
                            } else {
                                0
                            },
                        ],
                        rows,
                    );
                };

                let forward_block = |l: usize,
                                     n: usize,
                                     previous: Option<&BlockTrace>,
                                     scores: &Object,
                                     capture: bool| {
                    let w = &self.weights[3 + 11 * l..][..11];
                    let query = previous.map_or(&query, |p| &p.rotary[0]);
                    let key = previous.map_or(&key, |p| &p.rotary[1]);
                    let values = previous.map_or(&value, |v| &v.values);
                    let mid = previous.map_or(&mid, |v| &v.skip);
                    let gate = previous.map_or(&gate, |v| &v.gate);
                    let up = previous.map_or(&up, |v| &v.up);
                    let norm_input = if l == 27 {
                        v_input.as_ref().unwrap_or(&h)
                    } else {
                        previous.map_or(&h, |p| &p.normalized)
                    };
                    norm(
                        &residuals[l],
                        &w[0],
                        norm_input,
                        1024,
                        n,
                        3 * u32::from(commit.is_some() && capture && l > 0),
                        (capture && l > 0).then(|| (26 * (l - 1) + 25, 1)),
                    );
                    let archive_projection =
                        |kind: usize,
                         q: &Object,
                         rem: Option<&Object>,
                         stride: usize,
                         half: usize| {
                            if let Some(archive) = norm_archive.as_ref().filter(|_| capture) {
                                m.dispatch(
                                    e,
                                    204,
                                    &[
                                        (q, half * 4096),
                                        (rem.unwrap(), half * 4096),
                                        (archive, (ARCHIVE_SLOTS * l + kind) * live * 2056 * 4),
                                    ],
                                    stride as u32,
                                    live * 8,
                                );
                            }
                        };
                    for (side, (dst, weight, width, remainder)) in [
                        (
                            previous.map_or(query, |p| &p.projected[0]),
                            &w[1],
                            2048,
                            previous
                                .map(|p| &p.projection_rem[0])
                                .or((capture && commit.is_some() && l == 27).then_some(gate)),
                        ),
                        (
                            projected_k
                                .as_ref()
                                .filter(|_| l == 27)
                                .unwrap_or_else(|| previous.map_or(key, |p| &p.projected[1])),
                            &w[2],
                            1024,
                            previous.map(|p| &p.projection_rem[1]),
                        ),
                        (
                            values,
                            &w[3],
                            1024,
                            v_remainder
                                .as_ref()
                                .filter(|_| l == 27)
                                .or_else(|| previous.map(|p| &p.value_rem)),
                        ),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let remainder = remainder.or_else(|| up_rem.as_ref().filter(|_| capture));
                        mm(norm_input, weight, dst, n, 1024, width, remainder);
                        if side > 0 {
                            archive_projection(
                                if l == 27 { side - 1 } else { 3 + side },
                                dst,
                                remainder,
                                width,
                                0,
                            );
                        } else if l < 27 {
                            for half in 0..2 {
                                archive_projection(6 + half, dst, remainder, width, half);
                            }
                        }
                    }
                    if let Some(raw) = projected_q.as_ref().filter(|_| l == 27) {
                        run(25, &[query, &pos, raw], 2048, k * 16);
                        if capture {
                            m.dispatch(
                                e,
                                203,
                                &[
                                    (query, 0),
                                    (gate, 0),
                                    (&pos, 0),
                                    (&rounding.as_ref().unwrap().0, k * 600064),
                                ],
                                2048u32,
                                k * 16,
                            );
                        }
                    }
                    for (tensor, scale, heads) in [(query, &w[4], 16), (key, &w[5], 8)] {
                        let normalized = pre_rotation.as_ref().filter(|_| l == 27).map_or_else(
                            || previous.map_or(tensor, |p| &p.head_norm[usize::from(heads == 8)]),
                            |v| &v[usize::from(heads == 8)],
                        );
                        let raw = projected_k
                            .as_ref()
                            .filter(|_| l == 27 && heads == 8)
                            .unwrap_or_else(|| {
                                previous.map_or(tensor, |p| &p.projected[usize::from(heads == 8)])
                            });
                        norm(
                            raw,
                            scale,
                            normalized,
                            128,
                            n * heads,
                            if commit.is_some() && capture && l == 27 && heads == 8 {
                                7
                            } else if commit.is_some() && capture && l < 27 {
                                if heads == 16 {
                                    5
                                } else {
                                    6
                                }
                            } else {
                                4 * u32::from(commit.is_some() && capture && l == 27 && heads == 16)
                            },
                            (capture && (l < 27 || heads == 8)).then_some((
                                26 * l
                                    + if l == 27 {
                                        0
                                    } else if heads == 16 {
                                        1
                                    } else {
                                        17
                                    },
                                heads,
                            )),
                        );
                        let record = l == 27 && heads == 16 && capture && commit.is_some();
                        let inner = (l < 27 || heads == 8) && capture && commit.is_some();
                        m.dispatch(
                            e,
                            20,
                            &[
                                (normalized, 0),
                                (&rope, 0),
                                (&error, 0),
                                (tensor, 0),
                                score_ranges.as_ref().map_or((&pos, 0), |v| (&v.0, 0)),
                                if inner {
                                    (
                                        norm_archive.as_ref().unwrap(),
                                        (ARCHIVE_SLOTS * l
                                            + if l == 27 {
                                                3
                                            } else if heads == 16 {
                                                17
                                            } else {
                                                19
                                            })
                                            * live
                                            * 2056
                                            * 4,
                                    )
                                } else {
                                    rounding
                                        .as_ref()
                                        .filter(|_| record)
                                        .map_or((tensor, 0), |v| (&v.0, k * 651264))
                                },
                            ],
                            [
                                heads as u32,
                                u32::from(record) + 2 * u32::from(inner),
                                live as u32,
                                0,
                            ],
                            n * heads / 2,
                        );
                    }
                    if let Some(q) = saved_q.as_ref().filter(|_| l == 27) {
                        run(25, &[query, &pos, q], 2048, k * 16);
                    }
                    let ranges = score_ranges.as_ref().filter(|_| l == 27);
                    let (selected, remainders, bound) = ranges
                        .map_or((&pos, scores, 0), |(idx, rem)| {
                            (idx, rem, time_bound as u32)
                        });
                    m.dispatch(
                        e,
                        21,
                        &[
                            (query, 0),
                            (key, 0),
                            (scores, 0),
                            (&error, 0),
                            (selected, 0),
                            (remainders, 0),
                            (previous.map_or(&scores, |p| &p.qk_rem), 0),
                        ],
                        [
                            n as u32,
                            bound,
                            if previous.is_some() {
                                live.min(n) as u32
                            } else {
                                0
                            },
                            0,
                        ],
                        n * 16,
                    );
                    if let Some((digits, _, _)) = rounding.as_ref().filter(|_| l == 27) {
                        let (slots, rem) = score_ranges.as_ref().unwrap();
                        m.dispatch(
                            e,
                            200,
                            &[
                                (scores, 0),
                                (&pos, 0),
                                (slots, 0),
                                (rem, 0),
                                (digits, k * (702464 + 320 * time_bound)),
                            ],
                            [n as u32, time_bound as u32],
                            k * 16,
                        );
                        m.dispatch(
                            e,
                            112,
                            &[
                                (scores, 0),
                                (&pos, 0),
                                (digits, k * 702464),
                                (digits, k * (702464 + 64 * time_bound)),
                                (pv.as_ref().unwrap(), 0),
                            ],
                            [n as u32, time_bound as u32, pv_stride as u32],
                            k * 16,
                        );
                    }
                    let attention = previous.map_or(&att, |v| &v.attention);
                    let (keys, masses, numerators, count) = previous
                        .map_or((scores, scores, scores, 0), |p| {
                            (&p.keys, &p.masses, &p.numerators, live.min(n) as u32)
                        });
                    m.dispatch(
                        e,
                        22,
                        &[
                            (scores, 0),
                            (values, 0),
                            (&self.exp, 0),
                            (attention, 0),
                            (&error, 0),
                            (keys, 0),
                            (masses, 0),
                            (numerators, 0),
                            row_tables
                                .as_ref()
                                .filter(|_| capture && l < 27)
                                .map_or((scores, 0), |(stats, _)| {
                                    (stats, (NORM_ROWS + ATTENTION_WORDS * l) * live * 8)
                                }),
                            (query, 0),
                            (key, 0),
                            norm_archive
                                .as_ref()
                                .filter(|_| capture && l < 27)
                                .map_or((scores, 0), |a| {
                                    (a, archive_slot(l, 27) * live * 2056 * 4)
                                }),
                        ],
                        [
                            n as u32,
                            count,
                            if capture && l < 27 && row_tables.is_some() {
                                live as u32
                            } else {
                                0
                            },
                            if capture && l < 27 && row_tables.is_some() {
                                (2 * ((ROW_WORDS - NORM_ROWS - ATTENTION_WORDS * l) * live + l) + 1)
                                    as u32
                            } else {
                                0
                            },
                        ],
                        n * 16,
                    );
                    if capture && l < 27 {
                        if let Some(saved) = &attention_archive {
                            let stats = &row_tables.as_ref().unwrap().0;
                            m.dispatch(
                                e,
                                196,
                                &[
                                    (query, 0),
                                    (key, 0),
                                    (stats, (NORM_ROWS + ATTENTION_WORDS * l + 16) * live * 8),
                                    (saved, l * live * 3088 * 4),
                                ],
                                live as u32,
                                (live * 3088).div_ceil(128),
                            );
                        }
                    }
                    let o_rem = (l == 27 && commit.is_some())
                        .then_some(query)
                        .or_else(|| previous.map(|v| &v.attention_rem))
                        .or_else(|| up_rem.as_ref().filter(|_| capture));
                    mm(attention, &w[6], mid, n, 2048, 1024, o_rem);
                    if l < 27 {
                        archive_projection(2, mid, o_rem, 1024, 0);
                    }
                    run(23, &[mid, &residuals[l], mid, &error], 0, n * 8);
                    let post_norm = previous.map_or(&h, |v| &v.hidden);
                    norm(
                        mid,
                        &w[7],
                        post_norm,
                        1024,
                        n,
                        if commit.is_none() {
                            0
                        } else if l == 27 {
                            2
                        } else if capture {
                            3
                        } else {
                            0
                        },
                        (capture && l < 27).then_some((26 * l, 1)),
                    );
                    m.dispatch(
                        e,
                        81,
                        &[
                            (post_norm, 0),
                            (&w[8], 0),
                            (&w[9], 0),
                            (gate, 0),
                            (up, 0),
                            (
                                previous.map_or_else(|| up_rem.as_ref().unwrap_or(up), |v| &v.rem),
                                0,
                            ),
                            (&error, 0),
                        ],
                        [
                            n as u32,
                            1024,
                            3072,
                            if previous.is_some()
                                || capture && commit.is_some()
                                || l == 27 && commit.is_some()
                            {
                                2
                            } else {
                                0
                            },
                        ],
                        n.div_ceil(8) * 192,
                    );
                    if capture && l < 27 {
                        if let Some((keys, _, _)) = &silu_witness {
                            m.dispatch(
                                e,
                                189,
                                &[
                                    (gate, 0),
                                    (keys, l * live * 3072 * 4),
                                    (&row_tables.as_ref().unwrap().0, (ROW_WORDS * live + l) * 8),
                                ],
                                0u32,
                                live * 24,
                            );
                        }
                    }
                    let result = if l == 27 {
                        gate_output.as_ref().unwrap_or(gate)
                    } else {
                        previous.map_or_else(
                            || gate_output.as_ref().filter(|_| capture).unwrap_or(gate),
                            |v| &v.activated,
                        )
                    };
                    run(24, &[gate, up, &self.silu, &error, result], 0, n * 24);
                    if let Some(archive) = norm_archive.as_ref().filter(|_| capture && l < 27) {
                        m.dispatch(
                            e,
                            205,
                            &[
                                (gate, 0),
                                (up, 0),
                                (result, 0),
                                (&self.silu, 0),
                                (
                                    previous.map_or_else(|| up_rem.as_ref().unwrap(), |v| &v.rem),
                                    0,
                                ),
                                (archive, (ARCHIVE_SLOTS * l + 8) * live * 2056 * 4),
                            ],
                            live as u32,
                            live * 24,
                        );
                    }
                    let mlp_rem = down_rem
                        .as_ref()
                        .filter(|_| l == 27)
                        .or_else(|| previous.map(|v| &v.down_rem))
                        .or_else(|| up_rem.as_ref().filter(|_| capture));
                    mm(result, &w[10], &residuals[l + 1], n, 3072, 1024, mlp_rem);
                    if l < 27 {
                        archive_projection(3, &residuals[l + 1], mlp_rem, 1024, 0);
                    }
                    run(
                        23,
                        &[mid, &residuals[l + 1], &residuals[l + 1], &error],
                        0,
                        n * 8,
                    );
                };
                if forward {
                    run(17, &[&self.weights[0], &tok, &residuals[0]], 1024, n * 8);
                    if let Some((stats, _)) = &row_tables {
                        m.dispatch(e, 153, &[(stats, ROW_WORDS * live * 8)], 54u32, 1);
                    }
                    for l in 0..28 {
                        forward_block(l, n, previous.as_ref().filter(|_| l == 26), &scores, true);
                    }
                    if commit.is_some() {
                        return Ok(());
                    }
                }
                run(25, &[&residuals[28], &pos, &head], 1024, k * 8);
                norm(
                    &head,
                    &self.weights[1],
                    &head,
                    1024,
                    k,
                    u32::from(commit.is_some()),
                    None,
                );
                mm(&head, &self.weights[2], &logits, k, 1024, 151936, None);
                run(26, &[&logits, &ids, &scores_out], 151936, k);
                if let Some((digits, _, _)) = &rounding {
                    m.dispatch(
                        e,
                        110,
                        &[
                            (&scores, 0),
                            (&value, 0),
                            (&att, 0),
                            (&pos, 0),
                            (digits, k * 410624),
                        ],
                        n as u32,
                        k * 16,
                    );
                    run(
                        78,
                        &[
                            &residuals[28],
                            &mid,
                            down_rem.as_ref().unwrap(),
                            &pos,
                            digits,
                        ],
                        30,
                        k * 8,
                    );
                    run(78, &[&mid, &residuals[27], &query, &pos, digits], 55, k * 8);
                    m.dispatch(
                        e,
                        82,
                        &[
                            (&up, 0),
                            (up_rem.as_ref().unwrap(), 0),
                            (&pos, 0),
                            (digits, k * 158720),
                            (&gate, 0),
                            (&self.silu, 0),
                        ],
                        k as u32,
                        k * 24,
                    );
                    m.dispatch(
                        e,
                        80,
                        &[
                            (&gate, 0),
                            (&up, 0),
                            (gate_output.as_ref().unwrap(), 0),
                            (&self.silu, 0),
                            (&pos, 0),
                            (digits, k * 81920),
                        ],
                        0u32,
                        k * 24,
                    );
                }
                for (i, group) in roots.iter().enumerate() {
                    m.dispatch(
                        e,
                        27,
                        &[
                            (&logits, 0),
                            (&ids, 0),
                            (&scores_out, 0),
                            (&group.addresses, 0),
                            (&error, 0),
                            (&rounding.as_ref().unwrap().0, 0),
                        ],
                        [(i * GROUP) as u32, k as u32, 151936, time_bound as u32],
                        GROUP / 128,
                    );
                    group.key.record_commit(e, group)?;
                }
                if let Some((
                    chain,
                    points,
                    row_eq,
                    vocab_eq,
                    wtiles,
                    common,
                    partials,
                    claim,
                    a,
                    b,
                    messages,
                    parts,
                )) = &head_prover
                {
                    m.dispatch(
                        e,
                        44,
                        &[(chain, 0), (&ids, 0), (&scores_out, 0)],
                        [k as u32, 1],
                        1,
                    );
                    let (sums, leaves) = row_tables.as_ref().unwrap();
                    let row_words = super::stored_words(live, root_offsets);
                    let count = row_words.div_ceil(256);
                    m.dispatch(
                        e,
                        186,
                        &[(sums, 0), (leaves, 0)],
                        row_words as u32,
                        count.div_ceil(128),
                    );
                    m.dispatch(
                        e,
                        44,
                        &[(chain, 0), (leaves, 0), (leaves, 0)],
                        [(4 * count) as u32, 0],
                        1,
                    );
                    for g in &roots {
                        m.dispatch(
                            e,
                            44,
                            &[(chain, 0), (&g.root, 0), (&g.root, 0)],
                            [32u32, 0],
                            1,
                        );
                    }
                    m.dispatch(e, 45, &[(chain, 0), (points, 0)], (row_bits + 19) as u32, 1);
                    for (dst, offset, count) in [
                        (row_eq, 0, 1usize << row_bits),
                        (vocab_eq, row_bits * 16, 1 << 18),
                    ] {
                        m.dispatch(
                            e,
                            4,
                            &[(points, offset), (dst, 0)],
                            count as u32,
                            count.div_ceil(128),
                        );
                    }
                    let eta = (points, (row_bits + 18) * 16);
                    for (j, g) in roots.iter().enumerate() {
                        m.dispatch(
                            e,
                            46,
                            &[
                                (&g.addresses, 0),
                                (&ids, 0),
                                (&scores_out, 0),
                                (row_eq, 0),
                                (vocab_eq, 0),
                                eta,
                                (partials, j * tiles * 16),
                            ],
                            [GROUP as u32, (j * GROUP) as u32, k as u32],
                            tiles,
                        );
                    }
                    m.dispatch(
                        e,
                        49,
                        &[(partials, 0), (claim, 0)],
                        (roots.len() * tiles) as u32,
                        1,
                    );
                    m.dispatch(e, 44, &[(chain, 0), (claim, 0), (claim, 0)], [2u32, 0], 1);
                    m.dispatch(
                        e,
                        47,
                        &[(&self.weights[2], 0), (vocab_eq, 0), (wtiles, 0)],
                        151936u32,
                        tile_count * 8,
                    );
                    m.dispatch(
                        e,
                        7,
                        &[(wtiles, 0), (common, 0)],
                        [tile_count as u32, 1024u32],
                        8,
                    );
                    m.dispatch(
                        e,
                        48,
                        &[
                            (&head, 0),
                            (&self.weights[2], 0),
                            (&ids, 0),
                            (common, 0),
                            (row_eq, 0),
                            eta,
                            (a, 0),
                            (b, 0),
                        ],
                        k as u32,
                        domain / 128,
                    );
                    m.record_product(e, a, b, chain, messages, parts, domain as u32);
                    m.dispatch(
                        e,
                        4,
                        &[
                            (messages, domain.ilog2() as usize * 32 + row_bits * 16),
                            (common, 0),
                        ],
                        1024u32,
                        8,
                    );
                    m.dispatch(
                        e,
                        71,
                        &[
                            (&residuals[28], 0),
                            (&pos, 0),
                            (chain, 0),
                            (rms_rows.as_ref().unwrap(), 0),
                            (&head, 0),
                            (common, 0),
                            (&self.weights[1], 0),
                            (b, 16),
                        ],
                        0u32,
                        k,
                    );

                    let (_, weights, sealed) = rounding.as_ref().unwrap();
                    let rows = rms_rows.as_ref().unwrap();
                    m.dispatch(
                        e,
                        73,
                        &[(chain, 0), (rows, 0), (sealed, 0)],
                        [k as u32, 70, 48],
                        1,
                    );

                    let (ga, gb, dm, dp, dc, output) = down.as_ref().unwrap();
                    for (i, &pos) in positions.iter().enumerate() {
                        let offset = i * 247 * 16;
                        m.dispatch(e, 4, &[(rows, (i * 35 + 24) * 16), (common, 0)], 1024u32, 8);
                        // Both residual additions reduce to a rounded matrix product at the same point.
                        let project_residual =
                            |skip: &Object,
                             remainder: &Object,
                             factors: &Object,
                             matrix: &Object,
                             width: u32,
                             record: usize| {
                                let domain = width.next_power_of_two();
                                let rounds = domain.ilog2();
                                m.dispatch(
                                    e,
                                    75,
                                    &[
                                        (common, 0),
                                        (skip, 0),
                                        (remainder, 0),
                                        if record == 0 {
                                            (sealed, 0)
                                        } else {
                                            (output, offset + 245 * 16)
                                        },
                                        (dc, 0),
                                        (output, offset),
                                    ],
                                    [i as u32, pos, record as u32, 0],
                                    1,
                                );
                                let groups = width as usize / 128;
                                m.dispatch(
                                    e,
                                    6,
                                    &[(matrix, 0), (common, 0), (wtiles, 0)],
                                    [1024, width],
                                    32 * groups,
                                );
                                m.dispatch(e, 7, &[(wtiles, 0), (gb, 0)], [32, width], groups);
                                m.dispatch(
                                    e,
                                    76,
                                    &[(factors, 0), (ga, 0), (gb, 0)],
                                    [pos, width],
                                    domain as usize / 128,
                                );
                                m.record_product(e, ga, gb, dc, dm, dp, domain);
                                m.dispatch(
                                    e,
                                    77,
                                    &[(dm, 0), (ga, 0), (output, offset + record * 16)],
                                    rounds,
                                    1,
                                );
                            };
                        let gated = gate_output.as_ref().unwrap();
                        project_residual(
                            &mid,
                            down_rem.as_ref().unwrap(),
                            gated,
                            self.weights.last().unwrap(),
                            3072,
                            0,
                        );
                        m.dispatch(e, 4, &[(dm, 12 * 32), (wtiles, 0)], 4096u32, 32);
                        m.dispatch(
                            e,
                            79,
                            &[
                                (&gate, 0),
                                (&up, 0),
                                (gated, 0),
                                (&self.silu, 0),
                                (wtiles, 0),
                                (ga, 0),
                                (gb, 0),
                                (dc, 0),
                                (output, offset),
                                (gate_basis.as_ref().unwrap(), i * 3079 * 16),
                                (dm, 12 * 32),
                                (dc, 0),
                            ],
                            pos,
                            1,
                        );
                        m.dispatch(e, 4, &[(dm, 12 * 32), (wtiles, 0)], 4096u32, 32);
                        m.dispatch(
                            e,
                            83,
                            &[
                                (wtiles, 0),
                                (up_rem.as_ref().unwrap(), 0),
                                (&h, 0),
                                (ga, 0),
                                (dc, 0),
                                (output, offset),
                                (gate_basis.as_ref().unwrap(), (k + i) * 3079 * 16),
                                (&gate, 0),
                            ],
                            [pos, k as u32],
                            1,
                        );
                        let up_tiles = 4096 * 16;
                        let gate_tiles = up_tiles + 96 * 1024 * 16;
                        for (weight, offset) in [(2, up_tiles), (3, gate_tiles)] {
                            m.dispatch(
                                e,
                                6,
                                &[
                                    (&self.weights[self.weights.len() - weight], 0),
                                    (wtiles, 0),
                                    (wtiles, offset),
                                ],
                                [3072u32, 1024],
                                96 * 8,
                            );
                        }
                        m.dispatch(
                            e,
                            85,
                            &[(wtiles, up_tiles), (wtiles, gate_tiles), (dc, 0), (gb, 0)],
                            [96u32, 1024],
                            8,
                        );
                        m.record_product(e, ga, gb, dc, dm, dp, 1024);
                        m.dispatch(e, 84, &[(dm, 0), (ga, 0), (output, offset)], 0u32, 1);
                        m.dispatch(
                            e,
                            129,
                            &[
                                (&mid, pos as usize * 1024 * 4),
                                (&h, pos as usize * 1024 * 4),
                                (&self.weights[self.weights.len() - 4], 0),
                                (common, 0),
                                (dm, 10 * 32),
                                (dc, 0),
                                (output, offset),
                                (gb, 0),
                                (division.as_ref().unwrap(), (16 * k + 8 * i) * 135 * 16),
                            ],
                            0u32,
                            1,
                        );
                        let bins = 4096 * 16;
                        let links = bins + 16384 * 4;
                        let mixers = links + 3072 * 4;
                        m.dispatch(e, 86, &[(wtiles, bins)], 0u32, 128);
                        m.dispatch(
                            e,
                            87,
                            &[
                                (&gate, 0),
                                (&self.silu, 0),
                                (wtiles, 0),
                                (wtiles, bins),
                                (wtiles, links),
                                (output, offset),
                                (dc, 0),
                            ],
                            pos,
                            1,
                        );
                        m.dispatch(e, 45, &[(dc, 0), (wtiles, mixers)], 4u32, 1);
                        m.dispatch(
                            e,
                            88,
                            &[
                                (wtiles, bins),
                                (wtiles, links),
                                (wtiles, 0),
                                (wtiles, mixers),
                                (&self.silu, 0),
                                (ga, 0),
                                (gb, 0),
                            ],
                            0u32,
                            128,
                        );
                        m.record_product(e, ga, gb, dc, dm, dp, 16384);
                        m.dispatch(e, 89, &[(dm, 0), (ga, 0), (output, offset)], 0u32, 1);
                        let meta = selector.as_ref().unwrap();
                        let base = i * 4128 * 16;
                        let scratch = 32768 * 16;
                        m.dispatch(
                            e,
                            90,
                            &[
                                (&gate, 0),
                                (wtiles, 0),
                                (dm, 14 * 32),
                                (wtiles, scratch),
                                (meta, base),
                                (dc, 0),
                                (output, offset),
                            ],
                            pos,
                            1,
                        );
                        m.dispatch(
                            e,
                            91,
                            &[
                                (wtiles, scratch),
                                (dc, 0),
                                (output, offset),
                                (meta, base + 4112 * 16),
                            ],
                            0u32,
                            1,
                        );
                        m.dispatch(
                            e,
                            4,
                            &[(meta, base + 4112 * 16), (meta, base + 16 * 16)],
                            4096u32,
                            32,
                        );
                        m.dispatch(
                            e,
                            4,
                            &[(output, offset + 235 * 16), (common, 0)],
                            1024u32,
                            8,
                        );
                        project_residual(
                            &residuals[27],
                            &query,
                            &att,
                            &self.weights[self.weights.len() - 5],
                            2048,
                            187,
                        );
                        let time = (pos + 1).next_power_of_two();
                        m.dispatch(e, 4, &[(dm, (22 + 4) * 16), (common, 0)], 128u32, 1);
                        m.dispatch(
                            e,
                            105,
                            &[(&scores, 0), (&value, 0), (common, 0), (wtiles, 0)],
                            [n as u32, pos, time],
                            time as usize * 8,
                        );
                        m.dispatch(
                            e,
                            106,
                            &[
                                (wtiles, 0),
                                (&att, 0),
                                (common, 0),
                                (dc, 0),
                                (output, offset + 211 * 16),
                                (pv.as_ref().unwrap(), i * 16 * pv_stride * 16),
                                (division.as_ref().unwrap(), i * 16 * 135 * 16),
                            ],
                            [pos, time, pv_stride as u32],
                            16,
                        );
                        let row = (pv.as_ref().unwrap(), i * 16 * pv_stride * 16);
                        let basis = (wtiles, 0);
                        let work = (wtiles, time as usize * 16 * 16);
                        let partial = (wtiles, work.1 + 16 * 1024 * 32);
                        m.dispatch(
                            e,
                            107,
                            &[row, basis],
                            [time, pv_stride as u32],
                            (time as usize * 16).div_ceil(128),
                        );
                        m.dispatch(
                            e,
                            108,
                            &[
                                (v_input.as_ref().unwrap(), 0),
                                (v_remainder.as_ref().unwrap(), 0),
                                (&self.weights[self.weights.len() - 8], 0),
                                basis,
                                (common, 0),
                                work,
                                partial,
                            ],
                            [pos, time],
                            128,
                        );
                        m.dispatch(e, 109, &[work, partial, row], [time, pv_stride as u32], 16);
                        let keys = (
                            &rounding.as_ref().unwrap().0,
                            k * 702464 + i * 64 * time_bound,
                        );
                        let key_meta = (meta, (k * 4128 + i * 16 * (45 + 2 * time_bound)) * 16);
                        let bins = exp_bins.as_ref().unwrap();
                        let links = (bins, 16 * 8192 * 4);
                        m.dispatch(e, 86, &[(bins, 0)], 0u32, 16 * 8192 / 128);
                        m.dispatch(
                            e,
                            113,
                            &[keys, (bins, 0), links],
                            [time_bound as u32, pos, time],
                            (16 * time as usize).div_ceil(128),
                        );
                        let gaps = (
                            &rounding.as_ref().unwrap().0,
                            k * (702464 + 64 * time_bound) + i * 256 * time_bound,
                        );
                        m.dispatch(
                            e,
                            118,
                            &[keys, gaps, basis, row],
                            [time_bound as u32, pos, time, pv_stride as u32],
                            16,
                        );
                        m.dispatch(
                            e,
                            114,
                            &[(bins, 0), links, basis, (&self.exp, 0), work, row],
                            [time, pv_stride as u32],
                            16 * 8192 / 128,
                        );
                        m.dispatch(e, 115, &[work, row], [time, pv_stride as u32], 16);
                        m.dispatch(
                            e,
                            116,
                            &[keys, basis, row, work, key_meta],
                            [time_bound as u32, pos, time, pv_stride as u32],
                            16,
                        );
                        m.dispatch(
                            e,
                            119,
                            &[
                                (saved_q.as_ref().unwrap(), i * 2048 * 4),
                                (&key, 0),
                                basis,
                                row,
                                work,
                                (
                                    &score_ranges.as_ref().unwrap().1,
                                    slots[pos as usize] as usize * 16 * time_bound * 4,
                                ),
                                key_meta,
                            ],
                            [pos, time, pv_stride as u32, time_bound as u32],
                            16,
                        );
                        let normalized = pre_rotation.as_ref().unwrap();
                        for h in 0..16 {
                            let rec = (row.0, row.1 + h * pv_stride * 16);
                            for (is_key, len, input, rotated, stride) in [
                                (0u32, 1u32, &normalized[0], &query, 2048usize),
                                (1, time, &normalized[1], &key, 1024usize),
                            ] {
                                let first = if is_key == 0 {
                                    pos as usize * stride + h * 128
                                } else {
                                    h / 2 * 128
                                };
                                let rotated = if is_key == 0 {
                                    (saved_q.as_ref().unwrap(), (i * 2048 + h * 128) * 4)
                                } else {
                                    (rotated, first * 4)
                                };
                                let sums = (wtiles, work.1 + len as usize * 128 * 32);
                                m.dispatch(
                                    e,
                                    120,
                                    &[
                                        (input, first * 4),
                                        rotated,
                                        (&rope, 0),
                                        (basis.0, basis.1 + h * time as usize * 16),
                                        rec,
                                        work,
                                        sums,
                                    ],
                                    [pos, time, is_key, len],
                                    len as usize,
                                );
                                m.dispatch(e, 121, &[work, sums, rec], [time, is_key, len], 1);
                            }
                            let tail = self.weights.len();
                            m.dispatch(
                                e,
                                122,
                                &[
                                    (projected_q.as_ref().unwrap(), (i * 2048 + h * 128) * 4),
                                    (&normalized[0], (pos as usize * 2048 + h * 128) * 4),
                                    (&self.weights[tail - 7], 0),
                                    rec,
                                    work,
                                    (division.as_ref().unwrap(), (24 * k + 16 * i + h) * 135 * 16),
                                    (rec.0, rec.1 + (pv_stride - 28) * 16),
                                    (division.as_ref().unwrap(), (56 * k + 16 * i + h) * 135 * 16),
                                ],
                                time,
                                1,
                            );
                            let raw_k = (projected_k.as_ref().unwrap(), h / 2 * 128 * 4);
                            let kn = (&self.weights[tail - 6], 0);
                            let k_basis = (wtiles, work.1 + 1024 * 32);
                            for side in 0..2 {
                                if side == 1 {
                                    m.dispatch(
                                        e,
                                        125,
                                        &[
                                            raw_k,
                                            (&normalized[1], h / 2 * 128 * 4),
                                            kn,
                                            (
                                                rec.0,
                                                rec.1 + 16 * (194 + 11 * time.ilog2() as usize),
                                            ),
                                            work,
                                        ],
                                        [pos, time, 128, 1024],
                                        time as usize,
                                    );
                                    m.dispatch(e, 126, &[work, rec], time, 1);
                                    m.dispatch(
                                        e,
                                        127,
                                        &[raw_k, kn, rec, work],
                                        [pos, time],
                                        time as usize,
                                    );
                                    m.dispatch(e, 128, &[work, rec], time, 1);
                                    let coords =
                                        (rec.0, rec.1 + 16 * (231 + 19 * time.ilog2() as usize));
                                    m.dispatch(
                                        e,
                                        4,
                                        &[coords, k_basis],
                                        time,
                                        (time as usize).div_ceil(128),
                                    );
                                }
                                let (input, weights, head) = if side == 0 {
                                    (pos as usize * 1024 * 4, tail - 10, h)
                                } else {
                                    (0, tail - 9, h / 2)
                                };
                                m.dispatch(
                                    e,
                                    123,
                                    &[
                                        (v_input.as_ref().unwrap(), input),
                                        (&self.weights[weights], head * 128 * 1024 * 2),
                                        rec,
                                        work,
                                        k_basis,
                                    ],
                                    [time, side, pos],
                                    8,
                                );
                                m.dispatch(
                                    e,
                                    124,
                                    &[
                                        rec,
                                        work,
                                        (
                                            division.as_ref().unwrap(),
                                            (40 * k + 16 * i + h) * 135 * 16,
                                        ),
                                        (rec.0, rec.1 + (pv_stride - 18) * 16),
                                    ],
                                    [time, side],
                                    1,
                                );
                            }
                            let r = time.ilog2() as usize;
                            for (kind, channel) in [
                                (0, (rec.0, rec.1 + 16 * (231 + 20 * r))),
                                (1, (dm, 26 * 16)),
                                (2, (rec.0, rec.1 + 16 * (194 + 12 * r))),
                                (3, (rec.0, rec.1 + 16 * (101 + 9 * r))),
                            ] {
                                m.dispatch(
                                    e,
                                    202,
                                    &[
                                        channel,
                                        (
                                            &silu_witness.as_ref().unwrap().1,
                                            lookup_point_offset(i, 27, 4 * h + kind),
                                        ),
                                    ],
                                    8 + h as u32 / 2,
                                    1,
                                );
                            }
                        }
                        let nrounds = (time.ilog2() + 10) as usize;
                        m.dispatch(
                            e,
                            130,
                            &[row, (dc, 0), (wtiles, 0)],
                            [time, pv_stride as u32],
                            1,
                        );
                        m.dispatch(
                            e,
                            131,
                            &[row, (wtiles, 0)],
                            [time, pv_stride as u32, pos],
                            (48 * (time as usize + 1024)).div_ceil(128),
                        );
                        m.dispatch(
                            e,
                            132,
                            &[
                                (v_input.as_ref().unwrap(), 0),
                                (wtiles, 0),
                                (ga, 0),
                                (gb, 0),
                            ],
                            [time, pos],
                            time as usize * 8,
                        );
                        m.record_product(e, ga, gb, dc, dm, dp, 1024 * time);
                        m.dispatch(
                            e,
                            133,
                            &[
                                (dm, 0),
                                (ga, 0),
                                (input_records.as_ref().unwrap(), i * 27 * input_stride * 16),
                            ],
                            nrounds as u32,
                            1,
                        );
                        let t = time.ilog2() as usize;

                        let mut prior = None;
                        for layer in (0..27).rev() {
                            let rec = |j: usize| {
                                (
                                    input_records.as_ref().unwrap(),
                                    ((i * 27 + 26 - layer) * input_stride + j) * 16,
                                )
                            };
                            let value = 3 * nrounds;
                            let record_norm =
                                |raw: &Object,
                                 normalized: &Object,
                                 norm_weight: &Object,
                                 coords: (&Object, usize),
                                 value: usize,
                                 skip_channel: (&Object, usize),
                                 skip_time: (&Object, usize),
                                 weighted: u32,
                                 stats: usize,
                                 rows: u32,
                                 live_rows: u32,
                                 width: u32| {
                                    let t = rows.ilog2() as usize;
                                    let nrounds = t + width.ilog2() as usize;
                                    let square = stats + 4 * t + 9;
                                    m.dispatch(
                                        e,
                                        125,
                                        &[
                                            (raw, 0),
                                            (normalized, 0),
                                            (norm_weight, 0),
                                            coords,
                                            (wtiles, 0),
                                        ],
                                        [live_rows - 1, rows, width, width],
                                        rows as usize,
                                    );
                                    m.dispatch(
                                        e,
                                        134,
                                        &[(wtiles, 0), rec(stats), (dc, 0), rec(value)],
                                        [rows, width],
                                        1,
                                    );
                                    m.dispatch(
                                        e,
                                        135,
                                        &[
                                            (raw, 0),
                                            (norm_weight, 0),
                                            coords,
                                            rec(stats),
                                            skip_channel,
                                            skip_time,
                                            (wtiles, 0),
                                        ],
                                        [live_rows - 1, rows, weighted, width],
                                        (rows * width / 128) as usize,
                                    );
                                    for rd in 0..nrounds {
                                        let pairs = (width * rows) >> (rd + 1);
                                        let groups = pairs.div_ceil(512);
                                        let point = rec(square + 3 * nrounds + 1 + rd);
                                        if pairs <= 128 {
                                            m.dispatch(
                                                e,
                                                207,
                                                &[
                                                    (wtiles, 0),
                                                    rec(square + 3 * rd),
                                                    (dc, 0),
                                                    point,
                                                    rec(square + 3 * nrounds),
                                                ],
                                                pairs,
                                                1,
                                            );
                                            break;
                                        }
                                        m.dispatch(
                                            e,
                                            136,
                                            &[(wtiles, 0), (ga, 0)],
                                            pairs,
                                            groups as usize,
                                        );
                                        m.dispatch(
                                            e,
                                            57,
                                            &[(ga, 0), rec(square + 3 * rd), (dc, 0), point],
                                            groups,
                                            1,
                                        );
                                        m.dispatch(
                                            e,
                                            137,
                                            &[(wtiles, 0), point, rec(square + 3 * nrounds)],
                                            pairs,
                                            pairs.div_ceil(128) as usize,
                                        );
                                    }
                                    square
                                };
                            let square = if let Some((old, byte)) = prior {
                                let square = value + 1 + 4 * t + 9;
                                m.dispatch(
                                    e,
                                    163,
                                    &[(old, byte), rec(square + 3 * nrounds)],
                                    (1 + nrounds) as u32,
                                    1,
                                );
                                square
                            } else {
                                m.dispatch(
                                    e,
                                    202,
                                    &[
                                        (dm, (2 * nrounds + t) * 16),
                                        (
                                            &silu_witness.as_ref().unwrap().1,
                                            lookup_point_offset(i, 26, 5),
                                        ),
                                    ],
                                    0u32,
                                    1,
                                );
                                record_norm(
                                    &residuals[27],
                                    v_input.as_ref().unwrap(),
                                    &self.weights[self.weights.len() - 11],
                                    (dm, 2 * nrounds * 16),
                                    value,
                                    (output, offset + 235 * 16),
                                    (dm, 0),
                                    0,
                                    value + 1,
                                    time,
                                    pos + 1,
                                    1024,
                                )
                            };
                            let projection = square + 4 * nrounds + 1;
                            if layer != 26 || i != 0 {
                                forward_block(
                                    layer,
                                    (pos + 1) as usize,
                                    previous.as_ref(),
                                    wtiles,
                                    false,
                                );
                            }
                            let w = &self.weights[3 + 11 * layer..][..11];
                            let BlockTrace {
                                rotary,
                                head_norm,
                                projected,
                                projection_rem,
                                qk_rem,
                                keys,
                                masses,
                                numerators,
                                values,
                                value_rem,
                                normalized: block_input,
                                attention,
                                attention_rem,
                                skip: mid,
                                activated,
                                down_rem: rem,
                                gate: g,
                                up: u,
                                hidden,
                                rem: dual_rem,
                            } = previous.as_ref().unwrap();
                            let time_point = square + 3 * nrounds + 1;
                            let live = pos + 1;
                            let project =
                                |mid: &Object,
                                 rem: &Object,
                                 activated: &Object,
                                 matrix: &Object,
                                 width: u32,
                                 time_point: usize,
                                 projection: usize| {
                                    let kind = if width == 2048 { 6 } else { 7 };
                                    m.dispatch(
                                        e,
                                        202,
                                        &[
                                            rec(time_point + t),
                                            (
                                                &silu_witness.as_ref().unwrap().1,
                                                lookup_point_offset(i, layer, kind),
                                            ),
                                        ],
                                        0u32,
                                        1,
                                    );
                                    let groups = (width / 128) as usize;
                                    let te = (ga, 4096 * 16);
                                    m.dispatch(
                                        e,
                                        4,
                                        &[rec(time_point), te],
                                        time,
                                        time.div_ceil(128) as usize,
                                    );
                                    m.dispatch(
                                        e,
                                        4,
                                        &[rec(time_point + t), (common, 0)],
                                        1024u32,
                                        8,
                                    );

                                    m.dispatch(
                                        e,
                                        138,
                                        &[(mid, 0), (rem, 0), te, (common, 0), (wtiles, 0)],
                                        live,
                                        live as usize,
                                    );
                                    m.dispatch(
                                        e,
                                        139,
                                        &[
                                            (wtiles, 0),
                                            (dc, 0),
                                            rec(time_point - 1),
                                            rec(projection),
                                            (ga, 0),
                                            (gb, 0),
                                        ],
                                        live,
                                        1,
                                    );
                                    m.dispatch(
                                        e,
                                        5,
                                        &[(activated, 0), te, (wtiles, 0)],
                                        [live, width],
                                        live.div_ceil(32) as usize * groups,
                                    );
                                    m.dispatch(
                                        e,
                                        7,
                                        &[(wtiles, 0), (ga, 0)],
                                        [live.div_ceil(32), width],
                                        groups,
                                    );
                                    m.dispatch(
                                        e,
                                        6,
                                        &[(matrix, 0), (common, 0), (wtiles, 0)],
                                        [1024u32, width],
                                        32 * groups,
                                    );
                                    m.dispatch(
                                        e,
                                        7,
                                        &[(wtiles, 0), (gb, 0)],
                                        [32u32, width],
                                        groups,
                                    );
                                    m.record_product(
                                        e,
                                        ga,
                                        gb,
                                        dc,
                                        dm,
                                        dp,
                                        width.next_power_of_two(),
                                    );
                                    m.dispatch(
                                        e,
                                        77,
                                        &[(dm, 0), (ga, 0), rec(projection)],
                                        width.next_power_of_two().ilog2(),
                                        1,
                                    );
                                };
                            let rounding_points = |kind, groups, channel| {
                                m.dispatch(
                                    e,
                                    202,
                                    &[
                                        channel,
                                        (
                                            &silu_witness.as_ref().unwrap().1,
                                            lookup_point_offset(i, layer, kind),
                                        ),
                                    ],
                                    0u32,
                                    groups,
                                );
                            };
                            project(mid, rem, activated, &w[10], 3072, time_point, projection);
                            rounding_points(18, 3, (dm, 26 * 16));
                            let gate = projection + 27;
                            let depth = t + 12;
                            for rd in 0..depth {
                                let timebits = t.saturating_sub(rd + 1);
                                let cbits = (depth - rd - 1).min(12);
                                let tc = rec(time_point + (rd + 1).min(t));
                                let cc = (dm, (24 + 12 - cbits) * 16);
                                let original = if rd < t {
                                    rec(time_point + rd)
                                } else {
                                    (dm, (24 + rd - t) * 16)
                                };
                                let nt = 1u32 << timebits;
                                let nc = 1u32 << cbits;
                                let pairs = nt * nc;
                                let groups = pairs.div_ceil(512);
                                let tb = (gb, 0);
                                let cb = (gb, time as usize * 16);
                                m.dispatch(e, 4, &[tc, tb], nt, nt.div_ceil(128) as usize);
                                m.dispatch(e, 4, &[cc, cb], nc, nc.div_ceil(128) as usize);
                                m.dispatch(
                                    e,
                                    140,
                                    &[
                                        (g, 0),
                                        (u, 0),
                                        (activated, 0),
                                        (&self.silu, 0),
                                        (wtiles, 0),
                                        tb,
                                        cb,
                                        original,
                                        (ga, 0),
                                    ],
                                    [pairs, live, nc, u32::from(rd == 0)],
                                    groups as usize,
                                );
                                if rd == 0 {
                                    m.dispatch(
                                        e,
                                        141,
                                        &[(ga, 0), rec(gate - 1), (dc, 0)],
                                        groups,
                                        1,
                                    );
                                }
                                let pt = rec(gate + 1 + 3 * depth + rd);
                                m.dispatch(
                                    e,
                                    57,
                                    &[(ga, 0), rec(gate + 1 + 3 * rd), (dc, 0), pt],
                                    groups,
                                    1,
                                );
                                m.dispatch(
                                    e,
                                    142,
                                    &[
                                        (g, 0),
                                        (u, 0),
                                        (activated, 0),
                                        (&self.silu, 0),
                                        (wtiles, 0),
                                        pt,
                                        rec(gate + 1 + 4 * depth),
                                    ],
                                    [pairs, live, u32::from(rd == 0)],
                                    pairs.div_ceil(128) as usize,
                                );
                            }
                            let factor = gate + 1 + 4 * depth;
                            let coord = gate + 1 + 3 * depth;
                            rounding_points(12, 6, rec(coord + t + 2));
                            let te = (ga, 4096 * 16);
                            m.dispatch(e, 4, &[rec(coord), te], time, time.div_ceil(128) as usize);
                            m.dispatch(e, 4, &[rec(coord + t), (gb, 0)], 4096u32, 32);
                            let groups = live * 24;
                            m.dispatch(
                                e,
                                143,
                                &[(g, 0), (dual_rem, 0), te, (gb, 0), (wtiles, 0)],
                                live,
                                groups as usize,
                            );
                            m.dispatch(e, 144, &[(wtiles, 0), rec(factor), (dc, 0)], groups, 1);
                            m.dispatch(
                                e,
                                5,
                                &[(hidden, 0), te, (wtiles, 0)],
                                [live, 1024],
                                live.div_ceil(32) as usize * 8,
                            );
                            m.dispatch(e, 7, &[(wtiles, 0), (ga, 0)], [live.div_ceil(32), 1024], 8);

                            for (idx, dst) in [(8, (common, 0)), (9, (ga, 1024 * 16))] {
                                m.dispatch(
                                    e,
                                    6,
                                    &[(&w[idx], 0), (gb, 0), (wtiles, 0)],
                                    [3072u32, 1024],
                                    96 * 8,
                                );
                                m.dispatch(e, 7, &[(wtiles, 0), dst], [96u32, 1024], 8);
                            }
                            m.dispatch(
                                e,
                                145,
                                &[(common, 0), (ga, 1024 * 16), rec(factor + 5), (gb, 0)],
                                0u32,
                                8,
                            );
                            m.record_product(e, ga, gb, dc, dm, dp, 1024);
                            m.dispatch(e, 77, &[(dm, 0), (ga, 0), rec(factor + 4)], 10u32, 1);
                            let joined = (ga, 4096 * 16);
                            m.dispatch(e, 146, &[rec(coord), (dm, 20 * 16), joined], t as u32, 1);
                            m.dispatch(
                                e,
                                202,
                                &[
                                    (dm, 20 * 16),
                                    (
                                        &silu_witness.as_ref().unwrap().1,
                                        lookup_point_offset(i, layer, 4),
                                    ),
                                ],
                                0u32,
                                1,
                            );
                            let post_square = record_norm(
                                mid,
                                hidden,
                                &w[7],
                                joined,
                                factor + 26,
                                rec(time_point + t),
                                rec(time_point),
                                1,
                                factor + 27,
                                time,
                                live,
                                1024,
                            );
                            project(
                                &residuals[layer],
                                attention_rem,
                                attention,
                                &w[6],
                                2048,
                                post_square + 3 * nrounds + 1,
                                post_square + 4 * nrounds + 1,
                            );
                            let ot = post_square + 3 * nrounds + 1;
                            let head = (dm, 22 * 16);
                            m.dispatch(
                                e,
                                202,
                                &[
                                    (dm, 26 * 16),
                                    (
                                        &silu_witness.as_ref().unwrap().1,
                                        lookup_point_offset(i, layer, 27),
                                    ),
                                ],
                                7u32,
                                2,
                            );
                            let division = post_square + 4 * nrounds + 1 + 25;
                            let depth = t + 4;
                            m.dispatch(
                                e,
                                147,
                                &[
                                    (numerators, 0),
                                    (masses, 0),
                                    (attention, 0),
                                    rec(ot),
                                    head,
                                    (wtiles, 0),
                                ],
                                [live, time],
                                time as usize * 16,
                            );
                            m.dispatch(e, 148, &[(wtiles, 0), rec(division - 1), (dc, 0)], time, 1);
                            m.dispatch(
                                e,
                                4,
                                &[rec(division + 3 * depth), (ga, 0)],
                                time,
                                time.div_ceil(128) as usize,
                            );
                            m.dispatch(e, 4, &[(dm, 26 * 16), (common, 0)], 128u32, 1);
                            m.dispatch(
                                e,
                                149,
                                &[
                                    (keys, 0),
                                    (&self.exp, 0),
                                    (values, 0),
                                    (ga, 0),
                                    (common, 0),
                                    rec(division),
                                    (wtiles, 0),
                                ],
                                [live, time],
                                (time as usize * 16).div_ceil(128),
                            );
                            m.dispatch(e, 150, &[(wtiles, 0), rec(division), (dc, 0)], time, 1);
                            let pv = division + 4 * depth + 5;
                            let pt = pv + 3 * depth;
                            let factors = pv + 4 * depth;
                            let te = (ga, 4096 * 16);
                            m.dispatch(e, 4, &[rec(pt + 4), te], time, time.div_ceil(128) as usize);
                            m.dispatch(e, 163, &[rec(pt), (gb, 0)], 3u32, 1);
                            m.dispatch(e, 163, &[(dm, 26 * 16), (gb, 3 * 16)], 7u32, 1);
                            m.dispatch(
                                e,
                                202,
                                &[
                                    (gb, 0),
                                    (
                                        &silu_witness.as_ref().unwrap().1,
                                        lookup_point_offset(i, layer, 9),
                                    ),
                                ],
                                0u32,
                                1,
                            );
                            m.dispatch(e, 151, &[rec(pt), (dm, 26 * 16), (common, 0)], 0u32, 8);
                            let contract = |matrix: &Object, out: &Object| {
                                m.dispatch(
                                    e,
                                    5,
                                    &[(matrix, 0), te, (wtiles, 0)],
                                    [live, 1024],
                                    live.div_ceil(32) as usize * 8,
                                );
                                m.dispatch(
                                    e,
                                    7,
                                    &[(wtiles, 0), (out, 0)],
                                    [live.div_ceil(32), 1024],
                                    8,
                                );
                            };
                            contract(value_rem, gb);
                            m.dispatch(
                                e,
                                152,
                                &[(common, 0), (gb, 0), rec(factors), (dc, 0)],
                                0u32,
                                1,
                            );
                            contract(block_input, ga);
                            m.dispatch(
                                e,
                                6,
                                &[(&w[3], 0), (common, 0), (wtiles, 0)],
                                [1024u32, 1024],
                                32 * 8,
                            );
                            m.dispatch(e, 7, &[(wtiles, 0), (gb, 0)], [32u32, 1024], 8);
                            m.record_product(e, ga, gb, dc, dm, dp, 1024);
                            m.dispatch(e, 77, &[(dm, 0), (ga, 0), rec(factors + 1)], 10u32, 1);
                            let vcoords = rec(input_stride - 10);
                            m.dispatch(e, 163, &[(dm, 20 * 16), vcoords], 10u32, 1);
                            let ex = factors + 24;
                            let bins = 16u32 * 4097 * 8;
                            let rows = (wtiles, bins as usize * 4);
                            m.dispatch(
                                e,
                                4,
                                &[rec(division + 3 * depth), (ga, 0)],
                                time,
                                time.div_ceil(128) as usize,
                            );
                            m.dispatch(e, 4, &[rec(pt), (common, 0)], 16u32, 1);
                            m.dispatch(
                                e,
                                4,
                                &[rec(pt + 4), (gb, 0)],
                                time,
                                time.div_ceil(128) as usize,
                            );
                            m.dispatch(e, 153, &[(wtiles, 0)], bins, bins.div_ceil(128) as usize);
                            m.dispatch(
                                e,
                                154,
                                &[
                                    (keys, 0),
                                    (masses, 0),
                                    (ga, 0),
                                    (common, 0),
                                    (gb, 0),
                                    (wtiles, 0),
                                    rows,
                                ],
                                live,
                                live as usize * 16,
                            );
                            m.dispatch(e, 155, &[rows, rec(ex - 1), (dc, 0)], live * 16, 1);
                            m.dispatch(
                                e,
                                156,
                                &[(wtiles, 0), (&self.exp, 0), rec(ex + 4), (ga, 0), (gb, 0)],
                                0u32,
                                64,
                            );
                            m.record_product(e, ga, gb, dc, dm, dp, 8192);
                            m.dispatch(e, 77, &[(dm, 0), (ga, 0), rec(ex + 5)], 13u32, 1);
                            {
                                let (record, scratch, parts) = exp_address.as_ref().unwrap();
                                let dim = 4 + 2 * t;
                                let at = |j: usize| {
                                    (record, ((i * 27 + 26 - layer) * exp_stride + j) * 16)
                                };
                                let lut = (scratch, 0);
                                let anchor = |j: usize| (scratch, (65 + j) * 16);
                                let qe = (scratch, (65 + exp_depth) * 16);
                                let ke = (scratch, (65 + exp_depth + time_bound) * 16);
                                let leaves = at(6 * dim);
                                for (src, dst, count) in [
                                    (rec(pt), 0, 4),
                                    (rec(division + 3 * depth), 4, t),
                                    (rec(pt + 4), 4 + t, t),
                                ] {
                                    m.dispatch(e, 163, &[src, anchor(dst)], count as u32, 1);
                                }
                                m.dispatch(
                                    e,
                                    172,
                                    &[(dm, 26 * 16), rec(ex + 33), (dc, 0), lut],
                                    13u32,
                                    1,
                                );
                                // q and k remain Boolean through the four head rounds.
                                for rd in 0..dim {
                                    let pairs = 1u32 << (dim - rd - 1);
                                    let groups = pairs.div_ceil(512);
                                    let nq = 1u32 << t.saturating_sub((rd + 1).saturating_sub(4));
                                    let nk =
                                        1u32 << t.saturating_sub((rd + 1).saturating_sub(4 + t));
                                    if rd == 0 || rd >= 4 {
                                        for (dst, n, offset) in [
                                            (qe, nq, 4 + (t - nq.ilog2() as usize)),
                                            (ke, nk, 4 + t + (t - nk.ilog2() as usize)),
                                        ] {
                                            m.dispatch(
                                                e,
                                                4,
                                                &[anchor(offset), dst],
                                                n,
                                                n.div_ceil(128) as usize,
                                            );
                                        }
                                    }
                                    if rd < 4 {
                                        m.dispatch(
                                            e,
                                            193,
                                            &[
                                                (keys, 0),
                                                lut,
                                                at(5 * dim),
                                                anchor(0),
                                                qe,
                                                ke,
                                                (parts, 0),
                                            ],
                                            [time, live, rd as u32],
                                            groups as usize,
                                        );
                                    } else {
                                        m.dispatch(
                                            e,
                                            173,
                                            &[(keys, 0), lut, (wtiles, 0), qe, ke, (parts, 0)],
                                            [pairs, live, nk, 0],
                                            groups as usize,
                                        );
                                    }
                                    let x = at(5 * dim + rd);
                                    m.dispatch(
                                        e,
                                        174,
                                        &[(parts, 0), anchor(rd), lut, (dc, 0), at(5 * rd), x],
                                        groups,
                                        1,
                                    );
                                    if rd == 3 {
                                        m.dispatch(
                                            e,
                                            194,
                                            &[
                                                (keys, 0),
                                                lut,
                                                at(5 * dim),
                                                (wtiles, 0),
                                                leaves,
                                                (dc, 0),
                                            ],
                                            [time, live],
                                            (time as usize * time as usize).div_ceil(128),
                                        );
                                    } else if rd >= 4 {
                                        m.dispatch(
                                            e,
                                            175,
                                            &[(keys, 0), lut, (wtiles, 0), x, leaves, (dc, 0)],
                                            [pairs, live, 0],
                                            pairs.div_ceil(128) as usize,
                                        );
                                    }
                                }
                                let h = (scratch, (65 + exp_depth + 2 * time_bound) * 16);
                                let r = 5 * dim;
                                for (dst, src, n) in [
                                    (h, at(r), 16u32),
                                    (qe, at(r + 4), time),
                                    (ke, at(r + 4 + t), time),
                                ] {
                                    m.dispatch(e, 4, &[src, dst], n, n.div_ceil(128) as usize);
                                }
                                let bins = 256 * 64 * 8u32;
                                m.dispatch(
                                    e,
                                    153,
                                    &[(wtiles, 0)],
                                    bins,
                                    bins.div_ceil(128) as usize,
                                );
                                m.dispatch(
                                    e,
                                    195,
                                    &[(keys, 0), h, qe, ke, (wtiles, 0)],
                                    [time, live],
                                    (16 * time as usize * time as usize).div_ceil(128),
                                );
                                m.dispatch(
                                    e,
                                    188,
                                    &[
                                        (wtiles, 0),
                                        lut,
                                        (dc, 0),
                                        at(6 * dim + 4),
                                        h,
                                        at(6 * dim + 16),
                                        h,
                                    ],
                                    1u32,
                                    1,
                                );
                                m.dispatch(
                                    e,
                                    199,
                                    &[
                                        at(6 * dim + 16),
                                        at(5 * dim),
                                        anchor(0),
                                        (
                                            &silu_witness.as_ref().unwrap().1,
                                            lookup_point_offset(i, layer, 2),
                                        ),
                                    ],
                                    [t as u32, time_bound.ilog2()],
                                    1,
                                );
                            }
                            let rem = ex + 34;
                            let rounds = t + 11;
                            let qend = rem + 2 + 2 * rounds;
                            let kend = qend + 2 + 2 * (rounds - 1);
                            let qe = (gb, 0);
                            let ke = (gb, time as usize * 16);
                            let he = (gb, time as usize * 32);
                            let sums = (gb, (2 * time as usize + 16) * 16);
                            for (coords, dst, len) in [
                                (rec(division + 3 * depth), qe, time),
                                (rec(pt + 4), ke, time),
                                (rec(pt), he, 16),
                            ] {
                                m.dispatch(e, 4, &[coords, dst], len, len.div_ceil(128) as usize);
                            }
                            m.dispatch(
                                e,
                                157,
                                &[(qk_rem, 0), qe, ke, he, sums],
                                live,
                                16 * live as usize,
                            );
                            let indices = (
                                &row_tables.as_ref().unwrap().0,
                                (NORM_ROWS + ATTENTION_WORDS * layer) * table_rows * 8,
                            );
                            let max_mix = (gb, (time as usize * 64 + 127) * 16);
                            m.dispatch(
                                e,
                                158,
                                &[sums, rec(rem - 1), (dc, 0), max_mix],
                                live * 16,
                                1,
                            );
                            m.dispatch(
                                e,
                                159,
                                &[
                                    (&rotary[0], 0),
                                    (&rotary[1], 0),
                                    qe,
                                    ke,
                                    he,
                                    (wtiles, 0),
                                    (ga, 0),
                                    indices,
                                    max_mix,
                                ],
                                [live, time],
                                16,
                            );
                            m.record_product(e, wtiles, ga, dc, dm, dp, 2048 * time);
                            m.dispatch(e, 77, &[(dm, 0), (wtiles, 0), rec(rem)], rounds as u32, 1);
                            m.dispatch(e, 160, &[(ga, 0), rec(qend), (dc, 0)], 0u32, 1);
                            let point = (dm, rounds * 32);
                            let saved =
                                |side: usize| (gb, (time as usize * 64 + 128 + side * rounds) * 16);
                            m.dispatch(e, 163, &[point, saved(0)], rounds as u32, 1);
                            m.dispatch(
                                e,
                                161,
                                &[point, qe, ke, sums, indices, max_mix],
                                [live, time],
                                1,
                            );
                            m.dispatch(
                                e,
                                162,
                                &[(&rotary[1], 0), point, he, sums, (wtiles, 0), (ga, 0)],
                                [live, time],
                                8 * time as usize,
                            );
                            m.record_product(e, wtiles, ga, dc, dm, dp, 1024 * time);
                            m.dispatch(
                                e,
                                77,
                                &[(dm, 0), (wtiles, 0), rec(qend)],
                                (rounds - 1) as u32,
                                1,
                            );
                            m.dispatch(
                                e,
                                163,
                                &[(dm, (rounds - 1) * 32), saved(1)],
                                (rounds - 1) as u32,
                                1,
                            );
                            let mut end = kend;
                            for side in 0..2 {
                                let heads = 16 >> side;
                                let (buf, off) = saved(side);
                                rounding_points(
                                    if side == 0 { 21 } else { 23 },
                                    2 - side,
                                    (buf, off + (t + usize::from(side == 0)) * 16),
                                );
                                let dim = rounds - side;
                                let n = time * heads * 128;
                                let groups = n / 128;
                                m.dispatch(
                                    e,
                                    164,
                                    &[
                                        (&head_norm[side], 0),
                                        (&rotary[side], 0),
                                        (&rope, 0),
                                        saved(side),
                                        (wtiles, 0),
                                        (ga, 0),
                                        (gb, 0),
                                    ],
                                    [live, time, heads, 0],
                                    groups as usize,
                                );
                                m.dispatch(
                                    e,
                                    165,
                                    &[
                                        (gb, 0),
                                        rec(if side == 0 { qend } else { kend }),
                                        rec(end),
                                        (dc, 0),
                                    ],
                                    groups,
                                    1,
                                );
                                m.record_product(e, wtiles, ga, dc, dm, dp, n);
                                m.dispatch(e, 77, &[(dm, 0), (wtiles, 0), rec(end)], dim as u32, 1);
                                m.dispatch(e, 163, &[(dm, dim * 32), saved(side)], dim as u32, 1);
                                end += 2 * dim + 3;
                            }
                            let rope_end = [kend + 2 + 2 * rounds, end - 1];
                            let mut qk_values = [0; 2];
                            for side in 0..2 {
                                let heads = 16 >> side;
                                let (source, offset) = saved(side);
                                m.dispatch(
                                    e,
                                    202,
                                    &[
                                        (source, offset + (t + 4 - side) * 16),
                                        (
                                            &silu_witness.as_ref().unwrap().1,
                                            lookup_point_offset(i, layer, 24 + 2 * side),
                                        ),
                                    ],
                                    7u32,
                                    2 - side,
                                );
                                let square = record_norm(
                                    &projected[side],
                                    &head_norm[side],
                                    &w[4 + side],
                                    saved(side),
                                    rope_end[side],
                                    saved(side),
                                    saved(side),
                                    2,
                                    end,
                                    time * heads,
                                    live * heads,
                                    128,
                                );
                                qk_values[side] = square + 3 * (rounds - side);
                                end = square + 4 * (rounds - side) + 1;
                            }
                            let basis = |side: usize| (gb, (side * time as usize) * 16);
                            let wc = |side: usize| (gb, (3 * time as usize + side * 1024) * 16);
                            let remrows = |side: usize| {
                                (gb, (3 * time as usize + 3072 + side * time as usize) * 16)
                            };
                            for side in 0..2 {
                                let width = 2048u32 >> side;
                                let coord = qk_values[side] + 1;
                                rounding_points(
                                    if side == 0 { 10 } else { 8 },
                                    2 - side,
                                    rec(coord + t + usize::from(side == 0)),
                                );
                                m.dispatch(
                                    e,
                                    4,
                                    &[rec(coord), basis(side)],
                                    time,
                                    time.div_ceil(128) as usize,
                                );
                                m.dispatch(
                                    e,
                                    4,
                                    &[rec(coord + t), (ga, 0)],
                                    width,
                                    width as usize / 128,
                                );
                                m.dispatch(
                                    e,
                                    166,
                                    &[
                                        (&projection_rem[side], 0),
                                        basis(side),
                                        (ga, 0),
                                        remrows(side),
                                    ],
                                    width,
                                    live as usize,
                                );
                                m.dispatch(
                                    e,
                                    6,
                                    &[(&w[1 + side], 0), (ga, 0), (wtiles, 0)],
                                    [width, 1024],
                                    (width / 32 * 8) as usize,
                                );
                                m.dispatch(e, 7, &[(wtiles, 0), wc(side)], [width / 32, 1024], 8);
                            }
                            m.dispatch(
                                e,
                                4,
                                &[rec(pt + 4), basis(2)],
                                time,
                                time.div_ceil(128) as usize,
                            );
                            m.dispatch(e, 4, &[vcoords, wc(2)], 1024u32, 8);
                            m.dispatch(
                                e,
                                167,
                                &[
                                    remrows(0),
                                    remrows(1),
                                    rec(qk_values[0]),
                                    rec(qk_values[1]),
                                    rec(ex - 1),
                                    rec(end),
                                    (dc, 0),
                                ],
                                live,
                                1,
                            );
                            m.dispatch(
                                e,
                                168,
                                &[
                                    (block_input, 0),
                                    basis(0),
                                    wc(0),
                                    rec(end + 5),
                                    (wtiles, 0),
                                    (ga, 0),
                                ],
                                [live, time],
                                time as usize * 8,
                            );
                            m.record_product(e, wtiles, ga, dc, dm, dp, time * 1024);
                            m.dispatch(
                                e,
                                77,
                                &[(dm, 0), (wtiles, 0), rec(end + 5)],
                                nrounds as u32,
                                1,
                            );
                            let combined = end + 7 + 2 * nrounds;
                            if layer > 0 {
                                m.dispatch(
                                    e,
                                    202,
                                    &[
                                        (dm, (2 * nrounds + t) * 16),
                                        (
                                            &silu_witness.as_ref().unwrap().1,
                                            lookup_point_offset(i, layer - 1, 5),
                                        ),
                                    ],
                                    0u32,
                                    1,
                                );
                            }
                            let square = record_norm(
                                &residuals[layer],
                                block_input,
                                &w[0],
                                (dm, 2 * nrounds * 16),
                                combined,
                                rec(ot + t),
                                rec(ot),
                                1,
                                combined + 1,
                                time,
                                live,
                                1024,
                            );
                            let lut = input_stride - silu_fields;
                            debug_assert!(square + 4 * nrounds + 1 <= lut);
                            let bins = 16 * 8195 * 8u32;
                            let parts = (wtiles, bins as usize * 4);
                            let ce = (gb, 0);
                            let te = (gb, 4096 * 16);
                            m.dispatch(e, 4, &[rec(coord), te], time, time.div_ceil(128) as usize);
                            m.dispatch(e, 4, &[rec(coord + t), ce], 4096u32, 32);
                            m.dispatch(e, 153, &[(wtiles, 0)], bins, bins.div_ceil(128) as usize);
                            m.dispatch(
                                e,
                                169,
                                &[(g, 0), (&self.silu, 0), te, ce, (wtiles, 0), parts],
                                0u32,
                                live as usize * 24,
                            );
                            m.dispatch(e, 170, &[parts, rec(lut), (dc, 0)], live * 24, 1);
                            m.dispatch(
                                e,
                                171,
                                &[(wtiles, 0), (&self.silu, 0), rec(lut + 4), (ga, 0), (gb, 0)],
                                0u32,
                                128,
                            );
                            m.record_product(e, ga, gb, dc, dm, dp, 16384);
                            m.dispatch(e, 77, &[(dm, 0), (ga, 0), rec(lut + 6)], 14u32, 1);
                            let depth = t + 12;
                            let table = (gb, (time as usize + 4096) * 16);
                            m.dispatch(
                                e,
                                172,
                                &[(dm, 28 * 16), rec(lut + 36), (dc, 0), table],
                                0u32,
                                1,
                            );
                            for rd in 0..depth {
                                let nt = 1u32 << t.saturating_sub(rd + 1);
                                let nc = 1u32 << (depth - rd - 1).min(12);
                                let pairs = nt * nc;
                                let groups = pairs.div_ceil(512);
                                let point = rec(lut + 37 + 5 * depth + rd);
                                m.dispatch(
                                    e,
                                    4,
                                    &[rec(coord + (rd + 1).min(t)), te],
                                    nt,
                                    nt.div_ceil(128) as usize,
                                );
                                m.dispatch(
                                    e,
                                    4,
                                    &[rec(coord + t + (rd + 1).saturating_sub(t)), ce],
                                    nc,
                                    nc.div_ceil(128) as usize,
                                );
                                m.dispatch(
                                    e,
                                    173,
                                    &[(g, 0), table, (wtiles, 0), te, ce, (ga, 0)],
                                    [pairs, live, nc, u32::from(rd == 0)],
                                    groups as usize,
                                );
                                m.dispatch(
                                    e,
                                    174,
                                    &[
                                        (ga, 0),
                                        rec(coord + rd),
                                        table,
                                        (dc, 0),
                                        rec(lut + 37 + 5 * rd),
                                        point,
                                    ],
                                    groups,
                                    1,
                                );
                                m.dispatch(
                                    e,
                                    175,
                                    &[
                                        (g, 0),
                                        table,
                                        (wtiles, 0),
                                        point,
                                        rec(lut + 37 + 6 * depth),
                                        (dc, 0),
                                    ],
                                    [pairs, live, u32::from(rd == 0)],
                                    pairs.div_ceil(128) as usize,
                                );
                            }
                            let addr_point = lut + 37 + 5 * depth;
                            m.dispatch(
                                e,
                                4,
                                &[rec(addr_point), te],
                                time,
                                time.div_ceil(128) as usize,
                            );
                            m.dispatch(e, 4, &[rec(addr_point + t), ce], 4096u32, 32);
                            let bins = 256 * 64 * 8u32;
                            m.dispatch(e, 153, &[(wtiles, 0)], bins, bins.div_ceil(128) as usize);
                            m.dispatch(
                                e,
                                187,
                                &[(g, 0), te, ce, (wtiles, 0)],
                                0u32,
                                live as usize * 24,
                            );
                            m.dispatch(
                                e,
                                188,
                                &[
                                    (wtiles, 0),
                                    table,
                                    (dc, 0),
                                    rec(lut + 41 + 6 * depth),
                                    rec(addr_point + t),
                                    (
                                        &silu_witness.as_ref().unwrap().1,
                                        lookup_point_offset(i, layer, 0),
                                    ),
                                    rec(coord + t),
                                ],
                                0u32,
                                1,
                            );
                            prior = Some(rec(square + 3 * nrounds));
                        }
                    }
                    m.dispatch(
                        e,
                        73,
                        &[(sealed, 0), (output, 0), (dc, 0)],
                        [k as u32, 494, 470],
                        1,
                    );
                    m.dispatch(
                        e,
                        73,
                        &[(dc, 0), (pv.as_ref().unwrap(), 0), (dc, 0)],
                        [(k * 16) as u32, (pv_stride * 2) as u32, 10],
                        1,
                    );
                    let key_meta = (selector.as_ref().unwrap(), k * 4128 * 16);
                    m.dispatch(
                        e,
                        73,
                        &[(dc, 0), key_meta, (dc, 0)],
                        [(k * 16) as u32, ((45 + 2 * time_bound) * 2) as u32, 12],
                        1,
                    );
                    m.dispatch(
                        e,
                        73,
                        &[(dc, 0), (key_meta.0, key_meta.1 + 42 * 16), (dc, 0)],
                        [(k * 16) as u32, ((45 + 2 * time_bound) * 2) as u32, 6],
                        1,
                    );
                    m.dispatch(
                        e,
                        117,
                        &[(dc, 0), key_meta],
                        [k as u32, time_bound as u32],
                        k,
                    );
                    m.dispatch(
                        e,
                        73,
                        &[
                            (dc, 0),
                            (pv.as_ref().unwrap(), (pv_stride - 28) * 16),
                            (common, 0),
                        ],
                        [(k * 16) as u32, (pv_stride * 2) as u32, 56],
                        1,
                    );
                    m.dispatch(
                        e,
                        111,
                        &[
                            (dc, 0),
                            (pv.as_ref().unwrap(), 0),
                            (division.as_ref().unwrap(), 0),
                            (common, 0),
                        ],
                        [k as u32, pv_stride as u32],
                        k * 72,
                    );
                    m.dispatch(
                        e,
                        4,
                        &[
                            (messages, domain.ilog2() as usize * 32 + row_bits * 16),
                            (common, 0),
                        ],
                        1024u32,
                        8,
                    );
                    run(
                        74,
                        &[
                            rows,
                            output,
                            dc,
                            common,
                            &self.weights[1],
                            weights,
                            gate_basis.as_ref().unwrap(),
                            selector.as_ref().unwrap(),
                        ],
                        k as u32,
                        k,
                    );
                    let (digest, anchors, eq, lut, work, tmp, proof) = margin.as_ref().unwrap();
                    for (g, root) in roots.iter().enumerate() {
                        let base = g * 96 * 16;
                        let r = root.margin_point.as_ref().unwrap();
                        if (g + 1) * GROUP > k * 151937 * 11 {
                            m.dispatch(
                                e,
                                72,
                                &[
                                    (&root.addresses, 0),
                                    (&rounding.as_ref().unwrap().1, 0),
                                    (partials, g * tiles * 16),
                                    (gate_basis.as_ref().unwrap(), 0),
                                    (selector.as_ref().unwrap(), 0),
                                    (division.as_ref().unwrap(), 0),
                                ],
                                [(g * GROUP) as u32, k as u32, time_bound as u32],
                                tiles,
                            );
                        }
                        m.dispatch(
                            e,
                            49,
                            &[(partials, g * tiles * 16), (proof, base)],
                            tiles as u32,
                            1,
                        );
                        m.dispatch(e, 50, &[(dc, 0), (proof, base), (digest, 0)], g as u32, 1);
                        m.dispatch(e, 45, &[(digest, 0), (anchors, 0)], 110u32, 1);
                        m.dispatch(e, 4, &[(anchors, 64), (eq, 0)], 4096u32, 32);
                        m.dispatch(
                            e,
                            51,
                            &[
                                (&ids, 0),
                                (&scores_out, 0),
                                (row_eq, 0),
                                (vocab_eq, 0),
                                eta,
                                (anchors, 0),
                                (eq, 0),
                                (&tmp[0], 0),
                                (&rounding.as_ref().unwrap().1, 0),
                                (gate_basis.as_ref().unwrap(), 0),
                                (selector.as_ref().unwrap(), 0),
                                (division.as_ref().unwrap(), 0),
                            ],
                            [(g * GROUP) as u32, k as u32, time_bound as u32],
                            GROUP / 128,
                        );
                        for j in 0..16usize {
                            let pairs: u32 = if j < 4 { 4096 } else { 2048 >> (j - 4) };
                            let groups = (47 * pairs as usize).div_ceil(512);
                            if j <= 4 {
                                m.dispatch(e, 52, &[(r, 0), (anchors, 0), (lut, 0)], j as u32, 1);
                                if j == 4 {
                                    m.dispatch(
                                        e,
                                        54,
                                        &[
                                            (&root.addresses, 0),
                                            (&tmp[0], 0),
                                            (lut, 0),
                                            (&tmp[1], 0),
                                            (selector.as_ref().unwrap(), 0),
                                            (r, 0),
                                        ],
                                        [(g * GROUP) as u32, k as u32, time_bound as u32],
                                        GROUP / 128,
                                    );
                                }
                            }
                            if j < 4 {
                                m.dispatch(
                                    e,
                                    53,
                                    &[
                                        (&root.addresses, 0),
                                        (&tmp[0], 0),
                                        (lut, 0),
                                        (work, 0),
                                        (selector.as_ref().unwrap(), 0),
                                        (r, 0),
                                    ],
                                    [j as u32, (g * GROUP) as u32, k as u32, time_bound as u32],
                                    groups,
                                );
                            } else {
                                m.dispatch(
                                    e,
                                    55,
                                    &[(&tmp[(j + 1) % 2], 0), (work, 0)],
                                    47 * pairs,
                                    groups,
                                );
                            }
                            m.dispatch(
                                e,
                                57,
                                &[
                                    (work, 0),
                                    (proof, base + 16 + j * 48),
                                    (digest, 0),
                                    (r, j * 16),
                                ],
                                groups as u32,
                                1,
                            );
                            if j >= 4 {
                                m.dispatch(
                                    e,
                                    56,
                                    &[(&tmp[(j + 1) % 2], 0), (&tmp[j % 2], 0), (r, j * 16)],
                                    47 * pairs,
                                    (47 * pairs).div_ceil(128) as usize,
                                );
                            }
                        }
                        m.dispatch(e, 58, &[(&tmp[1], 0), (proof, base + 49 * 16)], 0u32, 1);
                    }
                }
                Ok(())
            };
            let forward_gpu = m.submit(|e| stage(e, true, &[0; 29]))?;
            let mut gpu_seconds = forward_gpu;
            let mut lookup_commit_gpu = 0.;
            let mut row_words = 0;
            if let Some((stats, _)) = &row_tables {
                let prefix = unsafe {
                    std::slice::from_raw_parts(Metal::contents::<u64>(stats), ROW_WORDS * live + 27)
                };
                let slots = super::silu_offsets(live, prefix).map_err(|e| e.to_string())?;
                row_words = super::stored_words(live, &slots);
                let commits =
                    m.enqueue(|e| commit_lookups(e, &slots, &prefix[ROW_WORDS * live..]))?;
                // Ordered command buffers on one queue. Encode the consumer while the GPU commits.
                let reverse = m.submit(|e| stage(e, false, &slots))?;
                lookup_commit_gpu = Metal::finish(&commits)?;
                gpu_seconds += lookup_commit_gpu + reverse;
            }
            unsafe {
                if Metal::contents::<u32>(&error).read() != 0 {
                    return Err("fixed-point arithmetic exceeded trace bounds".into());
                }
                Ok((
                    Trace {
                        attention:attention_archive,norm_archive,
                        silu:silu_witness.map(|(keys,points,_)|(keys,points,positions.to_vec())),
                        head_proof: head_prover.map(
                            |(chain, _, _, _, _, _, _, claim, a, b, messages, _)| HeadProof {
                                digit_openings: Vec::new(),
                                row_statistics: std::slice::from_raw_parts(Metal::contents::<u64>(&row_tables.as_ref().unwrap().0),row_words).to_vec(),
                                norm: (0..k)
                                    .map(|row| {
                                        let rec =
                                            Metal::contents::<u128>(rms_rows.as_ref().unwrap())
                                                .add(35 * row);
                                        RmsSquare {
                                            sum: rec.read() as u64,
                                            rounds: rec.add(1).cast::<[[u128; 2]; 10]>().read(),
                                            residual: rec.add(21).read(),
                                            normalized: rec.add(22).read(),
                                            remainder: rec.add(23).read(),
                                        }
                                    })
                                    .collect(),
                                down: (0..k)
                                    .map(|i| {
                                        let p = Metal::contents::<u128>(&down.as_ref().unwrap().5)
                                            .add(i * 247);
                                        super::DownProof {
                                            weighted_values: std::array::from_fn(|head| {
                                                let at =
                                                    Metal::contents::<u128>(pv.as_ref().unwrap())
                                                        .add((i * 16 + head) * pv_stride);
                                                let rounds =
                                                    (positions[i] + 1).next_power_of_two().ilog2()
                                                        as usize;
                                                let exp = at.add(29 + 3 * rounds);
                                                super::AttentionProduct {
                                                    qk: at
                                                        .add(81 + 9 * rounds)
                                                        .cast::<super::ScoreProduct>()
                                                        .read(),
                                                    query: at
                                                        .add(148 + 11 * rounds)
                                                        .cast::<super::QueryProjection>()
                                                        .read(),
                                                    key: {
                                                        let stats = at.add(201 + 12 * rounds);
                                                        let square = at.add(209 + 16 * rounds);
                                                        let proj = at.add(238 + 20 * rounds);
                                                        super::KeyProjection {
                                                            time: std::slice::from_raw_parts(
                                                                stats.cast(),
                                                                rounds,
                                                            )
                                                            .to_vec(),
                                                            evaluations: stats
                                                                .add(3 * rounds)
                                                                .cast::<[u128; 7]>()
                                                                .read(),
                                                            squares: std::slice::from_raw_parts(
                                                                square.cast(),
                                                                7 + rounds,
                                                            )
                                                            .to_vec(),
                                                            projected: square
                                                                .add(3 * (7 + rounds))
                                                                .read(),
                                                            remainder: proj.read(),
                                                            projection: proj
                                                                .add(1)
                                                                .cast::<[[u128; 2]; 10]>()
                                                                .read(),
                                                            normalized: proj.add(21).read(),
                                                        }
                                                    },
                                                    rotation: std::array::from_fn(|side| {
                                                        let len = 7 + side * rounds;
                                                        let out =
                                                            at.add(109 + 9 * rounds + side * 16);
                                                        super::RotationProduct {
                                                            remainder: out.read(),
                                                            rounds: std::slice::from_raw_parts(
                                                                out.add(1).cast(),
                                                                len,
                                                            )
                                                            .to_vec(),
                                                            normalized: out.add(1 + 2 * len).read(),
                                                        }
                                                    }),
                                                    score_interval: at
                                                        .add(73 + 9 * rounds)
                                                        .cast::<[u128; 5]>()
                                                        .read(),
                                                    exp_rounds: exp
                                                        .cast::<[[u128; 2]; 13]>()
                                                        .read(),
                                                    histogram: exp.add(26).read(),
                                                    key_rounds: std::slice::from_raw_parts(
                                                        exp.add(40).cast(),
                                                        rounds,
                                                    )
                                                    .to_vec(),
                                                    key_evaluations: exp
                                                        .add(40 + 5 * rounds)
                                                        .cast::<[u128; 4]>()
                                                        .read(),
                                                    value_remainder: at.add(7 + 3 * rounds).read(),
                                                    normalized: at.add(8 + 3 * rounds).read(),
                                                    projection: at
                                                        .add(9 + 3 * rounds)
                                                        .cast::<[[u128; 2]; 10]>()
                                                        .read(),
                                                    mass: at.read(),
                                                    quotient: at.add(1).read(),
                                                    remainder: at.add(2).read(),
                                                    weight: at.add(3).read(),
                                                    value: at.add(4).read(),
                                                    rounds: std::slice::from_raw_parts(
                                                        at.add(7).cast(),
                                                        rounds,
                                                    )
                                                    .to_vec(),
                                                }
                                            }),
                                            input: {
                                                let rounds =
                                                    (positions[i] + 1).next_power_of_two().ilog2()
                                                        as usize
                                                        + 10;
                                                let out = Metal::contents::<u128>(
                                                    input_records.as_ref().unwrap(),
                                                )
                                                .add(i * 27 * input_stride);
                                                let t = rounds - 10;
                                                let stats = out.add(3 * rounds + 1);
                                                let read_norm = |stats: *const u128,t:usize,rounds:usize| {
                                                    let square = stats.add(4 * t + 9);
                                                    super::ResidualNorm {
                                                        time: std::slice::from_raw_parts(
                                                            stats.cast(),
                                                            t,
                                                        )
                                                        .to_vec(),
                                                        evaluations: stats
                                                            .add(3 * t)
                                                            .cast::<[u128; 7]>()
                                                            .read(),
                                                        squares: std::slice::from_raw_parts(
                                                            square.cast(),
                                                            rounds,
                                                        )
                                                        .to_vec(),
                                                        residual: square.add(3 * rounds).read(),
                                                    }
                                                };
                                                super::InputProduct{
                                                    norm:read_norm(stats,t,rounds),
                                                    value:out.add(3*rounds).read(),
                                                    rounds:std::slice::from_raw_parts(out.cast(),rounds).to_vec(),
                                                    blocks:(0..27).map(|layer|{
                                                    let lookup=out.add((layer+1)*input_stride-silu_fields);
                                                    let stats=stats.add(layer*input_stride);
                                                let square = stats.add(4 * t + 9);
                                                let gate = square.add(4 * rounds + 1 + 27);
                                                let depth = t + 12;
                                                let f = gate.add(1 + 4 * depth);
                                                let div =
                                                    f.add(27 + 4 * t + 9 + 4 * rounds + 1 + 25);
                                                let d = t + 4;
                                                let pv = div.add(4 * d + 5);
                                                let n=t+11;
                                                let heads=pv.add(4*d+62+2*n+2*(n-1)+2*n+3+2*(n-1)+3);
                                                let span=|side|4*(t+4-side)+9+4*(n-side)+1;
                                                let joint=heads.add(span(0)+span(1));
                                                let combined=joint.add(7+2*rounds);
                                                super::BlockProduct {
                                                    silu_slacks: lookup.cast::<[u128;4]>().read(),
                                                    silu_rounds: lookup.add(8).cast::<[[u128;2];14]>().read(),
                                                    silu_histogram: lookup.add(36).read(),
                                                    address_rounds: std::slice::from_raw_parts(lookup.add(37).cast(),depth).to_vec(),
                                                    addresses: lookup.add(37+6*depth).cast::<[u128;4]>().read(),
                                                    digit_rounds: lookup.add(41+6*depth).cast::<[[u128;2];4]>().read(),
                                                    digit_values: lookup.add(49+6*depth).cast::<[u128;4]>().read(),
                                                    causal: super::CausalProduct {
                                                        digit_rounds:Metal::contents::<u128>(&exp_address.as_ref().unwrap().0).add((i*27+layer)*exp_stride+6*(4+2*t)+4).cast::<[[u128;2];4]>().read(),
                                                        digit_values:Metal::contents::<u128>(&exp_address.as_ref().unwrap().0).add((i*27+layer)*exp_stride+6*(4+2*t)+12).cast::<[u128;4]>().read(),
                                                        address_rounds: {
                                                            let a=Metal::contents::<u128>(&exp_address.as_ref().unwrap().0).add((i*27+layer)*exp_stride);
                                                            std::slice::from_raw_parts(a.cast(),4+2*t).to_vec()
                                                        },
                                                        addresses:Metal::contents::<u128>(&exp_address.as_ref().unwrap().0).add((i*27+layer)*exp_stride+6*(4+2*t)).cast::<[u128;4]>().read(),
                                                        qkv_remainders:joint.add(3).cast::<[u128;2]>().read(),
                                                        qkv:std::slice::from_raw_parts(joint.add(7).cast(),rounds).to_vec(),
                                                        normalized_input:combined.read(),
                                                        input_norm:read_norm(combined.add(1),t,rounds),
                                                        norms:std::array::from_fn(|side|read_norm(heads.add(side*span(0)),t+4-side,n-side)),
                                                        rotations: std::array::from_fn(|side| {
                                                            let n = t + 11 - side;
                                                            let end = pv.add(
                                                                4 * d
                                                                    + 62
                                                                    + 2 * (t + 11)
                                                                    + 2 * (t + 10)
                                                                    + side * (2 * (t + 11) + 3),
                                                            );
                                                            super::RotationProduct {
                                                                remainder: end.add(1).read(),
                                                                rounds: std::slice::from_raw_parts(
                                                                    end.add(2).cast(),
                                                                    n,
                                                                )
                                                                .to_vec(),
                                                                normalized: end
                                                                    .add(2 + 2 * n)
                                                                    .read(),
                                                            }
                                                        }),
                                                        qk_remainders: pv
                                                            .add(4 * d + 58)
                                                            .cast::<[u128; 2]>()
                                                            .read(),
                                                        qk: std::slice::from_raw_parts(
                                                            pv.add(4 * d + 60).cast(),
                                                            t + 11,
                                                        )
                                                        .to_vec(),
                                                        rotated: pv
                                                            .add(4 * d + 60 + 2 * (t + 11))
                                                            .cast::<[u128; 2]>()
                                                            .read(),
                                                        key: std::slice::from_raw_parts(
                                                            pv.add(4 * d + 62 + 2 * (t + 11))
                                                                .cast(),
                                                            t + 10,
                                                        )
                                                        .to_vec(),
                                                        rotated_key: pv
                                                            .add(
                                                                4 * d
                                                                    + 62
                                                                    + 2 * (t + 11)
                                                                    + 2 * (t + 10),
                                                            )
                                                            .read(),
                                                        interval: pv
                                                            .add(4 * d + 24)
                                                            .cast::<[u128; 4]>()
                                                            .read(),
                                                        exp: pv
                                                            .add(4 * d + 31)
                                                            .cast::<[[u128; 2]; 13]>()
                                                            .read(),
                                                        histogram: pv.add(4 * d + 57).read(),
                                                        value_remainder: pv.add(4 * d + 2).read(),
                                                        projection: pv
                                                            .add(4 * d + 3)
                                                            .cast::<[[u128; 2]; 10]>()
                                                            .read(),
                                                        normalized: pv.add(4 * d + 23).read(),
                                                        division: std::slice::from_raw_parts(
                                                            div.cast(),
                                                            d,
                                                        )
                                                        .to_vec(),
                                                        statistics: div
                                                            .add(4 * d)
                                                            .cast::<[u128; 4]>()
                                                            .read(),
                                                        product: std::slice::from_raw_parts(
                                                            pv.cast(),
                                                            d,
                                                        )
                                                        .to_vec(),
                                                        factors: pv
                                                            .add(4 * d)
                                                            .cast::<[u128; 2]>()
                                                            .read(),
                                                    },

                                                    post: read_norm(f.add(27),t,rounds),
                                                    attention_projection: f
                                                        .add(27 + 4 * t + 9 + 4 * rounds + 1)
                                                        .cast::<super::ResidualProjection<11>>()
                                                        .read(),
                                                    preactivation: f.add(2).read(),
                                                    affine_remainders: f
                                                        .add(3)
                                                        .cast::<[u128; 2]>()
                                                        .read(),
                                                    affine_rounds: f
                                                        .add(6)
                                                        .cast::<[[u128; 2]; 10]>()
                                                        .read(),
                                                    hidden: f.add(26).read(),
                                                    gate_rounds: std::slice::from_raw_parts(
                                                        gate.add(1).cast(),
                                                        depth,
                                                    )
                                                    .to_vec(),
                                                    gate_remainder: gate.read(),
                                                    factors: gate
                                                        .add(1 + 4 * depth)
                                                        .cast::<[u128; 2]>()
                                                        .read(),
                                                    projection: square
                                                        .add(4 * rounds + 1)
                                                        .cast::<super::ResidualProjection<12>>()
                                                        .read(),
                                                }}).collect()
                                                }
                                            },
                                            middle: p.add(212).cast::<super::MiddleNorm>().read(),
                                            block_input: p.add(187).read(),
                                            attention_remainder: p.add(188).read(),
                                            attention_rounds: p
                                                .add(189)
                                                .cast::<[[u128; 2]; 11]>()
                                                .read(),
                                            attention: p.add(211).read(),
                                            skip: p.read(),
                                            remainder: p.add(1).read(),
                                            rounds: p.add(2).cast::<[[u128; 2]; 12]>().read(),
                                            gate: p.add(26).read(),
                                            up_remainder: p.add(66).read(),
                                            preactivation: p.add(67).read(),
                                            gate_remainder: p.add(68).read(),
                                            up_rounds: p.add(69).cast::<[[u128; 2]; 10]>().read(),
                                            hidden: p.add(89).read(),
                                            interval_slacks: p.add(90).cast::<[u128; 4]>().read(),
                                            lookup_rounds: p
                                                .add(94)
                                                .cast::<[[u128; 2]; 14]>()
                                                .read(),
                                            lookup_value: p.add(122).read(),
                                            selector_rounds: p
                                                .add(123)
                                                .cast::<[[u128; 5]; 12]>()
                                                .read(),
                                            selectors: p.add(183).cast::<[u128; 4]>().read(),
                                            product_remainder: p.add(27).read(),
                                            product_rounds: p
                                                .add(28)
                                                .cast::<[[u128; 3]; 12]>()
                                                .read(),
                                            factors: p.add(64).cast::<[u128; 2]>().read(),
                                        }
                                    })
                                    .collect(),
                                margins: (0..roots.len())
                                    .map(|g| {
                                        let data =
                                            Metal::contents::<u128>(&margin.as_ref().unwrap().6)
                                                .add(g * 96);
                                        MarginProof {
                                            claim: data.read(),
                                            rounds: data.add(1).cast::<[[u128; 3]; 16]>().read(),
                                            values: data.add(49).cast::<[u128; 47]>().read(),
                                        }
                                    })
                                    .collect(),
                                raw_claim: Metal::contents::<u128>(&claim).read(),
                                product: ProductProof {
                                    rounds: std::slice::from_raw_parts(
                                        Metal::contents(&messages),
                                        domain.ilog2() as usize,
                                    )
                                    .to_vec(),
                                    digest: Metal::contents::<[u8; 32]>(&chain).read(),
                                    evaluations: [
                                        Metal::contents::<u128>(&a).read(),
                                        Metal::contents::<u128>(&b).read(),
                                    ],
                                    gpu_seconds,
                                },
                            },
                        ),
                        scores: std::slice::from_raw_parts(Metal::contents(&scores_out), k)
                            .to_vec(),
                        residuals,
                        selected: std::slice::from_raw_parts(Metal::contents(&ids), k).to_vec(),
                        gpu_seconds,
                        forward_gpu,
                        lookup_commit_gpu,
                        count: n,
                    },
                    roots,
                ))
            }
        }
    }
}
#[cfg(target_os = "macos")]
pub use metal::{Committed, Metal, PreparedOpening, ProvingTimes, Qwen3, RootKey, Trace};

// Each span selects one device source and its digit representation. Group offsets
// let one dispatch populate disjoint destinations, including all aligned gaps.
fn trace_spans(
    cols: u32,
    blocks: u32,
    ranks: u32,
    outer_ranks: u32,
    depth: u32,
    fold_depth: u32,
) -> (Vec<[u32; 6]>, u32, u32) {
    let inner_n = blocks * ranks * 64;
    let digit_count = cols * 64 * fold_depth;
    let outer = 64 * outer_ranks;
    let mut layout = Vec::with_capacity(7);
    let (mut dst, mut count) = (0u32, 0u32);
    for (kind, src, len, planes) in [
        (1, 0, digit_count, 1),
        (2, 0, 64 * blocks, depth),
        (3, 0, inner_n, depth),
        (7, outer + 48, outer, 128),
        (8, 64 + 48, 64, 128),
        (7, 2 * outer + 48, 32, 128),
        (8, 2 * 64 + 48, 32, 128),
    ]
    .into_iter()
    .take(if cols == 512 { 3 } else { 7 })
    {
        layout.push([count, kind, src, len, 64, dst]);
        dst += len * planes;
        count += len.div_ceil(128);
    }
    (layout, dst, count)
}
fn recursive_spans(
    d: u32,
    ranks: u32,
    depth: u32,
    z: u32,
    ends: &[u32; 9],
) -> (Vec<[u32; 6]>, u32, u32) {
    let mut spans = Vec::new();
    let (mut groups, mut at) = (0u32, 0u32);
    let mut push = |kind, offset, width: u32, ring, digits| {
        if width != 0 {
            spans.push([groups, kind, offset, width, ring, at]);
            at += width * digits;
            groups += width.div_ceil(128);
        }
        at
    };
    for (i, blocks) in ends.windows(2).enumerate() {
        push(1, i as u32 * z, z, 1, 1);
        let n = blocks[1] - blocks[0];
        push(2, blocks[0] * 64, n * 64, 64, depth);
        let end = push(3, blocks[0] * ranks * d, n * ranks * d, d, depth);
        push(0, 0, end.next_multiple_of(65536) - end, 1, 1);
    }
    push(4, 0, 64, 64, depth);
    push(4, 64, ranks * d, d, depth);
    for stage in 0..3 {
        for (kind, outer, ring) in [(5, 128, d), (6, d, 64)] {
            let (start, n, degree) = match stage {
                0 => (0, outer, ring),
                1 => (outer, 32, 32),
                _ => (outer + 32, 16, 16),
            };
            push(kind, start, n, degree, depth);
        }
        if stage < 2 {
            for (kind, outer) in [(7, 128), (8, d)] {
                let n = if stage == 0 { outer } else { 32 };
                push(
                    kind,
                    outer + 48 + if stage == 0 { 0 } else { outer },
                    n,
                    n,
                    128,
                );
            }
        }
    }
    let cursor = push(0, 0, 0, 1, 1);
    let end = push(0, 0, cursor.next_multiple_of(64) - cursor, 1, 1);
    (spans, end, groups)
}

fn witness_spans([p, b, s, r, c, d]: [u32; 6]) -> (Vec<[u32; 6]>, u32, u32) {
    let mut spans = Vec::new();
    let mut groups = 0;
    let mut cursor = 0;
    let mut emit = |src, offset, n: u32, ring, depth| {
        if n != 0 {
            spans.push([groups, src, offset, n, ring, cursor]);
            groups += n.div_ceil(128);
            cursor += n * depth;
        }
        cursor
    };
    let z = c * d * if d == 512 { 2 } else { 3 };
    for chunk in 0..8 {
        let start = chunk * b / 8;
        let end = (chunk + 1) * b / 8;
        let mut at = emit(1, chunk * z, z, 1, 1);
        for (src, ranks, slices) in [(2, 1, 1), (3, r, s)] {
            for poly in 0..p {
                for block in start..end {
                    let per = b / slices;
                    let physical = (block / per * p + poly) * per + block % per;
                    at = emit(src, physical * ranks * d, ranks * d, 128, 43);
                }
            }
        }
        emit(0, 0, at.next_multiple_of(32768) - at, 1, 1);
    }
    emit(4, 0, (1 + r) * d, d, 43);
    let mut at = 0;
    for (ring, offset) in [(128, 0), (32, 128), (16, 160)] {
        for (src, slices) in [(5, s), (6, 1)] {
            let skip = if ring == 128 { 0 } else { (slices - 1) * 128 };
            let width = if ring == 128 { slices * 128 } else { ring };
            at = emit(src, 16 + skip + offset, width, ring, 43);
        }
        if ring != 16 {
            for (src, slices) in [(7, s), (8, 1)] {
                let before = if ring == 32 { slices * 128 } else { 0 };
                let width = if ring == 32 { 32 } else { slices * 128 };
                at = emit(src, 16 + slices * 128 + 48 + before, width, width, 128);
            }
        }
    }
    let size = emit(0, 0, at.next_multiple_of(128) - at, 1, 1);
    (spans, size, groups)
}

/// Weight multiplying w(w+1) at a relation Sumcheck point (low bits first).
pub fn root_digit_weight(
    anchor: &[u128],
    point: &[u128],
    binary: u128,
    mix: u128,
) -> Result<u128, String> {
    let layout = match anchor.len() {
        20 => [2, 8, 4, 1, 2, 512],
        22 => [47, 2, 2, 3, 256, 128],
        _ => return Err("unknown root relation domain".into()),
    };
    if point.len() != anchor.len()
        || anchor
            .iter()
            .chain(point)
            .chain([&binary, &mix])
            .any(|&x| x >= MODULUS)
    {
        return Err("invalid root digit evaluation".into());
    }
    Ok(digit_weight(
        anchor,
        point,
        binary,
        mix,
        &witness_spans(layout).0,
    ))
}
fn digit_weight(
    anchor: &[u128],
    point: &[u128],
    binary: u128,
    mix: u128,
    spans: &[[u32; 6]],
) -> u128 {
    // For a bound n, accumulate the product weights at all Boolean indices < n.
    let prefix = |n: u32| {
        let (mut less, mut total) = (0, 1);
        for (i, (&r, &x)) in anchor.iter().zip(point).enumerate() {
            let lo = mul(sub(1, r), sub(1, x));
            let hi = mul(r, x);
            less = if n & (1 << i) == 0 {
                mul(lo, less)
            } else {
                add(mul(lo, total), mul(hi, less))
            };
            total = mul(total, add(lo, hi));
        }
        (less, total)
    };
    let mut restricted = 0;
    for [_, kind, _, width, _, start] in spans.iter().copied() {
        if kind >= 7 {
            restricted = add(
                restricted,
                sub(prefix(start + 128 * width).0, prefix(start).0),
            );
        }
    }
    add(mul(mix, prefix(0).1), mul(binary, restricted))
}

fn add(a: u128, b: u128) -> u128 {
    let (s, c) = a.overflowing_add(b);
    if c || s >= MODULUS {
        s.wrapping_sub(MODULUS)
    } else {
        s
    }
}
fn sub(a: u128, b: u128) -> u128 {
    if a >= b {
        a - b
    } else {
        MODULUS - (b - a)
    }
}
fn mul(a: u128, b: u128) -> u128 {
    let lo = |x: u128| x as u64 as u128;
    let (ah, bh) = (a >> 64, b >> 64);
    let p = lo(a) * lo(b);
    let x = ah * lo(b) + (p >> 64);
    let y = lo(a) * bh + lo(x);
    let high = ah * bh + (x >> 64) + (y >> 64);
    let low = lo(p) | (y << 64);
    let k = u128::MAX - MODULUS + 1;
    let t = (high >> 64) * k + (lo(high) * k >> 64);
    add(
        add(low % MODULUS, (lo(lo(high) * k) | (t << 64)) % MODULUS),
        (t >> 64) * k,
    )
}
fn profile(vars: usize, seed: [u8; 32]) -> ([u8; 320], &'static [u8; 247]) {
    let (mut descriptor, profile) = if vars == 13 {
        (
            *include_bytes!("../parameters/onehot-13.descriptor"),
            include_bytes!("../parameters/onehot-13.header"),
        )
    } else {
        (
            *include_bytes!("../parameters/onehot-16.descriptor"),
            include_bytes!("../parameters/onehot-16.header"),
        )
    };
    let mut encoded_seed = [1; 33];
    encoded_seed[1..].copy_from_slice(&seed);
    descriptor[104..136].copy_from_slice(&hash(&encoded_seed));
    (descriptor, profile)
}
fn public_instance(descriptor: &[u8; 320], session: &[u8]) -> Vec<u8> {
    let mut instance = vec![
        252, 53, 11, 200, 45, 234, 72, 91, 58, 24, 179, 26, 120, 69, 232, 160, 45, 134, 49, 237,
        138, 221, 1, 52, 30, 69, 136, 30, 170, 195, 117, 126,
    ];
    instance.extend((session.len() as u64).to_le_bytes());
    instance.extend(session);
    instance.resize(instance.len().next_multiple_of(8), 0);
    let mut tag = [0; 32];
    let domain = b"akita-pcs/transcript/v8/sha3";
    tag[..domain.len()].copy_from_slice(domain);
    instance.extend(tag);
    instance.extend(320u64.to_le_bytes());
    instance.extend(descriptor);
    instance
}
fn permute(state: &mut [u64; 25]) {
    let mut lfsr = 1u8;
    for _ in 0..24 {
        let c: [u64; 5] = std::array::from_fn(|x| (0..5).fold(0, |a, y| a ^ state[5 * y + x]));
        for (i, v) in state.iter_mut().enumerate() {
            *v ^= c[(i + 4) % 5] ^ c[(i + 1) % 5].rotate_left(1);
        }
        let (mut x, mut y, mut prev) = (1, 0, state[1]);
        for k in 1..=24 {
            (x, y) = (y, (2 * x + 3 * y) % 5);
            prev = std::mem::replace(&mut state[x + 5 * y], prev.rotate_left(k * (k + 1) / 2));
        }
        for row in state.chunks_exact_mut(5) {
            let old: [u64; 5] = row[..].try_into().unwrap();
            for x in 0..5 {
                row[x] = old[x] ^ (!old[(x + 1) % 5] & old[(x + 2) % 5]);
            }
        }
        for j in 0..7 {
            if lfsr & 1 != 0 {
                state[0] ^= 1u64 << ((1 << j) - 1);
            }
            lfsr = (lfsr << 1) ^ if lfsr >> 7 == 1 { 0x71 } else { 0 };
        }
    }
}
fn setup_prefix(seed: [u8; 32]) -> Vec<u8> {
    let mut prefix = Vec::new();
    let mut entry = |name: &[u8], v: &[u8]| {
        prefix.extend((name.len() as u64).to_le_bytes());
        prefix.extend(name);
        prefix.extend((v.len() as u64).to_le_bytes());
        prefix.extend(v);
    };
    entry(b"domain", b"akita/commitment/public-field-stream");
    entry(b"derivation", b"shake256-paged-v1");
    entry(b"page_field_elements", &4096u64.to_le_bytes());
    entry(b"seed", &seed);
    let mut modulus = [0; 32];
    modulus[16..].copy_from_slice(&MODULUS.to_be_bytes());
    entry(b"field", &modulus);
    entry(b"page", &[0; 8]);
    prefix.truncate(prefix.len() - 8);
    prefix
}

pub struct VerifierKey {
    seed: [u8; 32],
    matrix: Vec<u128>,
}

impl VerifierKey {
    /// Derive the public matrix for both supported schedules once per setup seed.
    pub fn new(seed: [u8; 32]) -> Self {
        let mut header = setup_prefix(seed);
        let offset = header.len();
        header.resize(offset + 8, 0);
        let mut matrix = vec![0; 6063 * 128];
        for (page, fields) in matrix.chunks_mut(4096).enumerate() {
            header[offset..].copy_from_slice(&(page as u64).to_le_bytes());
            let mut state = sponge(&header, 0x1f);
            let mut cursor = 0;
            let mut word = || {
                if cursor == 17 {
                    permute(&mut state);
                    cursor = 0;
                }
                cursor += 1;
                state[cursor - 1] as u128
            };
            for value in fields {
                loop {
                    let candidate = word() | (word() << 64);
                    if candidate < MODULUS {
                        *value = candidate;
                        break;
                    }
                }
            }
        }
        Self { seed, matrix }
    }
}

fn sponge(input: &[u8], domain: u8) -> [u64; 25] {
    let mut state = [0u64; 25];
    let mut blocks = input.chunks_exact(136);
    let mut absorb = |bytes: &[u8]| {
        for (lane, b) in state.iter_mut().zip(bytes.chunks_exact(8)) {
            *lane ^= u64::from_le_bytes(b.try_into().unwrap())
        }
        permute(&mut state);
    };
    for b in &mut blocks {
        absorb(b)
    }
    let tail = blocks.remainder();
    let mut end = [0u8; 136];
    end[..tail.len()].copy_from_slice(tail);
    end[tail.len()] ^= domain;
    end[135] ^= 128;
    absorb(&end);
    state
}
fn hash(input: &[u8]) -> [u8; 32] {
    let state = sponge(input, 6);
    std::array::from_fn(|i| state[i / 8].to_le_bytes()[i % 8])
}
fn draw_fields(digest: [u8; 32], count: usize) -> Vec<u128> {
    (0..count)
        .map(|i| {
            let mut bytes = [0; 40];
            bytes[..32].copy_from_slice(&digest);
            bytes[32..].copy_from_slice(&(i as u64).to_le_bytes());
            u128::from_le_bytes(hash(&bytes)[..16].try_into().unwrap()) % MODULUS
        })
        .collect()
}
pub struct ProductProof {
    /// Per round, the value at zero and the quadratic coefficient.
    pub rounds: Vec<[u128; 2]>,
    pub evaluations: [u128; 2],
    pub digest: [u8; 32],
    pub gpu_seconds: f64,
}
/// The last MLP reduces to its normalized input and residual branch. The digit
/// evaluations still require Akita openings at the returned points.
pub struct HeadClaims {
    pub down: Vec<DownClaim>,
    pub hidden_point: Vec<u128>,
    pub hidden_value: u128,
    pub margin_points: Vec<[u128; 16]>,
    pub norm: Vec<RmsClaim>,
}
macro_rules! fields {
    ($($f:ident),+) => {
        fn put(&self, out: &mut impl std::io::Write) -> std::io::Result<()> {
            $(self.$f.put(out)?;)+ Ok(())
        }
        fn get(input: &mut impl std::io::Read) -> std::io::Result<Self> {
            Ok(Self { $($f: Wire::get(input)?),+ })
        }
    };
}
macro_rules! wire_record {
    ($(#[$attr:meta])* pub struct $name:ident {
        $($(#[$doc:meta])* pub $field:ident: $ty:ty,)+
    }) => {
        $(#[$attr])* pub struct $name { $($(#[$doc])* pub $field: $ty,)+ }
        impl Wire for $name { fields!($($field),+); }
    };
}
wire_record! {
pub struct MarginProof {
    pub claim: u128,
    pub rounds: [[u128; 3]; 16],
    pub values: [u128; 47],
}
}
wire_record! {
pub struct RmsSquare {
    pub normalized: u128,
    pub remainder: u128,
    pub sum: u64,
    pub rounds: [[u128; 2]; 10],
    pub residual: u128,
}
}
pub struct RmsClaim {
    /// At the last ten coordinates of hidden_point: MLE of residual * norm_weight.
    pub numerator: u128,
    /// Signed division remainder at those coordinates, bound by the digit openings.
    pub remainder: u128,
    pub divisor: u64,
    pub position: u32,
    pub point: Vec<u128>,
    pub residual: u128,
}
wire_record! {
#[repr(C)]
pub struct ScoreProduct {
    /// First and second rounding remainders at the time challenge, then at the maximum.
    pub remainders: [u128; 4],
    pub rounds: [[u128; 2]; 7],
    pub query: u128,
    pub key: u128,
}
}
wire_record! {
#[repr(C)]
pub struct QueryProjection {
    pub square: u128,
    pub norm_remainder: u128,
    pub norm_rounds: [[u128; 2]; 7],
    pub projected: u128,
    pub projection_remainder: u128,
    pub projection_rounds: [[u128; 2]; 10],
    pub block_normalized: u128,
}
}
wire_record! {
pub struct RotationProduct {
    pub remainder: u128,
    pub rounds: Vec<[u128; 2]>,
    pub normalized: u128,
}
}
wire_record! {
pub struct KeyProjection {
    pub time: Vec<[u128; 3]>,
    pub evaluations: [u128; 7],
    pub squares: Vec<[u128; 3]>,
    pub projected: u128,
    pub remainder: u128,
    pub projection: [[u128; 2]; 10],
    pub normalized: u128,
}
}
wire_record! {
pub struct AttentionProduct {
    pub key: KeyProjection,
    pub rotation: [RotationProduct; 2],
    pub query: QueryProjection,
    pub qk: ScoreProduct,
    /// Maximum, its key position, score evaluation and distances to both lookup boundaries.
    pub score_interval: [u128; 5],
    pub exp_rounds: [[u128; 2]; 13],
    pub histogram: u128,
    pub key_rounds: Vec<[u128; 5]>,
    pub key_evaluations: [u128; 4],
    pub projection: [[u128; 2]; 10],
    pub normalized: u128,
    pub value_remainder: u128,
    pub mass: u128,
    pub quotient: u128,
    pub remainder: u128,
    pub weight: u128,
    pub value: u128,
    pub rounds: Vec<[u128; 2]>,
}
}
/// The value projection leaves a claim on the normalized input and its Q14 remainder.
/// The row mass and weighted sum use the exponential weight at the returned time point.
/// Division by the mass is checked against the committed attention digits.
pub struct AttentionClaim {
    /// Rotated Q and K at channel_point; K combines the time evaluation and the maximum position.
    pub channel_point: Vec<u128>,
    pub max_mix: u128,
    pub rotated: [u128; 2],
    pub score_remainders: [u128; 4],
    /// Before RoPE, Q is evaluated on channels and K on time followed by channels.
    pub rotation_points: [Vec<u128>; 2],
    pub key_input_point: Vec<u128>,
    pub key_projected_point: Vec<u128>,
    pub key_input: u128,
    /// Time evaluations of reciprocal, divisor, rounding remainder at the RoPE channel point and both sqrt slacks.
    pub key_statistics_point: Vec<u128>,
    pub key_statistics: [u128; 5],
    pub key_projection_remainder: u128,
    pub query_input_point: Vec<u128>,
    pub query_projected_point: Vec<u128>,
    pub query_input: u128,
    pub query_remainders: [u128; 2],
    pub pre_rotation: [u128; 2],
    pub rotation_remainders: [u128; 2],
    pub score: u128,
    pub max_score: u128,
    pub max_position: u32,
    pub gap_slacks: [u128; 2],
    pub table_point: Vec<u128>,
    pub key_point: Vec<u128>,
    pub key_evaluations: [u128; 4],
    /// Evaluation of the normalized block input over the causal prefix, zero padded after position.
    pub input_point: Vec<u128>,
    pub normalized: u128,
    pub value_remainder: u128,
    pub time: Vec<u128>,
    pub weight: u128,
    pub value: u128,
    pub remainder: u128,
    pub quotient: u128,
    pub mass: u128,
}
wire_record! {
#[repr(C)]
pub struct MiddleNorm {
    pub square: u128,
    pub remainder: u128,
    pub rounds: [[u128; 2]; 10],
    pub residual: u128,
}
}
#[repr(C)]
pub struct ResidualProjection<const N: usize> {
    pub skip: u128,
    pub remainder: u128,
    pub rounds: [[u128; 2]; N],
    pub activated: u128,
}
wire_record! {
pub struct ResidualNorm {
    pub time: Vec<[u128; 3]>,
    pub evaluations: [u128; 7],
    pub squares: Vec<[u128; 3]>,
    pub residual: u128,
}
}
wire_record! {
pub struct CausalProduct {
    pub digit_rounds:[[u128;2];4],
    pub digit_values:[u128;4],
    pub address_rounds: Vec<[u128;5]>,
    pub addresses: [u128;4],
    pub qkv_remainders: [u128; 2],
    pub qkv: Vec<[u128; 2]>,
    pub normalized_input: u128,
    pub input_norm: ResidualNorm,
    pub norms: [ResidualNorm; 2],
    pub rotations: [RotationProduct; 2],
    pub qk_remainders: [u128; 2],
    pub qk: Vec<[u128; 2]>,
    pub rotated: [u128; 2],
    pub key: Vec<[u128; 2]>,
    pub rotated_key: u128,
    pub interval: [u128; 4],
    pub exp: [[u128; 2]; 13],
    pub histogram: u128,
    pub value_remainder: u128,
    pub projection: [[u128; 2]; 10],
    pub normalized: u128,
    pub division: Vec<[u128; 3]>,
    pub statistics: [u128; 4],
    pub product: Vec<[u128; 3]>,
    pub factors: [u128; 2],
}
}
wire_record! {
pub struct InputProduct {
    pub blocks: Vec<BlockProduct>,
    pub norm: ResidualNorm,
    pub rounds: Vec<[u128; 2]>,
    pub value: u128,
}
}
wire_record! {
pub struct BlockProduct {
    pub digit_rounds: [[u128;2];4],
    pub digit_values: [u128;4],
    pub address_rounds: Vec<[u128; 5]>,
    pub addresses: [u128; 4],
    pub silu_slacks: [u128; 4],
    pub silu_rounds: [[u128; 2]; 14],
    pub silu_histogram: u128,
    pub causal: CausalProduct,
    pub post: ResidualNorm,
    pub preactivation: u128,
    pub affine_remainders: [u128; 2],
    pub affine_rounds: [[u128; 2]; 10],
    pub hidden: u128,
    pub gate_rounds: Vec<[u128; 3]>,
    pub gate_remainder: u128,
    pub factors: [u128; 2],
    pub projection: ResidualProjection<12>,
    pub attention_projection: ResidualProjection<11>,
}
}
wire_record! {
pub struct DownProof {
    pub input: InputProduct,
    pub middle: MiddleNorm,
    pub weighted_values: [AttentionProduct; 16],
    pub block_input: u128,
    pub attention_remainder: u128,
    pub attention_rounds: [[u128; 2]; 11],
    pub attention: u128,
    pub selector_rounds: [[u128; 5]; 12],
    pub selectors: [u128; 4],
    pub interval_slacks: [u128; 4],
    pub lookup_rounds: [[u128; 2]; 14],
    pub lookup_value: u128,
    pub preactivation: u128,
    pub gate_remainder: u128,
    pub up_remainder: u128,
    pub up_rounds: [[u128; 2]; 10],
    pub hidden: u128,
    pub product_remainder: u128,
    pub product_rounds: [[u128; 3]; 12],
    pub factors: [u128; 2],
    pub skip: u128,
    pub remainder: u128,
    pub rounds: [[u128; 2]; 12],
    pub gate: u128,
}
}
pub struct BlockClaim {
    /// Common address coordinates, most-significant bit first.
    pub digit_point: Vec<u128>,
    pub digit_values: [u128; 4],
    pub address_point: Vec<u128>,
    pub addresses: [u128; 4],
    pub silu_table_point: Vec<u128>,
    pub silu_histogram: u128,
    pub silu_slacks: [u128; 4],
    pub previous_input_point: Vec<u128>,
    pub previous_input_value: u128,
    pub previous_input_statistics: (Vec<u128>, [u128; 5]),
    pub qkv_input: (Vec<u128>, u128),
    pub qkv_remainders: [u128; 2],
    pub previous_projected_qk: [(Vec<u128>, u128); 2],
    pub previous_qk_numerators: [u128; 2],
    pub previous_qk_stats: [(Vec<u128>, [u128; 5]); 2],
    pub previous_head_norm: [(Vec<u128>, u128); 2],
    pub previous_rope_remainders: [u128; 2],
    pub previous_qk_remainders: [u128; 2],
    pub previous_causal_mass: u128,
    pub previous_rotated_query: (Vec<u128>, u128),
    pub previous_rotated_key: (Vec<u128>, u128),
    pub previous_exp_digit_point: Vec<u128>,
    pub previous_exp_digits: [u128; 4],
    pub previous_exp_address_point: Vec<u128>,
    pub previous_exp_addresses: [u128; 4],
    pub previous_exp_point: Vec<u128>,
    pub previous_exp_histogram: u128,
    pub previous_exp_interval: [u128; 4],
    pub previous_v_input_point: Vec<u128>,
    pub previous_v_input: u128,
    pub previous_v_remainder: u128,
    pub previous_statistics_point: Vec<u128>,
    pub previous_attention_statistics: [u128; 4],
    pub previous_pv_point: Vec<u128>,
    pub previous_pv_factors: [u128; 2],
    pub previous_value_point: Vec<u128>,
    pub previous_attention_value: u128,
    pub previous_block_input: u128,
    pub previous_attention_remainder: u128,
    pub previous_attention_point: Vec<u128>,
    pub previous_attention_residual: u128,
    pub previous_post_point: Vec<u128>,
    pub post_numerator: u128,
    pub input_numerator: u128,
    pub previous_post_stats: [u128; 5],
    pub previous_hidden_point: Vec<u128>,
    pub previous_hidden: u128,
    pub previous_preactivation: u128,
    pub previous_affine_remainders: [u128; 2],
    pub previous_factor_point: Vec<u128>,
    pub previous_factors: [u128; 2],
    pub previous_gate_remainder: u128,
    pub previous_mlp_point: Vec<u128>,
    pub previous_mlp: u128,
    pub previous_skip: u128,
    pub previous_remainder: u128,
}
pub struct DownClaim {
    pub blocks: Vec<BlockClaim>,
    pub previous_point: Vec<u128>,
    pub previous_residual: u128,
    pub input_statistics_point: Vec<u128>,
    pub input_numerator: u128,
    pub input_statistics: [u128; 5],
    /// Evaluation of the normalized block input, zero beyond this causal prefix.
    pub normalized_point: Vec<u128>,
    pub normalized: u128,
    pub block_input_point: Vec<u128>,
    pub middle_remainder: u128,
    pub weighted_values: Vec<AttentionClaim>,
    pub block_input: u128,
    pub attention_point: Vec<u128>,
    pub attention: u128,
    pub selector_point: [u128; 12],
    pub lookup_point: Vec<u128>,
    pub preactivation: u128,
    pub hidden_point: Vec<u128>,
    pub hidden: u128,
    pub factor_point: Vec<u128>,
    pub factors: [u128; 2],
    pub product_remainder: u128,
    pub position: u32,
    pub skip_point: Vec<u128>,
    pub skip: u128,
    pub gate_point: Vec<u128>,
    pub gate: u128,
    pub remainder: u128,
}
pub struct DigitOpening<'a> {
    pub heads: Vec<[u128; 8]>,
    pub original: [u128; 47],
    pub rounds: [[u128; 3]; 16],
    pub values: [u128; 47],
    pub proof: std::borrow::Cow<'a, [u8]>,
}
impl DigitOpening<'_> {
    fn write_to(&self, out: &mut impl std::io::Write) -> std::io::Result<()> {
        for head in &self.heads {
            head.put(out)?;
        }
        self.original.put(out)?;
        self.rounds.put(out)?;
        self.values.put(out)?;
        write_blob(out, &self.proof)
    }

    fn bind_heads(&self, root: &[u8; 256], point: &mut [u128; 16]) -> Result<(), String> {
        if self.heads.len() != 47 || self.heads.iter().flatten().any(|&v| v >= MODULUS) {
            return Err("invalid per-head evaluations".into());
        }
        let mut seed = hash(b"akita/rounding/heads/v1");
        for data in [
            root.to_vec(),
            point.iter().flat_map(|v| v.to_le_bytes()).collect(),
            self.heads
                .iter()
                .flatten()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        ] {
            let mut bytes = seed.to_vec();
            bytes.extend(data);
            seed = hash(&bytes);
        }
        point[11..14].copy_from_slice(&draw_fields(seed, 3));
        let weights = equality(&[point[13], point[12], point[11]]);
        for (v, h) in self.original.iter().zip(&self.heads) {
            if *v
                != h.iter()
                    .zip(&weights)
                    .fold(0, |s, (&x, &w)| add(s, mul(x, w)))
            {
                return Err("head evaluations do not interpolate to the opened value".into());
            }
        }
        Ok(())
    }
    fn onehot(
        &self,
        root: &[u8; 256],
        point: &[u128; 16],
        group: usize,
        live: usize,
        width: Option<usize>,
        prefix: Option<usize>,
        full: bool,
    ) -> Result<Vec<u128>, String> {
        let attention = prefix.is_some();
        if self
            .original
            .iter()
            .chain(self.rounds.iter().flatten())
            .chain(&self.values)
            .any(|&x| x >= MODULUS)
        {
            return Err("noncanonical lookup group".into());
        }
        let mut seed = hash(b"akita/silu/onehot/v1");
        let mut bytes = seed.to_vec();
        bytes.extend(root);
        seed = hash(&bytes);
        for fields in [point.as_slice(), self.original.as_slice()] {
            bytes.clear();
            bytes.extend(seed);
            for x in fields {
                bytes.extend(x.to_le_bytes());
            }
            seed = hash(&bytes);
        }
        let a = draw_fields(seed, 204);
        let active = if full { 1 } else { sub(1, mul(a[14], a[15])) };
        let mut claim = 0;
        let row_basis = if attention {
            equality(&a[4..16].iter().rev().copied().collect::<Vec<_>>())
        } else {
            Vec::new()
        };
        let n = live.next_power_of_two();
        let mut cached_tile = usize::MAX;
        let mut weight = 0;
        for c in 0..47 {
            let tile = (group * 47 + c) / width.unwrap_or(4);
            if attention {
                if tile != cached_tile {
                    cached_tile = tile;
                    weight = row_basis
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| {
                            let j = 4096 * tile + i;
                            let q = j / (16 * n);
                            q < live && j % n <= q
                        })
                        .fold(0, |w, (_, &v)| add(w, v));
                }
                claim = add(claim, mul(a[16 + c], weight));
            } else if tile < live {
                claim = add(claim, mul(a[16 + c], active));
            }
            claim = add(claim, mul(a[110 + c], self.original[c]));
        }
        let (r, _, end) = cubic_rounds(seed, claim, &self.rounds);
        let eq = |p: &[u128], q: &[u128]| {
            p.iter().zip(q).fold(1, |v, (&x, &y)| {
                mul(v, add(mul(x, y), mul(sub(1, x), sub(1, y))))
            })
        };
        let rows = eq(&a[4..16], &r[4..]);
        let boolean = mul(rows, eq(&a[..4], &r[..4]));
        let digit = if width.is_some() {
            (0..4).fold(0, |v, b| add(v, mul(1 << b, r[b])))
        } else {
            eq(&point[..4], &r[..4])
        };
        let whole = eq(&point[4..], &r[4..]);
        let mut terminal = 0;
        for (c, &o) in self.values.iter().enumerate() {
            let mut mass = a[16 + c];
            if width.is_none() && (group * 47 + c) % 4 == 3 {
                // A 14-bit SiLU address has a two-bit most significant digit.
                mass = add(
                    mass,
                    mul(
                        a[157 + c],
                        add(
                            if attention { mul(2, r[1]) } else { 0 },
                            add(mul(4, r[2]), mul(8, r[3])),
                        ),
                    ),
                );
            }
            let tile = (group * 47 + c) / width.unwrap_or(4);
            let cutoff =
                prefix.map_or(4096, |p| (16 * n * p).saturating_sub(tile * 4096).min(4096));
            let mut partial = 0;
            if cutoff == 4096 {
                partial = whole;
            } else if cutoff != 0 {
                // At bit b, the smaller b bits either form an unrestricted suffix
                // (cutoff bit one) or must themselves be below the cutoff.
                let mut total = 1;
                for b in 0..12 {
                    let (p, v) = (point[4 + b], r[4 + b]);
                    let (lo, hi) = (mul(sub(1, p), sub(1, v)), mul(p, v));
                    partial = if cutoff >> b & 1 == 0 {
                        mul(lo, partial)
                    } else {
                        add(mul(lo, total), mul(hi, partial))
                    };
                    total = mul(total, add(lo, hi));
                }
            }
            let linear = add(mul(rows, mass), mul(mul(digit, partial), a[110 + c]));
            terminal = add(
                terminal,
                mul(o, add(linear, mul(mul(boolean, a[63 + c]), sub(o, 1)))),
            );
        }
        if terminal != end {
            return Err("lookup one-hot constraint failed".into());
        }
        Ok(r)
    }
}
pub struct HeadProof<'a> {
    pub digit_openings: Vec<DigitOpening<'a>>,
    pub row_statistics: Vec<u64>,
    pub down: Vec<DownProof>,
    pub norm: Vec<RmsSquare>,
    pub margins: Vec<MarginProof>,
    pub raw_claim: u128,
    pub product: ProductProof,
}

// The model reduction uses fixed-width little-endian words. Only round lists
// and the 27 inner blocks have an encoded length; both fit in one byte.
trait Wire: Sized {
    fn put(&self, out: &mut impl std::io::Write) -> std::io::Result<()>;
    fn get(input: &mut impl std::io::Read) -> std::io::Result<Self>;
}
fn write_blob(out: &mut impl std::io::Write, bytes: &[u8]) -> std::io::Result<()> {
    let n = u32::try_from(bytes.len()).map_err(|_| wire_error())?;
    out.write_all(&n.to_le_bytes())?;
    out.write_all(bytes)
}
fn wire_error() -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        "invalid Qwen proof encoding",
    )
}
macro_rules! wire_word {
    ($t:ty) => {
        impl Wire for $t {
            fn put(&self, out: &mut impl std::io::Write) -> std::io::Result<()> {
                out.write_all(&self.to_le_bytes())
            }
            fn get(input: &mut impl std::io::Read) -> std::io::Result<Self> {
                let mut bytes = [0; std::mem::size_of::<Self>()];
                input.read_exact(&mut bytes)?;
                Ok(Self::from_le_bytes(bytes))
            }
        }
    };
}
wire_word!(u128);
wire_word!(u64);
wire_word!(u8);
impl<T: Wire, const N: usize> Wire for [T; N] {
    fn put(&self, out: &mut impl std::io::Write) -> std::io::Result<()> {
        for x in self {
            x.put(out)?;
        }
        Ok(())
    }
    fn get(input: &mut impl std::io::Read) -> std::io::Result<Self> {
        // Use a fallible iterator to avoid unsafe partial array initialization.
        read_items(N, input)?
            .try_into()
            .map_err(|_: Vec<T>| wire_error())
    }
}
fn read_items<T: Wire>(count: usize, input: &mut impl std::io::Read) -> std::io::Result<Vec<T>> {
    // Allocate as bytes arrive, including when the supplied file is truncated.
    let mut v = Vec::new();
    for _ in 0..count {
        v.push(T::get(input)?);
    }
    Ok(v)
}
impl<T: Wire> Wire for Vec<T> {
    fn put(&self, out: &mut impl std::io::Write) -> std::io::Result<()> {
        if self.len() > 32 {
            return Err(wire_error());
        }
        (self.len() as u8).put(out)?;
        for x in self {
            x.put(out)?;
        }
        Ok(())
    }
    fn get(input: &mut impl std::io::Read) -> std::io::Result<Self> {
        let n = u8::get(input)?;
        if n > 32 {
            return Err(wire_error());
        }
        read_items(n.into(), input)
    }
}
impl<const N: usize> Wire for ResidualProjection<N> {
    fields!(skip, remainder, rounds, activated);
}
fn digit_opening_heads<'a>(
    positions: &'a [u32],
    stats: &'a [u64],
    live: usize,
) -> std::io::Result<impl Iterator<Item = usize> + 'a> {
    if stats.len() != stored_words(live, &silu_offsets(live, stats)?) {
        return Err(wire_error());
    }
    let masks = &stats[ROW_WORDS * live..][..27];
    Ok(positions.iter().flat_map(move |&p| {
        masks
            .iter()
            .flat_map(move |&m| {
                lookup_groups(live, p as usize + 1, m)
                    .into_iter()
                    .enumerate()
                    .flat_map(|(kind, n)| std::iter::repeat_n(if kind >= 24 { 47 } else { 0 }, n))
            })
            .chain((0..16).flat_map(move |h| {
                (0..4)
                    .filter(move |&op| op != 1 || h == 0)
                    .flat_map(move |op| {
                        std::iter::repeat_n(
                            if op == 1 { 47 } else { 0 },
                            (11 * (p as usize + 1)).div_ceil(47),
                        )
                    })
            }))
    }))
}
fn model_shape(positions: &[u32]) -> std::io::Result<(usize, usize)> {
    let max = *positions.iter().max().ok_or_else(wire_error)?;
    if max >= 40960 {
        return Err(wire_error());
    }
    let live = max as usize + 1;
    let groups = positions
        .len()
        .checked_mul(151937 * 11 + 702464 + 1152 * live.next_power_of_two())
        .ok_or_else(wire_error)?
        .div_ceil(47 * 4096);
    Ok((live, groups))
}
impl<'a> HeadProof<'a> {
    fn silu_root(&self, live: usize, layer: usize, group: usize) -> [u8; 256] {
        let slots = silu_offsets(live, &self.row_statistics).expect("validated layer masks");
        let at = ROW_WORDS * live + 27 + (slots[layer] + group) * 32;
        let mut root = [0; 256];
        for (dst, &v) in root
            .chunks_exact_mut(8)
            .zip(&self.row_statistics[at..at + 32])
        {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        root
    }
    fn write_relations(&self, mut out: impl std::io::Write) -> std::io::Result<()> {
        for x in &self.down {
            x.put(&mut out)?;
        }
        for x in &self.norm {
            x.put(&mut out)?;
        }
        for x in &self.margins {
            x.put(&mut out)?;
        }
        self.raw_claim.put(&mut out)?;
        self.product.rounds.put(&mut out)?;
        self.product.evaluations.put(&mut out)?;
        self.product.digest.put(&mut out)
    }
    fn read_body(
        mut input: &'a [u8],
        positions: &[u32],
        live: usize,
        groups: usize,
    ) -> std::io::Result<Self> {
        let k = positions.len();
        let mut digit_openings = Vec::new();
        let mut row_statistics = read_items(ROW_WORDS * live + 27, &mut input)?;
        let slots = silu_offsets(live, &row_statistics)?;
        for _ in 0..32 * slots[28] {
            row_statistics.push(Wire::get(&mut input)?);
        }
        for count in digit_opening_heads(positions, &row_statistics, live)? {
            let heads = read_items(count, &mut input)?;
            let original = Wire::get(&mut input)?;
            let rounds = Wire::get(&mut input)?;
            let values = Wire::get(&mut input)?;
            let n = u32::from_le_bytes(Wire::get(&mut input)?) as usize;
            let proof = input.split_off(..n).ok_or_else(wire_error)?.into();
            digit_openings.push(DigitOpening {
                heads,
                original,
                rounds,
                values,
                proof,
            });
        }
        let head = Self {
            digit_openings,
            row_statistics,
            down: read_items(k, &mut input)?,
            norm: read_items(k, &mut input)?,
            margins: read_items(groups, &mut input)?,
            raw_claim: Wire::get(&mut input)?,
            product: ProductProof {
                rounds: Wire::get(&mut input)?,
                evaluations: Wire::get(&mut input)?,
                digest: Wire::get(&mut input)?,
                gpu_seconds: 0.0,
            },
        };
        if !input.is_empty() {
            return Err(wire_error());
        }
        Ok(head)
    }
}
pub struct LayerWeights<'a> {
    pub qkv: [&'a [i16]; 3],
    pub head_norm: [&'a [i32; 128]; 2],
    pub attention: &'a [i16],
    pub gate: &'a [i16],
    pub up: &'a [i16],
    pub down: &'a [i16],
    pub input_norm: &'a [i32; 1024],
    pub post_norm: &'a [i32; 1024],
}
impl LayerWeights<'_> {
    fn valid(&self) -> bool {
        self.qkv
            .iter()
            .map(|w| w.len())
            .eq([2048 * 1024, 1024 * 1024, 1024 * 1024])
            && self.attention.len() == 1024 * 2048
            && [self.up, self.gate, self.down]
                .iter()
                .all(|w| w.len() == 3072 * 1024)
    }
}

fn verify_silu(
    seed: [u8; 32],
    slacks: [u128; 4],
    preactivation: u128,
    activated: u128,
    mix: &[u128],
    messages: &[[u128; 2]; 14],
    histogram: u128,
) -> Result<(Vec<u128>, [u8; 32]), String> {
    if histogram >= MODULUS || slacks.iter().any(|&x| x >= MODULUS) {
        return Err("noncanonical SiLU witness".into());
    }
    let [u0, v0, u1, v1] = slacks;
    let column_claims = [
        sub(preactivation, add(u0, u1)),
        sub(activated, u1),
        add(u0, v0),
        add(u1, v1),
    ];
    let target = column_claims
        .iter()
        .zip(mix)
        .fold(0, |acc, (&v, &m)| add(acc, mul(v, m)));
    let (lookup_point, digest, value) = product_rounds(seed, target, messages)?;
    let mut cols = [0; 4];
    for (key, basis) in equality(&lookup_point).into_iter().enumerate() {
        let values = match key {
            8194 => [262176, 262176, 0, 0xfffffff - 262176],
            8193.. => [-0xfffffff, 0, 0xfffffff - 262176, 0],
            _ => {
                let t = key as i32 - 4096;
                let lo = t * 64 - 32 + i32::from(t <= 0);
                let x = f64::from(t) / 256.;
                [
                    lo,
                    (16384. * x / (1. + (-x).exp())).round() as i32,
                    t * 64 + 32 - i32::from(t >= 0) - lo,
                    0,
                ]
            }
        };
        for (col, v) in cols.iter_mut().zip(values) {
            let m = mul(basis, u128::from(v.unsigned_abs()));
            *col = if v < 0 { sub(*col, m) } else { add(*col, m) };
        }
    }
    let table = cols
        .into_iter()
        .zip(mix)
        .fold(0, |a, (v, &m)| add(a, mul(v, m)));
    if value != mul(table, histogram) {
        return Err("SiLU table sumcheck failed".into());
    }
    Ok((lookup_point, digest))
}

impl VerifierKey {
    /// Verify a Qwen proof for the claimed greedy IDs using the public model and tokens.
    pub fn verify_model_bytes(
        &self,
        table: &[i16],
        norm_weights: &[i32; 1024],
        layers: &[LayerWeights<'_>; 28],
        embeddings: &[i16],
        checkpoint_digest: [u8; 32],
        tokens: &[u32],
        positions: &[u32],
        ids: &[u32],
        file: &[u8],
    ) -> Result<(), String> {
        let mut input = file
            .strip_prefix(b"AKQRED24")
            .ok_or("wrong Qwen proof format")?;
        if ids.len() != positions.len() || positions.iter().any(|&p| p as usize >= tokens.len()) {
            return Err("invalid output position".into());
        }
        let (live, groups) = model_shape(positions).map_err(|e| e.to_string())?;
        let scores: Vec<_> = input
            .split_off(..positions.len().checked_mul(4).ok_or("too many positions")?)
            .ok_or("truncated selected scores")?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| i32::from_le_bytes(*v))
            .collect();
        let mut roots = Vec::new();
        let mut openings = Vec::new();
        for _ in 0..groups {
            let header = input
                .split_off(..260)
                .ok_or("truncated Akita group header")?;
            roots.push(header[..256].try_into().unwrap());
            let len = u32::from_le_bytes(header[256..].try_into().unwrap()) as usize;
            openings.push(input.split_off(..len).ok_or("truncated Akita opening")?);
        }
        let head =
            HeadProof::read_body(input, positions, live, groups).map_err(|e| e.to_string())?;
        self.reduce_model(
            table,
            norm_weights,
            layers,
            embeddings,
            checkpoint_digest,
            tokens,
            positions,
            ids,
            &scores,
            &roots,
            &head,
            &openings,
        )
    }
    fn reduce_model(
        &self,
        table: &[i16],
        norm_weights: &[i32; 1024],
        layers: &[LayerWeights<'_>; 28],
        embeddings: &[i16],
        context: [u8; 32],
        tokens: &[u32],
        positions: &[u32],
        ids: &[u32],
        scores: &[i32],
        roots: &[[u8; 256]],
        head: &HeadProof,
        openings: &[impl AsRef<[u8]>],
    ) -> Result<(), String> {
        if openings.len() != roots.len() {
            return Err("wrong number of greedy openings".into());
        }
        let claims = reduce_greedy_head(
            table,
            norm_weights,
            layers,
            embeddings,
            context,
            self.seed,
            tokens,
            positions,
            ids,
            scores,
            roots,
            head,
        )?;
        let live = 1 + *positions.iter().max().unwrap() as usize;
        if !digit_opening_heads(positions, &head.row_statistics, live)
            .map_err(|e| e.to_string())?
            .eq(head.digit_openings.iter().map(|r| r.heads.len()))
        {
            return Err("wrong lookup opening count".into());
        }
        // Run model identities first so malformed arithmetic can be rejected before
        // the recursive PCS verifier. Every queued point is verified before return.
        let mut queries = Vec::with_capacity(head.digit_openings.len());
        let rounding_rows = |queries: &mut Vec<([u8; 256], Vec<u128>)>,
                             records: &mut std::slice::Iter<'_, DigitOpening<'_>>,
                             layer: usize,
                             kind: usize,
                             start: usize,
                             groups: usize,
                             prefix_rows: usize,
                             channel: &[u128],
                             by_head: bool,
                             fixed_head: Option<usize>|
         -> Result<Vec<[u128; 7]>, String> {
            let mut point = [0; 16];
            for (bit, &v) in channel.iter().rev().enumerate() {
                point[4 + bit] = v;
            }
            point[14] = mul(16, inverse(17));
            point[15] = mul(256, inverse(257));
            if let Some(h) = fixed_head {
                for b in 0..3 {
                    point[11 + b] = ((h >> b) & 1) as u128;
                }
            }
            let wide = kind >= 27;
            let width = if wide { 13 } else { 11 };
            let head_count = if by_head { 8 } else { 1 };
            let mut values = vec![[0; 7]; prefix_rows * head_count];
            for group in 0..groups {
                let record = records.next().unwrap();
                let root = head.silu_root(live, layer, start + group);
                let mut point = point;
                if by_head {
                    record.bind_heads(&root, &mut point)?;
                }
                let terminal =
                    record.onehot(&root, &point, group, live, Some(width), None, true)?;
                queries.push((root, terminal));
                for (c, original) in record.original.iter().enumerate() {
                    let fields = if by_head {
                        &record.heads[c][..]
                    } else {
                        std::slice::from_ref(original)
                    };
                    let col = 47 * group + c;
                    for (h, &v) in fields.iter().enumerate() {
                        if let Some(row) = values.get_mut((col / width) * head_count + h) {
                            let j = col % width;
                            let (slot, limb) = if j < 4 {
                                (j / 2, j % 2)
                            } else if j < width - 3 {
                                let limbs = if wide { 3 } else { 2 };
                                (2 + (j - 4) / limbs, (j - 4) % limbs)
                            } else {
                                (4 + j - (width - 3), 0)
                            };
                            row[slot] = add(row[slot], mul(4369u128 << (16 * limb), v));
                        }
                    }
                }
            }
            Ok(values)
        };
        fn rounded(
            [lo, hi, left, right, p, n, z]: [u128; 7],
            d: u128,
        ) -> Result<(u128, u128), String> {
            let q = sub(add(lo, p), mul(0xfffffff, n));
            if add(add(p, n), z) != 1
                || add(hi, q) != sub(mul(0xfffffff, p), n)
                || add(left, right) != add(2 * (d - 1), add(p, n))
            {
                return Err("residual branch sign or rounding range failed".into());
            }
            let twice_rem = sub(sub(left, d - 1), p);
            Ok((q, twice_rem))
        }
        let mut records = head.digit_openings.iter();
        for (output, (row, &pos)) in claims.down.iter().zip(positions).enumerate() {
            for (layer, block) in row.blocks.iter().rev().enumerate() {
                let depth = block.address_point.len() - 12;
                let time = equality(&block.address_point[..depth]);
                let point: [u128; 16] = std::array::from_fn(|b| {
                    if b < 4 {
                        block.digit_point[3 - b]
                    } else {
                        block.address_point[depth + 15 - b]
                    }
                });
                let mut digits = [0; 4];
                for group in 0..silu_groups(pos as usize + 1) {
                    let record = records.next().unwrap();
                    let root = head.silu_root(live, layer, group);
                    let terminal = record.onehot(&root, &point, group, live, None, None, false)?;
                    queries.push((root, terminal));
                    for (c, &v) in record.original.iter().enumerate() {
                        let col = 47 * group + c;
                        if col / 4 <= pos as usize {
                            digits[col % 4] = add(digits[col % 4], mul(time[col / 4], v));
                        }
                    }
                }
                let mask = head.row_statistics[ROW_WORDS * live + layer];
                let planes: Vec<usize> = (0..28).filter(|b| mask >> b & 1 != 0).collect();
                let (time, channel) = block.previous_factor_point.split_at(depth);
                let time = equality(time);
                let point = std::array::from_fn(|b| if b < 4 { 0 } else { channel[15 - b] });
                let mut slacks = [0; 4];
                for group in 0..((pos as usize + 1) * planes.len()).div_ceil(47) {
                    let record = records.next().unwrap();
                    let root = head.silu_root(live, layer, silu_groups(live) + group);
                    let terminal = record.onehot(
                        &root,
                        &point,
                        group,
                        live,
                        Some(planes.len()),
                        None,
                        false,
                    )?;
                    queries.push((root, terminal));
                    for (c, &v) in record.original.iter().enumerate() {
                        let col = group * 47 + c;
                        let row = col / planes.len();
                        if row <= pos as usize {
                            let plane = planes[col % planes.len()];
                            slacks[plane / 7] = add(
                                slacks[plane / 7],
                                mul(mul(v, time[row]), 1 << (4 * (plane % 7))),
                            );
                        }
                    }
                }
                if slacks != block.silu_slacks {
                    return Err("SiLU interval differs from bounded slack digits".into());
                }
                let counts = lookup_groups(live, live, mask);
                let prefix = lookup_groups(live, pos as usize + 1, mask);
                let planes: Vec<usize> = (0..16).filter(|b| (mask >> 32) >> b & 1 != 0).collect();
                for kind in 2..4 {
                    let range = kind == 3;
                    let coords = if range {
                        let mut p = block.previous_pv_point[..4].to_vec();
                        p.extend_from_slice(&block.previous_statistics_point[..depth]);
                        p.extend_from_slice(&block.previous_pv_point[4..]);
                        p
                    } else {
                        block.previous_exp_address_point.clone()
                    };
                    let global = live.next_power_of_two().ilog2() as usize;
                    let mut bits = Vec::new();
                    bits.extend(std::iter::repeat_n(0, global - depth));
                    bits.extend_from_slice(&coords[4..4 + depth]);
                    bits.extend_from_slice(&coords[..4]);
                    bits.extend(std::iter::repeat_n(0, global - depth));
                    bits.extend_from_slice(&coords[4 + depth..]);
                    bits.reverse();
                    bits.resize(bits.len().max(12), 0);
                    let point = std::array::from_fn(|j| {
                        if j < 4 {
                            if range {
                                0
                            } else {
                                block.previous_exp_digit_point[3 - j]
                            }
                        } else {
                            bits[j - 4]
                        }
                    });
                    bits[12..].reverse();
                    let tiles = equality(&bits[12..]);
                    let width = if range { planes.len() + 52 } else { 4 };
                    let mut accum = [0; 16];
                    for group in 0..prefix[kind] {
                        let record = records.next().unwrap();
                        let root = head.silu_root(
                            live,
                            layer,
                            counts[..kind].iter().sum::<usize>() + group,
                        );
                        let r = record.onehot(
                            &root,
                            &point,
                            group,
                            live,
                            range.then_some(width),
                            Some(pos as usize + 1),
                            false,
                        )?;
                        queries.push((root, r));
                        for (c, &v) in record.original.iter().enumerate() {
                            let col = 47 * group + c;
                            if col / width >= attention_tiles(live, pos as usize + 1) {
                                continue;
                            }
                            let term = mul(v, tiles[col / width]);
                            let digit = col % width;
                            let (index, scale) = if range && digit >= planes.len() {
                                let (side, col, scale) = qk_digit_column(digit - planes.len());
                                (2 + 7 * side + col, scale)
                            } else if range {
                                (planes[digit] / 8, 1 << (4 * (planes[digit] % 8)))
                            } else {
                                (digit, 1)
                            };
                            accum[index] = add(accum[index], mul(term, scale));
                        }
                    }
                    if range {
                        if accum[..2] != block.previous_exp_interval[2..] {
                            return Err("causal score gap outside its exponential interval".into());
                        }
                        let score = block.previous_exp_interval[1];
                        let [r1, r2] = block.previous_qk_remainders;
                        let first = mul(add(mul(16384, score), r2), INV_1448);
                        let active = block.previous_causal_mass;
                        for (base, quotient, rem, bound) in
                            [(2, first, r1, 0xffff_ffff), (9, score, r2, 0x0fff_ffff)]
                        {
                            let (p, n, z) = (accum[base + 4], accum[base + 5], accum[base + 6]);
                            if add(add(p, n), z) != active
                                || accum[base..base + 4]
                                    != [
                                        add(sub(quotient, p), mul(bound, n)),
                                        sub(sub(mul(bound, p), n), quotient),
                                        add(add(mul(8191, active), rem), p),
                                        add(sub(mul(8191, active), rem), n),
                                    ]
                            {
                                return Err("causal QK quotient or rounding interval failed".into());
                            }
                        }
                    } else if accum[..4] != block.previous_exp_digits {
                        return Err("exponential digits differ from Akita columns".into());
                    }
                }
                // Each column holds four hexadecimal digits in its upper two row bits.
                // eq at 16/17 and 256/257 weights them by [1,16,256,4096]/4369.
                let next = if layer == 26 {
                    (
                        &row.normalized_point,
                        row.normalized,
                        &row.input_statistics_point[..],
                        row.input_statistics[2],
                        row.input_numerator,
                    )
                } else {
                    let next = &row.blocks[25 - layer];
                    (
                        &next.qkv_input.0,
                        next.qkv_input.1,
                        &next.previous_input_statistics.0[..],
                        next.previous_input_statistics.1[2],
                        next.input_numerator,
                    )
                };
                let post = (
                    &block.previous_hidden_point,
                    block.previous_hidden,
                    &block.previous_post_point[..],
                    block.previous_post_stats[2],
                    block.post_numerator,
                );
                let (out_point, out) = if layer == 26 {
                    (&row.previous_point, row.previous_residual)
                } else {
                    let next_block = &row.blocks[25 - layer];
                    (
                        &next_block.previous_input_point,
                        next_block.previous_input_value,
                    )
                };
                fn fixed(
                    p: &Vec<u128>,
                    depth: usize,
                    q: u128,
                    r: u128,
                ) -> (&Vec<u128>, u128, &[u128], u128, u128) {
                    (p, q, &p[..depth], r, add(mul(16384, q), r))
                }
                let attention = fixed(
                    &block.previous_attention_point,
                    depth,
                    sub(
                        block.previous_attention_residual,
                        block.previous_block_input,
                    ),
                    block.previous_attention_remainder,
                );
                let mlp = fixed(
                    out_point,
                    depth,
                    sub(out, block.previous_skip),
                    block.previous_remainder,
                );
                let (kp, kq) = &block.previous_projected_qk[1];
                let key = fixed(kp, depth, *kq, block.qkv_remainders[1]);
                let pv = &block.previous_pv_point;
                let mut vp = pv[4..].to_vec();
                vp.extend_from_slice(&pv[..3]);
                vp.extend_from_slice(&block.previous_value_point[depth + 4..]);
                let value = fixed(
                    &vp,
                    depth,
                    block.previous_pv_factors[1],
                    block.previous_v_remainder,
                );
                let (qp, q) = &block.previous_projected_qk[0];
                let query = fixed(qp, depth, *q, block.qkv_remainders[0]);
                let gate = fixed(
                    &block.previous_factor_point,
                    depth,
                    block.previous_preactivation,
                    block.previous_affine_remainders[0],
                );
                let up = fixed(
                    &block.previous_factor_point,
                    depth,
                    block.previous_factors[1],
                    block.previous_affine_remainders[1],
                );
                let product = fixed(
                    &block.previous_mlp_point,
                    depth,
                    block.previous_mlp,
                    block.previous_gate_remainder,
                );
                let (point, q) = &block.previous_rotated_query;
                let rq = fixed(point, depth, *q, block.previous_rope_remainders[0]);
                let (point, q) = &block.previous_rotated_key;
                let rk = fixed(point, depth, *q, block.previous_rope_remainders[1]);
                let head_norm = |side: usize| {
                    let (qp, q) = &block.previous_head_norm[side];
                    let (rp, stats) = &block.previous_qk_stats[side];
                    (
                        qp,
                        *q,
                        rp.as_slice(),
                        stats[2],
                        block.previous_qk_numerators[side],
                    )
                };
                let mut kind = 3;
                for (relation, sections) in [
                    (post, 1),
                    (next, 1),
                    (attention, 1),
                    (mlp, 1),
                    (key, 1),
                    (value, 1),
                    (query, 2),
                    (gate, 3),
                    (up, 3),
                    (product, 3),
                    (rq, 2),
                    (rk, 1),
                    (head_norm(0), 2),
                    (head_norm(1), 1),
                    (
                        (
                            &block.previous_value_point,
                            block.previous_attention_value,
                            block.previous_statistics_point.as_slice(),
                            block.previous_attention_statistics[3],
                            block.previous_attention_statistics[2],
                        ),
                        2,
                    ),
                ] {
                    let (qp, quotient, rp, rem, num) = relation;
                    let by_head = kind >= 23;
                    let (qt, channel) = qp.split_at(if by_head { qp.len() - 7 } else { depth });
                    let (upper, channel) = channel.split_at(channel.len().saturating_sub(10));
                    let weights = if by_head {
                        vec![1; sections]
                    } else {
                        equality(upper)
                    };
                    let mut reconstructed = [0; 3];
                    for (section, &weight) in weights[..sections].iter().enumerate() {
                        kind += 1;
                        let wide = kind >= 27;
                        let values = rounding_rows(
                            &mut queries,
                            &mut records,
                            layer,
                            kind,
                            counts[..kind].iter().sum(),
                            prefix[kind],
                            pos as usize + 1,
                            channel,
                            by_head,
                            None,
                        )?;
                        let qt = equality(qt);
                        let rt = equality(rp);
                        let mut totals = [0; 3];
                        for (row, [lo, hi, left, right, p, n, z]) in values.into_iter().enumerate()
                        {
                            let row = if by_head {
                                (row / 8) * (8 * sections) + 8 * section + row % 8
                            } else {
                                row
                            };
                            let d = if wide {
                                u128::from(
                                    head.row_statistics
                                        [(NORM_ROWS + ATTENTION_WORDS * layer) * live + row]
                                        & ((1u64 << 48) - 1),
                                )
                            } else if by_head {
                                let column = 26 * layer + if sections == 2 { 1 } else { 17 };
                                ((head.row_statistics[column * live + row] as u128 + 64) / 128
                                    + 268)
                                    .isqrt()
                            } else if kind < 6 {
                                let sum = head.row_statistics
                                    [(26 * layer + 25 * (kind - 4)) * live + row]
                                    as u128;
                                ((sum + 512) / 1024 + 268).isqrt()
                            } else {
                                16384
                            };
                            let (q, twice_rem) = rounded([lo, hi, left, right, p, n, z], d)?;
                            totals[0] = add(totals[0], mul(qt[row], q));
                            totals[1] = add(totals[1], mul(rt[row], twice_rem));
                            totals[2] = add(totals[2], mul(rt[row], mul(d, q)));
                        }

                        for (v, part) in reconstructed.iter_mut().zip(totals) {
                            *v = add(*v, mul(weight, part));
                        }
                    }
                    if reconstructed != [quotient, add(rem, rem), sub(num, rem)] {
                        return Err(format!("rounded value or remainder differs at layer {layer}, group kind {kind}"));
                    }
                }
                if digits != block.digit_values {
                    return Err("SiLU digits differ from committed columns".into());
                }
            }
            let mut value_rows = Vec::new();
            for (h, pv) in row.weighted_values.iter().enumerate() {
                let key = &head.down[output].weighted_values[h].key;
                let depth = pv.time.len();
                let (kt, kc) = pv.key_projected_point.split_at(depth);
                let (nt, nc) = pv.rotation_points[1].split_at(depth);
                let relations = [
                    (kc, kt, kt, key.projected, key.remainder, None),
                    (
                        &row.attention_point[4..],
                        pv.time.as_slice(),
                        pv.time.as_slice(),
                        pv.value,
                        pv.value_remainder,
                        None,
                    ),
                    (
                        nc,
                        nt,
                        pv.key_statistics_point.as_slice(),
                        pv.pre_rotation[1],
                        pv.key_statistics[2],
                        Some(key.evaluations[2]),
                    ),
                    (
                        pv.channel_point.as_slice(),
                        pv.time.as_slice(),
                        pv.time.as_slice(),
                        pv.rotated[1],
                        pv.rotation_remainders[1],
                        None,
                    ),
                ];
                for (op, (channel, qt, rt, q, r, num)) in relations.into_iter().enumerate() {
                    let by_head = op == 1;
                    let local_rows;
                    let rows = if by_head && h != 0 {
                        &value_rows
                    } else {
                        local_rows = rounding_rows(
                            &mut queries,
                            &mut records,
                            27,
                            4 + op,
                            op * (11 * live).div_ceil(47),
                            (11 * (pos as usize + 1)).div_ceil(47),
                            pos as usize + 1,
                            channel,
                            by_head,
                            Some(if by_head { 0 } else { h / 2 }),
                        )?;
                        if by_head {
                            value_rows = local_rows;
                            &value_rows
                        } else {
                            &local_rows
                        }
                    };
                    let mut qt = equality(qt);
                    let mut rt = equality(rt);
                    if op == 3 {
                        let t = pv.max_position as usize;
                        qt[t] = add(qt[t], pv.max_mix);
                        rt[t] = add(rt[t], pv.max_mix);
                    }
                    let mut totals = [0; 3];
                    for (t, row) in rows.chunks_exact(if by_head { 8 } else { 1 }).enumerate() {
                        let fields = row[if by_head { h / 2 } else { 0 }];
                        let d = if op == 2 {
                            ((head.row_statistics[26 * 27 * live + t * 8 + h / 2] as u128 + 64)
                                / 128
                                + 268)
                                .isqrt()
                        } else {
                            16384
                        };
                        let (x, y) = rounded(fields, d)?;
                        totals[0] = add(totals[0], mul(qt[t], x));
                        totals[1] = add(totals[1], mul(rt[t], y));
                        totals[2] = add(totals[2], mul(rt[t], mul(d, x)));
                    }
                    if totals[0] != q
                        || totals[1] != add(r, r)
                        || num.is_some_and(|n| totals[2] != sub(n, r))
                    {
                        return Err(format!(
                            "final attention rounding differs at head {h}, operation {op}"
                        ));
                    }
                }
            }
        }
        if queries.len() != head.digit_openings.len() {
            return Err("unconsumed lookup opening".into());
        }
        for ((root, point), record) in queries.iter().zip(&head.digit_openings) {
            verify_opening(self, b"silu", root, point, &record.values, &record.proof)?;
        }
        for (i, proof) in openings.iter().enumerate() {
            verify_opening(
                self,
                b"greedy",
                &roots[i],
                &claims.margin_points[i],
                &head.margins[i].values,
                proof.as_ref(),
            )?;
        }
        Ok(())
    }
}

/// Reduce every block against trusted Q14 weights and the public embeddings.
/// The returned lookup, division and range witnesses still require authentication.
/// Each digit group needs an Akita opening at its returned point against the corresponding root.
pub fn reduce_greedy_head(
    table: &[i16],
    norm_weights: &[i32; 1024],
    layers: &[LayerWeights<'_>; 28],
    embeddings: &[i16],
    context: [u8; 32],
    seed: [u8; 32],
    tokens: &[u32],
    positions: &[u32],
    ids: &[u32],
    scores: &[i32],
    roots: &[[u8; 256]],
    proof: &HeadProof,
) -> Result<HeadClaims, String> {
    let k = positions.len();
    let (live, groups) = model_shape(positions).map_err(|e| e.to_string())?;
    let final_layer = &layers[27];
    let [query_projection, key_projection, value_projection] = final_layer.qkv;
    let [query_norm, key_norm] = final_layer.head_norm;
    let LayerWeights {
        attention: attention_projection,
        gate: gate_projection,
        up: up_weights,
        down: down_weights,
        input_norm: input_weights,
        post_norm: middle_weights,
        ..
    } = *final_layer;
    if layers.iter().any(|l| !l.valid())
        || embeddings.len() != table.len()
        || proof.down.len() != k
        || table.len() != 151936 * 1024
        || k == 0
        || ids.len() != k
        || scores.len() != k
        || tokens.len() > 40960
        || tokens.iter().chain(ids).any(|&v| v >= 151936)
        || positions.iter().any(|&i| i as usize >= tokens.len())
        || groups != roots.len()
    {
        return Err("invalid greedy head statement".into());
    }
    if proof.row_statistics.len()
        != stored_words(
            live,
            &silu_offsets(live, &proof.row_statistics).map_err(|e| e.to_string())?,
        )
    {
        return Err("wrong model row table length".into());
    }
    let rotations = rope_table(live);
    let m = k.next_power_of_two().ilog2() as usize;
    if proof.product.rounds.len() != m + 10 {
        return Err("invalid head sumcheck length".into());
    }
    let mut digest = head_context(context, &profile(16, seed).0, tokens, positions);
    let mut bytes = digest.to_vec();
    for (&id, &score) in ids.iter().zip(scores) {
        bytes.extend(id.to_le_bytes());
        bytes.extend(score.to_le_bytes());
    }
    digest = hash(&bytes);
    bytes.clear();
    bytes.extend(digest);
    for chunk in proof.row_statistics.chunks(256) {
        let mut page = [0u8; 2048];
        for (out, &sum) in page.chunks_exact_mut(8).zip(chunk) {
            out.copy_from_slice(&sum.to_le_bytes());
        }
        bytes.extend(hash(&page[..chunk.len() * 8]));
    }
    digest = hash(&bytes);
    for root in roots {
        bytes.clear();
        bytes.extend(digest);
        bytes.extend(root);
        digest = hash(&bytes);
    }
    let points = draw_fields(digest, m + 19);
    bytes.clear();
    bytes.extend(digest);
    bytes.extend(proof.raw_claim.to_le_bytes());
    let point = proof
        .product
        .reduce_product(hash(&bytes), proof.raw_claim)?;
    let inner = equality(&point[m..]);
    let inner: Vec<_> = inner
        .into_iter()
        .map(|v| (v as u64, (v >> 64) as u64))
        .collect();
    let eval = |row: &[i16]| {
        let (mut low, mut high) = (0i128, 0i128);
        for (&v, &(a, b)) in row.iter().zip(&inner) {
            low += v as i128 * a as i128;
            high += v as i128 * b as i128;
        }
        let field = |v: i128| {
            if v < 0 {
                MODULUS - v.unsigned_abs()
            } else {
                v as u128
            }
        };
        add(field(low), mul(field(high), 1 << 64))
    };
    let vocab = equality(&points[m..m + 18]);
    let common = table
        .chunks_exact(1024)
        .zip(&vocab)
        .fold(0, |acc, (row, w)| add(acc, mul(*w, eval(row))));
    let mut expected = 0;
    for ((&id, p), r) in ids
        .iter()
        .zip(equality(&points[..m]))
        .zip(equality(&point[..m]))
    {
        let start = id as usize * 1024;
        let selected = mul(points[m + 18], eval(&table[start..start + 1024]));
        expected = add(expected, mul(mul(p, r), add(common, selected)));
    }
    if expected != proof.product.evaluations[1] {
        return Err("head weight evaluation differs".into());
    }
    if proof.margins.len() != roots.len() || proof.margins.iter().any(|g| g.claim >= MODULUS) {
        return Err("greedy margin claims differ from the output projection".into());
    }
    let row_weights = equality(&point[..m]);
    if proof.norm.len() != k
        || proof
            .norm
            .iter()
            .any(|r| r.normalized >= MODULUS || r.remainder >= MODULUS)
        || proof
            .norm
            .iter()
            .zip(row_weights)
            .fold(0, |v, (row, w)| add(v, mul(w, row.normalized)))
            != proof.product.evaluations[0]
    {
        return Err("normalized row evaluations differ from output head".into());
    }
    let mut transcript = proof.product.digest.to_vec();
    for r in &proof.norm {
        transcript.extend(u128::from(r.sum).to_le_bytes());
        for v in r
            .rounds
            .iter()
            .flatten()
            .chain([&r.residual, &r.normalized, &r.remainder])
        {
            transcript.extend(v.to_le_bytes());
        }
    }
    let sealed = hash(&transcript);
    let mut transcript = sealed.to_vec();
    for d in &proof.down {
        if [d.skip, d.remainder, d.gate]
            .into_iter()
            .any(|v| v >= MODULUS)
        {
            return Err("noncanonical MLP value".into());
        }
        for v in [&d.skip, &d.remainder]
            .into_iter()
            .chain(d.rounds.iter().flatten())
            .chain([&d.gate, &d.product_remainder])
            .chain(d.product_rounds.iter().flatten())
            .chain(&d.factors)
            .chain([&d.up_remainder, &d.preactivation, &d.gate_remainder])
            .chain(d.up_rounds.iter().flatten())
            .chain([&d.hidden])
            .chain(&d.interval_slacks)
            .chain(d.lookup_rounds.iter().flatten())
            .chain([&d.lookup_value])
            .chain(d.selector_rounds.iter().flatten())
            .chain(&d.selectors)
            .chain([&d.block_input, &d.attention_remainder])
            .chain(d.attention_rounds.iter().flatten())
            .chain([&d.attention, &d.middle.square, &d.middle.remainder])
            .chain(d.middle.rounds.iter().flatten())
            .chain([&d.middle.residual])
        {
            if *v >= MODULUS {
                return Err("noncanonical output proof".into());
            }
            transcript.extend(v.to_le_bytes());
        }
    }
    let mut division_transcript = hash(&transcript).to_vec();
    for pv in proof.down.iter().flat_map(|d| &d.weighted_values) {
        for x in [pv.mass, pv.quotient, pv.remainder, pv.weight, pv.value] {
            division_transcript.extend(x.to_le_bytes());
        }
    }
    let mut keys = hash(&division_transcript).to_vec();
    for d in &proof.down {
        for pv in &d.weighted_values {
            for x in pv
                .key_evaluations
                .into_iter()
                .chain(pv.score_interval[3..].iter().copied())
            {
                keys.extend(x.to_le_bytes());
            }
        }
    }
    let mut scores_transcript = hash(&keys).to_vec();
    for pv in proof.down.iter().flat_map(|d| &d.weighted_values) {
        for x in [
            pv.score_interval[2],
            pv.qk.remainders[0],
            pv.qk.remainders[1],
        ] {
            scores_transcript.extend(x.to_le_bytes());
        }
    }
    let joint = hash(&scores_transcript);
    let mut mixes = draw_fields(joint, 379 * k);
    let mut weights = Vec::with_capacity(k * 1024);
    let mut combined = proof.raw_claim;
    let norm = positions
        .iter()
        .zip(&proof.norm)
        .enumerate()
        .map(|(i, (&position, row))| {
            let mut bytes = proof.product.digest.to_vec();
            for v in [
                0x31762d736d722d71u64,
                i as u64,
                u64::from(position),
                row.sum,
            ] {
                bytes.extend(v.to_le_bytes());
            }
            bytes.extend(row.normalized.to_le_bytes());
            bytes.extend(row.remainder.to_le_bytes());
            let seed = hash(&bytes);
            let mix = u128::from_le_bytes(seed[..16].try_into().unwrap()) % MODULUS;
            let divisor = (row.sum / 1024 + u64::from(row.sum % 1024 >= 512) + 268).isqrt();
            let numerator = add(mul(u128::from(divisor), row.normalized), row.remainder);
            let claim = add(u128::from(row.sum), mul(mix, numerator));
            let (point, _, value) = product_rounds(seed, claim, &row.rounds)?;
            let weighted = equality(&point)
                .into_iter()
                .zip(&inner)
                .zip(norm_weights)
                .fold(0, |acc, ((p, &(lo, hi)), &w)| {
                    let c = mul(
                        mul(p, (u128::from(hi) << 64) | u128::from(lo)),
                        u128::from(w.unsigned_abs()),
                    );
                    if w < 0 {
                        sub(acc, c)
                    } else {
                        add(acc, c)
                    }
                });
            if row.residual >= MODULUS
                || value != mul(row.residual, add(row.residual, mul(mix, weighted)))
            {
                return Err("RMS square or weighted numerator sumcheck failed".into());
            }
            let mix: [u128; 5] = mixes[i * 38..i * 38 + 5].try_into().unwrap();
            for (r, target) in mix.into_iter().zip([
                row.residual,
                row.normalized,
                row.remainder,
                u128::from(divisor - 1),
                1,
            ]) {
                combined = add(combined, mul(r, target));
            }
            let extra = &mixes[i * 38 + 5..i * 38 + 10];
            let down = &proof.down[i];
            for (&r, v) in extra.iter().zip([
                sub(row.residual, down.skip),
                0,
                add(down.remainder, 8191),
                16382,
                1,
            ]) {
                combined = add(combined, mul(r, v));
            }
            let att = &mixes[i * 38 + 33..i * 38 + 38];
            for (&r, v) in att.iter().zip([
                sub(down.middle.residual, down.block_input),
                0,
                add(down.attention_remainder, 8191),
                16382,
                1,
            ]) {
                combined = add(combined, mul(r, v));
            }
            for ((p, &(lo, hi)), &w) in equality(&point).into_iter().zip(&inner).zip(norm_weights) {
                let eq = u128::from(lo) | (u128::from(hi) << 64);
                let [a, b, c, h, t] = [
                    mul(mix[0], p),
                    mul(mix[1], eq),
                    mul(mix[2], eq),
                    mul(mix[3], eq),
                    mul(mix[4], eq),
                ];
                let mut shift = sub(if divisor % 2 == 0 { c } else { 0 }, mul(b, 0xfffffff));
                let mut base = sub(0, mul(c, u128::from(divisor / 2)));
                if w < 0 {
                    base = add(base, shift);
                    shift = sub(0, shift);
                }
                let mut coef = [0; 21];
                coef[..7].copy_from_slice(&[
                    a,
                    b,
                    add(c, h),
                    h,
                    base,
                    add(sub(t, mul(a, 0xfffffff)), shift),
                    t,
                ]);
                coef[7..14].copy_from_slice(&rounding_coefficients(p, extra, 0x0fff_ffff));
                weights.push(coef);
            }
            Ok(RmsClaim {
                numerator,
                remainder: row.remainder,
                position,
                point,
                residual: row.residual,
                divisor,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let exp_table: Vec<u32> = (0..4096)
        .map(|i| ((-(i as f64) / 256.).exp() * 16777216.).round() as u32)
        .collect();
    let down = proof
        .down
        .iter()
        .zip(&norm)
        .enumerate()
        .map(|(i, (d, r))| {
            if [d.skip, d.remainder, d.gate]
                .into_iter()
                .any(|v| v >= MODULUS)
            {
                return Err("noncanonical MLP evaluation".into());
            }
            let mut bytes = sealed.to_vec();
            bytes.extend(0x31762d6e776f64u64.to_le_bytes());
            bytes.extend((i as u64).to_le_bytes());
            bytes.extend(d.skip.to_le_bytes());
            bytes.extend(d.remainder.to_le_bytes());
            let raw = add(mul(16384, sub(r.residual, d.skip)), d.remainder);
            let (point, digest, value) = product_rounds(hash(&bytes), raw, &d.rounds)?;
            let weight = matrix_eval(down_weights, 3072, &r.point, &point);
            if value != mul(d.gate, weight) {
                return Err("MLP down projection failed".into());
            }
            if [d.product_remainder, d.factors[0], d.factors[1]]
                .iter()
                .chain(d.product_rounds.iter().flatten())
                .any(|&v| v >= MODULUS)
            {
                return Err("noncanonical gated product".into());
            }
            let mut seed = digest.to_vec();
            seed.extend(0x31762d65746167u64.to_le_bytes());
            seed.extend(d.gate.to_le_bytes());
            seed.extend(d.product_remainder.to_le_bytes());
            let (factor_point, digest, value) = cubic_rounds(
                hash(&seed),
                add(mul(16384, d.gate), d.product_remainder),
                &d.product_rounds,
            );
            let basis = point
                .iter()
                .zip(factor_point.iter().copied())
                .fold(1, |e, (&t, r)| {
                    mul(e, add(mul(r, t), mul(sub(1, r), sub(1, t))))
                });
            if value != mul(basis, mul(d.factors[0], d.factors[1])) {
                return Err("SiLU times up projection failed".into());
            }
            if [d.hidden, d.up_remainder, d.preactivation, d.gate_remainder]
                .iter()
                .any(|&v| v >= MODULUS)
            {
                return Err("noncanonical up projection".into());
            }
            let mut seed = digest.to_vec();
            seed.extend(0x32762d7075u64.to_le_bytes());
            for v in [
                d.factors[0],
                d.factors[1],
                d.up_remainder,
                d.preactivation,
                d.gate_remainder,
            ] {
                seed.extend(v.to_le_bytes());
            }
            let seed = hash(&seed);
            let lambda = u128::from_le_bytes(seed[..16].try_into().unwrap()) % MODULUS;
            let (hidden_point, digest, value) = product_rounds(
                seed,
                add(
                    add(mul(16384, d.factors[1]), d.up_remainder),
                    mul(lambda, add(mul(16384, d.preactivation), d.gate_remainder)),
                ),
                &d.up_rounds,
            )?;
            if value
                != mul(
                    d.hidden,
                    add(
                        matrix_eval(up_weights, 1024, &factor_point, &hidden_point),
                        mul(
                            lambda,
                            matrix_eval(gate_projection, 1024, &factor_point, &hidden_point),
                        ),
                    ),
                )
            {
                return Err("up projection failed".into());
            }
            if d.interval_slacks
                .iter()
                .chain([&d.lookup_value])
                .chain(d.selector_rounds.iter().flatten())
                .chain(&d.selectors)
                .any(|&v| v >= MODULUS)
            {
                return Err("noncanonical SiLU interval".into());
            }
            let middle = &d.middle;
            let square = u64::try_from(middle.square).map_err(|_| "middle RMS square overflow")?;
            let den = (square / 1024 + u64::from(square % 1024 >= 512) + 268).isqrt();
            let mut bytes = digest.to_vec();
            bytes.extend(b"mid-norm");
            for v in [d.hidden, d.skip, middle.square, middle.remainder] {
                bytes.extend(v.to_le_bytes());
            }
            let seed = hash(&bytes);
            let mix = draw_fields(seed, 2);
            let raw = add(
                middle.square,
                add(
                    mul(mix[0], add(mul(den as u128, d.hidden), middle.remainder)),
                    mul(mix[1], d.skip),
                ),
            );
            let (mid_point, mid_digest, end) = product_rounds(seed, raw, &middle.rounds)?;
            let mut coeff = 0;
            let att = &mixes[i * 38 + 33..i * 38 + 38];
            for (j, ((p, h), s)) in equality(&mid_point)
                .into_iter()
                .zip(equality(&hidden_point))
                .zip(equality(&r.point))
                .enumerate()
            {
                coeff = add(
                    coeff,
                    mul(
                        p,
                        add(
                            signed_product(mul(mix[0], h), middle_weights[j]),
                            mul(mix[1], s),
                        ),
                    ),
                );
                weights[i * 1024 + j][14..].copy_from_slice(&rounding_coefficients(
                    p,
                    att,
                    0x0fff_ffff,
                ));
            }
            if end != mul(middle.residual, add(middle.residual, coeff)) {
                return Err("post-attention RMSNorm and residual failed".into());
            }
            let mut seed = digest.to_vec();
            seed.extend(0x31762d756c6973u64.to_le_bytes());
            for v in [d.hidden].iter().chain(&d.interval_slacks) {
                seed.extend(v.to_le_bytes())
            }
            let seed = hash(&seed);
            let mix = draw_fields(seed, 4);
            let (lookup_point, digest) = verify_silu(
                seed,
                d.interval_slacks,
                d.preactivation,
                d.factors[0],
                &mix,
                &d.lookup_rounds,
                d.lookup_value,
            )?;
            let mut bytes = digest.to_vec();
            bytes.extend(d.lookup_value.to_le_bytes());
            let (selector_point, _, value) =
                selector_reduction(hash(&bytes), d.lookup_value, &d.selector_rounds);
            let selector_point: [u128; 12] = selector_point.try_into().unwrap();
            let row_eq = selector_point
                .iter()
                .zip(factor_point.iter().copied())
                .fold(1, |v, (&p, q)| {
                    mul(v, add(mul(p, q), mul(sub(1, p), sub(1, q))))
                });
            if value != d.selectors.iter().copied().fold(row_eq, mul) {
                return Err("SiLU selector sumcheck failed".into());
            }
            let mut branch = mid_digest.to_vec();
            branch.extend(0x31762d6a72706fu64.to_le_bytes());
            branch.extend((i as u64).to_le_bytes());
            for v in [d.block_input, d.attention_remainder, middle.residual] {
                branch.extend(v.to_le_bytes());
            }
            let raw = add(
                mul(16384, sub(middle.residual, d.block_input)),
                d.attention_remainder,
            );
            let (attention_point, attention_seed, value) =
                product_rounds(hash(&branch), raw, &d.attention_rounds)?;
            if value
                != mul(
                    d.attention,
                    matrix_eval(attention_projection, 2048, &mid_point, &attention_point),
                )
            {
                return Err("attention output projection failed".into());
            }
            let head_weights = equality(&attention_point[..4]);
            let mut projected = 0;
            let mut weighted_values = Vec::with_capacity(16);
            let mut inputs = b"qkv-fuse".to_vec();
            for (h, pv) in d.weighted_values.iter().enumerate() {
                let rounds = (r.position + 1).next_power_of_two().ilog2() as usize;
                if pv.rounds.len() != rounds
                    || !(1 << 24..=(u128::from(r.position) + 1) << 24).contains(&pv.mass)
                    || [
                        pv.quotient,
                        pv.remainder,
                        pv.weight,
                        pv.value,
                        pv.value_remainder,
                        pv.normalized,
                    ]
                    .into_iter()
                    .any(|v| v >= MODULUS)
                {
                    return Err("invalid attention row".into());
                }
                projected = add(projected, mul(head_weights[h], pv.quotient));
                let mut bytes = attention_seed.to_vec();
                for x in [0x31762d7670u64, h as u64, u64::from(r.position)] {
                    bytes.extend(x.to_le_bytes());
                }
                for x in [d.attention, pv.mass, pv.quotient, pv.remainder] {
                    bytes.extend(x.to_le_bytes());
                }
                let seed = hash(&bytes);
                let beta = u128::from_le_bytes(seed[..16].try_into().unwrap()) % MODULUS;
                let raw = add(mul(pv.mass, add(pv.quotient, beta)), pv.remainder);
                let (time, digest, end) = product_rounds(seed, raw, &pv.rounds)?;
                if end != mul(pv.weight, add(pv.value, beta)) {
                    return Err("attention weighted sum failed".into());
                }
                let mut bytes = digest.to_vec();
                bytes.extend(0x31762d6a727076u64.to_le_bytes());
                for v in [pv.weight, pv.value, pv.value_remainder] {
                    bytes.extend(v.to_le_bytes());
                }
                let raw = add(mul(16384, pv.value), pv.value_remainder);
                let (input_point, value_digest, end) =
                    product_rounds(hash(&bytes), raw, &pv.projection)?;
                let start = (h / 2) * 128 * 1024;
                let w = matrix_eval(
                    &value_projection[start..start + 128 * 1024],
                    1024,
                    &attention_point[4..],
                    &input_point,
                );
                if end != mul(w, pv.normalized) {
                    return Err("V projection failed".into());
                }
                if pv.key_rounds.len() != rounds
                    || pv.histogram >= MODULUS
                    || pv
                        .key_evaluations
                        .iter()
                        .chain(pv.key_rounds.iter().flatten())
                        .any(|&v| v >= MODULUS)
                {
                    return Err("invalid exponential lookup proof".into());
                }
                let mut bytes = value_digest.to_vec();
                bytes.extend(0x31762d707865u64.to_le_bytes());
                bytes.extend(pv.weight.to_le_bytes());
                bytes.extend(pv.normalized.to_le_bytes());
                let [max_score, at, score, low, high] = pv.score_interval;
                if at > r.position.into()
                    || (max_score > 0xfffffff && max_score < MODULUS - 0xfffffff)
                    || pv.score_interval.iter().any(|&x| x >= MODULUS)
                {
                    return Err("invalid attention maximum or score evaluation".into());
                }
                let mut bytes = hash(&bytes).to_vec();
                for x in pv.score_interval {
                    bytes.extend(x.to_le_bytes());
                }
                let seed = hash(&bytes);
                let mix = draw_fields(seed, 3);
                let active = equality(&time)[..=r.position as usize]
                    .iter()
                    .copied()
                    .fold(0, add);
                let lower = sub(sub(mul(active, max_score), score), low);
                let combined = add(
                    pv.weight,
                    add(
                        mul(mix[0], lower),
                        add(mul(mix[1], add(low, high)), mul(mix[2], active)),
                    ),
                );
                let (table_point, digest, end) = product_rounds(seed, combined, &pv.exp_rounds)?;
                let table_eval = exp_interval_eval(&table_point, &mix, &exp_table);
                if end != mul(pv.histogram, table_eval) {
                    return Err("exponential table sumcheck failed".into());
                }
                let mut bytes = digest.to_vec();
                bytes.extend(pv.histogram.to_le_bytes());
                let (key_point, key_digest, end) =
                    selector_reduction(hash(&bytes), pv.histogram, &pv.key_rounds);
                let row_eq = time.iter().zip(&key_point).fold(1, |a, (&t, &p)| {
                    mul(a, add(mul(t, p), mul(sub(1, t), sub(1, p))))
                });
                if end != pv.key_evaluations.iter().copied().fold(row_eq, mul) {
                    return Err("exponential selector sumcheck failed".into());
                }
                let qk = &pv.qk;
                let mut bytes = key_digest.to_vec();
                bytes.extend(b"qkscore1");
                for v in pv.key_evaluations.into_iter().chain(qk.remainders) {
                    if v >= MODULUS {
                        return Err("noncanonical QK evaluation".into());
                    }
                    bytes.extend(v.to_le_bytes());
                }
                for &v in &qk.remainders[2..] {
                    if v > 8192 && v < MODULUS - 8192 {
                        return Err("invalid QK remainder at maximum".into());
                    }
                }
                // At a Boolean key position both divisions can be checked with signed integers.
                let signed = |v: u128| {
                    if v > MODULUS / 2 {
                        -((MODULUS - v) as i64)
                    } else {
                        v as i64
                    }
                };
                let maximum = signed(max_score);
                let first_rem = signed(qk.remainders[2]);
                let second_rem = signed(qk.remainders[3]);
                let scaled = 16384 * maximum + second_rem;
                let invalid_tie = |q: i64, r: i64| r.abs() == 8192 && r.signum() != -q.signum();
                if scaled % 1448 != 0
                    || invalid_tie(maximum, second_rem)
                    || invalid_tie(scaled / 1448, first_rem)
                {
                    return Err("QK rounding at maximum failed".into());
                }
                let seed = hash(&bytes);
                let max_mix = u128::from_le_bytes(seed[..16].try_into().unwrap()) % MODULUS;
                let combined = |a, b| add(a, mul(max_mix, b));
                let [a, b, c, d] = qk.remainders;
                let raw = add(
                    mul(16384 * 16384, combined(score, max_score)),
                    add(mul(1448, combined(a, c)), mul(16384, combined(b, d))),
                );
                let (channel_point, mut rotation_digest, end) =
                    product_rounds(seed, mul(raw, INV_1448), &qk.rounds)?;
                if qk.query >= MODULUS || qk.key >= MODULUS || end != mul(qk.query, qk.key) {
                    return Err("attention QK product failed".into());
                }
                let channel_eq = equality(&channel_point);
                let time_eq = equality(&time);
                let mut rotation_points = [Vec::new(), Vec::new()];
                for (side, rot) in pv.rotation.iter().enumerate() {
                    if rot.rounds.len() != 7 + side * time.len()
                        || rot.remainder >= MODULUS
                        || rot.normalized >= MODULUS
                    {
                        return Err("invalid rotation reduction".into());
                    }
                    let mut bytes = rotation_digest.to_vec();
                    bytes.extend(b"rot-qk01");
                    for x in [qk.query, qk.key, rot.remainder] {
                        bytes.extend(x.to_le_bytes());
                    }
                    let raw = add(mul(16384, [qk.query, qk.key][side]), rot.remainder);
                    let (point, digest, end) = product_rounds(hash(&bytes), raw, &rot.rounds)?;
                    rotation_digest = digest;
                    let (tp, cp) = point.split_at(point.len() - 7);
                    let trig = rope_coefficients(&channel_eq, cp, &rotations);
                    let mut coeff = 0;
                    for (t, e) in equality(tp)
                        .into_iter()
                        .enumerate()
                        .take(r.position as usize + 1)
                    {
                        let (t, w) = if side == 0 {
                            (r.position as usize, 1)
                        } else {
                            (
                                t,
                                mul(
                                    e,
                                    add(time_eq[t], if t == at as usize { max_mix } else { 0 }),
                                ),
                            )
                        };
                        coeff = add(coeff, mul(w, trig(t)));
                    }
                    if end != mul(coeff, rot.normalized) {
                        return Err("RoPE product failed".into());
                    }
                    rotation_points[side] = point;
                }
                let q = &pv.query;
                if q.square > 128 * 0xfffffffu128.pow(2)
                    || [
                        q.norm_remainder,
                        q.projected,
                        q.projection_remainder,
                        q.block_normalized,
                    ]
                    .iter()
                    .any(|&v| v >= MODULUS)
                {
                    return Err("invalid query normalization or projection".into());
                }
                let mut bytes = rotation_digest.to_vec();
                bytes.extend(b"queryrms");
                for x in [
                    pv.rotation[0].normalized,
                    pv.rotation[1].normalized,
                    q.square,
                    q.norm_remainder,
                ] {
                    bytes.extend(x.to_le_bytes());
                }
                let seed = hash(&bytes);
                let mix = u128::from_le_bytes(seed[..16].try_into().unwrap()) % MODULUS;
                let den = ((q.square + 64) / 128 + 268).isqrt();
                let raw = add(
                    q.square,
                    mul(
                        mix,
                        add(mul(den, pv.rotation[0].normalized), q.norm_remainder),
                    ),
                );
                let (qp, digest, end) = product_rounds(seed, raw, &q.norm_rounds)?;
                let coefficient = equality(&qp)
                    .into_iter()
                    .zip(equality(&rotation_points[0]))
                    .zip(query_norm)
                    .fold(0, |sum, ((a, b), &w)| {
                        add(sum, signed_product(mul(a, b), w))
                    });
                if end != mul(q.projected, add(q.projected, mul(mix, coefficient))) {
                    return Err("query RMSNorm failed".into());
                }
                let mut bytes = digest.to_vec();
                bytes.extend(b"queryprj");
                for x in [q.projected, q.projection_remainder] {
                    bytes.extend(x.to_le_bytes());
                }
                let (query_input_point, qdigest, end) = product_rounds(
                    hash(&bytes),
                    add(mul(16384, q.projected), q.projection_remainder),
                    &q.projection_rounds,
                )?;
                let w = matrix_eval(
                    &query_projection[h * 128 * 1024..(h + 1) * 128 * 1024],
                    1024,
                    &qp,
                    &query_input_point,
                );
                if end != mul(w, q.block_normalized) {
                    return Err("query projection failed".into());
                }
                let key = &pv.key;
                if key.time.len() != time.len()
                    || key.squares.len() != time.len() + 7
                    || key
                        .time
                        .iter()
                        .chain(&key.squares)
                        .flatten()
                        .chain(&key.evaluations)
                        .chain([&key.projected, &key.remainder, &key.normalized])
                        .any(|&v| v >= MODULUS)
                {
                    return Err("invalid key reduction".into());
                }
                let bind = |digest: [u8; 32], tag: &[u8; 8], values: &[u128]| {
                    let mut b = digest.to_vec();
                    b.extend(tag);
                    for &v in values {
                        b.extend(v.to_le_bytes());
                    }
                    hash(&b)
                };
                let eq_pair = |p: &[u128], q: &[u128]| {
                    p.iter().zip(q).fold(1, |v, (&a, &b)| {
                        mul(v, add(mul(a, b), mul(sub(1, a), sub(1, b))))
                    })
                };
                let active = |p: &[u128]| {
                    equality(p)
                        .into_iter()
                        .take(r.position as usize + 1)
                        .fold(0, add)
                };
                let (kt, kc) = rotation_points[1].split_at(time.len());
                let seed = bind(qdigest, b"key-stat", &[q.block_normalized]);
                let mix = draw_fields(seed, 3);
                let (stats, digest, end) = cubic_rounds(
                    seed,
                    add(pv.rotation[1].normalized, mul(mix[0], active(kt))),
                    &key.time,
                );
                let [inv, den, num, rem, ss, sqrt_low, sqrt_high] = key.evaluations;
                let sums = proof.row_statistics[27 * 26 * live..NORM_ROWS * live]
                    .chunks_exact(8)
                    .take(r.position as usize + 1)
                    .map(|row| row[h / 2]);
                if !norm_statistics(sums, &stats, 128, [inv, den, ss, sqrt_low, sqrt_high]) {
                    return Err("final key RMSNorm statistics disagree with row squares".into());
                }
                let mask = active(&stats);
                let identity = add(
                    mul(inv, add(sub(num, rem), mul(mix[0], den))),
                    add(
                        mul(
                            mix[1],
                            sub(
                                add(ss, mul(34368, mask)),
                                add(mul(128, mul(den, den)), sqrt_low),
                            ),
                        ),
                        mul(
                            mix[2],
                            sub(add(mul(256, den), mul(127, mask)), add(sqrt_low, sqrt_high)),
                        ),
                    ),
                );
                if end != mul(eq_pair(kt, &stats), identity) {
                    return Err("key RMSNorm division failed".into());
                }
                let seed = bind(digest, b"ksquares", &key.evaluations);
                let mix = draw_fields(seed, 1)[0];
                let (square_point, digest, end) =
                    cubic_rounds(seed, add(num, mul(mix, ss)), &key.squares);
                let (st, sc) = square_point.split_at(time.len());
                let w = equality(sc)
                    .into_iter()
                    .zip(equality(kc))
                    .zip(key_norm)
                    .fold(0, |s, ((a, b), &w)| add(s, signed_product(mul(a, b), w)));
                if end
                    != mul(
                        eq_pair(&stats, st),
                        mul(key.projected, add(mul(mix, key.projected), w)),
                    )
                {
                    return Err("key squared norm failed".into());
                }
                let seed = bind(digest, b"keys-prj", &[key.projected, key.remainder]);
                let (channel, input_digest, end) = product_rounds(
                    seed,
                    add(mul(16384, key.projected), key.remainder),
                    &key.projection,
                )?;
                let weights = &key_projection[(h / 2) * 128 * 1024..(h / 2 + 1) * 128 * 1024];
                if end != mul(key.normalized, matrix_eval(weights, 1024, sc, &channel)) {
                    return Err("key projection failed".into());
                }
                inputs.extend(input_digest);
                inputs.extend(key.normalized.to_le_bytes());
                let mut key_input_point = st.to_vec();
                key_input_point.extend(channel);
                weighted_values.push(AttentionClaim {
                    key_input_point,
                    key_projected_point: square_point,
                    key_input: key.normalized,
                    key_statistics_point: stats,
                    key_statistics: [inv, den, rem, sqrt_low, sqrt_high],
                    key_projection_remainder: key.remainder,
                    query_input_point,
                    query_projected_point: qp,
                    query_input: q.block_normalized,
                    query_remainders: [q.norm_remainder, q.projection_remainder],
                    rotation_points,
                    pre_rotation: pv.rotation.each_ref().map(|r| r.normalized),
                    rotation_remainders: pv.rotation.each_ref().map(|r| r.remainder),
                    channel_point,
                    max_mix,
                    rotated: [qk.query, qk.key],
                    score_remainders: qk.remainders,
                    score,
                    max_score,
                    max_position: at as u32,
                    gap_slacks: [low, high],
                    table_point,
                    key_point,
                    key_evaluations: pv.key_evaluations,
                    input_point,
                    normalized: pv.normalized,
                    value_remainder: pv.value_remainder,
                    time,
                    weight: pv.weight,
                    value: pv.value,
                    remainder: pv.remainder,
                    quotient: pv.quotient,
                    mass: pv.mass,
                });
            }
            if projected != d.attention {
                return Err("attention head combination failed".into());
            }
            let dimension = (r.position + 1).next_power_of_two().ilog2() as usize;
            if d.input.rounds.len() != 10 + dimension || d.input.value >= MODULUS {
                return Err("invalid block input reduction".into());
            }
            let seed = hash(&inputs);
            let mixes = draw_fields(seed, 48);
            let mut sum = 0;
            for (pv, w) in weighted_values.iter().zip(mixes.chunks_exact(3)) {
                for (&a, b) in w.iter().zip([pv.query_input, pv.key_input, pv.normalized]) {
                    sum = add(sum, mul(a, b));
                }
            }
            let (normalized_point, input_digest, end) = product_rounds(seed, sum, &d.input.rounds)?;
            let (t, c) = normalized_point.split_at(dimension);
            let eq = |p: &[u128], q: &[u128]| {
                p.iter().zip(q).fold(1, |e, (&a, &b)| {
                    mul(e, add(mul(a, b), mul(sub(1, a), sub(1, b))))
                })
            };
            let pos_weight = equality(t)[r.position as usize];
            let mut coefficient = 0;
            for (pv, w) in weighted_values.iter().zip(mixes.chunks_exact(3)) {
                let (kt, kc) = pv.key_input_point.split_at(dimension);
                for (i, (a, b)) in [
                    (pos_weight, &pv.query_input_point[..]),
                    (eq(t, kt), kc),
                    (eq(t, &pv.time), &pv.input_point[..]),
                ]
                .into_iter()
                .enumerate()
                {
                    coefficient = add(coefficient, mul(w[i], mul(a, eq(c, b))));
                }
            }
            if end != mul(d.input.value, coefficient) {
                return Err("QKV shared input reduction failed".into());
            }
            let input = &d.input;
            let bind = |digest: [u8; 32], tag: &[u8; 8], v: &[u128]| {
                let mut b = digest.to_vec();
                b.extend(tag);
                for x in v {
                    b.extend(x.to_le_bytes());
                }
                hash(&b)
            };
            let active = |p: &[u128]| {
                equality(p)[..=r.position as usize]
                    .iter()
                    .copied()
                    .fold(0, add)
            };
            let reduce_norm = |input: &ResidualNorm,
                               input_digest: [u8; 32],
                               value: u128,
                               t: &[u128],
                               c: &[u128],
                               input_weights: &[i32],
                               skip_value: u128,
                               skip_time: Option<&[u128]>,
                               skip_channel: &[u128],
                               table: Option<(usize, usize)>|
             -> Result<_, String> {
                let rows = t.len();
                let width = input_weights.len() as u128;
                if input.time.len() != rows
                    || input.squares.len() != c.len() + rows
                    || input
                        .time
                        .iter()
                        .chain(&input.squares)
                        .flatten()
                        .chain(&input.evaluations)
                        .chain([&input.residual])
                        .any(|v| *v >= MODULUS)
                {
                    return Err("invalid block RMSNorm proof".into());
                }
                let seed = bind(input_digest, b"inp-stat", &[value]);
                let mix = draw_fields(seed, 3);
                let (stats, digest, end) = cubic_rounds(
                    seed,
                    add(value, mul(mix[0], active(&t[..dimension]))),
                    &input.time,
                );
                let [inv, den, num, rem, ss, lo, hi] = input.evaluations;
                if let Some((column, heads)) = table {
                    let start = column * live;
                    let sums =
                        &proof.row_statistics[start..start + (r.position as usize + 1) * heads];
                    if !norm_statistics(sums.iter().copied(), &stats, width, [inv, den, ss, lo, hi])
                    {
                        return Err(
                            "RMSNorm row statistics disagree with the bound sums of squares".into(),
                        );
                    }
                }
                let mask = active(&stats[..dimension]);
                let algebra = add(
                    mul(inv, add(sub(num, rem), mul(mix[0], den))),
                    add(
                        mul(
                            mix[1],
                            sub(
                                add(ss, mul(width * 268 + width / 2, mask)),
                                add(mul(width, mul(den, den)), lo),
                            ),
                        ),
                        mul(
                            mix[2],
                            sub(add(mul(2 * width, den), mul(width - 1, mask)), add(lo, hi)),
                        ),
                    ),
                );
                if end != mul(eq(t, &stats), algebra) {
                    return Err("block RMSNorm division failed".into());
                }
                let seed = bind(digest, b"isquares", &input.evaluations);
                let mix = draw_fields(seed, 2);
                let (previous_point, previous_digest, end) = cubic_rounds(
                    seed,
                    add(num, add(mul(mix[0], ss), mul(mix[1], skip_value))),
                    &input.squares,
                );
                let (st, sc) = previous_point.split_at(rows);
                let w = equality(sc)
                    .into_iter()
                    .zip(equality(c))
                    .zip(input_weights)
                    .fold(0, |s, ((a, b), &w)| add(s, signed_product(mul(a, b), w)));
                let skip = if skip_channel.is_empty() {
                    0
                } else {
                    mul(
                        skip_time.map_or_else(|| equality(st)[r.position as usize], |p| eq(st, p)),
                        eq(sc, skip_channel),
                    )
                };
                if end
                    != mul(
                        input.residual,
                        add(
                            mul(eq(&stats, st), add(mul(mix[0], input.residual), w)),
                            mul(mix[1], skip),
                        ),
                    )
                {
                    return Err("block RMSNorm and residual failed".into());
                }
                Ok((
                    previous_point,
                    previous_digest,
                    stats,
                    [inv, den, rem, lo, hi],
                ))
            };
            let (previous_point, previous_digest, stats, input_stats) = reduce_norm(
                &input.norm,
                input_digest,
                input.value,
                t,
                c,
                input_weights,
                d.block_input,
                None,
                &mid_point,
                Some((26 * 26 + 25, 1)),
            )?;
            if input.blocks.len() != 27 {
                return Err("wrong Qwen block count".into());
            }
            let mut blocks = Vec::with_capacity(27);
            let mut incoming = &previous_point[..];
            let mut digest_in = previous_digest;
            let mut value_in = input.norm.residual;
            for (input, previous_layer) in input.blocks.iter().zip(layers[..27].iter().rev()) {
                let layer = 26 - blocks.len();
                let previous_qk = previous_layer.qkv;
                let previous_value = previous_qk[2];
                let LayerWeights {
                    attention: previous_attention,
                    gate: previous_gate,
                    up: previous_up,
                    down: previous_down,
                    head_norm: previous_qk_norm,
                    input_norm: previous_input_weights,
                    post_norm: previous_post_weights,
                    ..
                } = *previous_layer;
                let (st, sc) = incoming.split_at(dimension);
                let check_projection = |skip: u128,
                                        rem: u128,
                                        activated: u128,
                                        rounds: &[[u128; 2]],
                                        residual: u128,
                                        digest: [u8; 32],
                                        matrix: &[i16],
                                        width: usize,
                                        sc: &[u128]|
                 -> Result<_, String> {
                    if [skip, rem, activated].into_iter().any(|x| x >= MODULUS) {
                        return Err("noncanonical residual projection".into());
                    }
                    let seed = bind(digest, b"prevdown", &[residual, skip, rem]);
                    let claim = add(mul(16384, sub(residual, skip)), rem);
                    let (channel, gate_digest, end) = product_rounds(seed, claim, rounds)?;
                    if end != mul(activated, matrix_eval(matrix, width, sc, &channel)) {
                        return Err("previous block down projection failed".into());
                    }
                    Ok((channel, gate_digest))
                };
                let proj = &input.projection;
                let (channel, gate_digest) = check_projection(
                    proj.skip,
                    proj.remainder,
                    proj.activated,
                    &proj.rounds,
                    value_in,
                    digest_in,
                    previous_down,
                    3072,
                    sc,
                )?;
                let mut previous_mlp_point = st.to_vec();
                previous_mlp_point.extend(channel);
                if input.gate_rounds.len() != previous_mlp_point.len()
                    || input
                        .gate_rounds
                        .iter()
                        .flatten()
                        .chain(&input.factors)
                        .chain([&input.gate_remainder])
                        .any(|&v| v >= MODULUS)
                {
                    return Err("invalid previous gate proof".into());
                }
                let mut digest = bind(
                    gate_digest,
                    b"prevgate",
                    &[proj.activated, input.gate_remainder],
                );
                let mut claim = add(mul(16384, proj.activated), input.gate_remainder);
                let mut previous_factor_point = Vec::with_capacity(previous_mlp_point.len());
                for (&r, msg) in previous_mlp_point.iter().zip(&input.gate_rounds) {
                    let [a, b, c] = *msg;
                    if claim != add(a, mul(r, add(b, c))) {
                        return Err("previous gated product sumcheck failed".into());
                    }
                    let mut bytes = digest.to_vec();
                    for x in msg {
                        bytes.extend(x.to_le_bytes());
                    }
                    digest = hash(&bytes);
                    let x = u128::from_le_bytes(digest[..16].try_into().unwrap()) % MODULUS;
                    claim = add(a, mul(x, add(b, mul(x, c))));
                    previous_factor_point.push(x);
                }
                if claim != mul(input.factors[0], input.factors[1]) {
                    return Err("previous gated product failed".into());
                }
                let [gr, ur] = input.affine_remainders;
                if [gr, ur, input.hidden, input.preactivation]
                    .into_iter()
                    .any(|x| x >= MODULUS)
                {
                    return Err("noncanonical gate/up projection".into());
                }
                let seed = bind(
                    digest,
                    b"prevdual",
                    &[
                        input.factors[0],
                        input.factors[1],
                        input.preactivation,
                        gr,
                        ur,
                    ],
                );
                let a = draw_fields(seed, 1)[0];
                let target = add(
                    add(mul(16384, input.preactivation), gr),
                    mul(a, add(mul(16384, input.factors[1]), ur)),
                );
                let (ch, post_digest, end) = product_rounds(seed, target, &input.affine_rounds)?;
                let (ft, fc) = previous_factor_point.split_at(dimension);
                let w = add(
                    matrix_eval(previous_gate, 1024, fc, &ch),
                    mul(a, matrix_eval(previous_up, 1024, fc, &ch)),
                );
                if end != mul(input.hidden, w) {
                    return Err("previous gate/up projection failed".into());
                }
                let (
                    previous_attention_point,
                    post_digest,
                    previous_post_point,
                    previous_post_stats,
                ) = reduce_norm(
                    &input.post,
                    post_digest,
                    input.hidden,
                    ft,
                    &ch,
                    previous_post_weights,
                    proj.skip,
                    Some(st),
                    sc,
                    Some((26 * layer, 1)),
                )?;
                let o = &input.attention_projection;
                let (ot, oc) = previous_attention_point.split_at(dimension);
                let (att_channel, att_digest) = check_projection(
                    o.skip,
                    o.remainder,
                    o.activated,
                    &o.rounds,
                    input.post.residual,
                    post_digest,
                    previous_attention,
                    2048,
                    oc,
                )?;
                let cp = &input.causal;
                if cp.division.len() != dimension + 4
                    || cp.product.len() != dimension + 4
                    || cp
                        .division
                        .iter()
                        .chain(&cp.product)
                        .flatten()
                        .chain(&cp.statistics)
                        .chain(&cp.factors)
                        .any(|&x| x >= MODULUS)
                {
                    return Err("invalid causal attention proof".into());
                }
                let seed = bind(att_digest, b"patt-div", &[o.activated]);
                let alpha = draw_fields(seed, 1)[0];
                let (stats_point, digest, end) =
                    cubic_rounds(seed, add(o.activated, mul(alpha, active(ot))), &cp.division);
                let (query_time, heads) = stats_point.split_at(dimension);
                let [inv, mass, num, rem] = cp.statistics;
                let start = (NORM_ROWS + layer * ATTENTION_WORDS) * live;
                let row_masses = &proof.row_statistics[start..start + 16 * live];
                let dots = &proof.row_statistics[start + 16 * live..start + ATTENTION_WORDS * live];
                let selected = |t: usize, h: usize| (row_masses[t * 16 + h] >> 48) as usize;
                let row_count = (r.position as usize + 1) * 16;
                let mut weighted_mass = 0;
                let mut reciprocal = 0;
                let mut denominator = 1;
                for (g, (w, &m)) in equality(&stats_point)
                    .into_iter()
                    .zip(&row_masses[..row_count])
                    .enumerate()
                {
                    let m = m & ((1u64 << 48) - 1);
                    if !(1 << 24..=((1 + g as u64 / 16) << 24)).contains(&m) {
                        return Err("Softmax row mass outside the causal range".into());
                    }
                    let m = u128::from(m);
                    weighted_mass = add(weighted_mass, mul(w, m));
                    reciprocal = add(mul(reciprocal, m), mul(w, denominator));
                    denominator = mul(denominator, m);
                }
                if mass != weighted_mass || mul(inv, denominator) != reciprocal {
                    return Err("Softmax row mass or inverse disagrees with the trace".into());
                }
                if end
                    != mul(
                        mul(eq(ot, query_time), eq(&att_channel[..4], heads)),
                        mul(inv, add(sub(num, rem), mul(alpha, mass))),
                    )
                {
                    return Err("causal attention division failed".into());
                }
                let seed = bind(digest, b"patt-sum", &cp.statistics);
                let beta = draw_fields(seed, 1)[0];
                let (pv_point, pv_digest, end) =
                    cubic_rounds(seed, add(num, mul(beta, mass)), &cp.product);
                if end
                    != mul(
                        eq(heads, &pv_point[..4]),
                        mul(cp.factors[0], add(cp.factors[1], beta)),
                    )
                {
                    return Err("causal attention weighted sum failed".into());
                }
                if cp.normalized >= MODULUS || cp.value_remainder >= MODULUS {
                    return Err("noncanonical causal V projection".into());
                }
                let seed = bind(
                    pv_digest,
                    b"pattvprj",
                    &[cp.factors[0], cp.factors[1], cp.value_remainder],
                );
                let (channel, v_digest, end) = product_rounds(
                    seed,
                    add(mul(16384, cp.factors[1]), cp.value_remainder),
                    &cp.projection,
                )?;
                let mut hv = pv_point[..3].to_vec();
                hv.extend_from_slice(&att_channel[4..]);
                if end
                    != mul(
                        cp.normalized,
                        matrix_eval(previous_value, 1024, &hv, &channel),
                    )
                {
                    return Err("causal V projection failed".into());
                }
                if cp
                    .interval
                    .iter()
                    .chain([&cp.histogram])
                    .any(|&v| v >= MODULUS)
                {
                    return Err("noncanonical causal exponential claim".into());
                }
                let [mx, score, low, high] = cp.interval;
                let seed = bind(
                    v_digest,
                    b"patt-exp",
                    &[cp.normalized, mx, score, low, high],
                );
                let mix = draw_fields(seed, 3);
                let mut prefix = 0;
                let mut mask = 0;
                let head_weights = equality(&pv_point[..4]);
                let mut weighted_maximum = 0;
                let mut selected_dot = 0;
                for (t, (q, k)) in equality(query_time)
                    .into_iter()
                    .zip(equality(&pv_point[4..]))
                    .take(r.position as usize + 1)
                    .enumerate()
                {
                    prefix = add(prefix, k);
                    let weight = mul(q, prefix);
                    mask = add(mask, weight);
                    let mut row_maximum = 0;
                    for (h, &w) in head_weights.iter().enumerate() {
                        if selected(t, h) > t {
                            return Err("Softmax row selects a future key".into());
                        }
                        let dot = i128::from(dots[t * 16 + h] as i64);
                        let rounded = |x: i128| x.signum() * ((x.abs() + 8192) / 16384);
                        let score = rounded(rounded(dot) * 1448);
                        if score.unsigned_abs() >= 1 << 28 {
                            return Err("selected score exceeds the activation range".into());
                        }
                        let term = mul(mul(q, w), dot.unsigned_abs());
                        selected_dot = if dot < 0 {
                            sub(selected_dot, term)
                        } else {
                            add(selected_dot, term)
                        };
                        let score = score as i32;
                        row_maximum = add(row_maximum, signed_product(w, score));
                    }
                    weighted_maximum = add(weighted_maximum, mul(weight, row_maximum));
                }
                if mx != weighted_maximum {
                    return Err(
                        "Softmax row maximum disagrees with the exponential reduction".into(),
                    );
                }
                let target = add(
                    cp.factors[0],
                    add(
                        mul(mix[0], sub(sub(mx, score), low)),
                        add(mul(mix[1], add(low, high)), mul(mix[2], mask)),
                    ),
                );
                let (table_point, exp_digest, end) = product_rounds(seed, target, &cp.exp)?;
                if end
                    != mul(
                        cp.histogram,
                        exp_interval_eval(&table_point, &mix, &exp_table),
                    )
                {
                    return Err("causal exponential table failed".into());
                }
                let mut anchor = pv_point[..4].to_vec();
                anchor.extend_from_slice(query_time);
                anchor.extend_from_slice(&pv_point[4..]);
                if cp.address_rounds.len() != anchor.len()
                    || cp
                        .address_rounds
                        .iter()
                        .flatten()
                        .chain(&cp.addresses)
                        .any(|&v| v >= MODULUS)
                {
                    return Err("invalid exponential address proof".into());
                }
                let seed = bind(exp_digest, b"expaddr1", &[cp.histogram]);
                let (address_point_exp, next, end) =
                    selector_reduction(seed, cp.histogram, &cp.address_rounds);
                if end
                    != cp
                        .addresses
                        .iter()
                        .copied()
                        .fold(eq(&anchor, &address_point_exp), mul)
                {
                    return Err("causal exponential address sumcheck failed".into());
                }
                let next = bind(next, b"adrleaf1", &cp.addresses);
                let mix = draw_fields(next, 4);
                let target = (0..4).fold(0, |v, n| add(v, mul(mix[n], cp.addresses[n])));
                let (digit_point_exp, next, end) = product_rounds(next, target, &cp.digit_rounds)?;
                let mut expected = 0;
                for (n, &leaf) in cp.digit_values.iter().enumerate() {
                    if leaf >= MODULUS {
                        return Err("noncanonical exponential digit".into());
                    }
                    let bits = (13 - 4 * n).min(4);
                    let start = 13usize.saturating_sub(4 * n + 4);
                    let mut at = vec![0; 4 - bits];
                    at.extend_from_slice(&table_point[start..start + bits]);
                    expected = add(expected, mul(mix[n], mul(leaf, eq(&digit_point_exp, &at))));
                }
                if expected != end {
                    return Err("causal exponential digit batch failed".into());
                }
                let exp_digest = bind(next, b"silupcs1", &cp.digit_values);
                if cp.qk.len() != dimension + 11
                    || cp.key.len() != dimension + 10
                    || cp
                        .qk_remainders
                        .iter()
                        .chain(&cp.rotated)
                        .chain([&cp.rotated_key])
                        .any(|&x| x >= MODULUS)
                {
                    return Err("invalid causal QK proof".into());
                }
                let [r1, r2] = cp.qk_remainders;
                let seed = bind(exp_digest, b"patt-qkr", &[cp.histogram, r1, r2]);
                let max_mix = draw_fields(seed, 1)[0];
                let target = add(
                    add(mul(16384, add(mul(16384, score), r2)), mul(1448, r1)),
                    mul(mul(1448, max_mix), selected_dot),
                );
                let (qpoint, digest, end) = product_rounds(seed, target, &cp.qk)?;
                if end != mul(cp.rotated[0], cp.rotated[1]) {
                    return Err("causal QK product failed".into());
                }
                let seed = bind(digest, b"patt-key", &cp.rotated);
                let (kpoint, mut digest, end) = product_rounds(seed, cp.rotated[1], &cp.key)?;
                let q = equality(query_time);
                let qs = equality(&qpoint[..dimension]);
                let k = equality(&pv_point[4..]);
                let ks = equality(&kpoint[..dimension]);
                let mut suffix = 0;
                let mut time_weight = 0;
                for i in (0..=r.position as usize).rev() {
                    suffix = add(suffix, mul(q[i], qs[i]));
                    time_weight = add(time_weight, mul(suffix, mul(k[i], ks[i])));
                }
                let h = equality(&pv_point[..4]);
                let hs = equality(&qpoint[dimension..dimension + 4]);
                let kh = equality(&kpoint[dimension..dimension + 3]);
                let heads = (0..16).fold(0, |a, i| add(a, mul(mul(h[i], hs[i]), kh[i / 2])));
                let mut selected_weight = 0;
                for t in 0..=r.position as usize {
                    let head = (0..16).fold(0, |acc, j| {
                        add(
                            acc,
                            mul(mul(h[j], hs[j]), mul(kh[j / 2], ks[selected(t, j)])),
                        )
                    });
                    selected_weight = add(selected_weight, mul(mul(q[t], qs[t]), head));
                }
                let coefficient = mul(
                    1448,
                    mul(
                        add(mul(time_weight, heads), mul(max_mix, selected_weight)),
                        eq(&qpoint[dimension + 4..], &kpoint[dimension + 3..]),
                    ),
                );
                if end != mul(coefficient, cp.rotated_key) {
                    return Err("causal key prefix failed".into());
                }
                let mut previous_head_norm = [(Vec::new(), 0), (Vec::new(), 0)];
                for (side, (old, value)) in [(&qpoint, cp.rotated[0]), (&kpoint, cp.rotated_key)]
                    .into_iter()
                    .enumerate()
                {
                    let rot = &cp.rotations[side];
                    if rot.rounds.len() != old.len()
                        || rot.remainder >= MODULUS
                        || rot.normalized >= MODULUS
                    {
                        return Err("invalid block RoPE proof".into());
                    }
                    let seed = bind(digest, b"prevrope", &[value, rot.remainder]);
                    let (point, next, end) =
                        product_rounds(seed, add(mul(16384, value), rot.remainder), &rot.rounds)?;
                    let c = old.len() - 7;
                    let u = equality(&old[c..]);
                    let trig = rope_coefficients(&u, &point[c..], &rotations);
                    let te = equality(&old[..dimension]);
                    let ts = equality(&point[..dimension]);
                    let coeff = (0..=r.position as usize)
                        .fold(0, |a, t| add(a, mul(mul(te[t], ts[t]), trig(t))));
                    if end
                        != mul(
                            rot.normalized,
                            mul(coeff, eq(&old[dimension..c], &point[dimension..c])),
                        )
                    {
                        return Err("block RoPE product failed".into());
                    }
                    previous_head_norm[side] = (point, rot.normalized);
                    digest = next;
                }
                let mut previous_projected_qk = [(Vec::new(), 0), (Vec::new(), 0)];
                let mut previous_qk_stats = [(Vec::new(), [0; 5]), (Vec::new(), [0; 5])];
                for (side, (p, val)) in previous_head_norm.iter().enumerate() {
                    let (rows, channel) = p.split_at(p.len() - 7);
                    let (pt, next, stats, eval) = reduce_norm(
                        &cp.norms[side],
                        digest,
                        *val,
                        rows,
                        channel,
                        previous_qk_norm[side],
                        0,
                        None,
                        &[],
                        Some((26 * layer + if side == 0 { 1 } else { 17 }, 16 >> side)),
                    )?;
                    previous_projected_qk[side] = (pt, cp.norms[side].residual);
                    previous_qk_stats[side] = (stats, eval);
                    digest = next;
                }
                if cp.qkv.len() != dimension + 10
                    || cp.normalized_input >= MODULUS
                    || cp.qkv_remainders.iter().any(|&x| x >= MODULUS)
                {
                    return Err("invalid QKV projection".into());
                }
                let [(qp, q), (kp, k)] = &previous_projected_qk;
                let [qr, kr] = cp.qkv_remainders;
                let seed = bind(digest, b"qkvinput", &[*q, *k, cp.normalized, qr, kr]);
                let mix = draw_fields(seed, 2);
                let target = add(
                    add(mul(16384, *q), qr),
                    add(
                        mul(mix[0], add(mul(16384, *k), kr)),
                        mul(mix[1], cp.normalized),
                    ),
                );
                let (p, next, end) = product_rounds(seed, target, &cp.qkv)?;
                let (ti, ci) = p.split_at(dimension);
                let weight = |coords: &[u128], matrix: &[i16]| {
                    mul(
                        eq(ti, &coords[..dimension]),
                        matrix_eval(matrix, 1024, &coords[dimension..], ci),
                    )
                };
                let coeff = add(
                    weight(qp, previous_qk[0]),
                    add(
                        mul(mix[0], weight(kp, previous_qk[1])),
                        mul(mix[1], mul(eq(ti, &pv_point[4..]), eq(ci, &channel))),
                    ),
                );
                if end != mul(cp.normalized_input, coeff) {
                    return Err("QKV input projection failed".into());
                }
                let (previous_input_point, digest_out, rows, eval) = reduce_norm(
                    &cp.input_norm,
                    next,
                    cp.normalized_input,
                    ti,
                    ci,
                    previous_input_weights,
                    o.skip,
                    Some(ot),
                    oc,
                    (layer > 0).then(|| (26 * (layer - 1) + 25, 1)),
                )?;
                let mut previous_v_input_point = pv_point[4..].to_vec();
                previous_v_input_point.extend(channel);
                let mut previous_value_point = ot.to_vec();
                previous_value_point.extend(att_channel);
                let mut previous_hidden_point = ft.to_vec();
                previous_hidden_point.extend(ch);
                let lookup_seed = bind(digest_out, b"blksilu1", &input.silu_slacks);
                let (silu_table_point, digest_out) = verify_silu(
                    lookup_seed,
                    input.silu_slacks,
                    input.preactivation,
                    input.factors[0],
                    &draw_fields(lookup_seed, 4),
                    &input.silu_rounds,
                    input.silu_histogram,
                )?;
                if input.address_rounds.len() != previous_factor_point.len()
                    || input
                        .addresses
                        .iter()
                        .chain(input.address_rounds.iter().flatten())
                        .any(|&v| v >= MODULUS)
                {
                    return Err("invalid SiLU address proof".into());
                }
                let seed = bind(digest_out, b"blkaddr1", &[input.silu_histogram]);
                let (address_point, digest_out, check) =
                    selector_reduction(seed, input.silu_histogram, &input.address_rounds);
                if check
                    != input
                        .addresses
                        .iter()
                        .copied()
                        .fold(eq(&previous_factor_point, &address_point), mul)
                {
                    return Err("SiLU address sumcheck failed".into());
                }
                let digest_out = bind(digest_out, b"adrleaf1", &input.addresses);
                let mix = draw_fields(digest_out, 4);
                let target = mix
                    .iter()
                    .zip(input.addresses)
                    .fold(0, |s, (&m, v)| add(s, mul(m, v)));
                let (digit_point, digest_out, end) =
                    product_rounds(digest_out, target, &input.digit_rounds)?;
                let mut expected = 0;
                for (n, &leaf) in input.digit_values.iter().enumerate() {
                    if leaf >= MODULUS {
                        return Err("noncanonical SiLU digit evaluation".into());
                    }
                    let start = 14usize.saturating_sub(4 * n + 4);
                    let bits = (14 - 4 * n).min(4);
                    let mut at = vec![0; 4 - bits];
                    at.extend_from_slice(&silu_table_point[start..start + bits]);
                    expected = add(expected, mul(mix[n], mul(leaf, eq(&digit_point, &at))));
                }
                if end != expected {
                    return Err("SiLU digit batch failed".into());
                }
                let digest_out = bind(digest_out, b"silupcs1", &input.digit_values);
                blocks.push(BlockClaim {
                    digit_point,
                    digit_values: input.digit_values,
                    address_point,
                    addresses: input.addresses,
                    silu_table_point,
                    silu_histogram: input.silu_histogram,
                    silu_slacks: input.silu_slacks,
                    previous_input_point,
                    previous_input_value: cp.input_norm.residual,
                    previous_input_statistics: (rows, eval),
                    qkv_input: (p, cp.normalized_input),
                    qkv_remainders: cp.qkv_remainders,
                    previous_projected_qk,
                    previous_qk_stats,
                    previous_qk_numerators: cp.norms.each_ref().map(|n| n.evaluations[2]),
                    previous_head_norm,
                    previous_rope_remainders: cp.rotations.each_ref().map(|r| r.remainder),
                    previous_qk_remainders: cp.qk_remainders,
                    previous_causal_mass: mask,
                    previous_rotated_query: (qpoint, cp.rotated[0]),
                    previous_rotated_key: (kpoint, cp.rotated_key),
                    previous_exp_point: table_point,
                    previous_exp_address_point: address_point_exp,
                    previous_exp_digit_point: digit_point_exp,
                    previous_exp_digits: cp.digit_values,
                    previous_exp_addresses: cp.addresses,
                    previous_exp_histogram: cp.histogram,
                    previous_exp_interval: cp.interval,
                    previous_v_input_point,
                    previous_v_input: cp.normalized,
                    previous_v_remainder: cp.value_remainder,
                    previous_statistics_point: stats_point,
                    previous_attention_statistics: cp.statistics,
                    previous_pv_point: pv_point,
                    previous_pv_factors: cp.factors,
                    previous_value_point,
                    previous_attention_value: o.activated,
                    previous_block_input: o.skip,
                    previous_attention_remainder: o.remainder,
                    previous_attention_point,
                    previous_attention_residual: input.post.residual,
                    previous_post_point,
                    previous_post_stats,
                    post_numerator: input.post.evaluations[2],
                    input_numerator: cp.input_norm.evaluations[2],
                    previous_hidden_point,
                    previous_hidden: input.hidden,
                    previous_affine_remainders: input.affine_remainders,
                    previous_preactivation: input.preactivation,
                    previous_factor_point,
                    previous_factors: input.factors,
                    previous_gate_remainder: input.gate_remainder,
                    previous_mlp_point,
                    previous_mlp: proj.activated,
                    previous_skip: proj.skip,
                    previous_remainder: proj.remainder,
                });
                incoming = &blocks.last().unwrap().previous_input_point;
                value_in = cp.input_norm.residual;
                digest_in = digest_out;
            }
            let (time, channel) = incoming.split_at(dimension);
            // The first block's input and RMSNorm weights are public. Evaluate its
            // division witnesses while checking the embedding at the residual point.
            let first = blocks.last().ok_or("missing embedding block")?;
            let (stats_point, claimed_stats) = &first.previous_input_statistics;
            let stats_basis = equality(stats_point);
            let norm_basis = equality(&first.qkv_input.0[dimension..]);
            let basis = equality(channel);
            let mut embedding_stats = [0; 5];
            let mut embedded = 0;
            for (t, (w, &id)) in equality(time)
                .into_iter()
                .zip(tokens)
                .take(r.position as usize + 1)
                .enumerate()
            {
                let start = id as usize * 1024;
                let row = &embeddings[start..start + 1024];
                let squares: u64 = row.iter().map(|&x| i64::from(x).pow(2) as u64).sum();
                let adjusted = squares + 1024 * 268 + 512;
                let den = (adjusted / 1024).isqrt();
                let lower = adjusted - 1024 * den * den;
                let upper = 2048 * den + 1023 - lower;
                let mut residual = 0;
                let mut remainder = 0;
                for (c, &x) in row.iter().enumerate() {
                    residual = add(residual, signed_product(basis[c], i32::from(x)));
                    let n = i64::from(x) * i64::from(layers[0].input_norm[c]);
                    let q = n.signum() * ((n.abs() + den as i64 / 2) / den as i64);
                    if q.unsigned_abs() >= 1 << 28 {
                        return Err("embedding normalization exceeds activation range".into());
                    }
                    remainder = add(
                        remainder,
                        signed_product(norm_basis[c], (n - q * den as i64) as i32),
                    );
                }
                embedded = add(embedded, mul(w, residual));
                let d = u128::from(den);
                for (sum, value) in embedding_stats.iter_mut().zip([
                    inverse(d),
                    d,
                    remainder,
                    lower.into(),
                    upper.into(),
                ]) {
                    *sum = add(*sum, mul(stats_basis[t], value));
                }
            }
            if value_in != embedded || embedding_stats != *claimed_stats {
                return Err("embedding or input RMSNorm evaluation failed".into());
            }
            Ok(DownClaim {
                blocks,
                previous_point,
                previous_residual: input.norm.residual,
                input_statistics_point: stats,
                input_numerator: input.norm.evaluations[2],
                input_statistics: input_stats,
                normalized_point,
                normalized: d.input.value,
                block_input_point: mid_point,
                middle_remainder: middle.remainder,
                weighted_values,
                block_input: d.block_input,
                attention_point,
                attention: d.attention,
                selector_point,
                lookup_point,
                preactivation: d.preactivation,
                hidden_point,
                hidden: d.hidden,
                factor_point: factor_point.to_vec(),
                factors: d.factors,
                product_remainder: d.product_remainder,
                position: r.position,
                skip_point: r.point.clone(),
                skip: d.skip,
                gate_point: point,
                gate: d.gate,
                remainder: d.remainder,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut queries = joint.to_vec();
    for (row, raw) in down.iter().zip(&proof.down) {
        for (p, proof) in row.weighted_values.iter().zip(&raw.weighted_values) {
            for x in p.rotation_points[0]
                .iter()
                .copied()
                .chain([p.pre_rotation[0], proof.query.square, p.query_remainders[0]])
                .chain(p.query_projected_point.iter().copied())
                .chain([proof.query.projected, p.query_remainders[1]])
                .chain(p.channel_point.iter().copied())
                .chain([p.rotated[0], p.rotation_remainders[0]])
            {
                queries.extend(x.to_le_bytes());
            }
        }
    }
    mixes.extend(draw_fields(hash(&queries), 240 * k));
    let mut gate_weights = Vec::with_capacity(3 * k);
    for op in 0..3 {
        for (i, claim) in down.iter().enumerate() {
            let start = 38 * i + 10 + 5 * op;
            let mix = &mixes[start..start + 5];
            let (point, y, r) = if op == 0 {
                (&claim.gate_point, claim.gate, claim.product_remainder)
            } else if op == 2 {
                (
                    &claim.factor_point,
                    claim.preactivation,
                    proof.down[i].gate_remainder,
                )
            } else {
                (
                    &claim.factor_point,
                    claim.factors[1],
                    proof.down[i].up_remainder,
                )
            };
            let mass = sub(1, mul(point[0], point[1]));
            combined = add(combined, rounding_target(y, r, mass, mix));
            gate_weights.push((equality(point), rounding_coefficients(1, mix, 0x0fff_ffff)));
        }
    }
    for (i, d) in proof.down.iter().enumerate() {
        for (n, &v) in d.interval_slacks.iter().chain(&d.selectors).enumerate() {
            combined = add(combined, mul(v, mixes[38 * i + 25 + n]))
        }
    }
    let mut division_weights = Vec::with_capacity(k * 72);
    let mut division = |at: usize, mass: u128, quotient: u128, remainder: u128| {
        let [q, span, rem, gap, flag]: [u128; 5] = mixes[at..at + 5].try_into().unwrap();
        let bound = (mass - 1) / 2;
        combined = add(
            combined,
            add(
                mul(q, quotient),
                add(
                    mul(rem, add(remainder, bound)),
                    add(mul(gap, 2 * bound), flag),
                ),
            ),
        );
        let tag = sub(flag, mul(span, 0xffffffe));
        let even = 1 - (mass & 1);
        [
            add(q, span),
            span,
            add(rem, gap),
            gap,
            sub(add(tag, q), mul(even, add(rem, gap))),
            sub(sub(tag, mul(q, 0xfffffff)), mul(even, gap)),
            flag,
        ]
    };
    for (i, row) in down.iter().enumerate() {
        for (head, p) in row.weighted_values.iter().enumerate() {
            division_weights.push(division(
                38 * k + (i * 16 + head) * 5,
                p.mass,
                p.quotient,
                p.remainder,
            ));
        }
    }
    for (i, row) in down.iter().enumerate() {
        let ss = proof.down[i].middle.square as u64;
        let den = (ss / 1024 + u64::from(ss % 1024 >= 512) + 268).isqrt();
        let w = division(
            374 * k + i * 5,
            den.into(),
            row.hidden,
            row.middle_remainder,
        );
        division_weights.extend([w; 8]);
    }
    for (i, row) in down.iter().enumerate() {
        for (h, p) in row.weighted_values.iter().enumerate() {
            let square = proof.down[i].weighted_values[h].query.square;
            division_weights.push(division(
                379 * k + (16 * i + h) * 5,
                ((square + 64) / 128 + 268).isqrt(),
                p.pre_rotation[0],
                p.query_remainders[0],
            ));
        }
    }
    for (i, row) in down.iter().enumerate() {
        for (h, p) in row.weighted_values.iter().enumerate() {
            division_weights.push(division(
                459 * k + (16 * i + h) * 5,
                16384,
                proof.down[i].weighted_values[h].query.projected,
                p.query_remainders[1],
            ));
        }
    }
    for (i, row) in down.iter().enumerate() {
        for (h, p) in row.weighted_values.iter().enumerate() {
            division_weights.push(division(
                539 * k + (16 * i + h) * 5,
                16384,
                p.rotated[0],
                p.rotation_remainders[0],
            ));
        }
    }
    let mut qk_weights = Vec::with_capacity(16 * k);
    for (i, d) in down.iter().enumerate() {
        for (h, pv) in d.weighted_values.iter().enumerate() {
            let active = equality(&pv.time)[..=d.position as usize]
                .iter()
                .copied()
                .fold(0, add);
            let [r1, r2, _, _] = pv.score_remainders;
            let first = mul(add(mul(16384, pv.score), r2), INV_1448);
            let mut slopes = [[0; 7]; 2];
            for (side, y, r, bound) in [(0, first, r1, 0xffff_ffff), (1, pv.score, r2, 0x0fff_ffff)]
            {
                let at = 214 * k + (i * 16 + h) * 10 + 5 * side;
                let mix = &mixes[at..at + 5];
                combined = add(combined, rounding_target(y, r, active, mix));
                slopes[side] = rounding_coefficients(1, mix, bound);
            }
            qk_weights.push(slopes);
            let at = 118 * k + (i * 16 + h) * 6;
            for (n, x) in pv
                .key_evaluations
                .into_iter()
                .chain(pv.gap_slacks)
                .enumerate()
            {
                combined = add(combined, mul(mixes[at + n], x));
            }
        }
    }
    let key_basis: Vec<_> = down
        .iter()
        .flat_map(|d| d.weighted_values.iter().map(|pv| equality(&pv.key_point)))
        .collect();
    let division_basis: Vec<_> = down
        .iter()
        .map(|row| equality(&row.attention_point[4..]))
        .chain(down.iter().map(|row| equality(&row.hidden_point)))
        .chain(down.iter().flat_map(|row| {
            row.weighted_values
                .iter()
                .map(|p| equality(&p.rotation_points[0]))
        }))
        .chain(down.iter().flat_map(|row| {
            row.weighted_values
                .iter()
                .map(|p| equality(&p.query_projected_point))
        }))
        .chain(down.iter().flat_map(|row| {
            row.weighted_values
                .iter()
                .map(|p| equality(&p.channel_point))
        }))
        .collect();
    if proof.margins.iter().fold(0, |v, g| add(v, g.claim)) != combined {
        return Err("committed digits disagree with the head or RMS rounding".into());
    }
    let selector_basis: Vec<_> = down
        .iter()
        .map(|row| equality(&row.selector_point))
        .collect();
    let token = equality(&points[..m]);
    let margin_points = proof
        .margins
        .iter()
        .enumerate()
        .map(|(g, group)| {
            group.reduce(
                joint,
                g,
                &token,
                &vocab,
                points[m + 18],
                ids,
                scores,
                &weights,
                &gate_weights,
                &mixes,
                &down,
                &selector_basis,
                &division_weights,
                &division_basis,
                &key_basis,
                &qk_weights,
            )
        })
        .collect::<Result<_, _>>()?;
    Ok(HeadClaims {
        down,
        norm,
        margin_points,
        hidden_point: point,
        hidden_value: proof.product.evaluations[0],
    })
}

fn qk_digit_column(d: usize) -> (usize, usize, u128) {
    let (side, n, l) = if d < 27 { (0, d, 8) } else { (1, d - 27, 7) };
    let (col, shift) = if n < 2 * l {
        (n / l, n % l)
    } else if n < 2 * l + 8 {
        (2 + (n - 2 * l) / 4, (n - 2 * l) % 4)
    } else {
        (4 + n - 2 * l - 8, 0)
    };
    (side, col, 1u128 << (4 * shift))
}
fn rounding_target(y: u128, r: u128, active: u128, mix: &[u128]) -> u128 {
    add(
        mul(mix[0], y),
        add(
            mul(mix[2], r),
            mul(
                active,
                add(mix[4], add(mul(8191, mix[2]), mul(16382, mix[3]))),
            ),
        ),
    )
}
fn rounding_coefficients(basis: u128, mix: &[u128], bound: u128) -> [u128; 7] {
    let [q, span, rem, gap, flag] = std::array::from_fn(|j| mul(basis, mix[j]));
    let tag = sub(sub(flag, gap), mul(span, bound - 1));
    [
        add(q, span),
        span,
        add(rem, gap),
        gap,
        sub(add(tag, q), rem),
        sub(tag, mul(q, bound)),
        flag,
    ]
}
fn rounding_weight(coef: &[u128], n: usize) -> u128 {
    if n >= 22 {
        coef[n - 18]
    } else {
        let col = if n < 7 {
            0
        } else if n < 14 {
            1
        } else if n < 18 {
            2
        } else {
            3
        };
        mul(
            coef[col],
            1 << (4 * if n < 14 { n % 7 } else { (n - 14) % 4 }),
        )
    }
}
impl MarginProof {
    fn reduce(
        &self,
        head: [u8; 32],
        group: usize,
        token: &[u128],
        vocab: &[u128],
        eta: u128,
        ids: &[u32],
        scores: &[i32],
        weights: &[[u128; 21]],
        gates: &[(Vec<u128>, [u128; 7])],
        mixes: &[u128],
        rows: &[DownClaim],
        selector_basis: &[Vec<u128>],
        division_weights: &[[u128; 7]],
        division_basis: &[Vec<u128>],
        key_basis: &[Vec<u128>],
        qk_weights: &[[[u128; 7]; 2]],
    ) -> Result<[u128; 16], String> {
        if self
            .values
            .iter()
            .chain(self.rounds.iter().flatten())
            .any(|&v| v >= MODULUS)
        {
            return Err("noncanonical margin proof".into());
        }
        let mut seed = [0; 64];
        seed[..32].copy_from_slice(&head);
        seed[32..40].copy_from_slice(&0x76312d6e6967726du64.to_le_bytes());
        seed[40..48].copy_from_slice(&(group as u64).to_le_bytes());
        seed[48..].copy_from_slice(&self.claim.to_le_bytes());
        let digest = hash(&seed);
        let anchor = draw_fields(digest, 110);
        let eq = equality(&anchor[4..16]);
        let mut claim = self.claim;
        let offset = group * 47 * 4096;
        let greedy = ids.len() * 151937 * 11;
        let gate_start = greedy + weights.len() * 80;
        let slack_start = gate_start + gates.len() * 76800;
        let selector_start = slack_start + ids.len() * 3072 * 28;
        let division_start = selector_start + ids.len() * 12288;
        let key_start = division_start + ids.len() * 291840;
        let width =
            (rows.iter().map(|r| r.position as usize).max().unwrap() + 1).next_power_of_two();
        let gap_start = key_start + ids.len() * 64 * width;
        let qk_start = gap_start + ids.len() * 256 * width;
        let live = qk_start + ids.len() * 832 * width;
        let time_basis: Vec<_> = rows
            .iter()
            .flat_map(|r| r.weighted_values.iter().map(|pv| equality(&pv.time)))
            .collect();
        for p in 0..47 {
            let n = live.saturating_sub(offset + p * 4096).min(4096);
            let mass = if n == 4096 {
                1
            } else {
                eq[..n].iter().copied().fold(0, add)
            };
            claim = add(claim, mul(anchor[16 + p], mass));
        }
        let (point, _, claim) = cubic_rounds(digest, claim, &self.rounds);
        let eq_at = |a: u128, b: u128| add(mul(a, b), mul(sub(1, a), sub(1, b)));
        let eq_a = (0..4).fold(1, |v, j| mul(v, eq_at(point[j], anchor[j])));
        let eq_t = (4..16).fold(1, |v, j| mul(v, eq_at(point[j], anchor[19 - j])));
        let t = equality(&point[4..].iter().rev().copied().collect::<Vec<_>>());
        let addr = (0..4).fold(0, |v, j| add(v, mul(1 << j, point[j])));
        let selector_weights: Vec<[u128; 4]> = rows
            .iter()
            .enumerate()
            .map(|(i, row)| {
                std::array::from_fn(|n| {
                    (0..4).fold(mixes[i * 38 + 29 + n], |w, b| {
                        let j = 4 * n + b;
                        let t = if j < 14 { row.lookup_point[13 - j] } else { 0 };
                        mul(w, eq_at(point[b], t))
                    })
                })
            })
            .collect();
        let key_weights: Vec<[u128; 4]> = rows
            .iter()
            .flat_map(|row| &row.weighted_values)
            .enumerate()
            .map(|(i, pv)| {
                std::array::from_fn(|n| {
                    (0..4).fold(mixes[118 * ids.len() + i * 6 + n], |w, b| {
                        let j = 4 * n + b;
                        mul(
                            w,
                            eq_at(point[b], if j < 13 { pv.table_point[12 - j] } else { 0 }),
                        )
                    })
                })
            })
            .collect();
        let mut terminal = 0;
        for (p, &o) in self.values.iter().enumerate() {
            let mut u = mul(anchor[16 + p], eq_t);
            let v = mul(mul(anchor[63 + p], eq_t), eq_a);
            for (j, &weight) in t
                .iter()
                .take(live.saturating_sub(offset + p * 4096))
                .enumerate()
            {
                let digit = offset + p * 4096 + j;
                if let Some(tail) = digit.checked_sub(qk_start) {
                    let cell = tail / 52;
                    let h = cell / width;
                    let t = cell % width;
                    if t <= rows[h / 16].position as usize {
                        let d = tail % 52;
                        let (side, col, scale) = qk_digit_column(d);
                        u = add(
                            u,
                            mul(
                                weight,
                                mul(
                                    addr,
                                    mul(time_basis[h][t], mul(qk_weights[h][side][col], scale)),
                                ),
                            ),
                        );
                    }
                    continue;
                }
                if let Some(tail) = digit.checked_sub(gap_start) {
                    let cell = tail / 16;
                    let i = cell / width;
                    let t = cell % width;
                    if t <= rows[i / 16].position as usize {
                        let basis = time_basis[i][t];
                        let m = mixes[118 * ids.len() + i * 6 + 4 + (tail % 16) / 8];
                        u = add(
                            u,
                            mul(
                                weight,
                                mul(addr, mul(basis, mul(m, 1u128 << (4 * (tail % 8))))),
                            ),
                        );
                    }
                    continue;
                }
                if let Some(tail) = digit.checked_sub(key_start) {
                    let cell = tail / 4;
                    let i = cell / width;
                    let t = cell % width;
                    if t <= rows[i / 16].position as usize {
                        u = add(
                            u,
                            mul(weight, mul(key_basis[i][t], key_weights[i][tail % 4])),
                        );
                    }
                    continue;
                }
                if let Some(tail) = digit.checked_sub(division_start) {
                    let (cell, n) = if let Some(j) = tail.checked_sub(ids.len() * 189440) {
                        let n = j % 25;
                        (
                            5120 * ids.len() + j / 25,
                            n + if n >= 22 {
                                12
                            } else if n >= 18 {
                                6
                            } else {
                                0
                            },
                        )
                    } else {
                        (tail / 37, tail % 37)
                    };
                    let (col, shift) = match n {
                        0..=6 => (0, n),
                        7..=13 => (1, n - 7),
                        14..=23 => (2, n - 14),
                        24..=33 => (3, n - 24),
                        _ => (4 + n - 34, 0),
                    };
                    let slope = mul(
                        if cell < ids.len() * 2048 {
                            division_basis[cell / 2048][cell % 128]
                        } else if cell >= ids.len() * 3072 {
                            let j = cell - ids.len() * 3072;
                            division_basis[2 * ids.len() + j / 128][j % 128]
                        } else {
                            let j = cell - ids.len() * 2048;
                            division_basis[ids.len() + j / 1024][j % 1024]
                        },
                        mul(division_weights[cell / 128][col], 1u128 << (4 * shift)),
                    );
                    u = add(u, mul(weight, mul(addr, slope)));
                    continue;
                }
                if let Some(tail) = digit.checked_sub(selector_start) {
                    let cell = tail / 4;
                    let row = cell / 3072;
                    u = add(
                        u,
                        mul(
                            weight,
                            mul(
                                selector_basis[row][cell % 3072],
                                selector_weights[row][tail % 4],
                            ),
                        ),
                    );
                    continue;
                }
                if let Some(tail) = digit.checked_sub(slack_start) {
                    let cell = tail / 28;
                    let row = cell / 3072;
                    let n = tail % 28;
                    let basis = gates[ids.len() + row].0[cell % 3072];
                    let w = mul(mixes[row * 38 + 25 + n / 7], 1 << (4 * (n % 7)));
                    u = add(u, mul(weight, mul(addr, mul(basis, w))));
                    continue;
                }
                if let Some(tail) = digit.checked_sub(gate_start) {
                    let cell = tail / 25;
                    let n = tail % 25;
                    let (basis, coef) = &gates[cell / 3072];
                    let slope = rounding_weight(coef, n);
                    u = add(u, mul(weight, mul(addr, mul(basis[cell % 3072], slope))));
                    continue;
                }
                if let Some(tail) = digit.checked_sub(greedy) {
                    let coef = weights[tail / 80];
                    let j = tail % 80;
                    let term = match j {
                        55..=79 => mul(addr, rounding_weight(&coef[14..], j - 55)),
                        30..=54 => mul(addr, rounding_weight(&coef[7..], j - 30)),
                        28 => add(coef[4], mul(addr, coef[5])),
                        29 => mul(addr, coef[6]),
                        _ => mul(mul(addr, 1 << (4 * (j % 7))), coef[j / 7]),
                    };
                    u = add(u, mul(weight, term));
                    continue;
                }
                let nibble = digit % 11;
                let e = digit / 11;
                let row = e / 151937;
                let id = e % 151937;
                let lower = id == 151936;
                let basis = mul(token[row], if lower { eta } else { vocab[id] });
                let mut term = mul(addr, 1 << (4 * nibble));
                if !lower {
                    term = sub(0, term);
                }
                if nibble == 0 {
                    let y = i64::from(scores[row]) - i64::from(!lower && id < (ids[row] as usize));
                    let cap = if lower {
                        y * 16384 - 8192 + i64::from(y <= 0)
                    } else {
                        y * 16384 + 8192 - i64::from(y >= 0)
                    };
                    term = if cap < 0 {
                        sub(term, cap.unsigned_abs() as u128)
                    } else {
                        add(term, cap as u128)
                    };
                }
                u = add(u, mul(weight, mul(basis, term)));
            }
            terminal = add(terminal, mul(o, add(u, mul(v, sub(o, 1)))));
        }
        if terminal != claim {
            return Err("greedy margin sumcheck failed".into());
        }
        point
            .try_into()
            .map_err(|_| "invalid margin dimension".into())
    }
}
fn head_context(
    context: [u8; 32],
    descriptor: &[u8; 320],
    tokens: &[u32],
    positions: &[u32],
) -> [u8; 32] {
    let mut bytes = b"akita/qwen3/greedy-head/v5".to_vec();
    bytes.extend(context);
    bytes.extend(descriptor);
    for seq in [tokens, positions] {
        bytes.extend((seq.len() as u64).to_le_bytes());
        for x in seq {
            bytes.extend(x.to_le_bytes());
        }
    }
    hash(&bytes)
}
fn projection_seed(context: [u8; 32], width: u32, p: &[u128], q: &[u128], claim: u128) -> [u8; 32] {
    let mut bytes = b"akita/qwen3/raw-projection/v1".to_vec();
    bytes.extend(context);
    bytes.extend(width.to_le_bytes());
    bytes.extend((p.len() as u64).to_le_bytes());
    bytes.extend((q.len() as u64).to_le_bytes());
    for x in p.iter().chain(q) {
        bytes.extend(x.to_le_bytes())
    }
    bytes.extend(claim.to_le_bytes());
    hash(&bytes)
}
// Accumulate the interpolated reciprocal as one fraction without a field inversion per row.
fn norm_statistics(
    sums: impl Iterator<Item = u64>,
    point: &[u128],
    width: u128,
    expected: [u128; 5],
) -> bool {
    let mut numerator = 0;
    let mut product = 1;
    let mut values = [0; 4];
    for (weight, ss) in equality(point).into_iter().zip(sums) {
        let ss = u128::from(ss);
        let adjusted = ss + width * 268 + width / 2;
        let den = (adjusted / width).isqrt();
        let lo = adjusted - width * den * den;
        let hi = 2 * width * den + width - 1 - lo;
        numerator = add(mul(numerator, den), mul(weight, product));
        product = mul(product, den);
        for (sum, x) in values.iter_mut().zip([den, ss, lo, hi]) {
            *sum = add(*sum, mul(weight, x));
        }
    }
    numerator == mul(expected[0], product) && values == expected[1..]
}
fn inverse(x: u128) -> u128 {
    let mut z = 1;
    for b in (0..128).rev() {
        z = mul(z, z);
        if (MODULUS - 2) >> b & 1 != 0 {
            z = mul(z, x);
        }
    }
    z
}
fn signed_product(value: u128, weight: i32) -> u128 {
    let n = mul(value, weight.unsigned_abs() as u128);
    if weight < 0 {
        sub(0, n)
    } else {
        n
    }
}
fn exp_interval_eval(table_point: &[u128], mix: &[u128], exp_table: &[u32]) -> u128 {
    equality(table_point)
        .into_iter()
        .take(4097)
        .enumerate()
        .fold(0, |a, (j, w)| {
            let l = (64 * j).saturating_sub(32);
            let u = if j == 4096 {
                2 * 0xfffffff
            } else {
                64 * j + 31
            };
            let exp = u128::from(exp_table.get(j).copied().unwrap_or(0));
            add(
                a,
                mul(
                    w,
                    add(
                        exp,
                        add(
                            mix[2],
                            add(mul(mix[0], l as u128), mul(mix[1], (u - l) as u128)),
                        ),
                    ),
                ),
            )
        })
}
fn rope_coefficients<'a>(
    u: &[u128],
    point: &[u128],
    rotations: &'a [[i32; 2]],
) -> impl Fn(usize) -> u128 + 'a {
    let v = equality(point);
    let terms: [(u128, u128); 64] = std::array::from_fn(|i| {
        (
            add(mul(v[i], u[i]), mul(v[64 + i], u[64 + i])),
            sub(mul(v[i], u[64 + i]), mul(v[64 + i], u[i])),
        )
    });
    move |t| {
        rotations[64 * t..64 * (t + 1)]
            .iter()
            .zip(&terms)
            .fold(0, |a, (&[cos, sin], &(cw, sw))| {
                add(a, add(signed_product(cw, cos), signed_product(sw, sin)))
            })
    }
}
fn rope_table(tokens: usize) -> Vec<[i32; 2]> {
    (0..tokens)
        .flat_map(|p| {
            (0..64).map(move |i| {
                let angle = p as f64 * 1e6f64.powf(-(i as f64) / 64.);
                [
                    (angle.cos() * 16384.).round() as i32,
                    (angle.sin() * 16384.).round() as i32,
                ]
            })
        })
        .collect()
}
fn matrix_eval(weights: &[i16], width: usize, output: &[u128], input: &[u128]) -> u128 {
    let inner = equality(input);
    weights
        .chunks_exact(width)
        .zip(equality(output))
        .fold(0, |total, (row, basis)| {
            let v = row.iter().zip(&inner).fold(0, |acc, (&w, &p)| {
                let v = mul(w.unsigned_abs() as u128, p);
                if w < 0 {
                    sub(acc, v)
                } else {
                    add(acc, v)
                }
            });
            add(total, mul(v, basis))
        })
}
fn equality(point: &[u128]) -> Vec<u128> {
    let mut eq = vec![1];
    for &r in point {
        eq.resize(eq.len() * 2, 0);
        for i in (0..eq.len() / 2).rev() {
            let right = mul(eq[i], r);
            eq[2 * i] = sub(eq[i], right);
            eq[2 * i + 1] = right;
        }
    }
    eq
}
fn cubic_rounds(
    mut digest: [u8; 32],
    mut claim: u128,
    rounds: &[[u128; 3]],
) -> (Vec<u128>, [u8; 32], u128) {
    let mut point = vec![0; rounds.len()];
    for (x, &[c0, c2, c3]) in point.iter_mut().zip(rounds) {
        let mut bytes = [0; 80];
        bytes[..32].copy_from_slice(&digest);
        for (slot, c) in bytes[32..].chunks_exact_mut(16).zip([c0, c2, c3]) {
            slot.copy_from_slice(&c.to_le_bytes());
        }
        digest = hash(&bytes);
        *x = u128::from_le_bytes(digest[..16].try_into().unwrap()) % MODULUS;
        let c1 = sub(sub(sub(claim, add(c0, c0)), c2), c3);
        claim = add(c0, mul(*x, add(c1, mul(*x, add(c2, mul(*x, c3))))));
    }
    (point, digest, claim)
}
fn selector_reduction(
    mut digest: [u8; 32],
    mut value: u128,
    messages: &[[u128; 5]],
) -> (Vec<u128>, [u8; 32], u128) {
    let mut point = Vec::with_capacity(messages.len());
    for c in messages {
        let mut bytes = [0u8; 112];
        bytes[..32].copy_from_slice(&digest);
        for (dst, v) in bytes[32..].chunks_exact_mut(16).zip(c) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        digest = hash(&bytes);
        let r = u128::from_le_bytes(digest[..16].try_into().unwrap()) % MODULUS;
        point.push(r);
        let c1 = c[1..]
            .iter()
            .fold(sub(value, add(c[0], c[0])), |a, &v| sub(a, v));
        let high = c[1..].iter().rev().fold(0, |a, &v| add(v, mul(r, a)));
        value = add(c[0], mul(r, add(c1, mul(r, high))));
    }
    (point, digest, value)
}
fn product_rounds(
    mut digest: [u8; 32],
    claim: u128,
    rounds: &[[u128; 2]],
) -> Result<(Vec<u128>, [u8; 32], u128), String> {
    let mut value = claim;
    let mut point = Vec::with_capacity(rounds.len());
    for &[zero, quadratic] in rounds {
        if zero >= MODULUS || quadratic >= MODULUS {
            return Err("noncanonical round".into());
        }
        let mut bytes = [0; 64];
        bytes[..32].copy_from_slice(&digest);
        bytes[32..48].copy_from_slice(&zero.to_le_bytes());
        bytes[48..].copy_from_slice(&quadratic.to_le_bytes());
        digest = hash(&bytes);
        let r = u128::from_le_bytes(digest[..16].try_into().unwrap()) % MODULUS;
        point.push(r);
        value = add(
            zero,
            mul(
                r,
                add(sub(value, add(zero, zero)), mul(sub(r, 1), quadratic)),
            ),
        );
    }
    Ok((point, digest, value))
}
impl ProductProof {
    fn reduce_product(&self, digest: [u8; 32], claim: u128) -> Result<Vec<u128>, String> {
        if self
            .evaluations
            .iter()
            .chain([&claim])
            .any(|&v| v >= MODULUS)
        {
            return Err("noncanonical product evaluation".into());
        }

        let (point, digest, value) = product_rounds(digest, claim, &self.rounds)?;
        if digest != self.digest || mul(self.evaluations[0], self.evaluations[1]) != value {
            return Err("product sumcheck failed".into());
        }
        Ok(point)
    }
    /// The returned point and value are the remaining input-tensor claim.
    /// The context must bind the model, operation, and previous transcript.
    pub fn verify_projection(
        &self,
        width: u32,
        weights: &[i16],
        p: &[u128],
        q: &[u128],
        context: [u8; 32],
        claim: u128,
    ) -> Result<(Vec<u128>, u128), String> {
        if !width.is_power_of_two()
            || width.ilog2() as usize != self.rounds.len()
            || q.len() >= 32
            || p.len() >= 32
            || weights.len() != (1usize << q.len()) * width as usize
            || self
                .evaluations
                .iter()
                .chain(p)
                .chain(q)
                .chain([&claim])
                .any(|&x| x >= MODULUS)
        {
            return Err("invalid projection statement".into());
        }
        let point = self.reduce_product(projection_seed(context, width, p, q, claim), claim)?;
        let inner = equality(&point);
        let mut weight = 0;
        for (row, eq) in weights.chunks_exact(width as usize).zip(equality(q)) {
            let mut sum = 0;
            for (&w, &basis) in row.iter().zip(&inner) {
                let term = mul(w.unsigned_abs() as u128, basis);
                sum = if w < 0 {
                    sub(sum, term)
                } else {
                    add(sum, term)
                };
            }
            weight = add(weight, mul(eq, sum));
        }
        if self.evaluations[1] != weight {
            return Err("projection weight evaluation differs".into());
        }
        let mut input_point = p.to_vec();
        input_point.extend(point);
        Ok((input_point, self.evaluations[0]))
    }
}

struct Reader<'a> {
    wire: &'a [u8],
    sponge: [u64; 25],
    input: usize,
    output: usize,
}
impl Reader<'_> {
    fn absorb(&mut self, bytes: &[u8]) {
        for word in bytes.chunks_exact(8) {
            if self.input == 17 {
                permute(&mut self.sponge);
                self.input = 0;
            }
            self.sponge[self.input] = u64::from_le_bytes(word.try_into().unwrap());
            self.input += 1;
        }
        self.output = 17;
    }
    fn draw(&mut self) -> u64 {
        if self.output == 17 {
            permute(&mut self.sponge);
            self.output = 0;
        }
        self.input = 0;
        let x = self.sponge[self.output];
        self.output += 1;
        x
    }
    fn fields<const N: usize>(&mut self) -> Result<[u128; N], String> {
        let (encoded, rest) = self
            .wire
            .split_at_checked(16 * N)
            .ok_or("truncated field group")?;
        let values = std::array::from_fn(|i| {
            u128::from_le_bytes(encoded[16 * i..16 * i + 16].try_into().unwrap())
        });
        if values.iter().any(|&v| v >= MODULUS) {
            return Err("noncanonical field group".into());
        }
        self.wire = rest;
        self.absorb(encoded);
        Ok(values)
    }
    fn nonce(&mut self) -> Result<u32, String> {
        let mut n = 0;
        for shift in (0..32).step_by(7) {
            let (&b, rest) = self.wire.split_first().ok_or("missing nonce")?;
            self.wire = rest;
            if (shift == 28 && b > 15) || (shift != 0 && b == 0) {
                return Err("noncanonical nonce".into());
            }
            n |= u32::from(b & 127) << shift;
            if b < 128 {
                self.absorb(&u64::from(n).to_le_bytes());
                return Ok(n);
            }
        }
        Err("nonce exceeds u32".into())
    }
    fn work(&mut self, bits: u32) -> Result<(), String> {
        if self.nonce()? >= (128 << bits) || self.draw() & ((1 << bits) - 1) != 0 {
            return Err("invalid Akita proof of work".into());
        }
        Ok(())
    }
    fn challenges(&mut self, bits: u32, n: usize) -> Result<Vec<u128>, String> {
        self.work(bits)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..=n {
            let v = self.draw() as u128 | ((self.draw() as u128) << 64);
            if v < MODULUS && out.len() < n {
                out.push(v);
            }
        }
        if out.len() != n {
            return Err("insufficient canonical challenges".into());
        }
        Ok(out)
    }
}
/// Check the root transcript through the digit-range reduction only. The returned
/// claim still needs the relation sumcheck and recursive PCS verification.
pub fn reduce_root_range(
    seed: [u8; 32],
    session: &[u8],
    commitment: &[u8; 256],
    point: &[u128],
    values: &[u128],
    prefix: &[u8],
) -> Result<(Vec<u128>, u128), String> {
    let (point, image, _) = reduce_root_relation(seed, session, commitment, point, values, prefix)?;
    Ok((point, image))
}
/// Replay the root prefix and derive the range point, digit image and initial
/// relation claim. The successor still needs a relation proof and authentication.
pub fn reduce_root_relation(
    seed: [u8; 32],
    session: &[u8],
    commitment: &[u8; 256],
    point: &[u128],
    values: &[u128],
    prefix: &[u8],
) -> Result<(Vec<u128>, u128, u128), String> {
    let state = replay_range(seed, session, commitment, point, values, prefix)?;
    if !state.ch.wire.is_empty() {
        return Err("trailing range proof data".into());
    }
    Ok((state.r, state.image, state.joint))
}
struct RootReplay<'a> {
    ch: Reader<'a>,
    successor: [u128; 16],
    coins: Vec<u64>,
    alpha: u128,
    beta: Vec<u128>,
    weights: Vec<u128>,
    r: Vec<u128>,
    image: u128,
    joint: u128,
    binary: u128,
    mix: u128,
}
fn replay_range<'a>(
    seed: [u8; 32],
    session: &[u8],
    commitment: &[u8; 256],
    point: &[u128],
    values: &[u128],
    prefix: &'a [u8],
) -> Result<RootReplay<'a>, String> {
    let (d, terms, rank_bits, blocks, rounds) = match (point.len(), values.len()) {
        (13, 2) => (512u32, 19, 113, 8, 20usize),
        (16, 47) => (128u32, 31, 98, 2, 22usize),
        _ => return Err("unknown root profile".into()),
    };
    if point.iter().chain(values).any(|&v| v >= MODULUS)
        || commitment
            .as_chunks::<16>()
            .0
            .iter()
            .any(|&b| u128::from_le_bytes(b) >= MODULUS)
    {
        return Err("noncanonical public field".into());
    }
    let mut ch = Reader {
        wire: prefix,
        sponge: [0; 25],
        input: 0,
        output: 17,
    };
    let (desc, header) = profile(point.len(), seed);
    ch.absorb(&public_instance(&desc, session));
    let mut data = header.to_vec();
    data.extend(commitment);
    ch.absorb(&hash(&data));
    for v in point.iter().chain(values) {
        ch.absorb(&v.to_le_bytes());
    }
    let payload = ch.fields::<16>()?;
    let weights = ch.challenges(values.len().ilog2() + 1, values.len())?;
    if ch.nonce()? >= FOLD_ATTEMPTS {
        return Err("fold response nonce out of range".into());
    }
    if d == 128 {
        ch.work(6)?;
    }
    let coins = (0..(values.len() * blocks * (terms + rank_bits)).div_ceil(64))
        .map(|_| ch.draw())
        .collect();
    let successor = ch.fields::<16>()?;
    let alpha = ch.challenges(d.ilog2() + 1, 1)?[0];
    let mut tau = ch.challenges(5, rounds)?;
    tau.rotate_right(7);
    let mut selector = ch.challenges(3, 4)?;
    selector.reverse();
    let beta = equality(&selector);
    let mut claim = 0;
    let mut r = Vec::with_capacity(rounds);
    for anchor in tau {
        let coeff = ch.fields::<4>()?;
        let x = ch.challenges(3, 1)?[0];
        let sum = coeff.iter().copied().fold(0, add);
        let at_x = coeff.iter().rev().fold(0, |acc, &v| add(v, mul(x, acc)));
        claim = add(sub(claim, mul(anchor, sum)), mul(x, at_x));
        r.push(x);
    }
    let [image] = ch.fields::<1>()?;
    let terminal = [0, 2, 6, 12]
        .into_iter()
        .fold(1, |acc, k| mul(acc, sub(image, k)));
    if terminal != claim {
        return Err("invalid range sumcheck".into());
    }
    let binary = ch.challenges(1, 1)?[0];
    let mix = ch.challenges(1, 1)?[0];

    let at_alpha = |v: &[u128]| v.iter().rev().fold(0, |acc, &x| add(x, mul(alpha, acc)));
    let root = std::array::from_fn::<_, 16, _>(|i| {
        u128::from_le_bytes(commitment[16 * i..16 * i + 16].try_into().unwrap())
    });
    let scalar = weights
        .iter()
        .zip(values)
        .fold(0, |acc, (&w, &v)| add(acc, mul(w, v)));
    // Both supported profiles have eleven rows before the public scalar row.
    let joint = add(
        add(mul(mix, image), mul(beta[9], at_alpha(&root))),
        add(mul(beta[10], at_alpha(&payload)), mul(beta[11], scalar)),
    );
    Ok(RootReplay {
        ch,
        successor,
        coins,
        alpha,
        beta,
        weights,
        r,
        image,
        joint,
        binary,
        mix,
    })
}

/// Verify the root reduction with the trusted public Akita matrix for this seed.
/// The returned successor commitment, point, and value require recursive verification.
pub fn reduce_root_opening(
    seed: [u8; 32],
    session: &[u8],
    commitment: &[u8; 256],
    query: &[u128],
    values: &[u128],
    proof: &[u8],
    public_matrix: &[u128],
) -> Result<([u128; 16], Vec<u128>, u128), String> {
    let mut st = replay_range(seed, session, commitment, query, values, proof)?;
    let (target, w) = verify_root_relation(&mut st, query, public_matrix)?;
    if !st.ch.wire.is_empty() {
        return Err("trailing root relation data".into());
    }
    Ok((st.successor, target, w))
}

fn verify_root_relation(
    st: &mut RootReplay<'_>,
    query: &[u128],
    public_matrix: &[u128],
) -> Result<(Vec<u128>, u128), String> {
    let mut joint = st.joint;
    let mut target = Vec::with_capacity(st.r.len());
    for _ in 0..st.r.len() {
        let [c0, c2, c3] = st.ch.fields::<3>()?;
        let x = st.ch.challenges(2, 1)?[0];
        target.push(x);
        let c1 = sub(sub(sub(joint, add(c0, c0)), c2), c3);
        joint = add(c0, mul(x, add(c1, mul(x, add(c2, mul(x, c3))))));
    }
    let [w] = st.ch.fields::<1>()?;
    let q = root_digit_weight(&st.r, &target, st.binary, st.mix)?;
    let l = root_linear_weight(st, query, &target, public_matrix)?;
    if joint != mul(w, add(l, mul(add(w, 1), q))) {
        return Err("root relation sumcheck failed".into());
    }
    Ok((target, w))
}

/// Replays the root and the first recursive range check. The returned digit-image
/// claim still requires the recursive relation and all subsequent openings.
pub fn reduce_recursive_range(
    seed: [u8; 32],
    session: &[u8],
    commitment: &[u8; 256],
    query: &[u128],
    values: &[u128],
    proof: &[u8],
    public_matrix: &[u128],
) -> Result<([u128; 16], Vec<u128>, u128, u128), String> {
    recursive_check(
        seed,
        session,
        commitment,
        query,
        values,
        proof,
        public_matrix,
        RecursiveStop::Range,
    )
}
/// Verify both the first recursive range and relation, returning the next opening obligation.
pub fn reduce_recursive_relation(
    seed: [u8; 32],
    session: &[u8],
    commitment: &[u8; 256],
    query: &[u128],
    values: &[u128],
    proof: &[u8],
    public_matrix: &[u128],
) -> Result<([u128; 16], Vec<u128>, u128), String> {
    let (root, point, value, _) = recursive_check(
        seed,
        session,
        commitment,
        query,
        values,
        proof,
        public_matrix,
        RecursiveStop::Relation,
    )?;
    Ok((root, point, value))
}
enum RecursiveStop {
    Range,
    Relation,
    TraceRange,
    TraceRelation,
}

/// Reduce the second recursive digit range to its digit-image claim.
pub fn reduce_trace_range(
    seed: [u8; 32],
    session: &[u8],
    commitment: &[u8; 256],
    query: &[u128],
    values: &[u128],
    proof: &[u8],
    public_matrix: &[u128],
) -> Result<([u128; 16], Vec<u128>, u128), String> {
    let (root, point, image, _) = recursive_check(
        seed,
        session,
        commitment,
        query,
        values,
        proof,
        public_matrix,
        RecursiveStop::TraceRange,
    )?;
    Ok((root, point, image))
}

pub fn reduce_trace_relation(
    seed: [u8; 32],
    session: &[u8],
    commitment: &[u8; 256],
    query: &[u128],
    values: &[u128],
    proof: &[u8],
    public_matrix: &[u128],
) -> Result<([u128; 16], Vec<u128>, u128), String> {
    let (root, point, value, _) = recursive_check(
        seed,
        session,
        commitment,
        query,
        values,
        proof,
        public_matrix,
        RecursiveStop::TraceRelation,
    )?;
    Ok((root, point, value))
}

fn recursive_check(
    seed: [u8; 32],
    session: &[u8],
    commitment: &[u8; 256],
    query: &[u128],
    values: &[u128],
    proof: &[u8],
    public_matrix: &[u128],
    stop: RecursiveStop,
) -> Result<([u128; 16], Vec<u128>, u128, u128), String> {
    let mut st = replay_range(seed, session, commitment, query, values, proof)?;
    let result = read_recursive(&mut st, query, public_matrix, stop)?;
    if !st.ch.wire.is_empty() {
        return Err("trailing recursive proof bytes".into());
    }
    Ok(result)
}

/// Read the third fold and derive its sparse challenges. Its raw commitment
/// remains an obligation for the following range, relation and terminal proof.
pub fn read_third_fold(
    seed: [u8; 32],
    session: &[u8],
    root: &[u8; 256],
    query: &[u128],
    values: &[u128],
    proof: &[u8],
    matrix: &[u128],
) -> Result<([u128; 128], Vec<[i8; 64]>), String> {
    let (ch, root, coins, _) = third_channel(seed, session, root, query, values, proof, matrix)?;
    if !ch.wire.is_empty() {
        return Err("trailing third fold bytes".into());
    }
    Ok((root, coins))
}
pub fn reduce_third_range(
    seed: [u8; 32],
    session: &[u8],
    root: &[u8; 256],
    query: &[u128],
    values: &[u128],
    proof: &[u8],
    matrix: &[u128],
) -> Result<(Vec<u128>, u128, Option<u128>), String> {
    let (mut ch, _, _, _) = third_channel(seed, session, root, query, values, proof, matrix)?;
    let (rounds, stages, cap) = if query.len() == 13 {
        (18, &[2, 4, 4][..], None)
    } else {
        (19, &[4, 4][..], Some(402091717))
    };
    let ((_, point, _, image, _, _), response) =
        read_range_inner(&mut ch, 64, rounds, 4, stages, cap, true)?;
    if !ch.wire.is_empty() {
        return Err("trailing third range data".into());
    }
    Ok((point, image, response.map(|(z, _)| z)))
}
pub fn reduce_third_relation(
    seed: [u8; 32],
    session: &[u8],
    root: &[u8; 256],
    query: &[u128],
    values: &[u128],
    proof: &[u8],
    matrix: &[u128],
) -> Result<([u128; 128], Vec<u128>, u128), String> {
    let (ch, r, p, v) = read_third_relation(seed, session, root, query, values, proof, matrix)?;
    if !ch.wire.is_empty() {
        return Err("trailing relation bytes".into());
    }
    Ok((r, p, v))
}
fn read_third_relation<'a>(
    seed: [u8; 32],
    session: &[u8],
    root: &[u8; 256],
    query: &[u128],
    values: &[u128],
    proof: &'a [u8],
    matrix: &[u128],
) -> Result<(Reader<'a>, [u128; 128], Vec<u128>, u128), String> {
    let (mut ch, root, coins, (prior, payload, incoming, value)) =
        third_channel(seed, session, root, query, values, proof, matrix)?;
    let (rounds, stages, cap, row) = if query.len() == 13 {
        (18, &[2, 4, 4][..], None, 13)
    } else {
        (19, &[4, 4][..], Some(402091717), 11)
    };
    let ((alpha, anchor, beta, image, binary, mix), norm) =
        read_range_inner(&mut ch, 64, rounds, 4, stages, cap, true)?;
    let joint = add(
        relation_claim(alpha, &beta, row, &prior, &payload, value, mix, image),
        norm.map_or(0, |(z, eta)| mul(z, eta)),
    );
    let (point, v, claim) = ch.relation_rounds(joint, rounds)?;
    let (l, spans) = trace_linear_at(
        coins.len(),
        None,
        alpha,
        &beta,
        &incoming,
        &point,
        &coins,
        matrix,
        norm.map(|(_, eta)| (eta, anchor.as_slice())),
    )?;
    let q = digit_weight(&anchor, &point, binary, mix, &spans);
    if claim != mul(v, add(l, mul(add(v, 1), q))) {
        return Err("third recursive relation failed".into());
    }
    Ok((ch, root, point, v))
}
/// Verify the complete opening of one packed one-hot group against its public commitment.
pub fn verify_opening(
    key: &VerifierKey,
    session: &[u8],
    root: &[u8; 256],
    query: &[u128],
    values: &[u128],
    proof: &[u8],
) -> Result<(), String> {
    let seed = key.seed;
    let matrix = &key.matrix;
    let (mut ch, current, mut point, mut value) =
        read_third_relation(seed, session, root, query, values, proof, matrix)?;
    let mut prior = current.to_vec();
    for last in [false, true] {
        let (rank, outer, blocks, cap, pool, rounds, selector) = match (last, query.len()) {
            (false, 13) => (5, 2, 7, None, 0, 17, 4),
            (false, _) => (4, 2, 9, Some(1348418954), 373, 17, 4),
            (true, 13) => (4, 1, 4, Some(2489788259), 297, 17, 3),
            (true, _) => (4, 1, 4, Some(2562482807), 297, 17, 3),
        };
        let payload = ch.fold_payload::<64>(&point, value, blocks)?;
        let coins = if cap.is_some() {
            filtered_coins(&mut ch, blocks, pool)?
        } else {
            fold_coins(&(0..blocks * 2).map(|_| ch.draw()).collect::<Vec<_>>())
        };
        let (next, terminal) = if last {
            let fields = ch.fields::<1280>()?;
            let mut binding: Vec<_> = fields.into_iter().flat_map(u128::to_le_bytes).collect();
            let (digest, tail) = ch
                .wire
                .split_at_checked(32)
                .ok_or("truncated terminal commitment")?;
            binding.extend_from_slice(digest);
            ch.wire = tail;
            ch.absorb(digest);
            (Vec::new(), binding)
        } else {
            (ch.fields::<64>()?.to_vec(), Vec::new())
        };
        let ((alpha, anchor, beta, image, binary, mix), norm) =
            read_range_inner(&mut ch, 64, rounds, selector, &[2, 4, 4], cap, false)?;
        let at = |ring: &[u128]| ring.iter().rev().fold(0, |s, &v| add(v, mul(s, alpha)));
        let mut joint = mul(mix, image);
        for (i, ring) in prior.chunks_exact(64).enumerate() {
            joint = add(joint, mul(beta[1 + rank + i], at(ring)));
        }
        let er = 1 + rank + outer;
        joint = add(
            joint,
            add(mul(beta[er], at(&payload)), mul(beta[er + 1], value)),
        );
        joint = add(joint, norm.map_or(0, |(z, eta)| mul(z, eta)));
        let (p, v, end) = ch.relation_rounds(joint, rounds)?;
        let (linear, spans) = trace_linear_at(
            blocks,
            Some((rank, outer)),
            alpha,
            &beta,
            &point,
            &p,
            &coins,
            matrix,
            norm.map(|(_, eta)| (eta, anchor.as_slice())),
        )?;
        let q = digit_weight(&anchor, &p, binary, mix, &spans);
        if end != mul(v, add(linear, mul(add(v, 1), q))) {
            return Err(format!(
                "raw recursive relation failed at {} blocks",
                blocks
            ));
        }
        if last {
            return verify_terminal(ch, &terminal, &p, v, matrix);
        }
        point = p;
        value = v;
        prior = next;
    }
    unreachable!()
}
fn third_channel<'a>(
    seed: [u8; 32],
    session: &[u8],
    root: &[u8; 256],
    query: &[u128],
    values: &[u128],
    proof: &'a [u8],
    matrix: &[u128],
) -> Result<
    (
        Reader<'a>,
        [u128; 128],
        Vec<[i8; 64]>,
        ([u128; 16], [u128; 16], Vec<u128>, u128),
    ),
    String,
> {
    let mut st = replay_range(seed, session, root, query, values, proof)?;
    let (prior, point, value, _) =
        read_recursive(&mut st, query, matrix, RecursiveStop::TraceRelation)?;
    let ch = &mut st.ch;
    let blocks: usize = if query.len() == 13 { 7 } else { 16 };
    let payload = ch.fold_payload(&point, value, blocks)?;
    let coins = if blocks == 7 {
        fold_coins(&(0..blocks * 2).map(|_| ch.draw()).collect::<Vec<_>>())
    } else {
        filtered_coins(ch, 16, 478)?
    };
    let root = ch.fields::<128>()?;
    Ok((st.ch, root, coins, (prior, payload, point, value)))
}
fn read_recursive(
    st: &mut RootReplay<'_>,
    query: &[u128],
    public_matrix: &[u128],
    stop: RecursiveStop,
) -> Result<([u128; 16], Vec<u128>, u128, u128), String> {
    let (target, w) = verify_root_relation(st, query, public_matrix)?;
    let ch = &mut st.ch;
    let (blocks, sd, stages, rounds) = if query.len() == 13 {
        (30usize, 128u32, &[2, 4, 4][..], 21)
    } else {
        (92, 64, &[4][..], 22)
    };
    let (evaluation, words, root) = ch.read_fold(&target, w, blocks)?;
    let (alpha, anchor, beta, image, binary, mix) = read_digit_range(ch, sd, rounds, 4, stages)?;
    let row = if sd == 128 { 11 } else { 14 };
    let joint = relation_claim(alpha, &beta, row, &st.successor, &evaluation, w, mix, image);
    if matches!(stop, RecursiveStop::Range) {
        return Ok((root, anchor, image, joint));
    }
    let (point, value) = {
        let (point, value, claim) = ch.relation_rounds(joint, rounds)?;
        let (linear, spans) = recursive_linear_at(
            sd as usize,
            alpha,
            &beta,
            &target,
            &point,
            &words,
            public_matrix,
        )?;
        let q = digit_weight(&anchor, &point, binary, mix, &spans);
        if claim != mul(value, add(linear, mul(add(value, 1), q))) {
            return Err("recursive relation sumcheck failed".into());
        }
        (point, value)
    };
    if matches!(
        stop,
        RecursiveStop::TraceRange | RecursiveStop::TraceRelation
    ) {
        let (blocks, rounds, selector) = if sd == 128 {
            (18usize, 19, 5)
        } else {
            (46, 20, 4)
        };
        let (payload, coins, commitment) = ch.read_fold(&point, value, blocks)?;
        let (alpha, anchor, beta, image, binary, mix) =
            read_digit_range(ch, 64, rounds, selector, stages)?;
        let joint = relation_claim(
            alpha,
            &beta,
            if sd == 128 { 16 } else { 12 },
            &root,
            &payload,
            value,
            mix,
            image,
        );
        if matches!(stop, RecursiveStop::TraceRelation) {
            let (x, v, end) = ch.relation_rounds(joint, rounds)?;
            let (l, spans) = trace_linear_at(
                blocks,
                None,
                alpha,
                &beta,
                &point,
                &x,
                &fold_coins(&coins),
                public_matrix,
                None,
            )?;
            let q = digit_weight(&anchor, &x, binary, mix, &spans);
            if end != mul(v, add(l, mul(add(v, 1), q))) {
                return Err("evaluation-trace relation failed".into());
            }
            return Ok((commitment, x, v, joint));
        }
        return Ok((commitment, anchor, image, joint));
    }
    Ok((root, point, value, joint))
}

fn relation_claim(
    alpha: u128,
    beta: &[u128],
    row: usize,
    root: &[u128],
    payload: &[u128],
    w: u128,
    mix: u128,
    image: u128,
) -> u128 {
    let poly = |coeff: &[u128]| coeff.iter().rev().fold(0, |a, &c| add(c, mul(a, alpha)));
    add(
        mul(mix, image),
        add(
            mul(beta[row], w),
            add(
                mul(beta[row - 2], poly(root)),
                mul(beta[row - 1], poly(payload)),
            ),
        ),
    )
}

impl Reader<'_> {
    fn relation_rounds(
        &mut self,
        joint: u128,
        rounds: usize,
    ) -> Result<(Vec<u128>, u128, u128), String> {
        let mut claim = joint;
        let mut point = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let [c0, c2, c3] = self.fields::<3>()?;
            let x = self.challenges(2, 1)?[0];
            point.push(x);
            let c1 = sub(claim, add(add(c0, c0), add(c2, c3)));
            claim = add(c0, mul(x, add(c1, mul(x, add(c2, mul(x, c3))))));
        }
        let [value] = self.fields::<1>()?;
        Ok((point, value, claim))
    }
    fn fold_payload<const N: usize>(
        &mut self,
        point: &[u128],
        value: u128,
        blocks: usize,
    ) -> Result<[u128; N], String> {
        for x in point.iter().copied().chain([value]) {
            self.absorb(&x.to_le_bytes());
        }
        let payload = self.fields::<N>()?;
        if self.nonce()? >= FOLD_ATTEMPTS {
            return Err("recursive response nonce out of range".into());
        }
        self.work(blocks.next_power_of_two().ilog2())?;
        Ok(payload)
    }
    fn read_fold(
        &mut self,
        point: &[u128],
        value: u128,
        blocks: usize,
    ) -> Result<([u128; 16], Vec<u64>, [u128; 16]), String> {
        let payload = self.fold_payload(point, value, blocks)?;
        let words = (0..blocks * 2).map(|_| self.draw()).collect();
        Ok((payload, words, self.fields::<16>()?))
    }
}

fn read_digit_range(
    ch: &mut Reader<'_>,
    sd: u32,
    rounds: usize,
    selector_bits: usize,
    stages: &[usize],
) -> Result<(u128, Vec<u128>, Vec<u128>, u128, u128, u128), String> {
    Ok(read_range_inner(ch, sd, rounds, selector_bits, stages, None, true)?.0)
}
fn read_range_inner(
    ch: &mut Reader<'_>,
    sd: u32,
    rounds: usize,
    selector_bits: usize,
    stages: &[usize],
    cap: Option<u128>,
    compressed: bool,
) -> Result<
    (
        (u128, Vec<u128>, Vec<u128>, u128, u128, u128),
        Option<(u128, u128)>,
    ),
    String,
> {
    let alpha = ch.challenges(sd.ilog2() + 1, 1)?[0];
    let mut anchor = ch.challenges(5, rounds)?;
    anchor.rotate_right(6);
    let mut selector = ch.challenges(selector_bits.ilog2() + 1, selector_bits)?;
    selector.reverse();
    let beta = equality(&selector);
    let mut claim = 0;
    let mut weights = vec![1];
    for (stage, &degree) in stages.iter().enumerate() {
        if let Some(cap) = cap.filter(|_| stage + 1 == stages.len()) {
            let [norm] = ch.fields::<1>()?;
            if norm > cap {
                return Err("recursive response norm exceeds its cap".into());
            }
            let merge = ch.challenges(1, 1)?[0];
            claim = add(claim, mul(merge, norm));
            let mut equality = 1;
            for r in &mut anchor {
                let [c0, c2, c3, c4, c5] = ch.fields::<5>()?;
                let x = ch.challenges(3, 1)?[0];
                let c1 = sub(claim, [c0, c0, c2, c3, c4, c5].into_iter().fold(0, add));
                claim = [c5, c4, c3, c2, c1, c0]
                    .into_iter()
                    .fold(0, |a, c| add(mul(a, x), c));
                equality = mul(equality, add(mul(x, *r), mul(sub(1, x), sub(1, *r))));
                *r = x;
            }
            let [z, image] = ch.fields::<2>()?;
            if claim
                != add(
                    mul(equality, range_leaf(&weights, image)),
                    mul(merge, mul(z, z)),
                )
            {
                return Err("fused range and response norm mismatch".into());
            }
            let eta = ch.challenges(1, 1)?[0];
            let binary = if compressed {
                ch.challenges(1, 1)?[0]
            } else {
                0
            };
            let mix = ch.challenges(1, 1)?[0];
            return Ok(((alpha, anchor, beta, image, binary, mix), Some((z, eta))));
        }
        for r in &mut anchor {
            let c = if degree == 2 {
                ch.fields::<2>()?.to_vec()
            } else {
                ch.fields::<4>()?.to_vec()
            };
            let x = ch.challenges(if degree == 2 { 2 } else { 3 }, 1)?[0];
            let value = c.iter().rev().fold(0, |acc, &v| add(v, mul(x, acc)));
            claim = add(
                sub(claim, mul(*r, c.iter().copied().fold(0, add))),
                mul(x, value),
            );
            *r = x;
        }
        if stage + 1 == stages.len() {
            let [image] = ch.fields::<1>()?;
            let expected = range_leaf(&weights, image);
            if expected != claim {
                return Err("recursive range leaf mismatch".into());
            }
            let binary = if compressed {
                ch.challenges(1, 1)?[0]
            } else {
                0
            };
            let mix = ch.challenges(1, 1)?[0];
            return Ok(((alpha, anchor, beta, image, binary, mix), None));
        }
        let children = if stages == [4, 4] {
            ch.fields::<4>()?.to_vec()
        } else if degree == 2 {
            ch.fields::<2>()?.to_vec()
        } else {
            ch.fields::<8>()?.to_vec()
        };
        let expected = weights
            .iter()
            .zip(children.chunks_exact(degree))
            .fold(0, |sum, (&w, v)| add(sum, v.iter().copied().fold(w, mul)));
        if expected != claim {
            return Err("recursive range product mismatch".into());
        }
        let gamma = ch.challenges(if degree == 2 { 1 } else { 3 }, 1)?[0];
        weights = std::iter::successors(Some(1), |&w| Some(mul(w, gamma)))
            .take(children.len())
            .collect();
        claim = weights
            .iter()
            .zip(children)
            .fold(0, |sum, (&w, v)| add(sum, mul(w, v)));
    }
    unreachable!()
}

fn range_leaf(weights: &[u128], image: u128) -> u128 {
    weights.iter().enumerate().fold(0, |sum, (i, &w)| {
        add(
            sum,
            (4 * i..4 * i + 4).fold(w, |p, k| mul(p, sub(image, (k * (k + 1)) as u128))),
        )
    })
}

// Evaluate the public linear functional at the outgoing point. Each rotation
// incorporates the sign change at X^degree = -1 before evaluating at alpha.
fn trace_linear_at(
    blocks: usize,
    raw: Option<(usize, usize)>,
    alpha: u128,
    beta: &[u128],
    query: &[u128],
    point: &[u128],
    challenges: &[[i8; 64]],
    matrix: &[u128],
    physical: Option<(u128, &[u128])>,
) -> Result<(u128, Vec<[u32; 6]>), String> {
    let (ranks, outer, depth, fold, radix) = if let Some((r, o)) = raw {
        (r, o, 22, 2, 64)
    } else if blocks == 18 {
        (8, 2, 22, 3, 64)
    } else if blocks == 7 {
        (5, 2, 22, 2, 64)
    } else if blocks == 16 {
        (4, 1, 26, 2, 32)
    } else {
        (5, 1, 43, 4, 8)
    };
    let cols = if raw.is_some() { 512usize } else { 1024 };
    let powers = |x, n| {
        std::iter::successors(Some(1), |&v| Some(mul(v, x)))
            .take(n)
            .collect::<Vec<_>>()
    };
    let ap = powers(alpha, 65);
    let gadget = powers(radix, depth);
    let eq = |v: &[u128]| equality(&v.iter().rev().copied().collect::<Vec<_>>());
    let dot = |a: &[u128], b: &[u128]| a.iter().zip(b).fold(0, |s, (&x, &y)| add(s, mul(x, y)));
    // Contract a full ring before applying its outer equality weight. Moving the
    // negacyclic rotations onto the shared lane basis makes each matrix row a dot product.
    let lanes = [16usize, 32, 64].map(|d| eq(&point[..d.ilog2() as usize]));
    let power = lanes.each_ref().map(|w| dot(w, &ap));
    let rotations = std::array::from_fn::<_, 3, _>(|i| {
        let w = &lanes[i];
        let mut v = power[i];
        w.iter()
            .rev()
            .map(|&x| {
                let y = v;
                v = sub(mul(alpha, v), mul(x, add(1, ap[w.len()])));
                y
            })
            .collect::<Vec<_>>()
    });
    let key = |i: usize, n| {
        let weights = &rotations[i];
        let d = weights.len();
        Ok::<Vec<u128>, String>(
            matrix
                .get(..d * n)
                .ok_or("short evaluation-trace matrix")?
                .chunks_exact(d)
                .map(|row| dot(row, weights))
                .collect(),
        )
    };
    let large = key(2, (cols * ranks).max(outer * ranks * blocks * depth))?;
    let mid = key(1, 512)?;
    let last = key(0, 256)?;
    let coins = challenges
        .iter()
        .map(|c| {
            c.iter()
                .zip(&rotations[2])
                .fold(0, |s, (&v, &w)| add(s, signed_product(w, i32::from(v))))
        })
        .collect::<Vec<_>>();
    let lane = dot(&lanes[2], &eq(&query[..6]));
    let split = 6 + cols.ilog2() as usize;
    let col = eq(&query[6..split]);
    let block = eq(&query[split..]);
    let z_basis = physical.map(|(eta, p)| (mul(eta, dot(&lanes[2], &eq(&p[..6]))), eq(&p[6..])));
    let low = [4, 5, 6].map(|b| eq(&point[b..8]));
    let high = eq(&point[8..]);
    let (spans, _, _) = trace_spans(
        cols as u32,
        blocks as u32,
        ranks as u32,
        outer as u32,
        depth as u32,
        fold as u32,
    );
    let br = 1 + ranks;
    let er = br + outer;
    let fr = er + 1;
    let mut total = 0;
    for (seg, &[_, _, _, n, _, start]) in spans.iter().enumerate() {
        let n = n as usize;
        let basis = if seg < 3 { 2 } else { usize::from(seg < 5) };
        let d = lanes[basis].len();
        let planes = [1, depth, depth, 128, 128, 128, 128][seg];
        for j in (0..n * planes).step_by(d) {
            let v = match seg {
                0 => {
                    let c = j / 64 / fold;
                    let w = (0..ranks).fold(mul(beta[0], mul(col[c], power[2])), |s, r| {
                        add(s, mul(beta[1 + r], large[r * cols + c]))
                    });
                    let z = z_basis.as_ref().map_or(0, |(scale, w)| mul(*scale, w[c]));
                    mul(gadget[j / 64 % fold], sub(z, w))
                }
                1 | 2 => {
                    let inner = seg == 2;
                    let r = if inner { j / 64 / depth % ranks } else { 0 };
                    let b = j / 64 / depth / if inner { ranks } else { 1 };
                    let mut w = mul(beta[if inner { 1 + r } else { 0 }], coins[b]);
                    if !inner {
                        w = add(
                            w,
                            mul(
                                beta[fr + if raw.is_some() { 0 } else { 4 }],
                                mul(block[b], lane),
                            ),
                        );
                    }
                    let v = if inner {
                        (0..outer).fold(0, |s, r| {
                            add(
                                s,
                                mul(beta[br + r], large[r * blocks * ranks * depth + j / 64]),
                            )
                        })
                    } else {
                        mul(beta[er], large[j / 64])
                    };
                    add(v, mul(gadget[j / 64 % depth], w))
                }
                _ => {
                    let is_root = seg == 3 || seg == 5;
                    let first = seg < 5;
                    let from = if first {
                        if is_root {
                            br + j % n / 64
                        } else {
                            er
                        }
                    } else {
                        fr + usize::from(!is_root)
                    };
                    let to = fr + 2 * usize::from(!first) + usize::from(!is_root);
                    let bit = (1u128 << (j / n)) % MODULUS;
                    sub(
                        mul(beta[to], if first { mid[j / d] } else { last[j / d] }),
                        mul(
                            beta[from],
                            mul(bit, mul(ap[(j % n) % (2 * d)], power[basis])),
                        ),
                    )
                }
            };
            let i = start as usize + j;
            debug_assert_eq!(i % d, 0);
            total = add(total, mul(v, mul(low[basis][i % 256 / d], high[i / 256])));
        }
    }
    Ok((total, spans))
}

fn sparse_coin(table: &[u64], twos: usize, rank: u128, sign: impl Fn(usize) -> i8) -> [i8; 64] {
    let choose = |mut n: usize, mut k: usize, mut index: u64| {
        let mut mask = 0u64;
        while k > 0 {
            n -= 1;
            let size = table[n * 32 + k];
            if index >= size {
                mask |= 1 << n;
                index -= size;
                k -= 1;
            }
        }
        mask
    };
    let base = u128::from(table[64 * 32 + 31]);
    let one = choose(64, 31, (rank % base) as u64);
    let two = choose(33, twos, (rank / base) as u64);
    let (mut a, mut b, mut free) = (0, 31, 0);
    std::array::from_fn(|i| {
        if one >> i & 1 != 0 {
            a += 1;
            sign(a - 1)
        } else {
            free += 1;
            if two >> (free - 1) & 1 != 0 {
                b += 1;
                2 * sign(b - 1)
            } else {
                0
            }
        }
    })
}
fn fold_coins(words: &[u64]) -> Vec<[i8; 64]> {
    let table = terminal_binomials();
    words
        .chunks_exact(2)
        .map(|pair| {
            let x = u128::from(pair[0]) | (u128::from(pair[1]) << 64);
            sparse_coin(&table, 10, x >> 41, |i| 1 - 2 * ((x >> i) & 1) as i8)
        })
        .collect()
}

fn recursive_linear_at(
    d: usize,
    alpha: u128,
    beta: &[u128],
    query: &[u128],
    point: &[u128],
    words: &[u64],
    matrix: &[u128],
) -> Result<(u128, Vec<[u32; 6]>), String> {
    let (c, r, b, ns, base, depth, fd, ends) = if d == 128 {
        (256, 3, 30, 1, 64, 22, 2, [0, 3, 6, 9, 12, 15, 18, 21, 30])
    } else {
        (512, 6, 92, 2, 8, 43, 4, [0, 3, 6, 9, 44, 47, 50, 53, 92])
    };
    let pack = d / 64;
    let br = 1 + r;
    let er = br + ns;
    let fr = er + pack;
    let spans = recursive_spans(d as u32, r as u32, depth as u32, (c * d * fd) as u32, &ends).0;
    let powers = |v, n| {
        std::iter::successors(Some(1), |&x| Some(mul(x, v)))
            .take(n)
            .collect::<Vec<_>>()
    };
    let ap = powers(alpha, d + 1);
    let gadget = powers(base, depth);
    let key = |n: usize, count: usize| -> Result<Vec<u128>, String> {
        Ok(matrix
            .get(..n * count)
            .ok_or("short recursive public matrix")?
            .chunks_exact(n)
            .map(|row| row.iter().zip(&ap).fold(0, |a, (&x, &y)| add(a, mul(x, y))))
            .collect())
    };
    let inner = key(d, r * c)?;
    let outer = key(d, r * b * depth / ns)?;
    let eval = key(64, pack * b * depth)?;
    let mid = key(32, 512)?;
    let last = key(16, 256)?;
    let eq = |v: &[u128]| equality(&v.iter().rev().copied().collect::<Vec<_>>());
    let shift = d.ilog2() as usize;
    let col = eq(&query[shift..shift + c.ilog2() as usize]);
    let block = eq(&query[shift + c.ilog2() as usize..]);
    let lane = eq(&query[pack.ilog2() as usize..shift]);
    let coins: Vec<_> = fold_coins(words)
        .iter()
        .map(|coin| {
            [1, pack].map(|stride| {
                coin.iter().enumerate().fold(0, |a, (i, &v)| {
                    add(a, signed_product(ap[i * stride], i32::from(v)))
                })
            })
        })
        .collect();
    let low = eq(&point[..8]);
    let high = eq(&point[8..]);
    // Each 256-entry column has the same low-coordinate weights in every span.
    let mut a_weight = 0;
    let mut q_weight = 0;
    for (j, &weight) in low.iter().enumerate() {
        let pos = j % d;
        let w = mul(weight, gadget[j / d]);
        let parity = if pack == 1 {
            1
        } else if pos % 2 == 0 {
            sub(1, query[0])
        } else {
            query[0]
        };
        a_weight = add(a_weight, mul(w, ap[pos]));
        q_weight = add(q_weight, mul(w, mul(parity, ap[pos / pack])));
    }
    let columns: Vec<_> = col
        .iter()
        .enumerate()
        .map(|(j, &w)| {
            let a = (0..r).fold(0, |s, i| add(s, mul(inner[i * c + j], beta[1 + i])));
            add(mul(a, a_weight), mul(mul(beta[0], w), q_weight))
        })
        .collect();
    // The matrix, gadget and fold coefficients are constant across a ring.
    let contract = |basis: &[u128], ring| {
        low.chunks_exact(ring)
            .map(|chunk| {
                chunk
                    .iter()
                    .zip(basis)
                    .fold(0, |s, (&x, &w)| add(s, mul(x, w)))
            })
            .collect::<Vec<_>>()
    };
    let ring_ap = [contract(&ap, 64), contract(&ap, d)];
    let ring_lane = contract(&lane, 64);
    let mut total = 0;
    for &[_, kind, src, n, ring, start] in &spans {
        let (src, n, ring, start) = (src as usize, n as usize, ring as usize, start as usize);
        if kind == 0 {
            continue;
        }
        if kind == 1 {
            debug_assert_eq!(start % 256, 0);
            debug_assert_eq!(n, columns.len() * 256);
            for (&a, &w) in columns.iter().zip(&high[start / 256..][..c]) {
                total = sub(total, mul(a, w));
            }
            continue;
        }
        if kind == 2 || kind == 3 {
            let image = kind == 3;
            let nr = if image { r } else { 1 };
            debug_assert_eq!(start % ring, 0);
            for group in 0..n * depth / ring {
                let h = group % depth;
                let row = group / depth % nr;
                let bidx = (src / ring + group / depth) / nr;
                let slot = (bidx % (if image { b / ns } else { b }) * nr + row) * depth + h;
                let w = if image {
                    mul(beta[br + bidx / (b / ns)], outer[slot])
                } else {
                    (0..pack).fold(0, |a, i| {
                        add(a, mul(beta[er + i], eval[i * b * depth + slot]))
                    })
                };
                let idx = start + group * ring;
                let lane_group = idx % 256 / ring;
                let fold = mul(
                    coins[bidx][usize::from(image)],
                    beta[if image { 1 + row } else { 0 }],
                );
                let a = mul(
                    ring_ap[usize::from(image)][lane_group],
                    add(w, mul(gadget[h], fold)),
                );
                let v = if image {
                    a
                } else {
                    add(
                        a,
                        mul(
                            ring_lane[lane_group],
                            mul(gadget[h], mul(beta[fr + 4], block[bidx])),
                        ),
                    )
                };
                total = add(total, mul(high[idx / 256], v));
            }
            continue;
        }
        let len = n * if kind >= 7 { 128 } else { depth };
        for j in 0..len {
            let k = j % ring;
            let h = j / ring % depth;
            let v = match kind {
                4..=6 => {
                    let row = if kind == 4 {
                        if src == 0 {
                            0
                        } else {
                            1 + j / (depth * ring)
                        }
                    } else if src == 0 {
                        (if kind == 5 { br } else { er }) + j / (depth * ring)
                    } else {
                        fr + 2 * usize::from(ring == 16) + usize::from(kind == 6)
                    };
                    sub(
                        0,
                        mul(mul(beta[row], gadget[h]), mul(ap[k], add(1, ap[ring]))),
                    )
                }
                _ => {
                    let first = n > 32;
                    let root = kind == 7;
                    let (next, keys) = if first { (32, &mid) } else { (16, &last) };
                    let prior = if first {
                        if root {
                            d
                        } else {
                            64
                        }
                    } else {
                        32
                    };
                    let off = j % n;
                    let from = if first {
                        (if root { br } else { er }) + off / prior
                    } else {
                        fr + usize::from(!root)
                    };
                    sub(
                        mul(
                            beta[fr + 2 * usize::from(!first) + usize::from(!root)],
                            mul(keys[j / next], ap[j % next]),
                        ),
                        mul(beta[from], mul(1u128 << (j / n), ap[off % prior])),
                    )
                }
            };
            let idx = start + j;
            total = add(total, mul(v, mul(low[idx % 256], high[idx / 256])));
        }
    }
    Ok((total, spans))
}

fn root_linear_weight(
    st: &RootReplay<'_>,
    query: &[u128],
    target: &[u128],
    matrix: &[u128],
) -> Result<u128, String> {
    let (p, b, s, r, c, d, t, rb) = if query.len() == 13 {
        (2usize, 8, 4, 1, 2, 512, 19, 113)
    } else {
        (47, 2, 2, 3, 256, 128, 31, 98)
    };
    let cols128 = (p * b * d / 128 * 43)
        .max(p * b / s * r * d / 128 * 43)
        .max(if d == 128 { r * c } else { 0 });
    if matrix.len() < (128 * cols128).max(r * c * d).max(s * 128 * 128) {
        return Err("short Akita public matrix".into());
    }
    let powers = |x, n| {
        std::iter::successors(Some(1), |&v| Some(mul(v, x)))
            .take(n)
            .collect::<Vec<_>>()
    };
    let ap = powers(st.alpha, d + 1);
    let g = powers(8, 43);
    let beta = &st.beta;
    let eq = |pt: &[u128]| equality(&pt.iter().rev().copied().collect::<Vec<_>>());
    let mut binom = vec![vec![0u128; t + 1]; d + 1];
    binom[0][0] = 1;
    for n in 1..=d {
        binom[n][0] = 1;
        for k in 1..=t {
            binom[n][k] = binom[n - 1][k] + binom[n - 1][k - 1];
        }
    }
    let bit = |i: usize| (st.coins[i / 64] >> (i % 64)) & 1;
    let rotations = (0..p * b)
        .map(|idx| {
            let base = idx * (t + rb);
            let mut rank = (0..rb).fold(0u128, |v, j| v | (u128::from(bit(base + t + j)) << j));
            let mut high = d;
            let mut v = 0;
            for k in (1..=t).rev() {
                let pos = binom[..high].partition_point(|row| row[k] <= rank) - 1;
                rank -= binom[pos][k];
                high = pos;
                v = if bit(base + k - 1) == 0 {
                    add(v, ap[pos])
                } else {
                    sub(v, ap[pos])
                };
            }
            v
        })
        .collect::<Vec<_>>();
    let dot = |a: &[u128], b: &[u128]| a.iter().zip(b).fold(0, |s, (&x, &y)| add(s, mul(x, y)));
    let keys = |width, count| {
        matrix[..width * count]
            .chunks_exact(width)
            .map(|x| dot(&ap[..width], x))
            .collect::<Vec<_>>()
    };
    let k128 = keys(128, cols128);
    let k32 = keys(32, s * 512);
    let k16 = keys(16, 256);
    let inner = keys(d, r * c);
    let cb = d.ilog2() as usize;
    let vb = c.ilog2() as usize;
    let pos = eq(&query[cb..cb + vb]);
    let block = eq(&query[cb + vb..]);
    let coeff = eq(&query[..cb]);
    let lo = eq(&target[..4]);
    let hi = eq(&target[4..]);
    // All rings are multiples of sixteen. Contract their low four coordinates once.
    let ap16 = dot(&ap[..16], &lo);
    let cp: Vec<_> = coeff.chunks_exact(16).map(|v| dot(v, &lo)).collect();
    let ax: Vec<_> = (0..c)
        .map(|col| {
            (0..r).fold(mul(beta[0], pos[col]), |v, j| {
                add(v, mul(beta[1 + j], inner[j * c + col]))
            })
        })
        .collect();
    let br = 1 + r;
    let er = br + s;
    let fr = er + 1;
    let mut total = 0;
    for [_, kind, source, n, ring, start] in
        witness_spans([p as u32, b as u32, s as u32, r as u32, c as u32, d as u32]).0
    {
        if kind == 0 {
            continue;
        }
        let (source, n, ring, start) = (source as usize, n as usize, ring as usize, start as usize);
        let depth = match kind {
            1 => 1,
            7 | 8 => 128,
            _ => 43,
        };
        for i in (0..n * depth).step_by(16) {
            let h = i / ring % 43;
            let k = i % ring;
            let v = match kind {
                1 => {
                    let fd = if d == 512 { 2 } else { 3 };
                    sub(
                        0,
                        mul(g[i / d % fd], mul(ax[i / d / fd % c], mul(ap16, ap[i % d]))),
                    )
                }
                2 | 3 => {
                    let image = kind == 3;
                    let per = if image { b / s } else { b };
                    let nr = if image { r } else { 1 };
                    let src = source + i / (43 * 128) * 128 + i % 128;
                    let phys = src / (nr * d);
                    let sl = phys / (per * p);
                    let poly = phys / per % p;
                    let block_id = sl * per + phys % per;
                    let row = src / d % nr;
                    let j = src % d;
                    let slot = ((phys % (p * per) * nr + row) * (d / 128) + j / 128) * 43 + h;
                    let setup = mul(
                        mul(beta[if image { br + sl } else { er }], k128[slot]),
                        mul(ap16, ap[k]),
                    );
                    let mut fold = mul(
                        mul(
                            rotations[poly * b + block_id],
                            beta[if image { 1 + row } else { 0 }],
                        ),
                        mul(ap16, ap[j]),
                    );
                    if !image {
                        fold = add(
                            fold,
                            mul(
                                mul(beta[fr + 4], st.weights[poly]),
                                mul(block[block_id], cp[j / 16]),
                            ),
                        );
                    }
                    add(setup, mul(g[h], fold))
                }
                4..=6 => {
                    let row = if kind == 4 {
                        i / (43 * ring)
                    } else if ring == 128 {
                        if kind == 5 {
                            br + i / (43 * ring)
                        } else {
                            er
                        }
                    } else {
                        fr + usize::from(ring == 16) * 2 + usize::from(kind == 6)
                    };
                    sub(
                        0,
                        mul(
                            mul(beta[row], g[h]),
                            mul(add(1, ap[ring]), mul(ap16, ap[k])),
                        ),
                    )
                }
                _ => {
                    let root = kind == 7;
                    let first = source == 16 + (if root { s } else { 1 }) * 128 + 48;
                    let (pr, next, keys) = if first {
                        (128, 32, &k32)
                    } else {
                        (32, 16, &k16)
                    };
                    let off = i % n;
                    let from = if first {
                        if root {
                            br + off / 128
                        } else {
                            er
                        }
                    } else {
                        fr + usize::from(!root)
                    };
                    let to = fr + usize::from(!first) * 2 + usize::from(!root);
                    mul(
                        ap16,
                        sub(
                            mul(beta[to], mul(keys[i / next], ap[i % next])),
                            mul(beta[from], mul(1u128 << (i / n), ap[off % pr])),
                        ),
                    )
                }
            };
            total = add(total, mul(hi[(start + i) / 16], v));
        }
    }
    Ok(total)
}

const TERMINAL_COS: &[u8; 1024] = include_bytes!("../parameters/d64-opnorm-q48.cos");
fn terminal_binomials() -> Vec<u64> {
    let mut c = vec![0; 65 * 32];
    for n in 0..=64 {
        c[n * 32] = 1;
        for k in 1..=n.min(31) {
            c[n * 32 + k] = c[(n - 1) * 32 + k] + c[(n - 1) * 32 + k - 1];
        }
    }
    c
}
fn filtered_coins(
    reader: &mut Reader<'_>,
    count: usize,
    pool: usize,
) -> Result<Vec<[i8; 64]>, String> {
    let words: Vec<_> = (0..(pool * 131).div_ceil(64))
        .map(|_| reader.draw())
        .collect();
    let bit = |i: usize| (words[i / 64] >> (i % 64)) & 1;
    let c = terminal_binomials();
    let cos = |n: usize| i64::from_le_bytes(TERMINAL_COS[(n % 128) * 8..][..8].try_into().unwrap());
    let mut out = vec![[0i8; 64]; count];
    let mut found = 0;
    for start in (0..pool * 131).step_by(131) {
        let rank = (0..89)
            .rev()
            .fold(0u128, |x, i| 2 * x + u128::from(bit(start + 42 + i)));
        let radix = u128::from(c[64 * 32 + 31]);
        if rank >= radix * u128::from(c[33 * 32 + 11]) {
            continue;
        }
        let poly = sparse_coin(&c, 11, rank, |i| 1 - 2 * bit(start + i) as i8);
        if (1..64).step_by(2).all(|k| {
            let component = |off| {
                i128::from(
                    poly.iter()
                        .enumerate()
                        .map(|(i, &v)| i64::from(v) * cos(i * k + off))
                        .sum::<i64>(),
                )
                .abs()
                    + 53
            };
            component(0).pow(2) + component(96).pow(2) <= 324i128 << 96
        }) {
            out[found] = poly;
            found += 1;
            if found == count {
                return Ok(out);
            }
        }
    }
    Err("insufficient accepted terminal challenges".into())
}
fn terminal_digest(values: &[u128]) -> [u8; 32] {
    let mut message = b"akita-pcs/field-digest/v8".to_vec();
    message.resize(32, 0);
    for v in values {
        message.extend(v.to_le_bytes());
    }
    hash(&message)
}
fn terminal_response(data: &[u8]) -> Result<Vec<i32>, String> {
    let mut bit = 0;
    let mut take = || {
        let byte = *data.get(bit / 8).ok_or("truncated terminal response")?;
        let v = (byte >> (bit % 8)) & 1;
        bit += 1;
        Ok::<_, String>(u32::from(v))
    };
    let mut z = Vec::with_capacity(16384);
    let mut norm = 0i64;
    for _ in 0..16384 {
        let mut q = 0;
        while take()? != 0 {
            q += 1;
            if q > 255 {
                return Err("terminal coefficient exceeds 16 bits".into());
            }
        }
        let mut u = q << 8;
        for i in 0..8 {
            u |= take()? << i;
        }
        let v = (u >> 1) as i32 ^ -((u & 1) as i32);
        norm += i64::from(v).pow(2);
        z.push(v);
    }
    if norm > 1668080247
        || bit.div_ceil(8) != data.len()
        || (bit % 8 != 0 && data[bit / 8] >> (bit % 8) != 0)
    {
        return Err("invalid terminal response norm or padding".into());
    }
    Ok(z)
}
fn ring64_mul(a: &[u128], b: &[u128]) -> Vec<u128> {
    let mut c = vec![0; a.len()];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            let k = i + j;
            let z = mul(x, y);
            let v = &mut c[k % a.len()];
            *v = if k < a.len() { add(*v, z) } else { sub(*v, z) };
        }
    }
    c
}
// c(X)c(-X) lies in the half-size subring generated by X².
fn ring64_inv(a: &[u128]) -> Result<Vec<u128>, String> {
    if a.len() == 1 {
        if a[0] == 0 {
            return Err("noninvertible terminal challenge".into());
        }
        return Ok(vec![inverse(a[0])]);
    }
    let conjugate: Vec<_> = a
        .iter()
        .enumerate()
        .map(|(i, &x)| if i % 2 == 0 { x } else { sub(0, x) })
        .collect();
    let half: Vec<_> = ring64_mul(a, &conjugate).into_iter().step_by(2).collect();
    let lift: Vec<_> = ring64_inv(&half)?
        .into_iter()
        .flat_map(|v| [v, 0])
        .collect();
    Ok(ring64_mul(&conjugate, &lift))
}
fn verify_terminal(
    mut ch: Reader<'_>,
    commit: &[u8],
    point: &[u128],
    opening: u128,
    key: &[u128],
) -> Result<(), String> {
    if point.len() != 17
        || commit.len() != 1280 * 16 + 32
        || key.len() < 65536
        || opening >= MODULUS
        || point.iter().any(|&v| v >= MODULUS)
    {
        return Err("invalid terminal statement".into());
    }
    let t: Vec<_> = commit[..1280 * 16]
        .as_chunks::<16>()
        .0
        .iter()
        .map(|&b| u128::from_le_bytes(b))
        .collect();
    if t.iter().any(|&v| v >= MODULUS) {
        return Err("noncanonical terminal commitment".into());
    }
    for x in point.iter().chain([&opening]) {
        ch.absorb(&x.to_le_bytes());
    }
    let e = ch.fields::<320>()?;
    let (ed, rest) = ch
        .wire
        .split_at_checked(32)
        .ok_or("truncated terminal digest")?;
    ch.wire = rest;
    ch.absorb(ed);
    if ch.nonce()? >= FOLD_ATTEMPTS {
        return Err("invalid terminal retry".into());
    }
    ch.work(3)?;
    let coins = filtered_coins(&mut ch, 6, 327)?;
    let (len, wire) = ch
        .wire
        .split_at_checked(4)
        .ok_or("missing terminal response length")?;
    if wire.len() > 24576 || wire.len() != u32::from_le_bytes(len.try_into().unwrap()) as usize {
        return Err("invalid terminal response length".into());
    }
    let z = terminal_response(wire)?;
    let eq = |p: &[u128]| equality(&p.iter().rev().copied().collect::<Vec<_>>());
    let columns = eq(&point[6..14]);
    let mut sums = [[0; 64]; 5];
    let signed = |v: i32| {
        if v < 0 {
            sub(0, v.unsigned_abs() as u128)
        } else {
            v as u128
        }
    };
    for (c, ring) in z.chunks_exact(64).enumerate() {
        let z: Vec<_> = ring.iter().map(|&x| signed(x)).collect();
        for (j, &v) in z.iter().enumerate() {
            sums[0][j] = add(sums[0][j], mul(columns[c], v));
        }
        for row in 0..4 {
            let product = ring64_mul(&key[(row * 256 + c) * 64..][..64], &z);
            for (j, v) in product.into_iter().enumerate() {
                sums[1 + row][j] = add(sums[1 + row][j], v);
            }
        }
    }
    let mut last_t = Vec::with_capacity(256);
    let inv = ring64_inv(&coins[5].map(|x| signed(x.into())))?;
    let mut last_e = Vec::new();
    for (row, s) in sums.iter_mut().enumerate() {
        for (b, coin) in coins[..5].iter().enumerate() {
            let values = if row == 0 {
                &e[b * 64..][..64]
            } else {
                &t[(b * 4 + row - 1) * 64..][..64]
            };
            let prod = ring64_mul(&coin.map(|v| signed(v.into())), values);
            for (j, v) in prod.into_iter().enumerate() {
                s[j] = sub(s[j], v);
            }
        }
        let solved = ring64_mul(&inv, s);
        if row == 0 {
            last_e = solved
        } else {
            last_t.extend(solved);
        }
    }
    if terminal_digest(&last_e) != ed || terminal_digest(&last_t) != commit[1280 * 16..] {
        return Err("terminal ring images disagree".into());
    }
    let lo = eq(&point[..6]);
    let blocks = eq(&point[14..]);
    let value = e
        .chunks_exact(64)
        .chain([last_e.as_slice()])
        .zip(blocks)
        .fold(0, |acc, (v, b)| {
            add(
                acc,
                mul(
                    b,
                    v.iter().zip(&lo).fold(0, |s, (&x, &l)| add(s, mul(x, l))),
                ),
            )
        });
    if value != opening {
        return Err("terminal evaluation differs".into());
    }
    Ok(())
}
