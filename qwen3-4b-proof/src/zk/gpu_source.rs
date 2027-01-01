//! Dynamic CUDA FFI runtime and GPU-accelerated Akita `RootOpeningSource` for Whiteout ZK.
//!
//! Loads `libqwen3_zk_gpu.so` at runtime via `dlopen`/`dlsym` (zero compile-time CUDA
//! dependency so CPU macOS/Linux builds and CI stay clean) and accelerates:
//! 1. `SubringCoefficientPackingBatchKernel` (`q4_zk_gpu_pack`) during `prove_masked_prefix`,
//! 2. `OpeningBatchKernel::decompose_fold_batch` (`q4_zk_gpu_fold_csr`) during `prove_masked_prefix`,
//! 3. Multilinear evaluation (`q4_zk_gpu_eval_mle`) on GPU-resident `[late, trace, model]`,
//! 4. Real 4B embedding projection (`q4_zk_gpu_project_emb`) on GPU-resident `W_emb`, and
//! 5. In-VRAM 36-layer inference + CNT bit-plane materialization (`q4_zk_gpu_infer_extract`).
//!
//! Set `Q4_ZK_GPU_AUDIT=1` to verify every GPU `pack`, `fold`, and `eval_mle` output
//! bit-for-bit against the reference CPU `SignedBlockPoly` implementation.

use crate::model::H;
use crate::zk::zero_leak::{PrivateEditEntry, PrivateJumpEntry, PrivateShortlistEntry};
use akita_cpu_backend::custom_source::{
    cpu_external_inner_commitment_capability, cpu_external_inner_prepared_setup,
    AvailablePolynomialTypes, BackendKindId, CommitInnerPlan, CommitSourceClass,
    CommitSourceDescriptor, CommitmentSource, CpuFoldResponses, CpuPreparedSetup,
    DecomposeFoldBatchPlan, DecomposeFoldWitness, ExternalInnerCommitmentCapability,
    ExternalInnerCommitmentInput, ExternalInnerCommitmentOperation, ExternalOperationIdentity,
    OpeningBatchKernel, OpeningFoldOutput, OpeningFoldPlan, PolynomialRepresentation,
    PolynomialTypeSelection, PreparedExternalInnerCommitment, RootOpeningSource, RootPolyMeta,
    RootPolyShape, SignedBlockPoly, SignedBlocks, SourceCoefficients,
    SubringCoefficientPackingBatchKernel, SubringCoefficientPackingPartials,
    SubringCoefficientPackingPlan,
};
use akita_cpu_backend::CpuBackend;
use akita_error::AkitaError;
use akita_params::SUPPORTED_COMMITMENT_RING_DIMS;
use akita_types::RingVec;
use jolt_field::Ring;
use qwen3_akita::{E, F, P};
use std::any::Any;
use std::borrow::Cow;
use std::ffi::{c_char, c_int, c_void, CString};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

const RTLD_NOW: c_int = 2;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

type FnInit = unsafe extern "C" fn(*const c_char, *const c_char) -> c_int;
type FnDownloadGroup = unsafe extern "C" fn(c_int, *mut i16, usize) -> c_int;
type FnUploadGroup = unsafe extern "C" fn(c_int, *const i16, usize) -> c_int;
type FnEvalMle = unsafe extern "C" fn(c_int, *const u64, c_int, *mut u64) -> c_int;
type FnProjectEmb = unsafe extern "C" fn(*const u64, *mut u64) -> c_int;
type FnPack =
    unsafe extern "C" fn(c_int, c_int, c_int, c_int, *const u64, c_int, *mut u64) -> c_int;
type FnFoldCsr = unsafe extern "C" fn(
    c_int,
    c_int,
    c_int,
    c_int,
    *const u32,
    *const u32,
    *const i8,
    c_int,
    *mut i32,
) -> c_int;
type FnInferExtract = unsafe extern "C" fn(
    *const u32,
    c_int,
    c_int,
    c_int,
    *mut u32,
    *mut u16,
    *mut i8,
    c_int,
    *mut c_int,
    *mut u32,
    *mut u16,
    *mut i8,
    c_int,
    *mut c_int,
    *mut u16,
    *mut u32,
    *mut i64,
    *mut u32,
    *mut i64,
    c_int,
    *mut c_int,
    *mut u8,
    c_int,
    *mut c_int,
    *mut f64,
) -> c_int;

type FnIopPrepare = unsafe extern "C" fn(
    *const u32,
    c_int,
    c_int,
    c_int,
    *mut u8,
    c_int,
    *mut c_int,
    *mut f64,
) -> c_int;
type FnIopPhase1 = unsafe extern "C" fn(*const u8, *const u64, *mut u32, *mut f64) -> c_int;
type FnIopPhase2 =
    unsafe extern "C" fn(*const u8, *mut u64, *mut u64, *mut u32, *mut u8, *mut f64) -> c_int;
type FnCommitInner =
    unsafe extern "C" fn(c_int, c_int, c_int, c_int, c_int, c_int, *const u64, *mut u64) -> c_int;
type FnAdvBoolInit = unsafe extern "C" fn(*const u64) -> c_int;
type FnAdvOpenInit = unsafe extern "C" fn(
    c_int,
    *const u64,
    *const u64,
    c_int,
    *const u32,
    *const u32,
    *const u32,
    *const u32,
    c_int,
    *const u32,
    *const u64,
    c_int,
    *const u64,
) -> c_int;
type FnScRoundDeg3 = unsafe extern "C" fn(c_int, *mut u64) -> c_int;
type FnScRoundDeg2 = unsafe extern "C" fn(c_int, *mut u64) -> c_int;
type FnScFold = unsafe extern "C" fn(c_int, *const u64) -> c_int;
type FnScDownloadTail = unsafe extern "C" fn(c_int, *mut u64, *mut u64) -> c_int;

/// Live GPU-accelerated Whiteout runtime backed by `libqwen3_zk_gpu.so`.
pub struct GpuZkRuntime {
    _handle: *mut c_void,
    fn_download_group: FnDownloadGroup,
    fn_upload_group: FnUploadGroup,
    fn_eval_mle: FnEvalMle,
    fn_project_emb: FnProjectEmb,
    fn_pack: FnPack,
    fn_fold_csr: FnFoldCsr,
    fn_infer_extract: FnInferExtract,
    fn_iop_prepare: Option<FnIopPrepare>,
    fn_iop_phase1: Option<FnIopPhase1>,
    fn_iop_phase2: Option<FnIopPhase2>,
    fn_commit_inner: Option<FnCommitInner>,
    fn_adv_bool_init: Option<FnAdvBoolInit>,
    fn_adv_open_init: Option<FnAdvOpenInit>,
    fn_sc_round_deg3: Option<FnScRoundDeg3>,
    fn_sc_round_deg2: Option<FnScRoundDeg2>,
    fn_sc_fold: Option<FnScFold>,
    fn_sc_download_tail: Option<FnScDownloadTail>,
    pub audit: bool,
    pub pack_ns: AtomicU64,
    pub fold_ns: AtomicU64,
    pub eval_mle_ns: AtomicU64,
    pub commit_inner_ns: AtomicU64,
    pub stream2_gpu_ns: AtomicU64,
    pub pack_calls: AtomicU64,
    pub fold_calls: AtomicU64,
    pub commit_inner_calls: AtomicU64,
}

unsafe impl Send for GpuZkRuntime {}
unsafe impl Sync for GpuZkRuntime {}

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).map_err(|e| e.to_string())?;
    let ptr = dlsym(handle, cname.as_ptr());
    if ptr.is_null() {
        let err = dlerror();
        let msg = if err.is_null() {
            format!("missing symbol {name}")
        } else {
            std::ffi::CStr::from_ptr(err).to_string_lossy().into_owned()
        };
        return Err(msg);
    }
    Ok(std::mem::transmute_copy(&ptr))
}

/// Extracted in-memory witnesses from one GPU 36-layer forward pass.
pub struct GpuTraceExtract {
    pub edits: Vec<PrivateEditEntry>,
    pub jumps: Vec<PrivateJumpEntry>,
    pub shortlists: Vec<PrivateShortlistEntry>,
    pub cnt_bits: Vec<u8>,
    pub matches: usize,
    pub forward_ms: f64,
}

impl GpuZkRuntime {
    /// Load `libqwen3_zk_gpu.so` and initialize GPU-resident 4B model weights & registration.
    pub fn load(so_path: &Path, weights_path: &Path, reg_path: &Path) -> Result<Arc<Self>, String> {
        let c_so = CString::new(so_path.to_string_lossy().as_ref()).map_err(|e| e.to_string())?;
        let handle = unsafe { dlopen(c_so.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            let err = unsafe { dlerror() };
            let msg = if err.is_null() {
                format!("dlopen failed for {}", so_path.display())
            } else {
                unsafe { std::ffi::CStr::from_ptr(err).to_string_lossy().into_owned() }
            };
            return Err(msg);
        }
        let fn_init: FnInit = unsafe { load_sym(handle, "q4_zk_gpu_init")? };
        let fn_download_group: FnDownloadGroup =
            unsafe { load_sym(handle, "q4_zk_gpu_download_group")? };
        let fn_upload_group: FnUploadGroup = unsafe { load_sym(handle, "q4_zk_gpu_upload_group")? };
        let fn_eval_mle: FnEvalMle = unsafe { load_sym(handle, "q4_zk_gpu_eval_mle")? };
        let fn_project_emb: FnProjectEmb = unsafe { load_sym(handle, "q4_zk_gpu_project_emb")? };
        let fn_pack: FnPack = unsafe { load_sym(handle, "q4_zk_gpu_pack")? };
        let fn_fold_csr: FnFoldCsr = unsafe { load_sym(handle, "q4_zk_gpu_fold_csr")? };
        let fn_infer_extract: FnInferExtract =
            unsafe { load_sym(handle, "q4_zk_gpu_infer_extract")? };
        let fn_iop_prepare: Option<FnIopPrepare> =
            unsafe { load_sym(handle, "q4_zk_gpu_iop_prepare").ok() };
        let fn_iop_phase1: Option<FnIopPhase1> =
            unsafe { load_sym(handle, "q4_zk_gpu_iop_phase1").ok() };
        let fn_iop_phase2: Option<FnIopPhase2> =
            unsafe { load_sym(handle, "q4_zk_gpu_iop_phase2").ok() };
        let fn_commit_inner: Option<FnCommitInner> =
            unsafe { load_sym(handle, "q4_zk_gpu_commit_inner").ok() };
        let fn_adv_bool_init: Option<FnAdvBoolInit> =
            unsafe { load_sym(handle, "q4_zk_gpu_adv_bool_init").ok() };
        let fn_adv_open_init: Option<FnAdvOpenInit> =
            unsafe { load_sym(handle, "q4_zk_gpu_adv_open_init").ok() };
        let fn_sc_round_deg3: Option<FnScRoundDeg3> =
            unsafe { load_sym(handle, "q4_zk_gpu_sc_round_deg3").ok() };
        let fn_sc_round_deg2: Option<FnScRoundDeg2> =
            unsafe { load_sym(handle, "q4_zk_gpu_sc_round_deg2").ok() };
        let fn_sc_fold: Option<FnScFold> = unsafe { load_sym(handle, "q4_zk_gpu_sc_fold").ok() };
        let fn_sc_download_tail: Option<FnScDownloadTail> =
            unsafe { load_sym(handle, "q4_zk_gpu_sc_download_tail").ok() };

        let c_w =
            CString::new(weights_path.to_string_lossy().as_ref()).map_err(|e| e.to_string())?;
        let c_r = CString::new(reg_path.to_string_lossy().as_ref()).map_err(|e| e.to_string())?;
        let rc = unsafe { fn_init(c_w.as_ptr(), c_r.as_ptr()) };
        if rc != 0 {
            return Err(format!("q4_zk_gpu_init failed with rc={rc}"));
        }
        let audit = std::env::var("Q4_ZK_GPU_AUDIT")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        Ok(Arc::new(Self {
            _handle: handle,
            fn_download_group,
            fn_upload_group,
            fn_eval_mle,
            fn_project_emb,
            fn_pack,
            fn_fold_csr,
            fn_infer_extract,
            fn_iop_prepare,
            fn_iop_phase1,
            fn_iop_phase2,
            fn_commit_inner,
            fn_adv_bool_init,
            fn_adv_open_init,
            fn_sc_round_deg3,
            fn_sc_round_deg2,
            fn_sc_fold,
            fn_sc_download_tail,
            audit,
            pack_ns: AtomicU64::new(0),
            fold_ns: AtomicU64::new(0),
            eval_mle_ns: AtomicU64::new(0),
            commit_inner_ns: AtomicU64::new(0),
            stream2_gpu_ns: AtomicU64::new(0),
            pack_calls: AtomicU64::new(0),
            fold_calls: AtomicU64::new(0),
            commit_inner_calls: AtomicU64::new(0),
        }))
    }

    pub fn reset_counters(&self) {
        self.pack_ns.store(0, Ordering::Relaxed);
        self.fold_ns.store(0, Ordering::Relaxed);
        self.eval_mle_ns.store(0, Ordering::Relaxed);
        self.commit_inner_ns.store(0, Ordering::Relaxed);
        self.stream2_gpu_ns.store(0, Ordering::Relaxed);
        self.pack_calls.store(0, Ordering::Relaxed);
        self.fold_calls.store(0, Ordering::Relaxed);
        self.commit_inner_calls.store(0, Ordering::Relaxed);
    }

    pub fn has_commit_inner(&self) -> bool {
        self.fn_commit_inner.is_some()
    }

    pub fn has_stream2_gpu(&self) -> bool {
        self.fn_adv_bool_init.is_some()
            && self.fn_adv_open_init.is_some()
            && self.fn_sc_round_deg3.is_some()
            && self.fn_sc_round_deg2.is_some()
            && self.fn_sc_fold.is_some()
            && self.fn_sc_download_tail.is_some()
    }

    /// Run 36-layer integer inference + CNT bit-plane histogram in GPU VRAM and extract
    /// private zero-leak witness arrays directly into host RAM (zero disk I/O).
    pub fn infer_and_extract(
        &self,
        req_words: &[u32],
        live: usize,
        resp: usize,
        keep: usize,
        bool_bits: usize,
    ) -> Result<GpuTraceExtract, String> {
        let max_edits = 1usize << 15;
        let max_jumps = 1usize << 12;
        let max_sl = resp * 20;
        let mut edit_u = vec![0u32; max_edits];
        let mut edit_j = vec![0u16; max_edits];
        let mut edit_sgn = vec![0i8; max_edits];
        let mut out_edits: c_int = 0;

        let mut jump_u = vec![0u32; max_jumps];
        let mut jump_j = vec![0u16; max_jumps];
        let mut jump_v = vec![0i8; max_jumps];
        let mut out_jumps: c_int = 0;

        let mut sl_pos = vec![0u16; max_sl.max(1)];
        let mut sl_wid = vec![0u32; max_sl.max(1)];
        let mut sl_wraw = vec![0i64; max_sl.max(1)];
        let mut sl_cid = vec![0u32; max_sl.max(1)];
        let mut sl_craw = vec![0i64; max_sl.max(1)];
        let mut out_sl: c_int = 0;

        let mut cnt_bits = vec![0u8; 1usize << bool_bits];
        let mut matches: c_int = 0;
        let mut forward_ms: f64 = 0.0;

        let rc = unsafe {
            (self.fn_infer_extract)(
                req_words.as_ptr(),
                live as c_int,
                resp as c_int,
                keep as c_int,
                edit_u.as_mut_ptr(),
                edit_j.as_mut_ptr(),
                edit_sgn.as_mut_ptr(),
                max_edits as c_int,
                &mut out_edits,
                jump_u.as_mut_ptr(),
                jump_j.as_mut_ptr(),
                jump_v.as_mut_ptr(),
                max_jumps as c_int,
                &mut out_jumps,
                sl_pos.as_mut_ptr(),
                sl_wid.as_mut_ptr(),
                sl_wraw.as_mut_ptr(),
                sl_cid.as_mut_ptr(),
                sl_craw.as_mut_ptr(),
                max_sl as c_int,
                &mut out_sl,
                cnt_bits.as_mut_ptr(),
                cnt_bits.len() as c_int,
                &mut matches,
                &mut forward_ms,
            )
        };
        if rc != 0 {
            return Err(format!("q4_zk_gpu_infer_extract failed with rc={rc}"));
        }
        let ne = out_edits as usize;
        let nj = out_jumps as usize;
        let ns = out_sl as usize;
        let edits = (0..ne)
            .map(|i| PrivateEditEntry {
                u: edit_u[i],
                j: edit_j[i],
                sign: edit_sgn[i],
            })
            .collect();
        let jumps = (0..nj)
            .map(|i| PrivateJumpEntry {
                u: jump_u[i],
                j: jump_j[i],
                v: jump_v[i],
            })
            .collect();
        let shortlists = (0..ns)
            .map(|i| PrivateShortlistEntry {
                pos: sl_pos[i],
                win_id: sl_wid[i],
                win_raw: sl_wraw[i],
                cand_id: sl_cid[i],
                cand_raw: sl_craw[i],
            })
            .collect();
        Ok(GpuTraceExtract {
            edits,
            jumps,
            shortlists,
            cnt_bits,
            matches: matches as usize,
            forward_ms,
        })
    }

    /// Phase 0 of the full 36-layer masked Whiteout IOP: runs integer 36-layer inference on GPU,
    /// populates `trace_src` (`2^30` signed `i16`s), and returns the prover-local `Q4Head38`
    /// `Advice` bytes plus `forward_ms`.
    pub fn iop_prepare(
        &self,
        req_words: &[u32],
        live: usize,
        resp: usize,
        keep: usize,
    ) -> Result<(Vec<u8>, f64), String> {
        let f = self
            .fn_iop_prepare
            .ok_or("libqwen3_zk_gpu.so missing q4_zk_gpu_iop_prepare")?;
        let max_len = 8 << 20;
        let mut head = vec![0u8; max_len];
        let mut out_len: c_int = 0;
        let mut forward_ms: f64 = 0.0;
        let rc = unsafe {
            f(
                req_words.as_ptr(),
                live as c_int,
                resp as c_int,
                keep as c_int,
                head.as_mut_ptr(),
                max_len as c_int,
                &mut out_len,
                &mut forward_ms,
            )
        };
        if rc != 0 {
            return Err(format!("q4_zk_gpu_iop_prepare failed with rc={rc}"));
        }
        head.truncate(out_len as usize);
        Ok((head, forward_ms))
    }

    /// Phase 1 of the full 36-layer masked Whiteout IOP: runs masked `ranges` -> `directions` ->
    /// `exact` -> `lookup::other` -> `pack_hist`, populating `late_src` (`2^26` signed `i16`s)
    /// and returning `(nonce24, phase1_ms)`.
    pub fn iop_phase1(&self, zk_init_seed: &[u8; 32], zk_pads: &[E]) -> Result<(u32, f64), String> {
        let f = self
            .fn_iop_phase1
            .ok_or("libqwen3_zk_gpu.so missing q4_zk_gpu_iop_phase1")?;
        if zk_pads.len() != crate::zk::shake_transcript::FULL_36L_MASKED_FIELDS {
            return Err(format!(
                "iop_phase1 expected 7716 pads, got {}",
                zk_pads.len()
            ));
        }
        let mut pads_u64 = Vec::with_capacity(zk_pads.len() * 2);
        for p in zk_pads {
            pads_u64.push(p.coeffs[0].to_canonical_u64());
            pads_u64.push(p.coeffs[1].to_canonical_u64());
        }
        let mut nonce24: u32 = 0;
        let mut phase1_ms: f64 = 0.0;
        let rc = unsafe {
            f(
                zk_init_seed.as_ptr(),
                pads_u64.as_ptr(),
                &mut nonce24,
                &mut phase1_ms,
            )
        };
        if rc != 0 {
            return Err(format!("q4_zk_gpu_iop_phase1 failed with rc={rc}"));
        }
        Ok((nonce24, phase1_ms))
    }

    /// Phase 2 of the full 36-layer masked Whiteout IOP: absorbs `cm_late` (256 B), completes
    /// masked `lookup` (`price<22>`, `dictionary_end`, 5 `fraction`s), `moments`, `matrix`,
    /// `trace_end`, and `draw(10)`. Returns `(clear_fields, masked_fields, nonce22, chain_end, phase2_ms)`.
    #[allow(clippy::type_complexity)]
    pub fn iop_phase2(
        &self,
        cm_late: &[u8],
    ) -> Result<(Vec<E>, Vec<E>, u32, [u8; 32], f64), String> {
        let f = self
            .fn_iop_phase2
            .ok_or("libqwen3_zk_gpu.so missing q4_zk_gpu_iop_phase2")?;
        if cm_late.len() != 256 {
            return Err(format!(
                "iop_phase2 expected 256-byte cm_late, got {}",
                cm_late.len()
            ));
        }
        let n = crate::zk::shake_transcript::FULL_36L_MASKED_FIELDS;
        let mut clear_u64 = vec![0u64; n * 2];
        let mut masked_u64 = vec![0u64; n * 2];
        let mut nonce22: u32 = 0;
        let mut chain_end = [0u8; 32];
        let mut phase2_ms: f64 = 0.0;
        let rc = unsafe {
            f(
                cm_late.as_ptr(),
                clear_u64.as_mut_ptr(),
                masked_u64.as_mut_ptr(),
                &mut nonce22,
                chain_end.as_mut_ptr(),
                &mut phase2_ms,
            )
        };
        if rc != 0 {
            return Err(format!("q4_zk_gpu_iop_phase2 failed with rc={rc}"));
        }
        let mut clear = Vec::with_capacity(n);
        let mut masked = Vec::with_capacity(n);
        for (&c, &m) in clear_u64
            .as_chunks::<2>()
            .0
            .iter()
            .zip(masked_u64.as_chunks::<2>().0)
        {
            if c[0] >= P || c[1] >= P || m[0] >= P || m[1] >= P {
                return Err("noncanonical E returned from q4_zk_gpu_iop_phase2".into());
            }
            clear.push(E::new(F::from_u64(c[0]), F::from_u64(c[1])));
            masked.push(E::new(F::from_u64(m[0]), F::from_u64(m[1])));
        }
        Ok((clear, masked, nonce22, chain_end, phase2_ms))
    }

    pub fn download_group(&self, group_idx: usize, len: usize) -> Result<Arc<Vec<i16>>, String> {
        let mut buf: Vec<i16> = Vec::with_capacity(len);
        // SAFETY: `q4_zk_gpu_download_group` overwrites all `len * size_of::<i16>()` bytes via
        // synchronous `cudaMemcpy(..., cudaMemcpyDeviceToHost)` when returning `rc == 0`.
        // Avoiding `vec![0i16; len]` eliminates a ~200 ms single-threaded 2 GiB zero-fill.
        let rc = unsafe { (self.fn_download_group)(group_idx as c_int, buf.as_mut_ptr(), len) };
        if rc != 0 {
            return Err(format!(
                "q4_zk_gpu_download_group({group_idx}) failed with rc={rc}"
            ));
        }
        unsafe { buf.set_len(len) };
        Ok(Arc::new(buf))
    }

    pub fn upload_group(&self, group_idx: usize, data: &[i16]) -> Result<(), String> {
        let rc = unsafe { (self.fn_upload_group)(group_idx as c_int, data.as_ptr(), data.len()) };
        if rc != 0 {
            return Err(format!(
                "q4_zk_gpu_upload_group({group_idx}) failed with rc={rc}"
            ));
        }
        Ok(())
    }

    /// Evaluate multilinear extension of GPU-resident group `group_idx` (`0=late`, `1=trace`, `2=model`).
    pub fn eval_mle(&self, group_idx: usize, point: &[E]) -> Result<E, String> {
        let t0 = Instant::now();
        let mut pt_u64 = Vec::with_capacity(point.len() * 2);
        for x in point {
            pt_u64.push(x.coeffs[0].to_canonical_u64());
            pt_u64.push(x.coeffs[1].to_canonical_u64());
        }
        let mut out_u64 = [0u64; 2];
        let rc = unsafe {
            (self.fn_eval_mle)(
                group_idx as c_int,
                pt_u64.as_ptr(),
                point.len() as c_int,
                out_u64.as_mut_ptr(),
            )
        };
        self.eval_mle_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if rc != 0 {
            return Err(format!(
                "q4_zk_gpu_eval_mle({group_idx}) failed with rc={rc}"
            ));
        }
        if out_u64[0] >= P || out_u64[1] >= P {
            return Err("noncanonical E returned from q4_zk_gpu_eval_mle".into());
        }
        Ok(E::new(F::from_u64(out_u64[0]), F::from_u64(out_u64[1])))
    }

    /// Project real GPU-resident 4B embedding matrix `W_emb` against `proj_vec` (length `H = 2560`).
    pub fn project_emb(&self, proj_vec: &[E]) -> Result<Vec<E>, String> {
        if proj_vec.len() != H {
            return Err(format!(
                "project_emb expected len {H}, got {}",
                proj_vec.len()
            ));
        }
        let mut pv_u64 = Vec::with_capacity(H * 2);
        for x in proj_vec {
            pv_u64.push(x.coeffs[0].to_canonical_u64());
            pv_u64.push(x.coeffs[1].to_canonical_u64());
        }
        let mut out_u64 = vec![0u64; (1usize << 18) * 2];
        let rc = unsafe { (self.fn_project_emb)(pv_u64.as_ptr(), out_u64.as_mut_ptr()) };
        if rc != 0 {
            return Err(format!("q4_zk_gpu_project_emb failed with rc={rc}"));
        }
        let mut out = Vec::with_capacity(1 << 18);
        for &c in out_u64.as_chunks::<2>().0 {
            out.push(E::new(F::from_u64(c[0]), F::from_u64(c[1])));
        }
        Ok(out)
    }

    pub fn pack(
        &self,
        group_idx: usize,
        d: usize,
        pos: usize,
        blocks_count: usize,
        weights: &[E],
    ) -> Result<Vec<E>, AkitaError> {
        let t0 = Instant::now();
        let stride_v = weights.len() / pos;
        let width = d / stride_v;
        let mut w_u64 = Vec::with_capacity(weights.len() * 2);
        for x in weights {
            w_u64.push(x.coeffs[0].to_canonical_u64());
            w_u64.push(x.coeffs[1].to_canonical_u64());
        }
        let out_elems = blocks_count * width;
        let mut out_u64 = vec![0u64; out_elems * 2];
        let rc = unsafe {
            (self.fn_pack)(
                group_idx as c_int,
                d as c_int,
                pos as c_int,
                blocks_count as c_int,
                w_u64.as_ptr(),
                weights.len() as c_int,
                out_u64.as_mut_ptr(),
            )
        };
        self.pack_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.pack_calls.fetch_add(1, Ordering::Relaxed);
        if rc != 0 {
            return Err(AkitaError::Internal(format!(
                "q4_zk_gpu_pack(group={group_idx}) failed with rc={rc}"
            )));
        }
        let mut out = Vec::with_capacity(out_elems);
        for &c in out_u64.as_chunks::<2>().0 {
            out.push(E::new(F::from_u64(c[0]), F::from_u64(c[1])));
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fold_csr(
        &self,
        group_idx: usize,
        d: usize,
        pos: usize,
        blocks_count: usize,
        row_starts: &[u32],
        positions: &[u32],
        coeffs: &[i8],
    ) -> Result<Vec<i32>, AkitaError> {
        let t0 = Instant::now();
        let mut out = vec![0i32; pos * d];
        let rc = unsafe {
            (self.fn_fold_csr)(
                group_idx as c_int,
                d as c_int,
                pos as c_int,
                blocks_count as c_int,
                row_starts.as_ptr(),
                positions.as_ptr(),
                coeffs.as_ptr(),
                positions.len() as c_int,
                out.as_mut_ptr(),
            )
        };
        self.fold_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.fold_calls.fetch_add(1, Ordering::Relaxed);
        if rc != 0 {
            return Err(AkitaError::Internal(format!(
                "q4_zk_gpu_fold_csr(group={group_idx}) failed with rc={rc}"
            )));
        }
        Ok(out)
    }

    /// GPU-resident 4-prime 30-bit CRT-NTT inner Ajtai commitment directly on VRAM slot
    /// (`0=late`, `1=trace`, `2=model`, `3=adv`). Returns canonical `[block][row][coeff]` `RingVec<F>`.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_inner(
        &self,
        group_idx: usize,
        ring_d: usize,
        n_a: usize,
        pos_per_block: usize,
        row_width: usize,
        live_blocks: usize,
        a_slice: &[F],
    ) -> Result<RingVec<F>, AkitaError> {
        let f = self.fn_commit_inner.ok_or_else(|| {
            AkitaError::Internal("libqwen3_zk_gpu.so missing q4_zk_gpu_commit_inner".into())
        })?;
        let needed_a = n_a
            .checked_mul(row_width)
            .and_then(|v| v.checked_mul(ring_d))
            .ok_or_else(|| AkitaError::InvalidSetup("GPU commit_inner A extent overflow".into()))?;
        if a_slice.len() < needed_a {
            return Err(AkitaError::InvalidSize {
                expected: needed_a,
                actual: a_slice.len(),
            });
        }
        let t0 = Instant::now();
        let a_u64: Vec<u64> = a_slice[..needed_a]
            .iter()
            .map(|x| x.to_canonical_u64())
            .collect();
        let out_elems = live_blocks
            .checked_mul(n_a)
            .and_then(|v| v.checked_mul(ring_d))
            .ok_or_else(|| AkitaError::Internal("GPU commit_inner output overflow".into()))?;
        let mut out_u64 = vec![0u64; out_elems];
        let rc = unsafe {
            f(
                group_idx as c_int,
                ring_d as c_int,
                n_a as c_int,
                pos_per_block as c_int,
                row_width as c_int,
                live_blocks as c_int,
                a_u64.as_ptr(),
                out_u64.as_mut_ptr(),
            )
        };
        self.commit_inner_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.commit_inner_calls.fetch_add(1, Ordering::Relaxed);
        if rc != 0 {
            return Err(AkitaError::Internal(format!(
                "q4_zk_gpu_commit_inner(group={group_idx}) failed with rc={rc}"
            )));
        }
        let mut coeffs = Vec::with_capacity(out_elems);
        for v in out_u64 {
            if v >= P {
                return Err(AkitaError::Internal(
                    "noncanonical F returned from q4_zk_gpu_commit_inner".into(),
                ));
            }
            coeffs.push(F::from_u64(v));
        }
        RingVec::from_coeffs_with_ring_dim(coeffs, ring_d)
    }

    pub fn adv_bool_init(&self, packed_tables: &[E]) -> Result<(), String> {
        let f = self
            .fn_adv_bool_init
            .ok_or("missing q4_zk_gpu_adv_bool_init")?;
        let mut u = Vec::with_capacity(packed_tables.len() * 2);
        for x in packed_tables {
            u.push(x.coeffs[0].to_canonical_u64());
            u.push(x.coeffs[1].to_canonical_u64());
        }
        let rc = unsafe { f(u.as_ptr()) };
        if rc != 0 {
            return Err(format!("q4_zk_gpu_adv_bool_init failed with rc={rc}"));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn adv_open_init(
        &self,
        n_full: usize,
        full_lo: &[E],
        full_shi: &[E],
        grp_off: &[u32],
        grp_len: &[u32],
        grp_beg: &[u32],
        grp_end: &[u32],
        stripe_rw_off: &[u32],
        stripe_scale: &[E],
        rw_pool: &[E],
    ) -> Result<(), String> {
        let f = self
            .fn_adv_open_init
            .ok_or("missing q4_zk_gpu_adv_open_init")?;
        let pack_e = |slice: &[E]| -> Vec<u64> {
            let mut out = Vec::with_capacity(slice.len() * 2);
            for x in slice {
                out.push(x.coeffs[0].to_canonical_u64());
                out.push(x.coeffs[1].to_canonical_u64());
            }
            out
        };
        let flo_u = pack_e(full_lo);
        let fshi_u = pack_e(full_shi);
        let ss_u = pack_e(stripe_scale);
        let rwp_u = pack_e(rw_pool);
        let rc = unsafe {
            f(
                n_full as c_int,
                if flo_u.is_empty() {
                    std::ptr::null()
                } else {
                    flo_u.as_ptr()
                },
                if fshi_u.is_empty() {
                    std::ptr::null()
                } else {
                    fshi_u.as_ptr()
                },
                grp_off.len() as c_int,
                grp_off.as_ptr(),
                grp_len.as_ptr(),
                grp_beg.as_ptr(),
                grp_end.as_ptr(),
                stripe_rw_off.len() as c_int,
                stripe_rw_off.as_ptr(),
                ss_u.as_ptr(),
                rw_pool.len() as c_int,
                rwp_u.as_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("q4_zk_gpu_adv_open_init failed with rc={rc}"));
        }
        Ok(())
    }

    pub fn sc_round_deg3(&self, half: usize) -> Result<[E; 3], String> {
        let f = self
            .fn_sc_round_deg3
            .ok_or("missing q4_zk_gpu_sc_round_deg3")?;
        let mut out_u = [0u64; 6];
        let rc = unsafe { f(half as c_int, out_u.as_mut_ptr()) };
        if rc != 0 {
            return Err(format!("q4_zk_gpu_sc_round_deg3 failed with rc={rc}"));
        }
        let mut out = [E::new(F::from_u64(0), F::from_u64(0)); 3];
        for i in 0..3 {
            if out_u[2 * i] >= P || out_u[2 * i + 1] >= P {
                return Err("noncanonical E from q4_zk_gpu_sc_round_deg3".into());
            }
            out[i] = E::new(F::from_u64(out_u[2 * i]), F::from_u64(out_u[2 * i + 1]));
        }
        Ok(out)
    }

    pub fn sc_round_deg2(&self, half: usize) -> Result<[E; 2], String> {
        let f = self
            .fn_sc_round_deg2
            .ok_or("missing q4_zk_gpu_sc_round_deg2")?;
        let mut out_u = [0u64; 4];
        let rc = unsafe { f(half as c_int, out_u.as_mut_ptr()) };
        if rc != 0 {
            return Err(format!("q4_zk_gpu_sc_round_deg2 failed with rc={rc}"));
        }
        let mut out = [E::new(F::from_u64(0), F::from_u64(0)); 2];
        for i in 0..2 {
            if out_u[2 * i] >= P || out_u[2 * i + 1] >= P {
                return Err("noncanonical E from q4_zk_gpu_sc_round_deg2".into());
            }
            out[i] = E::new(F::from_u64(out_u[2 * i]), F::from_u64(out_u[2 * i + 1]));
        }
        Ok(out)
    }

    pub fn sc_fold(&self, half: usize, r: E) -> Result<(), String> {
        let f = self.fn_sc_fold.ok_or("missing q4_zk_gpu_sc_fold")?;
        let r_u = [
            r.coeffs[0].to_canonical_u64(),
            r.coeffs[1].to_canonical_u64(),
        ];
        let rc = unsafe { f(half as c_int, r_u.as_ptr()) };
        if rc != 0 {
            return Err(format!("q4_zk_gpu_sc_fold failed with rc={rc}"));
        }
        Ok(())
    }

    pub fn sc_download_tail(&self, cur_len: usize) -> Result<(Vec<E>, Vec<E>), String> {
        let f = self
            .fn_sc_download_tail
            .ok_or("missing q4_zk_gpu_sc_download_tail")?;
        let mut w_u = vec![0u64; cur_len * 2];
        let mut a_u = vec![0u64; cur_len * 2];
        let rc = unsafe { f(cur_len as c_int, w_u.as_mut_ptr(), a_u.as_mut_ptr()) };
        if rc != 0 {
            return Err(format!("q4_zk_gpu_sc_download_tail failed with rc={rc}"));
        }
        let mut w = Vec::with_capacity(cur_len);
        let mut a = Vec::with_capacity(cur_len);
        for (&wc, &ac) in w_u.as_chunks::<2>().0.iter().zip(a_u.as_chunks::<2>().0) {
            if wc[0] >= P || wc[1] >= P || ac[0] >= P || ac[1] >= P {
                return Err("noncanonical E from q4_zk_gpu_sc_download_tail".into());
            }
            w.push(E::new(F::from_u64(wc[0]), F::from_u64(wc[1])));
            a.push(E::new(F::from_u64(ac[0]), F::from_u64(ac[1])));
        }
        Ok((w, a))
    }
}

struct GpuInnerAlgo;

struct GpuInnerPayload {
    group_idx: usize,
    num_vars: usize,
    gpu: Arc<GpuZkRuntime>,
}

struct GpuInnerCommitOp;

static GPU_INNER_COMMIT_OP: GpuInnerCommitOp = GpuInnerCommitOp;

impl ExternalInnerCommitmentOperation<F> for GpuInnerCommitOp {
    fn identity(&self) -> ExternalOperationIdentity {
        ExternalOperationIdentity::of::<GpuInnerPayload, GpuInnerAlgo, CpuPreparedSetup<F>>()
    }

    fn commit_group(
        &self,
        plan: &CommitInnerPlan,
        sources: &[ExternalInnerCommitmentInput<'_>],
        context: &dyn Any,
    ) -> Result<Vec<RingVec<F>>, AkitaError> {
        let prepared = cpu_external_inner_prepared_setup::<F>(context)?;
        let a_slice = prepared.expanded().shared_matrix.as_field_slice();
        let mut out = Vec::with_capacity(sources.len());
        for src in sources {
            let p = src.payload::<GpuInnerPayload>()?;
            let logical_len = 1usize << p.num_vars;
            let ring_count = logical_len.div_ceil(plan.ring_dimension);
            let row_width = ring_count
                .min(plan.num_positions_per_block)
                .checked_mul(plan.num_digits_inner)
                .ok_or_else(|| AkitaError::InvalidSetup("GPU inner row_width overflow".into()))?;
            let ring_vec = p.gpu.commit_inner(
                p.group_idx,
                plan.ring_dimension,
                plan.n_a,
                plan.num_positions_per_block,
                row_width,
                plan.num_live_blocks,
                a_slice,
            )?;
            out.push(ring_vec);
        }
        Ok(out)
    }
}

/// Akita `CommitmentSource` / `RootOpeningSource` backed by GPU-resident signed `i16`
/// storage in [`GpuZkRuntime`] (`0=late`, `1=trace`, `2=model`, `3=adv`), accelerating:
/// 1. Inner Ajtai commitment via [`ExternalInnerCommitmentOperation`] (`q4_zk_gpu_commit_inner`),
/// 2. `SubringCoefficientPackingBatchKernel` (`q4_zk_gpu_pack`), and
/// 3. `OpeningBatchKernel::decompose_fold_batch` (`q4_zk_gpu_fold_csr`).
///
/// When constructed with [`GpuSignedSource::gpu_resident`], no host copy of the polynomial
/// is allocated unless `Q4_ZK_GPU_AUDIT=1` or an unexpected CPU fallback triggers lazy download.
pub struct GpuSignedSource {
    pub group_idx: usize,
    pub num_vars: usize,
    pub len: usize,
    inner: OnceLock<SignedBlockPoly>,
    pub gpu: Arc<GpuZkRuntime>,
    payload: GpuInnerPayload,
}

impl GpuSignedSource {
    /// Wrap an existing host `SignedBlockPoly` alongside its matching GPU slot (used when
    /// host data is already present or when `Q4_ZK_GPU_AUDIT=1` is enabled).
    pub fn new(group_idx: usize, inner: SignedBlockPoly, gpu: Arc<GpuZkRuntime>) -> Self {
        let num_vars = inner.num_vars();
        let len = inner.len();
        let lock = OnceLock::new();
        let _ = lock.set(inner);
        Self {
            group_idx,
            num_vars,
            len,
            inner: lock,
            payload: GpuInnerPayload {
                group_idx,
                num_vars,
                gpu: Arc::clone(&gpu),
            },
            gpu,
        }
    }

    /// Zero-host-copy GPU-resident source backed purely by VRAM slot `group_idx`.
    pub fn gpu_resident(group_idx: usize, num_vars: usize, gpu: Arc<GpuZkRuntime>) -> Self {
        let len = 1usize << num_vars;
        Self {
            group_idx,
            num_vars,
            len,
            inner: OnceLock::new(),
            payload: GpuInnerPayload {
                group_idx,
                num_vars,
                gpu: Arc::clone(&gpu),
            },
            gpu,
        }
    }

    fn ensure_inner(&self) -> Result<&SignedBlockPoly, AkitaError> {
        if let Some(p) = self.inner.get() {
            return Ok(p);
        }
        let host = self
            .gpu
            .download_group(self.group_idx, self.len)
            .map_err(AkitaError::Internal)?;
        let poly = SignedBlockPoly::shared_i16(host, self.num_vars)?;
        Ok(self.inner.get_or_init(|| poly))
    }

    fn supports_external_inner(&self, plan: &CommitInnerPlan) -> bool {
        self.gpu.has_commit_inner()
            && plan.num_digits_inner == 1
            && plan.log_basis_inner == 16
            && plan.ring_dimension.is_power_of_two()
            && (64..=2048).contains(&plan.ring_dimension)
    }
}

pub struct GpuBatch<'a>(&'a [&'a GpuSignedSource]);

impl<'a> GpuBatch<'a> {
    fn blocks(&self) -> Result<Vec<SignedBlocks<'a>>, AkitaError> {
        self.0
            .iter()
            .map(|s| Ok(s.ensure_inner()?.blocks()))
            .collect()
    }
}

impl CommitmentSource<F> for GpuSignedSource {
    fn descriptor(&self) -> Result<CommitSourceDescriptor, AkitaError> {
        let logical_len = 1usize << self.num_vars;
        let minimum = SUPPORTED_COMMITMENT_RING_DIMS[SUPPORTED_COMMITMENT_RING_DIMS.len() - 1];
        CommitSourceDescriptor::new(
            self.num_vars,
            logical_len.max(minimum),
            logical_len,
            CommitSourceClass::Dense,
            "qwen3_zk_gpu_signed16",
        )
    }

    fn committed_centered_reach(&self, m: u128, t: u128) -> Result<(u128, u128), AkitaError> {
        if let Some(inner) = self.inner.get() {
            CommitmentSource::<F>::committed_centered_reach(inner, m, t)
        } else {
            // Exact i16 range [-32768, 32767], strictly inside Q64 centering threshold (~2^63).
            if m == 0 || 32768u128 > t {
                return Err(AkitaError::InvalidInput(
                    "GPU signed i16 reach exceeds field centering threshold".into(),
                ));
            }
            Ok((32768u128, 32767u128))
        }
    }

    fn available_polynomial_types(
        &self,
        p: &CommitInnerPlan,
    ) -> Result<AvailablePolynomialTypes, AkitaError> {
        if self.supports_external_inner(p) {
            Ok(AvailablePolynomialTypes::external_only())
        } else {
            Ok(AvailablePolynomialTypes::signed_blocks())
        }
    }

    fn represent_as(
        &self,
        s: PolynomialTypeSelection,
        p: &CommitInnerPlan,
    ) -> Result<PolynomialRepresentation<'_, F>, AkitaError> {
        self.ensure_inner()?.represent_as(s, p)
    }

    fn external_inner_commitment_capability(
        &self,
        backend: BackendKindId,
        plan: &CommitInnerPlan,
    ) -> Result<Option<ExternalInnerCommitmentCapability>, AkitaError> {
        if !self.supports_external_inner(plan) {
            return Ok(None);
        }
        let cap = cpu_external_inner_commitment_capability::<GpuInnerPayload, GpuInnerAlgo, F>(
            "qwen3_zk_gpu_crt_ntt_i16",
        )?;
        if backend == cap.backend() {
            Ok(Some(cap))
        } else {
            Ok(None)
        }
    }

    fn prepare_external_inner_commitment(
        &self,
        selected: ExternalInnerCommitmentCapability,
        _plan: &CommitInnerPlan,
    ) -> Result<PreparedExternalInnerCommitment<'_, F>, AkitaError> {
        PreparedExternalInnerCommitment::new(selected, &self.payload, &GPU_INNER_COMMIT_OP, None)
    }
}

impl SourceCoefficients<F> for GpuSignedSource {
    fn source_coefficients(&self) -> Result<Cow<'_, [F]>, AkitaError> {
        self.ensure_inner()?.source_coefficients()
    }
}

impl RootPolyMeta<F> for GpuSignedSource {
    fn num_vars(&self) -> usize {
        self.num_vars
    }
}

impl<const D: usize> RootPolyShape<F, D> for GpuSignedSource {
    fn num_ring_elems(&self) -> usize {
        self.len.div_ceil(D)
    }
}

impl<const D: usize> RootOpeningSource<F, D> for GpuSignedSource {
    type OpeningView<'a> = SignedBlocks<'a>;
    type OpeningBatchView<'a> = GpuBatch<'a>;

    fn opening_view(&self) -> Result<SignedBlocks<'_>, AkitaError> {
        Ok(self.ensure_inner()?.blocks())
    }

    fn opening_batch<'a>(ps: &'a [&'a Self]) -> Result<GpuBatch<'a>, AkitaError> {
        assert!(!ps.is_empty());
        Ok(GpuBatch(ps))
    }
}

impl<const D: usize> SubringCoefficientPackingBatchKernel<GpuBatch<'_>, F, E, D>
    for CpuBackend<F, E>
{
    fn coefficient_packing_partials_batch(
        &self,
        setup: Option<&CpuPreparedSetup<F>>,
        src: GpuBatch<'_>,
        plan: SubringCoefficientPackingPlan<'_, E>,
    ) -> Result<Vec<SubringCoefficientPackingPartials<F>>, AkitaError> {
        let stock = || {
            let blocks = src.blocks()?;
            <Self as SubringCoefficientPackingBatchKernel<_, F, E, D>>::coefficient_packing_partials_batch(
                self, setup, blocks, plan,
            )
        };
        if src.0.len() != 1 {
            return stock();
        }
        let s0 = src.0[0];
        let p = plan.tables.point();
        plan.validate::<D>(s0.num_vars)?;
        let b = p.num_live_blocks();
        let pos = p.num_positions_per_block();
        if s0.len != b * pos * D {
            return stock();
        }
        let stride = p.geometry().subring_embedding_stride();
        let width = D / stride;
        let mut weights = Vec::with_capacity(pos * stride);
        for &z in plan.tables.position_weights() {
            weights.extend(plan.tables.packing_weights().iter().map(|&v| z * v));
        }
        let values = s0.gpu.pack(s0.group_idx, D, pos, b, &weights)?;
        let mut coords = Vec::with_capacity(2 * values.len());
        for row in values.chunks_exact(width) {
            for k in 0..2 {
                coords.extend(row.iter().map(|x| x.coeffs[k]));
            }
        }
        let out = vec![SubringCoefficientPackingPartials::new(
            p.geometry(),
            b,
            coords,
        )?];
        if s0.gpu.audit {
            let expected = stock()?;
            if out != expected {
                return Err(AkitaError::Internal(format!(
                    "GPU pack audit MISMATCH on group {} (D={D}, pos={pos}, b={b}, stride={stride})",
                    s0.group_idx
                )));
            }
            eprintln!(
                "gpu_audit_ok pack group={} D={D} pos={pos} b={b} stride={stride}",
                s0.group_idx
            );
        }
        Ok(out)
    }
}

impl<const D: usize> OpeningBatchKernel<GpuBatch<'_>, F, D> for CpuBackend<F, E> {
    fn evaluate_and_fold_batch(
        &self,
        setup: Option<&CpuPreparedSetup<F>>,
        src: GpuBatch<'_>,
        plan: OpeningFoldPlan<'_, F>,
    ) -> Result<Vec<OpeningFoldOutput<F, D>>, AkitaError> {
        let blocks = src.blocks()?;
        <Self as OpeningBatchKernel<_, F, D>>::evaluate_and_fold_batch(self, setup, blocks, plan)
    }

    fn decompose_fold_batch(
        &self,
        setup: Option<&CpuPreparedSetup<F>>,
        src: GpuBatch<'_>,
        plan: DecomposeFoldBatchPlan<'_>,
    ) -> Result<CpuFoldResponses, AkitaError> {
        let stock = || {
            let blocks = src.blocks()?;
            <Self as OpeningBatchKernel<_, F, D>>::decompose_fold_batch(self, setup, blocks, plan)
        };
        if src.0.len() != 1 {
            return stock();
        }
        let s0 = src.0[0];
        let DecomposeFoldBatchPlan::Sparse {
            challenges,
            num_positions_per_block: pos,
            num_digits: 1,
            log_basis: 16,
        } = plan
        else {
            return stock();
        };
        if !D.is_power_of_two() || !s0.len.is_multiple_of(pos * D) {
            return stock();
        }
        let b = plan.validate_uniform_batch(std::iter::once(s0.len / (pos * D)))?;
        let mut row_starts = Vec::with_capacity(b + 1);
        let mut positions = Vec::with_capacity(b * 24);
        let mut coeffs = Vec::with_capacity(b * 24);
        row_starts.push(0u32);
        for c in challenges {
            c.validate::<D>()?;
            for (&j, &sign) in c.positions.iter().zip(&c.coeffs) {
                positions.push(j);
                coeffs.push(sign);
            }
            row_starts.push(positions.len() as u32);
        }
        let folded = s0
            .gpu
            .fold_csr(s0.group_idx, D, pos, b, &row_starts, &positions, &coeffs)?;
        let out = CpuFoldResponses::sparse(DecomposeFoldWitness::from_centered_flat::<D>(folded)?);
        if s0.gpu.audit {
            let expected = stock()?;
            if out != expected {
                return Err(AkitaError::Internal(format!(
                    "GPU fold audit MISMATCH on group {} (D={D}, pos={pos}, b={b}, nnz={})",
                    s0.group_idx,
                    positions.len()
                )));
            }
            eprintln!(
                "gpu_audit_ok fold group={} D={D} pos={pos} b={b} nnz={}",
                s0.group_idx,
                positions.len()
            );
        }
        Ok(out)
    }
}
