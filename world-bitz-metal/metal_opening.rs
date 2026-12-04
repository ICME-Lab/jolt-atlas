//! Native World BitZ verifier for the Metal opening diagnostic.
use common::{SecurityLevel, Shape};
use field::F128;
use host::wire_proof;
use std::{
    env,
    ffi::{CStr, CString, c_char, c_int, c_void},
    time::Instant,
};
use tests::{Instance, verifier_transcript};
use transcript::{Encoding, ProverState};

type Field = field::FqDefault;
const FIELD_BYTES: usize = 16;

#[repr(C)]
struct Request {
    log_rows: u32,
    log_columns: u32,
    initial: *const u8,
    packed: *const F128,
    rows: *const [u8; 16],
    generator: *const [u8; 16],
    binding: *const u8,
    ood: *const F128,
    initial_bytes: usize,
    binding_bytes: usize,
    trace: *mut u8,
    basis: *mut F128,
    target: *mut F128,
    trace_capacity: usize,
    trace_bytes: *mut usize,
    metrics: *mut f64,
}

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

type MetalOpen = unsafe extern "C" fn(*const c_char, *const Request) -> c_int;

fn load_metal() -> MetalOpen {
    let path = CString::new(env::var("BITZ_METAL_LIBRARY").unwrap()).unwrap();
    let library = unsafe { dlopen(path.as_ptr(), 2) };
    if library.is_null() {
        let error = unsafe { dlerror() };
        panic!(
            "dlopen: {}",
            unsafe { CStr::from_ptr(error) }.to_string_lossy()
        );
    }
    let symbol = unsafe { dlsym(library, c"world_bitz_metal".as_ptr()) };
    assert!(!symbol.is_null());
    unsafe { std::mem::transmute::<*mut c_void, MetalOpen>(symbol) }
}

struct Record<'a>(&'a [u8]);
impl Encoding<[u8]> for Record<'_> {
    fn encode(&self) -> impl AsRef<[u8]> {
        self.0
    }
}

fn replay(mut trace: &[u8], transcript: &mut ProverState) {
    let mut draw = 0;
    while !trace.is_empty() {
        let kind = trace[0];
        let length = u32::from_le_bytes(trace[1..5].try_into().unwrap()) as usize;
        let bytes;
        (bytes, trace) = trace[5..].split_at(length);
        match kind {
            0 => transcript.public_message(bytes),
            1 => transcript.prover_message(&Record(bytes)),
            2 => {
                let value: F128 = transcript.verifier_message();
                assert_eq!(
                    value.to_bytes().as_slice(),
                    bytes,
                    "GPU transcript draw {draw}"
                );
                draw += 1;
            }
            _ => panic!("unknown internal Metal transcript event {kind}"),
        }
    }
}

fn exercise(open: MetalOpen, shader: &CString, shape: Shape, profile: SecurityLevel) {
    let mut instance = Instance::<Field>::with_security(shape, 52, profile);
    let mut transcript = instance.transcript.take().unwrap();
    let generator = instance.params.generator().to_bytes();
    let rows: Vec<[u8; 16]> = instance
        .claim
        .row_exponents()
        .iter()
        .map(|row| row.to_le_bytes())
        .collect();
    let ood = pcs::metal_ood(&instance.data).map(|(point, value)| [point, &[value]].concat());

    // Spongefish 0.7.4's standard SHAKE128 domain starts with a 168-byte
    // protocol-id block. These are the integration fixture's session/instance.
    let mut initial = vec![0; 168];
    initial[..7].copy_from_slice(transcript::PROTOCOL_LABEL.as_bytes());
    initial.extend_from_slice("bitz-tests".encode().as_ref());
    initial.extend_from_slice("fold-round-trip".encode().as_ref());
    initial.extend_from_slice(b"bitz/pcs/commit/v1");
    initial.extend_from_slice(&instance.com.0);
    initial.extend_from_slice(instance.pcs.encode().as_ref());
    if let Some(values) = &ood {
        initial.extend_from_slice(b"bitz/pcs/ood/v1");
        // Absorption resumes the original SHAKE hasher after the OOD draws.
        initial.extend_from_slice(&values.last().unwrap().to_bytes());
    }

    let binding = [instance.com.0.as_slice(), instance.pcs.encode().as_ref()].concat();
    let opening = [
        instance.com.0.as_slice(),
        instance.params.encode().as_ref(),
        instance.pcs.encode().as_ref(),
        instance.claim.encode().as_ref(),
    ]
    .concat();
    initial.extend_from_slice(&opening);

    let mut trace = vec![
        0;
        shape.columns() * FIELD_BYTES
            + 128 * (shape.log_bits() * (shape.log_rows() + 1) + 256)
    ];
    let mut trace_bytes = 0;
    let mut basis = F128::zeroed_vec(instance.pcs.packed_len());
    let mut target = F128::new(0, 0);
    let mut metrics = [0.0; 10];
    let request = Request {
        log_rows: shape.log_rows() as u32,
        log_columns: shape.log_columns() as u32,
        initial: initial.as_ptr(),
        packed: instance.packed.as_ptr(),
        rows: rows.as_ptr(),
        generator: &generator,
        binding: binding.as_ptr(),
        ood: ood.as_ref().map_or(std::ptr::null(), |v| v.as_ptr()),
        initial_bytes: initial.len(),
        binding_bytes: binding.len(),
        trace: trace.as_mut_ptr(),
        basis: basis.as_mut_ptr(),
        target: &mut target,
        trace_capacity: trace.len(),
        trace_bytes: &mut trace_bytes,
        metrics: metrics.as_mut_ptr(),
    };
    let result = unsafe { open(shader.as_ptr(), &request) };
    if trace_bytes != 0 {
        transcript.public_message(opening.as_slice());
        replay(&trace[..trace_bytes], &mut transcript);
    }
    assert_eq!(result, 0, "GPU reduction failed");

    let flock_time = Instant::now();
    pcs::finish_metal_reduction(
        &instance.pcs,
        &instance.data,
        std::mem::take(&mut instance.packed),
        basis,
        target,
        &mut transcript,
    )
    .unwrap();
    let flock_ms = flock_time.elapsed().as_secs_f64() * 1000.0;
    let encoded = wire_proof::encode(&transcript.finish());
    let proof = wire_proof::decode(&encoded).unwrap();
    instance
        .verify(
            &instance.claim,
            &instance.pcs,
            instance.com,
            verifier_transcript(&proof),
        )
        .expect("World BitZ verifier must accept the Metal proof");
    println!(
        "{} rows × {} columns, World {}: bind {:.3} ms, powers {:.3} ms, column sums {:.3} ms, \\
         column transcript {:.3} ms, GKR tree {:.3} ms, GKR sumcheck {:.3} ms, \\
         post-GKR {:.3} ms, ring switch {:.3} ms; wall {:.3} ms; \\
         Metal buffers {:.1} MiB; CPU Flock {:.3} ms; proof {} bytes; verified",
        shape.rows(),
        shape.columns(),
        profile.bits(),
        metrics[0],
        metrics[1],
        metrics[2],
        metrics[3],
        metrics[4],
        metrics[5],
        metrics[6],
        metrics[7],
        metrics[8],
        metrics[9] / (1024.0 * 1024.0),
        flock_ms,
        encoded.len(),
    );

    let mut altered = proof;
    let first_column = usize::from(ood.is_some()) * FIELD_BYTES;
    altered.narg_string[first_column + FIELD_BYTES - 1] |= 0x80;
    assert!(
        instance
            .verify(
                &instance.claim,
                &instance.pcs,
                instance.com,
                verifier_transcript(&altered)
            )
            .is_err(),
        "World BitZ verifier accepted an out-of-range column fold",
    );
}

#[test]
fn metal_opening_is_accepted_by_world_bitz() {
    let open = load_metal();
    let shader = CString::new(env::var("BITZ_METAL_SHADER").unwrap()).unwrap();
    let sizes = env::var("BITZ_METAL_LOG_BITS").unwrap_or_else(|_| "20".into());
    let requested_profile = env::var("BITZ_METAL_PROFILE").ok();
    assert!(
        requested_profile
            .as_deref()
            .is_none_or(|p| p == "100" || p == "128")
    );
    let log_rows = env::var("BITZ_METAL_LOG_ROWS")
        .ok()
        .map(|value| value.parse::<usize>().unwrap());
    let repeat = env::var("BITZ_METAL_REPEAT").map_or(1, |v| v.parse::<usize>().unwrap());
    assert!(repeat > 0);
    for size in sizes.split(',') {
        let bits = size.parse::<usize>().unwrap();
        let shape = match log_rows {
            Some(rows) => Shape::new(rows, bits.checked_sub(rows).unwrap()).unwrap(),
            None => Shape::for_log_bits(bits).unwrap(),
        };
        for profile in [SecurityLevel::Bits100, SecurityLevel::Bits128] {
            if requested_profile
                .as_ref()
                .is_none_or(|p| p == &profile.bits().to_string())
            {
                for _ in 0..repeat {
                    exercise(open, &shader, shape, profile);
                }
            }
        }
    }
}
