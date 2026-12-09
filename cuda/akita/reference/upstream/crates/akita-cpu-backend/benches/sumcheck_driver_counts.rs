//! Clear eq-factored driver: scoped allocation, field-operation, and codec
//! counters.
//!
//! Built as its own bench target so the global `CountingAllocator` is never
//! compiled into `sumcheck_driver` (native Criterion timing or
//! `--instruction-count`). Allocation bytes count successful allocation
//! requests (including the full requested size of reallocations). Coefficient
//! exports/imports count copies through the canonical field codec, including
//! the public input claim. They exclude implicit Rust `Copy` assignments.

// The exported Jolt operator macros refer to num_traits; Jolt re-exports the
// exact Zero and One traits, avoiding another dependency just for this bench.
extern crate jolt_field as num_traits;

#[path = "sumcheck_driver/counts.rs"]
mod counts;
#[path = "sumcheck_driver/field.rs"]
mod field;
#[path = "sumcheck_driver/instance.rs"]
mod instance;

use akita_transcript::{new_prover_channel, new_verifier_channel};
use field::Counted;
use instance::{prove, verify, Instance, Prover, Verifier, ROUNDS, SESSION, WIDTH};
use jolt_field::Prime128Offset6A23801F as F;

#[global_allocator]
static ALLOCATOR: counts::CountingAllocator = counts::CountingAllocator;

fn work_counts() -> (counts::Counts, counts::Counts) {
    let instance = Instance::<Counted>::new();
    let mut prover = Prover(new_prover_channel(SESSION));
    let mut kernel = instance.clone();
    let ((point, output), mut proving) = counts::measure(|| prove(&mut kernel, &mut prover));
    assert_eq!(output, instance.expected(&point));
    let proof = prover.0.narg_string().to_vec();
    let mut verifier = Verifier(new_verifier_channel(SESSION, &proof));
    let (verified_point, mut verification) = counts::measure(|| verify(&instance, &mut verifier));
    assert_eq!(verified_point, point);
    verifier.0.check_eof().unwrap();
    // Count allocations with the native field separately: instrumentation must
    // not determine which allocations the optimizer can eliminate.
    let native = Instance::<F>::new();
    let mut native_kernel = native.clone();
    let mut native_prover = Prover(new_prover_channel(SESSION));
    let ((native_point, native_output), native_proving) =
        counts::measure(|| prove(&mut native_kernel, &mut native_prover));
    assert_eq!(native_output, native.expected(&native_point));
    let native_proof = native_prover.0.narg_string().to_vec();
    let mut native_verifier = Verifier(new_verifier_channel(SESSION, &native_proof));
    let (native_verified, native_verification) =
        counts::measure(|| verify(&native, &mut native_verifier));
    assert_eq!(native_verified, native_point);
    native_verifier.0.check_eof().unwrap();
    proving.allocations = native_proving.allocations;
    proving.allocated_bytes = native_proving.allocated_bytes;
    verification.allocations = native_verification.allocations;
    verification.allocated_bytes = native_verification.allocated_bytes;
    assert_eq!(proof, native_proof);
    assert_eq!(point.iter().map(|x| x.0).collect::<Vec<_>>(), native_point);
    assert!(proving.allocations > 0 && verification.allocations > 0);
    assert!(proving.mul > 0 && verification.mul > 0);
    // Each of 60 wire coefficients is exported once. The public claim adds one.
    assert_eq!(proving.coefficient_exports, (ROUNDS * WIDTH + 1) as u64);
    assert_eq!(verification.coefficient_imports, (ROUNDS * WIDTH) as u64);
    (proving, verification)
}

fn main() {
    if std::env::args().any(|arg| arg == "--instruction-count") {
        eprintln!(
            "run `cargo bench -p akita-cpu-backend --bench sumcheck_driver -- --instruction-count` for uninstrumented instruction counts"
        );
        std::process::exit(2);
    }
    let (proving, verification) = work_counts();
    let repeated = work_counts();
    assert_eq!(
        (&proving, &verification),
        (&repeated.0, &repeated.1),
        "work counts must repeat exactly"
    );
    println!("eq_factored_prove: {proving}");
    println!("clear_verify: {verification}");
}
