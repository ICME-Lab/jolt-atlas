//! Clear eq-factored driver: native timing and fixed symbols for external Linux
//! Callgrind collection.
//!
//! This target uses the ordinary allocator; no counting allocator is compiled
//! into it. For scoped allocation, field-operation, and codec counters, run the
//! separate `sumcheck_driver_counts` bench target.
//!
//! Callgrind: `--collect-atstart=no --toggle-collect=akita_driver_eq_factored_prove`
//! or `--toggle-collect=akita_driver_clear_verify`, with `--instruction-count`.

#[path = "sumcheck_driver/instance.rs"]
mod instance;

use akita_transcript::{new_prover_channel, new_verifier_channel};
use criterion::{BatchSize, Criterion};
use instance::{prove, verify, Instance, Prover, Verifier, SESSION};
use jolt_field::Prime128Offset6A23801F as F;
use std::hint::black_box;

// These functions measure native arithmetic with the ordinary allocator.
#[no_mangle]
#[inline(never)]
fn akita_driver_eq_factored_prove(instance: &mut Instance<F>, channel: &mut Prover) -> (Vec<F>, F) {
    prove(instance, channel)
}

#[no_mangle]
#[inline(never)]
fn akita_driver_clear_verify(instance: &Instance<F>, channel: &mut Verifier<'_>) -> Vec<F> {
    verify(instance, channel)
}

fn native_fixture() -> (Instance<F>, Vec<u8>, Vec<F>) {
    let instance = Instance::new();
    let mut prover = Prover(new_prover_channel(SESSION));
    let (point, output) = prove(&mut instance.clone(), &mut prover);
    assert_eq!(output, instance.expected(&point));
    let proof = prover.0.narg_string().to_vec();
    let mut verifier = Verifier(new_verifier_channel(SESSION, &proof));
    assert_eq!(verify(&instance, &mut verifier), point);
    verifier.0.check_eof().unwrap();
    (instance, proof, point)
}

fn main() {
    if std::env::args().any(|arg| arg == "--counts") {
        eprintln!(
            "run `cargo bench -p akita-cpu-backend --bench sumcheck_driver_counts` for allocation and field-operation counts"
        );
        std::process::exit(2);
    }
    let (instance, proof, point) = native_fixture();
    if std::env::args().any(|arg| arg == "--instruction-count") {
        let mut prover = Prover(new_prover_channel(SESSION));
        let (prover_point, claim) =
            akita_driver_eq_factored_prove(&mut instance.clone(), &mut prover);
        assert_eq!(claim, instance.expected(&prover_point));
        let mut verifier = Verifier(new_verifier_channel(SESSION, &proof));
        assert_eq!(akita_driver_clear_verify(&instance, &mut verifier), point);
        verifier.0.check_eof().unwrap();
        return;
    }
    let mut c = Criterion::default().configure_from_args();
    let mut group = c.benchmark_group("sumcheck_driver");
    group.bench_function("eq_factored_prove/20", |b| {
        b.iter_batched(
            || (instance.clone(), Prover(new_prover_channel(SESSION))),
            |(mut kernel, mut channel)| {
                let output = akita_driver_eq_factored_prove(&mut kernel, &mut channel);
                (kernel, channel, black_box(output))
            },
            BatchSize::SmallInput,
        );
    });
    group.bench_function("clear_verify/20", |b| {
        b.iter_batched(
            || Verifier(new_verifier_channel(SESSION, &proof)),
            |mut channel| {
                let point = akita_driver_clear_verify(&instance, &mut channel);
                (channel, black_box(point))
            },
            BatchSize::SmallInput,
        );
    });
    group.finish();
    c.final_summary();
}
