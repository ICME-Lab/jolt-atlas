//! Experimental CPU bridge for FlashProve's native main tables.
//! All arrays are borrowed for the duration of the call. The caller supplies
//! contiguous little-endian words, a live context and an exclusive output sink.
use akita_config::{policy_of, proof_optimized::fp64, CommitmentConfig, TrustedScheduleCatalog};
use akita_cpu_backend::{AkitaProverSetup, CommitOutput, CpuBackend, DensePoly, GroupContext};
use akita_params::{
    BasisMode, ChunkedWitnessCfg, CommittedGroupBatchProfile, GroupCommitPhaseParams,
    PolynomialGroupLayout, ScheduleLookupKey,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_prover::SelectedProverOpeningData;
use akita_schedules::ValidatedScheduleCatalog;
use akita_serialization::{AkitaDeserialize, AkitaSerialize, Compress};
use akita_types::{CommittedGroup, GroupBatchStatement, OpeningClaims, PolynomialGroupClaims};
use akita_verifier::SetupPolicy;
use jolt_field::Ring;
use sha3::{Digest, Sha3_256};
use std::{ffi::c_void, slice};
type F = fp64::Field;
type E = fp64::ExtensionField;
type C = fp64::Dense;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Sink = extern "C" fn(*mut c_void, *const u8, usize);
struct Pcs {
    key: ScheduleLookupKey,
    scheme: AkitaCommitmentScheme<C>,
    setup: AkitaProverSetup<F>,
    n: usize,
    k: usize,
}
fn make(n: usize, k: usize) -> Result<Pcs> {
    if !(1..=30).contains(&n) || !matches!(k, 1 | 3) {
        return Err("bad table shape".into());
    }
    let chunks = ChunkedWitnessCfg::default_non_chunked();
    let policy = policy_of::<C>(chunks);
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::new(n, k));
    let plan = akita_planner::find_schedule(
        &key,
        C::committed_source_contract()?,
        &[],
        &policy,
        C::ring_challenge_config,
    )?;
    let profile =
        GroupCommitPhaseParams::try_from_params(key.final_group, &plan.schedule.root.params)?;
    let batch = CommittedGroupBatchProfile {
        final_group: profile,
        precommitteds: vec![],
    };
    let catalog = TrustedScheduleCatalog::<C>::new(
        ValidatedScheduleCatalog::try_new(
            C::schedule_family_name(),
            [(batch, plan.schedule)],
            &policy,
            C::ring_challenge_config,
        )?,
        chunks,
    )?;
    let scheme = AkitaCommitmentScheme::new(catalog);
    let setup = scheme.setup_prover(n, k)?;
    Ok(Pcs {
        key,
        scheme,
        setup,
        n,
        k,
    })
}
fn guard<T: Default>(f: impl FnOnce() -> Result<T>) -> T {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(Ok(t)) => t,
        Ok(Err(e)) => {
            eprintln!("Akita: {e}");
            T::default()
        }
        Err(_) => T::default(),
    }
}
#[no_mangle]
extern "C" fn fp_setup(n: usize, k: usize) -> *mut Pcs {
    guard(|| Ok(Box::into_raw(Box::new(make(n, k)?))))
}
#[no_mangle]
unsafe extern "C" fn fp_free(p: *mut Pcs) {
    if !p.is_null() {
        drop(Box::from_raw(p))
    }
}
struct Source {
    backend: CpuBackend<F, E>,
    output: CommitOutput<F, E>,
}
#[no_mangle]
unsafe extern "C" fn fp_release(p: *mut Source) {
    if !p.is_null() {
        drop(Box::from_raw(p))
    }
}
#[no_mangle]
unsafe extern "C" fn fp_hash(data: *const u8, len: usize, dst: *mut u8) {
    let h = Sha3_256::digest(slice::from_raw_parts(data, len));
    std::ptr::copy_nonoverlapping(h.as_ptr(), dst, 32);
}
#[no_mangle]
unsafe extern "C" fn fp_commit(
    p: &Pcs,
    words: *const u64,
    out: *mut c_void,
    sink: Sink,
) -> *mut Source {
    guard(|| {
        let backend = CpuBackend::new(p.setup.expanded.clone())?;
        let data = slice::from_raw_parts(words, p.k << p.n);
        let mut polys = vec![];
        for j in 0..p.k {
            let values = data[j..]
                .iter()
                .step_by(p.k)
                .map(|x| F::from_u64(*x))
                .collect::<Vec<_>>();
            polys.push(DensePoly::from_field_evals(p.n, values)?);
        }
        let src = backend.import_source(polys)?;
        let output = backend.commit(
            p.scheme.schedules(),
            &src,
            GroupContext::scheduler_without_precommitted_groups(),
        )?;
        let mut b = vec![];
        output
            .committed_group
            .serialize_with_mode(&mut b, Compress::Yes)?;
        sink(out, b.as_ptr(), b.len());
        Ok(Box::into_raw(Box::new(Source { backend, output })))
    })
}
unsafe fn ext(ptr: *const u64, n: usize) -> Vec<E> {
    slice::from_raw_parts(ptr, n * 2)
        .chunks_exact(2)
        .map(|v| E::new(F::from_u64(v[0]), F::from_u64(v[1])))
        .collect()
}
#[no_mangle]
unsafe extern "C" fn fp_open(
    p: &Pcs,
    s: &Source,
    z: *const u64,
    v: *const u64,
    h: *const u8,
    out: *mut c_void,
    sink: Sink,
) -> bool {
    guard(|| {
        let claims = OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
            ext(z, p.n),
            ext(v, p.k),
            s.output.committed_group.clone(),
        )?])?;
        let opening = SelectedProverOpeningData::from_committed_claims::<C>(
            claims,
            vec![s.output.private_handle.clone()],
            p.scheme.schedules(),
        )?;
        let proof = p.scheme.batched_prove(
            &p.setup,
            opening,
            &s.backend,
            slice::from_raw_parts(h, 32),
            BasisMode::Lagrange,
        )?;
        sink(out, proof.as_ptr(), proof.len());
        Ok(true)
    })
}
#[no_mangle]
unsafe extern "C" fn fp_verify(
    p: &Pcs,
    c: *const u8,
    len: usize,
    z: *const u64,
    v: *const u64,
    h: *const u8,
    proof: *const u8,
    size: usize,
) -> bool {
    guard(|| {
        let mut bytes = slice::from_raw_parts(c, len);
        let group = CommittedGroup::<F>::deserialize_compressed(&mut bytes, &())?;
        if !bytes.is_empty() {
            return Ok(false);
        }
        let selection = p.scheme.schedules().resolve_key(&p.key)?.selection();
        let claims = OpeningClaims::from_groups(vec![PolynomialGroupClaims::new(
            ext(z, p.n),
            ext(v, p.k),
            &group,
        )?])?;
        let verifier = p.scheme.verifier(p.scheme.setup_verifier(&p.setup)?)?;
        Ok(verifier
            .batched_verify(
                slice::from_raw_parts(proof, size),
                slice::from_raw_parts(h, 32),
                GroupBatchStatement::new(selection, claims)?,
                BasisMode::Lagrange,
                SetupPolicy::Check(None),
            )
            .is_ok())
    })
}
