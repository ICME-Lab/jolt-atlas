//! Independent Akita verifier linked into the request verification stage.
use akita_config::{proof_optimized::fp64, TrustedScheduleCatalog};
use akita_params::{BasisMode, ChunkedWitnessCfg, PolynomialGroupLayout, ScheduleLookupKey};
use akita_pcs::{AkitaCommitmentScheme, Ring};
use akita_types::{
    Commitment, CommittedGroup, GroupBatchStatement, OpeningClaims, PolynomialGroupClaims, RingVec,
};
use akita_verifier::SetupPolicy;
use std::{error::Error, panic::catch_unwind, slice};

type F = fp64::Field;
type E = fp64::ExtensionField;

fn verify(
    n: usize,
    public: &[u64],
    context: &[u8],
    statement: &[u64],
    proof: &[u8],
) -> Result<bool, Box<dyn Error>> {
    let cat = TrustedScheduleCatalog::<fp64::Dense>::from_artifact_bytes(
        include_bytes!("fp64_dense.aks"),
        ChunkedWitnessCfg::default_non_chunked(),
    )?;
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(n));
    let row = cat.resolve_key(&key)?;
    let p = row.profiles().final_group;
    let plan = p.outer_compression_plan()?;
    if plan.terminal_coefficients() != public.len()
        || public.iter().chain(statement).any(|&x| x >= u64::MAX - 58)
    {
        return Ok(false);
    }
    let d = plan
        .maps()
        .last()
        .ok_or("missing compression")?
        .ring_dimension();
    let fields = public.iter().map(|&x| F::from_u64(x)).collect();
    let handle = CommittedGroup::new(
        p,
        Commitment::new(RingVec::from_coeffs_with_ring_dim(fields, d)?),
    )?;
    let point = statement
        .chunks_exact(2)
        .map(|a| E::new(F::from_u64(a[0]), F::from_u64(a[1])))
        .collect::<Vec<_>>();
    let claim = PolynomialGroupClaims::new(&point[..n], vec![point[n]], &handle)?;
    let st = GroupBatchStatement::new(row.selection(), OpeningClaims::from_groups(vec![claim])?)?;
    let scheme = AkitaCommitmentScheme::new(cat.clone());
    let setup = scheme.setup_prover(n, 1)?;
    let verifier = scheme.verifier(scheme.setup_verifier(&setup)?)?;
    Ok(verifier
        .batched_verify(
            proof,
            context,
            st,
            BasisMode::Lagrange,
            SetupPolicy::Check(None),
        )
        .is_ok())
}

/// # Safety
/// C++ supplies aligned arrays of 32 u64s, 32 bytes, 2*(n+1) u64s and len bytes.
/// All lengths and the table geometry are checked by the caller before this boundary.
#[no_mangle]
pub unsafe extern "C" fn omega_pcs_verify(
    n: usize,
    public: *const u64,
    context: *const u8,
    statement: *const u64,
    proof: *const u8,
    len: usize,
) -> bool {
    if !matches!(n, 26 | 28 | 29)
        || len == 0
        || len > 262144
        || public.is_null()
        || context.is_null()
        || statement.is_null()
        || proof.is_null()
    {
        return false;
    }
    catch_unwind(|| {
        verify(
            n,
            slice::from_raw_parts(public, 32),
            slice::from_raw_parts(context, 32),
            slice::from_raw_parts(statement, 2 * (n + 1)),
            slice::from_raw_parts(proof, len),
        )
        .unwrap_or(false)
    })
    .unwrap_or(false)
}
