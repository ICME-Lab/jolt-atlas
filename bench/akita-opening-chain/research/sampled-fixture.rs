// Standalone form of cuda-chain-fixture. The opening point and context come from the bridge.
use akita_config::{
    proof_optimized::fp64, transcript_instance_descriptor, CommitmentConfig, TrustedScheduleCatalog,
};
use akita_params::{
    BasisMode, ChallengeFieldOrder, ChunkedWitnessCfg, GrindingSite, PolynomialGroupLayout,
    ScheduleLookupKey,
};
use akita_pcs::AkitaCommitmentScheme;
use akita_serialization::{AkitaSerialize, Compress};
use akita_types::{
    Commitment, CommittedGroup, GroupBatchStatement, OpeningClaims, PolynomialGroupClaims, RingVec,
};
use akita_verifier::SetupPolicy;
use jolt_field::{Ring, Zero};
use jolt_transcript::{BytesMsg, Shake128};
use spongefish::Encoding;
use std::{
    env,
    error::Error,
    fs,
    io::{BufWriter, Read, Write},
    path::Path,
};
type F = fp64::Field;
type E = fp64::ExtensionField;
type C = fp64::Dense;
type Result<T> = std::result::Result<T, Box<dyn Error>>;
fn word(src: &mut impl Read) -> Result<u64> {
    let mut buf = [0; 8];
    src.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}
fn write_word(dst: &mut impl Write, v: u64) -> Result<()> {
    dst.write_all(&v.to_le_bytes())?;
    Ok(())
}
fn blob(dst: &mut impl Write, b: &[u8]) -> Result<()> {
    write_word(dst, b.len() as u64)?;
    dst.write_all(b)?;
    Ok(())
}
fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    let dir = Path::new(&args[2]);
    let n = args[3].parse::<usize>()?;
    let cat = TrustedScheduleCatalog::<C>::from_artifact_bytes(
        &fs::read(&args[1])?,
        ChunkedWitnessCfg::default_non_chunked(),
    )?;
    let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(n));
    let row = cat.resolve_key(&key)?;
    let p = row.profiles().final_group;
    let layout = row.profiles().opening_layout()?;
    let plan = p.outer_compression_plan()?;
    let d = plan.maps().last().unwrap().ring_dimension();
    let len = plan.terminal_coefficients();
    let handle = |v: Vec<F>| -> Result<_> {
        Ok(CommittedGroup::new(
            p,
            Commitment::new(RingVec::from_coeffs_with_ring_dim(v, d)?),
        )?)
    };
    let scheme = AkitaCommitmentScheme::new(cat.clone());
    let setup = scheme.setup_prover(n, 1)?;
    if args[4] == "export" {
        fs::create_dir_all(dir)?;
        let mut out = BufWriter::new(fs::File::create(dir.join("input"))?);
        let mat = setup.expanded.shared_matrix().as_field_slice();
        write_word(&mut out, 1)?;
        write_word(&mut out, mat.len() as u64)?;
        for v in mat {
            write_word(&mut out, v.to_canonical_u64())?
        }
        let (cuda, desc) = transcript_instance_descriptor::<F, C>(
            setup.expanded.descriptor(),
            &layout,
            row.selection(),
            row.schedule(),
            BasisMode::Lagrange,
            None,
        )?;
        let canonical = akita_params::derive_transcript_grinding_plan_from_public_shape(
            row.schedule(),
            &layout,
            ChallengeFieldOrder::from_field(64, 2, C::sis_modulus_profile().modulus())?,
            2,
            None,
        )?;
        for (label, plan) in [("standard", canonical), ("tested", cuda)] {
            let runs: Vec<_> = plan
                .runs()
                .iter()
                .filter(|x| matches!(x.site(), GrindingSite::SumcheckRound { .. }))
                .flat_map(|x| std::iter::repeat_n(x.grind_bits(), x.multiplicity() as usize))
                .collect();
            if label == "tested" {
                fs::write(dir.join("work"), &runs)?;
            }
            println!(
                "n={n} {label} sumcheck_grinding_runs={} nonzero={} max_bits={}",
                runs.len(),
                runs.iter().filter(|a| **a != 0).count(),
                runs.iter().max().unwrap_or(&0)
            );
        }
        let id =
            spongefish::derive_session_id::<Shake128>(&akita_transcript::STANDALONE_SESSION_TAG);
        let mut pre = id.as_bytes().to_vec();
        pre.extend_from_slice(BytesMsg(&[0xabu8; 32]).encode().as_ref());
        pre.extend_from_slice(&akita_transcript::PROTOCOL_TAG);
        pre.extend_from_slice(BytesMsg(desc.as_slice()).encode().as_ref());
        assert_eq!(pre.windows(32).filter(|w| *w == [0xabu8; 32]).count(), 1);
        blob(&mut out, &pre)?;
        blob(&mut out, &[])?;
        write_word(&mut out, 1)?;
        write_word(&mut out, 0)?;
        let mut prefix = akita_transcript::COMMITMENT_DIGEST_TAG.to_vec();
        handle(vec![F::zero(); len])?.serialize_with_mode(&mut prefix, Compress::No)?;
        prefix.truncate(prefix.len() - 8 * len);
        blob(&mut out, &prefix)?;
        out.write_all(&vec![0; 16 * (n + 1)])?;
        out.flush()?;
        println!("n={n} setup_fields={} payload_bytes={}", mat.len(), 8 * len);
        return Ok(());
    }
    assert_eq!(args[4], "verify");
    let proof = fs::read(dir.join("proof"))?;
    let trusted = Path::new(&args[5]);
    let public = fs::read(trusted.join("trusted"))?;
    assert_eq!(fs::read(dir.join("payload"))?, public);
    assert_eq!(
        fs::read(dir.join("indices"))?,
        fs::read(trusted.join("indices"))?
    );
    if args.get(6).is_some_and(|s| s == "require-parts") {
        assert!(dir.join("parts").is_file());
    }
    let mut payload = &public[..];
    assert_eq!(word(&mut payload)? as usize, len);
    let fields = (0..len)
        .map(|_| word(&mut payload).map(F::from_u64))
        .collect::<Result<Vec<_>>>()?;
    assert!(payload.is_empty());
    if dir.join("parts").exists() {
        let backend = akita_cpu_backend::CpuBackend::<F, F>::new(setup.expanded.clone())?;
        let planes = trusted.join("planar").exists();
        let slots = 1usize << (n - if planes { 21 } else { 22 });
        let slices = if n == 30 { 4 } else { 8 };
        let width = 1024 / slices;
        let count = slots / slices;
        let buf = fs::read(dir.join("parts"))?;
        assert_eq!(fs::read(trusted.join("trusted-outer"))?, &buf[..8192]);
        assert_eq!(buf.len(), 8192 * (count + 3));
        let mut data = &buf[..];
        let mut v = Vec::new();
        for _ in 0..count + 3 {
            let mut row = Vec::new();
            for _ in 0..1024 {
                let x = word(&mut data)?;
                assert!(x < u64::MAX - 58);
                row.push(F::from_u64(x));
            }
            v.push(row);
        }
        assert_eq!(v[0], v[count + 2]);
        let mut joined = v[1].clone();
        let mut omitted = joined.clone();
        for slot in 0..slots {
            let index = slot % count;
            let start = (slot / count) * width;
            for j in start..start + width {
                let delta = v[2 + index][j] - v[1][j];
                joined[j] += delta;
                if slot != 1 {
                    omitted[j] += delta;
                }
            }
        }
        assert_eq!(joined, v[0]);
        let compress = |q: Vec<F>| -> Result<Vec<F>> {
            let vec = RingVec::from_coeffs_with_ring_dim(q, p.outer.matrix.ring_dimension())?;
            Ok(backend
                .compress_root_outer_image(p, vec)?
                .0
                .rows()
                .coeffs()
                .to_vec())
        };
        assert_eq!(compress(joined)?, fields);
        assert_ne!(compress(omitted)?, fields);
        println!("n={n} selected={slots} slice_width={width} raw_sum=matched compressed=matched omitted_slot=rejected");
    }
    let mut s = &fs::read(dir.join("statement"))?[..];
    let mut domain = [0u8; 32];
    s.read_exact(&mut domain)?;
    let pts = (0..=n)
        .map(|_| -> Result<_> {
            Ok(E::new(
                F::from_u64(word(&mut s)?),
                F::from_u64(word(&mut s)?),
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    assert!(s.is_empty());
    let verifier = scheme.verifier(scheme.setup_verifier(&setup)?)?;
    let check = |v: E, domain: &[u8], proof: &[u8], fields: Vec<F>| -> Result<bool> {
        let public = handle(fields)?;
        let claim = PolynomialGroupClaims::new(&pts[..n], vec![v], &public)?;
        let st =
            GroupBatchStatement::new(row.selection(), OpeningClaims::from_groups(vec![claim])?)?;
        Ok(verifier
            .batched_verify(
                proof,
                domain,
                st,
                BasisMode::Lagrange,
                SetupPolicy::Check(None),
            )
            .is_ok())
    };
    assert!(check(pts[n], &domain, &proof, fields.clone())?);
    assert!(!check(
        pts[n] + E::new(F::from_u64(1), F::zero()),
        &domain,
        &proof,
        fields.clone()
    )?);
    let mut other = fields.clone();
    other[0] += F::from_u64(1);
    assert!(!check(pts[n], &domain, &proof, other)?);
    let mut damaged = proof.clone();
    damaged[proof.len() / 2] ^= 1;
    assert!(!check(pts[n], &domain, &damaged, fields.clone())?);
    assert!(!check(
        pts[n],
        &domain,
        &proof[..proof.len() - 1],
        fields.clone()
    )?);
    domain[0] ^= 1;
    assert!(!check(pts[n], &domain, &proof, fields.clone())?);
    println!(
        "n={n} verified bytes={} modified_value=rejected modified_context=rejected substituted_group=rejected damaged=rejected truncated=rejected",
        proof.len()
    );
    Ok(())
}
