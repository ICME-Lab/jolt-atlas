// I0203. Ordinary Akita/Jolt reader of GPU work steps on public inputs.
use akita_config::proof_optimized::fp64::ExtensionField as E;
use akita_transcript::{
    ext_challenge, ext_challenges, new_prover_channel, new_verifier_channel, public_bytes,
    ProofChannel, ProtocolSiteId, STANDALONE_SESSION_TAG,
};
use jolt_transcript::{BytesMsg, ProverTranscript, Shake128, VerifierTranscript};
use spongefish::Encoding;
use std::fs;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const LABEL: &[u8] = b"atlas/q10/nonce-and-challenges/v1";

fn site(j: u32) -> ProtocolSiteId {
    ProtocolSiteId {
        stage: 18000,
        round: j,
        ..Default::default()
    }
}

fn fields(ch: &mut impl ProofChannel, n: usize) -> Result<Vec<u8>> {
    let mut xs: Vec<E> = if n == 2 {
        vec![ext_challenge(ch, site(1))?, ext_challenge(ch, site(2))?]
    } else {
        ext_challenges(ch, site(1), n)?
    };
    public_bytes(
        ch,
        site(3),
        &[71u64.to_le_bytes(), 72u64.to_le_bytes()].concat(),
    )?;
    xs.push(ext_challenge(ch, site(4))?);
    Ok(xs
        .into_iter()
        .flat_map(|x| x.coeffs)
        .flat_map(|a| a.to_canonical_u64().to_le_bytes())
        .collect())
}

fn bytes(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn leb(mut n: u64) -> Vec<u8> {
    let mut v = Vec::new();
    while n >= 128 {
        v.push((n as u8) | 128);
        n >>= 7;
    }
    v.push(n as u8);
    v
}

fn verify(header: &[u8], proof: &[u8], bits: u32, n: usize) -> Result<Vec<u8>> {
    let mut ch = new_verifier_channel(LABEL, proof);
    public_bytes(&mut ch, site(0), header)?;
    ch.check_grind(bits)?;
    let result = fields(&mut ch, n)?;
    ch.check_eof()?;
    Ok(result)
}

fn main() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    if args[1] == "prefix" {
        let id = spongefish::derive_session_id::<Shake128>(&STANDALONE_SESSION_TAG);
        let mut pre = id.as_bytes().to_vec();
        pre.extend_from_slice(BytesMsg(LABEL).encode().as_ref());
        assert_eq!(pre.len(), 80);
        fs::write(&args[2], pre)?;
        return Ok(());
    }
    let raw = fs::read_to_string(&args[1])?;
    let mut rows = raw.lines();
    assert_eq!(
        rows.next(),
        Some("target,sample,job,bits,count,nonce,header,receipt")
    );
    println!("target,sample,job,bits,nonce,wire_B,writer,mutations,verify_ns");
    for line in rows {
        let v: Vec<_> = line.split(',').collect();
        assert_eq!(v.len(), 8);
        let goal: u32 = v[0].parse()?;
        let sample: u64 = v[1].parse()?;
        let job: usize = v[2].parse()?;
        let bits: u32 = v[3].parse()?;
        let count: usize = v[4].parse()?;
        let hit: u64 = v[5].parse()?;
        let header = bytes(v[6]);
        let receipt = bytes(v[7]);
        let order = jolt_transcript::ChallengeSetSize::field_order((1u128 << 64) - 59, 2).unwrap();
        let loss = [
            254803968, 234946560, 254803968, 239075328, 16777216, 234946560,
        ][job];
        assert_eq!(
            jolt_transcript::grind_bits_for_loss(loss, order, goal).unwrap(),
            bits
        );
        assert_eq!(count, [6, 2, 4, 1, 1, 2][job]);
        assert_eq!(receipt.len(), 16 * (count + 1));
        for (k, a) in [sample, u64::from(goal), job as u64].iter().enumerate() {
            assert_eq!(header[8 * k..8 * k + 8], a.to_le_bytes());
        }
        let proof = if bits == 0 {
            assert_eq!(hit, 0);
            vec![]
        } else {
            assert!(hit < 1u64 << (bits + 7));
            leb(hit)
        };
        let start = Instant::now();
        let result = verify(&header, &proof, bits, count)?;
        let ns = start.elapsed().as_nanos();
        assert_eq!(result, receipt, "{goal} {sample} {job} {hit}");
        // All prices use the unmodified reader. Low prices run the stock
        // least-hit writer, including its canonical NARG encoding.
        let writer = bits <= 12;
        if writer {
            let mut p = new_prover_channel(LABEL);
            public_bytes(&mut p, site(0), &header)?;
            p.grind(bits)?;
            assert_eq!(fields(&mut p, count)?, receipt);
            assert_eq!(p.narg_string(), proof);
        }
        let mut wrong = header.clone();
        wrong[0] ^= 1;
        assert!(verify(&wrong, &proof, bits, count).map_or(true, |x| x != receipt));
        let mut extra = proof.clone();
        extra.push(0);
        assert!(verify(&header, &extra, bits, count).is_err());
        if bits > 0 {
            extra[proof.len() - 1] |= 128;
            assert!(verify(&header, &extra, bits, count).is_err());
            assert!(verify(&header, &proof[..proof.len() - 1], bits, count).is_err());
            assert!(verify(&header, &leb(1u64 << (bits + 7)), bits, count).is_err());
            // A changed integer can itself pass the work condition. It must
            // then lead to a different continuation on this corpus.
            assert!(verify(&header, &leb(hit ^ 1), bits, count).map_or(true, |x| x != receipt));
        }
        println!(
            "{goal},{sample},{job},{bits},{hit},{},{},{},{ns}",
            proof.len(),
            writer as u8,
            if bits == 0 { 2 } else { 6 }
        );
    }
    Ok(())
}
