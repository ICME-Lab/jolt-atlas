use jolt_field::One;
use sha3::{Digest,Sha3_256};

fn fields(ch:&mut impl ProofChannel, n:usize, pole:bool) -> Result<Vec<E>> {
    let mut xs: Vec<E> = ext_challenges(ch,site(1),n)?;
    if pole {xs.push(ext_challenge(ch,site(2))?);}
    public_bytes(ch,site(3),&[71u64.to_le_bytes(),72u64.to_le_bytes()].concat())?;
    xs.push(ext_challenge(ch,site(4))?);
    Ok(xs)
}
fn digest(xs:&[E]) -> String {
    let mut h=Sha3_256::new();
    for x in xs {for a in x.coeffs {h.update(a.to_canonical_u64().to_le_bytes());}}
    h.finalize().iter().map(|x|format!("{x:02x}")).collect()
}
fn tensor(x:&[E], arity:usize) -> Vec<E> {
    let mut v=vec![E::one()];
    for c in x.chunks_exact(arity-1) {
        let a=c.iter().fold(E::one(),|b,&d| b-d);
        v=std::iter::once(&a).chain(c).flat_map(|&d|v.iter().map(move|&s|d*s)).collect();
    }
    v
}
fn expansion(job:usize,x:&[E])->Vec<E>{
    if job==26 {
        let mut out=tensor(&x[15..],4);
        out.extend_from_slice(&tensor(&x[..15],4)[1..=662]);
        out
    } else if job>=20 {
        x.chunks_exact(51).flat_map(|p|tensor(&p[3..19],2)).collect()
    } else {
        let n=[1024,9510,1024,719][(job-8)/3];
        tensor(x,4)[1..=n].to_vec()
    }
}

fn main()->Result<()>{
    let args=std::env::args().collect::<Vec<_>>();
    if args[1]=="prefix" {
        let id=spongefish::derive_session_id::<Shake128>(&STANDALONE_SESSION_TAG);
        let mut pre=id.as_bytes().to_vec();
        pre.extend_from_slice(BytesMsg(LABEL).encode().as_ref());
        assert_eq!(pre.len(),80);
        fs::write(&args[2],pre)?;
        return Ok(());
    }
    let raw=fs::read_to_string(&args[1])?;
    let mut rows=raw.lines();
    assert_eq!(rows.next(),Some("case,target,sample,job,bits,n,loss,pole,nonce,header,receipt,expansion"));
    println!("case,target,sample,wire_B,writer,expanded,verify_ns");
    for line in rows {
        let v:Vec<_>=line.split(',').collect();
        assert_eq!(v.len(),12);
        let name=v[0];
        let target:u32=v[1].parse()?;
        let sample:u64=v[2].parse()?;
        let job:usize=v[3].parse()?;
        let bits:u32=v[4].parse()?;
        let n:usize=v[5].parse()?;
        let loss=v[6].parse()?;
        let pole=v[7]=="1";
        let hit:u64=v[8].parse()?;
        let order=jolt_transcript::ChallengeSetSize::field_order((1u128<<64)-59,2).unwrap();
        assert_eq!(jolt_transcript::grind_bits_for_loss(loss,order,target).unwrap(),bits);
        let words=[13,14,16,17,18,34,15,20][(sample as usize+job)%8];
        let mut header=[sample,u64::from(target),job as u64].into_iter().flat_map(u64::to_le_bytes).collect::<Vec<_>>();
        header.resize(8*(words-10),0);
        assert_eq!(header.iter().map(|x|format!("{x:02x}")).collect::<String>(),v[9]);
        let mut proof=vec![];
        if bits>0 {
            assert!(hit<1u64<<(bits+7));
            let mut k=hit;
            while k>=128 {proof.push((k as u8)|128); k>>=7;}
            proof.push(k as u8);
        } else {assert_eq!(hit,0);}
        let start=Instant::now();
        let mut ch=new_verifier_channel(LABEL,&proof);
        public_bytes(&mut ch,site(0),&header)?;
        ch.check_grind(bits)?;
        let xs=fields(&mut ch,n,pole)?;
        ch.check_eof()?;
        let ns=start.elapsed().as_nanos();
        assert_eq!(digest(&xs),v[10],"{name} {sample} {target}");
        let writer=bits<=12;
        if writer {
            let mut p=new_prover_channel(LABEL);
            public_bytes(&mut p,site(0),&header)?;
            p.grind(bits)?;
            assert_eq!(fields(&mut p,n,pole)?,xs);
            assert_eq!(p.narg_string(),proof);
        }
        let mut expanded=0;
        if !v[11].is_empty(){
            let reference=expansion(job,&xs[..n]);
            assert_eq!(digest(&reference),v[11]);
            expanded=reference.len();
        }
        println!("{name},{target},{sample},{},{},{expanded},{ns}",proof.len(),u8::from(writer));
    }
    Ok(())
}
