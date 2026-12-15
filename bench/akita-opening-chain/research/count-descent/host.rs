// I0217. Reference in the same module as the ordinary forest reader.
use super::*;
use jolt_transcript::{BytesMsg, Shake128};
use spongefish::Encoding;

const DOMAIN: &[u8] = b"atlas/q10/count-tree-and-edges/v1";
const SITE: u32 = 9700;
type Answer = (Vec<E>,E,Vec<E>,[E;2],E);

struct Corpus {
    header: Vec<u8>,
    shifts: Vec<E>,
    hist: Vec<Vec<u32>>,
    n: usize,
    dual: bool,
}

fn mix(a:E,b:E,t:E)->E { a+t*(b-a) }

impl Corpus {
    fn new(w:usize,qa:usize,dual:usize,zero:usize)->Self {
        assert!([1,2,4].contains(&w) && qa<=1 && dual<=1 && zero<=1);
        let header=[w,qa,dual,zero].into_iter().flat_map(usize::to_le_bytes).collect();
        let parts=if qa==1 {4*w} else {w};
        let n=21+parts.ilog2() as usize;
        let shifts=(0..parts*(dual+1)).map(|i|{
            let g=i%parts/w;
            let c=i/parts;
            if zero==1 { E::zero() } else {
                E::new(scalar((73471+17*g+9767*c) as i64),scalar((991+3*g+123*c) as i64))
            }
        }).collect::<Vec<_>>();
        let hist=(0..parts).map(|p|{
            let j=p%w;
            let limit=256/w;
            let mass=(if qa==1 { (231-j*limit).min(limit)+if p==w-1 {12} else {0} }
                      else {(228-j*limit).min(limit)})<<20;
            let mut m=(0..65536).map(|r| if r%2==0 { (mass/65536-1) as u32 } else {1}).collect::<Vec<_>>();
            m[0]+=(mass/2) as u32;
            assert_eq!(m.iter().map(|&v|v as usize).sum::<usize>(),mass);
            if zero==1 {m.fill(0);}
            m
        }).collect();
        Self {header,shifts,hist,n,dual:dual==1}
    }
    fn words(&self)->Vec<u16> {
        (0..1usize<<self.n).into_par_iter().map(|i|{
            let m=self.hist[i>>21][i%65536];
            if m>>(i>>16&31)&1==1 {i as u16} else {0}
        }).collect()
    }
    fn run(&self,ch:&mut impl ProofChannel,words:Option<&[u16]>)->Result<Answer> {
        public_bytes(ch,site(SITE,0),&self.header)?;
        let n=self.n;
        if !self.dual {
            let (x,c,r,p)=forest(ch,SITE,n,&self.shifts,words,true,true)?;
            return Ok((x,c,r,p,E::zero()))
        }
        let proof=words.is_some();
        let mut layers=if let Some(v)=words {
            // Both copies use exactly the same row data.
            let pairs=(0..1usize<<n).into_par_iter().map(|i|{
                let j=(2*i)%v.len();
                let z=self.shifts[i>>20];
                (z-el(i64::from(v[j])))*(z-el(i64::from(v[j+1])))
            }).collect();
            tree(pairs).0
        } else {vec![]};
        let k=n+1-16;
        let (x,c,roots,pair)=join_roots(ch,SITE,&mut layers,proof,n+1,k,true)?;
        let (mut x,mut c,mut prior)=upper(ch,SITE-1,n+1,&self.shifts,None,true,false,proof,
            layers,x,c,pair,|_,_|{})?;
        assert_eq!(x.len(),n);
        let t=x.pop().unwrap();
        let (a,b)=self.shifts.split_at(self.hist.len());
        let weights=sc::equality(&x[20..]);
        assert_eq!(weights.len(),a.len());
        let offset=weights.iter().enumerate().fold(E::zero(),|s,(j,&w)|{
            let d=b[j]-a[j];
            s+w*d*d
        }) * t*(E::one()-t);
        c-=offset;
        prior[0]-=offset;
        prior[1]-=offset;
        let z=a.iter().zip(b).map(|(&u,&v)|mix(u,v,t)).collect::<Vec<_>>();
        let (x,c,pair)=descend(ch,SITE,n,&z,words,true,false,proof,vec![],x,c,prior,|_,_|{})?;
        Ok((x,c,roots,pair,t))
    }
    fn check(&self,ans:&Answer,words:&[u16]) -> Result<Vec<u8>> {
        let (x,c,roots,p,t)=ans;
        let m=self.hist.len();
        assert_eq!(roots.len(),self.shifts.len());
        for (j,&z) in self.shifts.iter().enumerate(){
            let count=self.hist[j%m].iter().map(|&v|u64::from(v)).sum::<u64>();
            assert_eq!(roots[j],eval_hist(&self.hist[j%m],z)*power(z,65536*u64::from(u32::MAX)-count));
        }
        // Direct evaluation of both terminal children, independent of every tree level.
        assert_eq!(x.len(),self.n);
        let lo=sc::equality(&x[1..11]);
        let hi=sc::equality(&x[11..]);
        let pair=words.par_chunks_exact(2048).enumerate().map(|(j,v)|{
            let g=j>>10;
            let z=if self.dual {mix(self.shifts[g],self.shifts[g+m],*t)}else{self.shifts[g]};
            let mut h=[E::zero();2];
            for (b,&a) in v.chunks_exact(2).zip(&lo){
                for i in 0..2 {h[i]+=a*(z-el(i64::from(b[i])));}
            }
            h.map(|v|v*hi[j])
        }).reduce(||[E::zero();2],|a,b| [a[0]+b[0],a[1]+b[1]]);
        assert_eq!(p,&pair);
        assert_eq!(*c,mix(p[0],p[1],x[0]));
        Ok(x.iter().chain([c,&p[0],&p[1],t]).flat_map(|v|coordinates(*v)).flat_map(u64::to_le_bytes).collect())
    }
}

pub(crate) fn probe(args:&[String])->Result<()> {
    let root=Path::new(&args[1]);
    if args[0]=="prefix" {
        let id=spongefish::derive_session_id::<Shake128>(&akita_transcript::STANDALONE_SESSION_TAG);
        let mut pre=id.as_bytes().to_vec();
        pre.extend_from_slice(BytesMsg(DOMAIN).encode().as_ref());
        assert_eq!(pre.len()%8,0);
        fs::write(root.join("prefix.bin"),pre)?;
        return Ok(());
    }
    let a=args[2..].iter().map(|s|s.parse().unwrap()).collect::<Vec<_>>();
    let data=Corpus::new(a[0],a[1],a[2],a[3]);
    let v=data.words();
    let verify=|proof:&[u8]|->Result<Vec<u8>>{
        let mut ch=new_verifier_channel(DOMAIN,proof);
        let ans=data.run(&mut ch,None)?;
        ch.check_eof()?;
        data.check(&ans,&v)
    };
    if args[0]=="write" {
        let mut ch=new_prover_channel(DOMAIN);
        let ans=data.run(&mut ch,Some(&v))?;
        let receipt=data.check(&ans,&v)?;
        let p=ch.narg_string();
        assert_eq!(receipt,verify(p)?);
        fs::write(root.join("ordinary"),p)?;
        fs::write(root.join("reader"),receipt)?;
    } else {
        let raw=fs::read(root.join("cuda"))?;
        let receipt=verify(&raw)?;
        assert_eq!(raw,fs::read(root.join("ordinary"))?);
        assert_eq!(receipt,fs::read(root.join("device"))?);
        assert_eq!(receipt,fs::read(root.join("reader"))?);
        let mut extra=raw.clone();
        extra.push(0);
        assert!(verify(&extra).is_err());
        assert!(verify(&raw[..raw.len()-1]).is_err());
    }
    Ok(())
}
