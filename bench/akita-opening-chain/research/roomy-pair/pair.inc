// F1534 and F1535. The first range polynomial sees only 64 endpoint
// pairs. Keep the two endpoint weights separately even at a zero coin.
fn first(table: &GapTable, raw: &[i8]) -> [E; 9] {
    let sums = raw.par_chunks(8192).enumerate().map(|(b, block)| {
        let mut v = [E::zero(); 131];
        for (j, d) in block.chunks_exact(2).enumerate() {
            let i = b*8192 + 2*j;
            let (a,c) = (usize::from((d[0]+4) as u8),usize::from((d[1]+4) as u8));
            let k = 3 + 2*(8*a+c);
            v[k] += table.ranges[i];
            v[k+1] += table.ranges[i+1];
            let (x,y) = (table.numeric[i],table.numeric[i+1]);
            v[0] += x*ext(scalar(a as i64));
            v[1] += y*ext(scalar(c as i64));
            v[2] += (y-x)*ext(scalar(c as i64-a as i64));
        }
        v
    }).reduce(|| [E::zero();131],|a,b| std::array::from_fn(|i| a[i]+b[i]));
    std::array::from_fn(|j| {
        let t=ext(scalar(if j==0 {0} else {j as i64+1}));
        let mut z=sums[0]+t*(sums[1]-sums[0]+(t-E::one())*sums[2]);
        for k in 0..64 {
            let a=ext(scalar((k/8) as i64-4));
            let c=ext(scalar((k%8) as i64-4));
            let x=sums[3+2*k];
            z+=(x+t*(sums[4+2*k]-x))*range_test(a+t*(c-a));
        }
        z
    })
}

struct Local {
    slot: usize,
    terms: Terms,
    tables: Vec<GapTable>,
}

fn reduce(
    ch: &mut impl ProofChannel, hash: &[u8], heads: &[(usize,Head)],
    r: &mut impl Read, w: &mut impl Write, digits: Option<&[[Vec<i8>; DIGITS];2]>,
) -> Result<Ends> {
    public_bytes(ch,site(0,0),hash)?;
    let coins=ext_challenges::<E,_>(ch,site(0,1),9+6+VARS+MATRICES+DIGITS)?;
    let (point,rest)=coins.split_at(9);
    let (time,rest)=rest.split_at(6);
    let (tau,tags)=rest.split_at(VARS);
    let a=sc::equality(point);
    let b=sc::equality(time);
    let mut weights=if digits.is_some() {projected(r,w,&a)?} else {vec![]};
    let mut locals=vec![];
    for (slot,h) in heads {
        let terms=terms(r,h,&a,&b,tags)?;
        let mut tables=vec![];
        if let Some(d)=digits {
            for (k,v) in d[*slot].iter().enumerate() {
                tables.push(GapTable::new(k,v,&terms.head,tau,tags[MATRICES+k]));
            }
        }
        locals.push(Local {slot:*slot,terms,tables});
    }
    let mut dp=Vec::with_capacity(VARS);
    let mut wv=vec![E::zero();MATRICES];
    let audit=std::env::var_os("PAIR_DENSE_CHECK").is_some();
    for j in 0..VARS {
        let mut both=[E::zero();18];
        if let Some(d)=digits {
            for l in &locals {
                let msg=&mut both[9*l.slot..9*l.slot+9];
                for (k,table) in l.tables.iter().enumerate() {
                    let g=if j==0 {
                        let fast=first(table,&d[l.slot][k]);
                        if audit {assert_eq!(fast,table.message());}
                        fast
                    } else {table.message()};
                    for (x,y) in msg.iter_mut().zip(g) {*x+=y;}
                }
                if j<9 {
                    let (mut lo,mut hi,mut slope)=(E::zero(),E::zero(),E::zero());
                    for (u,v) in weights.iter().zip(&l.terms.x) {
                        for (x,y) in u.chunks_exact(2).zip(v.chunks_exact(2)) {
                            lo+=x[0]*y[0];
                            hi+=x[1]*y[1];
                            slope+=(x[1]-x[0])*(y[1]-y[0]);
                        }
                    }
                    for (i,z) in msg.iter_mut().enumerate() {
                        let p=ext(scalar(if i==0 {0} else {i as i64+1}));
                        *z+=lo+p*(hi-lo+(p-E::one())*slope);
                    }
                }
            }
        }
        let loc=site(1,j);
        exchange_extension_group::<F,E,_>(ch,loc,&mut both)?;
        let p=ext_challenge(ch,loc)?;
        dp.push(p);
        for l in &mut locals {
            advance_claim(p,&both[9*l.slot..9*l.slot+9],&mut l.terms.goal)?;
            for t in &mut l.tables {t.advance(p);}
            if j<9 { for v in &mut l.terms.x {fold(v,p);} }
        }
        if j<9 {for u in &mut weights {fold(u,p);}}
        if j==8 {
            for (x,v) in wv.iter_mut().zip(&weights) {*x=v[0];}
            exchange_extension_group::<F,E,_>(ch,site(2,0),&mut wv)?;
            for l in &mut locals {
                for (x,v) in wv.iter().zip(&l.terms.x) {l.terms.goal-=*x*v[0];}
            }
        }
    }
    let mut dv=vec![E::zero();2*DIGITS];
    for l in &locals {
        for (k,t) in l.tables.iter().enumerate() {dv[2*l.slot+k]=t.digits[0];}
    }
    exchange_extension_group::<F,E,_>(ch,site(2,1),&mut dv)?;
    let e=sc::equality(&dp[15..]);
    let y=sc::equality(&dp[..15]);
    for l in &mut locals {
        let linear=dot(&l.terms.head,&y);
        for k in 0..DIGITS {
            let digit=dv[2*l.slot+k];
            let powers:Vec<_>=(0..8).map(|j| plane(8*k+j)).collect();
            l.terms.goal-=linear*dot(&e,&powers)*(digit+ext(scalar(4)))
                +tags[MATRICES+k]*sc::product_point(tau,&dp)*range_test(digit);
        }
        if l.terms.goal!=E::zero() {return Err(format!("local terminal {}",l.slot).into());}
    }
    let mut wp=dp[..9].to_vec();
    wp.extend_from_slice(point);
    Ok(Ends {wp,wv,dp,dv})
}
