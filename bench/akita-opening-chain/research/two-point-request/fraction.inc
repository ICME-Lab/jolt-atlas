// Each ordinary input key contributes a unit multiplicity. The slope
// changes its numerator by a public amount. A gap mark is common.
#[derive(Copy,Clone)]
struct LookupPair { mu:[E;2], z:[E;2] }
impl LookupPair {
    fn at(self, source:&dyn FractionPairs, i:usize, copy:usize) -> [Frac;2] {
        let dz=self.z[copy]-self.z[0];
        source.at(i).map(|v|Frac(v.0+self.mu[copy],v.1+dz))
    }
    fn remove(self, t:E, v:Frac) -> Frac {
        let factor=t*(E::one()-t);
        let slope=Frac(self.mu[1]-self.mu[0],self.z[1]-self.z[0]);
        let correction=slope.merge(slope);
        Frac(v.0-factor*correction.0,v.1-factor*correction.1)
    }
}

fn marked<'a>(q:&'a dyn FractionPairs,layers:&'a [Layer],size:usize,beta:E)->Marked<'a> {
    Marked{inner:q,layers,size,beta}
}

fn with_quad<T>(t:usize,z:E,layers:&[Layer],w:&[Weighted],beta:E,
                f:impl FnOnce(&dyn FractionPairs)->T)->T {
    let q=reads::KeyQuad::new(t,z,layers,w);
    if layers.iter().any(|l|!l.shifts.is_empty()) {
        f(&marked(&q,layers,8*t*t,beta))
    } else {
        f(&q)
    }
}

impl Context {
    fn paired_lookup(&self,ch:&mut impl ShiftChannel,c:&[E],beta:E,tables:&mut [Weighted],
                     books:&mut [Book])->Result<Late> {
        if self.m.len()!=B || self.d.t!=1024 || !self.d.grouped || !self.cut || self.chunked
            || self.pooling() || !self.late || split().groups!=1 {
            return Err("paired lookup geometry".into());
        }
        let (bound,poles)=self.bind_bins(ch,c)?;
        books[0].goal-=bound.value;
        let pair=LookupPair{mu:[bound.mu[0],bound.mu[1]],z:poles};
        let (late,want)=self.both_tables(ch,c,bound,poles)?;
        let t=self.d.t;
        let bits=(8*t*t).ilog2() as usize;
        let n=bits+2;
        let low=n-LOCAL_FRACTION;
        let start=Instant::now();
        let prove=self.private.is_some();
        let cells=prove.then(|| {
            let mut v=vec![unit();16<<low];
            for i in 0..7 {
                let j=i*4;
                with_quad(t,poles[0],&self.layers[j..][..4],&tables[j..][..4],beta,|q| {
                    for copy in 0..2 {
                        let at=|k:usize|pair.at(q,k,copy);
                        fraction_cells(&mut v[(8*copy+i)<<low..][..1<<low],&at);
                    }
                });
            }
            v
        });
        let built=start.elapsed().as_nanos();
        let (roots,point,children)=both_fraction_roots(ch,low,cells)?;
        eprintln!("fraction cut {} cells {} upper {} units 7", LOCAL_FRACTION,built,
                  start.elapsed().as_nanos()-built);
        for copy in 0..2 {
            let root=roots[copy].iter().copied().fold(unit(),Frac::merge);
            if root.1==E::zero() || want[copy].1==E::zero()
                || root.0*want[copy].1!=root.1*want[copy].0 {
                return Err(format!("qa weighted lookup copy {copy}").into());
            }
        }
        for (i,prior) in children.into_iter().enumerate() {
            let j=4*i;
            let stage=6100+64*j as u32;
            let layers=&self.layers[j..][..4];
            let w=&mut tables[j..][..4];
            let levels=if prove {
                with_quad(t,poles[0],layers,w,beta,|q| {
                    let width=1<<(n-1);
                    let at=|k:usize|pair.at(q,k%width,k/width);
                    fraction_rows(n+1,Some(&at))
                })
            } else {vec![]};
            let claim=prior[0].line(prior[1],point[0]);
            let (mut x,c,prior)=paired_fraction_rounds(ch,stage-1,n+1,None,true,prove,
                levels,point.clone(),claim,prior,|_,_|{})?;
            let u=x.pop().ok_or("missing lookup copy")?;
            if x.len()!=n-1 {return Err("lookup copy bit position".into());}
            let z=interpolate(poles[0],poles[1],u);
            let mu=interpolate(pair.mu[0],pair.mu[1],u);
            for table in &mut *w {table.add_shift(mu,0);}
            let (x,_,leaf)=with_quad(t,z,layers,w,beta,|q| {
                fraction_rounds(ch,stage,n,prove.then_some(q),true,prove,vec![],x,
                    pair.remove(u,c),prior.map(|a|pair.remove(u,a)),|_,_|{})
            })?;
            let coins=ext_challenges::<E,_>(ch,site(stage+32,0),4)?;
            let blends=sc::equality(&x[bits+1..]);
            for lane in 0..4 {
                let k=j+lane;
                let index=lane%2;
                let point=&x[1..bits+1];
                let mask=blends[lane/2];
                if !layers[lane].shifts.is_empty() {
                    books[k].goal-=coins[2*index]*mask*beta*sparse_read(&layers[lane],point,false);
                }
                w[lane].authenticate(&layers[lane],&mut books[k],point,leaf[index],z,
                    [0,1].map(|u|coins[2*index+u]*mask));
            }
        }
        Ok(late)
    }
}

type BothRoots=([[Frac;7];2],Vec<E>,[[Frac;2];7]);

fn both_fraction_roots(ch:&mut impl ProofChannel,low:usize,cells:Option<Vec<Frac>>)->Result<BothRoots> {
    let prover=cells.is_some();
    let mut levels=vec![];
    let mut data=[E::zero();28];
    if let Some(mut v)=cells {
        if low<2 || v.len()!=16<<low {return Err("paired quotient cells".into());}
        while v.len()>16 {
            let p=v.par_chunks_exact(2).with_min_len(1024).map(|a|a[0].merge(a[1])).collect();
            levels.push(v);
            v=p;
        }
        for (i,a) in data.chunks_exact_mut(2).enumerate() {
            let b=v[i+i/7];
            a.copy_from_slice(&[b.0,b.1]);
        }
        columns::footprint("fraction_cut",low+4);
    }
    exchange_extension_group::<F,E,_>(ch,site(13800,0),&mut data)?;
    let roots:[[Frac;7];2]=std::array::from_fn(|j|std::array::from_fn(|i|{
        let k=2*(7*j+i);
        Frac(data[k],data[k+1])
    }));
    if roots.iter().flatten().any(|v|v.1==E::zero()) {return Err("paired zero denominator".into());}
    let start=ext_challenges::<E,_>(ch,site(13800,1),4)?;
    let w=sc::equality(&start[1..]);
    let prior:[Frac;2]=std::array::from_fn(|b|raw_read(&w,|j|{
        let a=2*j+b;
        roots[a/8].get(a%8).copied().unwrap_or_else(unit)
    }));
    let claim=prior[0].line(prior[1],start[0]);
    let mut taps=[unit();32];
    let (x,_,last)=fraction_rounds(ch,13799,low+4,None,true,prover,levels,
        start,claim,prior,|k,v| {
            if k+1==low {taps.copy_from_slice(v);}
        })?;
    let t=x[low+3];
    for (i,a) in data.chunks_exact_mut(2).enumerate() {
        let p=taps[i].line(taps[16+i],t);
        a.copy_from_slice(&[p.0,p.1]);
    }
    exchange_extension_group::<F,E,_>(ch,site(13830,0),&mut data)?;
    let children:[[Frac;2];7]=std::array::from_fn(|i|std::array::from_fn(|b|{
        let k=4*i+2*b;
        Frac(data[k],data[k+1])
    }));
    let w=sc::equality(&x[low..low+3]);
    let expected=std::array::from_fn(|b|raw_read(&w,|i|children.get(i).map_or_else(unit,|r|r[b])));
    if last!=expected {return Err("paired fraction cut endpoints".into());}
    let mut point=x[..low].to_vec();
    point[0]=ext_challenge(ch,site(13830,1))?;
    point.push(t);
    Ok((roots,point,children))
}
