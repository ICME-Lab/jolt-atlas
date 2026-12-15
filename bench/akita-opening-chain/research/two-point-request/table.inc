// A slope times the table multiplicity is not a public affine change.
// Keep both table trees and authenticate the two resulting linear forms.
impl Context {
    fn both_tables(&self, ch:&mut impl ProofChannel, c:&[E], bound:BoundBins,
                   poles:[E;2]) -> Result<(Late,[Frac;2])> {
        let BoundBins{com,source,words,value,mu,z:_,committed}=bound;
        let start=Instant::now();
        let mut roots=[unit();2];
        let mut x=[vec![],vec![]];
        let mut numerators=[E::zero();2];
        for j in 0..2 {
            let raw=words.as_ref().map(|_|(0..B).map(|i|
                Frac(c[i]+mu[j]*el(i64::from(self.m[i])),poles[j]-el(i as i64))).collect());
            let (p,leaf,root,_)=fraction_tree(ch,raw,None,[12501,12610][j],TABLE_BITS,false,true)?;
            let index=p.iter().enumerate().fold(E::zero(),|s,(i,&w)|s+el(1i64<<i)*w);
            if leaf.1!=poles[j]-index || root.1==E::zero() {
                return Err("paired table denominator".into());
            }
            x[j]=p;
            numerators[j]=leaf.0;
            roots[j]=root;
        }
        let tree=start.elapsed().as_nanos();
        let r=ext_challenges::<E,_>(ch,site(12520,0),2)?;
        let mut goal=value+dot(&r,&numerators);
        let mut pairs=vec![];
        if words.is_some() {
            let w=x.each_ref().map(|p|sc::equality(p));
            pairs.reserve_exact(2*B);
            pairs.extend((0..B).map(|i| [c[i],el(self.d.exp[i>>4])+r[0]*w[0][i]+r[1]*w[1][i]]));
            pairs.extend((0..B).map(|i| [el(i64::from(self.m[i])),mu[0]*r[0]*w[0][i]+mu[1]*r[1]*w[1][i]]));
        }
        let mut y=vec![];
        slot_rounds(ch,12521,&mut goal,&mut y,pairs,TABLE_BITS)?;
        let e=sc::equality(&y[4..]).iter().zip(&self.d.exp)
            .fold(E::zero(),|s,(&a,&b)|s+a*el(b));
        let mut v=vec![E::zero();10];
        if let Some(w)=words {
            let eq=sc::equality(&y);
            v.par_iter_mut().zip(w.par_chunks_exact(B)).for_each(|(a,col)|*a=slot_dot(col,&eq));
        }
        exchange_extension_group::<F,E,_>(ch,site(12522,0),&mut v)?;
        let [a,m]=read_bins(&v);
        let check=(0..2).fold(e*a,|sum,j|sum+r[j]*sc::product_point(&x[j],&y)*(a+mu[j]*m));
        if goal!=check {return Err("paired table terminal".into());}
        eprintln!("late commitment {} tree {} terminal {} bytes {}",committed,tree,
            start.elapsed().as_nanos()-tree,com.len());
        Ok((Late{com,source,read:(y,v)},roots))
    }
}
