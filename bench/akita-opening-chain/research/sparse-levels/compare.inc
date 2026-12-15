
#[test]
fn sparse_weighted_rows() {
    let e=|i:usize| E::new(scalar(i as i64-333),scalar((i as i64*213)%443-194));
    for bits in [7,12,16] {
        let n=1usize<<bits;
        let scalar_base=(0..n).map(e).collect::<Vec<_>>();
        let base=(0..n).map(|i|Frac(e(i+19),if i%47==0 {E::zero()} else {e(i+1)})).collect::<Vec<_>>();
        let (mut a,mut b)=(scalar_base.clone(),base.clone());
        for width in [2,4,8] {
            a=a.chunks_exact(2).map(|x|x[0]*x[1]).collect();
            b=b.chunks_exact(2).map(|x|x[0].merge(x[1])).collect();
            if width==8 {
                assert_eq!(a,octets(&scalar_base,|u,v|u*v));
                assert_eq!(b,octets(&base,Frac::merge));
                continue;
            }
            for i in 0..a.len()/4 {
                assert_eq!(&a[4*i..][..4],&quartet(&scalar_base,width,i,|u,v|u*v));
                assert_eq!(&b[4*i..][..4],&quartet(&base,width,i,Frac::merge));
            }
            for r in [E::zero(),E::one(),e(123)] {
                let mut x=(0..a.len().ilog2() as usize-1).map(e).collect::<Vec<_>>();
                x[0]=r;
                let prior=Some([e(501),e(706)]);
                let slope=|s:&[E]| (s[2]-s[0])*(s[3]-s[1]);
                let delta=|a:Frac,b:Frac|Frac(b.0-a.0,b.1-a.1);
                let curve=|s:&[Frac]| delta(s[0],s[2]).merge(delta(s[1],s[3])).mix(r);
                let dense=tree_message(&a,&x,E::one(),e(7),prior,|_,_|unreachable!(),slope);
                let fresh=tree_coeffs(&x,E::one(),e(7),prior,|i|
                    [E::zero(),slope(&quartet(&scalar_base,width,i,|u,v|u*v))]);
                assert_eq!([dense.a,dense.d,dense.k],[fresh.a,fresh.d,fresh.k]);
                let dense=tree_message(&b,&x,E::one(),e(7),prior,|_,_|unreachable!(),curve);
                let fresh=tree_coeffs(&x,E::one(),e(7),prior,|i|
                    [E::zero(),curve(&quartet(&base,width,i,Frac::merge))]);
                assert_eq!([dense.a,dense.d,dense.k],[fresh.a,fresh.d,fresh.k]);
                let mut u=a.clone();
                let mut v=b.clone();
                fold_tree(&mut u,|a,b|interpolate(a,b,r));
                fold_tree(&mut v,|a,b|a.line(b,r));
                assert_eq!(u,replay_fold(&scalar_base,width,|a,b|a*b,|a,b|interpolate(a,b,r)));
                assert_eq!(v,replay_fold(&base,width,Frac::merge,|a,b|a.line(b,r)));
                let mut w=b.clone();
                overwrite(&mut w,|a,b|a.line(b,r));
                assert_eq!(v,w);
            }
        }
    }
}
