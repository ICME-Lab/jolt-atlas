// I0218. Copy is the most significant bit. The previous sibling bit is
// always first, even when the job resumes below the mixed-depth cut.
fn interpolate(a:E, b:E, t:E) -> E { a + t * (b-a) }

fn twin_cells(words: &[u16], shifts: &[E], step: usize) -> Vec<E> {
    let count = 2*words.len() >> step;
    let shift_bits = (count/shifts.len()).ilog2();
    let squares: Vec<_> = shifts.iter().map(|&x| (x,x*x)).collect();
    (0..count).into_par_iter().with_min_len(1024).map(|i| {
        let p = &words[(i << step) % words.len()..];
        let (z, zz) = squares[i >> shift_bits];
        let four = |k| shifted_pair(&p[k..],z,zz) * shifted_pair(&p[k+2..],z,zz);
        if step == 2 { four(0) } else { four(0) * four(4) }
    }).collect()
}

// All upper products including the two endpoints above the leaves use
// the original shifts. Only the last level uses the interpolated ones.
fn twin_scalar(
    ch: &mut impl ProofChannel, first: u32, n: usize, shifts: &[E],
    words: Option<&[u16]>, counted: bool, restart: Option<(&[E],[E;2])>,
) -> Result<(Vec<E>, E, Vec<E>, Vec<E>)> {
    let panels = shifts.len()/2;
    let high = panels.ilog2() as usize;
    let k = 1 + high + 5*usize::from(counted);
    if n < k+3 || shifts.len() != 2<<high || words.is_some_and(|w| w.len() != 1<<n)
        || counted && (n != 21+high || restart.is_some()) {
        return Err("paired scalar shape".into());
    }
    let d = restart.as_ref().map_or(k, |r|r.0.len());
    let step = if n >= 27 {3} else {2};
    if d+step > n {return Err("paired scalar cut".into());}
    let mut levels = vec![];
    if let Some(w) = words {
        for _ in 1..step {levels.push(Vec::new());}
        levels.push(twin_cells(w,shifts,step));
        let need = n-d + usize::from(restart.is_none());
        while levels.len() < need {
            levels.push(parent_row(levels.last().unwrap()));
        }
    }
    let (x, c, roots, pair) = if let Some((x,pair)) = restart {
        (x.to_vec(),interpolate(pair[0],pair[1],x[0]),vec![],pair)
    } else {
        join_roots(ch,first,&mut levels,words.is_some(),n+1,k,counted)?
    };
    let (mut x,c,mut prior) = paired_descent(ch,first-1,n+1,shifts,words,true,true,
        words.is_some(),levels,x,c,pair,|_,_|{})?;
    let t = x.pop().ok_or("missing scalar copy bit")?;
    if x.len() != n-1 {return Err("scalar copy position".into());}
    let (a,b) = shifts.split_at(panels);
    let weights = sc::equality(&x[n-1-high..]);
    let mut offset = E::zero();
    let mut z = vec![];
    for i in 0..panels {
        let delta = b[i]-a[i];
        offset += weights[i]*delta*delta;
        z.push(a[i]+t*delta);
    }
    offset *= t*(E::one()-t);
    for v in &mut prior {*v -= offset;}
    let (x,c,_) = descend(ch,first,n,&z,words,true,false,words.is_some(),vec![],
        x,c-offset,prior,|_,_|{})?;
    Ok((x,c,roots,z))
}

fn twin_counts(
    ch: &mut impl ProofChannel, hist: &[Vec<u32>], totals: &[usize],
    shifts: &[E], keys: &[E], prover: bool,
) -> Result<Vec<CountRead>> {
    let count = hist.len();
    let first = if count == 1 {3100} else {9700};
    if !matches!(count,1|4) || shifts.len()!=2*count || keys.len()!=2*count
        || totals.len()!=count || totals.iter().any(|&n| n>=1<<28)
        || shifts.contains(&E::zero()) || hist.iter().any(|h| h.len()!=B) {
        return Err("paired count geometry".into());
    }
    let start = Instant::now();
    let words = prover.then(|| (0..PANEL*count).into_par_iter().with_min_len(2048)
        .map(|j| {
            let i = j%B;
            (i as u16)*count_digit(hist[j/PANEL][i],j/B%COUNT_BITS,false) as u16
        }).collect::<Vec<_>>());
    let (x,v,roots,z) = twin_scalar(ch,first,21+count.ilog2() as usize,
        shifts,words.as_deref(),true,None)?;
    let weights = sc::equality(&x[21..]);
    let claim = dot(&z,&weights)-v;
    let mut reads = vec![];
    for j in 0..count {
        let pad = B as u64 * u64::from(u32::MAX) - totals[j] as u64;
        for i in [j,j+count] {
            if roots[i] != keys[i]*power(shifts[i],pad) {
                return Err(format!("multiplicity table product copy {}",i/count).into());
            }
        }
        reads.push(CountRead { point:x[..21].to_vec(),mix:Some(weights[j]),
            target:if j==0 {claim} else {E::zero()},total:totals[j],support:vec![] });
    }
    eprintln!("count forest {first} {}", start.elapsed().as_nanos());
    Ok(reads)
}

#[cfg(test)]
#[test]
fn paired_scalar_reads() -> Result<()> {
    let tag=b"twin/scalar/terminal";
    for k in 0..=2 {
        let n=10+k;
        let words=(0..1<<n).map(|i| ((i*211+3)%65536) as u16).collect::<Vec<_>>();
        let shifts=(0..2<<k).map(|i| E::new(scalar(101+i as i64),scalar(17+i as i64*13))).collect::<Vec<_>>();
        let mut p=new_prover_channel(tag);
        let result=twin_scalar(&mut p,400,n,&shifts,Some(&words),false,None)?;
        let (x,c,roots,z)=&result;
        for (j,&r) in roots.iter().enumerate() {
            let part=&words[(j%(1<<k))<<10..][..1024];
            assert_eq!(r,part.iter().fold(E::one(),|v,&a|v*(shifts[j]-el(i64::from(a)))));
        }
        let full=words.iter().enumerate().map(|(i,&a)| z[i>>10]-el(i64::from(a))).collect::<Vec<_>>();
        assert_eq!(*c,dot(&full,&sc::equality(x)));
        let wire=p.narg_string();
        let mut v=new_verifier_channel(tag,wire);
        assert_eq!(result,twin_scalar(&mut v,400,n,&shifts,None,false,None)?);
        v.check_eof()?;
        for copy in 0..2 {
            let mut change=wire.to_vec();
            change[16*(copy<<k)]^=1;
            let mut r=new_verifier_channel(tag,&change);
            assert!(twin_scalar(&mut r,400,n,&shifts,None,false,None).is_err());
        }
    }
    Ok(())
}
