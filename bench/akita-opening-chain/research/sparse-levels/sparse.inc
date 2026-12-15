// I0224. Withhold two internal rows. Only the original cells and their
// octets are materialized before proving the small upper levels.
fn tree_policy() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("AKITA_TREE_MEMORY").as_deref() {
        Err(_) | Ok("dense") => 0,
        Ok("overwrite") => 1,
        Ok("sparse") => 2,
        _ => panic!("unknown tree memory policy"),
    })
}

fn octets<T: Copy + Send + Sync>(a: &[T], op: impl Fn(T,T)->T + Sync) -> Vec<T> {
    a.par_chunks_exact(8).with_min_len(1024).map(|d| {
        op(op(op(d[0],d[1]),op(d[2],d[3])),op(op(d[4],d[5]),op(d[6],d[7])))
    }).collect()
}

fn sparse_scalars(a: Vec<E>) -> Vec<Vec<E>> {
    if tree_policy()!=2 || a.len() < 1<<20 {return tree(a).0;}
    let high=octets(&a,|u,v|u*v);
    let mut levels=vec![a,vec![],vec![]];
    levels.extend(tree(high).0);
    levels
}

fn slots<T>(kind: &str, rows: &[Vec<T>]) {
    if std::env::var_os("AKITA_PHASES").is_some() {
        let entries=rows.iter().map(|v| v.len()).sum::<usize>();
        let capacity=rows.iter().map(|v| v.capacity()).sum::<usize>();
        eprintln!("tree slots {} {} {} {} {} {}", kind,tree_policy(),rows[0].len(),
            entries,capacity,std::mem::size_of::<T>());
    }
}

// The base array stays immutable for both passes. Width is the number
// of adjacent cells below one virtual entry.
fn quartet<T: Copy>(a: &[T], width: usize, i: usize, op: impl Fn(T,T)->T) -> [T;4] {
    let t=&a[4*width*i..][..4*width];
    if width==2 {
        std::array::from_fn(|j|op(t[2*j],t[2*j+1]))
    } else {
        debug_assert_eq!(width,4);
        std::array::from_fn(|j|{
            let k=4*j;
            op(op(t[k],t[k+1]),op(t[k+2],t[k+3]))
        })
    }
}

fn replay_fold<T: Copy + Send + Sync>(
    a: &[T], width: usize, op: impl Fn(T,T)->T + Sync, line: impl Fn(T,T)->T + Sync
) -> Vec<T> {
    (0..a.len()/(4*width)).into_par_iter().with_min_len(1024).map(|i|{
        let [a,b,c,d]=quartet(a,width,i,&op);
        [line(a,c),line(b,d)]
    }).collect::<Vec<_>>().into_flattened()
}

// F1546–F1548. Each band writes into addresses already consumed. Holding
// the original capacity avoids an allocation for every successor row.
fn overwrite<T: Copy + Send + Sync>(v: &mut Vec<T>, line: impl Fn(T,T)->T + Sync) {
    let n=v.len()/2;
    assert!(n>=2 && n.is_power_of_two());
    let init=[line(v[0],v[2]),line(v[1],v[3])];
    v[..2].copy_from_slice(&init);
    let mut p=2;
    while p<n {
        let (before,after)=v.split_at_mut(2*p);
        let dst=&mut before[p..];
        let src=&after[..2*p];
        let step=|(out,a): (&mut [T],&[T])| {
            out[0]=line(a[0],a[2]);
            out[1]=line(a[1],a[3]);
        };
        if p<8192 {
            dst.chunks_exact_mut(2).zip(src.chunks_exact(4)).for_each(step);
        } else {
            dst.par_chunks_exact_mut(2).zip(src.par_chunks_exact(4)).with_min_len(1024).for_each(step);
        }
        p*=2;
    }
    v.truncate(n);
}

#[test]
fn overwrite_all_bands() {
    for n in [4usize,8,128,32768,1<<20] {
        let mut row=(0..n as u64).map(|x|x*x+7*x+8).collect::<Vec<_>>();
        let op=|x:u64,y:u64|x.rotate_left(11)^y;
        let storage=row.as_ptr();
        while row.len()>2 {
            let expected=row.chunks_exact(4).flat_map(|a|[op(a[0],a[2]),op(a[1],a[3])]).collect::<Vec<_>>();
            overwrite(&mut row,op);
            assert_eq!(expected,row);
            assert_eq!(storage,row.as_ptr());
        }
    }
}
