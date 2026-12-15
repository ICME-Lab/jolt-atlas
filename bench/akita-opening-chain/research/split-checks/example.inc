        // I0210 diagnostic. Move one occurrence each way at different keys.
        // Both row totals and the histogram summed over the two panels survive.
        #[cfg(feature = "metal")]
        if prove {
            if let Ok(kind) = std::env::var("AKITA_COUNT_EXAMPLE") {
                let (a,b): (&mut [u32], &mut [u32]) = match kind.as_str() {
                    "window" if split().windows > 1 => {
                        let (l,r) = hist.split_at_mut(1);
                        (&mut l[0], &mut r[0])
                    }
                    "slope" if split().groups > 1 => m[..2*B].split_at_mut(B),
                    _ => return Err("count example needs a split".into()),
                };
                let i=a.iter().position(|&n| n>0).ok_or("empty count example")?;
                let j=(0..B).find(|&j| j!=i && b[j]>0).ok_or("same count example")?;
                let old=(count(a),count(b),a[i]+b[i],a[j]+b[j]);
                a[i]-=1;
                b[i]+=1;
                a[j]+=1;
                b[j]-=1;
                assert_eq!(old,(count(a),count(b),a[i]+b[i],a[j]+b[j]));
                eprintln!("count example {kind} {i} {j} {} {}",old.0,old.1);
            }
        }
