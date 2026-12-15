"""Install I0221 in a disposable I0220 project. The verifier stays unchanged."""
from pathlib import Path
import shutil,sys
src,dest=map(Path,sys.argv[1:])
dest.mkdir(parents=True)
for f in ['Cargo.toml','Cargo.lock']:shutil.copyfile(src/f,dest/f)
out=dest/'src'
shutil.copytree(src/'src',out)
p=out/'residual.rs'
s=p.read_text()
a=s.index('fn paired_descent(')
i=s.index('        if skip && prover && depth + 3 == n',a)
j=s.index('        if weighted && depth + 1 == n',i)
block='''        if skip && prover && (depth+3==n && v.is_empty() || depth+2==n) {
            let begin=Instant::now();
            let words=leaves.ok_or("missing paired words")?;
            let stream=match std::env::var("AKITA_TWIN_RESTORE").as_deref() {
                Err(_) | Ok("keep") => false,
                Ok("top") => n>=29,
                Ok("large") => n>=28,
                _ => return Err("paired restore mode".into()),
            };
            if depth+3==n {
                if stream {
                    let (r,folded)=stream_four(ch,stage,words,shifts,&x,last,&mut parent)?;
                    v=folded;
                    y.push(r);
                } else {
                    v=twin_cells(words,shifts,2);
                }
            } else if stream {
                let (coins,folded)=stream_pairs(ch,stage,words,shifts,&x,last,&mut parent)?;
                v=folded;
                y.extend(coins);
            } else {
                let (r,folded)=resume_products(ch,stage,words,shifts,&x,last,&mut parent)?;
                v=folded;
                y.push(r);
            }
            if n>=28 {
                columns::footprint("paired_restore",n);
                eprintln!("paired restore {n} {} {stream} {} {}",n-depth,v.len(),begin.elapsed().as_nanos());
            }
        }
'''
s=s[:i]+block+s[j:]
# Compare the same number of challenges even when the baseline restores earlier.
at=s.index('        for k in y.len()..depth {',a)
s=s[:at]+'''        let folding=Instant::now();
        let restored=y.len();
'''+s[at:]
at=s.index('        let mode = edges.interior(',at)
s=s[:at]+'''        if prover && n>=28 && (depth+2==n || depth+3==n) {
            eprintln!("paired tail {n} {} {restored} {}",n-depth,folding.elapsed().as_nanos());
        }
'''+s[at:]
p.write_text(s+'\n'+Path(__file__).with_name('stream.inc').read_text())
