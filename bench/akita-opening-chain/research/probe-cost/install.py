"""Patch only the occurrence reduction after producing the common scratch author."""
from pathlib import Path
import random
P=2**64-59
def trim(a):
    while a and not a[-1]:a.pop()
    return a
def rem(a,b):
    q=pow(b[-1],-1,P)
    while len(a)>=len(b):
        k=a[-1]*q%P
        for i,j in enumerate(b):a[i-len(b)]=(a[i-len(b)]-k*j)%P
        trim(a)
    return a
def prod(a,b,c):
    r=[0]*6
    for i,u in enumerate(a):
        for j,v in enumerate(b):r[i+j]=(r[i+j]+u*v)%P
    return rem(trim(r),c)
def irreducible(a,b,c):
    m=[c,b,a,1]
    r=[1]
    x=[0,1]
    n=P
    while n:
        if n%2:r=prod(r,x,m)
        x=prod(x,x,m)
        n>>=1
    u=trim([((r[i] if i<len(r) else 0)-int(i==1))%P for i in range(3)])
    while u:m,u=u,rem(m,u)
    return int(len(m)==1)
rng=random.Random(3642)
triples=[(rng.randrange(P),rng.randrange(P),rng.randrange(P)) for _ in range(1024)]
cases=triples+[(a,b,(-x*(x*x+a*x+b))%P) for a,b,x in triples[:128]]+[(0,P-1,0),(0,0,1),(0,0,0)]
tests=[(*t,irreducible(*t)) for t in cases]
assert not any(t[-1] for t in tests[len(triples):])
Path("samples.txt").write_text(''.join('%d %d %d %d\n'%t for t in tests))
print('sampler',len(tests),sum(t[-1] for t in tests))

def change(file,left,right,body):
    f=Path(file)
    x=f.read_text()
    assert x.count(left)==1
    j=x.index(left)
    f.write_text(x[:j]+body+x[x.index(right,j):])
with Path('main.rs').open('a') as f:f.write('\ninclude!("probe.rs");\n')
change('linear.rs','    let z = ext_challenges::<E, _>(ch, site(1002, 1)', '    let mut total',"""
    let t=Instant::now();
    let mode=std::env::var("PROBE_MODE")?;
    let z=Probe::draw(ch,&mode)?;
    costs.tree+=elapsed(t);
""")
f=Path('linear.rs')
f.write_text(f.read_text().replace('paired(ch, 2000','probe_tree(ch, 2000'))
f=Path("project.rs")
f.write_text(f.read_text().replace('r: E, z: [E; 2], mix:', 'r: E, z: Probe, mix:'))
change("project.rs",'                let left = z[0]', '            }\n            let Ok(mut invprod)',"""
                let (n,both)=match z{
                    Probe::Shared(z)=>{
                        let (l,r)=(z[0]-key,z[1]-key);
                        (mix[0]*r+mix[1]*l,l*r)
                    }
                    _=>{
                        let f=z.leaf(key.coeffs[0],mix[0]);
                        (f.0,f.1)
                    }
                };
                prefix.push((prod,both,el(a)));
                prod*=both;
                *b=n;
""")
