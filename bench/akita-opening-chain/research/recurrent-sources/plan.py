"""I0484. Inspect generated and independently validated signed schedules."""
from pathlib import Path
import csv, sys, hashlib, os, subprocess

base=Path(__file__).resolve().parents[2]
root=base/"research"
out=base/"results/recurrent-sources"
akita,work=map(lambda x:Path(x).resolve(),sys.argv[1:])
(work/"src").mkdir(parents=True,exist_ok=True)
for name in ["Cargo.toml","Cargo.lock"]:
    src=(base/name).read_text().replace("akita-fold-check","rec-layout")
    src=src.replace('path = "akita/',f'path = "{akita}/')
    (work/name).write_text("\n".join(x for x in src.splitlines() if not x.startswith("default-run"))+"\n")
config=(root/"causal/layouts.rs").read_text().split("fn plans(")[0]
audit=(root/"weak-division/audit.rs").read_text()
audit=audit.replace('fn main()', 'fn audit<C: CommitmentConfig>(dir: &str)').replace('    type C = Signed<16>;','')
audit=audit.replace('for dir in std::env::args().skip(1) {','{').replace('{dir}/pair.akita','{dir}.akita')
audit=audit.replace('case,group,n,','case,group,packed,negative,positive,n,')
audit=audit.replace('let tag =', '''let packed = matches!(g.opening_method(), akita_params::OpeningMethod::SubringCoefficientPacking{..}) as u8;
            let (left,right)=C::committed_source_contract()?.accepted_bounds(b,h);
            let (left,right)=(left.unwrap(),right.unwrap());
            let tag =''')
audit=audit.replace('{tag},{i},{n},','{tag},{i},{packed},{left},{right},{n},')
audit=audit.replace('println!("case,group', 'eprintln!("case,group')
audit=audit.replace('println!("{tag}', 'eprintln!("{tag}').replace('std::path::Path::new(&dir)','std::path::Path::new(dir)')
# Avoid duplicate generic policy names in saved catalogs.
beg=config.index('        if B == 1 {')
end=config.index('\n    }\n}',beg)
config=config[:beg]+'        match B { '+','.join(
    f'{b} => "rec_signed_{b}"' for b in range(16,26))+', _ => unreachable!() }'+config[end:]
rs="""fn run<const B:u32>() -> Result<()> {
    for layers in [24,30] {
        let label=format!("s{B}-{layers}");
        for n in [19,22,24] {
            measure::<Signed<B>>(n,&label,layers*4,vec![])?;
            audit::<Signed<B>>(&format!("{label}-{n}"))?;
        }
    }
    Ok(())
}
fn main() -> Result<()> {
    println!("case,n,width,groups,recursions,root,total,setup,payload");
"""+''.join(f'    run::<{b}>()?;\n' for b in range(16,26))+'    Ok(())\n}\n'
(work/"src/main.rs").write_text('#![allow(unused_imports)]\n'+config+audit+rs)
env=dict(os.environ,RAYON_NUM_THREADS="1",RUST_MIN_STACK="67108864")
subprocess.run(["cargo","+1.99.1","build","--release","--locked","-j","2"],env=env,cwd=work,check=True)
exe=Path(env.get("CARGO_TARGET_DIR",work/"target"))/"release/rec-layout"
with (work/"cost").open("w") as f,(work/"profiles").open("w") as h:
    subprocess.run([exe,"plan"],cwd=work,stdout=f,stderr=h,check=True,env=env)
cost=list(csv.DictReader((work/"cost").open()))
prof=list(csv.DictReader([l for i,l in enumerate((work/"profiles").read_text().splitlines())
                          if i==0 or not l.startswith("case,group")]))
assert len(cost)==len(prof)==60
rows=[]
for a,b in zip(cost,prof):
    key=a["case"]+"-"+a["n"]
    assert b["case"]==key and a["n"]==b["n"] and a["width"]==b["width"] and b["group"]=="0"
    bits,layers=map(int,a["case"][1:].split("-"))
    T=1<<(int(a["n"])-12)
    ambient,carrier=int(b["ambient"]),int(b["carrier"])
    assert (1<<int(a["n"]))==int(b["positions"])*int(b["blocks"])*ambient
    assert ambient<=4096 and 4096%ambient==0 and carrier>=4 and not carrier&(carrier-1)
    K,Z=int(b["alpha_l1"]),int(b["z_bound"])
    q=2147483893
    P=(1<<64)-59
    unit=min(1<<(bits-16),255)
    if bits==23:
        unit=127
    if bits==25:
        unit=512
    high=((12800000+unit*32768)//(unit*65536))*unit
    assert high<=255 and unit*65536<=1<<bits
    ng,pos=int(b["negative"]),int(b["positive"])
    base=1<<int(b["source_log"])
    factor=int(b["recompose"])
    assert ng==min(2**(bits-1),base//2*factor)
    assert pos==min(2**(bits-1)-1,(base//2-1)*factor)
    radius=min(12800000,unit*32768)
    fits=ng>=radius and pos>=min(12800000,unit*32768-1) and pos>=23778
    assert int(b["packed"]) in [0,1]
    bound=6400000*2**32+q//2+q*high*65536
    assert bound<=2**56 and K**2<q
    x=P-K*bound-q*Z
    digest=hashlib.sha256((work/(key+".akita")).read_bytes()).hexdigest()
    rows.append(dict(model="9B" if layers==24 else "35B",T=T,bits=bits,**b,root=a["root"],
             setup=a["setup"],total=a["total"],payload=a["payload"],unit=unit,high=high,
             bound=bound,maxZ=(P-1-K*bound)//q,margin=x,fits=int(fits),possible=int(x>0 and fits and int(b["packed"])),
             direct=int(K<=102 and Z<=1108343775 and fits and int(b["packed"])),sha256=digest))
with (out/"profiles.csv").open("w") as f:
    c=csv.DictWriter(f,rows[0],lineterminator="\n")
    c.writeheader()
    c.writerows(rows)
for w in range(16,26):
    v=[r for r in rows if r["bits"]==w]
    print(w,[r["carrier"] for r in v],sum(r["direct"] for r in v),
          sum(r["possible"] for r in v),min(int(r["z_bound"]) for r in v),
          max(int(r["z_bound"]) for r in v))
