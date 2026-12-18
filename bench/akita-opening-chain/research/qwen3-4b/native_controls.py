"""Reconstruct valid claims, then check the binding of every native input in isolation."""
from pathlib import Path
import json,os,shutil,subprocess as sp,sys

here=Path(__file__).resolve().parent
app=here.parents[3]/'qwen3-4b-proof'
cache,cargo,reg,packet=map(Path,sys.argv[1:])
cache.mkdir(parents=True,exist_ok=True)
src=cache/'timed'
shutil.copytree(Path(os.environ.get('Q4_READER',app))/'src',src,dirs_exist_ok=True)
libs={}
for row in map(json.loads,cargo.read_text().splitlines()):
    if row['reason']=='compiler-artifact' and row['filenames'][0].endswith('.rlib'):
        libs[row['target']['name']]=Path(row['filenames'][0])
p=src/'lib.rs'

wire=src/'wire.rs'
call='joint.verify(groups, &binding, self.bytes(n)?)'
edit=r"""
    let native = self.bytes(n)?;
    let mut count = 0;
    for k in 0..11 {
        let mut roots = groups.each_ref().map(|g| g.0.to_vec());
        let mut q = groups.each_ref().map(|g| Query { point:g.1.point.clone(), values:g.1.values.clone() });
        let mut session = binding.clone();
        let mut bytes = native.to_vec();
        match k {
            0..=2 => roots[k][0] ^= 1,
            3..=5 => q[k-3].point[0] += E::one(),
            6..=8 => q[k-6].values[0] += E::one(),
            9 => session[31] ^= 1,
            _ => bytes[n/2] ^= 1,
        }
        let mut i = 0;
        let claims = q.map(|query| {
            i += 1;
            (&roots[i-1][..], query)
        });
        match joint.verify(claims, &session, &bytes) {
            Ok(()) => panic!("accepted native edit {k}"),
            Err(e) => eprintln!("rejected edit {k} {e:.150}"),
        }
        count += 1;
    }
    eprintln!("native controls {count}");
    joint.verify(groups, &binding, native)
"""
code=wire.read_text()
assert code.count(call)==1
wire.write_text(code.replace(call,edit))
deps=['-L','dependency='+str(libs['qwen3_akita'].parent)]
for k in ['qwen3_akita','jolt_field','sha3','sha2','shake','serde','serde_json','libm','rayon']:
    deps.extend(['--extern',k+'='+str(libs[k])])
cmd=['rustc','+1.99.1','--edition=2021','-O',*deps]
lib=cache/'libqwen3_4b_proof.rlib'
sp.run(cmd+['--crate-name','qwen3_4b_proof','--crate-type=rlib',p,'-o',lib],check=True)
tool=cache/'timed-reader'
sp.run(cmd+['--extern','qwen3_4b_proof='+str(lib),src/'bin/reader.rs','-o',tool],check=True)

sp.run([tool,'check',reg,app/'demo/history.json',packet],
       env={**os.environ,'RAYON_NUM_THREADS':'3'},check=True)
