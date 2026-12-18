"""Build a standalone diagnostic reader using the locked independent reader dependencies."""
from pathlib import Path
import json,shutil,subprocess as sp,sys

here=Path(__file__).resolve().parent
app,cache,cargo=map(Path,sys.argv[1:4])
cache.mkdir(parents=True,exist_ok=True)
src=cache/'src'
shutil.copytree(app/'src',src,dirs_exist_ok=True)
libs={}
for row in map(json.loads,cargo.read_text().splitlines()):
    if row['reason']=='compiler-artifact' and row['filenames'][0].endswith('.rlib'):
        libs[row['target']['name']]=Path(row['filenames'][0])
p=src/'lib.rs'
wire=src/'wire.rs'
# This diagnostic replaces the normal initial seal with an already hashed
# table. Absorbing an empty message after the seed is the first device draw.
wire.write_text(wire.read_text().replace('(self.absorbed == 0) == early','(self.absorbed == 32) == early'))
with (src/'gkr.rs').open('a') as g:
    g.write((here/'paired_walk.rs').read_text())
with wire.open('a') as f:
    f.write("""
impl<'a> Wire<'a>{
    pub fn slab(src:&'a [u8],head:bool)->Result<Self>{
        check(src.len()>=32,"missing reference or seed")?;
        let off=if head {32} else {0};
        Ok(Self{src,off,absorbed:off,chain:src[..32].try_into()?})
    }
    pub fn slab_state(&self)->[u8;32]{self.chain}
}
""")
deps=['-L','dependency='+str(libs['qwen3_akita'].parent)]
for k in ['qwen3_akita','jolt_field','sha3','sha2','shake','serde','serde_json','libm','rayon']:
    deps.extend(['--extern',k+'='+str(libs[k])])
cmd=['rustc','+1.99.1','--edition=2021','-O',*deps]
lib=cache/'libqwen3_4b_proof.rlib'
sp.run(cmd+['--crate-name','qwen3_4b_proof','--crate-type=rlib',p,'-o',lib],check=True)
tool=cache/'paired-reader'
sp.run(cmd+['--extern','qwen3_4b_proof='+str(lib),here/'paired_reader.rs','-o',tool],check=True)
