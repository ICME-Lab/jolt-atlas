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
wire.write_text(wire.read_text().replace('b"Q4Hist22"', 'b"Q4Slab22"')
    .replace('if early { 2 } else { 1 }','if early { 2 } else { n }')
    .replace('pub fn guarded(&mut self, early: bool)', '''pub fn guarded(&mut self, early: bool)->Result<Vec<E>> { self.guarded_width(early,1) }
    pub fn guarded_width(&mut self,early:bool,n:usize)'''))
with (src/'gkr.rs').open('a') as f:
    f.write("""
pub fn lower(io:&mut Wire,p:E,mut point:Vec<E>,bits:usize)->Result<([E;2],MixedEnd)> {
    let mut pair=siblings::<2>(io)?;
    let value=std::array::from_fn(|i|line(pair[0][i],pair[1][i],point[0]));
    for _ in point.len()..bits {
        let tag=io.coin();
        let inherited=pair.map(|t|mix(t,tag));
        (point,pair)=weighted(io,&point,inherited,tag,E::zero())?;
        point.insert(0,io.coin());
    }
    let w=line(pair[0][0],pair[1][0],point[0]);
    let key=p-line(pair[0][1],pair[1][1],point[0]);
    Ok((value,MixedEnd{x:point,key,weight:w}))
}
""")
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
tool=cache/'slab-reader'
sp.run(cmd+['--extern','qwen3_4b_proof='+str(lib),here/'cut_reader.rs','-o',tool],check=True)
