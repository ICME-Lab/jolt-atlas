"""I0579. Narrow the actual committed source only, keeping W for logical reads."""
from pathlib import Path
import sys
src=Path(sys.argv[1])/'src'
def edit(f,a,b):
    p=src/f
    s=p.read_text()
    assert s.count(a)==1,(f,a)
    p.write_text(s.replace(a,b))
def splice(f,a,b,data):
    s=(src/f).read_text()
    start=s.index(a)
    edit(f,s[start:s.index(b,start) if b else len(s)],data)
edit('data.rs','type Config = Signed<12>;','')
edit('data.rs','ordered-vocabulary/v1','ordered-vocabulary/short/v1')
edit('shared.inc','B == 16','B == 16 || B==8 || B==10')
edit('shared.inc','policy.opening_basis_range.1 = 3;',
     'policy.opening_basis_range=(3,3); policy.inner_basis_range=(crate::width(),crate::width());')
p=src/'main.rs'
s=p.read_text().replace('::<Config>', '::<Signed<B>>')
s=s.replace('SignedBlockPoly::i16(v.to_vec(),','SignedBlockPoly::i16(short(v),')
s=s.replace('TAG, &cat, &meta,','TAG, &cat, &meta, &fix,')
assert s.count('&fix,')==3 and s.count('i16(short(')==2
p.write_text(s)
edit('main.rs','fn main() -> Result<()> {','''fn main() -> Result<()> {
    WIDTH.set(std::env::var("AKITA_WIDTH")?.parse()?).unwrap();
    match width(){8=>entry::<8>(),10=>entry::<10>(),_=>Err("width".into())}
}
fn entry<const B:u32>() -> Result<()> {''')
edit('main.rs','let meta = fs::read("public/model")?;', 'let meta = fs::read("public/model")?;let fix=corrections()?;')
edit('main.rs','let a = weights(&meta)?;', 'let a = weights(&meta)?;check_list(&a)?;')
edit('main.rs','let binding = digest','let values=plane(&point,values);let binding = digest')
with p.open('a') as f:f.write(Path(__file__).with_name('short.rs').read_text())
edit('root.rs','D == K','D == 256')
edit('root.rs','p.num_positions_per_block() == 512','p.num_positions_per_block() == 2048')
edit('root.rs','&x[l..10]','&x[l..8]')
edit('root.rs','&x[10..19]','&x[8..19]')
splice('root.rs','            let z = sc::equality(', '            let out = values','''
            let values=super::short_partials(x,l,HALF.get().unwrap());
            let n=256>>l;
''')
edit('root.rs','(1024, 512, 2, 7, 2 * M)','(256, 2048, 1, super::width(), 2 * M)')
edit('root.rs','j < 1024','j < 256')
edit('root.rs','1024 - j } else { 2048 - j','256 - j } else { 512 - j')
splice('root.rs','            assert_eq!(z.len(),','            let out = CpuFoldResponses', '''
            assert_eq!(z.len(), 2048*256);
            assert!(z.iter().all(|x| x.unsigned_abs()<=8086528));
''')
edit('root.rs','elapsed, sc, E','elapsed, E')
edit('root.rs','use jolt_field::Zero;','')
if sys.argv[2]=='mac':
    edit('gpu.rs','out: *mut i32);','out: *mut i32, bits:u32);')
    edit('gpu.rs','dst.as_mut_ptr(),','dst.as_mut_ptr(),super::width(),')
    edit('gpu.rs','vec![0i32; K * K]','vec![0i32; 256 * 2048]')
else:
    splice('gpu.rs','    let batch = 511 / mass;',None,'''
    let out = Mem::allocate(2048 * 256 * 4);
    launch!(digitFold,2048,W.get().unwrap().0.ptr,d.ptr,mass as u32,super::width(),out.ptr);
    let mut z=vec![0i32;2048*256];
    out.get(&mut z);
    z
}
''')
