"""Install the two I0224 producer policies in an isolated I0221 project."""
from pathlib import Path
import shutil,sys
here=Path(__file__).resolve().parent
base,dest=map(Path,sys.argv[1:])
dest.mkdir(parents=True)
for name in ['Cargo.toml','Cargo.lock']:shutil.copyfile(base/name,dest/name)
out=dest/'src'
shutil.copytree(base/'src',out)
shutil.copyfile(here/'sparse.inc',out/'sparse.inc')
def edit(file,marker,edits):
    f=out/file
    s=f.read_text()
    k=s.index(marker)
    part=s[k:]
    for a,b in edits:
        assert a in part,(file,marker,a)
        part=part.replace(a,b,1)
    f.write_text(s[:k]+part)

edit('endpoints.inc','fn fold_tree',[
    ('    let n = v.len() / 2;', '''    if v.capacity() >= 1<<19 && tree_policy() != 0 {
        return overwrite(v,line);
    }
    let n = v.len() / 2;''')])

edit('cut.inc','fn twin_cut(',[
    ('cells.map(|a| tree(a).0)','cells.map(sparse_scalars)'),
    ('columns::footprint("range_cut", n);','slots("scalar",&levels);\n        columns::footprint("range_cut", n);')])

edit('residual.rs','fn descend(',[
    ('        let mut y = vec![];', '''        let replay = if prover && !skip && leaves.is_none() && v.is_empty() {
            let bottom=layers.first().ok_or("missing scalar base")?;
            let width=bottom.len()>>(depth+1);
            if !matches!(width,2|4) {return Err("scalar replay width".into());}
            Some((bottom,width))
        } else {None};
        let mut y = vec![];'''),
    ('            let msg = if let Some(words) = raw {', '''            let msg = if let Some((base,width)) = replay.filter(|_| k==0) {
                tree_coeffs(&x, prefix, parent, prior, |i|{
                    let [a,b,c,d]=quartet(base,width,i,|u,v|u*v);
                    [E::zero(),(c-a)*(d-b)]
                })
            } else if let Some(words) = raw {'''),
    ('            if let Some(words) = raw {\n                let line', '''            if let Some((base,width)) = replay.filter(|_| k==0) {
                v=replay_fold(base,width,|a,b|a*b,|a,b|interpolate(a,b,p));
            } else if let Some(words) = raw {
                let line''')])

with (out/'residual.rs').open('a') as f:f.write('\ninclude!("sparse.inc");\n')

edit('fraction.inc','fn both_fraction_roots(',[
    ('        while v.len()>16 {','''        if tree_policy()==2 && v.len()>=1<<20 {
            let high=octets(&v,Frac::merge);
            levels=vec![v,vec![],vec![]];
            v=high;
        }
        while v.len()>16 {'''),
    ('        columns::footprint("fraction_cut",low+4);','''        slots("fraction",&levels);
        columns::footprint("fraction_cut",low+4);''')])

edit('fraction_cut.inc','fn fraction_rows(',[
    ('        while levels.len() < LOCAL_FRACTION - 1 {','''        if n==26 && tree_policy()==2 {
            levels.extend([vec![],vec![]]);
        }
        while levels.len() < LOCAL_FRACTION - 1 {'''),
    ('    levels\n}', '    if n==26 && !levels.is_empty() {slots("local",&levels);}\n    levels\n}')])

for start in ['fn fraction_rounds(', 'fn paired_fraction_rounds(']:
    edit('fraction.inc',start,[
        ('        let mut prefix = E::one();','''        let replay = if prover && source.is_none() && v.is_empty() {
            let base=levels.first().ok_or("missing fraction base")?;
            let width=base.len()>>(depth+1);
            if !matches!(width,2|4) {return Err("fraction replay width".into());}
            Some((base,width))
        } else {None};
        let mut prefix = E::one();'''),
        ('            let msg = if let Some(at) = implicit {','''            let msg = if let Some((base,width)) = replay.filter(|_| round==0) {
                tree_coeffs(&x,prefix,sum,prior,|i| {
                    let [a,b,c,d]=quartet(base,width,i,Frac::merge);
                    [E::zero(),project(delta(a,c),delta(b,d))]
                })
            } else if let Some(at) = implicit {'''),
        ('                if let Some(at) = implicit {','''                if let Some((base,width)) = replay.filter(|_| round==0) {
                    v=replay_fold(base,width,Frac::merge,|l,r|l.line(r,a));
                } else if let Some(at) = implicit {''')])
with (out/'fraction.inc').open('a') as f:f.write((here/'compare.inc').read_text())
