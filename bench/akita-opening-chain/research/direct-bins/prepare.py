"""Install I0220 after the I0218 paired request. Retain its reader as a control."""
from pathlib import Path
import shutil, struct, sys

src,dest=map(Path,sys.argv[1:])
dest.mkdir(parents=True)
for f in ['Cargo.toml','Cargo.lock']: shutil.copyfile(src/f,dest/f)
out=dest/'src'
shutil.copytree(src/'src',out)
def change(file,before,after):
    f=out/file
    s=f.read_text()
    assert s.count(before)==1,(file,before)
    f.write_text(s.replace(before,after))

for old,new in [('w1g1-twin','w1g1-direct'),('w1g1-twingt','w1g1-directgt')]:
    row,=[line for line in (out/'split.inc').read_text().splitlines() if f'name:"{old}"' in line]
    change('split.inc',row,row+'\n'+row.replace(old,new))
    for p in ['reduction','qa-products','products']:
        b=(out/f'{old}-{p}.bin').read_bytes()
        if p=='qa-products':
            rows=list(struct.iter_unpack('<4I',b))
            first=next(i for i,r in enumerate(rows) if r[:2]==(12500,2))+1
            mix=next(i for i,r in enumerate(rows) if r[0]==12520)
            upper=next(i for i,r in enumerate(rows) if r[:2]==(13800,1))
            local=next(i for i,r in enumerate(rows) if r[:2]==(13830,1))+1
            assert mix-first==274 and all(12502<=s<=12517 or 12611<=s<=12626 for s,*_ in rows[first:mix])
            assert upper-mix==17 and rows[local][:2]==(6122,0)
            rows=rows[:first]+rows[upper:local]+rows[mix:upper]+rows[local:]
            b=b''.join(struct.pack('<4I',*r) for r in rows)
        (out/f'{new}-{p}.bin').write_bytes(b)

change('budget.inc','"w1g1-twin"|"w1g1-twingt"',
       '"w1g1-twin"|"w1g1-twingt"|"w1g1-direct"|"w1g1-directgt"')
with (out/'late.inc').open('a') as f:
    f.write('\n'+Path(__file__).with_name('direct.inc').read_text())
change('fraction.inc','let (late,want)=self.both_tables(ch,c,bound,poles)?;', '''let (old,pending)=if split().name.starts_with("w1g1-direct") {
            (None,Some(bound))
        } else {
            (Some(self.both_tables(ch,c,bound,poles)?),None)
        };''')
change('fraction.inc','        for copy in 0..2 {\n            let root=roots[copy]',
       '''        let late=if let Some((late,want))=old {
        for copy in 0..2 {
            let root=roots[copy]''')
change('fraction.inc','        for (i,prior) in children.into_iter().enumerate() {',
       '''            late
        } else {
            self.direct_table(ch,c,pending.ok_or("missing direct commitment")?,poles,&roots)?
        };
        for (i,prior) in children.into_iter().enumerate() {''')

# Regenerate the entire proof with one count moved before commitment.
change('qa.rs','        // I0210 diagnostic. Move one occurrence each way at different keys.',
       '''        #[cfg(feature = "metal")]
        if prove && std::env::var("AKITA_COUNT_EXAMPLE").as_deref()==Ok("late") {
            let i=m.iter().position(|&n|n>0).ok_or("empty late example")?;
            let j=(i+1)%B;
            let mass=count(&m);
            m[i]-=1;
            m[j]+=1;
            assert_eq!(count(&m),mass);
            eprintln!("count example late {i} {j} {mass} {mass}");
        }
        // I0210 diagnostic. Move one occurrence each way at different keys.''')
change('qa.rs','if prove {\n            if let Ok(kind) = std::env::var("AKITA_COUNT_EXAMPLE")',
       '''if prove && std::env::var("AKITA_COUNT_EXAMPLE").as_deref()!=Ok("late") {
            if let Ok(kind) = std::env::var("AKITA_COUNT_EXAMPLE")''')
