"""Install a public, statement-bound challenge schedule into a disposable Q10 build."""
import csv
from pathlib import Path
import shutil
import struct
import sys

here = Path(__file__).resolve().parent
src, tab, dest = map(Path,sys.argv[1:4])
dest.mkdir()
for name in ('Cargo.toml','Cargo.lock'):
    shutil.copyfile(src/name,dest/name)
shutil.copytree(src/'src',dest/'src')
dest = dest/'src'
shutil.copyfile(here/'budget.inc',dest/'budget.inc')
with tab.open() as f:
    events=list(csv.DictReader(f))
assert len(events)==4530 and [int(r['index']) for r in events]==list(range(len(events)))
for j,(part,name) in enumerate(zip(('reduction','qa-products','products'),('columns','qa','residual'))):
    rows=[r for r in events if r['part']==part]
    assert rows
    with (dest/(part+'.bin')).open('xb') as f:
        for row in rows:
            stage,rnd,n,loss,extra = (int(row[a]) for a in ('stage','round','elements','loss','extra'))
            f.write(struct.pack('<IIII',stage,rnd,n,loss+extra))
    p=dest/(name+'.rs')
    code=p.read_text()
    tag='tag' if j==0 else 'self.tag()'
    module='residual::' if j==0 else ''
    for expr in (f'new_prover_channel({tag})',f'new_verifier_channel({tag}, &red)'):
        old=f'let mut ch = {expr};'
        assert code.count(old)==1
        code=code.replace(old,f'let mut ch = {module}Budget::start({expr}, {j})?;')
    for old,new in [('ch.check_eof()?;','ch.end()?.check_eof()?;'),
                    ('let red = ch.narg_string().to_vec();','let red = ch.end()?.narg_string().to_vec();')]:
        assert code.count(old)==1
        code=code.replace(old,new)
    if j==2:
        code=code.replace('include!("shift_work.inc");','include!("shift_work.inc");\ninclude!("budget.inc");')
    p.write_text(code)
p=dest/'shift_work.inc'
p.write_text(p.read_text().replace('trait ShiftChannel:', 'pub(super) trait ShiftChannel:'))
