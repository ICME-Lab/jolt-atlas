"""Queue two registrations for the same physical catalog. Check both in order."""
from pathlib import Path
import sys,subprocess,textwrap
work=Path(sys.argv[1])
base=Path(__file__).resolve().parent.parent/'live-trace'
subprocess.run([sys.executable,'-B',str(base/'source.py'),str(work)],check=True)
dest=work/'src/bin/pool.rs'
s=dest.read_text()
for a,b in [('const M: usize = 194;','const M: usize = 237;'),
    ('while receive(1) == b"C" {','''let mut queue = std::collections::VecDeque::new();
    loop {
        let cmd = receive(1);
        if cmd == b"Q" {
            assert!(queue.is_empty());
            break;
        }
        if cmd == b"C" {
            assert!(queue.len() < 2);'''),
    ('assert_eq!(receive(1),b"O");','''    queue.push_back(reg);
            continue;
        }
        assert_eq!(cmd,b"O");
        let reg = queue.pop_front().expect("unregistered opening");''')]:
    assert s.count(a)==1
    s=s.replace(a,b)
dest.write_text(s)
# Generate the independent two-spike schedule control using the fixed reference CRT calculations.
a=(base/'sparse.py').read_text().replace('194','237').replace('I0254','I0259')
a=a.replace('here=Path(__file__).resolve().parent',f'here=Path({str(base)!r})')
intro,tail=a.split('    # One spike')
body,tail=tail.split('    seed=')
body=body[body.index('\n'):]
sub,_=tail.split("    tx(b'Q')")
a=intro+"""    batch=[]
    for j in (0,1):
        if j:
            tx(b'C')
            val=-val-1
"""+textwrap.indent(body,'    ')+"""        batch.append((reg,val.copy()))
    assert batch[0][0]!=batch[1][0]
    opened=[]
    for reg,val in batch:
"""+textwrap.indent('    seed='+sub,'    ')+"""        assert calls>=1
        opened.append(reg+stmt+length+proof)
        print('FIFO instance',len(opened),'polynomials',M,'calls',calls,'proof',len(proof))
    tx(b'Q')
    assert p.wait(timeout=60)==0
subprocess.run([exe,'check'],input=b''.join(b'O'+b for b in opened)+b'Q',check=True)
for i,b in enumerate(opened):
    swap=opened[i^1][:256]+b[256:]
    t=subprocess.run([exe,'check'],input=b'O'+swap+b'Q',capture_output=True)
    assert t.returncode==1 and b'Error:' in t.stderr
    k=256+len(stmt)
    swap=b[:k]+opened[i^1][k:]
    t=subprocess.run([exe,'check'],input=b'O'+swap+b'Q',capture_output=True)
    assert t.returncode==1 and b'Error:' in t.stderr
print('checked two queued registrations and rejected both registration swaps and both proof-only swaps')
"""
compile(a,'queued','exec')
(work/'sparse.py').write_text(a)
