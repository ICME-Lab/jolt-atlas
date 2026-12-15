"""Generate a CPU client from the pinned gate client with 28 additional readings."""
from pathlib import Path
import sys,subprocess,package
here=Path(__file__).resolve().parent
out=Path(sys.argv[1])
subprocess.run([sys.executable,'-B',str(here.parent/'gate-intervals/reader.py'),str(out)],check=True)
for mod,fn in [('queries.py',package.queries),('router.py',package.router)]:
    (out/mod).write_bytes(fn((out/mod).read_bytes()))
(out/'gate.py').write_bytes((here/'gate.py').read_bytes())
a=(out/'read.py').read_text()
def replace(old,new):
    global a
    assert a.count(old)==1,old
    a=a.replace(old,new)
replace('v+190*16+path','v+206*16+path')
replace('*[v+16*k for k in range(174,190)]','*[v+16*k for k in (*range(13),*range(174,206))]')
replace('off+237*16-1','off+291*16-1')
replace('x[\'sites\']==24*gt.MASS','x[\'sites\']==24*gt.MASS and x[\'qkv\']==24*7*(1<<20)')
replace("    print('matched',24*48*16*2**20", """    print('matched',24*48*7*2**20,'QKV starts and shared residuals on 36 rotary and 12 ordinary layers')
    print('matched',24*48*16*2**20""")
compile(a,'reader','exec')
(out/'read.py').write_text(a)
