"""Exercise the worker's pending response loop without a GPU."""
import ast,struct,sys
from pathlib import Path
import numpy as np
from types import SimpleNamespace
code=ast.parse(Path(sys.argv[1]).read_text())
tasks={s.name:s for s in code.body if isinstance(s,ast.FunctionDef)}
def dispatch(name,n,b,w,challenge,z):
    assert name=='responseT' and w is source and n==4 and b==1
    z.fill(challenge[0])
def submit(l,model):
    proc=opening(source,b'claim',b'parts',False)
    next(proc)
    yield
    try:next(proc)
    except StopIteration as done:saved.append(done.value)
    else:raise AssertionError('extra pause')
def rx(n):
    b=next(inp)
    assert n==len(b)
    return b
def tx(*seq):out.append(b''.join(seq))
class Buffer(np.ndarray):
    def cpu(self):return self
    def numpy(self):return np.asarray(self)
def array(*shape):return np.empty(shape,dtype='i4').view(Buffer)
d=SimpleNamespace(launch=dispatch,upload=lambda b:b)
M,B,S,D=2,4,4,8
source=object()
sync=lambda:0
pending=None
paused=0
exec(compile(ast.Module([tasks[name] for name in ('opening','prove','drain')],[]),'dialog','exec'))
for count in (1,2,7):
    items=[item for j in range(count) for item in (b'Z',bytes([1+j])*(M*B*31))]
    inp=iter(items+[b'P',struct.pack('<Q',5),b'proof'])
    saved,out=[],[]
    prove(0,None)
    assert out[0]==b'Oclaimparts' and len(out)==2 and not saved
    assert pending is not None
    try:prove(1,None)
    except AssertionError:pass
    else:raise AssertionError('could overwrite pending')
    drain()
    assert pending is None and next(inp,None) is None
    assert saved==[(b'proof',[[i,i] for i in range(1,count+1)])]
    for j,a in enumerate(out[1:]):assert np.all(np.frombuffer(a,'i4')==1+j)
    print('preserved',count,'responses, rejected overwrite, drained one proof')
