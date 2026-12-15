"""Run the new collection kernel and all 17 rounds on the host with controlled factors."""
from pathlib import Path
import ctypes as ct,json,sys,numpy as np,torch
import tempfile
import h100,trace,sweep,joint as j,dense as d
from joint import r,H,sub,mul,add,scale,ONE,ZERO
if not __debug__:raise RuntimeError("assertions required")
L=24
N=1<<17
pin=bytes.fromhex(json.loads(Path('reuse.json').read_text())['pin'])
j.begin(pin)
lib=ct.CDLL(sys.argv[1])
ptr=ct.c_void_p
def addr(v):return ptr(v.ctypes.data) if v is not None else ptr()
def field(v):return np.array(v,dtype='<u8')
def gpu(v):return torch.from_numpy(field(v).view('<i8'))
def read(v):return tuple(map(int,v))
p=h100.Parameters.read('policy.txt')
store=h100.Store(p)
assert len(trace.plan(store))==433
ref=trace.IntegerModel(p,None,'cpu')
assert ref.tables.cos.flatten().tolist()==j.trig()[0] and ref.tables.sin.flatten().tolist()==j.trig()[1]
assert len(trace.inputs()[1])==24 and Path('model.ptx').read_text().count('.visible .entry')==22
c,s=map(lambda x:np.array(x,dtype='<i8'),j.trig())
time,lo,hi=r.eq(j.oldtime),r.eq(j.oldrow[:7]),r.eq(j.oldrow[7:])
v=np.zeros((50,N,2),dtype='<u8')
parts=np.zeros((48,N,2),dtype='<u8')
last=np.zeros((24,128,2),dtype='<u8')
rng=np.random.default_rng(246)
cells=0
def check(mode,k,n,ny,start,indices=None):
    global cells
    bound=1<<32 if mode in (1,2) else 1<<40
    z=rng.integers(-bound,bound,(n,ny),dtype='<i8')
    if k:z[0,:4]=[-(1<<(k-1))-1,-(1<<(k-1)),(1<<(k-1))-1,1<<(k-1)]
    t=1<<((28 if mode else 17)-k) if k else 1
    inv=pow(t,-1,r.P)
    tags=r.elements(b'host24'+bytes([start]),(ny+1023)//1024)
    idx=None
    if indices:
        ptrs=[sum(x<a for x,b in indices) for a in range(25)]
        idx=np.array(ptrs+[b for x,b in indices],dtype='<i4')
    inputs=[idx,c,s,field(time),field(lo),field(hi),field(tags),field([j.pole,(inv,0)]),v,parts,last]
    lib.host17(addr(z),n,ny,k,mode,start,*map(addr,inputs))
    for row in range(n):
        a,b=indices[row] if indices else ((row,0) if mode==3 else divmod(row,1024))
        slot=start+a
        values=z[row]
        if mode in (1,2):
            layer=next(i for i,k0 in enumerate(p.layers) if k0.rp==int(mode==1))
            shifted=ref._rotary(torch.from_numpy(values[None,:]),layer,b)[0].tolist()
        else:shifted=values.tolist()
        raw=[ZERO]*128
        den=[ZERO]*128
        corr=[ZERO]*128
        for q,x in enumerate(values):
            h,g=divmod(q,128)
            w=mul(hi[h%8],tags[h//8])
            raw[g]=add(raw[g],scale(w,int(x)*(4096 if mode==2 else 1)))
            if mode==3:continue
            half=1<<(k-1)
            key,rem=divmod(t*(shifted[q]+half),N)
            Y=mul(w,mul(lo[g],time[b]))
            den[g]=add(den[g],mul(Y,scale(sub(j.pole,(rem,0)),inv)))
            corr[g]=add(corr[g],mul(Y,sub(scale(add(j.pole,(N*key,0)),inv),(half,0))))
        at=slice(128*b,128*b+128)
        if mode==3:assert np.array_equal(field(raw),last[slot])
        else:
            assert np.array_equal(field(raw),v[slot+24*(mode==1),at])
            assert np.array_equal(field(den),parts[slot,at])
            assert np.array_equal(field(corr),parts[slot+24,at])
        cells+=ny
check(0,12,2,128,0)
check(1,26,2,5120,2)
check(2,23,1,1024,4)
check(0,10,2,16384,5)
check(0,14,4,8192,7,[(1,61),(1,510),(2,908),(5,1023)])
check(0,17,1,5120,18)
check(0,12,23,128,0,[(i,300+i) for i in range(23)])
check(3,0,1,202048,23)
print('host coordinates',cells,'checked all per-channel sums, normalized keys, signs and slots')
def summation(a):return tuple(int(sum(map(int,col)))%r.P for col in a.T)
inputs=[]
for slot in range(24):
    inputs.append([summation(parts[slot]),summation(parts[slot+L]),r.dot(lo,[read(x) for x in last[slot]])])
v[23]=np.tile(last[23],(1024,1))
# Drive the same sweep.before and proof reader with native arithmetic for full-size folds.
def launch(name,blocks,groups,a,n,count,tmp,out):
    assert name=='messages17' and groups==24
    if n:lib.sum17(ptr(a.data_ptr()),n,ptr(tmpout.data_ptr()))
    else:out.copy_(tmpout)
def step(a,b,n,u):
    value=field([u])
    lib.fold17(ptr(a.data_ptr()),ptr(b.data_ptr()),n,addr(value))
    return b,a
@torch.inference_mode()
def test_capture(store):
    for name in ['trace.json','layers.csv']:(d.result/name).write_text('control')
    tensor=torch.from_numpy(v.view('<i8').reshape(-1,2))
    assert tensor.is_inference()
    return tensor,inputs
def inverse(a):
    x,y=a
    return scale((x,-y),pow((x*x-2*y*y)%r.P,-1,r.P))
with tempfile.TemporaryDirectory() as sandbox:
    root=Path(sandbox)
    d.result=root
    trace.capture=test_capture
    sweep.fixed.memory=lambda:{}
    d.gpu_e=gpu
    tmpout=torch.empty((72,2),dtype=torch.int64)
    d.alloc=lambda n:torch.empty((n,2),dtype=torch.int64)
    d.launch=launch
    d.step=step
    claims=sweep.before(store,pin)
    assert len(trace.plan(store))==433
    print("native full shape sweep confirmed")
    # Complete a consistent model interface with a controlled constant polynomial per round.
    record=dict(anchors=claims,rounds=[],model=r.elements(b'model',373))
    ds=[r.digest(i,[x]) for i,x in enumerate(claims)]
    state=r.bind(r.domain(0),ds)
    cur=claims
    for i in range(20):
        half=[scale(x,(r.P+1)//2) for x in cur]
        msgs=[[v,v,v] for v in half]
        record['rounds'].append(msgs)
        state=j.group(state,msgs)
        cur=half
    point_state,point=j.old.point(r.prepare(record))
    assert point_state==state
    end=r.combine(0,record['model'])
    values=b''
    for before,target in zip(claims,cur,strict=True):
        reads=[ZERO]*51+[mul(target,inverse(end[51]))]
        values+=r.little([before]+reads)
    (root/'pin.txt').write_text(pin.hex()+'\n')
    (root/'boundaries.bin').write_bytes(values)
    (root/'rounds.json').write_text(json.dumps(record))
    (root/'proof.bin').write_bytes(bytes(78800))
    packet,witness=next(j.build(root))
    at=4+17*32+18*j.path_bytes(0)
    changed=packet[:at]+bytes([packet[at]^1])+packet[at+1:]
    st,proof=j.parse(pin,0,packet,witness)
    other,data=j.parse(pin,0,changed,witness)
    assert data==proof and other[:32]!=st[:32] and other[32:512]!=st[32:512]
    print("constant columns preserve the arithmetic but change the Akita statement")
    record['rounds']=[]
    state=r.bind(r.domain(0),ds)
    cur=claims
    for i in range(20):
        terms=r.elements(b'nonconstant'+bytes([i]),24)
        msgs=[[sub(x,t),t,sub(scale(t,3),x)] for x,t in zip(cur,terms,strict=True)]
        record['rounds'].append(msgs)
        state=j.group(state,msgs)
        cur=[r.evaluate(m,r.draw(state)) for m in msgs]
    point_state,point=j.old.point(r.prepare(record))
    assert point_state==state
    raw=b''.join(r.little([x]+[ZERO]*51+[mul(y,inverse(end[51]))]) for x,y in zip(claims,cur,strict=True))
    (root/'boundaries.bin').write_bytes(raw)
    (root/'rounds.json').write_text(json.dumps(record))
    report=j.audit(root)
    assert report['sizes']==[92196]*16+[90948]*8
    expected=j.old.to_statement(state,point,record['model'])
    assert all(j.parse(pin,s,*args)==(expected,bytes(78800)) for s,args in enumerate(j.build(root)))
    print('reconstructed',report['slots'],'client statements, rejected',report['negative'],'mutations')
    print('packet sizes',sorted(set(report['sizes'])),'external',report['external_bytes'],'dummy proof bytes',78800)
