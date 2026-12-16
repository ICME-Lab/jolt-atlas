"""I0463. Local normalization tests on fixed Q10 residuals."""
from pathlib import Path
import csv, ctypes as C, hashlib, math, sys
import numpy as np

folder=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(folder/'attention'))
from measure import tensor

root,weights,lib,out=map(Path,sys.argv[1:])
out.mkdir(exist_ok=True)
fn=C.CDLL(str(lib.resolve())).crossing
fn.restype=None
fn.argtypes=[C.c_int,C.c_int]+[np.ctypeslib.ndpointer(dtype=np.int64,flags=['C_CONTIGUOUS'])]*5

def records(name):
    with (folder.parents[0]/'results'/name).open() as f:return list(csv.DictReader(f))

def write(name,rows):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def validate():
    pins={int(a['layer']):a for a in records('virtual-mlp/diagonal.csv')
          if a['gate']=='16' and a['h']=='6' and a['up']=='20'}
    pre=np.fromfile(weights/'pre','<i4').reshape(28,1024)
    assert pre.min()==0 and pre.max()==3
    files=['pre','pg','pu','g','u','d']
    withs=[(weights/k).open('rb') for k in files]
    for i in range(28):
        h=hashlib.sha256()
        for k,f in zip(files,withs):
            size=(weights/k).stat().st_size//28
            h.update(f.read(size))
        assert h.hexdigest()==pins[i]['sha256']
    for f in withs:f.close()
    return np.concatenate([1<<pre.astype('i8'),np.ones((28,1),'i8')],axis=1)

def scan():
    table={(r['case'],int(r['step'])):r for r in records('normal/residual.csv')}
    cs=validate()
    data=[]
    for name in dict.fromkeys(k[0] for k in table):
        source=root/name if name.startswith('p') else root/'pnext'/name
        buf=np.memmap(source/'hints',dtype='<i2',mode='r')
        n=int(table[name,0]['T'])
        size=n*1024
        x=buf[:size].astype('i8').reshape(n,1024)
        stream=buf[size:]
        prev=np.zeros((n,1025),'i8')
        for i,c in enumerate(cs):
            for _ in range(4):_,stream,_=tensor(stream,size)
            delta,stream,_=tensor(stream,size)
            x+=delta
            ref=table[name,2*i+1]
            e=4*(x*x).sum(axis=1)+4295
            q=np.fromiter(map(math.isqrt,e),dtype='i8')
            assert [q.min(),q.max(),max(abs(x.max()),abs(x.min())),int((e.max()-4295)//4)]==[
                int(ref[k]) for k in ['Hmin','Hmax','Xmax','Smax']]
            src=np.concatenate([4096*x,np.full((n,1),134218,'i8')],axis=1)
            real=2**12*x/np.sqrt(e[:,None])
            v16=(x*((1<<28)//(1+q))[:,None]*c[:-1]+32768)>>16
            info=np.zeros((n,5),'i8')
            info[:,0]=q+1
            zero=np.zeros_like(src)
            if i:prev[:,(c!=1)|(cs[i-1]!=1)]=0
            prev[:,-1]=0
            for mode in ['v16','linear','curve','previous']:
                if mode=='v16':
                    h=v16
                else:
                    row=np.empty_like(src)
                    fn(int(mode!='linear'),n,src,c,prev if mode=='previous' else zero,row,info)
                    h=row[:,:-1]
                    if mode=='previous':prev=row
                z=h/c[:-1]
                err=(z-real)/64
                first,other=err[:1],err[1:]
                data.append(dict(case=name,n=n,layer=i,mode=mode,
                      d_min=info[:,0].min(),d_max=info[:,0].max(),
                      high=info[:,4].sum(),no_high=np.count_nonzero(info[:,4]==0),
                      clamps=np.count_nonzero(info[:,2]==1025),
                      pivot_width_one=np.count_nonzero(info[:,3]==1) if mode!='v16' else 0,
                      peak_pivot=info[:,3].max(),peak_h=abs(h).max(),
                      err2=np.sum(err**2),first2=np.sum(first**2),other2=np.sum(other**2),
                      err1=err.sum(),peak_error=abs(err).max(),changed=np.count_nonzero(h!=v16),
                      h_sha256=hashlib.sha256(h.astype('<i2').tobytes()).hexdigest()))
            delta,stream,_=tensor(stream,size)
            x+=delta
        assert len(stream)==int(ref['R'])*(1 if name=='pmax' else 2)
        print(name,n,flush=True)
    return data

def summary(rows):
    result=[]
    for lo,hi in [(0,28),(0,3),(3,12),(12,25),(25,28)]+[(i,i+1) for i in range(28)]:
        for mode in ['v16','linear','curve','previous']:
            part=[a for a in rows if a['mode']==mode and lo<=a['layer']<hi]
            def total(k):return sum(r[k] for r in part)
            n=total('n')
            cells=n*1024
            result.append(dict(begin=lo,end=hi,mode=mode,rows=n,
                rms=math.sqrt(total('err2')/cells),bias=total('err1')/cells,
                first_rms=math.sqrt(total('first2')/(1024*len(part))),
                rest_rms=math.sqrt(total('other2')/(1024*(n-len(part)))),
                peak=max(a['peak_error'] for a in part),diff=total('changed')/cells,
                high_fraction=total('high')/cells,no_high=total('no_high'),
                clamps=total('clamps'),pivot_width_one=total('pivot_width_one'),
                d_min=min(a['d_min'] for a in part),d_max=max(a['d_max'] for a in part)))
    return result

rows=scan()
write('layers.csv',rows)
write('summary.csv',summary(rows))
