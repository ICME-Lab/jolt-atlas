"""I0519. Keep complete r20 histories and a separate paired generation screen."""
from pathlib import Path
import sys, csv, ctypes as ct, gc, json
import numpy as np
import mlx.core as mx
from metal import register, forward, boundaries

folder=Path(__file__).resolve().parents[1]
for sibling in ('unit-reasoning','common-quality','quality-confirm'):
    sys.path.insert(0,str(folder/sibling))
import rollout as g
from rollout import run,work,out,sha,write,uc
import normalize as cm
from compare import interval,upper,D
import pyarrow.parquet as pq

tag='rank_switch'
confirm=work.parent/'quality-confirm'
def read(name):return list(csv.DictReader((out.parent/name).open()))
source=Path(__file__).read_bytes()+Path(__file__).with_name('metal.py').read_bytes()
stamp=sha(source)
# Reuse the task selection and prompt exactly.
code=(folder/'quality-confirm/generate.py').read_text()
exec(code[code.index('rows=pq.'):code.index('# Count a physical')])
assert key=='eca272df8e3cec914fb3ce26759c9a40083472587132bf51d2d79575f84d20ae'
cpp=ct.CDLL(str(work.parent/'bounded-scale/norm.dylib')).forward
cpp.restype=None
cpp.argtypes=[ct.c_int]*3+[ct.c_void_p]*5
fields='energy x y hx hy dh numerator max_q initial_micro error_micro high_q low_q rank_rows dense_rows naf_rows index_bits forced xhigh yhigh xbreach ybreach dbreach'.split()
def build():
    m,fresh,table=cm.make('r20')
    assert sha(table)=='06cf5d742eeced84c544adc7de9af9fc9edefeefb221c74fa3855df5ff94ec94'
    m.inspect=False
    m.norm_audit=False
    m.norm_peaks=None
    m.slopes={}
    original=m.norm
    def norm(x,name):
        if name.endswith(('.q_norm','.k_norm')):return original(x,name)
        if name not in m.slopes:
            m.slopes[name]=register(m.weights[name+'.weight'])
        y,meta=forward(x,m.slopes[name])
        if m.norm_audit:
            mx.eval(x,y,meta)
            a,b,stat=np.array(x),np.empty(x.shape,'<i4'),np.array(meta)
            gain=np.array(m.slopes[name][0])
            cpp(6,16,len(a),gain.ctypes.data,a.ctypes.data,b.ctypes.data,m.prev.ctypes.data,m.info.ctypes.data)
            assert np.array_equal(np.array(y),b),name
            en=(a.astype(np.int64)**2).sum(1)
            assert np.array_equal(stat[:,0],en) and int(en.max())<=1<<56
            assert int(stat[:,1].max())<=1<<24
            m.visits+=1
        if m.norm_peaks is not None:m.norm_peaks.append(meta)
        return y
    m.norm=norm
    return m,fresh

def fixed(m,fresh):
    panel=(work.parent/'answer-proof/fixed.json').read_bytes()
    assert sha(panel)=='0d37d9075591d17a3be70bd4583e5e63c0386bf853fec6d78bbca31116ec80cc'
    before=[r for r in read('bounded-scale/items.csv') if r['rule']==tag]
    checked=[]
    m.norm_audit=True
    m.skips=0
    for j,((item,p,s),r) in enumerate(zip(json.loads(panel),before,strict=True)):
        assert int(r['item'])==item
        seq=(p+s)[:-1]
        n,t=len(s),len(seq)
        m.prev=np.zeros((t,1024),'<i4')
        m.info=np.zeros(len(fields),'<i8')
        m.visits=0
        logits=m(seq,fresh(),t)[-n:]
        lp=logits-mx.logsumexp(logits,axis=-1,keepdims=True)
        pred=mx.argmax(lp,axis=1)
        loss=-lp[mx.arange(n),mx.array(s)]
        gap=mx.max(mx.stack(m.counters))
        mx.eval(pred,loss,gap)
        h=sha(np.array(pred).astype('<i4'))
        assert h==r['pred_sha256'] and m.visits==57 and len(m.counters)==28
        assert int(gap.item())==int(r['gap'])
        assert all(i==int(r[k]) for k,i in zip(fields,m.info,strict=True))
        delta=abs(float(r['nll'])-np.array(loss).mean(dtype=float))
        assert delta<1e-7
        checked.append(dict(item=item,n=t,positions=n,stages=m.visits,values=57*t*1024,
                    energy=m.info[0],gap=gap.item(),nll_diff=delta,pred_sha256=h))
        m.counters.clear()
        if j%8==7:
            print('fixed',j+1,flush=True)
            mx.clear_cache()
            gc.collect()
    assert len(checked)==64 and len(m.slopes)==57
    write(out/'fixed.csv',checked)
    m.norm_audit=False
    m.skips=None

original=g.batched
peaks=[]
energy=[]
def collect(m,inputs,cache,start,skip,rope):
    m.skips=skip
    m.norm_peaks=[]
    y=original(m,inputs,cache,start,skip,rope)
    m.skips=None
    assert len(m.counters)==28 and len(m.norm_peaks)==57
    peak=mx.max(mx.stack(m.counters),axis=0)
    e=mx.max(mx.concatenate(m.norm_peaks,axis=0),axis=0)
    m.norm_peaks=None
    mx.async_eval(peak,e,y)
    peaks.append(peak)
    energy.append(e)
    m.counters.clear()
    return y

def cached(arm):
    seqs=[]
    rows=[r for r in read('quality-confirm/items.csv') if r['mode']==arm]
    for j in range(0,len(tasks),g.batch):
        path=work/f'{arm}-{j}.json'
        if not path.exists():path.symlink_to(confirm/path.name)
        sign,kind,ss,gaps=json.loads(path.read_text())
        assert sign==key and kind==arm
        for t,s,gap in zip(rows[j:j+g.batch],ss,gaps,strict=True):
            assert t['token_sha256']==sha(np.array(s,'<i4'))
            assert t['gap']==('' if gap is None else str(gap))
        seqs.extend(ss)
    assert len(seqs)==len(tasks)
    return seqs,rows

def run_batch(start,m,fresh):
    group=tasks[start:start+g.batch]
    path=work/f'{tag}-{start}.json'
    record=work/f'info-{start}.json'
    if not record.exists():
        peaks.clear()
        energy.clear()
        seqs=g.rollout(tag,m,fresh,group,start in (0,1056))
        raw=np.concatenate([np.array(a) for a in peaks],axis=1)
        e=np.stack([np.array(a) for a in energy]).max(0)
        assert int(e[0])<=1<<56 and int(e[1])<=1<<24
        n=max(len(t[-1]) for t in group)
        assert raw.shape==(len(group),n+len(peaks)-1)
        gaps=[int(a[n-len(t[-1]):n+len(s)-1].max()) for t,s,a in zip(group,seqs,raw,strict=True)]
        tmp=path.with_suffix('.part')
        tmp.write_text(json.dumps([key,tag,seqs,gaps]))
        tmp.replace(path)
        tmp.write_text(json.dumps([stamp,sha(path.read_bytes()),e.tolist()]))
        tmp.replace(record)
    src,b,info=json.loads(record.read_text())
    assert src==stamp and b==sha(path.read_bytes())
    sign,kind,x,p=json.loads(path.read_text())
    assert sign==key and kind==tag and len(x)==len(p)==len(group)
    return x,p,info

def compare(groups):
    summary=[]
    scores=[]
    for arm,group in groups.items():
        assert sorted(int(r['item']) for r in group)==list(range(256,1319))
        def total(k):return sum(int(r[k]) for r in group)
        summary.append(dict(mode=arm,n=len(group),**{k:total(k) for k in ('stop','correct','last','eligible','overflow','same')},
                        max_gap=max(int(r['gap'] or 0) for r in group)))
        for ref in ('base','r20'):
            if arm=='base' or arm==ref:continue
            for judge in ('correct','eligible','last','stop'):
                d=[int(x[judge])-int(y[judge]) for x,y in zip(group,groups[ref],strict=True)]
                n=len(d)
                w,l=d.count(1),d.count(-1)
                lo,hi=interval(n,w,l)
                r=dict(mode=arm,reference=ref,judge=judge,n=n,gain=w,loss=l,pp=(w-l)*100/n,lo=lo,hi=hi,d_upper='',u_lower='',joint_lower='')
                if judge=='eligible':
                    a=upper(n,w+l,1)
                    b=D-upper(w+l,l,49)
                    r.update(d_upper=a/D,u_lower=b/D,joint_lower=100*a*min(0,2*b-D)/D**2)
                    print(r,flush=True)
                scores.append(r)
    write(out/'summary.csv',summary)
    write(out/'quality.csv',scores)

if __name__=='__main__':
    boundaries()
    bf,base=cached('base')
    control,old=cached('r20')
    m,fresh=build()
    fixed(m,fresh)
    g.batched=collect
    outputs,gaps,stats=[],[],[]
    for start in range(0,len(tasks),g.batch):
        x,p,info=run_batch(start,m,fresh)
        outputs.extend(x)
        gaps.extend(p)
        stats.append(dict(start=start,n=len(p),energy=info[0],max_q=info[1],
                      top=info[2],multiplier=info[3],address=max(p)))
        print('complete',len(outputs),'gap',max(gaps),'energy',info[0],flush=True)
    group=g.stats(tag,tasks,outputs,bf)
    for row,gap in zip(group,gaps,strict=True):
        row.update(gap=gap,overflow=int(gap>=131072),eligible=int(gap<131072)*row['correct'])
    assert all(int(x['item'])==int(y['item'])==z['item'] for x,y,z in zip(base,old,group,strict=True))
    write(out/'batches.csv',stats)
    write(out/'items.csv',base+old+group)
    compare({'base':base,'r20':old,tag:group})
