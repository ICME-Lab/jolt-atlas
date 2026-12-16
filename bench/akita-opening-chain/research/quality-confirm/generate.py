"""E03049. Unseen problem hashes, common forward noise, all six fixed alternatives."""
from pathlib import Path
import gc, json, sys
import pyarrow.parquet as pq
import numpy as np
import mlx.core as mx

folder=Path(__file__).resolve().parents[1]
for sibling in ('unit-reasoning','common-quality','sink-quality'):
    sys.path.insert(0,str(folder/sibling))
import rollout as g
from rollout import work, out, z, sha, run, write, uc
import normalize as cm
sys.argv.insert(1,'rollout')
import policy
from compare import report

arms=('base','g26','sink128','r20','r20sink','group17p10','q10')
# Preserve the sorted hash index used by the random counter.
rows=pq.read_table(g.file).to_pylist()
rows.sort(key=lambda r:sha(r['question'].encode()))
tasks=[]
for j,r in enumerate(rows[256:],256):
    truth=int(r['answer'].split('#### ')[-1].replace(',',''))
    msg=r['question']+'\nPlease reason step by step, and put your final answer within \\boxed{}.'
    prompt=run.tok.apply_chat_template([{'role':'user','content':msg}],tokenize=False,
                      add_generation_prompt=True,enable_thinking=False)
    ids=run.tok.encode(prompt,add_special_tokens=False)
    tasks.append((j,sha(r['question'].encode()),truth,ids))
tasks.sort(key=lambda x:(len(x[-1]),x[0]))
assert len({t[1] for t in tasks})==len(tasks)
key=sha(json.dumps(tasks).encode())
assert sorted(t[0] for t in tasks)==list(range(256,1319))
assert {t[1] for t in tasks}.isdisjoint(r['question_sha256'] for r in uc.read('unit-reasoning/items.csv'))
print('tasks',key,len(tasks),min(len(t[-1]) for t in tasks),max(len(t[-1]) for t in tasks),flush=True)
# Count a physical gap before the plateau extension indexes a table.
def typed(m,l,q,k,v,mask,H):
    s=z.qwen.dot(q,k,wide=True)
    hi=mx.max(mx.where(mask,s,-(1<<62)),axis=-1,keepdims=True)
    d=mx.where(mask,hi-s,0)
    m.logs.append(mx.max(d.reshape(H,16,q.shape[1],k.shape[1]),axis=(1,3)))
    ix=mx.minimum(d,m.width_code-1).astype(mx.int32)+mx.tile(m.base[l],(H,1,1))
    weights=mx.where(mask,m.exp[ix],0)
    mass=mx.sum(weights.astype(mx.int64),axis=-1,keepdims=True)
    num=z.qwen.dot(weights,v.transpose(0,2,1),wide=True)
    extra=z.att.adjust(mass)
    anchor=mx.repeat(v[:,-q.shape[1]:,:],m.heads//m.groups,axis=0)
    return z.qwen.divide(num+extra*anchor,mass+extra)
g.typed=typed
original=g.batched

def collect(m,inputs,cache,start,skip,rope):
    m.skips=skip
    y=original(m,inputs,cache,start,skip,rope)
    m.skips=None
    logs=m.counters if isinstance(m,cm.Projected) else m.logs
    assert len(logs)==28
    peak=mx.max(mx.stack(logs),axis=0)
    mx.async_eval(peak,y)
    peaks.append(peak)
    logs.clear()
    return y

def build(tag):
    g.batched=original if tag in ('q10','base') else collect
    if tag in ('r20','r20sink'):
        m,fresh,table=cm.make(tag)
        m.inspect=False
        assert sha(table)=='06cf5d742eeced84c544adc7de9af9fc9edefeefb221c74fa3855df5ff94ec94'
    elif tag in ('g26','sink128'):
        m,fresh,_=policy.selected('full' if tag=='g26' else tag)
        m.phase_name='rollout'
    else:
        m,fresh=g.build(tag)
        if tag=='group17p10':m.logs=[]
    return m,fresh

def record(tag,group,m,fresh,path,check):
    peaks.clear()
    seqs=g.rollout(tag,m,fresh,group,check)
    if tag in ('q10','base'):
        assert not peaks
        gaps=[None]*len(group)
    else:
        raw=np.concatenate([np.array(a) for a in peaks],axis=1)
        length=max(len(t[-1]) for t in group)
        assert raw.shape==(len(group),length+len(peaks)-1)
        gaps=[int(row[length-len(t[-1]):length+len(seq)-1].max())
              for t,seq,row in zip(group,seqs,raw,strict=True)]
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps([key,tag,seqs,gaps]))
    tmp.replace(path)

peaks=[]
done={}
for tag in arms:
    outputs,gaps=[],[]
    m=fresh=None
    for start in range(0,len(tasks),g.batch):
        group=tasks[start:start+g.batch]
        path=work/f'{tag}-{start}.json'
        if not path.exists():
            if m is None:m,fresh=build(tag)
            record(tag,group,m,fresh,path,start in (0,1056))
            print(tag,start+len(group),flush=True)
        sign,kind,x,p=json.loads(path.read_text())
        assert sign==key and tag==kind and len(x)==len(p)==len(group)
        outputs.extend(x)
        gaps.extend(p)
    if tag=='base':reference=outputs
    rows=g.stats(tag,tasks,outputs,reference)
    for row,gap in zip(rows,gaps,strict=True):
        row.update(gap=gap,overflow=int(gap is not None and gap>=131072))
        row['eligible']=row['correct']*(1-row['overflow'])
    done[tag]=rows
    write(out/'items.csv',[r for rs in done.values() for r in rs])
    print(tag,{k:sum(r[k] for r in rows) for k in ('stop','boxed','correct','overflow','eligible','generated')},flush=True)
    del m,fresh
    peaks.clear()
    gc.collect()
    mx.clear_cache()
    report(out)
