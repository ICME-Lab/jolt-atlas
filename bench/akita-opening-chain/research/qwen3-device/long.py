"""Freeze separate greedy controls via the existing independent once24 Metal replay."""
from pathlib import Path
import hashlib, json, sys

if not __debug__: raise RuntimeError("enable assertions")
work=Path(sys.argv[3])
original=json.loads((work.parent/'qwen3-proof/p1001.json').read_bytes())
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'short-prefix'))
import generate as f
from generate import mx,BatchKVCache

assert len(original['prompt'])==24 and original['policy']=='greedy' and len(original['response'])==1001
prompts=[original['prompt'],[1]*24]
names=['fresh','constant']
responses=[[],[]]
m=f.build()
rope=m.rope_tables
cache=[BatchKVCache([0,0]) for _ in range(28)]
skip=mx.array([0,0])
inputs=mx.array(prompts)
def save(i):
    req=dict(prompt=prompts[i],response=responses[i],policy='greedy',limit=1001)
    data=json.dumps(req,separators=(',',':')).encode()+b'\n'
    path=work/(names[i]+'.json')
    assert not path.exists() or path.read_bytes()==data
    path.write_bytes(data)
    print(names[i],len(responses[i]),hashlib.sha256(data).hexdigest(),flush=True)

active={0,1}
start=0
for t in range(1001):
    y,e,peaks=f.forward(m,inputs,cache,start,skip,rope)
    selected=mx.argmax(y,axis=1)
    mx.eval(selected,e,peaks)
    assert int(e[5])==0
    ids=selected.tolist()
    for i in tuple(active):
        responses[i].append(ids[i])
        if t==1000 or ids[i] in (151643,151645):
            save(i)
            active.remove(i)
    if not active:break
    start+=inputs.shape[1]
    inputs=selected.astype(mx.int32).reshape(2,1)
    if t%100==99:print('complete',t+1,flush=True)
assert not active
