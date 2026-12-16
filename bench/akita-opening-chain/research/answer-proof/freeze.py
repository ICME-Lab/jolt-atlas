"""Render prompts again and bind every reference token, including any terminator."""
from pathlib import Path
from hashlib import sha256
import csv, json, sys
import pyarrow.parquet as pq
import numpy as np
from transformers import AutoTokenizer

root, source, result, scratch = map(Path, sys.argv[1:])
tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
def sha(b): return sha256(b).hexdigest()
def tokens(x): return sha(np.array(x, '<i4'))
assert sha((result/'panel.csv').read_bytes())=='03f42155e08d05071c4584460bf5605ce756fe2c59de2c3df047fbeed069f2cb'
rows = pq.read_table(source/'test.parquet').to_pylist()
tasks = []
for j,r in enumerate(sorted(rows, key=lambda x: sha(x['question'].encode()))[256:],256):
    truth = int(r['answer'].split('#### ')[-1].replace(',',''))
    msg = r['question']+'\nPlease reason step by step, and put your final answer within \\boxed{}.'
    prompt = tok.apply_chat_template([{'role':'user','content':msg}], tokenize=False,
                                      add_generation_prompt=True, enable_thinking=False)
    tasks.append((j,sha(r['question'].encode()),truth,tok.encode(prompt,add_special_tokens=False)))
tasks.sort(key=lambda x:(len(x[-1]),x[0]))
key = sha(json.dumps(tasks).encode())
assert key=='eca272df8e3cec914fb3ce26759c9a40083472587132bf51d2d79575f84d20ae'
refs = Path(__file__).resolve().parents[2]/'results/quality-confirm/items.csv'
answers = {int(x['item']):x for x in csv.DictReader(refs.open()) if x['mode']=='base'}
assert len(answers)==len(tasks)==1063
data = {}
for start in range(0,len(tasks),16):
    digest, tag, seqs, _ = json.loads((source/f'base-{start}.json').read_text())
    assert digest==key and tag=='base'
    for (j,h,_,p),s in zip(tasks[start:start+16],seqs,strict=True):
        r = answers[j]
        assert h==r['question_sha256'] and tokens(s)==r['token_sha256']
        assert len(p)==int(r['prompt']) and len(s)==int(r['generated']) and len(s)
        data[j] = p,s
samples,manifest = [],[]
for i,r in enumerate(csv.DictReader((result/'panel.csv').open())):
    j = int(r['item'])
    a = answers[j]
    assert int(r['index'])==i and r['question_sha256']==a['question_sha256']
    p,s = data[j]
    samples.append((j,p,s))
    manifest.append(dict(index=i,item=j,prompt=len(p),response=len(s),inputs=len(p)+len(s)-1,
                         stop=int(a['stop']),correct=int(a['correct']),prompt_sha256=tokens(p),
                         response_sha256=tokens(s),input_sha256=tokens((p+s)[:-1])))
assert len(samples)==len({x[0] for x in samples})==64
(scratch/'fixed.json').write_text(json.dumps(samples))
with (result/'fixed.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=manifest[0],lineterminator='\n')
    w.writeheader()
    w.writerows(manifest)
print(sha((scratch/'fixed.json').read_bytes()),sha((result/'fixed.csv').read_bytes()))
print({k:sum(x[k] for x in manifest) for k in ['prompt','response','inputs','stop','correct']},
      np.percentile([x['inputs'] for x in manifest],[0,25,50,75,100]))
