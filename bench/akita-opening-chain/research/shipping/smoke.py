"""Compare a few transparent smoke-test inputs. These are not a quality benchmark."""
from pathlib import Path
import json, os, subprocess, sys
os.environ['HF_HUB_OFFLINE']='1'
import numpy as np
import mlx.core as mx
from mlx_lm.utils import load_model
from tokenizers import Tokenizer
bf,integer,exe,d=map(Path,sys.argv[1:])
model,_=load_model(bf)
t=Tokenizer.from_file(str(bf/'tokenizer.json'))
rows=[]
args=[exe,'infer',integer]
for i,(prompt,answer) in enumerate([
 ('What is 2 + 2? Answer with just the number.','4'),
 ('What is the capital of France? Answer in one word.','Paris'),
 ('Say hello.','Hello!'),
 ('Write the word cat and nothing else.','cat'),
 ('What is 1+1?','2'),
 ('Return only the result of 2+2.','4')]):
    p=f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    a=dict(prompt=t.encode(p).ids,response=t.encode(answer+"<|im_end|>").ids,limit=8,policy='greedy')
    r=d/str(i)
    r.write_text(json.dumps(a)+'\n')
    args.append(r)
    x=a['prompt']+a['response'][:-1]
    y=model(mx.array([x]))[0,-len(a['response']):].astype(mx.float32)
    logits=np.array(y)
    ids=(-logits).argsort(kind='stable')[:,:3]
    rows.append(dict(question=prompt,target=answer,bf16=ids[:,0].tolist(),bf16_first=ids[0].tolist(),logits=logits[0,ids[0]].tolist(),request=a))
for row,v in zip(rows,subprocess.check_output(args).splitlines(),strict=True):
    out=json.loads(v)
    row.update(once24=out['report']['predictions'],first=out['leaders'][0][:3])
    print(row['question'],row['bf16_first'],row['first'],row['bf16'],row['once24'],out['report']['generated'])
(d/'examples.json').write_text(json.dumps(rows,indent=2)+'\n')
