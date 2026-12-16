"""Paired Qwen3 tests. All weights are derived from one local BF16 checkpoint."""
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

here = Path(__file__).resolve()
bench = here.parents[3]
sys.path[:0] = [str(bench),str(here.parents[1]/"digit-budget")]
import qwen_fixed as qwen
from qwen_precision_sweep import Model, Precision, evaluate
from screen import convert, original, tensors, write, q10
from axes import grid

root,corpus,work,out = map(Path,sys.argv[1:])
allocate = convert(work.parent/"digit-budget")
mx.set_default_device(mx.gpu)
tok = AutoTokenizer.from_pretrained(root,local_files_only=True)
assert hashlib.sha256(corpus.read_bytes()).hexdigest()=="5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
with (root/"model.safetensors").open("rb") as f:
    assert hashlib.file_digest(f,"sha256").hexdigest()==original
tokens = tok.encode("".join(pq.read_table(corpus,columns=["text"])["text"].to_pylist()),
                    add_special_tokens=False,verbose=False)
assert hashlib.sha256(np.array(tokens,"<i4")).hexdigest()=="999e4053bac19f6b028e6615fbb8a9f29c6b6ebc1f91a7da9e5c7f401fb784e7"
windows = [(88000+8000*i,512<<(i%3)) for i in range(24)]
modes = {
    # arithmetic, projection grid, gate grid, radix, block width
    "base":("bf",0,0,0,0), "q10":("compact",10,10,0,0),
    "mixed":("compact",12,10,0,0), "q12":("compact",12,12,0,0),
    "bf_q10":("bf",10,10,0,0), "bf_mixed":("bf",12,10,0,0),
    "cap24":("compact",12,12,24,256), "cap20":("compact",10,10,20,512),
    "q8":("compact",8,8,0,0), "fine_q10":("fine",10,10,0,0),
    "fine_mixed":("fine",12,10,0,0)}
short = [
    ("sum","Answer only with the number. What is 17 plus 25?","42"),
    ("product","A tray holds 7 rows of 8 marbles. Return only the number of marbles.","56"),
    ("balance","I had 53 cards. I gave 19 away and received 6 more. Reply with only the final number.","40"),
    ("ja","青い箱には赤い玉が8個、白い玉が5個あります。玉は全部で何個ですか。数字だけで答えてください。","13"),
    ("code","What does Python print? Reply only with the output.\nprint(sum(range(2, 11, 3)))","15"),
    ("sort","Sort these integers from low to high. Reply with digits and commas only, no spaces. 7,11,3,2","2,3,7,11"),
    ("logic","All glips are green. Nia is a glip. Is Nia green? Reply only Yes or No.","Yes"),
    ("extract","The packing slip says item: mug, code: KT-391, batch: 82. Return only the code.","KT-391")]
tasks = []
for key,text,expected in short:
    prompt = tok.apply_chat_template([{"role":"user","content":text}], tokenize=False,
                                     add_generation_prompt=True,enable_thinking=False)
    tasks.append((key,tok.encode(prompt,add_special_tokens=False),expected))
tasks.extend((k,ids,t) for k,ids,_,t in qwen.examples(tok,[1024,4096],False) if k.startswith("retrieval"))
assert len(tasks)==10
meta = dict(checkpoint=root.name,device=mx.device_info()["device_name"],
            versions={k:version(k) for k in ("mlx","mlx-lm","numpy","pyarrow","transformers")},
            prompt_digest=hashlib.sha256(json.dumps(tasks).encode()).hexdigest(),modes=modes)
if __name__=="__main__":
    (out/"context.json").write_text(json.dumps(meta,indent=2)+"\n")


class Integer(Model):
    def linear(self,x,name):
        shift = self.q if name.endswith("_proj") else self.bits
        return qwen.dot(x[None],self.weights[name+".weight"][None],shift)[0]


def build(name):
    kind,q,gate,b,m = modes[name]
    if kind=="bf":
        model,_ = qwen.load(str(root))
        assert model.model.embed_tokens.weight.dtype==mx.bfloat16
        def forward(ids,cache,n):
            x = model.model(mx.array(ids)[None],cache=cache)
            y = model.model.embed_tokens.as_linear(x[:,-n:])[0].astype(mx.float32) if n else None
            mx.eval(x if y is None else y,*(a for kv in cache for a in (kv.keys,kv.values)))
            return y
        fresh = lambda: qwen.make_prompt_cache(model)
    else:
        model = Integer(root,4160,tensor_bits=10,projection_bits=gate)
        model.q = q
        if kind=="compact":
            model.configure(Precision(norm=14,exp=7,exp_stride=4,rope=4,gate=4))
            model.exp = mx.minimum(model.exp,127)
        else:
            model.configure(Precision())
        forward = model
        fresh = lambda: [qwen.KVCache() for _ in range(model.layers)]
    if not q:
        return forward,fresh,original
    sha = hashlib.sha256()
    for layer,op,key,raw in tensors(root):
        bits = gate if op=="mlp.gate_proj" else q
        z = allocate(raw,bits,b,m)[0] if b else grid(raw,bits)
        sha.update(z)
        if kind=="bf":
            target = model.model.layers[layer]
            for part in op.split("."):
                target = getattr(target,part)
            values = np.ldexp(z.astype(np.float32),-bits)
            assert not (values.view("<u4")&65535).any()
            target.weight = mx.array(values).astype(mx.bfloat16)
            mx.eval(target.weight)
        else:
            model.weights[key] = mx.array(z)
            mx.eval(model.weights[key])
    if q==gate==10 and not b:
        assert sha.hexdigest()==q10
    if name=="q10" and __name__=="__main__":
        old = json.loads((bench/"runs/qwen3-int8-scale-accuracy.json").read_text())["holdout"]["q10"]["windows"]
        repeat = evaluate(model,tokens,(54000,76000),(1024,2048,4096))
        assert len(old)==len(repeat)==6
        for x,y in zip(old,repeat,strict=True):
            assert (x["offset"],x["context"],x["top1"])==(y["offset"],y["context"],y["top1"])
            assert abs(x["nll"]-y["nll"])<0.00001
        (out/"replay.json").write_text(json.dumps(dict(matched=768,correct=sum(x["correct"] for x in repeat),
            max_delta_nll=max(abs(x["nll"]-y["nll"]) for x,y in zip(old,repeat))),indent=2)+"\n")
        print("Q10 historical replay passed",flush=True)
    return forward,fresh,sha.hexdigest()


def prefill(forward,cache,ids,n):
    for i in range(0,len(ids),128):
        chunk = ids[i:i+128]
        r = forward(chunk,cache,n if i+128>=len(ids) else 0)
    return r


def score(forward,fresh,name,offset,length):
    ids = tokens[offset:offset+length+1]
    assert len(ids)==length+1
    y = prefill(forward,fresh(),ids[:-1],128)
    logp = y - mx.logsumexp(y,axis=1,keepdims=True)
    loss = -logp[mx.arange(128),mx.array(ids[-128:])]
    pred = mx.argmax(y,axis=1)
    f = work/f"ref-{offset}.npy"
    if name=="base":
        np.save(f,np.array(logp))
    ref = mx.array(np.load(f))
    kl = mx.sum(mx.exp(ref)*(ref-logp),axis=1)
    first = mx.argmax(ref,axis=1)
    top = mx.topk(ref,k=2,axis=1)
    gap = mx.abs(top[:,0]-top[:,1])
    mx.eval(loss,pred,kl,first,gap)
    loss,pred,kl,first,gap = map(np.array,(loss,pred,kl,first,gap))
    assert np.isfinite(loss+kl).all() and kl.min()>-1e-4
    wrong = pred!=first
    return dict(mode=name,offset=offset,length=length,n=128,nll=loss.astype(float).mean(),
                correct=int((pred==ids[-128:]).sum()),kl=kl.astype(float).mean(),
                max_kl=float(kl.max()),changed=int(wrong.sum()),strong=int((gap>=1).sum()),
                strong_changed=int((wrong&(gap>=1)).sum()),
                prediction_sha256=hashlib.sha256(pred.astype("<i4")).hexdigest())


def generate(forward,fresh,name,key,ids,target):
    cache = fresh()
    y = prefill(forward,cache,ids,1)
    answer = []
    for i in range(64):
        j = int(mx.argmax(y[0]).item())
        stopped = j in {151643,151645}
        if stopped:
            break
        answer.append(j)
        if i<63:
            y = forward([j],cache,1)
    text = tok.decode(answer,skip_special_tokens=False).strip()
    repeated = len({tuple(answer[i:i+8]) for i in range(len(answer)-7)})<max(0,len(answer)-7)
    return dict(mode=name,task=key,input_tokens=len(ids),expected=target,text=text,
                generated=len(answer)+int(stopped),truncated=not stopped,repeated8=repeated,
                exact=stopped and text==target)


def run(name):
    f = work/(name+".json")
    if not f.exists():
        forward,fresh,digest = build(name)
        print(name,digest,flush=True)
        scores = []
        for i,win in enumerate(windows,1):
            scores.append(score(forward,fresh,name,*win))
            if i%6==0:
                print(name,i,flush=True)
        answers = [generate(forward,fresh,name,*t) for t in tasks]
        f.write_text(json.dumps([scores,answers,digest],ensure_ascii=False))
    return json.loads(f.read_text())


if __name__=="__main__":
    all_scores,all_answers,digests = [],[],[]
    for name in modes:
        scores,answers,digest = run(name)
        all_scores.extend(scores)
        all_answers.extend(answers)
        digests.append(dict(mode=name,sha256=digest))
        write(out/"windows.csv",all_scores)
        write(out/"weights.csv",digests)
        (out/"generation.json").write_text(json.dumps(all_answers,ensure_ascii=False,indent=2).replace("*",r"\u002a")+"\n")
        print("done",name,np.mean([s["nll"] for s in scores]),np.mean([s["kl"] for s in scores]),
              sum(s["correct"] for s in scores),sum(s["exact"] for s in answers),flush=True)
        gc.collect()
        mx.clear_cache()
