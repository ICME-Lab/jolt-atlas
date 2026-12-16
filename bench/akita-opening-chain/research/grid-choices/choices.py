"""Four answer orders, one paired observation per original ARC problem."""
import csv
import gc
import hashlib
import json
from pathlib import Path
import sys
import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"grid-quality"))
from run import build, tok, prefill, work, out, write

parts = {"Easy":"4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
         "Challenge":"62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"}
labels = "ABCD"
choices = [tok.encode(letter,add_special_tokens=False) for letter in labels]
assert all(len(ids)==1 for ids in choices)
cols = mx.array([ids[0] for ids in choices])
tasks = []
for part,digest in parts.items():
    path = work/(part+".parquet")
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    items = [q for q in pq.read_table(path).to_pylist()
             if q["choices"]["label"]==list(labels) and q["answerKey"] in labels]
    items.sort(key=lambda q:hashlib.sha256(q["id"].encode()).digest())
    assert len(set(q["id"] for q in items[:128]))==128
    for q in items[:128]:
        prompts = []
        for s in range(4):
            lines = [q["question"]]+[f"{c}. "+q["choices"]["text"][(k+s)%4] for k,c in enumerate(labels)]
            msg = "\n".join(lines+["Reply with just the letter A, B, C, or D."])
            prompt = tok.apply_chat_template([{"role":"user","content":msg}],tokenize=False,
                                             add_generation_prompt=True,enable_thinking=False)
            ids = tok.encode(prompt,add_special_tokens=False)
            assert len(ids)<4096
            prompts.append(ids)
        tasks.append((part,q["id"],labels.index(q["answerKey"]),prompts))
print("tasks",len(tasks),sum(len(p) for *_,ps in tasks for p in ps),
      hashlib.sha256(json.dumps(tasks).encode()).hexdigest(),flush=True)


def predict(name):
    forward,fresh,digest = build(name)
    print(name,digest,flush=True)
    checkpoint = work/(name+".jsonl")
    done = []
    if checkpoint.exists():
        done = [json.loads(s) for s in checkpoint.read_text().splitlines()]
    assert [(r["split"],r["id"],r["key"]) for r in done]==[t[:3] for t in tasks[:len(done)]]
    with checkpoint.open("a") as f:
        for part,key,truth,orders in tasks[len(done):]:
            raw,pick,mass = [],[],[]
            for i,prompt in enumerate(orders):
                logits = prefill(forward,fresh(),prompt,1)[0]
                score = logits[cols]
                mass.append(float(mx.exp(mx.logsumexp(score)-mx.logsumexp(logits)).item()))
                v = np.array(score,dtype=np.float64)
                assert np.isfinite(v).all()
                raw.append(np.roll(v,i))
                pick.append((int(v.argmax())+i)%4)
            means = np.mean(raw,axis=0)
            rec = dict(mode=name,split=part,id=key,key=truth,first=pick[0],
                       ensemble=int(means.argmax()),stable=int(len(set(pick))==1),
                       all4=int(all(i==truth for i in pick)),mean_mass=float(np.mean(mass)),
                       orders="".join(labels[i] for i in pick),
                       margin=float(means[truth]-np.delete(means,truth).max()),
                       tie=int((means==means.max()).sum()>1))
            done.append(rec)
            print(json.dumps(rec),file=f,flush=True)
            if len(done)%32==0:
                print(name,len(done),flush=True)
    return done


all_rows,stats,paired = [],[],[]
for name in ["base","q10","mixed","fine_mixed"]:
    batch = predict(name)
    gc.collect()
    mx.clear_cache()
    all_rows.extend(batch)
    write(out/"items.csv",all_rows)
    for part in parts:
        group = [r for r in batch if r["split"]==part]
        ref = [r for r in all_rows if r["mode"]=="base" and r["split"]==part]
        n = len(group)
        rec = dict(mode=name,split=part,n=n)
        for metric in ("first","ensemble"):
            rec[metric] = sum(r[metric]==r["key"] for r in group)
            rec[metric+"_changed"] = sum(r[metric]!=s[metric] for r,s in zip(group,ref,strict=True))
        for metric in ("stable","all4","tie"):
            rec[metric] = sum(r[metric] for r in group)
        rec["letter_mass"] = np.mean([r["mean_mass"] for r in group])
        stats.append(rec)
        print(rec,flush=True)
        for other in dict.fromkeys(r["mode"] for r in all_rows if r["mode"]!=name):
            old = [r for r in all_rows if r["mode"]==other and r["split"]==part]
            assert [r["id"] for r in group]==[r["id"] for r in old]
            sample = np.random.default_rng(71642).integers(0,n,(20000,n))
            for metric in ("first","ensemble","all4","stable"):
                def success(r):
                    return int(r[metric]==r["key"]) if metric in ("first","ensemble") else r[metric]
                d = np.array([success(r)-success(s) for r,s in zip(group,old,strict=True)])
                lo,hi = np.percentile(d[sample].mean(1)*100,[2.5,97.5])
                paired.append(dict(a=name,b=other,split=part,metric=metric,losses=int((d<0).sum()),
                                   wins=int((d>0).sum()),delta=100*d.mean(),lo=lo,hi=hi))
    write(out/"summary.csv",stats)
    if paired:
        write(out/"paired.csv",paired)
