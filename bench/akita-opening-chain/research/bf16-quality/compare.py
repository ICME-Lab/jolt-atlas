"""I0406. Read public grading labels. Do not run models or regrade answers."""
import csv
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys

root = Path(sys.argv[1])
out = Path(__file__).resolve().parents[2] / "results/bf16-quality"
out.mkdir(exist_ok=True, parents=True)

def take(name, digest):
    data = (root/name).read_bytes()
    assert sha256(data).hexdigest() == digest, name
    return list(csv.DictReader(data.decode().splitlines()))

def write(name, header, rows):
    with (out/name).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split())
        w.writerows(rows)

def percentile(delta):
    # All n^n bootstrap resamples with replacement on problem IDs.
    # Each contribution is a paired difference in correct sample counts.
    n = len(delta)
    hist = Counter(delta)
    mass = {0: 1}
    for _ in range(n):
        updated = Counter()
        for x, c in mass.items():
            for y, w in hist.items():
                updated[x+y] += c*w
        mass = updated
    assert sum(mass.values()) == n**n
    def quantile(a):
        cum = 0
        for x, c in sorted(mass.items()):
            cum += c
            if 40*cum >= a*n**n:
                return x
    return quantile(1), quantile(39)

r = take("rollouts.csv","d8b4ff7eeef69a33ac72f496327d0f1d9f527f989555ad1fccbe699cf86bdb29")
q = take("quality.csv","8989e7014e77ebf0d6a0f0268b3acdfde255ea028c0a5efaac18d3a5dd4fdc5b")
d = take("paired_vs_bf16.csv","310f42452ad2d6d6f5d35be44bff9ee35c86dbb62a87989c13301bf2cc3d9d16")
base, fp8 = "A_bf16", "B_fp8"
stats, paired, outcomes = [], [], []
for bench, n, k in [("aime60",60,2),("lcb_v6",175,1),("mmlu_pro_hard",393,1)]:
    pairs = {}
    for arm in [base,fp8]:
        a = [x for x in r if x["benchmark"] == bench and x["arm"] == arm]
        table = {(x["problem_id"], int(x["run_idx"])):x for x in a}
        ids = sorted({t[0] for t in table})
        assert len(a) == len(table) == n*k and len(ids)==n
        assert set(product(ids,range(k))) == set(table)
        pairs[arm] = table
        correct = sum(int(x["correct"]) for x in a)
        total = sum(int(x["completion_tokens"]) for x in a)
        length = [x for x in a if int(x["truncated"])]
        assert all((x["finish_reason"]=="length")==bool(int(x["truncated"])) for x in a)
        caps = {int(x["completion_tokens"]) for x in length}
        assert len(caps)==1 and all(int(x["loop_detected"])==0 for x in a)
        hit = sum(any(int(table[i,j]["correct"]) for j in range(k)) for i in ids)
        source, = [x for x in q if x["benchmark"]==bench and x["arm"]==arm]
        for key,val in [("accuracy_pct",correct*100/len(a)),("truncation_pct",len(length)*100/len(a)),
                        ("pass_at_k_pct",hit*100/n),("mean_completion_tokens",total/len(a))]:
            assert abs(float(source[key])-val) < (0.051 if key=="mean_completion_tokens" else 0.0051)
        stats.append([bench,arm,n,k,len(a),correct,len(length),caps.pop(),hit,total,round(total/correct,3)])
    assert pairs[base].keys() == pairs[fp8].keys()
    mismatches = sum(pairs[base][t]["prompt_tokens"] != pairs[fp8][t]["prompt_tokens"] for t in table)
    for metric in ["correct","truncated"]:
        def count(arm,i):
            return sum(int(pairs[arm][i,j][metric]) for j in range(k))
        delta = [count(fp8,i)-count(base,i) for i in ids]
        lo, hi = percentile(delta)
        for u in range(k+1):
            for v in range(k+1):
                outcomes.append([bench,metric,u,v,sum((count(base,i),count(fp8,i))==(u,v) for i in ids)])
        if metric=="correct":
            source, = [x for x in d if x["benchmark"]==bench and x["arm"]==fp8]
            assert abs(float(source["acc_delta_pts"])-sum(delta)*100/(n*k)) < 0.0051
        paired.append([bench,metric,n,k,mismatches,sum(t<0 for t in delta),sum(t>0 for t in delta),
                       sum(delta),lo,hi,*[round(t*100/(n*k),5) for t in (sum(delta),lo,hi)]])
write("arms.csv","benchmark arm problems k samples correct capped ceiling solved_at_k output_tokens tokens_per_correct",stats)
write("paired.csv","benchmark metric problems k prompt_length_diffs lower higher delta lo hi delta_pp lo_pp hi_pp",paired)
write("counts.csv","benchmark metric bf16_count fp8_count problems",outcomes)
