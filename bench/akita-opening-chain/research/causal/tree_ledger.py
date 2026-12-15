"""I0195. Reconstruct the weighted tree levels from stock Akita context events."""
import csv
import io
import lzma
import os
from pathlib import Path
import subprocess
import sys

exe, root, saved, dest = map(lambda p: Path(p).resolve(), sys.argv[1:5])
modes = sys.argv[5:]
env = {k: v for k, v in os.environ.items() if not k.startswith("AKITA_")}
env.update(AKITA_QA_READER="terminal", AKITA_DIGIT_READER="terminal", AKITA_PUBLIC_SETUP="prefix",
           AKITA_STATE="1", AKITA_ATTN="host", AKITA_BASIS="shared", RUST_MIN_STACK="67108864",
           RAYON_NUM_THREADS="4")
events = io.StringIO()
events.write("scheme,case,file,stage,round,kind,atoms,encoded_B,squeezed_B,ext\n")
rows, totals, sections, scores = [], [], [], []


def proof(j, n):
    return (j, 3, 2*n, 16*n, 0, 0)


def draw(j, n=1):
    assert 1 <= n <= 7
    return (j, 4, 0, 0, 16*n+16, n)


def collect(mode, case, row, raw):
    prefix = [mode, case]
    t = max(64, 1 << (int(row["T"])-1).bit_length())
    path = root / mode / case / "public"
    if raw.exists():
        log = raw.read_text()
    else:
        run = subprocess.run([exe, "verify", "six", "request"], env=dict(env, AKITA_PANELS=row["panel"], AKITA_QA=mode),
                             capture_output=True, text=True, cwd=path, timeout=150)
        log = run.stdout + run.stderr
        assert run.returncode == 0, (prefix, log[-600:])
        if saved.is_dir():
            raw.write_text(log)
    assert f'accepted {row["R"]} greedy prediction(s), 28 layers, 151936 candidates each' in log
    assert "verified 448 attention heads" in log and "verified 57 normalized" in log
    sites, trees, used = {}, [], set()
    for line in log.splitlines():
        if line.startswith("tree,"):
            _, label, first, k, n, mode_flag = line.split(",")
            assert mode_flag == "true" and label in ("scalar", "fraction")
            trees.append((label, int(first), int(k), int(n)))
        if not line.startswith("context,"):
            continue
        events.write(",".join(prefix) + "," + line[8:] + "\n")
        _, part, stage, *numbers = line.split(",")
        sites.setdefault((part, int(stage)), []).append(tuple(map(int, numbers)))
    for part in ("reduction", "qa-products", "products"):
        data = [e for (file, _), terms in sites.items() if file == part for e in terms]
        fields = sum(e[3] for e in data if e[1] == 3)
        assert fields == (path/part).stat().st_size == int(row[part+"_B"])
        assert all(e[1] in (1, 3, 4) for e in data)
        sections.append(prefix+[part, fields, sum(e[1]==4 for e in data), sum(e[-1] for e in data),
                                sum(e[-2] for e in data)])
    def consume(part, i, expected):
        key = part, i
        assert key not in used
        used.add(key)
        assert sites.get(key) == expected, (prefix, part, i, str(sites.get(key))[:260], str(expected)[:260])
    q = "qa-products"
    tall = t == 1024 and mode in ("cutall", "cut", "windowall", "window", "compact", "compactall",
                                 "stage", "stageall", "scores", "scoresall")
    budget, step_cost, wire, roots, last, count = 0, [0, 0], 0, 0, 0, [0, 0]
    links = 0
    for kind, first, k, n in trees:
        f = int(kind == "fraction")
        count[f] += 1
        part = "products" if first < 3101 or first == 12001 else q
        upper = first in (13800, 14700)
        restart = tall and (first >= 15000 or 6100 <= first < 8000)
        assert k < n and (not restart or n-k == 5-f)
        h = 0 if restart else k
        residual_link = int(bool(f and 6100 <= first < 8000))
        if residual_link:
            consume(part, first+32, [draw(0, 4)])
            links += 1
        terminal = int(not upper)
        head = [proof(0, (1+f)*((1 << h)-int(f and upper)))]
        if h:
            head.append(draw(1, h))
        if not restart:
            consume(part, first, head)
        if upper:
            consume(part, first+30, [proof(0, 28 if f else 20), draw(1)])
        local = fields = 0
        for d in range(k, n):
            body = [draw(0)] if f else []
            for j in range(d):
                body.extend([proof(j+f, 1+int(j > 0)), draw(j+f)])
            body.extend([proof(d+f, 2+2*f), draw(d+1+f)])
            consume(part, first+d+1, body)
            fields += sum(e[3] for e in body)//16
            local += 2*d + f
        assert local == (n-k)*(n+k+f-1) and local+terminal <= fields
        wire += fields
        roots += h
        last += terminal
        step_cost[f] += local
        budget += local+h+terminal
        rows.append(prefix+[part,kind,first,k,n,h,terminal-residual_link,residual_link,local,fields])
    assert links == 7 and budget == sum(step_cost)+roots+last
    score_cost = score_fields = batches = 0
    if mode in ("scoresall", "scores"):
        for stage in sorted(i for p,i in sites if p == q and i >= 20000 and i%2 == 0):
            lo = (t*128).bit_length()-1
            high = (len(sites[q,stage+1])-2)//2
            msg = [proof(0,1)]
            for j in range(1, lo+1):
                msg.extend([proof(j,2), draw(j)])
            consume(q, stage, msg)
            msg = []
            for j in range(high):
                msg.extend([proof(j,2), draw(j)])
            consume(q, stage+1, msg+[proof(50,2), draw(51,2)])
            scores.append(prefix+[stage,lo,high,2*(lo+high)+3,2*(lo+high)+1])
            batches += 1
            score_cost += 2*(lo+high)+1
            score_fields += 2*(lo+high)+3
        assert batches == {64:3,256:2,1024:5}[t]
        assert score_fields*16 == {64:2064,256:1568,1024:3952}[t]
        if t == 1024:
            assert (count,step_cost,roots,last,wire,budget,score_cost) == ([17,9],[6018,2111],17,24,8466,8170,237)
    totals.append(prefix+[t,*count,*step_cost,roots,last-links,links,wire,budget,batches,score_fields,score_cost])
    print(mode, case, "descent costs", *step_cost, "total", budget, "scores", score_cost)


for mode in modes:
    with (Path(__file__).resolve().parents[2]/"results"/mode/"compare.csv").open() as f:
        cases = {r["case"]: r for r in csv.DictReader(f)}
    for case in ("p54","p216","p1001"):
        collect(mode, case, cases[case], saved / f"{mode}-{case}.log")
dest.mkdir(parents=True, exist_ok=True)
for name, header, data in [
    ("levels", "file kind first start end join_units final_fold_units child_link_units level_units level_fields", rows),
    ("application", "file proof_B squeezes ext squeezed_B", sections),
    ("sums", "height scalar_trees fraction_trees scalar_units fraction_units join_units final_fold_units child_link_units "
             "level_fields tree_units score_batches score_fields score_units", totals),
    ("scores", "stage low high fields units", scores),
]:
    if not data:
        continue
    with (dest/(name+".csv")).open("x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("scheme case "+header).split())
        w.writerows(data)
data = events.getvalue().encode()
compressed = lzma.compress(data, preset=3)
assert lzma.decompress(compressed) == data
with (dest/"contexts.csv.xz").open("xb") as f:
    f.write(compressed)
