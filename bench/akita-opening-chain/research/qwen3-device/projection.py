"""Count adaptive comparison records in each independently verified packet."""
import csv, hashlib, json, struct, sys
from pathlib import Path

if not __debug__: raise RuntimeError("enable assertions")
raw, verified, out = map(Path, sys.argv[1:])
seen = set()
rows = []
for run in json.loads((out/'cases.json').read_text()):
    _, n, k = run['shape']
    for i, name in enumerate(run['requests']):
        if name in seen or name.startswith('bad'): continue
        seen.add(name)
        tag = run['label']+'-'+str(i)
        report = json.loads((verified/(tag+'.json')).read_bytes())
        data = (raw/(tag+'.proof')).read_bytes()
        assert report['targets'] == n and report['packet_bytes'] == len(data)
        assert data[:9] == b'Q3cuda01\x02'
        profile = report['profile']
        assert [s['phase'] for s in profile[:2]] == ['row_advice','vocabulary']
        start = profile[0]['bytes']
        codes = data[start:start+n]
        pos = start+n
        leaders = []
        for t in range(n):
            leaders.append({struct.unpack_from('<I',data,pos+12*j)[0] for j in range(k)})
            pos += k*12
        positive = negative = 0
        edges = [k]*n
        for tile in range(149):
            count, = struct.unpack_from('<I',data,pos)
            pos += 4
            for _ in range(count):
                p, d = struct.unpack_from('<Ib',data,pos)
                t, j = divmod(p,1024)
                pos += 5
                assert d
                if d>0:
                    positive += 1
                else:
                    negative += 1
                    if 1024*tile+j not in leaders[t]:
                        edges[t] += 1
                        pos += 8
        assert pos-start == profile[1]['bytes']
        assert sum(edges) <= 1<<18
        rows.append(dict(case=name,r=n,k=k,step_min=(min(codes)+1)*8192,step_max=(max(codes)+1)*8192,
                        step_sha256=hashlib.sha256(codes).hexdigest(),positive=positive,negative=negative,
                        exact=sum(edges),peak=max(edges),vocabulary_B=pos-start))
        print(name,sum(edges),positive,pos-start)
with (out/'projection.csv').open('w') as f:
    w = csv.DictWriter(f,rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
