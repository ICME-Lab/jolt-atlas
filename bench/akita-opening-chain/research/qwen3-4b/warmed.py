"""Check complete long packets and aggregate consecutive warmed measurements per process."""
import csv
import json
from pathlib import Path
from statistics import median
import sys

run, saved, reference = map(Path, sys.argv[1:4])
expected = [(reference / f'packed-{n}.bin').read_bytes() for n in range(2)]
cases = json.loads((saved / 'requests.json').read_text())
rows = []
for case in cases:
    if len(sys.argv) > 4 and case['id'] not in sys.argv[4:]:
        continue
    tag = case['id']
    assert case['inputs'][:2] == ['history', 'space']
    assert case['inputs'][2:] == ['history'] * (len(case['inputs'])-2)
    for n, packet in enumerate(expected):
        assert (run / f'{tag}-{n}.bin').read_bytes() == packet, tag
    series = []
    for line in (run / f'{tag}.log').read_text().splitlines():
        fields = line.split()
        if fields[0] == 'watermarks':
            lookup_peak, arena = map(int, fields[1:3])
        if fields[0] == 'replay':
            _, index, ms, size, status, allocation = fields
            assert int(index) == len(series) and int(status) == 0
            assert int(size) == len(expected[int(index)==1])
            series.append(dict(ms=float(ms)))
        if fields[0] == 'phase':
            series[-1][fields[1]] = float(fields[2])
        if fields[0] == 'native':
            series[-1][fields[1]] = float(fields[2])
            series[-1][fields[1]+'_calls'] = int(fields[3])
    assert len(series) == len(case['inputs']) and len(series) >= 3
    times = {name: median(s[name] for s in series[2:]) for name in series[-1]}
    rows.append(dict(id=tag, n=len(series)-2, bytes=len(expected[0]), device=int(allocation),
                     lookup_peak=lookup_peak, arena=arena, tps=round(1001000/times['ms'], 3), **times))
with (saved / 'warmed.csv').open('w') as out:
    keys = dict.fromkeys(key for row in rows for key in row)
    writer = csv.DictWriter(out, fieldnames=keys, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
