"""Medians of the four orders, keeping each reader and setup separate."""
import csv
from pathlib import Path
from statistics import median
import sys

folder = Path(sys.argv[1])
with (folder/'head-read.csv').open() as f:
    data = list(csv.DictReader(f))
assert len(data)==128
with (folder/'head-medians.csv').open('x') as dest:
    w = csv.writer(dest,lineterminator='\n')
    steps = 'range_ns gap_ns fractions_ns reads_ns'.split()
    w.writerow(['case','setup','reader','orders',*steps,'qa_ns','wall_ms','peak_B'])
    for case in dict.fromkeys(r['case'] for r in data):
        selected = [r for r in data if r['case']==case]
        assert len({r['claim_sha256'] for r in selected})==1
        for setup in ('direct','audit'):
            for reader in ('terminal','heads'):
                g = [r for r in selected if r['reader']==reader and r['setup']==setup]
                assert sorted(int(r['order']) for r in g)==[1,2,3,4]
                w.writerow([case,setup,reader,len(g),*[median(int(r[k]) for r in g) for k in steps],
                            median(sum(int(r[k]) for k in steps) for r in g),
                            median(round(float(r['wall_s'])*1000) for r in g),
                            median(int(r['peak_B']) for r in g)])
