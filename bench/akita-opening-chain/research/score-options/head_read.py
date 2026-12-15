"""Alternate factored and expanded reads of exactly the same seven Akita claims."""
from pathlib import Path
import csv
import hashlib
import os
import re
import subprocess
import sys

exe, requests, comparison, out = (Path(i).resolve() for i in sys.argv[1:])
env = {k: v for k, v in os.environ.items() if not k.startswith('AKITA_')}
env.update(RAYON_NUM_THREADS='4', RUST_MIN_STACK='67108864', AKITA_STATE='1', AKITA_QA='scoresall',
           AKITA_ATTN='host', AKITA_BASIS='shared', AKITA_PUBLIC_SETUP='prefix', AKITA_PHASES='1',
           AKITA_DIGIT_READER='terminal')
with out.open('x') as dest:
    w = csv.writer(dest, lineterminator='\n')
    w.writerow('case block order reader setup range_ns gap_ns fractions_ns reads_ns bins peak_B wall_s claim_sha256'.split())
    for row in csv.DictReader(comparison.open()):
        name = row['case']
        folder = requests/name/'public'
        for key, value in row.items():
            if key.endswith('_sha256'):
                assert hashlib.sha256((folder/key.removesuffix('_sha256')).read_bytes()).hexdigest() == value
        expected = None
        modes = [('heads', 'direct'), ('terminal', 'direct'), ('terminal', 'audit'), ('heads', 'audit')]
        for b in range(4):
            for k, (reader, setup) in enumerate(modes[b:]+modes[:b]):
                config = dict(env, AKITA_QA_READER=reader, AKITA_PANELS=row['panel'])
                if setup == 'direct':
                    config['AKITA_SCAN_VALUES']='1'
                else:
                    config['AKITA_PAGES']='audit'
                p = subprocess.run(['/usr/bin/time', '-l', exe, 'verify', 'six', 'request'],
                                   cwd=folder, env=config, capture_output=True, text=True)
                s = p.stderr
                assert p.returncode == 0 and f"accepted {row['R']} greedy" in p.stdout, (name, reader, s[-850:])
                assert 'verified 448 attention heads' in s and 'verified 57 normalized' in s
                vals = re.findall(r'^(?:page|direct) value (.+)$', s, re.M)
                assert len(vals) == 7 and (expected is None or expected == vals), (name, reader, vals)
                expected = vals
                times = re.search(r'qa ranges (\d+) gap (\d+) fractions (\d+) reads (\d+) bins (\d+)', s)
                foot = re.search(r'(\d+)  peak memory footprint', s)[1]
                tm = re.search(r'([0-9.]+) real', s)[1]
                w.writerow([name, b+1, k+1, reader, setup, *times.groups(), foot, tm,
                            hashlib.sha256('\n'.join(vals).encode()).hexdigest()])
                dest.flush()
        print(name, 16, 'same seven values', flush=True)
