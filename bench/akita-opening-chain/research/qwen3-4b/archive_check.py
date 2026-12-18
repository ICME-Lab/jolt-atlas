"""Match an extracted archive to the H100 job and independent registration."""
from pathlib import Path
from hashlib import sha256
import json
import subprocess as sp
import sys

job, root, app, info, cache = map(Path, sys.argv[1:])
def hash_of(path):
    return sha256(path.read_bytes()).hexdigest()
counts = 0
for row in (root / 'inputs.sha256').read_text().splitlines():
    expected, name = row.split()
    if name.startswith('paired/'):
        continue  # Separate conditional long diagnostic in the same job.
    if name.startswith('app/'):
        path = app / 'device' / name[4:]
    elif name.endswith(('.cu', '.cuh')) or name == 'Makefile':
        path = app / 'build/cuda' / name
    elif name.endswith('.setup.sha'):
        path = app / 'build/plan' / name[:-4]
        assert sha256(hash_of(path).encode()).hexdigest() == expected
        counts += 1
        continue
    elif name.endswith(('.layout', '.header')):
        path = app / 'build/plan' / name
    elif name == 'register.py':
        path = app / name
    elif name == 'device.reg':
        path = app / 'demo' / name
    else:
        continue
    assert hash_of(path) == expected, name
    counts += 1
print('matched H100 sources, geometry and registration', counts)
record = app / 'demo/device.reg'
data = record.read_bytes()
manifest = dict(registration=hash_of(record), bytes=len(data),
                **json.loads(info.read_text()))
assert data[:16] == b'AkitaQ4B-root32\0' and len(data) == 911660
assert data[16:48].hex() == manifest['weights']
assert sha256(data[48:-256]).hexdigest() == manifest['constants']
assert len(manifest['corrections']) == 54 and len(manifest['bounds']) == 36
(root / 'registration.json').write_text(json.dumps(manifest, indent=2)+'\n')
expected = dict((b,a) for a,b in (line.split() for line in (root/'inputs.sha256').read_text().splitlines()))
for name, proof in [('history','packed-0'),('space','packed-1'),('sum','short-0'),
                    ('sample','policy-0'),('history-pair','pair-0')]:
    assert hash_of(app/'demo'/(name+'.proof')) == hash_of(job/(proof+'.bin'))
    case = name.split('-')[0]
    ids = cache / (name+'.ids')
    ids.unlink(missing_ok=True)
    result = sp.check_output([cache/'target/release/reader','encode',app/'demo'/(case+'.json'),ids])
    assert hash_of(ids) == expected[case+'.ids']
    print(name, result.decode().strip(), hash_of(job/(proof+'.bin')))
