"""Build the local verification kit from tracked sources and a checked public run."""
import csv, gzip, hashlib, io, json, subprocess as sp, sys, tarfile
from pathlib import Path

if not __debug__: raise RuntimeError("enable assertions")
history, reg, proof, receipts, reader, dst = map(Path, sys.argv[1:])
pin = '230f4dcab02aade2c47d3e1c1ee207a33b20beba2b9504293439e0b59998109c'
def digest(data):
    return hashlib.sha256(data).hexdigest()
def record(name):
    with (receipts / name).open() as f:
        return next(row for row in csv.DictReader(f) if row['case'] == 'fresh')
def git(*args):
    return sp.check_output(['git', *args])

verified = record('verified.csv')
expected = record('inputs.csv')['request_sha256']
assert digest(history.read_bytes()) == expected == '2cb5ffd04633066525d4d11931adcc1bd304054a32ebfcbc660fbbd7cbd662f1'
assert digest(reg.read_bytes()) == pin == verified['pin']
assert digest(proof.read_bytes()) == verified['digest']
check = json.loads(sp.check_output([reader, 'check', reg, pin, history, proof]))
assert check['report']['generated'] and check['report']['matches'] == check['targets'] == 1001
assert check['report']['predictions'] == json.loads(history.read_bytes())['response']

source = git('rev-parse', 'HEAD:qwen3-proof').decode().strip()
files = {}
with tarfile.open(fileobj=io.BytesIO(git('archive', source))) as repo:
    for f in repo:
        if f.isdir(): continue
        assert f.isfile() and not f.name.startswith('/') and '..' not in Path(f.name).parts
        files[f.name] = (repo.extractfile(f).read(), 0o755 if f.mode & 0o111 else 0o644)
for name, path in [('device.reg', reg), ('request.json', history), ('answer.proof', proof)]:
    files['demo/' + name] = (path.read_bytes(), 0o644)
files['run-demo.sh'] = (f"""#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ "$#" -eq 0 ]; then
    unset CARGO_TARGET_DIR
    ./build.sh -p qwen3-proof --bin qwen3-proof >&2
    set -- ./target/release/qwen3-proof
fi
exec "$1" check demo/device.reg {pin} demo/request.json demo/answer.proof
""".encode(), 0o755)
files['DEMO.md'] = (f"""# Check 1,001 greedy predictions

Run `./run-demo.sh` from this directory with the reader prerequisites in README.md.
To use your own trusted binary, run `./run-demo.sh /absolute/path/to/qwen3-proof`.
The build can require internet access. Verification with the binary is offline and requires
neither a GPU nor model weights. The expected exit status is zero, with 1001 matches,
a valid boundary and generated set to true.

This public 24-token prompt asks for a coastal mystery novel. The response uses once24
with a limit of 1001. Its last target is checked using the 1024th source row.
This proves agreement for the registered integer model. It does not assess text quality,
prove BF16 equivalence or conceal the inputs. The research protocol has no security audit.

Authenticate both the expected request and registration separately.
The adjacent SHA256SUMS checks transport integrity only. Repository-relative research links
in README.md refer to the full checkout.

- Source tree `{source}`
- Request SHA-256 `{expected}`
- Registration SHA-256 `{pin}`
- Packet SHA-256 `{verified['digest']}`
""".encode(), 0o644)
files['SHA256SUMS'] = (''.join(f'{digest(data)}  {name}\n' for name, (data, _) in sorted(files.items())).encode(), 0o644)
with dst.open('xb') as stream, gzip.GzipFile(filename='', fileobj=stream, mode='wb', mtime=0) as gz:
    with tarfile.open(mode='w|', fileobj=gz) as ts:
        for name, (data, mode) in sorted(files.items()):
            info = tarfile.TarInfo('strict-1001/' + name)
            info.mode, info.size = mode, len(data)
            ts.addfile(info, io.BytesIO(data))
print(dst, dst.stat().st_size, digest(dst.read_bytes()), source)
