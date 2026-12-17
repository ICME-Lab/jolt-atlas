"""Build the local verification kit from tracked sources and a checked public run."""
import csv, gzip, hashlib, io, json, subprocess as sp, sys, tarfile
from pathlib import Path

if not __debug__: raise RuntimeError("enable assertions")
if len(sys.argv) not in (7,8,10):raise SystemExit("history reg proof receipts reader archive [prepared_source [ordered_pair profile_receipts_csv]]")
history, reg, proof, receipts, reader, dst = map(Path, sys.argv[1:7])
prepared = Path(sys.argv[7]) if len(sys.argv)>=8 else None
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
if [ "$#" -eq 1 ]; then set -- "$1" demo/answer.proof; fi
exec "$1" check demo/device.reg {pin} demo/request.json "$2"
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
prefix = 'strict-1001'
if prepared:
    prefix = 'qwen3-h100'
    import tempfile

    # Use only the tracked application and the exact build inputs. Never
    # archive a work tree, a credentials directory or a compiled executable.
    base = prepared / 'build'
    for name, (data, _) in files.items():
        if name.startswith('device/'):
            assert (prepared / name).read_bytes() == data, name
    native = base / 'akita-cuda'
    def add(name, path):
        assert path.is_file() and not path.is_symlink() and name not in files
        files[name] = (path.read_bytes(), 0o644)
    for p in sorted(native.iterdir()):
        if p.name == 'Makefile' or (p.suffix in ('.cu','.cuh') and '-check' not in p.name):
            add('build/akita-cuda/' + p.name, p)
    for n in range(23,31):
        for suffix in ('layout','setup'):
            name = f'build/plan/{n}.{suffix}'
            add(name, prepared / name)
    archive = 'build/akita.tar.gz'
    add(archive, prepared / archive)
    assert digest(files[archive][0]) == '8bd1b9fbb70dff2a50492a2f075a8e6786bc64bb3ad975bda9d21cf2c5c7a51a'
    with tempfile.TemporaryDirectory() as tmp:
        tape = Path(tmp)/'request.ids'
        sp.run([reader, 'encode', history, tape], check=True, stdout=sp.DEVNULL)
        add('demo/request.ids', tape)
    ids = digest(files['demo/request.ids'][0])
    assert ids == record('inputs.csv')['ids_sha256']
    files['run-author.sh'] = (f"""#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 1 ]; then echo 'usage: ./run-author.sh MODEL_DIRECTORY' >&2; exit 2; fi
model=$(cd "$1" && pwd -P)
cd "$(dirname "$0")"
test -s "$model/tiles.bin"
test -x build/plan/author || ./device/build.sh cuda
mkdir -p work
test ! -e work/new.proof || {{ echo 'Move work/new.proof before repeating the demo' >&2; exit 1; }}
echo '{ids}  demo/request.ids' | sha256sum -c -
(cd build/plan && ./author "$model" ../../demo/device.reg {pin} 1024 1001 1 split ../../demo/request.ids ../../work/new.proof)
echo '{verified['digest']}  work/new.proof' | sha256sum -c -
""".encode(), 0o755)
    files['DEMO.md'] = (files['DEMO.md'][0]+f"""
## Reproduce the same packet on an H100

Use a fresh extraction. Check transport integrity with `sha256sum -c SHA256SUMS`.
The CUDA sources already contain both local patches. The eight public layouts
and setups are included. This path needs no host registration build, Rust,
outer checkout, network access or provider account on the GPU machine.
Supply a directory containing the converted `tiles.bin` or prepare one
from the pinned checkpoint using Python 3.11 or later and NumPy.

```sh
python3 prepare.py /path/to/model.safetensors work/model
./run-author.sh work/model
cmp demo/answer.proof work/new.proof
```

Skip the first line for an existing model directory and give it directly
to `run-author.sh`. The script compiles the H100 author when absent. Use
CUDA 13.2, nvcc, cuBLAS, GNU Make, a supported C++17 compiler and libcrypto.so.3
on Linux. It checks the ID tape and requires a new output file.
The author authenticates the registered weights before execution.

To verify the new packet separately, copy it to the reader host, then run
`./run-demo.sh /absolute/path/to/qwen3-proof /absolute/path/to/new.proof`
in an extraction of this kit. A matching file digest is a reproducibility
check. Use the reader with an independently trusted request and pin.
The reader build may still need to download Rust dependencies.

- Encoded request SHA-256 `{ids}`
- CUDA tree before patching `75ff960192d10e8c86cd2250e402a1f981b55a40`
- Only the supplied public history is distributed with this local experiment.
""".encode(), 0o644)
if len(sys.argv)==10:
    # The two controls are supplied separately from the historical receipts.
    prefix='qwen3-profiles'
    pair,extra=map(Path,sys.argv[8:])
    with extra.open() as f:control={r['case']:r for r in csv.DictReader(f)}
    combined=pair.read_bytes()
    assert combined[:8]==b'Q3pair02' and digest(combined)==control['fresh']['digest']
    n=int.from_bytes(combined[12:16],'little')
    vector=combined[16:16+n]
    assert digest(vector)==control['vfresh']['digest']
    with tempfile.TemporaryDirectory() as tmp:
        v=Path(tmp)/'vectors.proof'
        v.write_bytes(vector)
        for method,file in [('vectors',v),('pair',pair)]:
            result=json.loads(sp.check_output([reader,'check-'+method,reg,pin,history,file]))
            assert result['report']==check['report']
            add('demo/'+method+'.proof',file)
    files['run-profiles.sh']=(f"""#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ "$#" -eq 0 ];then
    unset CARGO_TARGET_DIR
    ./build.sh -p qwen3-proof --bin qwen3-proof >&2
    set -- ./target/release/qwen3-proof
fi
test "$#" -eq 1
./run-demo.sh "$1"
for method in vectors pair;do
    "$1" "check-$method" demo/device.reg {pin} demo/request.json "demo/$method.proof"
done
""".encode(),0o755)
    files['DEMO.md']=(files['DEMO.md'][0]+f"""
## Compare three required profiles

Run `./run-profiles.sh`, or pass the absolute path of the matching reader.
The three strict checks use the same request and trusted registration. Each
must report 1001 matches and a valid boundary. These experimental profiles
have no certified end-to-end bit level.

To reproduce the other two packets after building the original CUDA demo,
set `model` to the absolute path of its model directory and run once.

```sh
(
    cd build/plan
    for mode in vectors pair; do
        ./author "$model" ../../demo/device.reg {pin} 1024 1001 1 "$mode-split" \\
            ../../demo/request.ids "../../work/$mode.proof"
        cmp "../../demo/$mode.proof" "../../work/$mode.proof"
    done
)
```

- Standalone vector SHA-256 `{digest(vector)}`
- Ordered pair SHA-256 `{digest(combined)}`
""".encode(),0o644)
files['SHA256SUMS'] = (''.join(f'{digest(data)}  {name}\n' for name, (data, _) in sorted(files.items())).encode(), 0o644)
with dst.open('xb') as stream, gzip.GzipFile(filename='', fileobj=stream, mode='wb', mtime=0) as gz:
    with tarfile.open(mode='w|', fileobj=gz) as ts:
        for name, (data, mode) in sorted(files.items()):
            info = tarfile.TarInfo(prefix + '/' + name)
            info.mode, info.size = mode, len(data)
            ts.addfile(info, io.BytesIO(data))
print(dst, dst.stat().st_size, digest(dst.read_bytes()), source)
