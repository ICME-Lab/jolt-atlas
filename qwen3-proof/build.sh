#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
version=5658dae258
archive=9cd7efb4d859db6d2cecb71f8432563591a653ceea6ebb10637ed47a0abfd8a6
mkdir -p build
if [ ! -f build/akita.tar.gz ]; then
    curl -fsSL "https://codeload.github.com/LayerZero-Labs/akita/tar.gz/$version" -o build/akita.tmp
    mv build/akita.tmp build/akita.tar.gz
fi
python3 - "$archive" <<'PY'
import hashlib, sys
with open("build/akita.tar.gz","rb") as f:
    if hashlib.file_digest(f,"sha256").hexdigest() != sys.argv[1]:
        raise SystemExit("Akita archive checksum mismatch")
PY
if [ ! -d build/akita ]; then
    tar -xzf build/akita.tar.gz -C build
    mv "build/akita-$version" build/akita
fi
# Share the signed tiles with the integer engine. Limit this change to storage.
python3 - <<'PY'
from pathlib import Path
from hashlib import sha256
import tarfile
name="crates/akita-cpu-backend/src/sources/signed_blocks/owned.rs"
dst=Path('build/akita')/name
with tarfile.open("build/akita.tar.gz") as f:
    src=f.extractfile(next(p for p in f.getmembers() if p.name.endswith("/"+name))).read()
if sha256(src).hexdigest()!='223c96760b0665c8f87377a3da7734a3b40d59207a65d0adcddba879848324cd':
    raise SystemExit("unexpected signed source")
text=src.decode().replace("I16(Vec<i16>),","I16(Arc<Vec<i16>>),")
before="        let blocks = SignedBlocks::i16(&values, num_vars)?;"
text=text.replace(before,"""        Self::shared_i16(Arc::new(values), num_vars)
    }

    /// Share an immutable signed tile with the application.
    pub fn shared_i16(values: Arc<Vec<i16>>, num_vars: usize) -> Result<Self, AkitaError> {
"""+before)
if dst.read_bytes()!=text.encode():
    if dst.read_bytes()!=src: raise SystemExit("unexpected local Akita edits")
    dst.write_text(text)
PY
cargo +1.99.1 build --locked --release "$@"
