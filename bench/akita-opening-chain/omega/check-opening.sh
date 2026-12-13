#!/usr/bin/env bash
# Check only the Akita opening of the public formula proof, with the local Rust verifier.
set -euo pipefail
r=$(cd "$1/rust" && pwd)
if [[ ! -x "$r/target/release/fixture" ]]; then
    (cd "$r" && CARGO_TARGET_DIR="$r/target" cargo +1.99.1 build --locked --offline --release --bin fixture)
fi
cd "$(dirname "$0")/../results/omega"
shasum -a 256 -c maverick.sha256
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
python3 - "$d" "$r/src/fp64_dense.aks" <<'PY'
import hashlib, json, struct, sys, tarfile
from pathlib import Path

def digest(data):
    return hashlib.sha256(data).hexdigest()

out = Path(sys.argv[1])
info = json.loads(Path("model/same-batch.json").read_text())
ref = json.loads(Path("model/bridge-crosscheck.json").read_text())["formula"]
with tarfile.open("maverick.tar.xz") as archive:
    wire = archive.extractfile("output.proof").read()
if digest(wire) != ref["proof_sha256"] or digest(Path(sys.argv[2]).read_bytes()) != ref["catalog_sha256"]:
    raise SystemExit("Unexpected proof or catalog")
i = info["packet_offsets"][0]
size, = struct.unpack_from("<Q", wire, i - 8)
packet = wire[i:i + size]
cm, proof = packet[:256], packet[-info["shared_bytes"]["opening"]:]
statement = Path("model/akita-statement.bin").read_bytes()
if not (len(packet) == size == info["packet_bytes_excluding_length"]
        and digest(cm) == ref["commitment_sha256"] and digest(proof) == ref["opening_sha256"]
        and statement[:32].hex() == ref["context"] and digest(statement[32:]) == ref["point_and_value_sha256"]
        and statement[-16:] == packet[-len(proof)-16:-len(proof)]):
    raise SystemExit("Unexpected opening or statement")
# The commitment is pinned above. This single dense instance has no column indices.
for name in ("payload", "trusted"):
    (out / name).write_bytes(struct.pack("<Q", 32) + cm)
(out / "indices").touch()
(out / "statement").write_bytes(statement)
(out / "proof").write_bytes(proof)
PY
"$r/target/release/fixture" "$r/src/fp64_dense.aks" "$d" 29 verify "$d"
