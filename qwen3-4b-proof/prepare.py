"""Generate the signed group layouts and joined preamble using the pinned Akita library."""
from pathlib import Path
import json
import struct
import subprocess
import sys

base = Path(__file__).resolve().parent.parent / 'qwen3-proof'
cargo, dest = map(Path, sys.argv[1:])
dest.mkdir(parents=True, exist_ok=True)
src = (base/'build/akita-cuda/opening-layout.rs').read_text().split('fn main()')[0]
src = src.replace("RecursiveCommitmentConfig, ", "").replace("OpeningClaimsLayout, ", "").replace(" ScheduleLookupKey,", "")
lo, hi = src.index("    let family = Config"), src.index("    let scheme =")
src = src[:lo] + '    let catalog = fs::read(checkout)?;\n' + src[hi:]
lo, hi = src.index("    let root = OpeningClaimsLayout"), src.index("    let grinding =")
src = src[:lo] + """    let row = scheme.schedules().rows().next().ok_or("empty catalog")?;
    let root = row.profiles().opening_layout()?;
    let schedule = row.schedule();
""" + src[hi:]
src += """
fn main() {
    use qwen3_akita::{Group, Joint, Word};
    let dir = std::path::PathBuf::from(env::args_os().nth(1).unwrap());
    for n in [26, 30, 32] {
        write_layout::<Word>(&dir.join(format!("{n}.aks")), &dir.join(format!("{n}.layout")), n, false).unwrap();
        Group::new(n, 1).unwrap().device_setup(BufWriter::new(File::create(dir.join(format!("{n}.setup"))).unwrap())).unwrap();
    }
    write_layout::<Word>(&dir.join("joint.aks"), &dir.join("joint.layout"), 32, false).unwrap();
    Joint::load().unwrap().device_setup(BufWriter::new(File::create(dir.join("joint.setup")).unwrap())).unwrap();
}
"""
libs = {}
for row in map(json.loads, cargo.read_text().splitlines()):
    if row["reason"] == "compiler-artifact" and row["filenames"][0].endswith(".rlib"):
        libs[row["target"]["name"]] = Path(row["filenames"][0])
name = dest/'layouts.rs'
name.write_text(src)
exe = dest/'layouts'
cmd = ["rustc", "+1.99.1", "--edition=2021", name, "-o", exe,
       "-L", f"dependency={libs['qwen3_akita'].parent}"]
for key in ("qwen3_akita", "akita_config", "akita_params", "akita_pcs", "akita_serialization"):
    cmd.extend(["--extern", f"{key}={libs[key]}"])
subprocess.run(cmd, check=True)
raw = (base/'native/stacks.pack').read_bytes()
while raw:
    n, count, length = struct.unpack_from("<III", raw)
    if n in (26, 30, 32) and count == 1:
        (dest/f'{n}.aks').write_bytes(raw[12:12+length])
    raw = raw[12+length:]
(dest/'joint.aks').write_bytes((base/'native/joint.catalog').read_bytes())
subprocess.run([exe, dest], check=True)

def split(name):
    data = (dest/f'{name}.setup').read_bytes()
    magic, n, words, size, offset, prefix, root = struct.unpack_from('<8s6Q', data)
    at = 56+8*words
    if (magic, n, root) != (b'Q3STACK1', 32 if name == 'joint' else name, 256) or (
        at+size+prefix != len(data) or offset+32 > size or offset%8 or size%8):
        raise ValueError(name)
    return data[56:at], data[at+size:], data[:56]+data[at:]

matrix, final, _ = split(32)
joint, last, header = split('joint')
if joint != matrix or final != last or any(not matrix.startswith(split(i)[0]) for i in [26, 30]):
    raise ValueError('joint setup or commitment mismatch')
(dest/'joint.header').write_bytes(header)
