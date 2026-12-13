"""Pack the trusted integer replay Y and lookup counts as in replay.rs."""
from pathlib import Path
import gzip, struct, sys

root = Path(sys.argv[1])
data = memoryview((root / "trace.bin").read_bytes())
out = bytearray()
p = 2**64 - 59
while data:
    m, n, k = struct.unpack_from("<III", data)
    data = data[12 + 8 * (m + n) * k:]
    out.extend(bytes(-len(out) % (8 * n)))
    for (v,) in struct.iter_unpack("<q", data[:8*m*n]):
        out.extend(struct.pack("<Q", v % p))
    data = data[8*m*n:]
data = memoryview((root / "trace.bin.calls").read_bytes())
while data:
    n, m = struct.unpack_from("<II", data)
    data = data[8 + 8 * (n + m):]
    out.extend(data[:8*m])
    data = data[8*m:]
out.extend(bytes((8 << 22) - len(out)))
with gzip.open(root / "vector.gz", "wb", compresslevel=2) as f:
    f.write(out)
