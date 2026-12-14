"""Compare transport for three complete proof configurations at fixed codec settings."""
import csv
from pathlib import Path
import sys
import tempfile

import blosc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "attention"))
from traffic import CHUNK, METHODS, trial

normal, causal, out = (Path(p).resolve() for p in sys.argv[1:])
results = Path(__file__).resolve().parents[2] / "results"
blosc.set_nthreads(4)
print(blosc.__version__, blosc.clib_info("zstd"), CHUNK)
with tempfile.TemporaryDirectory() as tmp, (out / "transport.csv").open("x") as dest:
    tab = csv.writer(dest, lineterminator="\n")
    tab.writerow("case scheme method packet_B fixed_B hints_B state_B qa_B transport_B encode_ns decode_ns".split())
    for name in ("normal", "causal", "interval"):
        with (results / name / "compare.csv").open() as src:
            for r in csv.DictReader(src):
                if r.get("state", "1") == "0":
                    continue
                case = r["case"]
                root = {"normal": normal / (case + "-1"), "causal": causal / case,
                        "interval": causal / "short-label" / case}[name] / "public"
                fields = ["hints", "state"] + (["qa"] if name != "normal" else [])
                raw = int(r["packet_B"])
                fixed = raw - sum(int(r[k + "_B"]) for k in fields)
                for method in METHODS:
                    parts = []
                    encode = decode = 0
                    for key in fields:
                        data = root / key
                        assert data.stat().st_size == int(r[key + "_B"]) and data.stat().st_size % 2 == 0
                        size, enc, dec, digest = trial(data, method, Path(tmp) / "restored")
                        assert digest == r[key + "_sha256"]
                        encode += enc
                        decode += dec
                        parts.append(size)
                    total = fixed + sum(parts)
                    tab.writerow([case, name, method, raw, fixed, *parts, *([0] if len(parts) == 2 else []),
                                  total, encode, decode])
                    if case in ("wiki00", "p1001"):
                        print(name, case, method, total, flush=True)
