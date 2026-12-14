"""Exact values and extra communication for replacing two residual updates per layer.

This is not a speed measurement. Source files come from the Q10 verifier.
"""

import csv, math, struct, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "attention"))
from measure import tensor


def split(x):
    lo = x.astype(np.int16)
    hi = (x - lo) >> 16
    assert np.array_equal(x, lo + (hi << 16))
    return np.count_nonzero(hi), abs(hi).max()


def inspect(root, out, names):
    with (out / "residual.csv").open("w") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(
            "case,T,R,step,bytes,Xmax,Xhigh,Xhmax,Ymax,Yhigh,Yhmax,Gmax,Smax,Hmin,Hmax,Qmax,XQmax,XGQmax,slackmax,ties,maxHdiff,over127".split(
                ","
            )
        )
        for name in names:
            src = root / name if name.startswith("p") else root / "pnext" / name
            public = src if name.startswith("p") else src.parent
            p, r = struct.unpack_from("<II", (src / "request").read_bytes())
            t = p + r - 1
            model = np.fromfile(public / "model", "<i4", 28 * 2304 + 1024).astype(
                np.int64
            )
            data = np.memmap(src / "hints", mode="r", dtype="<i2")
            x = data[: t * 1024].astype(np.int64).reshape(t, 1024)
            data = data[t * 1024 :]
            prev = np.zeros_like(x)
            for step in range(57):
                if step < 56:
                    if step % 2 == 0:
                        for _ in range(4):
                            _, data, _ = tensor(data, t * 1024)
                    w, data, k = tensor(data, t * 1024)
                    size = 2 * t * 1024 + 4 * k
                    start = (step // 2) * 2304 + (1280 if step % 2 else 0)
                else:
                    size = 0
                    start = 28 * 2304
                gain = model[start : start + 1024]
                s = np.sum(x * x, axis=1)
                h = np.fromiter((math.isqrt(a) for a in s * 4 + 4295), np.int64)
                q = ((1 << 31) + h) // (2 * h)
                z = x * q[:, None]
                assert abs(z).max() <= 1 << 30 and abs(gain).max() < 1 << 24
                mult = z * gain
                y = (mult + (1 << 23)) >> 24
                rem = mult + (1 << 23) - (y << 24)
                a = rem >> 8
                slack = (rem - (a << 8)) << 8
                assert (
                    slack.min() >= 0
                    and slack.max() < 65536
                    and a.min() >= 0
                    and a.max() < 65536
                )
                assert max(abs(x).max(), abs(y).max()) < (1 << 23)
                high = (x - x.astype(np.int16)) >> 16
                gap = abs(high - prev)
                prev = high
                wr.writerow(
                    [
                        name,
                        t,
                        r,
                        step,
                        size,
                        abs(x).max(),
                        *split(x),
                        abs(y).max(),
                        *split(y),
                        abs(gain).max(),
                        s.max(),
                        h.min(),
                        h.max(),
                        q.max(),
                        abs(z).max(),
                        abs(mult).max(),
                        slack.max(),
                        (rem == 0).sum(),
                        gap.max(),
                        (gap > 127).sum(),
                    ]
                )
                if step < 56:
                    x += w
            assert len(data) == r * (1 if name == "pmax" else 2)
            f.flush()
            print("checked", name, t, r, flush=True)


if __name__ == "__main__":
    inspect(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
