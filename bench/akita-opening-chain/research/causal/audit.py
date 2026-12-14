"""Recompute the public side from prior raw hints, without the proof's packing map.

Enumerate full causal rows. Omit one known winner from each long row, irrespective
of slot order. Compare low-word and remainder histograms, row energies, selected
keys, and all sparse corrections before the final commitment.
"""
import csv
import hashlib
import math
from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "attention"))
from measure import clipped_dot, qr, tensor

root, work, out = map(Path, sys.argv[1:4])
interval = sys.argv[4:5] == ["interval"]
names = sys.argv[5:] if interval else sys.argv[4:]
views = Path(__file__).resolve().parents[2] / "results/qa-review/views.csv"
ref = {(r["case"], int(r["layer"]), r["tensor"]): r["segment_sha256"]
       for r in csv.DictReader(views.open())}
B = 65536


def add(hist, x):
    a = np.ravel(x)
    assert a.min() >= 0 and a.max() < B
    hist += np.bincount(a, minlength=B)


def run(name):
    public = work / name / "public"
    old = root / ("pnext" if name.startswith("wiki") else "") / name
    p, r = struct.unpack_from("<II", (public / "request").read_bytes())
    n = p+r-1
    t = max(64, 1 << (n-1).bit_length())
    rows, cols = np.tril_indices(n)
    slot = np.tri(n, dtype=bool)
    # The rest of the padded rectangle has zero scores for honest dummy queries.
    dummy = t*t//2-len(rows)+max(0, n-t//2)
    blocks = 1 if t < 1024 else 4
    data = (public / "qa").read_bytes()
    read = 4*B*(blocks+1)
    counts = np.zeros((blocks+1, B), np.int64)
    if interval:
        counts[:-1,0] += (2048-48*28)*t//blocks
    energy_bytes = 0
    hints = np.memmap(old / "hints", dtype="<i2", mode="r")[n*1024:]
    model = (public / "model").read_bytes()
    gains = np.frombuffer(model, "<i4", 28*2304).reshape(28, -1)
    start = 28*9216+4096
    c, s = np.frombuffer(model, np.int8, t*128, start).reshape(2,t,1,64).astype(np.int64)
    c, s = c[:n], s[:n]
    exp = np.frombuffer(model, np.int8, 4096, start+t*128).astype(np.int64)
    highs = np.zeros(6, np.int64)
    hits = ties = maxgap = maxslack = checked = emax = 0
    for j, g in enumerate(gains):
        hist = counts[j*blocks//28]
        a = []
        for _ in range(6):
            b, hints, _ = tensor(hints, n*1024)
            a.append(b)
        raw = np.hstack(a[:3]).reshape(n,24,128)
        q = qr(np.hstack(a[:2]), g[1024:1152], c, s)
        k = qr(a[2], g[1152:1280], c, s)
        v = a[3].reshape(n,8,128)
        energy = np.sum(raw**2, axis=2)
        emax = max(emax, int(energy.max()))
        squares = np.pad(energy.T, ((0,0),(0,t-n))).ravel()
        if interval:
            roots = np.fromiter((math.isqrt(32*int(x)+4295) for x in squares), np.int64)
            labels = roots + (squares >> 16)
            lo = np.maximum((roots**2-4295+31)//32, (squares >> 16) << 16)
            hi = np.minimum(np.minimum(((roots+1)**2-4296)//32, ((squares >> 16) << 16)+65535), 1<<53)
            add(hist, squares-lo)
            add(hist, hi-squares)
            buf = bytearray()
            for x in labels.tolist():
                buf.extend(min(x,0xffffff).to_bytes(3,"little"))
                if x >= 0xffffff:
                    buf.extend(x.to_bytes(5,"little"))
        else:
            buf = squares.astype("<i8").tobytes()
        assert data[read:read+len(buf)] == buf
        read += len(buf)
        energy_bytes += len(buf)
        sigma = np.fromiter((math.isqrt(32*int(v)+4295) for v in energy.flat), np.int64).reshape(n,24)
        sigma = ((1 << 31)+sigma)//(2*sigma)
        gain = np.vstack([np.tile(g[1024:1152], (16,1)), np.tile(g[1152:1280], (8,1))])
        assert int(np.max(abs(raw)*sigma[:,:,None])) <= 1 << 30
        full = raw * sigma[:,:,None] * gain + (1 << 23)
        norm = full >> 24
        high = ((full >> 8) & 65535)-32768
        add(hist, (full & 255)<<8)
        a, b = np.split(norm, 2, axis=2)
        twist = np.concatenate([a*c-b*s, b*c+a*s], axis=2)+8
        rot = np.concatenate([q,k], axis=1)
        add(hist, (twist-16*rot)<<12)
        winners = np.frombuffer(data, "<u2", 16*t, read).reshape(16,t)
        read += 32*t
        assert not winners[:,n:].any()
        o = np.empty_like(q)
        for h in range(16):
            score = clipped_dot(q[:,h], k[:,h//2].T)
            key = np.where(slot, score, -(1<<62)).argmax(axis=1)
            assert np.array_equal(key, winners[h,:n])
            gap = score[np.arange(n),key][:,None]-score
            live = gap[rows,cols]
            ties += int(np.sum(live==0))-n
            maxgap = max(maxgap,int(live.max()))
            retained = (rows < t//2) | (cols != key[rows])
            assert np.all(live[~retained]==0)
            hits += int(np.sum(key[t//2:] != np.arange(t//2,n)))
            add(counts[-1], live[retained] >> 16)
            add(hist, live[retained] & 65535)
            weight = np.zeros_like(score)
            weight[rows,cols] = exp[(live >> 20).clip(0,4095)]
            den = weight.sum(axis=1,keepdims=True)
            num = clipped_dot(weight, v[:,h//2])
            assert den.min() >= 127
            ans = (2*num+den)//(2*den)
            left = 2*num+den-2*den*ans
            right = 2*den-1-left
            maxslack = max(maxslack,int(left.max()),int(right.max()))
            add(hist,left)
            add(hist,right)
            o[:,h] = ans
        counts[-1,0] += dummy*16
        hist[0] += dummy*16+(24+32)*(t-n)*128
        hist[32768] += (120+24)*(t-n)*128
        for kind,w in enumerate((raw,norm,high,rot,v,o)):
            add(hist,(w+32768)&65535)
            assert w.min() >= -(1<<23) and w.max() < 1<<23
            for mat in w.transpose(1,0,2):
                word = mat.reshape(-1)
                hi = (word-word.astype(np.int16)) >> 16
                nz = np.flatnonzero(hi)
                expect = ((nz<<8)+hi[nz]+128).astype("<u4")
                assert data[read:read+4+4*len(nz)] == struct.pack("<I",len(nz))+expect.tobytes()
                read += 4+4*len(nz)
                highs[kind] += len(nz)
        for k,x in zip(("q","kx","v","o"),(q,k,v,o)):
            if (name,j,k) in ref:
                assert hashlib.sha256(x.astype("<i4").tobytes()).hexdigest() == ref[name,j,k]
                checked += x.size
    assert np.array_equal(counts, np.frombuffer(data,"<u4",counts.size).reshape(counts.shape))
    assert counts[-1].sum()==448*t*t//2
    assert counts[:-1].sum()==28*(200*128*t+8*t*t)+2048*t*int(interval)
    assert len(data)-read==256
    return [name,n,t,counts[-1].sum(),counts[:-1].sum(),hits,ties,maxgap,maxslack,emax,
            checked,*highs,4*B*(blocks+1),energy_bytes,28*32*t,28*120*4,4*sum(highs),256,len(data)]


with (out/"audit.csv").open("x") as f:
    dst = csv.writer(f,lineterminator="\n")
    dst.writerow("case T capacity U scalar swapped extra_ties max_gap max_slack max_energy S13_elements raw_hi norm_hi remainder_hi rotated_hi V_hi o_hi hist_B energy_B peak_B lengths_B corrections_B commitment_B total_B".split())
    for name in names:
        row = run(name)
        assert sum(row[-7:-1])==row[-1]
        dst.writerow(row)
        print(*row,flush=True)
        f.flush()
