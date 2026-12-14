"""Evaluate time/channel slot permutations on already verified signed high lists."""
import csv
import hashlib
from pathlib import Path
import struct
import sys

import numpy as np


root, out = map(Path, sys.argv[1:3])
results = Path(__file__).resolve().parents[2]/"results"


def archive(directory, name, height, row, all_planes=False):
    raw = (directory/name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == row[name+"_sha256"]
    state = name == "state"
    at = (1 if state else (5 if height == 1024 else 2))*4*65536
    width = 1024 if state else 128
    for i in range(57 if state else 28):
        if state:
            at += 8*height
        for j in range(2 if state else 120):
            count, = struct.unpack_from("<I", raw, at)
            v = np.frombuffer(raw, "<u4", count, at+4)
            at += 4+4*count
            if not all_planes and not count and not (state and j == 0):
                continue
            assert not count or (i != 0 if state and j == 0 else state or not 48 <= j < 72)
            key = (v >> 8).astype(np.int64)
            high = (v & 255).astype(np.int64) - 128
            assert (key[1:] > key[:-1]).all() and (key < height*width).all()
            assert (high != 0).all() and (abs(high) <= 127).all()
            kind = ("input" if j == 0 else "norm") if state else "qa"
            yield kind, width, (key//width, key%width, high)
    assert len(raw)-at == 256+(4*1024*height if state and row["panel"]=="cover" else 0)


def occupancy(t, c, w, height, width, k):
    q, length = 1 << k, height >> k
    slot = c//q*q + t//length
    return np.bincount(slot, minlength=width) > 0


def projection(src, h, width, k):
    t, c, w = src
    q, length = 1 << k, h >> k
    a, b, d, e = t//length, t%length, c//q, c%q
    slot, lane = d*q+a, e*length+b
    assert np.array_equal(slot%q*length+lane%length, t)
    assert np.array_equal(slot//q*q+lane//length, c)
    # One exact small-integer reader per plane. Both products fit in i64.
    u = (np.arange(length)*71 % 17)-8
    v = (np.arange(q)*97 % 23)-11
    A = (np.arange(width)*3 % 41)-20
    B = (np.arange(h)*7 % 47)-23
    left = np.sum(w*B[t]*A[c])
    via_slot = np.sum(w*B[(slot%q)*length+lane%length]*A[(slot//q)*q+lane//length])
    assert left == via_slot
    ids = np.flatnonzero(np.bincount(slot, minlength=width))
    direct = (B.reshape(q, length) @ u)[ids%q] * (A.reshape(-1, q) @ v)[ids//q]
    grid = A.reshape(-1, q)[ids//q,:,None] * B.reshape(q, length)[ids%q,None,:]
    assert np.array_equal(grid.reshape(-1,h) @ np.outer(v,u).ravel(), direct)
    return len(w)


def measure(h, planes, name):
    options = []
    same = []
    for i, (kind, width, src) in enumerate(planes):
        active = [occupancy(*src,h,width,k) for k in range(min(h,width).bit_length())]
        sizes = [int(a.sum()) for a in active]
        options.append((active, sizes))
        if kind == "input":
            same.append(i)
    assert len(same) == 57
    fixed = []
    for k in range(h.bit_length()):
        count = sum(options[i][1][k] for i in same)
        links = sum(int((options[i][0][k] & options[j][0][k]).sum()) for i,j in zip(same,same[1:]))
        fixed.append((count, links))
    # Common residual permutation. Prioritize physical capacity over virtual overlaps.
    best = min(range(len(fixed)),key=lambda k: (*fixed[k], k))
    for policy in ("channel", "transpose", "two", "adaptive"):
        shared = {"channel":0, "transpose":len(fixed)-1, "two":min([0,len(fixed)-1],key=fixed.__getitem__),
                  "adaptive":best}[policy]
        occupied = {"input":0, "norm":0, "qa":0}
        choices = [0]*11
        cost = moved = touched = taken = 0
        for (kind, width, src), (active, sizes) in zip(planes, options):
            if not len(src[0]):
                continue
            k = shared if kind == "input" else {
                "channel":0, "transpose":len(sizes)-1, "two":min([0,len(sizes)-1],key=sizes.__getitem__),
                "adaptive":min(range(len(sizes)),key=sizes.__getitem__)}[policy]
            q, length = 1 << k,h >> k
            slots = active[k].reshape(-1, q)
            times = int(slots.any(axis=0).sum())
            channels = int(slots.any(axis=1).sum())
            cost += sizes[k]+(times*length if length>1 else 0)+(channels*q if q>1 else 0)
            choices[k] += 1
            occupied[kind] += sizes[k]
            taken += int(kind!="input")
            moved += int(k!=0)
            if policy == "adaptive":
                touched += projection(src,h,width,k)
        total, links = sum(occupied.values()), fixed[shared][1]
        assert occupied["input"] == fixed[shared][0]
        bits = {"channel":0,"transpose":0,"two":1,"adaptive":4}[policy]
        yield [name, h, policy, shared, *occupied.values(), total, links, total+links, total*h, (total+171+1023)//1024,
               (bits*(taken+1)+7)//8, cost, moved, touched, *choices]


def main():
    ref = {r["case"]:r for r in csv.DictReader((results/"selected-keys/compare.csv").open())}
    rows = []
    for row in csv.DictReader((results/"channel-slots/occupancy.csv").open()):
        name, h = row["case"], int(row["height"])
        p = root/name/"public"
        planes = [a for part in ("state","qa") for a in archive(p,part,h,ref[name])]
        base, flip, two, adaptive = measure(h,planes,name)
        assert base[7:10] == list(map(int,(row["slots"],row["linked_channels"],row["virtual_slots"])))
        assert adaptive[7] <= two[7] <= base[7]
        assert adaptive[15] == int(row["state_entries"])+int(row["qa_entries"])
        print(name, "slots", base[7], two[7], adaptive[7], "links", base[8], adaptive[8],
              "one reader", base[13], adaptive[13], "tags", adaptive[12], flush=True)
        rows.extend([base, flip, two, adaptive])
    with out.open("x") as dst:
        w = csv.writer(dst, lineterminator="\n")
        w.writerow(("case height policy input_k input_slots norm_slots qa_slots slots links virtual_slots "
                    "high_words min_width_with_scales layout_B single_read_products changed_planes decoded_entries "
                    + " ".join(f"k{i}" for i in range(11))).split())
        w.writerows(rows)


if __name__ == "__main__":
    main()
