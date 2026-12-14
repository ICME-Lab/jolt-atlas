"""Count occupied time windows and invert the channel maps of the O0031 packets."""
import csv
from pathlib import Path
import sys

import numpy as np

from slot_axes import archive, results
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"attention"))
from traffic import pack, unpack


def compressed(raw):
    frame = pack(raw, "shuffle")
    assert unpack(frame, "shuffle") == raw
    return len(frame)


def tree(mask):
    layers = []
    for _ in range(3):
        keep = mask != 0
        layers.append(mask[keep].tobytes())
        mask = np.packbits(keep, bitorder="little")
    return mask.tobytes()+b"".join(reversed(layers))


def recover(data, size):
    lengths = [size]
    for _ in range(3):
        lengths.append((lengths[-1]+7)//8)
    take = lengths.pop()
    layer = np.frombuffer(data[:take],np.uint8)
    for n in reversed(lengths):
        bits = np.unpackbits(layer, bitorder="little")
        assert not bits[n:].any()
        layer = np.zeros(n, np.uint8)
        hits = int(bits.sum())
        layer[bits[:n].astype(bool)] = np.frombuffer(data, np.uint8, count=hits, offset=take)
        assert np.count_nonzero(layer) == hits
        take += hits
    return layer, data[take:]


def study(case, h, planes, base, steps, w):
    length = h//w
    slots = links = 0
    blocks = []
    prev = None
    for kind, width, (t,c,high) in planes:
        mask = np.bincount(c*w+t//length, minlength=w*width).astype(bool)
        slots += int(mask.sum())
        if kind == "input":
            if prev is not None:
                links += int((prev & mask).sum())
            prev = mask
        blocks.append(mask.reshape(width,w))
    flags = np.concatenate(blocks)
    live = flags.any(axis=1)
    raw = np.packbits(live,bitorder="little")
    assert raw.tobytes() == base and len(raw) == 68352
    prefix = tree(raw)
    windows = np.packbits(flags[live],bitorder="little").tobytes() if w>1 else b""
    directory = prefix+windows
    a,b = recover(directory, len(raw))
    present = np.unpackbits(a,bitorder="little").astype(bool)
    decoded = np.zeros_like(flags)
    if w>1:
        need = w*int(present.sum())
        tail = np.unpackbits(np.frombuffer(b,np.uint8),bitorder="little")
        assert need <= len(tail) < need+8 and not tail[need:].any()
        decoded[present] = tail[:need].reshape(-1,w)
        assert decoded[present].any(axis=1).all()
    else:
        assert not b
        decoded[present] = True
    assert np.array_equal(flags, decoded)
    # Slots are ordered by the rank of the decoded bit. Recover every
    # nonzero position including its aligned time coordinate.
    bits = decoded.ravel()
    ids = np.flatnonzero(bits)
    rank = np.cumsum(bits)-1
    offset = entries = 0
    for kind,width,(t,c,high) in planes:
        slot = rank[(offset+c)*w+t//length]
        k = ids[slot]
        assert np.array_equal(k//w-offset,c) and np.array_equal(k%w*length+t%length,t)
        entries += len(high)
        offset += width
    assert entries == int(steps["state_entries"])+int(steps["qa_entries"])
    assert slots <= w*int(steps["slots"]) and links <= w*int(steps["linked_channels"])
    words = slots*length
    extent = (slots+links)*length
    width = (words + 171*h + h*1024-1)//(h*1024)
    return [case,h,w,length,slots,links,entries,words,extent,width,1<<(extent-1).bit_length(),len(prefix),len(windows),
            len(directory),compressed(base),compressed(directory),len(base)-len(directory)]


def main():
    orig, current, out = map(Path,sys.argv[1:])
    refs = {r["case"]:r for r in csv.DictReader((results/"selected-keys/compare.csv").open())}
    data = []
    for row in csv.DictReader((results/"channel-slots/occupancy.csv").open()):
        case, h = row["case"], int(row["height"])
        src = orig/case/"public"
        planes = [p for name in ("state","qa") for p in archive(src,name,h,refs[case],True)]
        at = 4*1024*h if refs[case]["panel"] == "cover" else 0
        original = (current/case/"public/state").read_bytes()[at:at+68352]
        for w in (1,2,4,8,16,32):
            a = study(case,h,planes,original,row,w)
            if w == 1:
                assert a[4:6] == list(map(int,(row["slots"],row["linked_channels"])))
            data.append(a)
        print(case, [(r[2],r[9],r[10]//h,r[13]) for r in data[-6:]], flush=True)
    with out.open("x") as dst:
        w = csv.writer(dst, lineterminator="\n")
        w.writerow(("case height windows length slots links nonzero words virtual_words min_width_with_scales "
                    "range_leaves channel_map_B window_B directory_B original_shuffle_B directory_shuffle_B saved_B").split())
        w.writerows(data)


if __name__ == "__main__":
    main()
