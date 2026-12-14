"""Check the directory, difference histogram and wire costs against public counts packets."""
import csv
from pathlib import Path
import re
import struct
import sys
import tempfile

import blosc
import numpy as np

from portable import FILES
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "attention"))
from traffic import trial

base, work, out = map(Path,sys.argv[1:4])
blosc.set_nthreads(4)


def reference(old, t):
    masks = bytearray()
    hist = np.zeros(255,dtype=np.int64)
    stat = []
    side = bytearray()
    links = 0
    for state in (True, False):
        active = planes = 0
        v = (old/("state" if state else "qa")).read_bytes()
        at = 0 if state else 8192
        width = 1024 if state else 128
        for j in range(57 if state else 28):
            if state:
                side.extend(v[at:at+8*t])
                at += 8*t
            for p in range(2 if state else 120):
                n, = struct.unpack_from("<I",v,at)
                at += 4
                words = np.frombuffer(v,offset=at,dtype="<u4",count=n)
                at += n*4
                data = np.zeros((t,width),dtype=np.int16)
                data.ravel()[words >> 8] = (words & 255).astype(np.int16)-128
                assert np.count_nonzero(data) == n
                cols = np.any(data,axis=0)
                masks.extend(np.packbits(cols,bitorder="little").tobytes())
                active += int(cols.sum())
                planes += int(n!=0)
                hist += np.bincount((127+data[:,cols]).ravel(),minlength=255)
                if state and p==0:
                    if j:
                        both = cols & prev_cols
                        links += int(both.sum())
                        delta = data[:,both]-prev[:,both]
                        hist += np.bincount((127+delta).ravel(),minlength=255)
                    else:
                        assert not n
                    prev,prev_cols = data,cols
        stat.append((active,planes))
        if state:
            side.extend(v[at:-256])
        else:
            assert at == len(v)-256
    slots = sum(m[0] for m in stat)
    assert hist.sum() == (slots+links)*t
    hist[127] += (32768 if t==1024 else 16384)*t - int(hist.sum())
    assert len(masks)==68352 and np.all(hist>=0)
    return slots,links,stat[0][1],stat[1][1],side+masks+hist.astype("<u4").tobytes()


def costs(case, row):
    t = {"54":64,"216":256}.get(row["panel"],1024)
    bits = t.bit_length()+9
    m = {64:8,256:12,1024:20}[t]
    n = bits+(5 if t==1024 else 4)
    old, new = (d/case/"public" for d in (base,work))
    for name in ("registered","joint.akita","model","request","hints","bits",f"qa-{bits-1}.akita"):
        assert (old/name).read_bytes()==(new/name).read_bytes(),(case,name)
    prev = (old/"qa").read_bytes()
    assert prev[:8192] + prev[-256:] == (new/"qa").read_bytes()
    slots,links,a,b,side = reference(old,t)
    assert (new/"state").read_bytes()[:-512] == side
    diff = lambda key: (new/key).stat().st_size - (old/key).stat().st_size
    forest = (n*n+2)*16
    reduction = (2*bits+m)*16
    claims = (a+b+2)*16
    assert diff("qa-products") == 16*(b+1)
    assert diff("products") == 16*(a+1)+forest+reduction
    directory = 68352+1020+256
    removed = directory-diff("state")-diff("qa")
    other = sum(diff(k) for k in ("opening","state-opening","qa-opening","reduction"))
    size = lambda d: sum((d/k).stat().st_size for k in FILES)
    length = size(new)
    assert int(row["packet_B"]) == length == size(old)-removed+directory+forest+claims+reduction+other
    request = (new/"request").stat().st_size
    total = sum(f.stat().st_size for f in new.iterdir())
    assert len(list(new.iterdir())) == 16
    sh = length
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp)/"copy"
        for name in ("hints","state","qa"):
            k,_,_,digest = trial(new/name,"shuffle",copy)
            assert digest==row[name+"_sha256"] and copy.read_bytes()==(new/name).read_bytes()
            sh += k-copy.stat().st_size
    return [case,t,slots,links,a,b,removed,directory,claims,forest,reduction,other,m*t*1024*2,
            size(old),length,size(old)-length,request,total-length-request,total,sh]


with (out/"compare.csv").open() as src, (out/"sizes.csv").open("x") as dst:
    w = csv.writer(dst,lineterminator="\n")
    w.writerow(("case height slots overlap state_planes qa_planes removed_B directory_hist_commit_B "
                "claims_B forest_B fold_B other_change_B private_words_B previous_B packet_B saved_B "
                "request_B fixed_B total_B transport_B").split())
    for r in csv.DictReader(src):
        w.writerow(costs(r["case"],r))
