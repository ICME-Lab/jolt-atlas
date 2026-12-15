"""Measure the grouped openings relative to a complete I0170 packet.
The earlier request is only used to check accounting and retained commitments.
"""
import csv
from pathlib import Path
import sys
import tempfile

import blosc

from portable import FILES
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"attention"))
from traffic import trial

before, after, out = map(Path, sys.argv[1:4])
mode = sys.argv[4]
groups = {"batched":3, "single":5, "late":4, "lateall":6,"joined":6, "split":4, "wide":4, "wideall":6, "linear":4, "linearall":6, "cut":4, "cutall":6, "window":4, "windowall":6, "compact":4, "compactall":6, "stage":4, "stageall":6, "scores":4, "scoresall":6, "paired":4, "chunked":4}[mode]
late = groups in (4,6)
single = groups >= 5
blosc.set_nthreads(4)


def check(row):
    case = row["case"]
    old, new = (p/case/"public" for p in (before,after))
    n = {"54":16, "216":18}.get(row["panel"],20)
    removed = {"qa-opening", f"qa-{n-1}.akita"}
    if single:
        removed.add("opening")
    assert {f.name for f in old.iterdir()} - removed == {f.name for f in new.iterdir()}
    for name in ["registered","joint.akita","model","request","hints","bits"]:
        assert (new/name).read_bytes()==(old/name).read_bytes(),(case,name)
    oldq = (old/"qa").read_bytes()
    newq = (new/"qa").read_bytes()
    assert len(oldq)==8448 and newq==oldq[8192*late:]
    occupied = int.from_bytes(oldq[:8192],"little").bit_count()
    assert (0 if mode in ("paired","chunked") else occupied)==int(row["nonempty_bins"])
    assert int(row["checked_bins"])==(0 if late else occupied)
    old_s, s = ((p/"state").read_bytes() for p in (old,new))
    # Channel mask and counts are public, then the high and state commitments.
    cover = 4 * 1024 * int(row["T"]) if row["panel"]=="cover" else 0
    short = mode in ("window","windowall","compact","compactall","stage","stageall","scores","scoresall")
    if short:
        from quarter import windows
        mask,_,end,*_ = windows(s[cover:],1<<(n-10))
        assert old_s[:cover+68352]==s[:cover]+mask and len(s)==cover+end+1532
        assert sum(int.from_bytes(s[i:i+4],"little") for i in range(cover+end,len(s)-512,4)) == 1<<{16:19,18:21,20:24}[n]
    else:
        assert len(s)==len(old_s)==69884+cover and old_s[:-256]==s[:-256]
    # The final group gets a freshly planned outer map, even for unchanged columns.
    def size(p,name):
        return (p/name).stat().st_size
    def packet(p):
        return sum(size(p,name) for name in FILES if (p/name).exists())
    def opening(p):
        return sum(size(p,name) for name in ("opening","qa-opening","state-opening") if (p/name).exists())
    def diff(name):
        return size(old,name)-size(new,name)
    panels = {16:2,18:8,20:38}[n]
    gate = mode in ("compact","compactall","stage","stageall","scores","scoresall")
    assert diff("reduction")==16*gate*(189*panels-(1+9*(9*panels-1).bit_length()+21+3*panels))
    shared = 97168 if mode in ("joined","split","wide","wideall","linear","linearall","cut","cutall","window","windowall","compact","compactall","stage","stageall","scores","scoresall","paired","chunked") and n==20 else 0
    if n==20 and mode in ("wide","wideall","linear","linearall","cut","cutall","window","windowall","compact","compactall","stage","stageall","scores","scoresall","paired","chunked"):
        shared += 70096
    if mode in ("linear","linearall","cut","cutall","window","windowall","compact","compactall","stage","stageall","scores","scoresall","paired","chunked"):
        width=120+(1<<(n-14))
        shared += (28*width-28*24-5-28*((width-24)//4))*16
    if mode in ("cut","cutall","window","windowall","compact","compactall","stage","stageall","scores","scoresall") and n==20:
        shared += 59568 + 44016
    if mode in ("scores","scoresall"):
        shared += {16:24368,18:26656,20:26064}[n]
    if mode in ("paired","chunked"):
        shared += 2*16
    if mode=="chunked" and n==20:
        shared -= 6*16
    assert diff("qa-products")==late*16*(occupied+448-350)+shared
    depth = 25 if n==20 else n+4
    tail = short*(2*depth-1+{16:4,18:6,20:8}[n])
    residual = {16:26384,18:31824,20:37776}[n] if mode in ("stage","stageall","scores","scoresall") else 0
    assert diff("products")==16*(late*((32*65536)>>n)+tail)+residual
    wire = packet(new)
    saving = diff("qa")+diff("qa-products")+diff("products")+diff("state")+diff("reduction")
    assert wire==int(row["packet_B"])==packet(old)-saving-opening(old)+opening(new)
    total = sum(p.stat().st_size for p in new.iterdir())
    request = size(new,"request")
    transport = wire
    with tempfile.TemporaryDirectory() as path:
        restored = Path(path)/"decoded"
        for name in ("hints","state","qa"):
            sent,_,_,h=trial(new/name,"shuffle",restored)
            assert h==row[name+"_sha256"] and restored.read_bytes()==(new/name).read_bytes()
            transport+=sent-size(new,name)
    return [case,1<<(n-10),groups,occupied,opening(old),opening(new),saving,packet(old),wire,
            packet(old)-wire,request,total-wire-request,total,transport]


with (out/"compare.csv").open() as src,(out/"sizes.csv").open("x") as dst:
    w=csv.writer(dst,lineterminator="\n")
    w.writerow(("case height groups occupied previous_openings_B openings_B arithmetic_saved_B "
                "previous_B packet_B saved_B request_B fixed_B total_B transport_B").split())
    for r in csv.DictReader(src):
        w.writerow(check(r))
