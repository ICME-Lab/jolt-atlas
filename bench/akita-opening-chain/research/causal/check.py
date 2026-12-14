"""Exercise modified public packets, tree encodings and the separate cheap parser."""
import csv
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

exe, root, out = map(lambda v: Path(v).resolve(), sys.argv[1:4])
mode = sys.argv[4]
assert mode in ("1", "interval", "weighted", "linked", "grouped", "rows", "selected", "counts", "slots", "packed", "reciprocals")
first, other = (root / name / "public" for name in ("p54","p54-jp"))
env = {k: v for k, v in os.environ.items() if not k.startswith("AKITA_")}
env.update(AKITA_STATE="1", AKITA_PANELS="54", AKITA_BASIS="shared", AKITA_ATTN="host",
           RAYON_NUM_THREADS="4", RUST_MIN_STACK="67108864")
files = {f.name: f.read_bytes() for f in first.iterdir()}
tests = []


def add(name, kind, buf):
    if buf is not None:
        assert bytes(buf) != files[name]
    tests.append((name,kind,buf))


def flip(name, kind, off):
    b = bytearray(files[name])
    b[off] ^= 1
    add(name,kind,b)


def replace(label, off, data):
    u = bytearray(files["qa"])
    u[off:off+len(data)] = data
    add("qa",label,u)


for name in ("qa", "qa-products", "qa-opening", "state", "products", "state-opening", "opening", "reduction"):
    v = files[name]
    for off in (0,len(v)//2,len(v)-1):
        flip(name,"flip_"+str(off),off)
    add(name,"short",v[:-1])
    add(name,"long",v+b"\0")
    add(name,"swap",(other/name).read_bytes())
    add(name,"absent",None)
for name in ("model","hints","registered","request","bits","joint.akita","state-16.akita","qa-15.akita"):
    flip(name,"bit",-1)
packed = mode in ("packed", "reciprocals")
hidden = mode == "reciprocals"
slots = mode in ("slots", "packed", "reciprocals")
counts = mode in ("counts", "slots", "packed", "reciprocals")


def active(data,t):
    pos = 0 if hidden else 57*8*t
    p = data[pos:pos+68352]
    assert len(p) == 68352
    n = 114*128
    count = lambda m,d: sum(any(m[i:i+d]) for i in range(0,len(m),d))
    return count(p[:n],128),count(p[n:],16)


suffix = 0
if slots:
    s = files["state"]
    start = 0 if hidden else 57*8*64
    a,b = active(s,64)
    suffix = 20*20+2 + 2*16+8
    hi = start+68352
    assert len(files["qa"]) == 8192+256
    assert len(s) == hi+255*4+2*256
    for offset,label in [(start,"input_channel"),(start+114*128+48*16,"remainder"),
                         (hi,"histogram_total"),(hi+255*4,"high_commitment")]:
        flip("state",label,offset)
    add("state","missing_directory",s[:start]+s[hi:])
    z = bytearray(s)
    z[start+128:start+10*128]=b"\xff"*(9*128)
    add("state","high_capacity",z)
    if hidden:
        # 8022 active columns fit the unreserved catalog but consume
        # one of the 171 slots that hold the reciprocal copy.
        invalid = (((1 << 8022)-1) << 1024).to_bytes(68352, "little")
        add("state","reserve_171",invalid+s[hi:])
        add("state","unexpected_energies",bytes(57*8*64)+s)
    z=bytearray(s)
    p=hi+4*127
    for k,delta in ((p,-1),(p+4,1)):
        struct.pack_into("<I",z,k,struct.unpack_from("<I",z,k)[0]+delta)
    add("state","changed_signed_histogram",z)
    for j in range(8):
        flip("products",f"high_plane_{j}",-16*(8-j))
    # Offsets below refer to the earlier state and QA terminals.
    for k,label in [(0,"high_product"),(402,"first_time"),(414,"first_slot")]:
        flip("products",label,16*(k-suffix))
    for k,label in [(1,"last_state_high"),(a,"first_state_high"),(a+3*16+1,"state_high_sum")]:
        flip("products",label,-16*(suffix+278+k))
    for k,label in [(1,"last_qa_high"),(b,"first_qa_high"),(b+2*7+3*6+1,"qa_high_sum")]:
        flip("qa-products",label,-16*(868*4+k))
    add("products","missing_slot_reduction",files["products"][:-16*suffix])
if counts:
    bitmap = files["qa"][:8192]
    raw = int.from_bytes(bitmap,"little")
    one = (raw & -raw).bit_length()-1
    zero = (~raw & (raw+1)).bit_length()-1
    assert 0 <= one < 65536 and 0 <= zero < 65536
    replace("swap_support",0,(raw ^ (1<<one) ^ (1<<zero)).to_bytes(8192,"little"))
    replace("empty_support",0,bytes(8192))
    replace("full_support",0,b"\xff"*8192)
    add("qa","missing_support",files["qa"][8192:])
    add("state","extra_histogram",bytes(65536*4)+files["state"])
    for i in (0,1,31,32,63,64,95):
        flip("products","count_plane_"+str(i),-16*(suffix+96-i))
    add("products","missing_count",files["products"][:-(suffix+96)*16]+(files["products"][-16*suffix:] if suffix else b""))
for start,role in (() if counts else ((0,"range"), (4*65536,"quotient"))):
    buf = bytearray(files["qa"])
    idx = next(k for k in range(65536) if struct.unpack_from("<I",buf,start+4*k)[0]>0)
    for k,delta in ((idx,-1),((idx+1)%65536,1)):
        off = start+4*k
        struct.pack_into("<I",buf,off,struct.unpack_from("<I",buf,off)[0]+delta)
    add("qa",role+"_count_unchanged",buf)

if mode in ("linked", "grouped", "rows", "selected", "counts", "slots", "packed", "reciprocals"):
    # The first 16 bytes are the shared scalar, followed by row-first samples.
    assert len(files["hints"]) == 17*4
    for off in [7, 15, 16]:
        flip("reduction", "input_link_" + str(off), off)
    add("reduction", "missing_input", files["reduction"][16:])
    add("reduction", "swapped_input", (other/"reduction").read_bytes()[:16] + files["reduction"][16:])
    add("hints", "extra_embedding", bytes(54*2048)+files["hints"])
    add("hints", "short_scores", files["hints"][:-4])
src = files["qa"]
pos = 8192 if counts else 8*65536
if mode == "1":
    replace("energy_cap",pos,(2**53+1).to_bytes(8,"little"))
elif mode not in ("rows", "selected", "counts", "slots", "packed", "reciprocals"):
    replace("label_too_small",pos,b"\0"*3)
    replace("sentinel_wrong",pos,b"\xff"*3+bytes([65,0,0,0,0]))
    replace("label_overflow",pos,b"\xff"*8)
    # At a multiple of 65536 both h and k can change. Find a skipped label.
    import math
    for k in range(1,10000):
        v = k<<16
        ha,hb = [math.isqrt(32*x+4295) for x in (v-1,v)]
        if ha != hb:
            break
    assert ha < hb
    replace("empty_interval",pos,(ha+k).to_bytes(3,"little"))
start = pos
if mode not in ("rows", "selected", "counts", "slots", "packed", "reciprocals"):
    flip("qa","root_or_energy",pos)
    start += 24*64*(8 if mode=="1" else 3)
else:
    extra = 3 if mode in ("selected", "counts", "slots", "packed", "reciprocals") else 0
    extra += (96+suffix) if counts else 0
    for i in range(8):
        flip("products", "row_plane_" + str(i), -16*(8-i+extra))
    flip("products", "first_cubic", -16*(179+extra+3*16-2+(a if slots else 0)))
    stop = len(files["products"]) - extra*16
    add("products", "missing_rows", files["products"][:stop-8*16] + files["products"][stop:])
    add("qa", "unexpected_label", src[:pos] + bytes([65, 0, 0]) + src[pos:])
if mode in ("selected", "counts", "slots", "packed", "reciprocals"):
    pos = start
    for j in range(3):
        flip("products", "address_pair_" + str(j), -16*(extra-j))
    stop = len(files["products"]) - ((suffix+96)*16 if counts else 0)
    add("products", "missing_addresses", files["products"][:stop-3*16] + files["products"][stop:])
    add("qa", "unexpected_keys", src[:pos]+bytes(16*64*2)+src[pos:])
else:
    replace("future_key",start,bytes([1,0]))
    replace("nonzero_padding_index",start+54*2,bytes([1,0]))
    flip("qa","other_causal_key",start+2)
    pos = start + 16*64*2
if not slots:
    orig = []
    for j in range(120):
        n, = struct.unpack_from("<I",src,pos)
        if n>=2:
            orig.append(pos+4)
        if j==48:
            replace("remainder_high",pos,struct.pack("<I",1))
        pos += 4+4*n
    change = orig[0]
    replace("zero_correction", change,bytes([128]))
    replace("correction_limit", change,bytes([0]))
    replace("outside",change,struct.pack("<I",(8192<<8)+129))
    replace("duplicate",change+4,src[change:change+4])
flip("qa","commitment",-256)
flip("qa-products","first_packed_plane",-16*868*4)
flip("qa-products","last_packed_plane",-16)


def check(d,name,label,opt,expected=False,state="1"):
    x=subprocess.run([exe,"verify","six","request"],env=dict(env,AKITA_QA=opt,AKITA_STATE=state),
                     cwd=d,capture_output=True,text=True)
    if expected:
        n, = struct.unpack_from("<I", (d/"request").read_bytes(), 4)
        assert x.returncode==0 and "verified 448 attention heads" in x.stderr and f"accepted {n} greedy" in x.stdout
        return [name,label,"accepted",""]
    assert x.returncode==1 and "accepted " not in x.stdout and "panicked" not in x.stderr, (name,label,x)
    error=next(s[7:180] for s in x.stderr.splitlines() if s.startswith("Error: "))
    return [name,label,"rejected",error]


with tempfile.TemporaryDirectory() as tmp,(out/"rejections.csv").open("x") as dst:
    d=shutil.copytree(first,Path(tmp)/"packet")
    tbl=csv.writer(dst,lineterminator="\n")
    tbl.writerow(["name","case","result","reason"])
    tbl.writerow(check(d,"original","control",mode,True))
    tbl.writerow(check(d,"encoding","no_qa","0"))
    tbl.writerow(check(d,"encoding","no_state",mode,state="0"))
    tbl.writerow(check(d,"encoding","different_qa","interval" if mode=="1" else "1"))
    if mode in ("weighted", "linked", "grouped", "rows", "selected", "counts", "slots", "packed", "reciprocals"):
        tbl.writerow(check(d,"encoding","cubic","interval"))
    if mode in ("linked", "grouped", "rows", "selected", "counts", "slots", "packed", "reciprocals"):
        tbl.writerow(check(d,"encoding","public_input","weighted"))
    if mode in ("grouped", "rows", "selected", "counts", "slots", "packed", "reciprocals"):
        tbl.writerow(check(d,"encoding","ungrouped","linked"))
    if mode in ("rows", "selected", "counts", "slots", "packed", "reciprocals"):
        tbl.writerow(check(d,"encoding","public_labels","grouped"))
    if mode in ("selected", "counts", "slots", "packed", "reciprocals"):
        tbl.writerow(check(d,"encoding","public_keys","rows"))
    if counts:
        tbl.writerow(check(d,"encoding","public_counts","selected"))
    if slots:
        tbl.writerow(check(d,"encoding","public_lists","counts"))
    if hidden:
        tbl.writerow(check(d,"encoding","exposed","packed"))
    for name,label,alt in tests:
        if alt is None:
            (d/name).unlink()
        else:
            (d/name).write_bytes(alt)
        tbl.writerow(check(d,name,label,mode))
        (d/name).write_bytes(files[name])
    tbl.writerow(check(d,"restored","control",mode,True))
    if mode in ("grouped", "rows", "selected", "counts", "slots", "packed", "reciprocals"):
        # Swapping the children preserves the immediate product or
        # fraction merge. Later transcript and reader checks still apply.
        d = shutil.copytree(root/"p1001"/"public",Path(tmp)/"large")
        env["AKITA_PANELS"] = "prefix"
        tbl.writerow(check(d, "p1001", "control", mode, True))
        if counts:
            occupied = int.from_bytes((d/"qa").read_bytes()[:8192],"little").bit_count()
        else:
            hist = struct.unpack_from("<65536I", (d/"qa").read_bytes(), 4*65536*4)
            occupied = sum(x != 0 for x in hist)
        scalar = lambda b: b*b+2
        frac = 24*24+2*24+3
        stride = 2*scalar(24)+1+2*17+32
        tail = 28*stride
        block = sum(map(scalar, [22,21,20]))
        head = tail+4*block
        if packed:
            # Each 7-layer histogram uses three complete scalar trees,
            # one half and three tails. The second through fourth trees
            # include one, four and two independently checked gaps.
            gap = 1+2*17+32
            stride = [scalar(d)+n*gap for d,n in zip((26,26,26,25,22,21,20),(0,1,4,2,0,0,0))]
            block = sum(stride)
            head = 4*block
            frac = 25*25+2*25+3
        fractions = head+(scalar(23)+scalar(22)+1 if mode in ("rows","selected","counts","slots","packed","reciprocals") else 4*scalar(19))+occupied
        forest = 32+21*21-5*5 if counts else 0
        fractions += 4*forest
        select = fractions+(7 if packed else 14)*frac+forest
        extra = 300 if mode in ("selected", "counts", "slots", "packed", "reciprocals") else 0
        state_high = qa_high = tail_fields = 0
        if slots:
            a,b = active((d/"state").read_bytes(),1024)
            state_high,qa_high = a+1,b+1
            tail_fields = scalar(25)+2*20+20
        assert (d/"qa-products").stat().st_size == 16*(select+extra+2*7+3*10+28*184+qa_high)

        def swap(file, label, end, width):
            raw = (d/file).read_bytes()
            pos, n = 16*end, 16*width
            a, b = raw[pos-2*n:pos-n], raw[pos-n:pos]
            assert len(a) == len(b) == n and a != b
            (d/file).write_bytes(raw[:pos-2*n]+b+a+raw[pos:])
            tbl.writerow(check(d, file, label, mode))
            (d/file).write_bytes(raw)

        if counts:
            depths = [26,26,26,25,22] if packed else [24]*14+[22]
            s0 = sum(map(scalar,depths))
            assert (d/"products").stat().st_size == 16*(s0+forest+3*20+184+12+state_high+tail_fields)
            if slots:
                top=(d/"products").stat().st_size//16
                swap("products","high_range_children",top-60,1)
                swap("products","high_time_round",top-58,1)
                swap("products","high_slot_round",top-38,1)
            tab = fractions-occupied-4*forest
            for j,w in enumerate([("products",s0),*(("qa-products",tab+i*forest) for i in range(4)),
                                  ("qa-products",select-forest)]):
                file,offset = w
                swap(file, "count_roots_"+str(j),offset+2,1)
                swap(file, "count_children_"+str(j),offset+forest,1)
            raw = (d/"products").read_bytes()
            for j in range(12):
                pos = len(raw) - 16*(tail_fields+12-j)
                (d/"products").write_bytes(raw[:pos] + bytes([raw[pos]^1]) + raw[pos+1:])
                tbl.writerow(check(d,"products","packed_count_"+str(j),mode))
            (d/"products").write_bytes(raw)
        if mode in ("rows", "selected", "counts", "slots", "packed", "reciprocals"):
            swap("qa-products", "eight_word_children", head+scalar(23), 1)
            swap("qa-products", "four_low_children", head+scalar(23)+scalar(22), 1)
            offset = 16*(head+scalar(23)+scalar(22))
            file = d/"qa-products"
            raw = file.read_bytes()
            file.write_bytes(raw[:offset] + bytes([raw[offset] ^ 1]) + raw[offset+1:])
            tbl.writerow(check(d, "qa-products", "split_energy", mode))
            file.write_bytes(raw)
        if mode in ("selected", "counts", "slots", "packed", "reciprocals"):
            file = d/"qa-products"
            raw = file.read_bytes()
            fields = [("claimed_selection",0), ("key_round",1), ("key_projection",58),
                      ("query_round",60), ("query_projection",288), ("first_bit",290),
                      ("last_bit",299)]
            for label,k in fields:
                offset = (select+k)*16
                file.write_bytes(raw[:offset]+bytes([raw[offset]^1])+raw[offset+1:])
                tbl.writerow(check(d,"qa-products",label,mode))
            file.write_bytes(raw)
            swap("qa-products","exchange_address_bits",select+extra,1)
        if packed:
            tbl.writerow(check(d,"encoding","unpacked","slots"))
            for i in range(len(depths)):
                swap("products", f"state_children_{i}",sum(map(scalar,depths[:i+1])),1)
            for i in range(7):
                swap("qa-products", f"fraction_children_{i}", fractions+(i+1)*frac, 2)
            for h in range(4):
                start = h*block
                for i,dpth in enumerate([26,26,26,25,22,21,20]):
                    end = start+scalar(dpth)
                    swap("qa-products", f"packed_children_{h}_{i}", end,1)
                    for k in range((stride[i]-scalar(dpth))//gap):
                        # Exchange the submitted gap with the first round field.
                        swap("qa-products",f"gap_read_{h}_{i}_{k}",end+k*gap+2,1)
                    start += stride[i]
                assert start==(h+1)*block
        else:
            for i in (0,13):
                swap("products", f"state_children_{i}", (i+1)*scalar(24), 1)
                swap("qa-products", f"fraction_children_{i}", fractions+(i+1)*frac, 2)
            for i in (0,27):
                swap("qa-products", f"gap_children_{i}", i*stride+2*scalar(24), 1)
            for i in (0,3):
                swap("qa-products", f"tail_children_{i}", tail+i*block+scalar(22), 1)
        tbl.writerow(check(d, "p1001", "restored", mode, True))

with (out/"rejections.csv").open() as src:
    rows = list(csv.DictReader(src))
    print(mode, sum(r["result"]=="accepted" for r in rows), "accepted and",
          sum(r["result"]=="rejected" for r in rows), "rejected")
