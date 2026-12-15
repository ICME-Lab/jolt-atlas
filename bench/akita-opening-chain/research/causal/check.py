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
assert mode in ("1", "interval", "weighted", "linked", "grouped", "rows", "selected", "counts", "slots", "packed", "reciprocals", "batched", "single", "late","lateall","joined","split","wide","wideall","linear","linearall","cut","cutall","window","windowall","compact","compactall","stage","stageall","scores","scoresall","paired","chunked")
late = mode in ("late","lateall","joined","split","wide","wideall","linear","linearall","cut","cutall","window","windowall","compact","compactall","stage","stageall","scores","scoresall","paired","chunked")
joined = mode in ("joined","split","wide","wideall","linear","linearall","cut","cutall","window","windowall","compact","compactall","stage","stageall","scores","scoresall","paired","chunked")
wide = mode in ("wide","wideall","linear","linearall","cut","cutall","window","windowall","compact","compactall","stage","stageall","scores","scoresall","paired","chunked")
single = mode in ("single","lateall","joined","wideall","linearall","cutall","windowall","compactall","stageall","scoresall")
joint = single or mode=="batched" or late
linear = mode in ("linear","linearall","cut","cutall","window","windowall","compact","compactall","stage","stageall","scores","scoresall","paired","chunked")
chunked = mode=="chunked"
cut = mode in ("cut","cutall","window","windowall","compact","compactall","stage","stageall","scores","scoresall")
short = mode in ("window","windowall","compact","compactall","stage","stageall","scores","scoresall")
gate = mode in ("compact","compactall","stage","stageall","scores","scoresall")
stage = mode in ("stage","stageall","scores","scoresall")
scores = mode in ("scores","scoresall")
def plane_size(width):
    return 28*24+5+28*((width-24)//4) if linear else 28*width
panels = 64 if late else 96
first, other = (root / name / "public" for name in ("p54","p54-jp"))
env = {k: v for k, v in os.environ.items() if not k.startswith("AKITA_") or k in ("AKITA_PUBLIC_SETUP","AKITA_QA_READER","AKITA_DIGIT_READER","AKITA_PAGES")}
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
    if name not in files and (name=="qa-opening" and joint or name=="opening" and single):
        continue
    v = files[name]
    for off in (0,len(v)//2,len(v)-1):
        flip(name,"flip_"+str(off),off)
    add(name,"short",v[:-1])
    add(name,"long",v+b"\0")
    add(name,"swap",(other/name).read_bytes())
    add(name,"absent",None)
for name in ("model","hints","registered","request","bits","joint.akita","state-16.akita","qa-15.akita"):
    if name!="qa-15.akita" or not joint:
        flip(name,"bit",-1)
hidden = joint or mode=="reciprocals"
packed = hidden or mode=="packed"
slots = packed or mode=="slots"
counts = slots or mode=="counts"
selected = counts or mode=="selected"
rows = selected or mode=="rows"
grouped = rows or mode=="grouped"
linked = grouped or mode=="linked"


def active(data,t):
    pos = 0 if hidden else 57*8*t
    if short:
        from quarter import windows
        p = windows(data,t)[0]
    else:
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
    if short:
        from quarter import windows, pack
        mask,first_mask,hi,slots_used,transitions,carries = windows(s,64)
        assert not carries and len(s)==hi+1532
        suffix = 19*19+2+2*16+4
        for offset,label in [(0,"directory_root"),(133,"directory_padding"),(134,"first_byte"),
                             (first_mask,"window_mark"),(hi,"histogram_total"),(hi+255*4,"high_commitment")]:
            flip("state",label,offset)
        add("state","empty_bits",s[:134]+bytes(1)+s[135:])
        add("state","missing_directory",s[hi:])
        add("state","empty_window",s[:first_mask]+bytes([s[first_mask]&240])+s[first_mask+1:])
        add("state","extra_window",s[:hi]+bytes(1)+s[hi:])
        if int.from_bytes(mask,"little").bit_count()%2:
            add("state","window_padding",s[:hi-1]+bytes([s[hi-1] | 16])+s[hi:])
        for j,label in [(0,"input_channel"),(114*128+48*16,"remainder")]:
            invalid=mask[:j]+bytes([1])+mask[j+1:]
            add("state",label,pack(invalid)+bytes([0xff])*(int.from_bytes(invalid,"little").bit_count()//2)+s[hi:])
        for count,reason in [(4097,"high_capacity"),(3926,"reserve_171")]:
            invalid=(((1<<count)-1)<<1024).to_bytes(68352,"little")
            add("state",reason,pack(invalid)+bytes([255])*(count//2)+bytes([15])*(count%2)+s[hi:])
        add("state","unexpected_energies",bytes(57*8*64)+s)
    else:
        suffix = 20*20+2 + 2*16+8
        hi = start+68352
        assert len(files["qa"]) == (256 if late else 8192+256)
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
    width = 4 if short else 8
    for j in range(width):
        flip("products",f"high_plane_{j}",-16*(width-j))
    # Offsets below refer to the earlier state and QA terminals.
    nodes = 363 if short else 402
    for k,label in [(0,"high_product"),(nodes,"first_time"),(nodes+2*(4 if short else 6),"first_slot")]:
        flip("products",label,16*(k-suffix))
    for k,label in [(1,"last_state_high"),(a,"first_state_high"),(a+3*16+1,"state_high_sum")]:
        flip("products",label,-16*(suffix+182+panels+k))
    for k,label in [(1,"last_qa_high"),(b,"first_qa_high"),(b+2*7+3*6+1,"qa_high_sum")]:
        flip("qa-products",label,-16*(plane_size(124)+k))
    add("products","missing_slot_reduction",files["products"][:-16*suffix])
if stage:
    for j,label in [(0,"root"),(1,"left_child"),(2,"right_child"),(24*24,"last_left"),(24*24+1,"last_right")]:
        flip("products","all_stages_"+label,16*j)
if gate:
    # Linked p54 sends 418 fields before the gate scalar, six
    # ordinary digit reads and six tile reads after all six rounds.
    assert len(files["reduction"])==16*(418+1+45+21+54+6+6)
    for j,what in [(418,"gate_total"),(419,"first_piece"),(463,"last_piece"),
                   (464,"first_lane"),(484,"last_lane"),(485,"transfer_round"),
                   (-6,"first_tile"),(-1,"last_tile")]:
        flip("reduction",what,16*j)
    add("reduction","without_tiles",files["reduction"][:-16*6])
if late:
    add("qa","unexpected_support",bytes(8192)+files["qa"])
if counts and not late:
    bitmap = files["qa"][:8192]
    raw = int.from_bytes(bitmap,"little")
    one = (raw & -raw).bit_length()-1
    zero = (~raw & (raw+1)).bit_length()-1
    assert 0 <= one < 65536 and 0 <= zero < 65536
    replace("swap_support",0,(raw ^ (1<<one) ^ (1<<zero)).to_bytes(8192,"little"))
    replace("empty_support",0,bytes(8192))
    replace("full_support",0,b"\xff"*8192)
    add("qa","missing_support",files["qa"][8192:])
if counts:
    add("state","extra_histogram",bytes(65536*4)+files["state"])
    for i in ((0,1,31,32,63) if late else (0,1,31,32,63,64,95)):
        flip("products","count_plane_"+str(i),-16*(suffix+panels-i))
    add("products","missing_count",files["products"][:-(suffix+panels)*16]+(files["products"][-16*suffix:] if suffix else b""))
for start,role in (() if counts else ((0,"range"), (4*65536,"quotient"))):
    buf = bytearray(files["qa"])
    idx = next(k for k in range(65536) if struct.unpack_from("<I",buf,start+4*k)[0]>0)
    for k,delta in ((idx,-1),((idx+1)%65536,1)):
        off = start+4*k
        struct.pack_into("<I",buf,off,struct.unpack_from("<I",buf,off)[0]+delta)
    add("qa",role+"_count_unchanged",buf)

if linked:
    # The first 16 bytes are the shared scalar, followed by row-first samples.
    assert len(files["hints"]) == 17*4
    for off in [7, 15, 16]:
        flip("reduction", "input_link_" + str(off), off)
    add("reduction", "missing_input", files["reduction"][16:])
    add("reduction", "swapped_input", (other/"reduction").read_bytes()[:16] + files["reduction"][16:])
    add("hints", "extra_embedding", bytes(54*2048)+files["hints"])
    add("hints", "short_scores", files["hints"][:-4])
src = files["qa"]
pos = 0 if late else 8192 if counts else 8*65536
if mode == "1":
    replace("energy_cap",pos,(2**53+1).to_bytes(8,"little"))
elif not rows:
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
if not rows:
    flip("qa","root_or_energy",pos)
    start += 24*64*(8 if mode=="1" else 3)
else:
    extra = 3 if selected else 0
    extra += (panels+suffix) if counts else 0
    for i in range(8):
        flip("products", "row_plane_" + str(i), -16*(8-i+extra))
    flip("products", "first_cubic", -16*(179+extra+3*16-2+(a if slots else 0)))
    stop = len(files["products"]) - extra*16
    add("products", "missing_rows", files["products"][:stop-8*16] + files["products"][stop:])
    add("qa", "unexpected_label", src[:pos] + bytes([65, 0, 0]) + src[pos:])
if selected:
    pos = start
    for j in range(3):
        flip("products", "address_pair_" + str(j), -16*(extra-j))
    stop = len(files["products"]) - ((suffix+panels)*16 if counts else 0)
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
flip("qa-products","first_packed_plane",-16*plane_size(124))
flip("qa-products","last_packed_plane",-16)
if linear:
    for label,j in [("last_raw",671),("linear_scalar",672),("first_zero",673),("first_two",674),
                    ("second_zero",675),("second_two",676),("first_linear",677)]:
        flip("qa-products",label,16*(j-plane_size(124)))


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
    if linked or mode=="weighted":
        tbl.writerow(check(d,"encoding","cubic","interval"))
    if linked:
        tbl.writerow(check(d,"encoding","public_input","weighted"))
    if grouped:
        tbl.writerow(check(d,"encoding","ungrouped","linked"))
    if rows:
        tbl.writerow(check(d,"encoding","public_labels","grouped"))
    if selected:
        tbl.writerow(check(d,"encoding","public_keys","rows"))
    if counts:
        tbl.writerow(check(d,"encoding","public_counts","selected"))
    if slots:
        tbl.writerow(check(d,"encoding","public_lists","counts"))
    if hidden:
        tbl.writerow(check(d,"encoding","exposed","packed"))
    if scores:
        tbl.writerow(check(d,"encoding","individual_scores","stageall" if single else "stage"))
    if stage:
        tbl.writerow(check(d,"encoding","five_products","compactall" if single else "compact"))
    if gate:
        tbl.writerow(check(d,"encoding","old_planes","windowall" if single else "window"))
    if short:
        tbl.writerow(check(d,"encoding","full_channels","cutall" if single else "cut"))
    if joint:
        tbl.writerow(check(d,"encoding","two_local_openings","reciprocals"))
        tbl.writerow(check(d,"encoding","other_schedule","batched" if single else "single"))
        if mode in ("paired","chunked"):
            tbl.writerow(check(d,"encoding","count_planes","linear"))
        if linear:
            tbl.writerow(check(d,"encoding","all_terminal_planes","wideall" if single else "wide"))
        if joined:
            tbl.writerow(check(d,"encoding","separate_roots","lateall" if single else "late"))
        if late:
            tbl.writerow(check(d,"encoding","early_counts","single" if single else "batched"))
            tbl.writerow(check(d,"encoding","late_batch_size","late" if single else "lateall"))
        for extra_name in ["qa-opening","qa-15.akita"]+(["opening"] if single else []):
            (d/extra_name).write_bytes(b"")
            tbl.writerow(check(d, extra_name, "unexpected",mode))
            (d/extra_name).unlink()
    for name,label,alt in tests:
        if alt is None:
            (d/name).unlink()
        else:
            (d/name).write_bytes(alt)
        tbl.writerow(check(d,name,label,mode))
        (d/name).write_bytes(files[name])
    tbl.writerow(check(d,"restored","control",mode,True))
    if grouped:
        # Swapping the children preserves the immediate product or
        # fraction merge. Later transcript and reader checks still apply.
        d = shutil.copytree(root/"p1001"/"public",Path(tmp)/"large")
        env["AKITA_PANELS"] = "prefix"
        tbl.writerow(check(d, "p1001", "control", mode, True))
        if late:
            limbs = 8 if mode in ("paired","chunked") else 10
            occupied = 17 if chunked else 17+(2+4*16+15**2)+32+limbs
        elif counts:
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
            head = 4*block - 4889*joined - 4381*wide - 3723*cut - 1629*scores
            frac = 25*25+2*25+3
        fractions = head+(scalar(23)+scalar(22)+1 if rows else 4*scalar(19))+occupied
        forest = 32+21*21-5*5 if counts else 0
        panels_size=608 if joined else 4*forest
        fractions += panels_size
        select = fractions+(1995 if cut else (7 if packed else 14)*frac)+(0 if late else forest)
        if chunked:
            select += 291+32+6+limbs
            tbl.writerow(check(d,"encoding","no_chunk_axis","paired"))
        extra = 300 if selected else 0
        state_high = qa_high = tail_fields = 0
        if slots:
            a,b = active((d/"state").read_bytes(),1024)
            state_high,qa_high = a+1,b+1
            tail_fields = scalar(24 if short else 25)+2*20+(12 if short else 20)
        assert (d/"qa-products").stat().st_size == 16*(select+extra+2*7+3*10+plane_size(184)+qa_high)

        def swap(file, label, end, width):
            raw = (d/file).read_bytes()
            pos, n = 16*end, 16*width
            a, b = raw[pos-2*n:pos-n], raw[pos-n:pos]
            assert len(a) == len(b) == n and a != b
            (d/file).write_bytes(raw[:pos-2*n]+b+a+raw[pos:])
            tbl.writerow(check(d, file, label, mode))
            (d/file).write_bytes(raw)

        if gate:
            assert (d/"reduction").stat().st_size == 16*(418+1+81+21+54+156+114)
            for end,label in [(428,"first_gate_round"),(500,"last_gate_round"),
                              (521,"projected_lanes"),(575,"last_gate_transfer"),(845,"gate_tiles")]:
                swap("reduction",label,end,1)
        if linear:
            end = len((d/"qa-products").read_bytes())//16
            at = end-plane_size(184)
            swap("qa-products","raw_qa_group",at+8,4)
            swap("qa-products","high_coordinate_rounds",at+677,2)
            swap("qa-products","terminal_linear_groups",end,1)
        if counts:
            depths = [28] if stage else [26,26,26,25,22] if packed else [24]*14+[22]
            s0 = sum(map(scalar,depths))
            planes=10 if late else 12
            assert (d/"products").stat().st_size == 16*(s0+forest+3*20+184+planes+state_high+tail_fields)
            if slots:
                top=(d/"products").stat().st_size//16
                last = top - (52 if short else 60)
                swap("products","high_range_children",last,1)
                swap("products","high_time_round",last+2,1)
                swap("products","high_slot_round",last+(18 if short else 22),1)
            tab = fractions-occupied-panels_size
            for j,w in enumerate([("products",s0),*(("qa-products",tab+i*forest) for i in range(0 if joined else 4)),
                                  *([] if late else [("qa-products",select-forest)])]):
                file,offset = w
                swap(file, "count_roots_"+str(j),offset+2,1)
                swap(file, "count_children_"+str(j),offset+forest,1)
            if joined:
                for group in range(4):
                    swap("qa-products",f"joined_count_roots_{group}",tab+32*group+2,1)
                for i in (2,4):
                    swap("qa-products",f"joined_panels_{i}",tab+32*i,32)
                swap("qa-products","joined_count_children",tab+608,1)
            raw = (d/"products").read_bytes()
            for j in range(planes):
                pos = len(raw) - 16*(tail_fields+planes-j)
                (d/"products").write_bytes(raw[:pos] + bytes([raw[pos]^1]) + raw[pos+1:])
                tbl.writerow(check(d,"products","packed_count_"+str(j),mode))
            (d/"products").write_bytes(raw)
        if rows:
            swap("qa-products", "eight_word_children", head+scalar(23), 1)
            swap("qa-products", "four_low_children", head+scalar(23)+scalar(22), 1)
            offset = 16*(head+scalar(23)+scalar(22))
            file = d/"qa-products"
            raw = file.read_bytes()
            file.write_bytes(raw[:offset] + bytes([raw[offset] ^ 1]) + raw[offset+1:])
            tbl.writerow(check(d, "qa-products", "split_energy", mode))
            file.write_bytes(raw)
        if selected:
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
        if late:
            # Only the chunked path projects the late table after the input roots.
            at=fractions-occupied
            file=d/"qa-products"
            raw=file.read_bytes()
            start = fractions+7*frac if chunked else at+17
            finish = select if chunked else fractions
            swap("qa-products","late_fraction_children",start+291,2)
            swap("qa-products","late_read_pair",finish-limbs,1)
            if chunked:
                swap("qa-products","table_high_rounds",finish-limbs,2)
            for label,k in [("late_commitment",0), ("late_value",16), ("late_numerator",start-at),
                            ("late_denominator",start-at+1), ("late_sample",start-at+291),
                            *((f"late_limb_{i}",finish-at-limbs+i) for i in range(limbs))]:
                pos=16*(at+k)
                file.write_bytes(raw[:pos]+bytes([raw[pos]^1])+raw[pos+1:])
                tbl.writerow(check(d,"qa-products",label,mode))
            file.write_bytes(raw)
        if packed:
            tbl.writerow(check(d,"encoding","unpacked","slots"))
            for i in range(len(depths)):
                swap("products", f"state_children_{i}",sum(map(scalar,depths[:i+1])),1)
            if cut:
                swap("qa-products","fraction_upper_endpoints",fractions+623,2)
                for i in range(7):
                    swap("qa-products",f"fraction_root_{i}",fractions+2*i+2,1)
                    swap("qa-products",f"fraction_cut_{i}",fractions+623+4*i+4,2)
                    swap("qa-products",f"fraction_children_{i}",fractions+651+(i+1)*192,2)
            else:
                for i in range(7):
                    swap("qa-products", f"fraction_children_{i}", fractions+(i+1)*frac, 2)
            start=0
            if cut:
                tbl.writerow(check(d,"encoding","without_cut","linearall" if single else "linear"))
                swap("qa-products","cut_root_swap",2,1)
                swap("qa-products","cut_parent_swap",625,1)
                for i in range(10):
                    swap("qa-products",f"cut_pair_{i}",625+2*i+2,1)
                swap("qa-products","cut_exchange",645,2)
                start=645
            for h in range(4):
                for i,dpth in enumerate([26,26,26,25,22,21,20]):
                    bits=min(2,26+wide-dpth) if joined else 0
                    g=1<<bits
                    if h%g:
                        continue
                    if bits and not cut:
                        swap("qa-products",f"joined_roots_{h}_{i}",start+2,1)
                        if bits==2:
                            swap("qa-products",f"joined_halves_{h}_{i}",start+4,2)
                    width=(dpth+bits)**2-bits**2+g if bits else scalar(dpth)
                    if cut:
                        width=(dpth+bits)**2-(dpth+bits-5)**2
                    end = start+width
                    swap("qa-products", f"packed_children_{h}_{i}", end,1)
                    size = g*(stride[i]-scalar(dpth))
                    if scores and size:
                        count = size//gap
                        assert count in (2,8)
                        size = 3+2*(17+4+(count-1).bit_length())
                        for label,k in [("total",2),("last_low",35),("first_high",37),("last_high",size-2),("ends",size)]:
                            swap("qa-products",f"score_{h}_{i}_{label}",end+k,1)
                    else:
                        for k in range(size//gap):
                            swap("qa-products",f"gap_read_{h}_{i}_{k}",end+k*gap+2,1)
                    start=end+size
            assert start==head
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
