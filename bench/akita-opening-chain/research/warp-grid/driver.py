"""Time the isolated, fixed-challenge CUDA dataflow with the CUDA driver.

All inputs are deterministic public test data. Copy only grid.ptx, this
file and arithmetic.py to a GPU host with a recent driver and Python 3.10+.
"""
import csv
import ctypes as C
import hashlib
import json
from pathlib import Path
import platform
import re
import statistics
import struct
import sys
import time

from arithmetic import (E, chunks, decode, encode, eq, from_planes, literal, messages,
                        setup, unpack_warp, words)

base = Path(__file__).resolve().parent
out = Path(sys.argv[1]).resolve()
out.mkdir(exist_ok=False)
module = (base/"grid.ptx").read_bytes()
cuda = C.CDLL("libcuda.so.1")
ptr, word, size, ref = C.c_void_p, C.c_uint, C.c_size_t, C.byref


def call(name, *args):
    err = getattr(cuda, "cu"+name)(*args)
    if err:
        msg = C.c_char_p()
        cuda.cuGetErrorString(err, ref(msg))
        raise RuntimeError((name, err, msg.value))


def number(name, *args):
    v = C.c_int()
    call(name, ref(v), *args)
    return v.value


def write(name, rows):
    with (out/(name+".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


call("Init", 0)
device = number("DeviceGet", 0)
ctx, mod = ptr(), ptr()
call("DevicePrimaryCtxRetain", ref(ctx), device)
call("CtxSetCurrent", ctx)
caption = C.create_string_buffer(120)
call("DeviceGetName", caption, 120, device)
info = dict(device=caption.value.decode(), driver=number("DriverGetVersion"),
            python=platform.python_version(), sha256=hashlib.sha256(module).hexdigest(),
            threads=128, words_per_block=8192)
for name, idx in [("major",75),("minor",76),("sms",16),("warp",10),
                  ("max_threads_sm",39),("registers_sm",82),("l2_B",38)]:
    info[name] = number("DeviceGetAttribute", idx, device)
print(info, flush=True)
assert info["major"] >= 9 and info["warp"] == 32
(out/"device.json").write_text(json.dumps(info, indent=2)+"\n")
log = C.create_string_buffer(8192)
try:
    call("ModuleLoadDataEx", ref(mod), C.c_char_p(module), 2, (word*2)(5,6),
         (ptr*2)(C.cast(log, ptr), len(log)))
except RuntimeError:
    print(log.value.decode(), flush=True)
    raise
kernels, stats = {}, []
for name in re.findall(r"^\.visible \.entry (\w+)\(",module.decode(),re.M):
    handle = ptr()
    call("ModuleGetFunction", ref(handle), mod, name.encode())
    kernels[name] = handle
    row = dict(kernel=name)
    for k, i in [("registers",4),("static_shared_B",1),("local_B",3),("sm",6)]:
        row[k]=number("FuncGetAttribute", i, handle)
    blocks = number("OccupancyMaxActiveBlocksPerMultiprocessor", handle, 128, size(0))
    row.update(active_blocks_limit=blocks, threads_limit=blocks*128,
               theoretical_occupancy=round(128*blocks/info["max_threads_sm"], 6))
    stats.append(row)
write("resources", stats)
print([(r["kernel"], r["registers"], r["local_B"]) for r in stats], flush=True)
events = [ptr() for _ in range(8)]
for event in events:
    call("EventCreate", ref(event), 0)
allocated = []


def buf(length):
    v = C.c_uint64()
    call("MemAlloc_v2", ref(v), size(length))
    allocated.append(v)
    return v


def transfer(v):
    data = encode(v)
    p = buf(len(data))
    call("MemcpyHtoD_v2", p, C.c_char_p(data), size(len(data)))
    return p


def read(p, length):
    data = C.create_string_buffer(length)
    call("MemcpyDtoH_v2", data, p, size(length))
    return data.raw


def kernel(name, blocks, *args):
    values = [word(x) if type(x) is int else x for x in args]
    params = (ptr * len(values))(*(C.addressof(x) for x in values))
    call("LaunchKernel", kernels[name], blocks, 1, 1, 128, 1, 1, 0, ptr(), params, ptr())


def run(n, g, salt, reps=0):
    old, new, z = setup(n, g, salt)
    count, blocks = 1 << n, 1 << (n-13)
    shift = (blocks//g).bit_length()-1
    choose = int(old[2] == 0)
    assert g << shift == blocks
    p, temp, saved, output, failure = (buf(x) for x in (count*2, count*4, count*2, count*2, 4))
    config = transfer(eq(new[:2])+[new[2]]+z)
    low9, low31, high = (transfer(eq(v)) for v in (old[2:12], old[3:12], old[12:]))
    scratch, grid_out, post = buf(blocks*31*16), buf(31*g*16), buf(2*g*16)
    kernel("generate", count//256, p, salt)
    call("CtxSynchronize")

    def first(name):
        k = name if name in ("four","warp") else "two"
        width = 9 if k=="two" else 31
        return [(k, blocks, p, low9 if k=="two" else low31, scratch),
                ("total", width*g, scratch, high, grid_out, width, blocks//g)]

    def step(name, alternate=0):
        return [(name,blocks,p,config,low31,scratch,temp,shift,choose^alternate),
                ("total",2*g,scratch,high,post,2,blocks//g)]

    def jobs(name, dest):
        return [first(name), (step(name) if name in ("keep","replay") else []),
                [("last",count//2048,temp,config,dest) if name=="keep"
                 else ("restore",count//2048,p,config,dest,shift)]]

    def get_ends():
        v = chunks(decode(read(post,g*2*16)),2)
        return [sum(col) for col in zip(*v, strict=True)]

    def send(stages):
        for stage in stages:
            for job in stage:
                kernel(*job)

    def validate(name, width):
        v = decode(read(grid_out,g*width*16))
        if name=="warp":
            v = [t for row in chunks(v,31) for t in unpack_warp(row)]
        got = messages(old,new,z,v,width)
        assert got == reference[:len(got)], (n,g,salt,name,got,reference)
        if width == 9:
            assert get_ends() == [a,k]
        else:
            assert v == face_grid
        kernel("compare", count//1024, output,saved,failure)
        assert read(failure,4)==bytes(4), (name,n,"restoration")

    send(jobs("keep",saved))
    a,k = get_ends()
    send([step("replay",1)])
    b,k2 = get_ends()
    assert k2 == k
    slope = a-b if choose else b-a
    reference = messages(old,new,z,decode(read(grid_out,g*9*16)),9) + [slope,k]
    send([first("four")])
    face_grid = decode(read(grid_out,g*31*16))
    call("MemsetD32_v2", failure, 0, size(1))
    if not reps:
        want, terms, restored = literal(list(words(n,salt)),old,new,z)
        assert want == reference and terms[2][choose] == a, (n,reference,want)
        result = from_planes(decode(read(saved, count*2)))
        assert result == restored
        assert read(p,count*2) == struct.pack(f"<{count}H", *words(n,salt))
    for name in ("keep", "replay", "four", "warp"):
        send(jobs(name,output))
        validate(name, 31 if name in ("four","warp") else 9)
    checks.append(dict(depth=n,shifts=g,salt=salt,words=count,checked_fields=count//8,
                       oracle="literal" if not reps else "two endpoints",sha256=hashlib.sha256(encode(reference)).hexdigest()))
    write("checks",checks)
    # Each variant precedes every other one once per four-block cycle.
    modes = ["keep","replay","four","warp"]
    schedule = [[modes[(i+j)%4] for j in (0,1,3,2)] for i in range(4)]
    for trial in range(reps):
        for order,name in enumerate(schedule[trial%4]):
            plan = jobs(name,output)
            # Events bracket the data kernels and reductions only. There is
            # no actual Fiat-Shamir hashing or host decision latency here.
            call("EventRecord",events[0],ptr())
            for ix,stage in enumerate(plan):
                for job in stage:
                    kernel(*job)
                call("EventRecord",events[ix+1],ptr())
            call("EventSynchronize",events[3])
            def elapsed(i,j):
                v = C.c_float()
                call("EventElapsedTime",ref(v),events[i],events[j])
                return round(v.value*1000,3)
            vals = [elapsed(i,i+1) if stage else 0. for i,stage in enumerate(plan)]
            duration = elapsed(0,3)
            validate(name, 31 if name in ("four","warp") else 9)
            rows.append(dict(depth=n,shifts=g,salt=salt,block=trial+1,order=order+1,variant=name,
                             kernels=sum(map(len,plan)),grid_us=vals[0],third_us=vals[1],
                             restore_us=vals[2],total_us=duration))
    if reps:
        write("samples",rows)
        print(n,g,reps, [round(statistics.median(row["total_us"] for row in rows
                          if (row["depth"],row["shifts"],row["variant"])==(n,g,key)),1)
                          for key in modes], flush=True)
    while allocated:
        call("MemFree_v2", allocated.pop())


if __name__ == "__main__":
    checks,rows=[],[]
    start=time.monotonic()
    for case in [(13,1,0),(14,2,1),(15,4,2),(13,1,3),(14,1,0x12345),(15,2,0x7654321),
                 (15,4,0xdeadbeef),(16,1,0xabc123)]:
        run(*case)
    print("eight literal tests passed",flush=True)
    for n,g in [(22,4),(23,4),(24,4),(27,2),(27,4),(28,1)]:
        run(n,g,0xa17a0000+n*8+g,8)
    call("ModuleUnload",mod)
    call("DevicePrimaryCtxRelease_v2",device)
    print(len(rows),"timings validated in",round(time.monotonic()-start,2),"seconds",flush=True)
