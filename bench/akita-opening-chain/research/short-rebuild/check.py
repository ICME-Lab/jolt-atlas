"""Host check of the compiled dots and the message at the following round."""
import csv
import hashlib
import os
from pathlib import Path
import random
import struct
import subprocess
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"warp-grid"))
from arithmetic import E, P, decode, encode, eq, literal, setup, words

out=Path(sys.argv[1]).resolve()
gpu=Path(os.environ.get("AKITA_GPU", here.parents[3]/"cuda/qwen/build/akita-grouped")).resolve()
out.mkdir(exist_ok=True,parents=True)
(out/"short.cpp").write_text("""
#define HOST_TEST
#include "short.cu"
#include <cstdio>
int main() {
    Four p[4];
    E w[29];
    while(std::fread(w,sizeof(w),1,stdin)==1) {
        if(std::fread(p,sizeof(p),1,stdin)!=1) return 2;
        Pair x[7];
        for (unsigned i=0;i<4;i++) x[i]=shortDot<4>(p+i,w,w[28]);
        for (unsigned i=0;i<2;i++) x[4+i]=shortDot<8>(p+2*i,w+4,w[28]);
        x[6]=shortDot<16>(p,w+12,w[28]);
        if(std::fwrite(x,sizeof(x),1,stdout)!=1) return 3;
    }
}
""")
subprocess.run([os.environ.get("CXX","clang++"),"-O2","-std=c++17","-Werror","-Wall",
                "-I",here,"-I",gpu,out/"short.cpp","-o",out/"short"],check=True)
test=bytearray()
expect=[]
rng=random.Random(199)
for k in range(1024):
    v=[65535 if k<5 else rng.randrange(65536) for i in range(32)]
    special=[P-1,2**32-1,2**64-2**32,0,1]
    w=[E(special[k],special[4-k]) if k<5 else E(rng.randrange(P),rng.randrange(P)) for j in range(29)]
    test.extend(encode(w)+struct.pack("<32H",*v))
    for n in (4,8,16):
        for i in range(0,32,2*n):
            expect.extend(w[-1]-sum(w[n-4+j]*v[i+2*j+h] for j in range(n)) for h in (0,1))
rows=[]
for n,g,salt in [(13,1,0),(14,2,1),(15,4,2),(13,1,3),(14,1,0x12345),(15,2,0x7654321),
                 (15,4,0xdeadbeef),(16,1,0xabc123)]:
    old,new,z=setup(n,g,salt)
    new.append(setup(n,g,salt+19)[1][-1])
    if salt<4:
        old[3]=E(salt&1)
        new[3]=E((salt>>1)&1)
    data=list(words(n,salt))
    coeff=encode(eq(new[:2])+eq(new[:3])+eq(new))
    table=[]
    for i in (2,3,4):
        msg,ends,v=literal(data,old,new[:i],z)
        table.append(v)
    for j in range(0,len(data),32):
        test.extend(coeff+encode([z[g*j//len(data)]])+struct.pack("<32H",*data[j:j+32]))
        for i,layer in enumerate(table):
            step=8>>i
            expect.extend(layer[j*step//32:(j+32)*step//32])
    assert len(msg)==7
    rows.append((n,g,salt,len(data)//32,len(msg),len(v),hashlib.sha256(encode(msg)).hexdigest()))
got=decode(subprocess.check_output([out/"short"],input=test))
assert got==expect
print(len(rows),"host cases",len(got),"short dots, including",1024*14,"direct controls")
with (out/"host.csv").open("w") as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow("depth shifts salt tiles messages final_fields sha256".split())
    w.writerows(rows)
