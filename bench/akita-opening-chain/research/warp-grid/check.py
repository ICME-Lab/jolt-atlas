"""Check host arithmetic and simulate indexed shuffles on exactly 32 lanes.

The temporary file includes the same functions used in the PTX build.
No result of this process is a CUDA measurement.
"""
from pathlib import Path
import csv
import hashlib
import os
import subprocess
import sys
import struct
from arithmetic import decode, encode, eq, literal, messages, setup, words

here = Path(__file__).resolve().parent
out = Path(sys.argv[1]).resolve()
gpu = Path(os.environ.get("AKITA_GPU", here.parents[3]/"cuda/qwen/build/akita-grouped")).resolve()
body = (here / "grid.cu").read_text()
start = body.index("D I butterflies(")
end = body.index("template <u Shape>", start)
source = """
#define HOST_TEST
#include "grid.cu"
#include <cstdio>
#include <cstdlib>
#include <cstring>

u table[32][32], row, col;
u at(u x,u lane) {
    if (lane>=32 || col>=32) std::abort();
    table[col][row]=x;
    return table[col++][lane];
}

#define D
""" + body[start:end] + """
// Each pass fills another shuffle's inputs for all lanes.
// Read only the fixed point, including the last dependent shuffle.
void audit(u block,u tile,Four a,Four b,I *m) {
    I actual[32];
    std::memset(table,0,sizeof(table));
    for (u round=0;round<15;++round) {
        for(row=0;row<32;++row) {
            if (round==0 && 2*indexPair(block,tile,row)!=8192*block+16*tile+2*(row%8)) std::abort();
            col=0;
            actual[row]=butterflies(row,(row&4?b:a).w[row&3]);
            if(col>=14) std::abort();
        }
    }
    u ids[]={12,13,2,0,3,1,14,15,24,16,17,6,29,7,30,18,19,25,8,9,10,11,20,21,22,23,26,4,27,5,28};
    for (u j=0;j<31;++j) if(actual[ids[j]]!=m[j]) std::abort();
}
void read(void* dst,size_t sz) {
    if (std::fread(dst,1,sz,stdin)!=sz) std::abort();
}
void send(const void* p,size_t sz) {
    if(std::fwrite(p,1,sz,stdout)!=sz) std::abort();
}
int main(int argc,char **argv) {
    if(argc!=3)return 1;
    u blocks=std::atoi(argv[1]), groups=std::atoi(argv[2]);
    E w[4],low[1024],hi[32],z[4],u3;
    E corners[4][31]={},two[4][9]={};
    read(w,sizeof(w));read(&u3,sizeof(u3));read(z,groups*sizeof(E));
    read(low,sizeof(low));read(hi,blocks*sizeof(E));
    for(u j=0;j<blocks;++j){
        Both grid[31]={},base[9]={};
        u s=j/(blocks/groups);
        for(u i=0;i<512;++i) {
            Four a,b;
            read(&a,sizeof(a));read(&b,sizeof(b));
            I m[36];
            quad(a,b,0,m);
            quad(b,a,1,m+9);
            quad(a,b,2,m+18);
            quad(b,a,3,m+27);
            audit(j,i,a,b,m);
            for(u k=0;k<31;++k) grid[k].push(low[2*i]+low[2*i+1],m[k]);
            for(u k=0;k<9;++k) {
                base[k].push(low[2*i],m[k]);
                base[k].push(low[2*i+1],m[k+9]);
            }
            Pair x=dotFour(a,w,z[s]), y=dotFour(b,w,z[s]);
            Pair p{fold(x.a,y.a,u3),fold(x.b,y.b,u3)};
            send(&p,sizeof(p));
        }
        for(u i=0;i<31;++i) corners[s][i]=corners[s][i]+grid[i].end()*hi[j];
        for(u i=0;i<9;++i) two[s][i]=two[s][i]+base[i].end()*hi[j];
    }
    send(two,groups*9*sizeof(E));send(corners,groups*31*sizeof(E));
}
"""
(out / "check.cpp").write_text(source)
subprocess.run([os.environ.get("CXX","clang++"),"-O2","-std=c++17","-Werror","-Wall",
                "-I",here,"-I",gpu,out/"check.cpp","-o",out/"check"],check=True)
results=[]
for n,groups,salt in [(13,1,0),(14,2,1),(15,4,2),(13,1,3),(14,1,0x12345),(15,2,0x7654321),
                      (15,4,0xdeadbeef),(16,1,0xabc123)]:
    old,new,z=setup(n,groups,salt)
    data=list(words(n,salt))
    want,_,values=literal(data,old,new,z)
    args=encode(eq(new[:2])+[new[2]]+z+eq(old[2:12])+eq(old[12:]))+struct.pack(f"<{len(data)}H",*data)
    got=decode(subprocess.check_output([out/"check",str(1<<(n-13)),str(groups)],input=args))
    assert got[:len(values)] == values
    split=len(values)+9*groups
    assert messages(old,new,z,got[len(values):split],9) == want[:3]
    assert messages(old,new,z,got[split:],31) == want
    if salt>1:
        bad=got[split:].copy()
        bad[27]+=1
        if new[0]==1:
            bad[29]+=1
        assert messages(old,new,z,bad,31) != want
    results.append((n,groups,salt,len(data)//16,5,len(values),
                    hashlib.sha256(encode(want+values)).hexdigest()))
print(len(results),"host checks",sum(r[3] for r in results),"warp tiles",sum(r[5] for r in results),"restored elements")
with (out/"host.csv").open("w") as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow("depth shifts salt tiles messages restored sha256".split())
    w.writerows(results)
