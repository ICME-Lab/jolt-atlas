"""I0620. Recompile the staged word writer and moment reader with checked host arithmetic."""
from pathlib import Path
import csv,sys,subprocess as sp
if not __debug__:raise RuntimeError('enable assertions')
tree,dst=map(Path,sys.argv[1:])
def part(file,start,stop):
    src=(tree/'device'/file).read_text()
    i=src.index(start)
    return src[i:src.index(stop,i+len(start))]
trial=r'''
#include <cassert>
#include <algorithm>
#include <iostream>
#include <cstdint>
using namespace std;
using I=int64_t;
using W=uint16_t;
using Z=__int128;
constexpr I UNIT=65536;
#define D inline
#define __clzll __builtin_clzll
'''
trial+=part('inference.cuh','constexpr Z EPS','D I rd(')
trial+=part('core.cuh','struct Dir{','struct Head{')
trial+=part('inference.cuh','struct Ladder','G void direction(')
trial+=part('advice.cuh','D int margin_radix','G void write_slacks')
trial+=part('moments.cuh','struct Witness{','D Witness witness(')
trial+=r'''
int main(){
    W x[12*128]={};
    for(int k=0;k<=24;k++){
        I m=I(1)<<k,first=k?(32768*m-UNIT+m-2)/(m-1)+1:0,last=k?UNIT-(k==24):0;
        I rows=0,jumps=0,low=0,high=0,cap=0,minD=0,maxD=0;
        for(I c=first;c<=last;c++){
            I d=UNIT+(m-1)*c;
            auto l=ladder(d);
            assert(l.d==d && l.k==k && l.c==c && d<(I(1)<<40));
            if(c==first)minD=d;
            maxD=d;
            for(int stage=0;stage<2;stage++){
                I a=l.a,r=stage?8192:32768,n=r*r,b=r+16+(r+16383)/16384;
                I cut=I(EPS-1)/d+1;
                I span=a?(d-a)*(n+r*r)+I(EPS-1)/a-cut:0;
                for(int j=0;j<(a?3:1);j++){
                    I v=j==0?(cut&1):j==1?span-((span+cut)&1):span+1+((span+cut+1)&1);
                    I gain=j==2?v-span:0;
                    Dir row{};
                    row.d=d;row.a=a;row.norm=n;row.cross=-(cut+v)/2;row.imp=gain;
                    auto score=[&](I scale)->Z{
                        return 2*Z(scale)*(Z(d)*n+row.cross)-Z(scale)*scale*(n+r*r)+EPS;
                    };
                    assert(score(d)<=0 && score(a)+Z(a)*gain>0 && (score(a)<=0)==bool(gain));
                    assert(direction_words(row,stage,x,128));
                    Witness y{x,128};
                    int u=margin_radix(d);
                    I w=a?span+gain-v:0;
                    assert(y.margin(0,u)==b*b-n && y.margin(1,u)==v && y.margin(2,u)==w);
                    assert(y.margin(3,u)==(gain?gain-w-1:0));
                    if(j==0){row.cross++;assert(!direction_words(row,stage,x,128));low++;}
                    if(j==1){row.cross--;assert(!direction_words(row,stage,x,128));high++;}
                    if(j==2){row.imp=0;assert(!direction_words(row,stage,x,128));jumps++;}
                    row.norm=b*b+1;
                    assert(!direction_words(row,stage,x,128));cap++;rows++;
                }
            }
        }
        cout<<k<<","<<last-first+1<<","<<minD<<","<<maxD<<","<<rows<<","<<low<<","<<high<<","<<jumps<<","<<cap<<"\n";
    }
}
'''
source=tree.parent/'check-direction.cpp'
source.write_text(trial)
exe=source.with_suffix('.exe')
sp.run(['clang++','-std=c++20','-O2','-Wall','-Werror','-fsanitize=undefined','-fno-sanitize-recover=all',source,'-o',exe],check=True)
raw=sp.check_output([exe],text=True)
headers='k points first last rows upper prior correction cap'.split()
records=[dict(zip(headers,map(int,line.split(',')),strict=True)) for line in raw.splitlines()]
assert [r['k'] for r in records]==list(range(25))
assert records[0]['first']==65536 and records[-1]['last']==2**40-2**24+1
assert all(x['first']>y['last'] for x,y in zip(records[1:],records[:-1]))
dst.mkdir(exist_ok=True,parents=True)
with (dst/'bands.csv').open('w') as f:
    writer=csv.DictWriter(f,headers,lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
print({k:sum(r[k] for r in records) for k in ['points','rows','prior','correction']})
