"""I0619. Recompile the device integer routines as host code and check every root."""
from pathlib import Path
import csv,sys,subprocess as sp
if not __debug__:raise RuntimeError('enable assertions')
tree,dst=map(Path,sys.argv[1:])
source=(tree/'device/inference.cuh').read_text()
core=(tree/'device/core.cuh').read_text()
def between(txt,a,b):
    i=txt.index(a)
    return txt[i:txt.index(b,i+len(a))]
trial=r'''
#include <cassert>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <cstdlib>
using namespace std;
using I=int64_t;
using Z=__int128;
using W=uint16_t;
#define D inline
struct Mail{unsigned err;};
void bad(unsigned*,unsigned){abort();}
'''
trial+=between(core,'struct Head{','struct Row{')
trial+=between(source,'constexpr I UNIT=', 'D I maxw(')
trial+=between(source,'D Head denominator(', 'G void rotate(')
trial+=r'''
// Independently enumerate roots and both ends of every energy bin.
int main(){
    const I B=65536,maxRoot=(1+65535LL*32768)/128;
    Mail mail{};
    I previous=0,last=-1;
    for(int k=0;k<=15;k++){
        I words=0,labels=0,turns=0,roots=0,first=previous,maximum=0;
        I q=(1LL<<k)-1,upper=(q+1)*(B-1)+1;
        I h0=k?(k==1?512:((q+1)/2*(B-1)+1)/128+1):65;
        I h1=k?upper/128:511;
        if(!k)assert(h0==65);
        if(k==15)assert(h1==maxRoot);
        for(I h=h0;h<=h1;h++){
            I lo=max<I>(0,(h*h-4295+31)/32),end=((h+1)*(h+1)-4295+31)/32;
            assert(lo==previous&&end>lo);
            previous=end;
            roots++;
            for(I S:{lo,end-1}){
                Head head=denominator(S,&mail);
                assert(head.root==h && head.upper==q+1);
                I d=head.d,c=head.stride;
                if(d!=last){assert(d>last);labels++;last=d;}
                W a[45]{};
                head_words(head,S,a,3);
                I A=a[0]+B*a[3],C=a[6]+B*a[9],H=A+C,L=a[36]+B*a[12],U=a[39]+B*a[15];
                I b=a[18],r=a[21],v=a[27],s=a[30],z=a[33],w=a[42];
                assert(a[24]==q && (q+1)*v==32768 && s*(s-1)==0 && s*q==0 && s*b==0);
                assert(H==2*h && H*H+4*A==128*S+17180);
                assert(L==128*H-((q+1-s)*65535+2*(1-s)) && U==(q+1)*65535+1-s-64*H);
                assert(z==64*s*H&&r+w==2*q-1+s&&d==64*H+r&&c==2*b+1-s);
                assert(d==B*(1-s)+z+q*c && 2*(d/2)==d-1+s);
                for(int j=0;j<15;j++)maximum=max(maximum,I(a[3*j]));
                words+=15;
                for(I goal:{-32768,32767}){
                    I N=d*goal-d/2+(goal<0?0:d-1),o=rd(N,d);
                    I residual=N-o*d+d/2;
                    I high=c?min(residual/c,q):0,low=residual-c*high;
                    I guard=s?low+B-d:high+B-(q+1);
                    assert(o==goal&&high>=0&&high<B&&low>=0&&low<B&&guard>=0&&guard<B);
                    assert(2*low==2*N+(d-1+s)-2*d*o-2*c*high);
                    assert(2*guard==2*(high+B-q-1+s+s*(N-high))-z*(2*o+1));
                    turns++;
                }
            }
        }
        cout<<k<<","<<roots<<","<<labels<<","<<first<<","<<previous<<","<<words<<","<<maximum<<","<<turns<<"\n";
    }
    assert(previous==8795825637226LL && !mail.err);
}
'''
path=tree.parent/'check-head.cpp'
path.write_text(trial)
exe=path.with_suffix('.exe')
sp.run(['clang++','-std=c++20','-O2','-Wall','-Werror','-Wno-unused-const-variable','-fsanitize=undefined','-fno-sanitize-recover=all',path,'-o',exe],check=True)
raw=sp.check_output([exe],text=True)
ref=Path(__file__).resolve().parents[2]/'results/qwen3-packet/intervals.csv'
bounds=list(csv.DictReader(ref.open()))
rows=[]
for line,expected in zip(raw.splitlines(),bounds,strict=True):
    k,roots,labels,lo,hi,words,big,turns=map(int,line.split(','))
    assert [k,labels,lo,hi]==[int(expected[i]) for i in ['k','intervals','lower','upper']]
    assert words==30*roots and turns==4*roots
    rows.append(dict(k=k,roots=roots,labels=labels,lo=lo,stop=hi,words=words,max_word=big,turns=turns))
dst.mkdir(parents=True,exist_ok=True)
with (dst/'endpoints.csv').open('w') as f:
    w=csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
print({key:sum(r[key] for r in rows) for key in ['roots','labels','words','turns']})
