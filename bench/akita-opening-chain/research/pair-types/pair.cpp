// I0497. Exact feasible sets for all 2048 types and the coarsest dyadic partition.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <vector>
namespace {
constexpr int N=65536,b=255,D=N*256;
using U=uint64_t;
using Bits=std::array<U,32>;
constexpr U full=~U(0);
struct Choice{int swap,edge,flip,c;};
int ceildiv(int x){return x<0 ? x/b : (x+b-1)/b;}
int floordiv(int x){return x<0 ? (x+1)/b-1 : x/b;}
void enable(Bits &v,int mode,int l,int h){
    if(l>h)return;
    assert(l>=0 && h<=255);
    for(int i=l>>6;i<=(h>>6);i++){
        U left=i==(l>>6)?full<<(l&63):full;
        U right=i==(h>>6)?full>>(63-(h&63)):full;
        v[4*mode+i]|=left&right;
    }
}
void mark(Bits &v,int i,int r,int t){
    int l=std::max(0,ceildiv(r-N+1)),h=std::min(N-1,floordiv(r));
    if(l>h)return;
    for(int f=0;f<2;f++){
        int a=f?N-1-h:l, e=f?N-1-l:h;
        if(e-a>=254) enable(v,i+f,std::max(0,t-e-b*(N-1)),std::min(255,t-a));
        else{
            int z0=std::max(0,ceildiv(t-e-255)),z1=std::min(N-1,floordiv(t-a));
            for(int z=z0;z<=z1;z++)enable(v,i+f,std::max(0,t-e-b*z),std::min(255,t-a-b*z));
        }
    }
}
bool valid(int r,int t,Choice k){
    if(k.swap)std::swap(r,t);
    r-=b*k.edge;t-=k.c;
    if(r<0 || t<0)return false;
    int l=std::max(0,ceildiv(r-N+1)),h=std::min(N-1,r/b);
    if(k.flip){int v=N-1-l;l=N-1-h;h=v;}
    l=std::max(l,t-b*(N-1));h=std::min(h,t);
    if(l>h)return false;
    int y=l+(t-l)%b;
    if(y>h)return false;
    int z=(t-y)/b;
    assert(t==y+b*z && z>=0 && z<N);
    y=k.flip?N-1-y:y;
    int x=r-b*y;
    assert(x>=0 && x<N && y>=0 && y<N);
    return true;
}
int close(int a){return std::min(a,D-1-a);}
int greedy(int r,int t){
    int s=close(r)>close(t);
    if(s)std::swap(r,t);
    int a=r>=D/2, g=t>=D/2;
    int h=(close(t)-close(r)/b)%b;
    return ((s*4+2*a+(g^a))*256)+(g?255-h:h);
}
Choice unpack(int k){return {k>>10,(k>>9)&1,(k>>8)&1,k&255};}
struct Item{int j;Bits set;};
int first(const Bits &s,const int *ord){
    for(int i=0;i<2048;i++){
        int k=ord[i];
        if(s[k>>6]>>(k&63)&1)return i;
    }
    return -1;
}
void fit(int start,int d,const int *v,const Item *lo,const Item *hi,const int *ord,U *z,U *hist){
    const int len=1<<d;
    Bits cap;cap.fill(full);
    for(auto p=lo;p!=hi;++p)for(int k=0;k<32;k++)cap[k]&=p->set[k];
    int ix=first(cap,ord);
    auto q=z+10*d;
    if(ix<0){
        assert(d>0);
        q[0]++;
        int mid=start+(len>>1);
        auto p=lo;
        while(p!=hi && p->j<mid)p++;
        fit(start,d-1,v,lo,p,ord,z,hist);
        fit(mid,d-1,v,p,hi,ord,z,hist);
        return;
    }
    Choice pick=unpack(ord[ix]);
    q[1]++;q[2]+=ix==0;q[3]+=pick.swap;q[4]+=pick.flip;
    q[5]+=pick.edge;q[6]+=pick.c!=0;
    q[7]+=ix==0?1:3+2*(31-__builtin_clz(unsigned(ix)));
    q[8]+=hi-lo;
    hist[ix]++;
    for(int j=start;j<start+len;j++)assert(valid(v[j],v[j+64],pick));
}
}
extern "C" void visit(int n,const int32_t *v,const int *ord,U *stat,U *hist){
    for(int i=0;i<n;i++){
        std::array<Item,64> data;
        int used=0;
        for(int j=0;j<64;j++){
            int r=v[128*i+j],t=v[128*i+64+j];
            assert(std::min(r,t)>=0 && std::max(r,t)<D);
            if(std::min(close(r),close(t))>=N+255)continue;
            auto &entry=data[used++];
            entry.j=j;
            auto &a=entry.set;
            a.fill(0);
            mark(a,0,r,t);mark(a,2,r-255,t);
            mark(a,4,t,r);mark(a,6,t-255,r);
            int code=greedy(r,t);
            assert((a[code>>6]>>(code&63))&1);
            U count=0;
            for(U w:a)count+=__builtin_popcountll(w);
            stat[9]+=count==2048;
            stat[19]+=!(a[0]&1);
            stat[29]+=count<=8;
            if(i<2)for(int k=0;k<2048;k++)
                assert(valid(r,t,unpack(k))==bool(a[k>>6]>>(k&63)&1));
        }
        fit(0,6,v+128*i,data.data(),data.data()+used,ord,stat,hist);
    }
}
