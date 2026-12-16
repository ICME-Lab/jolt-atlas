// I0500. Exact contiguous and dyadic covers of one row.
#include <algorithm>
#include <cassert>
#include <cstdint>
using i=int64_t;
constexpr int w=1024;
constexpr i cap=1073725440;
struct Row {
    i p[w+1],*stats;
    void take(int a,int b,bool tree) {
        i t=p[b]-p[a];
        assert(b-a>=3 && 0<=t && t<=cap);
        i h=std::min<i>(65535,t/16383),l=t-h*16383;
        assert(0<=l && l<65536 && l+16383*h==t);
        stats[0]++;
        stats[1]+=b-a;
        stats[2]+=tree?0:11;
        stats[3]=std::max<i>(stats[3],b-a);
        stats[4]+=t;
        stats[5]+=b-a==w;
    }
    void dyad(int a,int b) {
        if(b-a==2) return;
        stats[2]++;
        if(p[b]-p[a]<=cap) take(a,b,true);
        else {
            int m=(a+b)/2;
            dyad(a,m);
            dyad(m,b);
        }
    }
    void best() {
        int cost[w+1],end[w];
        cost[w]=0;
        int j=w;
        for(int a=w-1;a>=0;--a) {
            while(p[j]-p[a]>cap) --j;
            assert(j>=a);
            end[a]=a+1;
            cost[a]=1+cost[a+1];
            if(j>a+2 && 2+cost[j]<cost[a]) {
                cost[a]=2+cost[j];
                end[a]=j;
            }
            assert(cost[a]>=cost[a+1]);
        }
        int k=0;
        for(int a=0;a<w;a=end[a]) {
            if(end[a]==a+1) {stats[2]++;++k;}
            else {take(a,end[a],false);k+=2;}
        }
        assert(k==cost[0]);
    }
};
extern "C" void scan(int n,const i* x,i* output) {
    Row r;
    for(int i0=0;i0<n;++i0,x+=w) {
        for(int offset=0;offset<=1;++offset) {
            r.p[0]=0;
            for(int j=0;j<w;++j) {
                assert(x[j]>=-32768 && x[j]<32768);
                r.p[j+1]=r.p[j]+x[j]*(x[j]+offset);
            }
            r.stats=output+offset*12;
            r.dyad(0,w);
            r.stats+=6;
            r.best();
        }
    }
}
