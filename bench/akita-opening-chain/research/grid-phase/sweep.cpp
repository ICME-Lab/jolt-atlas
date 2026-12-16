// Integer rank-one quantization of signed BF16 gains times a Q20 phase list.
// For each scheduled joint scale, enumerate the phase ray and its optimal gains.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <queue>
#include <vector>
using namespace std;
using I = __int128_t;
using L = int64_t;

struct Cross {
    int id, mag, odd;
    bool operator<(const Cross &v) const {
        return L(odd)*v.mag < L(v.odd)*mag;
    }
};
static int nearest(I num, I den, int lim) {
    return int(min<I>(lim,(2*num+den)/(2*den)));
}

struct Fit {
    I D=1, best=0, gg=0, bestH=0;
    L aa=0, ag=0, bestA=0;
    int maxa=0;
    L passed=0, updated=0;
    vector<int> a, winner;
    priority_queue<Cross> next;
    void test(int n,const int *g,L bb,L bh,bool seed=false) {
        if (!bb) return;
        // Optimizing over real gains gives a rigorous lower bound.
        if (gg*((I(bh)*bh+bb-1)/bb) <= -best*D) return;
        if (!seed) ++passed;
        if (a.empty()) {
            a.resize(n);
            for (int i=0; i<n; ++i) {
                int v=abs(g[i]), t=nearest(I(v)*bh,D*bb,maxa);
                a[i]=t; aa+=L(t)*t; ag+=L(t)*v;
                if (t && !seed) next.push({i,v,2*t-1});
            }
        } else {
            while (!next.empty()) {
                auto e=next.top();
                if (I(2)*e.mag*bh>=D*bb*e.odd) break;
                next.pop(); ++updated; aa-=e.odd; ag-=e.mag;
                if (--a[e.id]) next.push({e.id,e.mag,e.odd-2});
            }
        }
        I cost=D*aa*bb-2*I(ag)*bh;
        if (cost<best) { best=cost; winner=a; bestA=aa; bestH=ag; }
        if (seed) {a.clear(); aa=ag=0;}
    }
};

extern "C" void solve(const int *g,const int *h,int n,int m,int maxa,int maxb,
                      const int *shift,int k,int *A,int *B,L *stats) {
    assert(n<=112 && m<=8192 && maxa<=32767 && maxb<=127);
    vector<Cross> events;
    events.reserve(m*maxb);
    L se=0,sd=0;
    for(int i=0;i<m;++i) {
        int v=abs(h[i]);
        assert(v<=1048576);
        if (!v) continue;
        for(int j=0;j<maxb;++j) events.push_back({i,v,2*j+1});
        int t=nearest(I(maxb)*v,1048576,maxb);
        se+=t*t; sd+=L(v)*t;
    }
    sort(events.begin(),events.end());
    vector<Fit> fits(k);
    for (int j=0;j<k;++j) {
        Fit &f=fits[j];
        f.maxa=maxa;
        f.D=I(1)<<shift[j];
        f.winner.assign(n,0);
        for (int i=0;i<n;++i) {
            assert(abs(L(g[i]))<=(L(100)<<24));
            f.gg+=I(g[i])*g[i];
        }
        f.test(n,g,se,sd,true);
    }
    L bb=0,bh=0,count=0;
    for (size_t i=0;i<events.size();++i) {
        auto e=events[i];
        L prev=bb;
        bb+=e.odd;
        assert(I(e.mag)*prev<=I(e.odd)*bh);
        bh+=e.mag;
        if (i+1<events.size() && !(e<events[i+1])) continue;
        ++count;
        for (auto &f:fits) f.test(n,g,bb,bh);
    }
    for (int j=0;j<k;++j) {
        auto &f=fits[j];
        stats[3*j]=count;stats[3*j+1]=f.passed;stats[3*j+2]=f.updated;
        for (int i=0;i<n;++i) A[j*n+i]=(g[i]<0?-1:1)*f.winner[i];
        L energy=0,align=0;
        for (int i=0;i<m;++i) {
            int u=f.bestA ? nearest(f.bestH*abs(h[i]),f.D*f.bestA,maxb):0;
            B[j*m+i]=(h[i]<0?-1:1)*u;
            energy+=u*u;align+=L(u)*abs(h[i]);
        }
        assert(f.best==f.D*f.bestA*energy-2*f.bestH*align);
    }
}
