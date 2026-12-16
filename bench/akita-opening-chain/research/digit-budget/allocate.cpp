// Offline conversion of Qwen3-0.6B BF16 projection rows. One block per budget.
// Descend the atom sizes. Within a phase, gains differ by 2 A^2 per step.
// The final gain of each column lies in one interval of this width.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
using namespace std;

struct Path {
    double x, end[3];
    int count[3], sign[3], nearest;
};

extern "C" void allocate(const uint16_t *src, int16_t *out, int size, int bits, int base,
                         int width, int cap, double *stats) {
    assert((base == 20 || base == 24) && size % width == 0 && width <= 1024);
    const int step[] = {base*base, base, 1}, first = base == 24 ? 0 : 1;
    static Path paths[65536];
    static int oldBits = -1, oldBase = -1;
    if (bits != oldBits || base != oldBase) {
        oldBits = bits; oldBase = base;
        for (int v=0; v<65536; ++v) {
            Path &p = paths[v];
            p = {};
            uint32_t raw = uint32_t(v)<<16;
            float f;
            __builtin_memcpy(&f, &raw, 4);
            p.x = ldexp(double(f), bits);
            if (!(abs(p.x) <= 6000)) continue;
            for (int a=first; a<3; ++a) {
                double stop = (step[a]+(a==2 ? 0 : step[a+1]))*0.5;
                while (true) {
                    double r = p.x - p.nearest;
                    if (abs(r) < stop || (abs(r)==stop && r<0)) break;
                    p.sign[a] = r>0 ? 1 : -1;
                    p.end[a] = step[a]*(2*abs(r)-step[a]);
                    p.nearest += p.sign[a]*step[a];
                    ++p.count[a];
                    assert(p.count[a]<320);
                }
            }
            assert(p.nearest == int(floor(p.x+0.5)));
        }
    }
    const Path *path[1024];
    int take[1024], idx[1024];
    for (int row=0; row<size; row+=width) {
        int total[3]={};
        for (int i=0; i<width; ++i) {
            const auto &p=paths[src[row+i]];
            assert(abs(p.x)<=6000);
            path[i]=&p;
            for (int a=first;a<3;++a) total[a]+=p.count[a];
        }
        int used=0, cut=first, cost=total[0]+total[1]+total[2];
        while (cut<3 && used+total[cut]<=cap) used+=total[cut++];
        if (cut<3) {
            int hist[320]={}, drop=used+total[cut]-cap;
            for (int i=0;i<width;++i) ++hist[path[i]->count[cut]];
            int active=width-hist[0], level=0;
            while (active && drop>=active) {
                drop-=active;
                active-=hist[++level];
            }
            int k=0;
            for (int i=0;i<width;++i) {
                take[i]=max(0,path[i]->count[cut]-level);
                if (take[i]) idx[k++]=i;
            }
            assert(k==active && (!drop || drop<k));
            if (drop) {
                nth_element(idx,idx+drop,idx+k,[&](int i,int j) {
                    double x=path[i]->end[cut], y=path[j]->end[cut];
                    return x==y ? i>j : x<y;
                });
                for (int i=0;i<drop;++i) --take[idx[i]];
            }
        }
        double low=numeric_limits<double>::infinity(), high=0;
        int paid=0, worse=0;
        for (int i=0;i<width;++i) {
            const auto &p=*path[i];
            int z=0;
            for (int a=first; a<3 && a<=cut; ++a) {
                int n=a==cut ? take[i] : p.count[a];
                if (n) {
                    low=min(low,p.end[a]+2.0*step[a]*step[a]*(p.count[a]-n));
                    paid+=n;
                    z+=p.sign[a]*step[a]*n;
                }
            }
            assert(abs(z)<32768);
            out[row+i]=int16_t(z);
            double r=abs(p.x-z), r0=abs(p.x-p.nearest);
            for (int a=first;a<3;++a) high=max(high,step[a]*(2*r-step[a]));
            stats[5]+=z!=p.nearest;
            stats[6]+=r>r0;
            worse+=r>r0;
            stats[7]+=r0*r0;
            stats[8]+=r*r;
            stats[9]=max(stats[9],r);
            stats[10]=max(stats[10],double(abs(z)));
            stats[11]+=p.x*p.x;
        }
        assert(paid==min(cap,cost) && low>=high && (paid==cap || high==0));
        stats[0]+=cost;
        stats[1]+=paid;
        stats[2]=max(stats[2],double(cost));
        stats[3]+=cost>cap;
        stats[4]+=worse>0;
        stats[12]+=cut<2;
        stats[13]+=cut==0;
        stats[14]=max(stats[14],high);
    }
}
