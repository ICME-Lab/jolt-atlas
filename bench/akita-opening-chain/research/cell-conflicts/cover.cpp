// I0334. Each complete class in a batch is a separate certificate.
#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdint>
using i64 = std::int64_t;
using i32 = std::int32_t;
constexpr int N = 8, kinds = 5, D = 128;

extern "C" void cover(int n, int count, const i32* ids, const i32* q, const i32* k,
                      const i64* scores, const i64* cut, i64* out, i64* sample) {
    for (int base=0; base<count; base+=N) {
        int m=std::min(N,count-base), x[N], y[N];
        i64 slack[N];
        unsigned adj[kinds][N]={};
        for (int a=0; a<m; ++a) {
            x[a]=ids[base+a]/n;
            y[a]=ids[base+a]%n;
            slack[a]=cut[x[a]]-scores[x[a]*n+y[a]];
            assert(0<=y[a] && y[a]<=x[a] && x[a]<n && slack[a]>=0);
            for (int b=0; b<a; ++b) {
                auto qi=q+x[a]*D, qj=q+x[b]*D, ki=k+y[a]*D, kj=k+y[b]*D;
                i64 one=0, two=0, eight=0;
                for (int r=0; r<64; r+=4) {
                    i64 w=0;
                    for (int j=r; j<r+4; ++j) {
                        i64 u=i64(qi[j]-qj[j])*(kj[j]-ki[j]);
                        i64 v=i64(qi[j+64]-qj[j+64])*(kj[j+64]-ki[j+64]);
                        one+=std::max<i64>(0,u)+std::max<i64>(0,v);
                        two+=std::max<i64>(0,u+v);
                        w+=u+v;
                    }
                    eight+=std::max<i64>(0,w);
                }
                const i64 s=slack[a]+slack[b];
                const bool live=y[b]<=x[a] && y[a]<=x[b];
                const bool cross=scores[x[a]*n+y[b]]>cut[x[a]] && scores[x[b]*n+y[a]]>cut[x[b]];
                assert(one>=two && two>=eight && (!cross || eight>s));
                const bool edge[]={one>s,two>s,eight>s,live && two>s,cross};
                for (int h=0; h<kinds; ++h) {
                    adj[h][a]|=unsigned(edge[h])<<b;
                    adj[h][b]|=unsigned(edge[h])<<a;
                }
            }
        }
        for (int h=0; h<kinds; ++h) {
            unsigned members[N]={};
            int groups=0, edges=0;
            for (int a=0; a<m; ++a) {
                int c=0;
                while (c<groups && (members[c]&~adj[h][a])) ++c;
                if (c==groups) ++groups;
                members[c]|=1u<<a;
                edges+=std::popcount(adj[h][a]);
                if (!base) sample[h*N+a]=adj[h][a];
            }
            const auto p=out+h*(N+2);
            p[0]+=m*(m-1)/2;
            p[1]+=edges/2;
            unsigned used=0;
            for (int c=0; c<groups; ++c) {
                const auto mask=members[c];
                assert(mask && !(mask&used));
                used|=mask;
                for (auto bits=mask; bits; bits&=bits-1) {
                    int a=std::countr_zero(bits);
                    assert((mask&~(adj[h][a]|(1u<<a)))==0);
                }
                ++p[1+std::popcount(mask)];
            }
            assert(used==(1u<<m)-1);
        }
    }
}
