// Cover shared integer intervals by two lookups of the same type.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>
using I = int64_t;
constexpr int M=1<<22;
struct Choice { uint16_t s, t, u, c1, shift; };
int main(int argc, char **argv) {
    assert(argc==4);
    const I B=atoi(argv[1]), limit=atoi(argv[2]), maxt=atoi(argv[3]);
    assert(2<=B && B<=65536 && 1<=limit && limit<=65535 && 1<=maxt && maxt<B);
    std::vector<Choice> tab(M+1);
    int left[3]={M-126,127*1024-126,M-4095};
    auto mark=[&](I m,I s,I t,I u,I C,I L) {
        if(m<127 || m>M || tab[m].s) return;
        I d=std::max<I>(0,L-s*m);
        assert(d<s && s*(m-1)+d<L && L<=s*m+d);
        tab[m]={(uint16_t)s,(uint16_t)t,(uint16_t)u,(uint16_t)(C-1),(uint16_t)d};
        --left[0];
        if(m<=127*1024) --left[1];
        if(m>=4096) --left[2];
    };
    printf("B,limit,t,offset,max_scale,uncovered_127_4194304,uncovered_127_130048,uncovered_4096_4194304,first,last\n");
    for(I t=1;t<=maxt && left[0];++t) {
        I rem=B%t;
        for(I u:{I(0),rem}){
            I q=(B-1-u)/t;
            int prior=left[0];
            // A successful width must be floor(L/s) or ceil(L/s).
            for(I s=1;s*t<=limit;++s) {
                I lo=std::max<I>(1,(126*s-B)/q+1);
                I hi=std::min<I>(B,((M+1)*s-1-B)/q);
                for(I C=lo;C<=hi;++C){
                    if(t>1 && std::gcd(C,t)!=1) continue;
                    I L=B+C*q,m=L/s;
                    mark(m,s,t,u,C,L);
                    if(L!=m*s) mark(m+1,s,t,u,C,L);
                }
            }
            if(prior!=left[0]){
                int a=127,b=M;
                while(a<=M && tab[a].s)++a;
                while(b>=127 && tab[b].s)--b;
                printf("%lld,%lld,%lld,%lld,%lld,%d,%d,%d,%d,%d\n",B,limit,t,u,limit/t,
                  left[0],left[1],left[2],a>M?0:a,b<127?0:b);
            }
            if(!rem || !left[0])break;
        }
    }
    int n=0;
    for(int m=127;m<=M;m++) {
        auto [s,t,u,c1,d]=tab[m];
        if(!s){
            if(n++<20)fprintf(stderr," %d",m);
            continue;
        }
        I C=1+I(c1),q=(B-1-u)/t;
        assert(0<=u && u<t && t*s<=limit && std::gcd(C,I(t))==1);
        assert(C<=B && d<s && I(s)*(m-1)+d<B+C*q && B+C*q<=I(s)*m+d);
    }
    fprintf(stderr," remaining %d B=%lld limit=%lld\n",n,B,limit);
    assert(n==left[0]);
}
