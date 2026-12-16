// I0535. Best constant shift per channel for an exact signed interval.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>
using I = int64_t;

extern "C" void scan(int n,int m,const int32_t* w,int k,const int* widths,I* hist) {
    std::vector<int32_t> a(m);
    for(int i=0;i<n;++i,w+=m) {
        std::copy(w,w+m,a.begin());
        std::sort(a.begin(),a.end());
        for(int q=0;q<k;++q) {
            auto h=hist+7*q;
            const int half=1<<(widths[q]-1);
            if(a.front()>=-half && a.back()<half)continue;
            int out=int(std::lower_bound(a.begin(),a.end(),-half)-a.begin())+
                    int(a.end()-std::lower_bound(a.begin(),a.end(),half));
            h[0]+=out;
            h[1]++;
            h[2]=std::max(h[2],I(out));
            int best=m-out,shift=0;
            if(a.back()-a.front()<2*half) {
                best=m;
                shift=a.front()+half;
            } else {
                for(int j=0,t=0;j+best<m;++j) {
                    if(j && a[j]==a[j-1])continue;
                    t=std::max(t,j+best);
                    while(t<m && a[t]-a[j]<2*half)++t;
                    if(t-j>best) {
                        best=t-j;
                        shift=a[j]+half;
                    }
                }
            }
            h[3]+=m-best;
            h[4]+=shift!=0;
            h[5]=std::max(h[5],std::abs(I(shift)));
            h[6]+=best<m;
            assert((!shift&&best==m-out) ||
                    int(std::lower_bound(a.begin(),a.end(),shift+half)-
                        std::lower_bound(a.begin(),a.end(),shift-half))==best);
        }
    }
}
