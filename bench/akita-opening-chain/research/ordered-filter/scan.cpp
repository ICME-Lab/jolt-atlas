// I0503. Independent uniform subsets of dyadic buckets and a sign per block.
#include <cassert>
#include <cstdint>
#include <random>
#include <vector>
using i=int64_t;
extern "C" void scan(const int16_t* x,int n,int m,int b,int w,int seed,i* out,i* local) {
    assert(n%m==0 && b>=w && (b&(b-1))==0);
    std::mt19937_64 prg(seed);
    std::vector<int> last(b,-1);
    for(int row=0;row<n/m;++row,x+=m) {
        i sign=(prg()&1)?1:-1;
        for(int k=0;k<w;++k) {
            int p;
            do p=int(prg()&(b-1)); while(last[p]==row);
            last[p]=row;
            i* a=out+m*p;
            if(sign>0)for(int j=0;j<m;++j)a[j]+=x[j];
            else for(int j=0;j<m;++j)a[j]-=x[j];
            local[p]+=sign;
        }
    }
}
