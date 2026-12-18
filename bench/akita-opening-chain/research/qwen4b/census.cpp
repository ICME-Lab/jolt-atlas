// I0652. Signed bits per physical 512-square tile, including zero padding.
#include <cstdint>
extern "C" int census(const double *w,int n,int m,int64_t *counts) {
    if(m<=0||m%512||n<=0)return 1;
    for(int i=0;i<n;i++) {
        for(int k=0;k<m/512;k++) {
            int64_t *h=counts+((i/512)*(m/512)+k)*18;
            for(int j=0;j<512;j++,w++) {
                if(*w< -65536||*w>65535)return 2;
                const int x=int(*w);
                if(*w!=x)return 3;
                const unsigned t=x<0?unsigned(~x):unsigned(x);
                const int bits=t?33-__builtin_clz(t):1;
                h[bits]++;
            }
        }
    }
    if(n%512)for(int k=0;k<m/512;k++)
        counts[((n/512)*(m/512)+k)*18+1]+=(512-n%512)*512;
    return 0;
}
