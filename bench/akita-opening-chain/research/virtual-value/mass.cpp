// I0481. Integer mass with the diagonal absorbing the remaining units.
#include <cstdint>
#include <algorithm>
#include <cassert>
#include <cmath>
using I = int64_t;

extern "C" I put(int n, int b, const double* a, const I* tab, int32_t* out) {
    I peak=0, m=I(1)<<b;
    for (int i=0;i<n;++i,a+=n,out+=n) {
        I top=I(*std::max_element(a,a+i+1));
        I g[1024], u=0;
        for (int j=0;j<=i;++j) {
            assert(I(a[j])==a[j]);
            g[j]=top-I(a[j]);
            u=std::max(u,g[j]);
        }
        auto mass=[&](I t) {
            I s=0;
            for (int j=0;j<=i;++j)
                if (g[j]+t<131072) s+=tab[g[j]+t];
            return s;
        };
        I t=std::max(I(0),I(std::ceil(1912.0167363284247*std::log(double(mass(0))/m))));
        I z=mass(t);
        if (z>m) {
            do { z=mass(++t); } while (z>m);
        } else {
            while (t && mass(t-1)<=m) z=mass(--t);
        }
        assert(z<=m && (!t || mass(t-1)>m));
        peak=std::max(peak,t+u);
        assert(t+u<131072);
        I total=0;
        for (int j=0;j<=i;++j) {
            out[j]=int32_t(tab[g[j]+t]+(i==j?m-z:0));
            assert(out[j]>=0);
            total+=out[j];
        }
        assert(total==m);
    }
    return peak;
}
