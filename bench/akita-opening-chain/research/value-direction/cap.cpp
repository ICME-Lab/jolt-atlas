// I0479. Integer sums of squares of the rows contracted at registration.
#include <cassert>
#include <cmath>
#include <cstdint>
using U = unsigned __int128;
using I = int64_t;

static I up(U x) {
    I a = std::sqrt(double(x));
    while (U(a)*a < x) ++a;
    while (a && U(a-1)*(a-1) >= x) --a;
    return a;
}

extern "C" void caps(const double* a, const I* g, I u, I d, I* out) {
    for (int i=0;i<1024;++i) {
        U s=0, t=0;
        for (int j=0;j<1024;++j) {
            I z = a[i*1024+j];
            assert(double(z)==a[i*1024+j] && std::abs(z)<(I(1)<<38));
            assert(z%d==0 && std::abs(g[j])<(I(1)<<18));
            U b=std::abs(z/d), c=b*std::abs(g[j]);
            s+=b*b;
            t+=c*c;
        }
        // s < 2^86, t < 2^122. The actual row bounds must fit int64.
        U v=U(u)*up(t)+64*U(up(s));
        assert(v < (U(1)<<62));
        out[i]=v;
    }
}
