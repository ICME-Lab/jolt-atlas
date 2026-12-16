// I0476. Integer cells, nearest roots and the K=1 common-mass row.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
using i = int64_t;
using u = uint64_t;
using wide = __int128;
constexpr i J = 4294639621, R = 1<<20;

// An estimate selects a starting point. Only integer comparisons decide.
static i nearest(i a, wide d, double inv) {
    i z = std::abs(a);
    i r = i(z * inv + .5);
    wide t = wide(4)*z*z;
    while (r && (2*r-1)*wide(2*r-1)*d > t) --r;
    while ((2*r+1)*wide(2*r+1)*d <= t) ++r;
    return a < 0 ? -r : r;
}
static i up(i x, i m) {
    i v = x + m/2;
    return v/m - (v%m < 0);
}
static i root(i x) {
    i v = std::sqrt(double(x));
    while (v*v>x) --v;
    while ((v+1)*(v+1)<=x) ++v;
    return v;
}

extern "C" void heads(i n, const i* raw12, const i* z, const i* a, const i* b, i bits, i nu,
                      const u* high, const i* key, const i* prime, i count, u cap,
                      i* out, double* target, i* meta) {
    const i scale = 1L<<bits;
    for (i j=0; j<n; ++j,z+=128,raw12+=128,a+=128,b+=128,meta+=6,target+=128) {
        wide s=0;
        for (int k=0;k<128;++k) s+=wide(z[k])*z[k];
        assert(s<=cap);
        u f=u(s)+4295*scale*scale/32;
        wide d=wide(f)<<19;
        double inv = 1./std::sqrt(double(d));
        i at = std::lower_bound(high,high+count,f)-high;
        assert(at<count);
        i q = prime[at], e=key[at];
        assert(e<=nu && e>=-8 && q%8==5);
        i fine=std::max(i(0),nu-4);
        i exponent[3]={nu, e<=fine ? fine : nu, std::max(i(0),e)};
        meta[0]=at; meta[1]=e; meta[2]=nu; meta[3]=exponent[1]; meta[4]=exponent[2]; meta[5]=0;
        i x[2][128], den[2];
        for (int l=0;l<2;++l) {
            i sum=0;
            for (int k=0;k<128;++k) {
                i p=x[l][k]=l?up(z[k],scale):up(raw12[k],4096);
                assert(std::abs(p)<(1<<23));
                sum+=p*p;
            }
            i t=128*root(32*sum+4295);
            assert(t <= 1L+65535*32768L);
            if (t>=65536) {
                i m=std::max(i(1),(t-2)/65535);
                for (int sh: {1,2,4,8}) m|=m>>sh;
                t=65536+(2*((t-65536+m-1)/(2*m))+1)*m;
            }
            den[l]=t;
        }
        for (int k=0;k<128;++k) {
            int t=k^64;
            auto save=[&](int mode,i v) {
                assert(-32768<=v && v<32768);
                out[mode*n*128+128*j+k]=v;
            };
            for (int l=0;l<2;++l)
                save(l,up(a[k]*x[l][k]+b[k]*x[l][t],den[l]));
            i v=a[k]*z[k]+b[k]*z[t];
            target[k]=v*inv;
            save(2,nearest(v,d,inv));
            i dense=nearest(J*a[k],d,inv)*z[k]+nearest(J*b[k],d,inv)*z[t];
            save(3,up(dense,J));
            for (int l=0;l<3;++l) {
                i shift=exponent[l], h=1L<<shift, m=1L<<(shift-e);
                i w=m*(up(a[k],h)*z[k]+up(b[k],h)*z[t]);
                i u0=up(w,q);
                i rem=w+q/2-u0*q, c=(q-65536)/65535;
                i hi=std::min(i(65535),rem/c), low=rem-c*hi;
                assert(hi>=0 && low>=0 && low<65536 && rem<q);
                meta[5]=std::max(meta[5],std::abs(w));
                save(4+l,u0);
            }
        }
    }
}

extern "C" void rows(i n,const i *exp, const double *sc,const double *ref,double *stats) {
    constexpr double tau=1912.0167363284247; // only used to seed the search
    for (i j=0;j<n;++j,sc+=n,ref+=n) {
        i top=i(*std::max_element(sc,sc+j+1)),g[1024];
        i maxd=0;
        for (i k=0;k<=j;++k) {
            g[k]=top-i(sc[k]);
            maxd=std::max(maxd,g[k]);
        }
        auto weight=[&](i ix) { return ix>=131072?i(0):exp[ix]; };
        auto mass=[&](i t) {
            i value=0;
            for (i k=0;k<=j;++k) value+=weight(g[k]+t);
            return value;
        };
        i t=std::max(i(0),i(std::ceil(tau*std::log(double(mass(0))/R))));
        i z=mass(t);
        if (z>R) {
            do { z=mass(++t); } while(z>R);
        } else {
            while (t>0) {
                i v=mass(t-1);
                if (v>R) break;
                --t;z=v;
            }
        }
        assert(t<=32768 && (t==0 || mass(t-1)>R));
        double total=0, tv=0,se=0;
        for (i k=0;k<=j;++k) {
            double a=double(weight(g[k]+t)+(k==j?R-z:0))/R;
            total+=a;
            tv+=std::abs(a-ref[k]);
            se+=std::pow(a-ref[k],2);
        }
        assert(total==1);
        stats[0]+=tv/2;
        stats[1]=std::max(stats[1],tv/2);
        stats[2]+=se;
        stats[3]=std::max(stats[3],double(maxd+t));
        stats[4]+=(maxd+t>=131072);
    }
}
