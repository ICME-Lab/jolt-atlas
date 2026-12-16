// I0521. Q10 residuals in units of 2^-32. All wide decisions use integers.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
using z = int64_t;
using w = __int128_t;
constexpr z B = 65536, n = 1024;
constexpr w eps = w(4295) << 62;
static w sq(z v) { return w(v)*v; }
static z rn(z x, z d) { return x < 0 ? -((-x+(d-1)/2)/d) : (x+d/2)/d; }
struct Point { z d,a,k,c; };
static Point ceilGrid(w s, z q) {
    // Seed only. The exact two-sided comparison fixes t.
    z t = z(std::sqrt(double(s)/double(q)));
    while (sq(t)*q < s) ++t;
    while (t>0 && sq(t-1)*q >= s) --t;
    if (t<=B) return {B,0,0,0};
    z k=64-__builtin_clzll((t-1)/B), m=z(1)<<k, step=m-1;
    assert(k<=32);
    z left=m*B/2;
    z first=(left-B+step-1)/step+1;
    z c=std::max(first,(t-B+step-1)/step);
    z d=B+step*c;
    z a=c==first ? left : d-step;
    assert(c<=B && a<t && t<=d && d-a>=step && d-a<2*step);
    return {d,a,k,c};
}
static void one(z R, const z *x, int32_t *h, z *o, w eps=::eps) {
    w s=eps;
    for (int i=0;i<n;++i) {
        assert(std::abs(x[i])<(z(1)<<58));
        s+=sq(x[i]);
    }
    assert(s<(w(1)<<116) && 8192<=R && R<=131072);
    auto p=ceilGrid(s,R*R+256), top=ceilGrid(s,R*R);
    assert(p.d==top.d || p.d==top.a);
    for (int pass=0;pass<2;++pass,p=top) {
        z d=p.d,a=p.a,high=0,peak=0;
        w S=0,M=0;
        for (int i=0;i<n;++i) {
            z v=rn(x[i],d);
            assert(std::abs(v)<(1<<27));
            h[i]=int32_t(v);
            z u=x[i]-v*d;
            assert(-d<=2*u && 2*u<d);
            S+=sq(v);
            M+=w(v)*u;
            high+=v<-32768 || v>32767;
            peak=std::max(peak,std::abs(v));
        }
        auto score=[&](z t){return 2*w(t)*(d*S+M)-sq(t)*(S+sq(R))+eps;};
        if (score(d)>0) {assert(!pass && d==top.a);continue;}
        assert(a>0 && S<=(w(1)<<56) && S*sq(d)<=(w(1)<<116));
        assert(-(w(1)<<62)<=M && M<=(w(1)<<62));
        z changed=0,l1=0;
        if (score(a)<=0) {
            w delta=0;
            for (int i=0;i<n;++i) {
                z j=rn(x[i],a)-h[i];
                changed+=j!=0;
                l1+=std::abs(j);
                delta+=2*w(j)*(x[i]-a*h[i])-a*sq(j);
            }
            assert(changed>0 && score(a)+a*delta>0);
        }
        z data[]={d,a,p.k,p.c,top.d,z(S),z(M),pass,changed,l1,high,peak};
        std::copy_n(data,12,o);
        return;
    }
    std::abort();
}
extern "C" void radius(z R,z rows,const z *x,int32_t *h,z *out) {
    for (z i=0;i<rows;++i) one(R,x+n*i,h+n*i,out+12*i);
}
