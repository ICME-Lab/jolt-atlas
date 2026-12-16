// I0528. Compare exact raw heads at a common registered scale.
// Reuse the integer square and mass search of I0476.
#include "../head-cells/scan.cpp"
constexpr i Q=65437, H=32718;
static i power(i x, const i* a) {
    i sum=0;
    for (int k=0;x;++k) {
        assert(k<31);
        i e=x%2==0?0:2-(x&3);
        sum+=e*a[k];
        x=(x-e)/2;
    }
    return sum;
}
extern "C" void calc(i rows0,const i *z,const i *A,const i *C,i v,u cap,
                     const u *hi,const i *ks,const i *pr,i count,i nu,i *out,i *meta) {
    for(i j=0;j<rows0;++j,z+=128,A+=128,C+=128,meta+=12){
        wide r=wide(4295)<<(2*v-25);
        for(i k=0;k<128;++k)r+=wide(z[k])*z[k];
        assert(r<=cap && r>0);
        wide d=r<<19;
        double inv=1./std::sqrt(double(d));
        i at=std::lower_bound(hi,hi+count,u(r))-hi;
        assert(at<count);
        i q=pr[at],e=ks[at];
        assert(e<=nu && nu<=20 && e>=-12 && q%8==5);
        meta[0]=at;
        meta[1]=e;
        i slope[31];
        for(i k=0;k<31;++k)slope[k]=nearest(Q<<k,d,inv);
        for(int k=0;k<64;++k) {
            i x=z[k],y=z[k+64],a=A[k],b=C[k],c=C[k+64],f=A[k+64];
            auto save=[&](i mode,i l,i t) {
                assert(std::abs(l)<32768 && std::abs(t)<32768);
                i *w=out+(rows0*mode+j)*128+k;
                w[0]=l; w[64]=t;
            };
            save(0,nearest(a*x+b*y,d,inv),nearest(c*x+f*y,d,inv));
            for (int mode=1;mode<=2;++mode) {
                i s=mode==1?nu:std::max(i(0),e);
                i h=i(1)<<s, m=i(1)<<(s-e);
                auto one=[&](i aa,i bb) {
                    i n=m*(up(aa,h)*x+up(bb,h)*y);
                    meta[mode+1]=std::max(meta[mode+1],std::abs(n));
                    i w=up(n,q), t=n+q/2-w*q, stride=(q-65536)/255;
                    i top=std::min(i(255),t/stride);
                    assert(0<=t && t<q && t-top*stride<65536 && stride*255+65536==q);
                    return w;
                };
                save(mode,one(a,b),one(c,f));
            }
            for (int mode=3;mode<=4;++mode) {
                auto coeff=[&](i t) {
                    assert(std::abs(t)<(1<<29));
                    return mode==3?nearest(t*Q,d,inv):power(t,slope);
                };
                i m=coeff(256*a-11*c)*x+coeff(256*b-11*f)*y;
                i n=coeff(256*c-9*a)*x+coeff(256*f-9*b)*y;
                i peak=std::max(std::abs(m),std::abs(n));
                assert(peak<(i(1)<<47));
                meta[mode+1]=std::max(meta[mode+1],peak);
                i l=(m%Q+14570*(n%Q))%Q;
                i h=l-up(l,Q)*Q;
                i t=256*(m-h)+11*n, u=9*(m-h)+256*n;
                assert(std::abs(h)<=H && t%Q==0 && u%Q==0);
                t/=Q;u/=Q;
                i o=up(t,Q),p=up(u,Q);
                assert(std::abs(t-Q*o)<=H && std::abs(u-Q*p)<=H);
                assert(m==h+256*t-11*u && n==256*u-9*t);
                i r0=256*m+11*n-Q*Q*o, r1=9*m+256*n-Q*Q*p;
                assert(std::abs(r0)<=2149343574LL && std::abs(r1)<=2141262228LL);
                meta[mode+3]+=int(2*std::abs(r0)>Q*Q)+int(2*std::abs(r1)>Q*Q);
                meta[mode+5]=std::max(meta[mode+5],std::abs(r0));
                meta[mode+7]=std::max(meta[mode+7],std::abs(r1));
                save(mode,o,p);
            }
        }
    }
}
