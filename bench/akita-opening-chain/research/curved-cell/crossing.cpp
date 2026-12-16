// I0463. Unit-step radius sweep. The floating root only proposes an integer.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {
using I = std::int64_t;
constexpr I B=65536, m=2047, goal=16384*16384, limit=I(1)<<25;
constexpr int n=1024;
using Row=std::array<I,n+1>;

I tri(I j){return j*(j-1)/2;}
I sq(I x){return x*x;}
template<bool curve> I cut(I d,I a,I h){
    return d*h-d/2+(curve?tri(h-a):0);
}

template<bool curve> I code(I y,I d,I a,I l){
    I h;
    if constexpr(curve){
        const I disc=sq(2*d-1)+8*(y+d/2-d*a);
        if(disc<0) return -l-1;
        h=I((std::sqrt(double(disc))-(2*d-1))/2)+a;
        if(h>l+1)return l+1;
        if(h< -l-1)return -l-1;
        h-=cut<curve>(d,a,h)>y;
        h+=cut<curve>(d,a,h+1)<=y;
    }else h=y+d/2>=0 ? (y+d/2)/d : -((-y-d/2+d-1)/d);
    if(h>=-l && h<=l)
        assert(cut<curve>(d,a,h)<=y && y<cut<curve>(d,a,h+1));
    return std::clamp(h,-l-1,l+1);
}

// Find the least whole-row divisor. At the following step only
// the prefix before the first overflowing coordinate changes.
template<bool curve> void run(const I* src,const I* c,const I* prior,I* out,I* info){
    Row y,a,x;
    I L=2048;
    for(int i=0;i<=n;i++){
        assert(c[i]==1 || c[i]==2 || c[i]==4 || c[i]==8);
        y[i]=src[i]*c[i];
        assert(std::abs(y[i])<=(I(1)<<45));
        a[i]=prior[i];
        assert(std::abs(a[i])<=2048);
        L=std::max(L,2048*c[i]);
    }
    // The margin is a public rule and never depends on the observed predictor.
    const I J=std::max(L,I(4096));
    const I lo=L+(curve?J:0)+1;
    auto pass=[&](I d){
        I e=0;
        for(int i=0;i<=n;i++){
            I h=code<curve>(y[i],d,a[i],2048*c[i]);
            e+=sq(h*(8/c[i]));
            if(e>goal)return false;
        }
        return true;
    };
    I left=lo,right=limit;
    while(left<right){
        I mid=(left+right)/2;
        if(pass(mid))right=mid;
        else left=mid+1;
    }
    I d=left,energy=0;
    for(int i=0;i<=n;i++){
        x[i]=code<curve>(y[i],d,a[i],2048*c[i]);
        energy+=sq(x[i]*(8/c[i]));
    }
    assert(energy<=goal);
    int pivot=n+1;
    if(d>lo){
        for(int i=0;i<=n;i++){
            I z=code<curve>(y[i],d-1,a[i],2048*c[i]);
            I t=energy+sq(z*(8/c[i]))-sq(x[i]*(8/c[i]));
            assert(t>=energy && std::abs(x[i]-z)<=1);
            if(t>goal){pivot=i;break;}
            x[i]=z;
            energy=t;
        }
        assert(pivot<=n);
    }
    I high=0,w=0;
    for(int i=0;i<=n;i++){
        I h=out[i]=x[i],b=a[i];
        I v=d-(i<pivot && d>lo);
        I start=cut<curve>(v,b,h),end=cut<curve>(v,b,h+1);
        assert(v>=lo && start<=y[i] && y[i]<end && std::abs(h)<=2048*c[i]);
        I r=y[i]-start,u,z;
        if(i==pivot){
            I e=(d%2==0);
            I pos=h+1-e,neg=e-h;
            w=std::max(pos,neg);
            assert(w>=1 && w<=16385);
            u=pos>0 ? y[i]-cut<curve>(d-1,b,h+1) : r;
            z=u+B-w;
            assert((pos>0 ? 1-e-(B+u-z) : B+u-z-e)==-h);
            I hh=h+(pos>0?1:-1);
            assert(cut<curve>(d-1,b,hh)<=y[i] && y[i]<cut<curve>(d-1,b,hh+1));
            assert(energy+sq(hh*(8/c[i]))-sq(h*(8/c[i]))>goal);
        }else{
            I j=curve?h-b:0;
            I C=std::max(I(0),(v-(B-(curve?J:0))+m-1)/m),D=v-C*m;
            assert(std::abs(j)<=J && C<=D+j && D+j<=B && end-start==v+j);
            I k=C?std::min(m,r/C):0;
            u=r-C*k;
            z=u+B-D-j;
            if constexpr(curve)assert(u-z+B-D+b==h);
            if(C && i<n)high++;
        }
        assert(0<=u && u<B && 0<=z && z<B);
    }
    info[0]=d; info[1]=energy; info[2]=pivot; info[3]=w; info[4]=high;
}
}

extern "C" void crossing(int curve,int count,const I* src,const I* c,const I* a,I* out,I* info){
    for(int i=0;i<count;i++){
        if(curve)run<true>(src,c,a,out,info);
        else run<false>(src,c,a,out,info);
        src+=n+1; a+=n+1; out+=n+1; info+=5;
    }
}
