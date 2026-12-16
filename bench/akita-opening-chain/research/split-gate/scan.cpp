// I0510. Coordinate keys and independent integer prefix reconstruction.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
using i=int64_t;
constexpr i B=65536,A=16777216,C=8421248,L=128,T=4096;
static i divide(i v,i d) {
    return v>=0?v/d:-((-v+d-1)/d);
}
static i near(i x,i q){return divide(x+q/2,q);}
static void two(i m,i n,i& u,i& v) {
    i x=((m+C)-256*((n+C)%B))&(B-1);
    u=divide(m+C-x,A);
    i y=(m+C-x-A*u)/256;
    v=divide(n+C-y,A);
    i z=(n+C-y-A*v)/256;
    assert(0<=x && x<B && 0<=y && y<B && 0<=z && z<B);
    assert(A*u+x+256*y==m+C && A*v+y+256*z==n+C);
    assert(std::abs(m-A*u)<=C && std::abs(n-A*v)<=C);
}
static bool need(i m,i n,i u,i v,i d) {
    i r=m+d/2-u*d,s=n+d/2-v*d,c=(d-B)/(B-1);
    assert(0<=r && r<d && 0<=s && s<d && 0<c && c<B);
    i lo=std::max({i(0),-divide(B-1-r,c),s-c*(B-1)});
    i hi=std::min({B-1,r/c,s});
    i y=lo+(s-lo+c*B)%c;
    if(y>hi)return true;
    i x=r-c*y,z=(s-y)/c;
    assert(0<=x && x<B && 0<=z && z<B && y+c*z==s);
    return false;
}
// config per token: direction code, drive multiplier, write multiplier, divisor.
extern "C" void run(i W,i query,i gain,i flags,const i* exp,const i* axis,
    const i* input,const i* cfg,i* U,i* Y,i* cost){
    i bank[10][128][128]={};
    i biggest=0,top=0;
    for(int t=0;t<T;++t){
        int jump=t?int(std::min(i(10),exp[t]-exp[t-1])):0;
        if(jump)for(int g=9;g>=0;--g)for(int p=0;p<L;++p)for(int j=0;j<L;++j)
            bank[g][p][j]=g>=jump?bank[g-jump][p][j]:0;
        i p=axis[t],h=cfg[4*t],drive=cfg[4*t+1],write=cfg[4*t+2],d=cfg[4*t+3];
        i *u=U+t*L,*y=Y+t*L;
        for(int j=0;j<L;j+=2){
            i pre[2]={},m[2]={},n[2]={};
            for(int k=0;k<2;++k){
                for(int l=0;l<10;++l)pre[k]+=bank[l][p][j+k]*(i(1)<<(W-l));
                m[k]=drive*gain*input[t*L+j+k]-h*pre[k];
            }
            if(flags&1)two(m[0],m[1],u[j],u[j+1]);
            else for(int k=0;k<2;++k)u[j+k]=near(m[k],d);
            if(flags&4)cost[0]+=need(m[0],m[1],u[j],u[j+1],d);
            for(int k=0;k<2;++k){
                i update=h*write*u[j+k];
                bank[0][p][j+k]+=update;
                biggest=std::max(biggest,std::abs(bank[0][p][j+k]));
                n[k]=L*(pre[k]+(i(1)<<W)*update);
                top=std::max({top,std::abs(m[k]),std::abs(n[k])});
                cost[1]+=u[j+k]!=near(m[k],d);
            }
            if(flags&2)two(n[0],n[1],y[j],y[j+1]);
            else for(int k=0;k<2;++k)y[j+k]=near(n[k],query);
            for(int k=0;k<2;++k)cost[2]+=y[j+k]!=near(n[k],query);
            if((t%241==0 || t==T-1) && j==t%64*2){
                __int128 a=0;
                for(int r=0;r<=t;++r)if(axis[r]==p && exp[t]-exp[r]<=9)
                    a+=(__int128(1)<<(W-exp[t]+exp[r]))*cfg[4*r]*cfg[4*r+2]*U[r*L+j]*L;
                assert(a==n[0]);
            }
        }
    }
    assert(__int128(biggest)*2048*L+(i(1)<<50)<INT64_MAX);
    cost[3]=biggest;
    cost[4]=top;
}
