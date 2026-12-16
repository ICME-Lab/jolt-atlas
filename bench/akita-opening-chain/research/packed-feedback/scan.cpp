// I0514. Audit ties, independent packed labels and the structured query shortcut.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
using i = int64_t;
constexpr i B=65536,T=4096,V=128;
static i divide(i x,i y){return x>=0?x/y:-((-x+y-1)/y);}
static i near(i x,i y){return divide(x+y/2,y);}
extern "C" void evaluate(i mode,i gain,const i* e,const i* s,const i* j,const i* axis,
    const i* values,i* out,i* charge){
    const bool wide=mode<5,paired=mode==1 || mode==2 || mode==5 || mode==6 || mode==7;
    const i W=9, L=128;
    const i b=wide?2:128, a=B/b;
    i bank[10][V][V]={},top=0;
    for(int t=0;t<T;++t){
        const i jump=t?std::min(W+1,e[t]-e[t-1]):0;
        if(jump)for(i g=W;g>=0;--g)for(int p=0;p<V;++p)for(int c=0;c<V;++c)
            bank[g][p][c]=g>=jump?bank[g-jump][p][c]:0;
        const i gate=j[t],p=axis[t],h=wide?L:gate,w=wide?gate:1;
        const i k=wide?32768:std::max(i(1),gate)*2;
        const i M=(wide?(i(1)<<23):B)*s[t],drive=wide?M:M*gate/L;
        const i width=mode==9?a:k;
        const i step=mode==9?(B*(k-1)+a-2)/(a-1):B;
        const i du=B+step*(width-1),dy=mode==0?du:B*b;
        const i F=(dy+b*k-b)/2;
        const i C=mode==2 || mode==6?du/2+B-a:mode==7?du/2+a*(F%b):(du+B-a)/2;
        assert(du>=B*k && du<=B*k+510 && du<=(wide?i(1)<<31:i(1)<<25));
        const i diagonal=L*h*w*(1<<W);
        assert(diagonal%b==0 && (du+B-a>0) && 0<b*k && b*k<=B);
        for(int c=0;c<V;++c){
            i old=0;
            for(int g=0;g<=W;++g)old+=bank[g][p][c]*(1<<(W-g));
            const i m=drive*gain*values[t*V+c]-h*old,l=L*old;
            i u=0,y=0;
            if(!paired){
                u=near(m,du);
                y=near(l+diagonal*u,dy);
                if(mode!=0){
                    const i r=m+du/2-du*u,s0=l+diagonal*u+dy/2-dy*y;
                    const i j0=std::min(width-1,r/step),t0=s0/B;
                    const i mid=b*j0+t0,x=r-step*(mid/b),z=s0-B*(mid%b);
                    assert(0<=mid && mid<b*width && 0<=x && x<B && 0<=z && z<B);
                    assert(s0%b==0 && 0<=s0/b && s0/b<B);
                    charge[6]+=t0!=0;
                    charge[7]+=j0>0 && x+step<B;
                    charge[8]+=mid;
                }
            }else{
                const i x=((m+C)-a*((l+F)%B))&(B-1);
                const i v=(m+C-x)/a;
                u=divide(v,b*k);
                const i j0=v-b*k*u;
                const i r=l+diagonal*u+F-j0;
                assert(r%b==0);
                y=divide(r/b,B);
                const i z=r/b-B*y;
                assert(0<=x && x<B && 0<=j0 && j0<b*k && 0<=z && z<B);
                assert(m+C==du*u+x+a*j0 && l+diagonal*u+F==dy*y+j0+b*z);
                assert(std::abs(m-du*u)<=C && std::abs(l+diagonal*u-dy*y)<=F);
                assert(j0+(b*k-1-j0)==b*k-1 && b*k-1-j0<B);
                const i t0=((l+F)%b+b)%b;
                assert(u==divide(m+C-a*t0,du));
                charge[0]+=u!=near(m,du);
                charge[6]+=(u!=near(m,du) && (m+du/2)%du==0);
                charge[7]+=t0!=(F%b);
                if(mode==7)assert(u==near(m,du));
                charge[1]+=y!=near(l+diagonal*u,dy);
                charge[2]+=j0;
                if(gate==0 && !wide)assert(u==0);
            }
            if(gate==0 && !wide)assert(u==0);
            bank[0][p][c]+=h*w*u;
            top=std::max(top,std::abs(bank[0][p][c]));
            out[t*V+c]=u;
            out[T*V+t*V+c]=y;
            charge[3]=std::max(charge[3],std::abs(m));
            charge[4]=std::max(charge[4],std::abs(l+diagonal*u));
            if((t%241==0 || t==T-1) && c==t%128){
                __int128 sum=0;
                for(int r=0;r<=t;++r)if(axis[r]==p && e[t]-e[r]<=W)
                    sum+=(__int128(1)<<(W-e[t]+e[r]))*j[r]*(wide?L:1)*out[r*V+c]*L;
                assert(sum==l+diagonal*u);
            }
        }
    }
    assert(__int128(top)*1024*L+(i(1)<<50)<INT64_MAX);
    charge[5]=top;
}
