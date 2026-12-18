// I0645. Check the crossing itself in integer arithmetic. x is a complete row.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
using I = int64_t;
using T = __int128_t;
static constexpr I B=65536;
static T sq(I a){return T(a)*a;}
static I rn(I x,I d){I t=x+d/2;return t/d-I(t%d<0);}
static I ceildiv(I x,I d){return (x+d-1)/d;}
static int solve(int rows,int n,int k,int scale,const I* x,I* h,I* stats,const I* physical){
    if(rows<1||!(n==2560||n==1024||(n==128&&physical))||k<256||k>2048||scale<32||scale>44)return 1;
    I A=I(n)*k*k;
    T regular=T(n)*4295<<(2*scale-32);
    for(int t=0;t<rows;t++,x+=n,h+=n,stats+=8){
        T E=physical?(sq(physical[t])+500000)/1000000:regular;
        T Z=E;
        for(int j=0;j<n;j++){
            if(x[j]<=-(I(1)<<57)||x[j]>=(I(1)<<57))return 2;
            Z+=sq(x[j]);
        }
        // Before this lower bracket even the largest possible rounding loss fails.
        I b=std::max<I>(1,std::sqrt(double(Z)/(A+n/4)));
        while(sq(b)*(A+n/4)<Z)b++;
        while(sq(b-1)*(A+n/4)>=Z)b--;
        auto pass=[&](I d){
            T r=sq(d)*A;
            for(int i=0;i<n;i++){
                h[i]=rn(x[i],d);
                r+=sq(x[i]-d*h[i]);
            }
            return r>=Z;
        };
        I d=0,a=0,m=1,c=0,count=0;
        for(;;){
            if(++count>64||b>(I(1)<<51))return 3;
            while(m*B<b)m*=2;
            if(m==1){d=B;a=0;c=0;}
            else{
                I start=ceildiv(B*(m/2-1),m-1)+1;
                c=std::max(start,ceildiv(b-B,m-1));
                d=B+(m-1)*c;
                a=c==start?m*B/2:d-(m-1);
                if(c>B||d<b||a>=b)return 4;
            }
            if(pass(d))break;
            b=d+1;
        }
        I vmax=0,wide=0,S=0; T cross=0,previous=0,prior=0;
        for(int j=0;j<n;j++){
            I v=h[j];
            if(std::abs(v)>98304)return 5;
            S+=v*v;
            I r=x[j]-d*v;
            if(-d>2*r||2*r>=d)return 6;
            cross+=T(r)*v;
            wide+=v< -32768||v>32767;
            vmax=std::max(vmax,I(std::abs(v)));
            if(a){
                previous+=sq(x[j]-a*rn(x[j],a));
                prior+=sq(x[j]-a*v);
            }
        }
        if(2*S>=I(n)*(2*k*k+2*k+1))return 7;
        if(a&&sq(a)*A+previous>=Z)return 8;
        if(2*T(d)*(T(d)*S+cross)-sq(d)*(S+A)+E>0)return 9;
        stats[0]=d;stats[1]=m;stats[2]=vmax;stats[3]=wide;stats[4]=count;
        stats[5]=a&&sq(a)*A+prior>=Z;
        stats[6]=cross>=(T(1)<<61)||cross<=-(T(1)<<61);
        stats[7]=S;
    }
    return 0;
}
extern "C" int directions(int rows,int n,int k,int scale,const I* x,I* h,I* stats){
    return solve(rows,n,k,scale,x,h,stats,nullptr);
}
extern "C" int direct(int rows,const I* physical,const I* x,I* h,I* stats){
    return solve(rows,128,2048,32,x,h,stats,physical);
}
