// Arithmetic and the same non-power-of-two physical addresses as the GPU.
#define HOST_TEST
#include "bulk.cu"
#include <cassert>
#include <cstdio>
#include <random>
bool eq(E a,E b) {return a.c0==b.c0 && a.c1==b.c1;}
E apply(Triple v) {return v.x*(v.a*v.x+v.b);}
int main(){
    std::mt19937_64 gen(882);
    auto next=[&](){return E{gen()%modulus,gen()%modulus};};
    for (unsigned n=0;n<16384;n++) {
        E a=next(),b=next(),c=next(),d=next(),w=next(),t=next(),p=n%3?next():E{};
        E goal=w*fold(a*b,c*d,p);
        for(u mode=0;mode<3;++mode) {
            Pair q=term(a,b,c,d,w,mode);
            E expected=w*fold(a,c,t)*fold(b,d,t);
            E delta=w*(c*d-a*b);
            assert(eq(goal+(t-p)*delta+t*(t-E{1,0})*q.b,expected));
            assert(eq(q.a,mode==0?w*a*b:mode==1?w*c*d:E{}));
        }
        Triple x={a,b,c},y={d,n%2?w:b,next()},m=cubic(x,y);
        E f=apply(x),g=apply(y);
        E r=apply({fold(x.x,y.x,t),fold(x.a,y.a,t),fold(x.b,y.b,t)});
        assert(eq(m.x+t*(g-f-m.a-m.b+t*(m.a+t*m.b)),r));
        if(n%2==0)assert(eq(m.b,E{}));
        Both z{};E ref{};
        for(u j=0;j<32;++j){
          int val=n==0?-2097152:n==1?2097152:int(gen()%4194305)-2097152;
          E coeff=next();z.push(coeff,val);ref=ref+coeff*signed_digit(val);
        }
        assert(eq(z.end(),ref));
    }
    for(u n:{112u,151u,271u,512u}){
        u count=0;
        for(u i=0;i<((n+15)/16)*M*16;i++) for(u k=0;k<K;k++){
            int z=address(i,k,n);
            if(z<0)continue;
            u t=u(z)/V,v=u(z)%V;
            assert(t<n && ((t/16*M+v/K)*16+t%16)*K+v%K==i*K+k);
            count++;
        }
        assert(count==V*n);
    }
    printf("16384 trials, 4 address grids, all passed\n");
}
