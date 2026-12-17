// I0566 optional early rounds. Compare all 0, 1, leading samples
// after each prefix with the dense extension-field fold on a group.
#define HOST_TEST
#include "bulk.cu"
#include <cassert>
#include <cstdio>
#include <random>
int main(){
    std::mt19937_64 rng(914);
    auto randE=[&](){return E{rng()%modulus,rng()%modulus};};
    constexpr int bound=(1<<23)+(1<<21);
    unsigned checks=0;
    for(unsigned rep=0;rep<256;rep++){
        int x[128];E y[128];E a=randE(),b=randE();
        for(int i=0;i<128;i++){
            x[i]=rep<16 ? (i&int(rep))?bound:-bound:int(rng()%(2*bound+1))-bound;
            y[i]=signed_digit(x[i]);
        }
        E coef[81]={{1,0}};int width=1;
        for(int k=0;k<4;k++){
            int len=128>>k;
            E direct[3]{};
            for(int i=0;i<len;i+=2){
                E l=y[i],r=y[i+1];
                direct[0]=direct[0]+(a*l+b)*l;
                direct[1]=direct[1]+(a*r+b)*r;
                direct[2]=direct[2]+a*square(r-l);
            }
            for(int col=0;col<3;col++){
                E restored{};
                for(int m=0;m<width;m++){
                    I sum=0,sq=0;bool leading=false;
                    for(int off=0;off<128;off+=2<<k){
                        int v[16],n=2<<k,op=m+width*col;
                        for(int i=0;i<n;i++)v[i]=x[off+i];
                        for(;n>1;n/=2,op/=3){
                            int h=op%3;leading|=h==2;
                            for(int i=0;i<n/2;i++)v[i]=h==2?v[2*i+1]-v[2*i]:v[2*i+h];
                        }
                        sum+=v[0];sq+=I(v[0])*v[0];
                    }
                    assert(sq>=0 && sq<(I(1)<<58) && sum>=-128*bound && sum<=128*bound);
                    E value=a*E{U(sq),0};
                    if(!leading)value=value+b*signed_digit(int(sum));
                    restored=restored+coef[m]*value;
                }
                assert(restored.c0==direct[col].c0 && restored.c1==direct[col].c1);
                checks++;
            }
            E t=rep==0?E{}:rep==1?E{1,0}:randE();
            for(int i=0;i<len/2;i++)y[i]=fold(y[2*i],y[2*i+1],t);
            for(int m=0;m<width;m++){
                coef[m+2*width]=coef[m]*t*(t-E{1,0});
                coef[m+width]=coef[m]*t;
                coef[m]=coef[m]-coef[m+width];
            }
            width*=3;
        }
    }
    printf("%u grid samples matched on four successive axes\n",checks);
}
