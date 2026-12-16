// I0496. Two words of 24 bits at a time, roles in blocks of 64.
#include <algorithm>
#include <cassert>
#include <cstdint>
namespace {
constexpr int B=65536,b=255,D=B*256;
using U=uint64_t;
int ones(U a){return __builtin_popcountll(a);}
int one(int r,int t){
    int l=std::max({0,(r+b-B)/b,t-b*(B-1)});
    int h=std::min({B-1,r/b,t});
    if(l>h)return -1;
    int y=l+(t-l)%b;
    if(y>h)return -1;
    int x=r-b*y,z=(t-y)/b;
    assert(x>=0 && x<B && z>=0 && z<B && r==x+b*y && t==y+b*z);
    assert((t-y)%b==0);
    return y;
}
void escape(int r,int t){
    int a=r/B,x=r%B,e=t>=B*b,c=(t-e*B)%b,z=(t-e*B)/b;
    assert(0<=x && x<B && 0<=z && z<B && a>=0 && a<256 && c>=0 && c<b);
    assert(x+B*a==r && c+b*z+B*e==t);
}
int index_bits(int k){return 2*(31-__builtin_clz(unsigned(k+1)))+1;}
}
extern "C" void visit(int n,const int32_t *v,const U *bank,const int *ranks,U *price,U *summary){
    for(int i=0;i<n;i++){
        U high=0,low=0,miss=0;
        for(int j=0;j<64;j++){
            int r=v[128*i+j],t=v[128*i+j+64];
            int a=one(r,t),c=one(t,r);
            assert(r>=0 && t>=0 && r<D && t<D);
            if(a<0)escape(r,t);
            if(c<0)escape(t,r);
            U bit=U(1)<<j;
            if(a<0 && c<0)miss|=bit;
            else if(a<0)high|=bit;
            else if(c<0)low|=bit;
            if(a>=0 && a+b<B && r-b*a>=b*b && t-a>=b)summary[7]++;
            if(a<0 && (r<65536 || r>=D-65536))summary[8]++;
            if(a<0 && (t<65536 || t>=D-65536))summary[9]++;
        }
        summary[0]++;
        summary[1]+=ones(miss);
        summary[2]+=ones(high);
        summary[3]+=ones(low);
        summary[4]+=high && low;
        summary[5]+=!high && !low && !miss;
        summary[6]=std::max(summary[6],U(ones(low|high)));
        for(int m=0;m<7;m++){
            auto p=price+8*m;
            U best=0;
            int len=0;
            if(m>=1 && m<=5){
                int limit=m==1?2:m==2?14:m==3?128:256;
                int prev=1000000,ex=1000;
                for(int k=0;k<limit;k++){
                    U mask=bank[k];
                    int e=ones((high&~mask)|(low&mask)|miss);
                    int header=ranks[e]+e+1+17*e+index_bits(k);
                    if((m==5 && header<prev)||(m!=5 && e<ex)){
                        best=mask;
                        len=index_bits(k);prev=header;ex=e;
                    }
                    if(ex==ones(miss))break;
                }
            }else if(m==6){best=high;len=ranks[ones(high)]+ones(high)+1;}
            U forced=(high&~best)|(low&best);
            int count=ones(miss|forced);
            p[0]+=count;p[1]+=len;p[2]+=count+1+ranks[count];
            p[3]+=17*count;p[4]+=!count;p[5]+=ones(best);
            p[6]+=!!best;p[7]+=!!forced;
        }
    }
}
