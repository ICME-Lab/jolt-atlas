// A separate bottom-up cost computation. Do not use the greedy cover,
// prefix moments or the first implementation's center routine.
#include <algorithm>
#include <cassert>
#include <cstdint>
using I=int64_t;
using Z=__int128_t;
struct Block {I sum; Z squares; I cost[3];};
static Z margin2(I c,I s,Z r,int B){
    return -(B-1)*Z(c)*c+(2*s+3-B)*Z(c)+s+2-r;
}
static bool possible(I s,Z r,int B,I hi){
    if(s<0)return false;
    // Vertex of the real parabola, clipped to [0,hi].
    I f=std::clamp<I>((2*s+3-B)/(2*(B-1)),0,hi);
    return margin2(f,s,r,B)>0 || (f<hi && margin2(f+1,s,r,B)>0);
}
extern "C" void dp(int n,const I *z,I cap,I *cost){
    assert(n<=1024 && (cap+1)*Z(cap+2)<=(Z(1)<<49) && (cap+2)*Z(cap+3)>(Z(1)<<49));
    for(int i=0;i<n;i++){
        Block t[1024];
        auto row=z+i*n;
        I top=*std::max_element(row,row+i+1);
        for(int j=0;j<=i;j++){
            I d=top-row[j]-66060288;
            assert(d>=-66060288 && d<(1LL<<32));
            t[j]={d,Z(d)*d,{1,1,1}};
        }
        int m=i+1;
        for(int B=2;m;B*=2,m/=2){
            if(m%2)for(int k=0;k<3;k++)cost[k]+=t[m-1].cost[k];
            for(int j=0;j<m/2;j++){
                Block a=t[2*j],b=t[2*j+1];
                auto &c=t[j];
                c.sum=a.sum+b.sum;
                c.squares=a.squares+b.squares;
                for(int k=0;k<3;k++)c.cost[k]=a.cost[k]+b.cost[k];
                if(B<4 || !possible(c.sum,c.squares,B,1LL<<34))continue;
                c.cost[0]=std::min<I>(c.cost[0],3);
                c.cost[1]=std::min<I>(c.cost[1],2);
                bool short_cap=possible(c.sum,c.squares,B,cap);
                c.cost[2]=std::min<I>(c.cost[2],short_cap?2:3);
            }
        }
    }
}
