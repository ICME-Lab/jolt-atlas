// I0563. Integer counts for one query, matrix order and center.
#include <algorithm>
#include <cassert>
#include <cstdint>
using Z=int64_t;
using B=uint8_t;
constexpr int V=151936;
static_assert(V%128==0);

extern "C" void exact(int count,const Z *raw,const int *ids,const int *levels,
                      const int *nt,const int *lim) {
    int rank[V]={};
    for(int t=0;t<count;t++,raw+=V,ids+=20,levels+=20,nt+=3,lim+=3){
        for(int j=0;j<20;j++){
            int i=ids[j];
            assert(i>=0 && i<V && !rank[i]);
            rank[i]=j+1;
            assert(((raw[i]+524288)>>20)==levels[j]);
            if(j)assert(levels[j-1]>levels[j] || (levels[j-1]==levels[j] && ids[j-1]<i));
        }
        for(int i=0;i<V;i++){
            for(int b=0;b<3;b++){
                int n=nt[b];
                assert(1<=n && n<=20);
                if(rank[i] && rank[i]<=n)continue;
                int ceiling=std::min(lim[b],levels[n-1]-int(i<ids[n-1]));
                assert(raw[i]<=Z(ceiling)*1048576+524287);
            }
        }
        for(int j=0;j<20;j++)rank[ids[j]]=0;
    }
}

extern "C" void census(int count,const int *dot,const int *R,const int *err,const int *ids,
                       const int *length,const int *target,const B *seen,B *touched,Z *out){
    B rank[V]={};
    for(int row=0;row<count;row++,dot+=V,ids+=20,length+=3,target+=3){
        for(int j=0;j<20;j++)rank[ids[j]]=j+1;
        Z total=0;
        int off[V];
        for(int j=0;j<V;j++){
            off[j]=-err[row]*R[j]-dot[j];
            total+=off[j];
        }
        for(int arm=0;arm<3;arm++,out+=16){
            int a=target[arm],n=length[arm];
            B *mask=touched+arm*V;
            int c=int(std::clamp<Z>((total+Z(V)*(a+1)-V/2)/V,0,65535));
            Z limit=Z(c)*(c+3);
            out[0]=c;
            int neg=0,high=0,extra=0,unseen=0,directHigh=0;
            int passes[6]={};
            for(int base=0;base<V;base+=128){
                Z q[32];
                for(int k=0;k<32;k++){
                    Z value=0;
                    int hi=0;
                    for(int l=base+4*k;l<base+4*k+4;l++){
                        int d=a+off[l];
                        assert(-(1<<24)<d && d<(1<<24));
                        Z z=d-c;
                        value+=z*(z-1);
                        bool small=d<0;
                        bool leader=rank[l] && rank[l]<=n;
                        neg+=small;
                        hi+=int(d>=65536);
                        extra+=small && !leader;
                        if((small || leader) && !seen[l]){
                            ++unseen;
                            mask[l]=1;
                        }
                    }
                    high+=hi;
                    if(value>limit)directHigh+=hi;
                    q[k]=value;
                }
                for(int s=0,m=32;m;s++,m>>=1){
                    for(int k=0;k<m;k++)passes[s]+=int(q[k]<=limit);
                    for(int k=0;k<m/2;k++)q[k]=q[2*k]+q[2*k+1];
                }
            }
            out[1]=neg;out[2]=high;out[3]=extra;out[4]=unseen;out[5]=directHigh;
            Z groups=0,flags=V/128;
            for(int s=0;s<6;s++){
                out[6+s]=passes[s];
                groups+=passes[s]-(s==5?0:2*passes[s+1]);
                if(s)flags+=2*(V/(4<<s)-passes[s]);
                assert(passes[s]<=V/(4<<s) && (s==5 || passes[s]>=2*passes[s+1]));
            }
            out[12]=groups;out[13]=flags;
            out[14]=passes[0]*4;
            out[15]=V-out[14]+2*groups;
            assert(neg+directHigh<=V-out[14] && out[15]<=V);
        }
        for(int j=0;j<20;j++)rank[ids[j]]=0;
    }
}
