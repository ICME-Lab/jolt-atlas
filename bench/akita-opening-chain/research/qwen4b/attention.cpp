// I0647 and I0648. Every prefix enters the integer mass crossing.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
using I = int64_t;
static constexpr int T=1024;
static constexpr I B=65536;
extern "C" int mix_batch(int len,int rows,double *matrix,const int32_t *mass,int cut,int shift_cap,
                   int total,I *stats,uint64_t *tail){
    if(len<1||len>T||rows<1||cut<=0||cut>131072||mass[0]!=total||total>65536||shift_cap<cut)return 1;
    int keys[T],index[T];
    for(int t=0;t<rows;t++,matrix+=len){
        int n=t%len+1;
        I hi=I(matrix[0]),low=hi;
        for(int j=1;j<n;j++){
            hi=std::max(hi,I(matrix[j]));
            low=std::min(low,I(matrix[j]));
        }
        int cnt=0;
        for(int j=0;j<n;j++){
            I gap=hi-I(matrix[j]);
            if(gap<cut){keys[cnt]=int(gap);index[cnt++]=j;}
        }
        auto sum=[&](int adj){
            int r=0;
            for(int j=0;j<cnt;j++){
                int g=keys[j]+adj;
                r+= g<0?total+1:(g<cut?mass[g]:0);
                if(r>total)return r;
            }
            return r;
        };
        int a=-1,b=cut;
        while(a+1<b){
            int mid=(a+b)/2;
            if(sum(mid)>total)a=mid;
            else b=mid;
        }
        int s=sum(b);
        if(s>total||sum(b-1)<=total)return 2;
        I shift=hi+b;
        stats[0]=std::max(stats[0],hi);
        stats[1]=std::min(stats[1],low);
        stats[2]=std::max(stats[2],shift-low);
        stats[3]=std::max(stats[3],std::abs(shift));
        stats[4]+=shift-low>=131072;
        stats[5]=std::max(stats[5],I(total-s));
        stats[6]+=total-s;
        if(shift-low>=131072){
            for(int j=0;j<n;j++){
                I z=shift-I(matrix[j]);
                if(z<131072)continue;
                if(z>=(I(1)<<27))return 3;
                stats[7]++;
                tail[z>>6]|=uint64_t(1)<<(z&63);
            }
        }
        std::fill(matrix,matrix+len,0.);
        for(int j=0;j<cnt;j++){
            int z=keys[j]+b;
            if(z<cut){matrix[index[j]]=mass[z];stats[8]++;}
        }
        matrix[n-1]+=total-s;
        stats[9]+=n;
        stats[10]+=b==0;
        stats[11]+=cnt;
    }
    return 0;
}
extern "C" int mix(double *matrix,const int32_t *mass,int cut,int shift_cap,
                   int total,I *stats,uint64_t *tail){
    return mix_batch(T,4*T,matrix,mass,cut,shift_cap,total,stats,tail);
}
// Audit the affine direction and the two changed range rows independently.
extern "C" int compress(const I *x,const I *h,const I *z,I *freq,I *limits){
    constexpr I R=32767;
    for(int t=0;t<T;t++,x+=2560,h+=2560,z+=8){
        I d=z[0],m=z[1],e=0;
        while((I(1)<<e)<m)e++;
        if((I(1)<<e)!=m||e>24)return 4;
        I c=m>1?(d-B)/(m-1):0;
        if(d!=B+c*(m-1)||c<0||c>B)return 5;
        const I lo=*std::min_element(h,h+2560),hi=*std::max_element(h,h+2560);
        const I M=std::max(hi,-lo),offset=std::max<I>(0,M-R);
        if(M>51836)return 6;
        int first=-1,second=-1;
        if(offset){
            for(int i=0;i<2560;i++)if(std::abs(h[i])>R-offset){
                if(first<0)first=i;
                else if(second<0)second=i;
                else return 7;
            }
            if(first<0)return 8;
        }
        int mask=0;
        if(second>=0&&(h[first]<0)!=(h[second]<0))mask=(first^second)&-(first^second);
        I u0=first>=0&&(h[first]<0)?-offset:offset;
        if(first>=0&&(first&mask))u0=-u0;
        limits[0]=std::max(limits[0],hi-lo);
        limits[1]+=hi-lo>65535;
        limits[2]+=offset>0;
        limits[3]+=mask!=0;
        limits[4]+=z[3];
        limits[5]+=z[5];
        limits[6]=std::max(limits[6],M);
        limits[7]=std::max(limits[7],d);
        freq[e]++;
        I a=I(1)<<std::clamp<I>(e-16,0,4);
        I width=B+(a-1)*c;
        for(int i=0;i<2560;i++){
            I v=h[i]-((i&mask)?-u0:u0);
            if(std::abs(v)>R)return 9;
            I r=x[i]-d*h[i]+d/2;
            I u=c?std::min<I>(r/c,m-1):0,l=r-c*u;
            if(r<0||r>=d||l<0||l>=B)return 10;
            I mid=(u/a)%B,top=u/(a*B),low=l+(u%a)*c;
            if(top>=(I(1)<<std::max<I>(0,e-20)))return 11;
            if(low<0||low>=width||low+(1<<20)-width<0||low+(1<<20)-width>=(1<<20))return 12;
            if(low+c*a*(mid+B*top)!=r)return 13;
        }
    }
    return 0;
}
