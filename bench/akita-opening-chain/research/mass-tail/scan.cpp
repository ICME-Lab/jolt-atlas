// I0502. Integer margin searches on canonical r20 score gaps.
#include <algorithm>
#include <cassert>
#include <cstdint>
using i=int64_t;
constexpr int N=1024,T=27832,B=131072;
constexpr i A=1<<20;
struct Row {
    i sum[N+1],tri[N+1];
    int d[N];
    i* r;
    bool cover(int a,int b,bool save=false) {
        if(b-a<=1)return false;
        i S=sum[b]-sum[a],H=tri[b]-tri[a],n=b-a-1;
        if(S<0)return false;
        auto margin=[&](i c){return 1-H+c*(S+1)-n*c*(c+1)/2;};
        i top=(S+1)/n;
        if(margin(top)<=0)return false;
        if(!save)return true;
        i lo=-1,hi=top;
        while(lo+1<hi) {
            i c=(lo+hi)/2;
            if(margin(c)>0)hi=c;
            else lo=c;
        }
        i c=hi,w=margin(c)-1;
        assert(w>=0 && w<=S && (c==0 || margin(c-1)<=0));
        i check=(c+1)*(c+2)/2-1;
        for(int j=a;j<b;++j) {
            assert(d[j]>=0);
            check-=i(d[j]-c)*(d[j]-c-1)/2;
        }
        assert(check==w && w<(i(1)<<32) && c<(1<<18));
        r[0]++;
        r[1]+=b-a;
        r[2]+=w>=65536;
        r[3]+=c>=65536;
        r[4]=std::max(r[4],w);
        r[5]=std::max(r[5],c);
        r[6]+=margin(top)-1>=65536;
        r[7]+=S<65536;
        return true;
    }
    void dyad(int a,int len) {
        if(len<=1)return;
        ++r[8];
        if(cover(a,a+len,true))return;
        dyad(a,len/2);
        dyad(a+len/2,len/2);
    }
    void run(int n,i* stats) {
        sum[0]=tri[0]=0;
        for(int j=0;j<n;++j) {
            sum[j+1]=sum[j]+d[j];
            tri[j+1]=tri[j]+i(d[j])*(d[j]-1)/2;
        }
        r=stats;
        int start=0;
        for(int w=N;w;w/=2) if(n&w) {
            dyad(start,w);
            start+=w;
        }
        assert(start==n);
        r+=9;
        int a=0;
        while(a<n) {
            int b=a+1;
            if(d[a]>=0)while(b<n && d[b]>=0 && cover(a,b+1))++b;
            if(b>a+1) {
                assert(cover(a,b,true));
                r[8]+=11;
            } else ++r[8];
            a=b;
        }
    }
};
extern "C" void tally(const int32_t* e,const double* score,i* out) {
    Row row;
    assert(e[0]==A && e[T-1]==1 && e[T]==0);
    for(int n=1;n<=N;++n,score+=N) {
        i largest=i(*std::max_element(score,score+n));
        int g[N];
        for(int j=0;j<n;++j) {
            assert(i(score[j])==score[j]);
            g[j]=int(largest-i(score[j]));
        }
        int lo=-1,hi=32768;
        while(lo+1<hi) {
            int c=(lo+hi)/2;
            i total=0;
            for(int j=0;j<n;++j)total+=e[std::min(B-1,g[j]+c)];
            if(total>A)lo=c;
            else hi=c;
        }
        i Z=0,Y=0,partial=0,zeros=0,edge=0;
        for(int j=0;j<n;++j) {
            int x=g[j]+hi;
            assert(x>=0 && x<B);
            int a=e[x],b=x==0?A+1:e[x-1];
            Z+=a;Y+=b;
            if(a)partial+=b;
            zeros+=a==0;
            edge+=x==T;
            row.d[j]=x-(T+1);
            out[0]=std::max(out[0],i(x));
            out[1]+=a==b && a>0;
            out[2]+=b!=a;
        }
        assert(Z<=A && Y>A && Y-partial==edge);
        out[3]+=zeros;
        out[4]+=edge;
        out[5]+=partial<=A;
        out[6]+=zeros==0;
        out[7]+=Z==A;
        out[8]+=std::max<i>(0,A+1-partial);
        out[9]+=zeros>0 && zeros>=n-1;
        row.run(n,out+10);
        if(partial>A)for(int j=0;j<n;++j)++row.d[j];
        row.run(n,out+28);
    }
}
