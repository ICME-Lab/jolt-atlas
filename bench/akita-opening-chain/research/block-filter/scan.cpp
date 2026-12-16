// I0504. Integer subset sums and an independent transpose in F_P.
#include <cassert>
#include <cstdint>
#include <random>
#include <vector>
#include <algorithm>
using i=int64_t;
using u=uint64_t;
using U=unsigned __int128;
using I=__int128;
constexpr u P=~u(0)-58;
static u mod(I v) {
    I a=v%I(P);return u(a<0?a+P:a);
}
extern "C" void scan(const int16_t* x,int n,int m,int parts,u seed,i* z,u* control) {
    assert(n%m==0 && m<=1024 && n>0);
    const int rows=n/m;
    std::mt19937_64 random(seed);
    std::vector<int8_t> sign(rows);
    std::vector<U> labels(rows);
    for(int r=0;r<rows;++r){
        sign[r]=(random()&1)?1:-1;
        u lo=random(),hi=random();
        labels[r]=(U(hi)<<64)|lo;
    }
    std::vector<u> v(m),w(128),t(rows);
    for(u& a:v)a=random()%P;
    for(u& a:w)a=random()%P;
    int start=0;
    for(int k=0;k<parts;++k){
        int e=128/parts+(k<128%parts);
        assert(e>0 && e<24);
        int d=1<<e;
        std::vector<i> bucket(size_t(d)*m);
        std::vector<u> weight(d);
        for(int j=0;j<e;++j)
            for(int h=0;h<(1<<j);++h)
                weight[h+(1<<j)]=(U(weight[h])+w[start+j])%P;
        for(int r=0;r<rows;++r){
            int h=int((labels[r]>>start)&(d-1));
            t[r]=(U(t[r])+weight[h])%P;
            i* a=bucket.data()+h*m;
            const int16_t* b=x+r*m;
            if(sign[r]==1)for(int j=0;j<m;++j)a[j]+=b[j];
            else for(int j=0;j<m;++j)a[j]-=b[j];
        }
        for(int j=0;j<e;++j){
            i* value=z+(start+j)*m;
            std::copy_n(bucket.data()+m,m,value);
            for(int h=3;h<d;h+=2)
                for(int c=0;c<m;++c)value[c]+=bucket[h*m+c];
            for(int h=0;h<d/2;++h)
                for(int c=0;c<m;++c)bucket[h*m+c]=bucket[2*h*m+c]+bucket[(2*h+1)*m+c];
            d/=2;
        }
        start+=e;
    }
    assert(start==128);
    u check=0;
    for(int r=0;r<rows;++r){
        I val=0;
        for(int j=0;j<m;++j)val+=I(x[r*m+j])*v[j];
        check=(U(check)+U(t[r])*mod(val*sign[r]))%P;
    }
    control[0]=check;
    std::copy(v.begin(),v.end(),control+1);
    std::copy(w.begin(),w.end(),control+m+1);
}
