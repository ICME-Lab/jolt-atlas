// I0538. Test all representations on the same input. Assert before measuring.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>
using U=uint16_t;
constexpr int B=65536;
bool low(int x){return x>=0 && x<B;}
int test(int a,int n,int r,int s,U& alt){
    const int d=(a+1)*B,f=(n+1)*B;
    assert(0<r+1&&r<d&&0<s+1&&s<f&&a*n<=B);
    int y0=std::max({0,(r-B+a)/a,s-n*(B-1)}),y1=std::min({B-1,r/a,s});
    int y=y0+(s+n-y0%n)%n;
    int x=r-a*y,z=(s-y)/n;
    alt=0;
    if(y<=y1){
        assert(low(x)&&low(y)&&low(z)&&r==x+a*y&&s==y+n*z);
        return 0;
    }
    int h=(r>=d-a),e=(s>=n*B),c=(s-B*e)%n;
    y=std::min(B-1,r/a-h);
    x=r-a*(y+h);z=(s-B*e-c)/n;
    assert(low(x)&&low(y)&&low(z)&&c>=0&&c<n&&r==x+a*(y+h)&&s==B*e+c+n*z);
    alt=U(1+(c*2+e)*2+h);
    int g,L=0,H=0,T=0,D=0;
    if(r<B&&s<f-n){L=1;g=1;}
    else if(r>=d-B&&s>=n){H=1;g=2;}
    else if(s<B&&r>=a){D=1;g=3;}
    else{assert(s>=f-B&&r<d-a);T=1;g=4;}
    if(L+H){
        z=std::min(B-1,(s-H*n)/n);y=s-n*(z+H);x=r-H*a*B;
    }else{
        y=std::min(B-1,(r-D*a)/a);x=r-a*(y+D);z=s-T*n*B;
    }
    assert(low(x)&&low(y)&&low(z));
    assert(r==x+(1-L-H)*a*y+H*a*B+D*a);
    assert(s==(D+T?1:n)*z+(1-D-T)*y+H*n+T*n*B);
    return g;
}
extern "C" void scan(int rows,int width,int n,const int* as,const int* rs,U* mark,U* alt,U* tail){
    for(int i=0;i<rows;i++){
        int a=as[i],f=(n+1)*B,k=B/(n+1),d=(a+1)*B,c=(d-B)/(k-1),t=(d-B)%(k-1);
        assert(c>0&&c<=B&&c+t<=B);
        for(int j=0;j<width;j++){
            int z=i*width+j,r=rs[2*i*width+j],s=rs[(2*i+1)*width+j];
            mark[z]=test(a,n,r,s,alt[z]);
            int b=r>=d-t,v=std::min(k-1,(r-b*t)/c),w=s/B;
            assert(low(r-c*v-b*t)&&v>=0&&v<k&&w>=0&&w<=n&&low(s-w*B)&&s<f);
            int l=r>=d-B?k-1:std::min(k-2,r/c);
            assert(low(r-c*l-t*(l==k-1))&&l>=0&&l<k);
            tail[z]=U(b);
        }
    }
}
extern "C" int rice(int size,const U* marks,int l,uint8_t *out){
    std::vector<int> gaps;
    std::vector<U> fields;
    int last=-1;
    for(int i=0;i<size;i++)if(marks[i]){
        gaps.push_back(i-last-1);fields.push_back(marks[i]-1);last=i;
    }
    int m=int(gaps.size()),k=0;
    int64_t best=INT64_MAX;
    for(int j=0;j<=26;j++){
        int64_t bits=int64_t(m)*(j+1+l);
        for(auto v:gaps)bits+=v>>j;
        if(bits<best){best=bits;k=j;}
    }
    assert(best<=int64_t(1+l)*size);
    int at=0;
    auto put=[&](unsigned w,int p){
        for(int i=0;i<p;i++,at++)if((w>>i)&1)out[at/8]|=uint8_t(1<<(at%8));
    };
    put(k,8);put(m,32);
    for(int i=0;i<m;i++){
        at+=gaps[i]>>k;
        put(1,1);put(gaps[i],k);put(fields[i],l);
    }
    assert(at==best+40);
    int stop=at;
    at=0;
    auto get=[&](int p){
        assert(at+p<=stop);
        unsigned w=0;
        for(int i=0;i<p;i++,at++)w|=unsigned((out[at/8]>>(at%8))&1)<<i;
        return int(w);
    };
    int shift=get(8),count=get(32),loc=-1;
    assert(count==m);
    for(int i=0;i<count;i++){
        int z=0;
        while(!get(1))z++;
        loc+=1+(z<<shift)+get(shift);
        assert(loc<size&&int(marks[loc])==1+get(l));
    }
    assert(at==stop);
    return (stop+7)/8;
}
