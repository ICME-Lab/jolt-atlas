// One point in Ext2<Prime64Offset59>. Canonical unsigned residues throughout.
#if defined(__CUDA__)
#define DEV __attribute__((device)) inline __attribute__((always_inline))
#define GPU extern "C" __attribute__((global))
#define SHARED __attribute__((shared))
struct alignas(16) double4 {double x,y,z,w;};
struct alignas(16) int4 {int x,y,z,w;};
struct alignas(8) short4 {short x,y,z,w;};
DEV unsigned lane() {unsigned v; asm("mov.u32 %0, %%tid.x;":"=r"(v)); return v;}
DEV unsigned bx() {unsigned v; asm("mov.u32 %0, %%ctaid.x;":"=r"(v)); return v;}
DEV unsigned by_index() {unsigned v; asm("mov.u32 %0, %%ctaid.y;":"=r"(v)); return v;}
DEV unsigned width() {unsigned v; asm("mov.u32 %0, %%nctaid.x;":"=r"(v)); return v;}
DEV void sync(){asm volatile("bar.sync 0;":::"memory");}
#else
#define DEV inline
#endif
using U = unsigned long long;
using I = long long;
struct E { U x,y; };
constexpr U p = ~0ULL-58;
constexpr int N=1<<20,D=1024,P=32768,M=373,C=52;
DEV U high(U a,U b){
    return (U)((__uint128_t)a*b>>64);
}
DEV U canon(U x){return x>=p?x-p:x;}
DEV U add(U a,U b){U c=a+b;return c<a?c+59:canon(c);}
DEV U sub(U a,U b){return (a-b)-(a<b?59:0);}
DEV U mul(U a,U b){
    U h=high(a,b),l=a*b,t=l+59*h;
    return add(canon(t),59*(high(h,59)+(t<l)));
}
DEV U signed64(I a){return U(a)-(a<0?59:0);}
DEV U join(I a,I b){return add(signed64(a),mul(signed64(b),1ULL<<32));}
DEV E operator+(E a,E b){return {add(a.x,b.x),add(a.y,b.y)};}
DEV E operator-(E a,E b){return {sub(a.x,b.x),sub(a.y,b.y)};}
DEV E operator*(E a,E b){
    U q=mul(a.y,b.y);
    return {add(mul(a.x,b.x),add(q,q)),add(mul(a.x,b.y),mul(a.y,b.x))};
}
DEV unsigned word(unsigned x){
    x^=x>>16;x*=0x7feb352d;x^=x>>15;x*=0x846ca68b;x^=x>>16;return x;
}
DEV int permute(int x){return (x&7)|((x>>7)&248)|((x<<5)&32512)|(x&~32767);}
#ifdef __CUDA__
extern "C" { __attribute__((constant)) double4 rows[D]; }

GPU void generate(short *w,const short *h,unsigned id){
    unsigned n=bx()*256+lane();
    int y=(n>>10)&1023;
    w[n]=y<h[id*1024+(n>>20)]?int(word(n^0x230aa55a^word(id))%8191)-4095:0;
}
GPU void project(const short *w,E *out){
    int x=bx()*256+lane();
    int start=((x>>10)<<20)+(x&1023);
    double l=0,h=0,s=0,t=0;
    #pragma unroll 8
    for (int i=0;i<D;i++){
        double v=w[start+i*D];
        double4 a=rows[i];
        l+=v*a.x; h+=v*a.y; s+=v*a.z; t+=v*a.w;
    }
    out[permute(x)]={join((I)l,(I)h),join((I)s,(I)t)};
}
GPU void mix(E *v,const E *a){
    int u=bx()*256+lane(),f=by_index();
    E acc={0,0};
    if(f<15){
        for(int j=0;j<16;j++) acc=acc+a[j]*v[(15*j+f)*N+u];
    }else if(f<39){
        for(int j=0;j<5;j++) acc=acc+a[j+16]*v[(240+24*j+f-15)*N+u];
    }else acc=v[(360+f-39)*N+u];
    v[(M+f)*N+u]=acc;
}
GPU void local_inputs(E *v,const E *a,const E *lo,const E *hi){
    int u=bx()*256+lane(),k=by_index(),s=k/C;
    v[(M+C+k)*N+u]=a[k]*lo[s*1024+(u&1023)]*hi[s*1024+(u>>10)];
}
GPU void fold(const E *a,E *b,int count,E r){
    int i=bx()*256+lane();
    if(i<count){
        E x=a[2*i];
        b[i]=x+r*(a[2*i+1]-x);
    }
}
struct Triple {E a,b,c;};
DEV Triple plus3(Triple a,Triple b){return {a.a+b.a,a.b+b.b,a.c+b.c};}
template<int stage>
DEV void report(const E *v,int n,int count,const Triple *tmp,Triple *out){
    SHARED Triple work[256];
    int s=by_index(),t=lane();
    Triple sum={};
    for(int j=bx()*256+t;j<count;j+=width()*256){
        if constexpr(stage==2) sum=plus3(sum,tmp[s*count+j]);
        else {
            int i=stage==0?j:2*j;
            E a=v[M*n+i],b=v[(M+C+s*C)*n+i];
            sum.a=sum.a+a*b;
            if constexpr(stage==1){
                E c=v[M*n+i+1],d=v[(M+C+s*C)*n+i+1];
                sum.b=sum.b+c*d;
                sum.c=sum.c+(c+c-a)*(d+d-b);
            }
        }
    }
    work[t]=sum;
    for(int stride=128;stride;stride>>=1){
        sync();
        if(t<stride)work[t]=plus3(work[t],work[t+stride]);
    }
    if(t==0)out[s*width()+bx()]=work[0];
}
// One CTA owns a target ring. The shifts are in units of 8 coefficients.
// Three windows of short4 implement sign and carry without a conditional read.
GPU void response(const short4 *w,const unsigned char *challenge,int4 *z){
    SHARED short4 table[768];
    int i=lane(),pos=bx();
    int4 sum=z[pos*256+i];
    for(int b=0;b<32;b++){
        short4 v=w[(b*P+pos)*256+i];
        table[256+i]=v;
        table[i]=table[512+i]=short4{short(-v.x),short(-v.y),short(-v.z),short(-v.w)};
        sync();
        #pragma unroll
        for(int k=0;k<31;k++){
            int c=challenge[b*31+k];
            short4 d=table[i+(c<128?256:512)-2*(c&127)];
            sum.x+=d.x;sum.y+=d.y;sum.z+=d.z;sum.w+=d.w;
        }
        sync();
    }
    z[pos*256+i]=sum;
}
GPU void report0(const E *v,int n,int count,const Triple *tmp,Triple *out){report<0>(v,n,count,tmp,out);}
GPU void report1(const E *v,int n,int count,const Triple *tmp,Triple *out){report<1>(v,n,count,tmp,out);}
GPU void report2(const E *v,int n,int count,const Triple *tmp,Triple *out){report<2>(v,n,count,tmp,out);}
#endif
