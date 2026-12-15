// I0246. Public coefficients and two projected planes. The host control runs
// the same per-thread arithmetic with independent signed integer inputs.
#include "../maverick-products/products.cu"
constexpr int size17=1<<17;
constexpr int batch=24;
DEV E scale(E x,I y){U k=signed64(y);return {mul(x.x,k),mul(x.y,k)};}
DEV void collect(int i,int j,const I *z,int ny,int k,int mode,int start,
                 const int *index,const I *cosine,const I *sine,const E *time,
                 const E *rows17,const E *heads,const E *tags,E pole,E inverse,
                 E *planes,E *parts,E *last){
    int slot=start, pos=j&1023;
    if(index){
        int id=0;
        while(index[id+1]<=j)id++;
        slot+=id;
        pos=index[25+j];
    }else slot+=mode==3?j:j/1024;
    const I *a=z+U(j)*ny;
    E raw={}, rem={}, key={}, weight={};
    int trig=pos*64+(i>>1);
    I c=mode==1?cosine[trig]:(mode==2?4096:1);
    I s=mode==1?sine[trig]:0;
    I half=mode==3?0:(1LL<<(k-1));
    int lift=mode==3?0:((mode?28:17)-k);
    for(int r=i;r<ny;r+=128){
        E w=heads[(r>>7)&7]*tags[r>>10];
        I x=a[r];
        raw=raw+scale(w,mode==2?4096*x:x);
        if(mode==3)continue;
        I y=c*x;
        if(mode==1)y+=((i&1)?s:-s)*a[r^1];
        // Take the Euclidean remainder before scaling and extract G separately.
        U residue=U(y+half)&((1ULL<<k)-1);
        I l=I((residue<<lift)&(size17-1));
        I g=(y+half)>>(17-lift);
        rem=rem+scale(w,l);
        key=key+scale(w,g);
        weight=weight+w;
    }
    if(mode==3){last[slot*128+i]=raw;return;}
    int at=slot*size17+pos*128+i;
    int off=at+(mode==1?batch*size17:0);
    planes[off]=planes[off]+raw;
    E coef=time[pos]*rows17[i];
    E den=(pole*weight-rem)*inverse;
    E correction=(pole*weight+scale(key,size17))*inverse-scale(weight,half);
    parts[at]=parts[at]+coef*den;
    parts[at+batch*size17]=parts[at+batch*size17]+coef*correction;
}
struct Three {E zero,one,two;};
DEV Three plus(Three a,Three b){return {a.zero+b.zero,a.one+b.one,a.two+b.two};}
DEV Three bilinear(const E *a,const E *b){
    return {a[0]*b[0],a[1]*b[1],(a[1]+a[1]-a[0])*(b[1]+b[1]-b[0])};
}
DEV Three contribution(const E *v,int slot,int n,int j){
    const E *p0=v+2*batch*n+2*j;
    const E *u=v+slot*n+2*j;
    return plus(bilinear(u,p0),bilinear(u+batch*n,p0+n));
}
#ifdef __CUDA__
GPU void collect17(const I *z,int n,int ny,int k,int mode,int start,const int *idx,
                   const I *c,const I *s,const E *time,const E *rows17,const E *heads,
                   const E *tags,E pole,E inv,E *planes,E *parts,E *last){
    int t=bx()*256+lane();
    if(t<n*128)collect(t&127,t/128,z,ny,k,mode,start,idx,c,s,time,rows17,heads,tags,pole,inv,planes,parts,last);
}
GPU void spread17(E *v,const E *head){
    int j=bx()*256+lane();
    v[j]=v[j]+head[(j/size17)*128+(j&127)];
}
GPU void messages17(const E *v,int n,int count,const Three *tmp,Three *out){
    SHARED Three tree[256];
    int s=by_index(),i=lane();
    Three a={};
    for(int j=bx()*256+i;j<count;j+=width()*256){
        if(n)a=plus(a,contribution(v,s,n,j));
        else a=plus(a,tmp[s*count+j]);
    }
    tree[i]=a;
    for(int d=128;d;d>>=1){sync();if(i<d)tree[i]=plus(tree[i],tree[i+d]);}
    if(!i)out[s*width()+bx()]=tree[0];
}
#else
extern "C" void host17(const I *z,int n,int ny,int k,int mode,int start,const int *idx,
                    const I *c,const I *s,const E *time,const E *rows17,const E *heads,
                    const E *tags,const E *args,E *planes,E *parts,E *last){
    for(int j=0;j<n;j++)for(int i=0;i<128;i++)
        collect(i,j,z,ny,k,mode,start,idx,c,s,time,rows17,heads,tags,args[0],args[1],planes,parts,last);
}
extern "C" void sum17(const E *v,int n,Three *out){
    for(int s=0;s<batch;s++){
        Three a={};
        for(int j=0;j<n/2;j++)a=plus(a,contribution(v,s,n,j));
        out[s]=a;
    }
}
#endif
#ifndef __CUDA__
extern "C" void fold17(const E *v,E *out,int n,const E *r){
    for(int i=0;i<n;i++)out[i]=v[2*i]+(*r)*(v[2*i+1]-v[2*i]);
}
#endif
