#pragma once
#include "inference.cuh"
#include "transcript.cuh"

namespace q3 {
template<class Fn> void temporary(Program& p,Fn run){
    Scope tmp(p.a);
    size_t n=0;
    GPU(run(nullptr,n));
    B* b=p.a.get<B>(n);
    GPU(run(b,n));
}
template<class T> void scan(Program& p,T* data,int n){
    temporary(p,[&](void* buf,size_t& bytes){
        return cub::DeviceScan::ExclusiveSum(buf,bytes,data,data,n,p.s);
    });
}

G void source_words(void* a,Shape h,Trace x){
    for(int i=gid();i<(h.narrow?PLANES:512)*h.m;i+=stride()){
        int id=i/h.m,j=i%h.m;
        write_root_word(a,h.narrow,i,id<PLANES && j<h.t*K?x.signed_plane(id,j,h.m):0);
    }
}
G void range_hist(Shape h,const W* word,unsigned* hist){
    unsigned* dst=hist+65536*(blockIdx.x%256);
    for(int i=gid();i<1024*h.m;i+=stride()){
        unsigned k=word[i],votes=__match_any_sync(FULL,k);
        if(lane()+1==__ffs(votes))atomicAdd(dst+k,__popc(votes));
    }
}
G void select_tail(Shape h,const int* in,int* work){
    for(int i=gid();i<F*h.m;i+=stride()){
        int g=in[i];
        work[i]=i%h.m<h.t*K&&(g < -h.core||g>=h.core)?g:INT_MAX;
    }
    if(!gid())work[F*h.m]=INT_MAX;
}
G void copy_tail(const int* a,Trace x,Mail* m,const int* count){
    int n=*count-1;
    if(n<0||n>(1<<21)){
        if(!gid()){bad(&m->err,19);*x.ntail=0;}
        return;
    }
    if(!gid())*x.ntail=n;
    for(int i=gid();i<n;i+=stride())x.tails[i]=a[i];
}
inline void dictionary(Program& p){
    Scope tmp(p.a);
    int n=F*p.h.m+1;
    auto src=p.a.get<int>(n),dst=p.a.get<int>(n),count=p.a.get<int>(1);
    select_tail<<<blocks(n),256,0,p.s>>>(p.h,p.x.gate,src);
    temporary(p,[&](void* b,size_t& z){return cub::DeviceRadixSort::SortKeys(
        b,z,src,dst,n,0,32,p.s);});
    temporary(p,[&](void* b,size_t& z){return cub::DeviceSelect::Unique(
        b,z,dst,src,count,n,p.s);});
    copy_tail<<<4096,256,0,p.s>>>(src,p.x,p.mail,count);
}
G void dir_lengths(int n,const Dir* a,unsigned* d){
    for(int i=gid();i<n;i+=stride()){
        auto& x=a[i];
        d[i]=21+(x.nj?8+3*x.nj:0)+(x.k>16?K:0);
    }
    if(!gid())d[n]=0;
}
struct Lead {
    const Top* top;
    const int8_t* edit;
    const double* logits;
    unsigned* sizes;
    U* changes;
    B* data;
    Mail* m;
    D unsigned dirs(Shape h)const{return 9+sizes[ST*h.t];}
    D unsigned fix(Shape h,int b)const{
        return dirs(h)+4*b+5*unsigned(changes[b*h.t])+64*h.t*(b-b/4)+160*h.t*(b/4);
    }
    D unsigned leaders(Shape h,Trace x)const{return fix(h,4*L)+h.r*K*2+4+4*(*x.ntail);}
    D unsigned vocab(Shape h,Trace x,int b)const{
        U v=changes[4*L*h.t+b*h.r]-changes[4*L*h.t];
        return leaders(h,x)+(h.grid?h.r:0)+12*h.r*h.k+4*b+5*unsigned(v)+8*unsigned(v>>32);
    }
};
// The low and high words count all edits and additional exact scores.
// Fewer than 261 * 1024^2 edits, so no carry can cross the boundary.
template<bool Write> G void changes(Shape h,Trace x,Lead w){
    using Prefix=cub::BlockScan<U,256>;
    __shared__ typename Prefix::TempStorage temp;
    int row=blockIdx.x,off=row-4*L*h.t;
    bool readout=off>=0;
    int b=readout?off/h.r:row/h.t,t=readout?off%h.r:row%h.t;
    int d[4];U marks[4];
    if(Write&&!w.m->public_len)return;
    #pragma unroll
    for(int j=0;j<4;j++){
        int k=4*threadIdx.x+j,pos=b*h.m+t*K+k;
        d[j]=readout?int(w.edit[pos]):((x.y[pos]+32768)>>16);
        bool extra=readout&&d[j]<0;
        if(extra){
            for(int a=0;a<h.k;a++)if(w.top[t*h.k+a].id==b*K+k)extra=false;
        }
        marks[j]=U(d[j]!=0)+(U(extra)<<32);
    }
    U first[4],total;
    Prefix(temp).ExclusiveSum(marks,first,total);
    if constexpr(!Write){
        if(!threadIdx.x){
            w.changes[row]=total;
            if(row+1==int(gridDim.x))w.changes[row+1]=0;
        }
        return;
    }
    int i=row-t;
    B* a=w.data+(readout?w.vocab(h,x,b):w.fix(h,b));
    if(!threadIdx.x&&!t)store32(a,unsigned(w.changes[i+(readout?h.r:h.t)]-w.changes[i]));
    a+=4;
    #pragma unroll
    for(int j=0;j<4;j++)if(d[j]){
        int k=4*threadIdx.x+j,pos=t*K+k;
        U prev=w.changes[row]+first[j],delta=prev-w.changes[i];
        B* dst=a+5*unsigned(delta)+8*unsigned(delta>>32);
        store32(dst,pos);dst[4]=B(d[j]);
        if(marks[j]>>32){
            int edge=h.r*h.k+int(prev>>32);
            x.edges[edge]={t,b*K+k};
            store64(dst+5,I(w.logits[b*h.m+pos]));
        }
    }
}
G void lead_length(Shape h,Trace x,Lead w){
    U extra=w.changes[4*L*h.t+EMB*h.r]>>32;
    U n=w.vocab(h,x,EMB)+256+65536*4;
    int edges=h.r*h.k+int(extra);
    if(n>MAX_PUBLIC||edges>EDGE){
        bad(&w.m->err,20);
        *x.nedge=0;
        w.m->public_len=0;
        return;
    }
    *x.nedge=edges;
    w.m->public_len=unsigned(n);
    store64(w.data,tag8("Q3cuda01"));w.data[8]=h.grid?2:0;
}
G void write_dir(Shape h,Trace x,Lead w){
    if(!w.m->public_len)return;
    int i=blockIdx.x;
    auto& d=x.dirs[i];B* u=w.data+9+w.sizes[i];
    if(!threadIdx.x){
        store64(u,d.d);store32(u+8,d.norm);store64(u+12,d.cross);u[20]=B(d.nj);
        if(d.nj)store64(u+21,d.imp);
    }
    int j=threadIdx.x;
    if(j<d.nj){store16(u+29+3*j,d.j[j]);u[31+3*j]=B(d.v[j]);}
    if(d.k>16){
        int base=i/h.t*h.m+i%h.t*K;
        u+=21+(d.nj?8+3*d.nj:0);
        for(;j<K;j+=blockDim.x)u[j]=x.upper[base+j];
    }
}
G void write_rows(Shape h,Trace x,Lead w){
    if(!w.m->public_len)return;
    for(int i=gid();i<4*L*h.t*16;i+=stride()){
        int b=i/(h.t*16),k=i%(h.t*16);
        B* u=w.data+w.fix(h,b+1);
        if(b%4!=3){
            if(k<8*h.t)store64(u-64*h.t+8*k,x.heads[(b-b/4)*8*h.t+k].sq);
        }else{
            int head=16*(b/4)+(k/(8*h.t))*8+k%8;
            Row r=x.rows[head*h.t+k/8%h.t];
            u+=10*k-160*h.t;store32(u,r.shift);store16(u+4,r.total);store32(u+6,r.prev);
        }
    }
    B* f=w.data+w.fix(h,4*L);
    for(int i=gid();i<h.r*K;i+=stride())store16(f+2*i,x.logical(ST-1,(h.t-h.r)*K+i,h.m));
    f+=2*h.r*K;
    if(!gid())store32(f,*x.ntail);
    for(int i=gid();i<*x.ntail;i+=stride())store32(f+4+4*i,x.tails[i]);
    B* a=w.data+w.leaders(h,x);
    if(h.grid){
        for(int i=gid();i<h.r;i+=stride())a[i]=B(x.step[i]/GRID-1);
        a+=h.r;
    }
    for(int i=gid();i<h.r*h.k;i+=stride()){
        store32(a+12*i,w.top[i].id);store64(a+12*i+4,w.top[i].score);
    }
}
G void write_root(Lead w,const U* root,const unsigned* hist){
    if(!w.m->public_len)return;
    B* base=w.data+w.m->public_len-65536*4;
    if(gid()<32)store64(base-256+gid()*8,root[gid()]);
    unsigned v=0;
    for(int i=gid();i<65536*256;i+=65536)v+=hist[i];
    store32(base+4*gid(),v);
}
inline void advice(Program& p,const Blas& blas,const device::Stack& trace){
    Scope tmp(p.a);
    auto h=p.h; auto s=p.s; auto x=p.x;
    auto top=p.a.get<Top>(h.r*h.k);
    auto edits=p.a.get<int8_t>(EMB*h.m);
    const double* logits{};
    infer(p,blas,top,edits,logits);
    source_words<<<32768,256,0,s>>>(trace.source,h,x);
    trace.commit(s);
    dictionary(p);
    int a=ST*h.t,b=4*L*h.t+EMB*h.r;
    Lead w{top,edits,logits,p.a.get<unsigned>(a+1),p.a.get<U>(b+1),p.head,p.mail};
    dir_lengths<<<blocks(a),256,0,s>>>(a,x.dirs,w.sizes);
    scan(p,w.sizes,a+1);
    changes<false><<<b,256,0,s>>>(h,x,w);
    scan(p,w.changes,b+1);
    lead_length<<<1,1,0,s>>>(h,x,w);
    changes<true><<<b,256,0,s>>>(h,x,w);
    write_dir<<<a,64,0,s>>>(h,x,w);
    write_rows<<<4096,256,0,s>>>(h,x,w);
    auto hist=p.a.get<unsigned>(256*65536);
    GPU(cudaMemsetAsync(hist,0,256*65536*4,s));
    range_hist<<<8192,256,0,s>>>(h,x.word,hist);
    write_root<<<256,256,0,s>>>(w,trace.image.public_payload,hist);
    GPU(cudaGetLastError());
}
} // namespace q3
