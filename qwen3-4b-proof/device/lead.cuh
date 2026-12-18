#pragma once
#include "transcript.cuh"

namespace q4 {
constexpr int DICT=1<<18,DB=32,CELLS=DB*DICT,BELOW=2224128+98*16384,ABOVE=4198400;
constexpr int NEG=13*16384,POS=16384,CORE=GAP+BELOW+ABOVE,NDIG=4*M;
static_assert(CORE+NEG+POS==CELLS && 2*NEG+4*POS<=M);
struct Keys{
    int* exterior;
    D int index(int g)const{
        if(g>=-BELOW&&g<ABOVE)return GAP+BELOW+g;
        int a=g<0?0:NEG,b=g<0?NEG:NEG+POS;
        while(a<b){
            int t=(a+b)>>1;
            if(exterior[t]<g)a=t+1;else b=t;
        }
        return CORE+min(NEG+POS-1,a);
    }
    D int gate(int i)const{return i<CORE?i-GAP-BELOW:exterior[i-CORE];}
};
template<class Fn> void temporary(Program& p,Fn run){
    Scope tmp(p.a);
    size_t n=0;
    GPU(run(nullptr,n));
    B* b=p.a.get<B>(n);
    GPU(run(b,n));
}
template<class V> void scan(Program& p,V* data,int n){
    temporary(p,[&](void* buf,size_t& bytes){
        return cub::DeviceScan::ExclusiveSum(buf,bytes,data,data,n,p.s);
    });
}
// O0356. Two signed exterior lists. Padding repeats a legal key in the
// same plateau or on the same affine tail. Only the first equal slot is live.
constexpr int SENT=0x7f7f7f7f,TAIL_CAP=1<<23;
G void select_tail(Trace x,int* tails,int* count,Mail* m){
    for(int i=gid();i<L*F*T;i+=stride()){
        int g=x.gate[i];
        if(g>=-BELOW&&g<ABOVE)continue;
        int j=atomicAdd(count,1);
        if(j<TAIL_CAP)tails[j]=g;else bad(&m->err,21);
    }
}
G void encode_tail(Trace x,Keys keys,const int* values,const int* size,Mail* m){
    int n=*size;
    n-=values[n-1]==SENT;
    int lo=0,hi=n;
    while(lo<hi){int mid=(lo+hi)/2;if(values[mid]<0)lo=mid+1;else hi=mid;}
    if(lo>NEG||n-lo>POS){if(!gid())bad(&m->err,22);return;}
    for(int i=gid();i<NEG+POS;i+=stride()){
        if(i<NEG){
            int g=i<lo?values[i]:-BELOW-1,d=-BELOW-1-g;
            *x.at(EXT,i)=W(d);
            *x.at(EXT,NEG+i)=W(d>>16);
            keys.exterior[i]=g;
        }else{
            int j=i-NEG,g=lo+j<n?values[lo+j]:n>lo?values[n-1]:ABOVE;
            int v=(g+512)>>10,d=v-4100,r=g+512-v*1024;
            *x.at(EXT,2*NEG+j)=W(d);
            *x.at(EXT,2*NEG+POS+j)=W(d>>16);
            *x.at(EXT,2*NEG+2*POS+j)=W(r);
            *x.at(EXT,2*NEG+3*POS+j)=W(1023-r);
            keys.exterior[i]=g;
        }
    }
}
inline void exterior(Program& p,Keys keys){
    Scope tmp(p.a);
    auto a=p.a.get<int>(TAIL_CAP),b=p.a.get<int>(TAIL_CAP),count=p.a.get<int>(1);
    GPU(cudaMemsetAsync(keys.exterior,0,4*(NEG+POS),p.s));
    GPU(cudaMemsetAsync(a,0x7f,4*TAIL_CAP,p.s));
    GPU(cudaMemsetAsync(count,0,4,p.s));
    select_tail<<<32768,256,0,p.s>>>(p.x,a,count,p.mail);
    temporary(p,[&](void* w,size_t& sz){
        return cub::DeviceRadixSort::SortKeys(w,sz,a,b,TAIL_CAP,0,32,p.s);
    });
    temporary(p,[&](void* w,size_t& sz){
        return cub::DeviceSelect::Unique(w,sz,b,a,count,TAIL_CAP,p.s);
    });
    encode_tail<<<blocks(NEG+POS),256,0,p.s>>>(p.x,keys,a,count,p.mail);
}

// F3993–F3997. One block owns 6,285,312 words. Its two 16-bit counters
// share an atomic addition. Record the carries out of both halves, then
// subtract the carries into the upper half from that key's total.
G void count_words(const W* word,int n,unsigned* hist){
    extern __shared__ unsigned bins[];
    int t=threadIdx.x,b=blockIdx.x;
    auto out=hist+65536*b;
    for(int i=t;i<32768;i+=1024)bins[i]=0;
    __syncthreads();
    for(int i=1024*b+t;i<n;i+=262144){
        unsigned k=word[i],votes=__match_any_sync(FULL,k);
        if(lane()+1!=__ffs(votes))continue;
        unsigned delta=unsigned(__popc(votes))<<(16*(k&1));
        unsigned v=atomicAdd(bins+(k>>1),delta);
        if((v&65535)+(delta&65535)>=65536)atomicAdd(out+(k&~1u),1u);
        if(v+delta<v)atomicAdd(out+(k|1),1u);
    }
    __syncthreads();
    for(int i=t;i<32768;i+=1024){
        unsigned v=bins[i],lo=out[2*i],hi=out[2*i+1];
        out[2*i]=(v&65535)+(lo<<16);
        out[2*i+1]=(v>>16)+(hi<<16)-lo;
    }
}

template<int BITS,int SHARDS> G void histogram(Trace x,unsigned* h,Mail* m){
    constexpr int n=(BITS==16?WIDE:WORDS-WIDE)*M;
    auto bins=h+(blockIdx.x%SHARDS)*(1<<BITS);
    for(int i=gid();i<n;i+=stride()){
        unsigned k=BITS==16?x.word[i]:x.wide(WIDE,i);
        if(k>=(1u<<BITS)){bad(&m->err,23);k=0;}
        auto ranks=__match_any_sync(FULL,k);
        if(lane()+1==__ffs(ranks))atomicAdd(bins+k,__popc(ranks));
    }
}
template<int BITS,int SHARDS> G void count_bits(const unsigned* h,S* data){
    for(int i=gid();i<(1<<BITS);i+=stride()){
        unsigned count=0;
        for(int j=0;j<SHARDS;j++)count+=h[(j<<BITS)+i];
        for(int j=0;j<32;j++)data[(j<<BITS)+i]=S(count>>j&1);
    }
}
G void ordinary_source(Trace x,S* data){
    for(int i=gid();i<(1<<30);i+=stride())data[i]=S(int(x.word[i])-32768);
}
constexpr int LEAD=12+256,DIRLEN=30,SCREENLEN=19;
G void sizes(Trace x,unsigned* nj){
    int i=gid();
    if(i<=ST*T)nj[i]=i==ST*T?0:x.dirs[i].nj;
}
G void lead_bytes(Shape h,Trace x,B* head,Mail* m,const U* root,const unsigned* nj){
    const int j0=LEAD+DIRLEN*ST*T,s0=j0+3*nj[ST*T],e0=s0+SCREENLEN*h.r;
    const int bytes=e0+12*min(unsigned(EDGE),x.offset[T]);
    if(!gid()){
        store64(head,tag8("Q4Head32"));
        store32(head+8,bytes);m->public_len=bytes;
    }
    if(gid()<32)store64(head+12+8*gid(),root[gid()]);
    if(bytes>MAX_PUBLIC){if(!gid())bad(&m->err,24);return;}
    for(int i=gid();i<ST*T;i+=stride()){
        const auto& d=x.dirs[i];
        auto w=head+LEAD+i*DIRLEN;
        w[0]=d.k;store32(w+1,d.c);store32(w+5,d.norm);
        store64(w+9,d.cross);store64(w+17,d.improve);
        store16(w+25,d.edit[0]);store16(w+27,d.edit[1]);w[29]=d.nj;
        for(int j=0;j<d.nj;j++){
            auto q=head+j0+3*(nj[i]+j);
            store16(q,d.j[j]);q[2]=B(d.v[j]);
        }
    }
    for(int i=gid();i<h.r;i+=stride()){
        const auto& sc=x.screen[h.first()+i];
        auto w=head+s0+i*SCREENLEN;
        store16(w,sc.step);w[2]=B(sc.e);
        store32(w+3,sc.norm);store64(w+7,sc.error);store32(w+15,sc.count);
    }
    for(int i=gid();i<int(x.offset[T])&&i<EDGE;i+=stride()){
        auto w=head+e0+12*i;
        store32(w,x.edges[i].id);store64(w+4,x.edges[i].score);
    }
}
inline Keys advice(Program& p,device::Stack& trace,bool packed){
    auto s=p.s;
    Keys keys{p.a.get<int>(NEG+POS)};
    exterior(p,keys);
    Scope tmp(p.a);
    auto h=p.a.get<unsigned>(256*BASE+16*RAD);
    auto data=static_cast<S*>(trace.source);
    GPU(cudaMemsetAsync(h,0,4*(256*BASE+16*RAD),s));
    if(packed)count_words<<<256,1024,131072,s>>>(p.x.word,WIDE*M,h);
    else
        histogram<16,256><<<32768,256,0,s>>>(p.x,h,p.mail);
    histogram<20,16><<<32768,256,0,s>>>(p.x,h+256*BASE,p.mail);
    ordinary_source<<<32768,256,0,s>>>(p.x,data);
    count_bits<16,256><<<blocks(BASE),256,0,s>>>(h,data+CNT*M);
    count_bits<20,16><<<blocks(RAD),256,0,s>>>(h+256*BASE,data+CNT*M+NDIG);
    trace.commit(s);
    auto nj=p.a.get<unsigned>(ST*T+1);
    sizes<<<blocks(ST*T+1),256,0,s>>>(p.x,nj);
    scan(p,nj,ST*T+1);
    lead_bytes<<<2048,256,0,s>>>(p.h,p.x,p.head,p.mail,trace.image.public_payload,nj);
    return keys;
}
} // namespace q4
