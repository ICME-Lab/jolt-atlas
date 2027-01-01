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
    const auto* src=reinterpret_cast<const int4*>(x.gate);
    for(int i=gid();i<(L*F*T)/4;i+=stride()){
        int4 q=src[i];
        int vals[4]={q.x,q.y,q.z,q.w};
        #pragma unroll
        for(int k=0;k<4;k++){
            int g=vals[k];
            if(g>=-BELOW&&g<ABOVE)continue;
            int j=atomicAdd(count,1);
            if(j<TAIL_CAP)tails[j]=g;else bad(&m->err,21);
        }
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
            x.set(EXT,i,W(d));
            x.set(EXT,NEG+i,W(d>>16));
            keys.exterior[i]=g;
        }else{
            int j=i-NEG,g=lo+j<n?values[lo+j]:n>lo?values[n-1]:ABOVE;
            int v=(g+512)>>10,d=v-4100,r=g+512-v*1024;
            x.set(EXT,2*NEG+j,W(d));
            x.set(EXT,2*NEG+POS+j,W(d>>16));
            x.set(EXT,2*NEG+2*POS+j,W(r));
            x.set(EXT,2*NEG+3*POS+j,W(1023-r));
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
G void count_words(const W* lo,const W* hi,int n,unsigned* hist){
    extern __shared__ unsigned bins[];
    int t=threadIdx.x,b=blockIdx.x;
    auto out=hist+65536*b;
    for(int i=t;i<32768;i+=1024)bins[i]=0;
    __syncthreads();
    const auto* lo4=reinterpret_cast<const uint4*>(lo);
    const auto* hi4=reinterpret_cast<const uint4*>(hi);
    int n8=n>>3;
    for(int i=1024*b+t;i<n8;i+=262144){
        uint4 v=i<(1<<27)?lo4[i]:hi4[i-(1<<27)];
        unsigned xor_mask=i<(1<<27)?0x80008000u:0u;
        unsigned words[4]={v.x^xor_mask,v.y^xor_mask,v.z^xor_mask,v.w^xor_mask};
        #pragma unroll
        for(int c=0;c<4;c++){
            unsigned ks[2]={words[c]&65535u,words[c]>>16};
            #pragma unroll
            for(int h=0;h<2;h++){
                unsigned k=ks[h];
                unsigned votes=__match_any_sync(FULL,k);
                if(lane()+1!=__ffs(votes))continue;
                unsigned delta=unsigned(__popc(votes))<<(16*(k&1));
                unsigned old=atomicAdd(bins+(k>>1),delta);
                if((old&65535)+(delta&65535)>=65536)atomicAdd(out+(k&~1u),1u);
                if(old+delta<old)atomicAdd(out+(k|1),1u);
            }
        }
    }
    __syncthreads();
    for(int i=t;i<32768;i+=1024){
        unsigned v=bins[i],lo_c=out[2*i],hi_c=out[2*i+1];
        out[2*i]=(v&65535)+(lo_c<<16);
        out[2*i+1]=(v>>16)+(hi_c<<16)-lo_c;
    }
}
// 64 KiB hot-band shared-memory histogram for GPUs with <128 KiB opt-in SMEM (e.g. sm_120 RTX 5090).
// Buffers [0, 16384) (unsigned word_hi near 0) and [24576, 40960) (signed word_lo near 32768).
G void count_words_64k(const W* lo,const W* hi,int n,unsigned* hist){
    extern __shared__ unsigned bins[];
    int t=threadIdx.x,b=blockIdx.x;
    auto out=hist+65536*b;
    for(int i=t;i<16384;i+=1024)bins[i]=0;
    __syncthreads();
    const auto* lo4=reinterpret_cast<const uint4*>(lo);
    const auto* hi4=reinterpret_cast<const uint4*>(hi);
    int n8=n>>3;
    for(int i=1024*b+t;i<n8;i+=262144){
        uint4 v=i<(1<<27)?lo4[i]:hi4[i-(1<<27)];
        unsigned xor_mask=i<(1<<27)?0x80008000u:0u;
        unsigned words[4]={v.x^xor_mask,v.y^xor_mask,v.z^xor_mask,v.w^xor_mask};
        #pragma unroll
        for(int c=0;c<4;c++){
            unsigned ks[2]={words[c]&65535u,words[c]>>16};
            #pragma unroll
            for(int h=0;h<2;h++){
                unsigned k=ks[h];
                unsigned votes=__match_any_sync(FULL,k);
                if(lane()+1!=__ffs(votes))continue;
                unsigned cnt=__popc(votes);
                if(k<16384u||(k>=24576u&&k<40960u)){
                    unsigned s=k<16384u?k:k-8192u;
                    unsigned delta=cnt<<(16*(s&1));
                    unsigned old=atomicAdd(bins+(s>>1),delta);
                    if((old&65535)+(delta&65535)>=65536)atomicAdd(out+(k&~1u),1u);
                    if(old+delta<old)atomicAdd(out+(k|1),1u);
                }else{
                    atomicAdd(out+k,cnt);
                }
            }
        }
    }
    __syncthreads();
    for(int i=t;i<16384;i+=1024){
        unsigned k0=i<8192?2*i:2*i+8192;
        unsigned v=bins[i],lo_c=out[k0],hi_c=out[k0+1];
        out[k0]=(v&65535)+(lo_c<<16);
        out[k0+1]=(v>>16)+(hi_c<<16)-lo_c;
    }
}

template<int BITS,int SHARDS> G void histogram(Trace x,unsigned* h,Mail* m){
    constexpr int n=(BITS==16?WIDE:WORDS-WIDE)*M;
    auto bins=h+(blockIdx.x%SHARDS)*(1<<BITS);
    for(int i=gid();i<n;i+=stride()){
        unsigned k=BITS==16?(i<(1<<30)?unsigned(W(x.word_lo[i]^0x8000u)):unsigned(x.word_hi[i-(1<<30)])):x.wide(WIDE,i);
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
    for(int i=gid();i<(1<<30);i+=stride())data[i]=S(x.word_lo[i]);
}
// I0730, F5500-F5503. Four 128-stage groups in each spare plane.
constexpr int BAND=CNT+68,STRIPS=14,ROWS=ST*T;
constexpr I M24=1<<24,SMALL_EPS=I(H)*EPS_FACTOR*M24;
static_assert(BAND+STRIPS<=2048);
D bool regular(const Dir& d){
    if(d.k<8||d.k>20||d.nj)return false;
    int64_t m=I(1)<<d.k;
    return d.c>1+(m*BASE/2-BASE+m-2)/(m-1);
}
D int limb_site(int j,int u){return (BAND+j/4)*M+u%T*K+(j%4)*128+u/T;}
D void two(W* w,I v,int step){w[0]=W(v%step);w[1]=W(v/step);}
D void three(W* w,I v){w[0]=W(v);w[1]=W((v>>16)&15);w[2]=W(v>>20);}
D void four(W* w,I v){w[0]=W(v);w[1]=W(v>>16);w[2]=W((v>>32)&4095);w[3]=W(v>>44);}
D I cut_words(W* w,I t,int upper){
    I h=SMALL_EPS/t,v=SMALL_EPS%t;
    if(!v&&!upper){--h;v=t;}
    I l=upper?(M24*v+t-1)/t:(M24*v-1)/t;
    I rem=upper?t*l-M24*v:M24*v-t*l-1;
    two(w,h,511);two(w+2,l,511);
    three(w+4,v);three(w+7,rem);
    return M24*h+l;
}
G void row_witness(Trace x,Mail* mail){
    int u=gid();if(u>=ROWS)return;
    W words[53]{};
    const auto& d=x.dirs[u];
    U iv=reciprocal(num(d.beta()),&mail->err).c0;
    for(int k=0;k<4;k++)words[19+k]=W(iv>>(16*k));
    if(regular(d)){
        I m=I(1)<<d.k;
        words[d.k-8]=1;
        words[13]=W(d.c-1);words[14]=W(d.c-2-(m*BASE/2-BASE+m-2)/(m-1));
        words[15]=W(d.c/2);
        for(int k=0;k<3;k++)words[16+k]=W(d.d>>(16*k));
        I R=I(H)<<((u/T&1)?16:20);
        I cap=(u/T&1)?168428799LL:2686977279LL;
        I slack=cap-d.norm;
        I P=cut_words(words+33,d.d,1),G0=cut_words(words+43,d.a,0);
        // Wide intermediates protect invalid witnesses before bad() is observed.
        Z v=Z(d.d)*(R-d.norm)-2*Z(d.cross)-P;
        Z w=(d.d-d.a)*(R+d.norm)+G0-P-v;
        if(slack<0||slack>=1<<26||v<0||v>=Z(1)<<60||w<0||w>=Z(1)<<60)bad(&mail->err,25);
        two(words+23,slack,1024);four(words+25,I(v));four(words+29,I(w));
    }
    for(int j=0;j<53;j++)x.set(0,limb_site(j,u),words[j]);
}
// F5546. One joint integer count per bit across both typed tables.
constexpr int TOTAL_AT=12+256+8,LEAD=TOTAL_AT+128,DIRLEN=30,SCREENLEN=19;
G void column_ones(B* head,const S* data){
    int j=blockIdx.y;
    I n=0;
    for(int i=gid();i<RAD;i+=stride()){
        n+=data[NDIG+j*RAD+i];
        if(i<BASE)n+=data[j*BASE+i];
    }
    n=all(n);
    if(!threadIdx.x)atomicAdd(reinterpret_cast<U32*>(head+TOTAL_AT)+j,U32(n));
}
G void sizes(Trace x,unsigned* nj){
    int i=gid();
    if(i<ROWS){
        const auto& d=x.dirs[i];
        nj[i]=!regular(d);nj[i+ROWS]=d.nj;
        nj[i+2*ROWS]=(d.edit[0]!=0)+(d.edit[1]!=0);
    }
    if(!i)nj[3*ROWS]=0;
}
G void lead_bytes(Shape h,Trace x,B* head,Mail* m,const U* root,const unsigned* nj){
    const int n=nj[ROWS],jump=nj[ROWS*2]-n,changed=nj[ROWS*3]-nj[ROWS*2];
    const int j0=LEAD+DIRLEN*n,ed=j0+3*jump,s0=ed+4*changed,e0=s0+SCREENLEN*h.r;
    const int bytes=e0+12*min(unsigned(EDGE),x.offset[T]);
    if(!gid()){
        store64(head,tag8("Q4Head38"));
        store32(head+8,bytes);m->public_len=bytes;
        store32(head+268,n);store32(head+272,changed);
    }
    if(gid()<32)store64(head+12+8*gid(),root[gid()]);
    if(bytes>MAX_PUBLIC){if(!gid())bad(&m->err,24);return;}
    for(int i=gid();i<ROWS;i+=stride()){
        const auto& d=x.dirs[i];
        for(int k=0;k<2;k++)if(d.edit[k]){
            unsigned key=i|((abs(d.edit[k])-1)<<17)|((d.edit[k]<0)<<29);
            store32(head+ed+4*(nj[2*ROWS+i]-nj[2*ROWS]+k),key);
        }
        if(regular(d))continue;
        auto w=head+LEAD+nj[i]*DIRLEN;
        store32(w,i);w[4]=d.k;store32(w+5,d.c);store32(w+9,d.norm);
        store64(w+13,d.cross);store64(w+21,d.improve);w[29]=d.nj;
        for(int j=0;j<d.nj;j++){
            auto q=head+j0+3*(nj[ROWS+i]-n+j);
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
inline Keys advice(Program& p,device::Stack& trace,int hist_mode){
    auto s=p.s;
    Keys keys{p.a.get<int>(NEG+POS)};
    exterior(p,keys);
    row_witness<<<blocks(ROWS),256,0,s>>>(p.x,p.mail);
    Scope tmp(p.a);
    auto h=p.a.get<unsigned>(256*BASE+16*RAD);
    auto data=static_cast<S*>(trace.source);
    GPU(cudaMemsetAsync(h,0,4*(256*BASE+16*RAD),s));
    if(hist_mode==2)count_words<<<256,1024,131072,s>>>(p.x.word_lo,p.x.word_hi,WIDE*M,h);
    else if(hist_mode==1)count_words_64k<<<256,1024,65536,s>>>(p.x.word_lo,p.x.word_hi,WIDE*M,h);
    else
        histogram<16,256><<<32768,256,0,s>>>(p.x,h,p.mail);
    histogram<20,16><<<32768,256,0,s>>>(p.x,h+256*BASE,p.mail);
    if(reinterpret_cast<const void*>(p.x.word_lo)!=reinterpret_cast<const void*>(data))
        ordinary_source<<<32768,256,0,s>>>(p.x,data);
    count_bits<16,256><<<blocks(BASE),256,0,s>>>(h,data+CNT*M);
    count_bits<20,16><<<blocks(RAD),256,0,s>>>(h+256*BASE,data+CNT*M+NDIG);
    GPU(cudaMemsetAsync(p.head+TOTAL_AT,0,128,s));
    column_ones<<<dim3(512,32),256,0,s>>>(p.head,data+CNT*M);
    trace.commit(s);
    auto nj=p.a.get<unsigned>(3*ROWS+1);
    sizes<<<blocks(3*ROWS+1),256,0,s>>>(p.x,nj);
    scan(p,nj,3*ROWS+1);
    lead_bytes<<<2048,256,0,s>>>(p.h,p.x,p.head,p.mail,trace.image.public_payload,nj);
    return keys;
}
} // namespace q4
