#pragma once
#include "core.cuh"

namespace q4 {
// Keccak-f[1600] is shared with Akita. These application hashes use SHA3
// and SHAKE's XOR absorption, including the last short block.
constexpr U tag8(const char* s){
    U v=0;
    for(int i=0;i<8;i++)v|=U(B(s[i]))<<(8*i);
    return v;
}

template<int H> D U sponge(U header,const void* data,int count,unsigned suffix){
    const int l=lane();
    auto src=static_cast<const U*>(data);
    int stop=H+(count>>3),tail=count&7;
    U x=0;
    for(int i=0;i<=stop;i+=17){
        int j=i+l;
        U v=0;
        if(l<17){
            if(j<H)v=header;
            else if(j<stop)v=src[j-H];
            else if(j==stop){
                if(tail)v=src[j-H]&((U(1)<<(tail*8))-1);
                v|=U(suffix)<<(tail*8);
            }
            if(l==16 && stop<i+17)v^=U(1)<<63;
        }
        x=keccak(x^v,l);
    }
    return x;
}
// Each requested coordinate gets the next canonical word in its own block.
// Even a rejected word leaves the exact XOF reader in agreement.
D void samples(U v,int first,U* out,int count){
    int l=lane();
    for(int off=0;off<count;){
        const bool good=l>=first&&l<17&&v<modulus;
        unsigned mask=__ballot_sync(FULL,good);
        int i=off+__popc(mask&((1u<<l)-1));
        if(good&&i<count)out[i]=v;
        off+=__popc(mask);
        if(off<count)v=keccak(v,l);
        first=0;
    }
}
G void start_seed(Mail* m,const U* pin,const unsigned* ids,int bytes){
    int l=lane();
    U magic=m->first?tag8("Q4Twin38"):tag8("Q4Head38");
    U head=l==0?magic:l<5?pin[l-1]:0;
    U h=sponge<5>(head,ids,bytes,6);
    if(l<4)m->seed[l]=h;
}
G void stripes(const Mail* m,const B* head,U* hashes){
    int i=gid()/32,l=lane(),len=int(m->public_len);
    int step=8*((len+8191)/8192);
    int j=min(i*step,len);
    U v=sponge<1>(tag8("Q4Leaf01"),head+j,min(step,len-j),6);
    if(l<4)hashes[i*4+l]=v;
}
G void seal_lead(const Mail* m,const U* leaves,U* digest){
    U domain=tag8("Q4Lead01");
    U x=sponge<2>(lane()==0?domain:U(m->public_len),leaves,32768,6);
    if(lane()<4)digest[lane()]=x;
}
D void absorb_draw(Mail* m,const void* data,int bytes,E* coins,int n){
    int l=lane();
    int j=l-1;
    U header=j<0?tag8("Q4Step01"):j<4?m->seed[j]:U(j==4?n:bytes);
    U v=sponge<7>(header,data,bytes,31);
    if(l<4)m->seed[l]=v;
    if(n<=6)samples(v,4,reinterpret_cast<U*>(coins),2*n);
}
G void step_seed(Mail* m,const void* data,int bytes,E* coins,int n){
    absorb_draw(m,data,bytes,coins,n);
}
G void bulk(Mail* m,E* coins,int n){
    int i=gid()>>5;
    if(i*8>=n)return;
    U domain=tag8("Q4Bulk01");
    U head=lane()==0?domain:lane()<5?m->seed[lane()-1]:U(i+1);
    U v=sponge<6>(head,nullptr,0,31);
    samples(v,0,reinterpret_cast<U*>(coins+i*8),2*min(n-8*i,8));
}
G void mask_fields(const E* clear,const E* pads,E* out,int absorbed,int nf,
                   int pad_cursor,int unmasked_begin,int unmasked_end){
    int i=absorbed+gid();
    if(i>=nf)return;
    if(i>=unmasked_begin&&i<unmasked_end){
        out[i]=clear[i];
    }else{
        int skip_before=(unmasked_begin>=absorbed&&unmasked_end<=i)?(unmasked_end-unmasked_begin):0;
        int pi=pad_cursor+(i-absorbed)-skip_before;
        out[i]=clear[i]+pads[pi];
    }
}
inline E* Program::draw(int n){
    E* ptr=grab(n);
    if(zk_pads!=nullptr){
        need(started,"zk masked draw requires pre-seeded mail");
        int count=nf-absorbed;
        if(count>0){
            int skip=(zk_unmasked_begin>=absorbed&&zk_unmasked_end<=nf)
                ?(zk_unmasked_end-zk_unmasked_begin):0;
            mask_fields<<<blocks(count),256,0,s>>>(
                fields,zk_pads,zk_masked,absorbed,nf,zk_pad_cursor,
                zk_unmasked_begin,zk_unmasked_end);
            zk_pad_cursor+=(count-skip);
        }
        step_seed<<<1,32,0,s>>>(mail,zk_masked+absorbed,count*16,ptr,n);
    }else if(!started){
        need(nf==0,"unexpected fields before seal");
        Scope scratch(a);
        U* tree=a.get<U>(4100);
        start_seed<<<1,32,0,s>>>(mail,model.pin,request,4*(T+8));
        stripes<<<128,256,0,s>>>(mail,head,tree);
        seal_lead<<<1,32,0,s>>>(mail,tree,tree+4096);
        step_seed<<<1,32,0,s>>>(mail,tree+4096,32,ptr,n);
        started=true;
    }else{
        step_seed<<<1,32,0,s>>>(mail,fields+absorbed,(nf-absorbed)*16,ptr,n);
    }
    if(n>6)bulk<<<(n+63)/64,256,0,s>>>(mail,ptr,n);
    absorbed=nf;
    return ptr;
}
// F5550, F5554 and F5555. SHAKE256(tag || chain || nonce_le64).
// One guarded query per committed prefix. The first 64 bits pay for
// the predicate. Continue with 32 fresh bytes and field samples.
template<int Bits> constexpr U price_tag(){return Bits==24?tag8("Q4Bits24"):tag8("Q4Hist22");}
D U rot_price(U x,unsigned r){return r?(x<<r)|(x>>(64-r)):x;}
template<int Bits> D U price_word(const Mail* m,U nonce){
    const unsigned rot[25]={0,1,62,28,27,36,44,6,55,20,3,10,43,25,39,41,45,15,21,8,18,2,61,56,14};
    U v[25]{};
    v[0]=price_tag<Bits>();
    #pragma unroll
    for(int j=0;j<4;j++)v[j+1]=m->seed[j];
    v[5]=nonce;v[6]=31;v[16]=U(1)<<63;
    #pragma unroll 1
    for(int k=0;k<24;k++){
        U p[5],b[25];
        #pragma unroll
        for(int j=0;j<5;j++)p[j]=v[j]^v[j+5]^v[j+10]^v[j+15]^v[j+20];
        #pragma unroll
        for(int i=0;i<25;i++){
            int j=(i%5+3*(i/5))%5+5*(i%5);
            b[i]=rot_price(v[j]^p[(j+4)%5]^rot_price(p[(j+1)%5],1),rot[j]);
        }
        #pragma unroll
        for(int i=0;i<25;i++){
            int r=i/5*5;
            v[i]=b[i]^(~b[r+(i+1)%5]&b[r+(i+2)%5]);
        }
        v[0]^=akita_cuda::round_constant[k];
    }
    return v[0];
}
// Volunteer warps take disjoint groups of 32 consecutive trials.
// Counter scratch lives in the unused high word of the nonce slot.
template<int Bits> G void price_queue(const Mail* m,U32* best){
    for(;;){
        U start=lane()?0:atomicAdd(reinterpret_cast<unsigned long long*>(best+2),32ull);
        start=__shfl_sync(FULL,start,0);
        U32 seen=lane()?0:atomicAdd(best,0u);
        if(start>=__shfl_sync(FULL,seen,0))return;
        U i=start+lane();
        if(!(price_word<Bits>(m,i)&((1u<<Bits)-1))&&i<0xffffffffu)
            atomicMin(best,U32(i));
    }
}
template<int Bits> G void price_finish(Mail* m,const U32* best,E* coins){
    int l=lane();
    U nonce=*best;
    U head=l==0?price_tag<Bits>():l<5?m->seed[l-1]:nonce;
    U v=sponge<6>(head,nullptr,0,31);
    if(!l&&((v&((1u<<Bits)-1))||nonce==0xffffffffu))bad(&m->err,71);
    if(l>=1&&l<=4)m->seed[l-1]=v;
    samples(v,5,reinterpret_cast<U*>(coins),Bits==24?4:2);
}
template<int Bits=24> inline E* price(Program& p){
    static_assert(Bits==24||Bits==22);
    p.draw(0);
    auto item=p.emit();
    auto best=reinterpret_cast<U32*>(item);
    GPU(cudaMemsetAsync(item,0,sizeof(E),p.s));
    GPU(cudaMemsetAsync(best,255,4,p.s));
    price_queue<Bits><<<528,128,0,p.s>>>(p.mail,best);
    GPU(cudaMemsetAsync(best+2,0,8,p.s));
    auto z=p.grab(Bits==24?2:1);
    price_finish<Bits><<<1,32,0,p.s>>>(p.mail,best,z);
    p.absorbed=p.nf;
    return z;
}
G void stack_query(E* point,U* session,const E* low,const E* value,const E* high,const E* binding,
                   int cols,int bits,int extra) {
    int i=threadIdx.x;
    if(i<bits)point[i]=low[i];
    if(i<extra)point[bits+i]=high[i];
    if(session&&i<4)session[i]=reinterpret_cast<const U*>(binding)[i];
    E sum{};
    for(int j=i;j<cols;j+=blockDim.x)addto(sum,value[j]*chi(high,extra,j));
    sum=all(sum);
    if(!i)point[bits+extra]=sum;
}
struct Query { const E *point,*values; };
inline void bind_all(Program& p,device::Stack* const (&groups)[3],Query (&q)[3]){
    auto high=p.draw(10);
    auto session=p.draw(2);
    const int cols[]={256,1,4};
    const int extra[]={8,0,2};
    for(int i=0,j=0;i<3;j+=extra[i],++i){
        auto& g=*groups[i];
        stack_query<<<1,256,0,p.s>>>(g.point,g.binding,q[i].point,q[i].values,
            high+j,session,cols[i],int(g.n)-extra[i],extra[i]);
    }
}
struct Fragment {
    const OpeningWireRecords* result;
    const B* data;
    size_t cap;
};
struct Output {
    B* packet;
    Mail* m;
    const B* head;
    const E* fields;
    int n;
    Fragment native;
    bool paired;
};
G void pack_result(Output out){
    // The native frame starts immediately after the application fields.
    auto m=out.m;
    unsigned pub=m->first?0:m->public_len;
    unsigned begin=m->first?m->first:(out.paired?16:0);
    size_t offset=begin+pub+out.n*sizeof(E);
    if(pub>MAX_PUBLIC||offset>MAX_BYTES){if(!gid())bad(&m->err,31);return;}
    auto f=out.native;
    if(!f.result->success||!f.result->size||f.result->size>f.cap||
       offset+4+f.result->size>MAX_BYTES){if(!gid())bad(&m->err,32);return;}
    int n=int(f.result->size);
    if(!gid())m->bytes=unsigned(offset+4+n);
    for(int i=gid();i<int(pub);i+=stride())out.packet[begin+i]=out.head[i];
    offset=begin+pub;
    auto body=reinterpret_cast<const B*>(out.fields);
    for(int i=gid();i<out.n*16;i+=stride())out.packet[offset+i]=body[i];
    offset+=out.n*16;
    if(!gid())store32(out.packet+offset,n);
    for(int i=gid();i<n;i+=stride())out.packet[offset+4+i]=f.data[i];
}
// After the first pack all of its byte offsets are immutable. Subsequent
// kernels reuse their workspaces but append only the next suffix.
G void next_lane(B* packet,Mail* m){
    if(m->err)return;
    store64(packet,tag8("Q4Pair38"));
    store32(packet+8,m->public_len);
    store32(packet+12,m->bytes-16);
    m->first=m->bytes;
}
G void return_packet(const B* packet,const Mail* m,B* output,unsigned* status){
    unsigned n=m->err?0:m->bytes;
    for(unsigned i=gid();i<n;i+=stride())output[i]=packet[i];
    if(!gid()){status[0]=n;status[1]=m->err;}
}
} // namespace q4
