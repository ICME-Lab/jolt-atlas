// F5543-F5545. logf proposes an interior trial only. Every update
// and the two final inequalities use the exact integer table.
template<int N> D int reduce_sum(int a){
    int v=__reduce_add_sync(FULL,a);
    if constexpr(N==32)return v;
    else{
        __shared__ int part[N/32];
        __syncthreads();
        if(!lane())part[threadIdx.x/32]=v;
        __syncthreads();
        return __reduce_add_sync(FULL,lane()<N/32?part[lane()]:0);
    }
}
template<int N> D int reduce_max(int a){
    int v=__reduce_max_sync(FULL,a);
    if constexpr(N==32)return v;
    else{
        __shared__ int part[N/32];
        __syncthreads();
        if(!lane())part[threadIdx.x/32]=v;
        __syncthreads();
        return __reduce_max_sync(FULL,lane()<N/32?part[lane()]:INT32_MIN);
    }
}
template<int N,int R> D int total_at(const W* lut,int (&d)[R],int mid){
    int total=0;
    #pragma unroll
    for(int i=0;i<R;i++)total+=lut[min(d[i]+mid,32768)];
    return reduce_sum<N>(total);
}
template<int N,int R> D int tighten(const W* lut,int (&d)[R],int units,int lo,int hi){
    while(lo+1<hi){
        int mid=(lo+hi)/2;
        if(total_at<N>(lut,d,mid)>units)lo=mid;else hi=mid;
    }
    return hi;
}
template<int N,int R,bool Prune>
D int search_gap(const W* lut,int (&d)[R],int units,int zero,int& candidates){
    int z=total_at<N>(lut,d,0);
    if(z<=units)return 0;
    int lo=0,hi=zero;
    if constexpr(Prune){
        int proposal=int(1912.f*__logf(float(z)/units))-(units==4096?192:48);
        proposal=max(1,min(hi-1,proposal));
        if(total_at<N>(lut,d,proposal)>units)lo=proposal;else hi=proposal;
        constexpr int CAP=2048;
        __shared__ W live[CAP];
        __shared__ int count;
        if(!threadIdx.x)count=0;
        __syncthreads();
        #pragma unroll
        for(int i=0;i<R;i++){
            bool keep=d[i]+lo<zero;
            U32 mask=__ballot_sync(FULL,keep);
            if(mask){
                int start=!lane()?atomicAdd(&count,__popc(mask)):0;
                int slot=__shfl_sync(FULL,start,0)+__popc(mask&((1u<<lane())-1u));
                if(keep&&slot<CAP)live[slot]=W(d[i]);
            }
        }
        __syncthreads();
        candidates=count;
        if(count<=CAP){
            int kept[CAP/N];
            #pragma unroll
            for(int i=0;i<CAP/N;i++){
                int j=i*N+threadIdx.x;
                kept[i]=j<count?live[j]:32768;
            }
            if(count<=N*2){
                int two[2]={kept[0],kept[1]};
                return tighten<N>(lut,two,units,lo,hi);
            }
            return tighten<N>(lut,kept,units,lo,hi);
        }
    }
    return tighten<N>(lut,d,units,lo,hi);
}
