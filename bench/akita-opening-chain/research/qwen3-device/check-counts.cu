#include <climits>
#include "counts.cuh"

using namespace q3;
__host__ __device__ static W pattern(int j,int test){
    if(test==0)return 0;
    if(test==1)return 65535;
    if(test==2)return j;
    if(test==3)return j<65535?42:j<131070?43:j==131070?42:32768;
    if(test==4)return ((j>>5)+j%7)&1;
    return W(0x9e3779b9u*unsigned(j^(j>>15))>>16);
}
G void generate(W* words,int test){
    for(int i=gid();i<(1<<30);i+=stride())
        words[i]=pattern((i>>18)*1024+(i&1023),test);
}
int main(){
    Shape h(1024,1001,1);
    auto words=device::alloc<W>(1<<30);
    auto hist=device::alloc<unsigned>(256*65536);
    GPU(cudaFuncSetAttribute(count_words<1>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes));
    GPU(cudaFuncSetAttribute(count_words<2>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes));
    puts("pattern,passes,stripes,keys_per_stripe,items_per_stripe,max_count");
    for(int test=0;test<6;test++){
        generate<<<4096,256>>>(words,test);
        std::vector<unsigned> want(65536);
        for(int j=0;j<(1<<22);j++)want[pattern(j,test)]++;
        for(int passes:{1,2}){
            count_range(h,words,hist,nullptr,passes);
            GPU(cudaGetLastError());
            auto got=device::download(hist,256*65536);
            for(unsigned i=0;i<got.size();i++)
                if(got[i]!=want[i%65536]){
                    fprintf(stderr,"mismatch %d %d %u %u %u\n",test,passes,i,got[i],want[i%65536]);
                    return 1;
                }
            printf("%d,%d,256,65536,4194304,%u\n",test,passes,*std::max_element(want.begin(),want.end()));
        }
    }
    GPU(cudaFree(words));
    GPU(cudaFree(hist));
}
