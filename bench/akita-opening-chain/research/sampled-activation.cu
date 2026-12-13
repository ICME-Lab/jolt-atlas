// Isolated first-send costs. Use the published engine with deterministic test coins.
#include "engine/engine_cpu.h"
#include "engine/engine_gpu.cuh"
#include "engine/tests/expand_coins.cuh"
#include <chrono>
#include <cstdio>
#include <cassert>
using namespace blk;
int main(){
    constexpr size_t n=1<<22;
    const Code code{23,n,219};
    assert(code_ok(code));
    u8* data;
    assert(cudaMalloc(&data,106*3*n)==cudaSuccess);
    assert(cudaMemset(data,0x29,106*3*n)==cudaSuccess);
    EngineGpu engine;
    for(size_t rows:{106,104,42,12,10,5,4}){
        std::vector<OraclePart> part(1);
        part[0].main=engine.adopt(data,Cell::S24,1,rows,n);
        part[0].code=code;
        OracleTreeShape shape;
        shape.log_n=23;shape.main_symbols={rows};shape.mask_symbols={0};
        shape.run.w[0]=6;shape.parameters.w[0]=9;shape.salt_bytes=40;
        for(int trial=0;trial<=3;trial++){
            ExpandCoins coins(3+trial);
            Digest digest;
            assert(cudaDeviceSynchronize()==cudaSuccess);
            auto start=std::chrono::steady_clock::now();
            auto id=engine.commit(part,shape,coins,digest);
            assert(cudaDeviceSynchronize()==cudaSuccess);
            double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            printf("activation rows=%zu trial=%d ms=%.3f\n",rows,trial,ms);fflush(stdout);
            engine.close(id);
        }
        engine.drop(part[0].main);
    }
    assert(cudaFree(data)==cudaSuccess);
}
