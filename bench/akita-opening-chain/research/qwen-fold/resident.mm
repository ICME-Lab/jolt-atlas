// Synchronous bridge. The owner of every input matrix is the
// immutable signed-block source retained by the Rust prover.
#include "gpu.h"
#include <unistd.h>
extern "C" int project_shards(const uint8_t *code, size_t len, const int16_t *const *matrices,
                              const uint16_t *skip, const uint64_t *row, uint64_t *out, uint32_t compact) {
    static id<MTLCommandQueue> queue;
    static Pipeline prep, project, paired;
    @autoreleasepool {
        try {
            if (!project) {
                dev = MTLCreateSystemDefaultDevice();
                if (!dev || !dev.hasUnifiedMemory)
                    throw runtime_error("unified Metal device required");
                queue = [dev newCommandQueue];
                NSString *shader = [[NSString alloc] initWithBytes:code
                                                            length:len
                                                          encoding:NSUTF8StringEncoding];
                NSError *err = nil;
                auto lib = [dev newLibraryWithSource:shader options:nil error:&err];
                if (!lib)
                    throw runtime_error(err.localizedDescription.UTF8String);
                auto k = [&](NSString *name) {
                    NSError *e = nil;
                    auto p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name]
                                                                error:&e];
                    if (!p)
                        throw runtime_error(e.localizedDescription.UTF8String);
                    if (p.threadExecutionWidth != 32)
                        throw runtime_error("expected SIMD width 32");
                    return p;
                };
                prep = k(@"prepare_limbs");
                paired = k(@"column_project");
                project = k(@"resident_project");
            }
            auto a = buffer(N * 16), coeff = buffer(N * 16);
            memcpy(a.contents, row, N * 16);
            constexpr size_t group = 16 * N * 16;
            auto dest = buffer(38 * group);
            memset(dest.contents, 0, dest.length);
            auto cmd = [queue commandBuffer];
            launch(cmd, prep, @[ a, coeff ], N);
            auto enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:(compact ? paired : project)];
            [enc setBuffer:coeff offset:0 atIndex:1];
            unsigned active = 0;
            for(int l=0;l<38;++l) {
                int n=l<28?15:l==37?5:16;
                if (skip[l]>>n) throw runtime_error("invalid selected tile");
                active+=n-__builtin_popcount(skip[l]);
            }
            for (int l = 0; l < (compact?36:38); ++l) {
                int t = compact ? (l==35 ? 9:16) : (l < 28 ? 15 : l == 37 ? 5 : 16);
                size_t extent=(compact && l==35 ? size_t(8)*N*N+384*2*N : size_t(t)*N*N)*2;
                auto ptr = const_cast<int16_t *>(matrices[l]);
                if (reinterpret_cast<uintptr_t>(ptr) % getpagesize())
                    throw runtime_error("invalid alignment or selected tile");
                auto matrix = [dev newBufferWithBytesNoCopy:ptr
                                                     length:extent
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
                if (!matrix || matrix.contents != ptr)
                    throw runtime_error("cannot share matrix");
                [enc setBuffer:matrix offset:0 atIndex:0];
                [enc setBuffer:dest offset:(compact?0:l * group) atIndex:2];
                if (compact) {
                    uint32_t start=l*16;
                    [enc setBytes:skip length:38*sizeof(uint16_t) atIndex:3];
                    [enc setBytes:&start length:sizeof(start) atIndex:4];
                } else {
                    [enc setBytes:skip + l length:sizeof(uint16_t) atIndex:3];
                }
                [enc dispatchThreads:MTLSizeMake(t * N * 8, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(compact?256:128, 1, 1)];
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted)
                throw runtime_error("incomplete GPU projection");
            memcpy(out, dest.contents, dest.length);
            fprintf(stderr, "shared Metal row projection %s active %u cached %u identical buffers %u GPU ms %.6f\n",
                    dev.name.UTF8String, active, tiles - active, compact?36u:38u, (cmd.GPUEndTime-cmd.GPUStartTime)*1000);
            return 0;
        } catch (const std::exception &error) {
            fprintf(stderr, "%s\n", error.what());
            return 1;
        }
    }
}

// Every command is synchronous. The prover owns the 36 weight arrays
// and a centered output vector. No device allocation survives the call.
extern "C" int fold_weights(const uint8_t *code, size_t len, const int16_t *const *matrices,
                            const uint16_t *offsets, int32_t *out, uint32_t mode) {
    static id<MTLCommandQueue> queue;
    static Pipeline pipes[3];
    @autoreleasepool {
        try {
            if (!queue) {
                if (!dev || !dev.hasUnifiedMemory)
                    throw runtime_error("expected a resident GPU projection first");
                NSString *shader = [[NSString alloc] initWithBytes:code length:len
                                                          encoding:NSUTF8StringEncoding];
                NSError *error = nil;
                auto lib = [dev newLibraryWithSource:shader options:nil error:&error];
                if (!lib)
                    throw runtime_error(error.localizedDescription.UTF8String);
                NSString *names[] = {@"direct_fold", @"window_fold", @"short_fold"};
                for (int k = 0; k < 3; ++k) {
                    auto fun = [lib newFunctionWithName:names[k]];
                    pipes[k] = [dev newComputePipelineStateWithFunction:fun error:&error];
                    if (!pipes[k])
                        throw runtime_error(error.localizedDescription.UTF8String);
                    if (pipes[k].maxTotalThreadsPerThreadgroup < 256)
                        throw runtime_error("insufficient workgroup size");
                }
                queue = [dev newCommandQueue];
            }
            if (mode > 3 || !queue)
                throw runtime_error("invalid fold dispatch");
            Buffer w[36];
            for (int i=0; i<36; ++i) {
                auto ptr = const_cast<int16_t *>(matrices[i]);
                size_t bytes = i==35 ? size_t(8*N+2*384)*N*2 : size_t(16)*N*N*2;
                if (reinterpret_cast<uintptr_t>(ptr) % getpagesize())
                    throw runtime_error("invalid weight alignment");
                w[i] = [dev newBufferWithBytesNoCopy:ptr length:bytes
                                             options:MTLResourceStorageModeShared deallocator:nil];
                if (!w[i] || w[i].contents != ptr)
                    throw runtime_error("failed to borrow column");
            }
            Buffer challenge = buffer(36*8*31*sizeof(*offsets));
            memcpy(challenge.contents, offsets, challenge.length);
            Buffer response = buffer(N*2048*sizeof(*out));
            const char *names[] = {"direct", "window", "short"};
            // All permutations once. First run of each pipeline is warmup.
            constexpr unsigned orders[][3] = {{0,1,2},{0,2,1},{1,0,2},{2,1,0},{1,2,0},{2,0,1}};
            bool first = true;
            for (int trial = mode==3 ? -1 : 0; trial < (mode==3 ? 6 : 1); ++trial) {
                for (unsigned slot = 0; slot < (mode==3 ? 3u : 1u); ++slot) {
                    unsigned m = mode==3 ? orders[max(0,trial)][slot] : mode;
                    @autoreleasepool {
                        auto cmd = [queue commandBuffer];
                        for (unsigned i=0; i<36; i+=4) {
                            auto enc = [cmd computeCommandEncoder];
                            [enc setComputePipelineState:pipes[m]];
                            for (unsigned j=0; j<4; ++j) [enc setBuffer:w[i+j] offset:0 atIndex:j];
                            [enc setBuffer:challenge offset:0 atIndex:4];
                            [enc setBuffer:response offset:0 atIndex:5];
                            [enc setBytes:&i length:sizeof(i) atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                            [enc endEncoding];
                        }
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        if (cmd.status != MTLCommandBufferStatusCompleted)
                            throw runtime_error("failed to compute sparse response");
                        if (first) {
                            memcpy(out, response.contents, response.length);
                            first = false;
                        } else if (memcmp(out, response.contents, response.length)) {
                            throw runtime_error("unequal GPU responses");
                        }
                        fprintf(stderr, "sparse,%s,%d,%u,%s,%.6f\n", dev.name.UTF8String,trial,slot,names[m],
                                1000*(cmd.GPUEndTime-cmd.GPUStartTime));
                    }
                }
            }
            return 0;
        } catch (const std::exception &error) {
            fprintf(stderr, "%s\n", error.what());
            return 1;
        }
    }
}
