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

// One output per digit group. Offsets are in block order, unit terms
// before doubled terms. Each trial uses exactly the same transcript.
extern "C" int fold_digits(const uint8_t *code, size_t len, const uint8_t *const *slabs,
                           const uint8_t *offsets, int32_t *out, uint32_t shape,
                           uint32_t width, uint32_t terms, uint32_t mode) {
    static id<MTLCommandQueue> queue;
    static id<MTLLibrary> library;
    static Pipeline pipes[4][3];
    @autoreleasepool {
        try {
            if (mode>3 || shape>3 || (width!=6 && width!=7) || (shape==0 ? (terms!=41 && terms!=42) : terms!=31))
                throw runtime_error("invalid digit geometry");
            NSError *error=nil;
            if (!library) {
                if (!dev || !dev.hasUnifiedMemory)
                    throw runtime_error("expected a resident GPU projection first");
                auto shader=[[NSString alloc] initWithBytes:code length:len encoding:NSUTF8StringEncoding];
                library=[dev newLibraryWithSource:shader options:nil error:&error];
                if (!library) throw runtime_error(error.localizedDescription.UTF8String);
                queue=[dev newCommandQueue];
                if (!queue) throw runtime_error("digit queue");
            }
            NSString *names[][3]={{@"single_one",@"single_tile",@"single_pair"},{@"left_one",@"left_tile",@"left_pair"},
                                  {@"right_one",@"right_tile",@"right_pair"},
                                  {@"duo_one",@"duo_tile",@"duo_pair"}};
            for (unsigned k=0; k<3; ++k) {
                if (!pipes[shape][k]) {
                    auto fun=[library newFunctionWithName:names[shape][k]];
                    pipes[shape][k]=[dev newComputePipelineStateWithFunction:fun error:&error];
                    if (!pipes[shape][k]) throw runtime_error(error.localizedDescription.UTF8String);
                }
            }
            Buffer input[7];
            for (unsigned i=0;i<width;++i) {
                auto ptr=const_cast<uint8_t *>(slabs[i]);
                if (reinterpret_cast<uintptr_t>(ptr)%getpagesize())
                    throw runtime_error("unaligned digit source");
                input[i]=[dev newBufferWithBytesNoCopy:ptr length:(6u<<20)
                                               options:MTLResourceStorageModeShared deallocator:nil];
                if (!input[i] || input[i].contents!=ptr)
                    throw runtime_error("cannot share packed digits");
            }
            auto off=buffer(width*16*terms);
            memcpy(off.contents,offsets,off.length);
            auto result=buffer((1u<<20)*sizeof(*out));
            bool first=true;
            constexpr unsigned orders[][3]={{0,1,2},{0,2,1},{1,0,2},{2,1,0},{1,2,0},{2,0,1}};
            const char *methods[]={"position","tile","packed"};
            for (int trial=mode==3 ? -1:0;trial<(mode==3 ? 6:1);++trial) {
                for (unsigned j=0;j<(mode==3?3u:1u);++j) {
                    unsigned m=mode==3 ? orders[max(0,trial)][j]:mode;
                    unsigned h=shape==0 ? 16:(shape==1 ? 8:(shape==2 ? 2:4));
                    unsigned w=m ? 64:h;
                    unsigned span=shape==0 ? 16384:8192;
                    unsigned threads=w==2?128:256;
                    @autoreleasepool {
                        auto cmd=[queue commandBuffer];
                        auto enc=[cmd computeCommandEncoder];
                        auto pipe=pipes[shape][m];
                        if (pipe.maxTotalThreadsPerThreadgroup<threads)
                            throw runtime_error("insufficient digit workgroup size");
                        [enc setComputePipelineState:pipe];
                        for (unsigned i=0;i<7;++i) [enc setBuffer:input[i%width] offset:0 atIndex:i];
                        [enc setBuffer:off offset:0 atIndex:7];
                        [enc setBuffer:result offset:0 atIndex:8];
                        [enc setBytes:&terms length:sizeof(terms) atIndex:9];
                        [enc setBytes:&width length:sizeof(width) atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake(span/w,1,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
                        [enc endEncoding];
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        if (cmd.status!=MTLCommandBufferStatusCompleted)
                            throw runtime_error("failed to compute digit Fold");
                        if (first) {
                            memcpy(out,result.contents,result.length);
                            first=false;
                        } else if (memcmp(out,result.contents,result.length)) {
                            throw runtime_error("unequal digit responses");
                        }
                        fprintf(stderr,"digit-fold,%s,%u,%u,%d,%u,%u,%s,%.6f\n",dev.name.UTF8String,shape,terms,
                                trial,j,w,methods[m],1000*(cmd.GPUEndTime-cmd.GPUStartTime));
                    }
                }
            }
            return 0;
        } catch (const std::exception &error) {
            fprintf(stderr,"%s\n",error.what());
            return 1;
        }
    }
}
