// Synchronous bridge. The owner of every input matrix is the
// immutable signed-block source retained by the Rust prover.
#include "gpu.h"
#include <unistd.h>
extern "C" int project_shards(const uint8_t *code, size_t len, const int16_t *const *matrices,
                              const uint16_t *skip, const uint64_t *row, uint64_t *out) {
    static id<MTLCommandQueue> queue;
    static Pipeline prep, project;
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
            [enc setComputePipelineState:project];
            [enc setBuffer:coeff offset:0 atIndex:1];
            unsigned active = 0;
            for (int l = 0; l < 38; ++l) {
                int t = l < 28 ? 15 : l == 37 ? 5 : 16;
                auto ptr = const_cast<int16_t *>(matrices[l]);
                if (reinterpret_cast<uintptr_t>(ptr) % getpagesize() || skip[l] >> t)
                    throw runtime_error("invalid alignment or selected tile");
                auto matrix = [dev newBufferWithBytesNoCopy:ptr
                                                     length:size_t(t) * N * N * 2
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
                if (!matrix || matrix.contents != ptr)
                    throw runtime_error("cannot share matrix");
                [enc setBuffer:matrix offset:0 atIndex:0];
                [enc setBuffer:dest offset:l * group atIndex:2];
                [enc setBytes:skip + l length:sizeof(uint16_t) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(t * N * 8, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                active += t - __builtin_popcount(skip[l]);
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted)
                throw runtime_error("incomplete GPU projection");
            memcpy(out, dest.contents, dest.length);
            fprintf(stderr, "shared Metal row projection %s active %u cached %u identical buffers 38\n",
                    dev.name.UTF8String, active, tiles - active);
            return 0;
        } catch (const std::exception &error) {
            fprintf(stderr, "%s\n", error.what());
            return 1;
        }
    }
}
