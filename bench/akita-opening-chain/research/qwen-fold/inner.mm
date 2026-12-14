// The input pointers remain owned by the Rust signed source until the
// command buffer finishes. Scratch is reused in order on a single queue.
extern "C" int inner_images(const uint8_t *code, size_t len,
                            const uint8_t *const *slabs, unsigned n,
                            const uint64_t *public_matrix, const uint32_t *roots, uint32_t *residues) {
    @autoreleasepool {
        try {
            dev = MTLCreateSystemDefaultDevice();
            if (!dev || !dev.hasUnifiedMemory || !n || n > 270)
                throw runtime_error("unsupported inner image environment");
            auto queue = [dev newCommandQueue];
            NSString *shader = [[NSString alloc] initWithBytes:code length:len encoding:NSUTF8StringEncoding];
            NSError *error = nil;
            auto lib = [dev newLibraryWithSource:shader options:nil error:&error];
            if (!lib) throw runtime_error(error.localizedDescription.UTF8String);
            auto pipeline = [&](NSString *name) {
                NSError *err = nil;
                auto p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
                if (!p) throw runtime_error(err.localizedDescription.UTF8String);
                if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 128)
                    throw runtime_error("inner image thread geometry");
                return p;
            };
            auto prep = pipeline(@"inner_setup");
            auto fwd = pipeline(@"inner_digit");
            auto dot = pipeline(@"inner_dot");
            auto sum = pipeline(@"inner_sum");
            Buffer matrix = buffer(32u<<20);
            memcpy(matrix.contents,public_matrix,32u<<20);
            Buffer tw = buffer(8192), a = buffer(64u<<20), w = buffer(64u<<20);
            Buffer partial = buffer(4u<<20), finish = buffer(size_t(n)*32768);
            for (unsigned prime=0; prime<2; ++prime) {
                uint p = prime ? 1073668097u : 1073692673u;
                memcpy(tw.contents,roots+prime*2048,8192);
                for (unsigned start=0; start<n; start+=16) @autoreleasepool {
                    auto cmd=[queue commandBuffer];
                    auto send=[&](Pipeline s, Buffer src, Buffer arg, Buffer dest,
                                  uint offset, uint count) {
                        auto enc=[cmd computeCommandEncoder];
                        [enc setComputePipelineState:s];
                        [enc setBuffer:src offset:0 atIndex:0];
                        [enc setBuffer:arg offset:offset atIndex:1];
                        if (dest) [enc setBuffer:dest offset:0 atIndex:2];
                        [enc setBytes:&p length:4 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(count,1,1)
                            threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                        [enc endEncoding];
                    };
                    if (!start) send(prep,matrix,tw,a,0,8192);
                    for (unsigned i=start; i<min(start+16,n); ++i) {
                        auto ptr=const_cast<uint8_t *>(slabs[i]);
                        if (reinterpret_cast<uintptr_t>(ptr)%getpagesize())
                            throw runtime_error("unaligned inner slab");
                        auto digits=[dev newBufferWithBytesNoCopy:ptr length:(6u<<20)
                                    options:MTLResourceStorageModeShared deallocator:nil];
                        if (!digits || digits.contents!=ptr) throw runtime_error("cannot share inner source");
                        send(fwd,digits,tw,w,0,16384);
                        send(dot,w,a,partial,0,1024);
                        send(sum,partial,finish,nil,i*32768,32);
                    }
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    if (cmd.status!=MTLCommandBufferStatusCompleted)
                        throw runtime_error("unfinished inner transform");
                }
                memcpy(residues+size_t(prime)*n*8192,finish.contents,size_t(n)*32768);
            }
            return 0;
        } catch (const std::exception &error) {
            fprintf(stderr,"inner: %s\n",error.what());
            return -1;
        }
    }
}
