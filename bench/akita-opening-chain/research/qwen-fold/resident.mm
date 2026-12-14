// Synchronous bridge. The owner of every input matrix is the
// immutable signed-block source retained by the Rust prover.
#include "gpu.h"
#include <unistd.h>
#include <libproc.h>
#include <sys/resource.h>

extern "C" int atlas_footprint(uint64_t *now, uint64_t *peak) {
    struct rusage_info_v4 info = {};
    int err = proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&info);
    *now = info.ri_phys_footprint;
    *peak = info.ri_lifetime_max_phys_footprint;
    return err;
}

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
    static Pipeline pipes[8][3];
    @autoreleasepool {
        try {
            const bool small=shape==0 || shape>=6;
            const bool validWidth=shape==7 ? (width==188 || width==198 || width==246 || width==270) :
                (shape==6 ? (width==12 || width==48) : (width==6 || (shape<4 && width==7)));
            if (mode>3 || shape>7 || !validWidth || (small ? (terms!=41 && terms!=42) : terms!=31))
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
                                  {@"duo_one",@"duo_tile",@"duo_pair"},
                                  {@"narrow_one",@"narrow_tile",@"narrow_pair"},
                                  {@"wide_one",@"wide_tile",@"wide_pair"},
                                  {@"panel_one",@"panel_tile",@"panel_pair"},
                                  {@"long_one",@"long_tile",@"long_pair"}};
            for (unsigned k=0; k<3; ++k) {
                if (!pipes[shape][k]) {
                    auto fun=[library newFunctionWithName:names[shape][k]];
                    pipes[shape][k]=[dev newComputePipelineStateWithFunction:fun error:&error];
                    if (!pipes[shape][k]) throw runtime_error(error.localizedDescription.UTF8String);
                }
            }
            vector<Buffer> input(width);
            for (unsigned i=0;i<width;++i) {
                auto ptr=const_cast<uint8_t *>(slabs[i]);
                if (reinterpret_cast<uintptr_t>(ptr)%getpagesize())
                    throw runtime_error("unaligned digit source");
                input[i]=[dev newBufferWithBytesNoCopy:ptr length:(6u<<20)
                                               options:MTLResourceStorageModeShared deallocator:nil];
                if (!input[i] || input[i].contents!=ptr)
                    throw runtime_error("cannot share packed digits");
            }
            constexpr unsigned blockCounts[]={16,16,16,16,32,32,8,4};
            const unsigned blocks=blockCounts[shape];
            const unsigned batch=shape>=6 ? 6:width;
            auto off=buffer(width*blocks*terms);
            memcpy(off.contents,offsets,off.length);
            auto result=buffer(((1u<<24)/blocks)*sizeof(*out));
            bool first=true;
            constexpr unsigned orders[][3]={{0,1,2},{0,2,1},{1,0,2},{2,1,0},{1,2,0},{2,0,1}};
            const char *methods[]={"position","tile","packed"};
            for (int trial=mode==3 ? -1:0;trial<(mode==3 ? 6:1);++trial) {
                for (unsigned j=0;j<(mode==3?3u:1u);++j) {
                    unsigned m=mode==3 ? orders[max(0,trial)][j]:mode;
                    constexpr unsigned strides[]={16,8,2,4,2,8,16,16};
                    unsigned h=strides[shape];
                    unsigned w=m ? 64:h;
                    unsigned span=(1u<<24)/blocks/(small ? 64:128);
                    unsigned threads=w==2?128:256;
                    @autoreleasepool {
                        auto cmd=[queue commandBuffer];
                        auto pipe=pipes[shape][m];
                        if (pipe.maxTotalThreadsPerThreadgroup<threads)
                            throw runtime_error("insufficient digit workgroup size");
                        // Tracked, serial encoders. Each one reads at most seven
                        // input buffers. Only decoded i32 pairs cross batches.
                        for(unsigned start=0;start<width;start+=batch) {
                            auto enc=[cmd computeCommandEncoder];
                            [enc setComputePipelineState:pipe];
                            // The last chunk can contain fewer than six slabs.
                            const unsigned live=std::min(batch,width-start);
                            for (unsigned i=0;i<7;++i) [enc setBuffer:input[start+i%live] offset:0 atIndex:i];
                            [enc setBuffer:off offset:start*blocks*terms atIndex:7];
                            [enc setBuffer:result offset:0 atIndex:8];
                            [enc setBytes:&terms length:sizeof(terms) atIndex:9];
                            [enc setBytes:&live length:sizeof(live) atIndex:10];
                            [enc setBytes:&start length:sizeof(start) atIndex:11];
                            [enc dispatchThreadgroups:MTLSizeMake(span/w,1,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
                            [enc endEncoding];
                        }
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

// Online counterpart to the standalone D range experiment. All input
// buffers are valid only until the command returns to the Rust caller.
#include <mutex>
#include "range-coeff.h"
// Change arithmetic and table preparation locally. Neither selector
// changes the proof parameters or the point order.
static MTLCompileOptions *algebraOptions() {
    const char *v=getenv("AKITA_ALGEBRA");
    const string mode=v ? v : "stock";
    if (mode!="stock" && mode!="square" && mode!="chart" && mode!="both")
        throw runtime_error("expected stock/square/chart/both for AKITA_ALGEBRA");
    auto opts=[MTLCompileOptions new];
    auto defs=[NSMutableDictionary dictionary];
    if (mode=="square" || mode=="both") defs[@"ATLAS_SQUARE"]=@1;
    if (mode=="chart" || mode=="both") defs[@"ATLAS_CHART"]=@1;
    opts.preprocessorMacros=defs;
    return opts;
}

// The four Lagrange weights are determined by the zero entry and
// four unit vectors. None of the downstream tags enter this cache.
struct RationalCache {
    Buffer values;
    array<Ext,5> previous;
    Buffer get(id<MTLCommandBuffer> cmd,Pipeline kernel,Buffer lut,unsigned n,unsigned bytes) {
        array<Ext,5> key;
        auto e=static_cast<const Ext*>(lut.contents);
        key[0]=e[0];
        for(unsigned j=0;j<4;j++) key[j+1]=e[1u<<(3*j)];
        if (!values || memcmp(key.data(),previous.data(),sizeof(key))) {
            values=buffer(n*bytes);
            previous=key;
            launch(cmd,kernel,@[lut,values],n);
        }
        return values;
    }
};

extern "C" int digit_grid(const uint8_t *source, size_t len, const uint8_t *raw,
                          const uint64_t *values, size_t words, const uint64_t *eq,
                          const uint64_t *tau, uint64_t *out, unsigned j, unsigned depth,
                          unsigned grouped) {
    static mutex serial;
    lock_guard<mutex> hold(serial);
    static id<MTLCommandQueue> queue;
    static id<MTLLibrary> lib;
    static Pipeline read, sum, last, clear, count, starts, scatter, power, right, cross, combine, buildD, evalD;
    static RationalCache cacheD;
    @autoreleasepool {
        try {
            if (!dev || !dev.hasUnifiedMemory || (uintptr_t(raw) % getpagesize()) ||
                j < 2 || j >= 10 || depth < 2 || depth > 10 ||
                words != (j < depth ? size_t(4096) << (j - 2) : size_t(1) << (24 - j)) ||
                (grouped && (j != 2 || depth <= 2)))
                throw runtime_error("invalid online range inputs");
            if (!lib) {
                NSError *err = nil;
                auto text = [[NSString alloc] initWithBytes:source length:len encoding:NSUTF8StringEncoding];
                auto options=algebraOptions();
                auto library = [dev newLibraryWithSource:text options:options error:&err];
                if (!library)
                    throw runtime_error(err.localizedDescription.UTF8String);
                auto kernel = [&](NSString *name) {
                    NSError *error = nil;
                    auto k = [dev newComputePipelineStateWithFunction:[library newFunctionWithName:name]
                                                                error:&error];
                    if (!k || k.threadExecutionWidth != 32 || k.maxTotalThreadsPerThreadgroup < 128)
                        throw runtime_error("invalid digit range pipeline");
                    return k;
                };
                read = kernel(@"observe");
                buildD=kernel(@"init_d");
                evalD=kernel(@"chord_d");
                sum = kernel(@"reduce_sum");
                last = kernel(@"finish_sum");
                clear = kernel(@"clear_counts");
                count = kernel(@"count_words");
                starts = kernel(@"starts");
                scatter = kernel(@"scatter_words");
                power = kernel(@"powers");
                right = kernel(@"right_moments");
                cross = kernel(@"cross_moments");
                combine = kernel(@"combine");
                queue = [dev newCommandQueue];
                if (!queue) throw runtime_error("range queue");
                lib = library;
            }
            auto digits = [dev newBufferWithBytesNoCopy:const_cast<uint8_t *>(raw) length:(6u<<20)
                                                options:MTLResourceStorageModeShared deallocator:nil];
            if (!digits || digits.contents != raw)
                throw runtime_error("unshared range digits");
            auto data = buffer(words*16), weights = buffer((16384+256)*16), params = buffer(24*16);
            memcpy(data.contents, values, data.length);
            memcpy(weights.contents, eq, weights.length);
            memcpy(params.contents, tau, params.length);
            auto result = buffer(8*9*16);
            auto cmd = [queue commandBuffer];
            if(j!=2) cacheD.values=nil;
            if (grouped==2) {
                auto lut=cacheD.get(cmd,buildD,data,1230514,16);
                uint n=1u<<21;
                auto a=buffer(9*(n/32)*16), b=buffer(9*(n/1024)*16);
                launch(cmd,evalD,@[digits,lut,weights,a],n);
                for(n/=32;n>32;n/=32){
                    launch(cmd,sum,@[a,b],9*n,{2,depth,0,n});
                    swap(a,b);
                }
                launch(cmd,last,@[a,result],9*32,{2,depth,0,n});
            } else if (grouped) {
                auto freq = buffer(8192*4), off = buffer(8193*4), keys = buffer(8<<20);
                auto table = buffer(4096*9*16), mom = buffer(8192*9*16), coeff = buffer(9*25*8);
                auto partial = buffer(25*256*16), second = buffer(25*8*16);
                for (uint t=0;t<9;t++)
                    for (uint r=0;r<=4;r++)
                        for (uint i=0;i<=2*r;i++)
                            ((uint64_t *)coeff.contents)[25*t+r*r+i] =
                                coefficient(r,i,t ? int(t+1) : int(!(tau[4] | tau[5])));
                launch(cmd, clear, @[freq], 8192);
                launch(cmd, count, @[digits, freq], 1<<21);
                launch(cmd, starts, @[freq, off], 1);
                launch(cmd, scatter, @[digits, freq, keys], 1<<21);
                launch(cmd, power, @[data, table], 4096);
                launch(cmd, right, @[off, keys, table, weights, mom], 8192*128);
                launch(cmd, cross, @[table, mom, partial], 25*8192);
                launch(cmd, sum, @[partial, second], 25*256, {2,3,0,256});
                launch(cmd, last, @[second, partial], 25*32, {2,3,0,8});
                launch(cmd, combine, @[partial, coeff, result], 9*32);
            } else {
                uint n=1u << (23-j);
                auto a=buffer(8*(n/32)*16), b=buffer(8*(n/1024)*16);
                // readCell selects the small lookup table or the already
                // folded array without materializing the other one.
                launch(cmd, read, @[digits,data,data,weights,a,params], n, {j,depth,2,n});
                for (n/=32;n>32;n/=32) {
                    launch(cmd, sum, @[a,b], n*8, {j,depth,2,n});
                    swap(a,b);
                }
                launch(cmd, last, @[a,result], 32*8, {j,depth,2,n});
            }
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted)
                throw runtime_error("digit grid command");
            memcpy(out, (Ext *)result.contents + (j-2)*9, (grouped==2?9:8)*16);
            fprintf(stderr,"grid,%s,%u,%u,%u,%.6f\n",dev.name.UTF8String,j+1,depth,grouped,
                    (cmd.GPUEndTime-cmd.GPUStartTime)*1000);
            return 0;
        } catch (const exception &e) {
            fprintf(stderr,"digit grid: %s\n",e.what());
            return -1;
        }
    }
}


// H uses the three existing slabs. For j >= depth only the shifted,
// already folded suffix crosses the bridge. The output is sample-major.
extern "C" int gate_grid(const uint8_t *source, size_t len, const uint8_t *const *raw,
                         const uint64_t *values, size_t words, const uint64_t *coeff,
                         const uint64_t *tags, const uint64_t *weights, const uint64_t *columns,
                         uint64_t *out, unsigned j, unsigned depth, unsigned rows, unsigned small) {
    static mutex serial;
    lock_guard<mutex> hold(serial);
    static id<MTLCommandQueue> queue;
    static Pipeline read, sum, last, buildCharts, buildH, evalH;
    static RationalCache cacheH;
    static Buffer sharedCharts;
    static array<Ext,67> cached;
    @autoreleasepool {
        try {
            if (!dev || !dev.hasUnifiedMemory || j >= 10 || depth < 2 || depth > 10 ||
                !rows || rows > 27 || small>2 || (small==1 && j) || (small==2 && (j!=2 || depth<=2)))
                throw runtime_error("invalid online gate inputs");
            size_t count = j >= depth ? size_t(9*21) << (18-j) :
                           j >= 2 ? size_t(4096) << (j-2) : j ? 64 : 1;
            if (words != count)
                throw runtime_error("gate lookup length");
            if (!queue) {
                NSError *err = nil;
                auto text = [[NSString alloc] initWithBytes:source length:len encoding:NSUTF8StringEncoding];
                auto options=algebraOptions();
                auto library = [dev newLibraryWithSource:text options:options error:&err];
                if (!library)
                    throw runtime_error(err.localizedDescription.UTF8String);
                auto kernel = [&](NSString *name) {
                    NSError *error = nil;
                    auto k = [dev newComputePipelineStateWithFunction:[library newFunctionWithName:name]
                                                                error:&error];
                    if (!k || k.threadExecutionWidth != 32 || k.maxTotalThreadsPerThreadgroup < 128)
                        throw runtime_error("invalid gate pipeline");
                    return k;
                };
                read = kernel(@"gate_message");
                buildH=kernel(@"init_h");
                evalH=kernel(@"chord_h");
                if (options.preprocessorMacros[@"ATLAS_CHART"])
                    buildCharts=kernel(@"prepare_charts");
                sum = kernel(@"reduce_sum");
                last = kernel(@"finish_sum");
                queue = [dev newCommandQueue];
                if (!queue) throw runtime_error("gate queue");
            }
            auto slab = [&](int i) {
                auto b = [dev newBufferWithBytesNoCopy:const_cast<uint8_t *>(raw[i]) length:(6u<<20)
                                               options:MTLResourceStorageModeShared deallocator:nil];
                if (!b || b.contents != raw[i])
                    throw runtime_error("unshared gate digits");
                return b;
            };
            auto copy = [&](const uint64_t *v, size_t elements) {
                auto b = buffer(elements*sizeof(Ext));
                memcpy(b.contents,v,b.length);
                return b;
            };
            uint n=1u << (17-j), width=1024>>j, groups=9*(small ? 10 : 9);
            auto a=buffer(groups*(n/32)*16), b=buffer(groups*max(n/1024,1u)*16);
            auto result=buffer(groups*16);
            auto cmd=[queue commandBuffer];
            auto lookup=copy(values,words), cols=copy(columns,width*2+3);
            // Reuse only on an exact match of all 64 pair values and
            // the three inverses. No per-layer or per-panel coefficients
            // enter the chart table. Clear it before the third round.
            if (j!=1) sharedCharts=nil;
            if (buildCharts && j==1) {
                array<Ext,67> key;
                memcpy(key.data(),values,64*sizeof(Ext));
                memcpy(key.data()+64,columns+4*width,3*sizeof(Ext));
                if (!sharedCharts || memcmp(key.data(),cached.data(),sizeof(key))) {
                    sharedCharts=buffer(9*54352*sizeof(Ext));
                    cached=key;
                    launch(cmd,buildCharts,@[lookup,cols,sharedCharts],90000);
                }
            }
            if(j!=2) cacheH.values=nil;
            Buffer cache=small==2 ? cacheH.get(cmd,buildH,lookup,2250783,32) : (sharedCharts ? sharedCharts : lookup);
            launch(cmd,small==2?evalH:read,@[slab(0),slab(1),slab(2),lookup,copy(coeff,9*256*8),
                   copy(tags,9*23),copy(weights,84*width),cols,a,cache],
                   n*groups,{j,depth,rows+256*small,n});
            for (n/=32;n>32;n/=32) {
                launch(cmd,sum,@[a,b],n*groups,{2,depth,0,n});
                swap(a,b);
            }
            launch(cmd,last,@[a,result],32*groups,{2,depth,0,n});
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted)
                throw runtime_error("gate grid command");
            memcpy(out,result.contents,result.length);
            fprintf(stderr,"gategrid,%s,%u,%u,%u,%.6f\n",dev.name.UTF8String,j+1,depth,small,
                    (cmd.GPUEndTime-cmd.GPUStartTime)*1000);
            return 0;
        } catch (const exception &e) {
            fprintf(stderr,"gate grid: %s\n",e.what());
            return -1;
        }
    }
}

extern "C" int integer_attention(const uint8_t *src, size_t len, const int32_t *q,
                                 const int32_t *k, const int32_t *v, const int32_t *exp,
                                 const int32_t *small, const int32_t *vmax, int32_t *out,
                                 uint32_t rows, uint32_t wide, uint32_t height,
                                 uint32_t *gaps, uint32_t *slacks, uint32_t *winners) {
    static mutex serial;
    lock_guard<mutex> hold(serial);
    static id<MTLCommandQueue> queue;
    static Pipeline att;
    @autoreleasepool {
        try {
            if (!rows || rows>1024) throw runtime_error("integer attention length");
            if (height && (height < rows || height > 1024 || (height & 1) || !gaps || !slacks || !winners))
                throw runtime_error("invalid packed witness");
            if (!queue) {
                if (!dev) dev=MTLCreateSystemDefaultDevice();
                if (!dev || !dev.hasUnifiedMemory) throw runtime_error("unified Metal device required");
                auto text = [[NSString alloc] initWithBytes:src length:len encoding:NSUTF8StringEncoding];
                NSError *err=nil;
                auto lib = [dev newLibraryWithSource:text options:nil error:&err];
                if (!lib) throw runtime_error(err.localizedDescription.UTF8String);
                att = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"integer_prefix"]
                                                        error:&err];
                if (!att) throw runtime_error(err.localizedDescription.UTF8String);
                if (att.threadExecutionWidth!=32 || att.maxTotalThreadsPerThreadgroup<128)
                    throw runtime_error("attention pipeline width");
                queue=[dev newCommandQueue];
                if (!queue) throw runtime_error("attention queue");
            }
            auto copy = [](const int32_t *data, uint count) {
                auto b=buffer(count*sizeof(int32_t));
                memcpy(b.contents,data,b.length);
                return b;
            };
            auto result=buffer(rows*2048*sizeof(int32_t));
            auto gap=buffer(height ? 8*height*height*sizeof(uint32_t) : 4);
            auto slack=buffer(height ? rows*2048*sizeof(uint32_t) : 4);
            auto winner=buffer(height ? rows*16*sizeof(uint32_t) : 4);
            // Even in partial final blocks every absent mirrored row has zero gaps.
            if (height>rows) memset(gap.contents,0,gap.length);
            auto cmd=[queue commandBuffer];
            if (!cmd) throw runtime_error("attention command");
            launch(cmd,att,@[copy(q,rows*2048),copy(k,rows*1024),copy(v,rows*1024),copy(exp,4096),
                   copy(small,rows*16),copy(vmax,8),result,gap,slack,winner],rows*2048,{wide,rows,height,0});
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status!=MTLCommandBufferStatusCompleted)
                throw runtime_error("integer attention dispatch failed");
            memcpy(out,result.contents,result.length);
            if (height) {
                memcpy(gaps,gap.contents,gap.length);
                memcpy(slacks,slack.contents,slack.length);
                memcpy(winners,winner.contents,winner.length);
            }
            return 0;
        } catch(const exception &error) {
            fprintf(stderr,"integer attention: %s\n",error.what());
            return -1;
        }
    }
}

#include "trace.mm"
#include "inner.mm"
