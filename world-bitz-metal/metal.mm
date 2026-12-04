#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <vector>

struct Args { uint32_t n = 0, a = 0, b = 0, c = 0; };

struct Request {
    uint32_t logRows, logColumns;
    const void *initial, *packed, *rows, *generator, *binding, *ood;
    size_t initialBytes, bindingBytes;
    void *trace, *basis, *target;
    size_t traceCapacity, *traceBytes;
    double *metrics;
};

struct Binding {
    id<MTLBuffer> buffer;
    NSUInteger offset;
    Binding(id<MTLBuffer> value, NSUInteger byteOffset = 0) : buffer(value), offset(byteOffset) {}
};

class Device {
public:
    id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue;
    NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
    NSMutableArray<id<MTLCommandBuffer>> *commands = [NSMutableArray array];
    id<MTLComputeCommandEncoder> encoder;
    size_t allocated = 0;
    std::chrono::steady_clock::time_point submitted;

    explicit Device(const char *shader) {
        if (!gpu) throw std::runtime_error("Metal GPU unavailable");
        queue = [gpu newCommandQueue];
        NSError *error = nil;
        NSString *path = [NSString stringWithUTF8String:shader];
        id<MTLLibrary> library = [gpu newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
        if (!library) throw std::runtime_error(error.localizedDescription.UTF8String);
        pipelines = [NSMutableDictionary dictionary];
        for (NSString *name in library.functionNames) {
            id<MTLFunction> function = [library newFunctionWithName:name];
            id<MTLComputePipelineState> pipeline =
                [gpu newComputePipelineStateWithFunction:function error:&error];
            if (!pipeline) throw std::runtime_error(error.localizedDescription.UTF8String);
            pipelines[name] = pipeline;
        }
    }

    id<MTLBuffer> make(size_t bytes, bool visible = false, const void *input = nullptr) {
        if (bytes > gpu.maxBufferLength)
            throw std::runtime_error("A dense buffer exceeds the Metal device's maximum buffer length");
        id<MTLBuffer> result = input
            ? [gpu newBufferWithBytes:input length:bytes options:MTLResourceStorageModeShared]
            : [gpu newBufferWithLength:bytes options:visible ? MTLResourceStorageModeShared
                                                             : MTLResourceStorageModePrivate];
        if (!result) throw std::runtime_error("Metal buffer allocation failed");
        allocated += bytes;
        return result;
    }

    void begin(NSString *name) {
        id<MTLCommandBuffer> command = [queue commandBuffer];
        if (!command) throw std::runtime_error("Metal command buffer allocation failed");
        command.label = name;
        [commands addObject:command];
        encoder = [command computeCommandEncoder];
        if (!encoder) throw std::runtime_error("Metal compute encoder unavailable");
    }

    void run(NSString *name, uint32_t n, Args args, std::initializer_list<Binding> buffers,
             uint32_t width = 128) {
        [encoder setComputePipelineState:pipelines[name]];
        [encoder setBytes:&args length:sizeof(args) atIndex:0];
        NSUInteger i = 1;
        for (const Binding &binding : buffers)
            [encoder setBuffer:binding.buffer offset:binding.offset atIndex:i++];
        [encoder dispatchThreadgroups:MTLSizeMake((n+width-1)/width, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    void end() {
        [encoder endEncoding];
        if (commands.count == 1) submitted = std::chrono::steady_clock::now();
        [commands.lastObject commit];
    }

    void wait(double *metrics) {
        [commands.lastObject waitUntilCompleted];
        metrics[8] = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - submitted).count();
        metrics[9] = double(allocated);
        for (NSUInteger i = 0; i < commands.count; ++i) {
            id<MTLCommandBuffer> command = commands[i];
            if (command.status != MTLCommandBufferStatusCompleted) {
                const char *reason = command.error.localizedDescription.UTF8String;
                throw std::runtime_error(reason ? reason : "Metal command did not complete");
            }
            metrics[i] = (command.GPUEndTime - command.GPUStartTime) * 1000.0;
        }
    }
};

static uint32_t groups(uint32_t n) { return (n + 127) / 128; }
constexpr size_t field = 16;

extern "C" int world_bitz_metal(const char *shader, const Request *input) {
    @autoreleasepool {
        try {
            const Request &q = *input;
            const uint32_t t = q.logRows, s = q.logColumns, m = t+s;
            // The diagnostic kernels use uint grid indices. Check index
            // sizes before allocating or narrowing any offset.
            if (t < 7 || s < 7 || m >= 32 ||
                q.initialBytes > UINT32_MAX || q.bindingBytes > UINT32_MAX ||
                q.traceCapacity < (1ULL << s)*field + 128ULL*(m*(t+1)+256))
                throw std::runtime_error("Input exceeds the Metal diagnostic indexing or trace capacity");
            const uint32_t rows = 1u << t, columns = 1u << s, n = 1u << m;
            const uint32_t words = n/128, ood = q.ood != nullptr;
            Device d(shader);
            auto state = d.make(8192);
            auto trace = d.make(q.traceCapacity, true);
            auto initial = d.make(q.initialBytes, true, q.initial);
            auto binding = d.make(q.bindingBytes, true, q.binding);
            auto witness = d.make(words*field, true, q.packed);
            auto gamma = d.make(rows*field, true, q.rows);
            auto generator = d.make(field, true, q.generator);
            auto columnFolds = d.make(columns*field);
            auto images = d.make(rows*field);
            auto tree = d.make((2ULL*n - columns)*field);
            const uint32_t largestSplit = ((m-2)+1)/2;
            auto eqLo = d.make((2ULL << largestSplit)*field);
            auto eqHi = d.make((2ULL << largestSplit)*field);
            auto partial = d.make(groups(n/2)*field*2);
            auto factors = d.make(size_t(rows+columns)*field);
            auto key = d.make(32);
            const uint32_t chunks = (rows+columns)/64;
            auto hashA = d.make(size_t(chunks)*32), hashB = d.make(size_t((chunks+1)/2)*32);
            auto values = d.make(n*field), weights = d.make(n*field);
            auto valuesNext = d.make(n/2*field), weightsNext = d.make(n/2*field);
            auto suffix = d.make(words*field);
            auto claims = d.make(128*field), batch = d.make(128*field), terms = d.make(128*field);
            auto oodData = ood ? d.make((m-6)*field, true, q.ood) : d.make(field);
            auto basis = d.make(words*field, true), target = d.make(field, true);
            auto status = d.make(2*sizeof(uint32_t), true);

            d.begin(@"opening transcript");
            d.run(@"initialize",1,{uint32_t(q.initialBytes)}, {state,initial},1);
            d.end();

            d.begin(@"generator powers");
            d.run(@"generator_powers",1,{}, {state,generator},1);
            d.end();

            d.begin(@"integer column sums");
            d.run(@"integer_columns",columns,{columns,rows},{witness,gamma,columnFolds});
            d.end();

            d.begin(@"column absorption and GKR challenges");
            d.run(@"column_challenge",1,{columns,s},{state,trace,columnFolds},1);
            d.end();

            d.begin(@"GKR products");
            std::vector<size_t> offsets(t);
            for (uint32_t depth = 1; depth < t; ++depth)
                offsets[depth] = offsets[depth-1] + (size_t(n) >> (depth-1))*field;
            d.run(@"row_images",rows,{rows},{state,gamma,images});
            d.run(@"leaves",n,{n,s,t},{witness,images,tree});
            for (uint32_t depth = 1; depth < t; ++depth)
                d.run(@"products",n>>depth,{n>>depth},
                      {{tree,offsets[depth-1]},{tree,offsets[depth]}});
            d.end();

            d.begin(@"GKR sumcheck");
            for (uint32_t layer = 0; layer < t; ++layer) {
                const uint32_t point = s+layer, split = (point-1)/2;
                const uint32_t lo = (2u<<split)-1, hi = (2u<<(point-1-split))-1;
                const uint32_t stride = 1u<<point;
                const Binding nodes(tree,offsets[t-layer-1]);
                d.run(@"equality_prefixes",std::max(lo,hi),{std::max(lo,hi),lo,hi,split},
                      {state,eqLo,eqHi});
                for (uint32_t axis = point; axis-- > 0;) {
                    uint32_t width = 1u<<axis;
                    d.run(@"cubic_partials",width,{width,stride,axis,split},
                          {state,nodes,eqLo,eqHi,partial});
                    d.run(@"cubic_challenge",1,{groups(width),axis},{state,trace,partial},1);
                    d.run(@"cubic_fold",width,{width,stride,axis},{state,nodes});
                }
                d.run(@"cubic_finish",1,{point,stride},{state,trace,nodes},1);
            }
            d.end();

            d.begin(@"post-GKR sumcheck");
            d.run(@"factors",rows+columns,{rows+columns,rows,t,s},{state,images,factors});
            d.run(@"digest_key",1,{}, {key},1);
            d.run(@"digest_chunks",chunks,{chunks},{key,factors,hashA});
            for (uint32_t count = chunks; count > 1;) {
                uint32_t next = (count+1)/2;
                d.run(@"digest_parents",next,{count},{key,hashA,hashB});
                id<MTLBuffer> old = hashA; hashA = hashB; hashB = old;
                count = next;
            }
            d.run(@"quadratic_begin",1,{uint32_t(q.bindingBytes),rows,columns},
                  {state,trace,binding,hashA},1);
            d.run(@"quadratic_expand",n,{n,t},{witness,factors,values,weights});
            for (uint32_t round = 0, width = n/2; width; ++round, width >>= 1) {
                d.run(@"quadratic_partials",width,{width},{values,weights,partial});
                d.run(@"quadratic_challenge",1,{groups(width),round},{state,trace,partial},1);
                d.run(@"quadratic_fold",width,{width,round},{state,values,weights,valuesNext,weightsNext});
                id<MTLBuffer> old = values; values = valuesNext; valuesNext = old;
                old = weights; weights = weightsNext; weightsNext = old;
            }
            d.run(@"quadratic_finish",1,{uint32_t(q.bindingBytes),m},
                  {state,trace,values,weights,binding},1);
            d.end();

            d.begin(@"ring switch");
            d.run(@"suffix_weights",words,{words,m-7},{state,suffix});
            d.run(@"ring_claims",128,{words},{witness,suffix,claims});
            d.run(@"ring_challenge",1,{0,ood},{state,trace,claims},1);
            d.run(@"ring_batch",128,{}, {state,claims,batch,terms});
            d.run(@"ring_basis",words,{words,ood,m-7},{state,suffix,batch,oodData,basis});
            d.run(@"ring_finish",1,{0,ood,m-7},{state,terms,oodData,target,status},1);
            d.end();

            d.wait(q.metrics);
            const auto result = static_cast<const uint32_t *>(status.contents);
            if (result[1] != 0) {
                fprintf(stderr, "Metal reduction check %u failed\n", result[1]);
                return 2;
            }
            if (result[0] > q.traceCapacity) throw std::runtime_error("Metal transcript exceeded its buffer");
            *q.traceBytes = result[0];
            memcpy(q.trace, trace.contents, result[0]);
            memcpy(q.basis, basis.contents, words*field);
            memcpy(q.target, target.contents, field);
            return 0;
        } catch (const std::exception &error) {
            fprintf(stderr, "%s\n", error.what());
            return 1;
        }
    }
}
