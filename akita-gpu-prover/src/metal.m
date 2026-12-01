#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct { const void *ptr; size_t len; } Bytes;

@interface AkitaMetal : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, copy) NSArray<id<MTLComputePipelineState>> *pipes;
@end
@implementation AkitaMetal
@end

static bool fail(char *error, size_t capacity, NSString *message) {
    snprintf(error, capacity, "%s", message.UTF8String ?: "Metal operation failed");
    return false;
}

void *akita_metal_new(Bytes source, char *error, size_t capacity) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSError *detail = nil;
        NSString *code = [[NSString alloc] initWithBytes:source.ptr length:source.len
                                                encoding:NSUTF8StringEncoding];
        id<MTLLibrary> library = [device newLibraryWithSource:code options:nil error:&detail];
        NSMutableArray *pipes = [NSMutableArray array];
        for (NSString *name in @[@"coefficients", @"challenge", @"terminal",
                                  @"compression_digits", @"compression_parts", @"compression_finish",
                                  @"inner_image", @"outer_digits", @"outer_key", @"outer_forward",
                                  @"outer_parts", @"outer_inverse", @"outer_image",
                                  @"selector_coefficients", @"selector_fold",
                                  @"opening_partials", @"opening_evaluations", @"fold_response", @"fold_consistency",
                                  @"fold_total", @"fold_a_parts", @"fold_a_finish", @"matrix_quotient", @"witness_span", @"successor_digits",
                                  @"range_coefficients", @"range_total", @"range_terminal", @"range_challenge", @"range_first", @"range_pairs", @"range_second"]) {
            id<MTLFunction> function = [library newFunctionWithName:name];
            id<MTLComputePipelineState> pipeline = function
                ? [device newComputePipelineStateWithFunction:function error:&detail] : nil;
            if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < (pipes.count >= 8 && pipes.count <= 12 ? 128 : 64)) {
                fail(error, capacity, detail.localizedDescription ?: @"Unsupported Metal pipeline");
                return NULL;
            }
            [pipes addObject:pipeline];
        }
        AkitaMetal *metal = [AkitaMetal new];
        metal.device = device;
        metal.queue = [device newCommandQueue];
        metal.pipes = pipes;
        if (!metal.queue) {
            fail(error, capacity, @"Could not create Metal queue");
            return NULL;
        }
        return (__bridge_retained void *)metal;
    }
}

static id<MTLBuffer> allocate(AkitaMetal *metal, size_t bytes, bool shared) {
    bytes = MAX(bytes, 16);
    if (bytes > metal.device.maxBufferLength) return nil;
    return [metal.device newBufferWithLength:bytes
        options:shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate];
}

static id<MTLBuffer> upload(AkitaMetal *metal, Bytes data) {
    id<MTLBuffer> result = allocate(metal, data.len, true);
    if (result && data.len) memcpy(result.contents, data.ptr, data.len);
    return result;
}

void *akita_metal_columns(void *handle, Bytes data) {
    @autoreleasepool {
        id<MTLBuffer> result = upload((__bridge AkitaMetal *)handle, data);
        return (__bridge_retained void *)result;
    }
}

void *akita_metal_setup(void *handle, size_t bytes, void **contents) {
    @autoreleasepool {
        id<MTLBuffer> result = allocate((__bridge AkitaMetal *)handle, bytes, true);
        *contents = result.contents;
        return (__bridge_retained void *)result;
    }
}

void akita_metal_release(void *handle) {
    @autoreleasepool { __unused id object = (__bridge_transfer id)handle; }
}

static void bind(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline,
                 NSArray<id<MTLBuffer>> *buffers, const void *config, size_t bytes) {
    [encoder setComputePipelineState:pipeline];
    NSUInteger slot = 0;
    for (id<MTLBuffer> buffer in buffers) [encoder setBuffer:buffer offset:0 atIndex:slot++];
    [encoder setBytes:config length:bytes atIndex:slot];
}

static void encode(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline,
                   NSArray<id<MTLBuffer>> *buffers, const void *config, size_t bytes, size_t threads) {
    bind(encoder, pipeline, buffers, config, bytes);
    [encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

static void transform(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline,
                      NSArray<id<MTLBuffer>> *buffers, const void *config, size_t bytes,
                      size_t groups, uint32_t dim) {
    bind(encoder, pipeline, buffers, config, bytes);
    [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
}

bool akita_metal_reduce(void *handle, void *columns, const Bytes *input,
                        const uint32_t *shape, void *messages, void *terminal,
                        char *error, size_t capacity) {
    @autoreleasepool {
        AkitaMetal *metal = (__bridge AkitaMetal *)handle;
        uint32_t variables = shape[0], width = shape[1];
        size_t rows = (size_t)1 << variables;
        uint32_t selectors = shape[4], phase = selectors ? MIN(4, variables-4) : 0;
        size_t dense_rows = rows >> phase;
        id<MTLBuffer> end = upload(metal, input[0]), points = upload(metal, input[1]);
        id<MTLBuffer> factor = upload(metal, input[2]), weights = upload(metal, input[3]);
        id<MTLBuffer> state = upload(metal, input[4]);
        id<MTLBuffer> dense = allocate(metal, selectors ? 16*width*dense_rows : 0, false);
        id<MTLBuffer> first = allocate(metal, dense_rows >= 4 ? 16*width*(dense_rows/2) : 0, false);
        id<MTLBuffer> second = allocate(metal, dense_rows >= 8 ? 16*width*(dense_rows/4) : 0, false);
        size_t max_pairs = MAX(variables ? dense_rows/2 : 0, phase ? rows/32 : 0);
        id<MTLBuffer> partial = allocate(metal, 48*width*((max_pairs+63)/64), false);
        id<MTLBuffer> coin = allocate(metal, 16*variables, false), status = allocate(metal, 4, true);
        id<MTLBuffer> records = allocate(metal, 64*variables, true);
        id<MTLBuffer> out = allocate(metal, 16*width, true);
        if (!end || !points || !factor || !weights || !state || !dense || !first || !second
            || !partial || !coin || !status || !records || !out) {
            return fail(error, capacity, @"Could not allocate Metal reduction buffers");
        }
        *(uint32_t *)status.contents = 0;
        id<MTLCommandBuffer> command = [metal.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) return fail(error, capacity, @"Could not encode Metal reduction");
        id<MTLBuffer> current = (__bridge id<MTLBuffer>)columns;
        for (uint32_t i = 0; i < variables; ++i) {
            uint32_t half = (uint32_t)(rows >> (i+1));
            uint32_t work = i < phase ? half/16 : half;
            uint32_t tiles = (work+63)/64;
            uint32_t config[] = {i, half, tiles, width, variables, shape[2], shape[3],
                                 (uint32_t)(input[3].len/16), phase, selectors};
            id<MTLBuffer> next = ((i-phase)&1) ? first : second;
            if (selectors && i == phase) {
                encode(encoder, metal.pipes[14], @[current, coin, dense], config, sizeof(config),
                       64*((2*(size_t)half*width+63)/64));
                current = dense;
            }
            encode(encoder, metal.pipes[i < phase ? 13 : 0],
                   @[current, next, end, points, factor, weights, coin, partial],
                   config, sizeof(config), (size_t)64*width*tiles);
            encode(encoder, metal.pipes[1], @[partial, points, weights, coin, state, records, status],
                   config, sizeof(config), 64);
            if (i > phase) current = next;
        }
        encode(encoder, metal.pipes[2], @[current, coin, out], shape, 2*sizeof(*shape), width);
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted)
            return fail(error, capacity, command.error.localizedDescription);
        if (*(uint32_t *)status.contents != 0)
            return fail(error, capacity, @"Sumcheck nonce window exhausted");
        if (variables) memcpy(messages, records.contents, 64*variables);
        memcpy(terminal, out.contents, 16*width);
        return true;
    }
}

typedef struct {
    uint32_t columns, indices, blocks, da, positions, ra, db, rb, slices, bits, depth, width, block_width;
    uint32_t decomposition[14], cyclic, chunks;
} RootShape;

void *akita_metal_prepare(void *handle, void *prefix, const Bytes *input, const RootShape *shape, bool quotient,
                          char *error, size_t capacity) {
    @autoreleasepool {
        AkitaMetal *metal = (__bridge AkitaMetal *)handle;
        id<MTLBuffer> table = upload(metal, *input);
        size_t rings = (size_t)shape->width * shape->rb;
        id<MTLBuffer> transformed = allocate(metal, 32 * rings * shape->db, false);
        id<MTLBuffer> cyclic = quotient ? allocate(metal, 32 * rings * shape->db, false) : nil;
        id<MTLCommandBuffer> command = [metal.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!table || !transformed || (quotient && !cyclic) || !encoder) {
            [encoder endEncoding];
            fail(error, capacity, @"Could not prepare Akita matrix on Metal");
            return NULL;
        }
        uint32_t config[] = {shape->db, 0};
        transform(encoder, metal.pipes[8], @[(__bridge id<MTLBuffer>)prefix, transformed, table],
                  config, sizeof(config), 2*rings, shape->db);
        if (quotient) {
            config[1] = 1;
            transform(encoder, metal.pipes[8], @[(__bridge id<MTLBuffer>)prefix, cyclic, table],
                      config, sizeof(config), 2*rings, shape->db);
        }
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            fail(error, capacity, command.error.localizedDescription);
            return NULL;
        }
        return (__bridge_retained void *)(quotient ? @[transformed, table, cyclic] : @[transformed, table]);
    }
}

static id<MTLBuffer> encode_products(AkitaMetal *metal, id<MTLComputeCommandEncoder> encoder,
                                  id<MTLBuffer> digits, NSArray *prepared, const RootShape *s,
                                  NSMutableArray *state) {
    size_t digit_rings = (size_t)s->width*s->slices;
    size_t tiles = (s->width+31)/32;
    uint32_t count = s->rb*s->slices*s->db;
    id<MTLBuffer> forward = allocate(metal, 8*digit_rings*s->db, false);
    id<MTLBuffer> parts = allocate(metal, 32*count*tiles, false);
    id<MTLBuffer> inverse = allocate(metal, 32*count, false);
    id<MTLBuffer> image = allocate(metal, 16*count, false);
    id<MTLBuffer> cyclic = state ? allocate(metal, 16*count, false) : nil;
    id<MTLBuffer> quotient = state ? allocate(metal, 16*count, false) : nil;
    if (!forward || !parts || !inverse || !image || (state && (!cyclic || !quotient))) return nil;
    RootShape mode = *s;
    for (uint32_t run = 0; run < (state ? 2 : 1); ++run) {
        mode.cyclic = run;
        uint32_t config[] = {s->db, run};
        transform(encoder, metal.pipes[9], @[digits, forward, prepared[1]], config, sizeof(config),
                  2*digit_rings, s->db);
        encode(encoder, metal.pipes[10], @[prepared[2*run], forward, parts, prepared[1]], s, sizeof(*s),
               2*count*tiles);
        transform(encoder, metal.pipes[11], @[parts, inverse, prepared[1]], &mode, sizeof(mode),
                  2*s->rb*s->slices, s->db);
        encode(encoder, metal.pipes[12], @[inverse, run ? cyclic : image], &s->db, sizeof(s->db), count);
    }
    if (state) {
        encode(encoder, metal.pipes[22], @[cyclic, image, quotient], &count, sizeof(count), count);
        [state addObjectsFromArray:@[image, quotient]];
    }
    return image;
}

static id<MTLBuffer> encode_matrix(AkitaMetal *metal, id<MTLComputeCommandEncoder> encoder,
                                  id<MTLBuffer> input, NSArray *prepared, const RootShape *s,
                                  NSMutableArray *state) {
    size_t coeffs = (size_t)s->width*s->slices*s->db;
    id<MTLBuffer> digits = allocate(metal, coeffs, false);
    if (!digits) return nil;
    encode(encoder, metal.pipes[7], @[input, digits], s, sizeof(*s), coeffs/s->depth);
    return encode_products(metal, encoder, digits, prepared, s, state);
}

static id<MTLBuffer> encode_compression(AkitaMetal *metal, id<MTLComputeCommandEncoder> encoder,
                                       id<MTLBuffer> current, id<MTLBuffer> key, uint32_t count,
                                       NSMutableArray *state) {
    for (uint32_t dim = 32; dim >= 16; dim /= 2) {
        uint32_t config[] = {count, dim};
        size_t threads = ((128 * count / dim + 15) / 16) * dim;
        id<MTLBuffer> digits = allocate(metal, 16 * (size_t)count, false);
        id<MTLBuffer> parts = allocate(metal, 32 * threads, false);
        id<MTLBuffer> image = allocate(metal, 16 * dim, dim == 16);
        id<MTLBuffer> quotient = allocate(metal, 16 * dim, false);
        if (!digits || !parts || !image || !quotient) return nil;
        encode(encoder, metal.pipes[3], @[current, digits], config, sizeof(config), count);
        encode(encoder, metal.pipes[4], @[digits, key, parts], config, sizeof(config), threads);
        encode(encoder, metal.pipes[5], @[parts, image, quotient], config, sizeof(config), dim);
        [state addObjectsFromArray:@[digits, image, quotient]];
        current = image;
        count = dim;
    }
    return current;
}

void *akita_metal_compress(void *handle, void *source, void *prefix,
                           uint32_t count, void *prepared, const RootShape *shape,
                           void *inner_key, const RootShape *inner_shape, const uint32_t *encoding,
                           void *root, char *error, size_t capacity) {
    @autoreleasepool {
        AkitaMetal *metal = (__bridge AkitaMetal *)handle;
        id<MTLBuffer> current = inner_shape ? ((__bridge NSArray *)source)[0] : (__bridge id<MTLBuffer>)source;
        id<MTLBuffer> status = inner_shape ? allocate(metal, 4, true) : nil;
        id<MTLBuffer> key = (__bridge id<MTLBuffer>)prefix;
        NSMutableArray *state = [NSMutableArray arrayWithObject:current];
        id<MTLCommandBuffer> command = [metal.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) {
            fail(error, capacity, @"Could not encode Akita compression");
            return NULL;
        }
        if (shape) {
            id<MTLBuffer> inner = nil;
            if (inner_shape) {
                size_t span = (size_t)shape->blocks*shape->positions*shape->da;
                id<MTLBuffer> digits = allocate(metal, span*encoding[2], false);
                if (digits && status) {
                    *(uint32_t *)status.contents = 0;
                    uint32_t config[] = {encoding[0], encoding[1], encoding[2], shape->da};
                    encode(encoder, metal.pipes[24], @[current, digits, status],
                           config, sizeof(config), span);
                    inner = encode_products(metal, encoder, digits, (__bridge NSArray *)inner_key,
                                            inner_shape, nil);
                }
            } else {
                size_t len = (size_t)shape->columns*shape->blocks*shape->ra*shape->da;
                inner = allocate(metal, 16*len, false);
                if (inner) encode(encoder, metal.pipes[6], @[current, key, inner], shape, sizeof(*shape), len);
            }
            if (inner) {
                [state addObject:inner];
                current = encode_matrix(metal, encoder, inner, (__bridge NSArray *)prepared, shape, state);
            } else current = nil;
            if (!current) {
                [encoder endEncoding];
                fail(error, capacity, @"Could not allocate Akita A and B images");
                return NULL;
            }
        }
        current = encode_compression(metal, encoder, current, key, count, state);
        if (!current) {
            [encoder endEncoding];
            fail(error, capacity, @"Could not allocate Akita compression buffers");
            return NULL;
        }
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            fail(error, capacity, command.error.localizedDescription);
            return NULL;
        }
        if (status && *(uint32_t *)status.contents) {
            fail(error, capacity, @"Successor digits exceed the selected A decomposition");
            return NULL;
        }
        memcpy(root, current.contents, 256);
        return (__bridge_retained void *)state;
    }
}

void *akita_metal_opening(void *handle, void *source, Bytes weights, const uint32_t *shape,
                         void *evaluations, void *prefix, void *prepared, const RootShape *matrix,
                         void *payload, char *error, size_t capacity) {
    @autoreleasepool {
        AkitaMetal *metal = (__bridge AkitaMetal *)handle;
        uint32_t columns = shape[0];
        size_t count = (size_t)columns*shape[2]*shape[5];
        id<MTLBuffer> table = upload(metal, weights);
        id<MTLBuffer> partials = allocate(metal, 16*count, false);
        id<MTLBuffer> out = allocate(metal, 16*(size_t)columns, true);
        id<MTLCommandBuffer> command = [metal.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!table || !partials || !out || !encoder) {
            [encoder endEncoding];
            fail(error, capacity, @"Could not allocate Akita opening buffers");
            return NULL;
        }
        encode(encoder, metal.pipes[15], @[(__bridge id<MTLBuffer>)source, table, partials], shape,
               6*sizeof(*shape), count);
        transform(encoder, metal.pipes[16], @[table, partials, out], shape,
                  6*sizeof(*shape), columns, 64);
        NSMutableArray *state = [NSMutableArray arrayWithArray:@[partials, table]];
        id<MTLBuffer> image = encode_matrix(metal, encoder, partials, (__bridge NSArray *)prepared, matrix, state);
        id<MTLBuffer> compressed = image ?
            encode_compression(metal, encoder, image, (__bridge id<MTLBuffer>)prefix,
                               matrix->db*matrix->rb, state) : nil;
        if (!compressed) {
            [encoder endEncoding];
            fail(error, capacity, @"Could not allocate Akita D/H buffers");
            return NULL;
        }
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            fail(error, capacity, command.error.localizedDescription);
            return NULL;
        }
        memcpy(evaluations, out.contents, 16*(size_t)columns);
        memcpy(payload, compressed.contents, 256);
        return (__bridge_retained void *)state;
    }
}

void *akita_metal_fold(void *handle, void *source, void *opening, void *commitment,
                      void *prefix, const Bytes *input, const uint32_t *shape,
                      bool *rejected, char *error, size_t capacity) {
    @autoreleasepool {
        AkitaMetal *metal = (__bridge AkitaMetal *)handle;
        NSArray *state = (__bridge NSArray *)opening;
        NSArray *committed = (__bridge NSArray *)commitment;
        size_t extent = (size_t)shape[3]*shape[4], count = extent*shape[6];
        size_t pairs = (size_t)shape[0]*shape[2], a_count = (size_t)shape[3]*shape[10];
        size_t tiles = MAX((extent+255)/256, (pairs+31)/32);
        id<MTLBuffer> end = upload(metal, input[0]), terms = upload(metal, input[1]);
        id<MTLBuffer> response = allocate(metal, 4*count, false);
        id<MTLBuffer> digits = allocate(metal, count*shape[8], false);
        id<MTLBuffer> total = allocate(metal, 4*extent, false);
        id<MTLBuffer> parts = allocate(metal, 32*tiles*a_count, false);
        id<MTLBuffer> quotients = allocate(metal, 16*(shape[5]+a_count), false);
        id<MTLBuffer> status = allocate(metal, 4, true);
        id<MTLCommandBuffer> command = [metal.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!end || !terms || !response || !digits || !total || !parts || !quotients || !status || !encoder) {
            [encoder endEncoding];
            fail(error, capacity, @"Could not allocate Akita fold buffers");
            return NULL;
        }
        *(uint32_t *)status.contents = 0;
        encode(encoder, metal.pipes[17], @[(__bridge id<MTLBuffer>)source, end, terms, response, digits, status],
               shape, 11*sizeof(*shape), count);
        encode(encoder, metal.pipes[19], @[response, total], shape, 11*sizeof(*shape), extent);
        encode(encoder, metal.pipes[18], @[state[0], state[1], end, terms, total, quotients, status],
               shape, 11*sizeof(*shape), shape[5]);
        encode(encoder, metal.pipes[20], @[(__bridge id<MTLBuffer>)prefix, committed[1], end, terms, total, parts],
               shape, 11*sizeof(*shape), tiles*a_count);
        encode(encoder, metal.pipes[21], @[parts, quotients, status], shape, 11*sizeof(*shape), a_count);
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            fail(error, capacity, command.error.localizedDescription);
            return NULL;
        }
        uint32_t result = *(uint32_t *)status.contents;
        if (result == 1) {
            *rejected = true;
            return NULL;
        }
        if (result) {
            fail(error, capacity, result & 4 ? @"Akita A relation failed"
                                             : @"Akita packed fold consistency failed");
            return NULL;
        }
        return (__bridge_retained void *)@[digits, quotients, committed[3], state[3]];
    }
}

bool akita_metal_fold_bytes(void *handle, void *fold, void *digits, size_t digit_len,
                           void *quotients, size_t quotient_len) {
    @autoreleasepool {
        AkitaMetal *metal = (__bridge AkitaMetal *)handle;
        NSArray<id<MTLBuffer>> *state = (__bridge NSArray *)fold;
        id<MTLBuffer> out = allocate(metal, digit_len+quotient_len, true);
        id<MTLCommandBuffer> command = [metal.queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [command blitCommandEncoder];
        if (!out || !encoder || state[0].length < digit_len) {
            [encoder endEncoding];
            return false;
        }
        [encoder copyFromBuffer:state[0] sourceOffset:0 toBuffer:out destinationOffset:0 size:digit_len];
        size_t offset = digit_len;
        for (NSUInteger i = 1; i < state.count && offset < digit_len+quotient_len; ++i) {
            size_t length = MIN(state[i].length, digit_len+quotient_len-offset);
            [encoder copyFromBuffer:state[i] sourceOffset:0 toBuffer:out destinationOffset:offset size:length];
            offset += length;
        }
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) return false;
        memcpy(digits, out.contents, digit_len);
        if (offset != digit_len+quotient_len) return false;
        memcpy(quotients, (uint8_t *)out.contents+digit_len, quotient_len);
        return true;
    }
}

void *akita_metal_witness(void *handle, void *fold, void *commitment, void *opening,
                         const uint32_t (*spans)[24], size_t num_spans, size_t size,
                         char *error, size_t capacity) {
    @autoreleasepool {
        AkitaMetal *metal = (__bridge AkitaMetal *)handle;
        NSArray *z = (__bridge NSArray *)fold, *f = (__bridge NSArray *)commitment,
                *h = (__bridge NSArray *)opening;
        NSArray *inputs = @[z[0], h[0], f[1], z[1], z[2], z[3],
                            f[4], f[6], h[4], h[6], f[7], f[9], h[7], h[9]];
        id<MTLBuffer> out = allocate(metal, size, false);
        id<MTLCommandBuffer> command = [metal.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
        if (!out || !blit) {
            [blit endEncoding];
            fail(error, capacity, @"Could not allocate successor witness");
            return NULL;
        }
        [blit fillBuffer:out range:NSMakeRange(0, size) value:0];
        for (size_t i = 0; i < num_spans; ++i) {
            const uint32_t *span = spans[i];
            if (!span[0])
                [blit copyFromBuffer:z[0] sourceOffset:span[3] toBuffer:out destinationOffset:span[2] size:span[4]];
        }
        [blit endEncoding];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) {
            fail(error, capacity, @"Could not encode successor witness");
            return NULL;
        }
        for (size_t i = 0; i < num_spans; ++i) {
            const uint32_t *span = spans[i];
            if (!span[0]) continue;
            size_t count = (size_t)span[4]*(span[0] == 2 ? 128 : 1);
            encode(encoder, metal.pipes[23], @[inputs[span[1]], out], span, sizeof(*spans), count);
        }
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            fail(error, capacity, command.error.localizedDescription);
            return NULL;
        }
        return (__bridge_retained void *)@[out];
    }
}

bool akita_metal_range(void *handle, void *source, const Bytes *inputs, const uint32_t *shape,
                       const uint32_t *work, void *output, void *result, uint64_t *sponge,
                       char *error, size_t capacity) {
    @autoreleasepool {
        AkitaMetal *metal = (__bridge AkitaMetal *)handle;
        uint32_t n = shape[0], columns = shape[2], degree = shape[3];
        size_t total = (size_t)1 << n;
        id<MTLBuffer> digits = ((__bridge NSArray *)source)[0];
        id<MTLBuffer> factors = upload(metal, inputs[0]), lookup = upload(metal, inputs[1]);
        id<MTLBuffer> weights = upload(metal, inputs[2]), state = upload(metal, (Bytes){sponge,216});
        id<MTLBuffer> classes = upload(metal, inputs[3]);
        uint32_t c = shape[1];
        bool compact = c <= 8 && columns <= 2 && n > 1;
        uint32_t pair_count = compact ? c*c*c*c : 0;
        id<MTLBuffer> pair_table = compact ? allocate(metal, 128*pair_count, false) : nil;
        if (compact && !pair_table) compact = false;
        id<MTLBuffer> first = allocate(metal, 8*total*columns, false);
        id<MTLBuffer> second = allocate(metal, 4*total*columns, false);
        id<MTLBuffer> partial = allocate(metal, 64*((total/2+63)/64), false);
        id<MTLBuffer> out = allocate(metal, 16*MAX(columns,4), true);
        id<MTLBuffer> records = allocate(metal, 96*n, true), failed = allocate(metal, 4, true);
        id<MTLBuffer> coin = allocate(metal, 16, false);
        id<MTLCommandBuffer> command = [metal.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!factors || !lookup || !weights || !state || !classes || !first || !second || !partial ||
            !out || !records || !failed || !coin || !encoder) {
            [encoder endEncoding];
            return fail(error, capacity, @"Could not allocate Akita Stage 1");
        }
        *(uint32_t *)failed.contents = 0;
        id<MTLBuffer> current = second, next = first;
        for (uint32_t round = 0; round < n; ++round) {
            uint32_t pairs = 1u << (n-round-1), tiles = (pairs+63)/64;
            uint32_t cfg[] = {round, pairs, shape[4], columns, degree, n/2, n};
            uint32_t sum[] = {tiles, degree}, challenge[] = {round, degree, work[round]};
            if (round == 0) {
                uint32_t initial[] = {pairs,shape[4],degree,n,shape[1]};
                transform(encoder, metal.pipes[29], @[digits,factors,classes,partial,failed],
                          initial, sizeof(initial), tiles, 64);
            } else if (round == 1 && compact) {
                uint32_t table_shape[] = {c, columns, degree};
                encode(encoder, metal.pipes[30], @[pair_table,lookup,weights,coin],
                       table_shape, sizeof(table_shape), pair_count);
                uint32_t shape2[] = {pairs,shape[4],degree,n,c,columns};
                transform(encoder, metal.pipes[31], @[digits,next,factors,pair_table,partial],
                          shape2, sizeof(shape2), tiles, 64);
            } else
                transform(encoder, metal.pipes[25], @[digits,current,next,factors,lookup,weights,partial,coin],
                          cfg, sizeof(cfg), tiles, 64);
            encode(encoder, metal.pipes[26], @[partial, out], sum, sizeof(sum), 64);
            encode(encoder, metal.pipes[28], @[out,state,coin,records,failed],
                   challenge, sizeof(challenge), 1);
            if (round) { id<MTLBuffer> prior = current; current = next; next = prior; }
        }
        uint32_t cfg[] = {n,1,shape[4],columns,degree,n/2,n};
        encode(encoder, metal.pipes[27], @[digits,current,lookup,out,coin], cfg, sizeof(cfg), columns);
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted)
            return fail(error, capacity, command.error.localizedDescription);
        if (*(uint32_t *)failed.contents) return fail(error, capacity, @"Akita Stage 1 challenge exhausted");
        memcpy(output, records.contents, 96*n);
        memcpy(result, out.contents, 16*columns);
        memcpy(sponge, state.contents, 216);
        return true;
    }
}
