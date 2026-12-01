#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

@interface AkitaK16Plan : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) id<MTLComputePipelineState> pipeline;
@property(nonatomic, strong) id<MTLBuffer> key;
@end

@implementation AkitaK16Plan
@end

static void failure(char *error, size_t size, NSString *reason) {
    snprintf(error, size, "%s", reason.UTF8String ?: "Metal operation failed");
}

void *akita_k16_create(const char *source, const void *key, size_t key_bytes,
                       char *error, size_t capacity) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device || key_bytes > device.maxBufferLength) {
            failure(error, capacity, @"No Metal device or public key exceeds device capacity");
            return NULL;
        }
        NSError *detail = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@(source) options:nil error:&detail];
        id<MTLFunction> function = [library newFunctionWithName:@"k16_product"];
        if (!function) {
            failure(error, capacity, detail.localizedDescription ?: @"Missing K16 kernel");
            return NULL;
        }
        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&detail];
        id<MTLBuffer> storage = [device newBufferWithBytes:key length:key_bytes options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!pipeline || !storage || !queue) {
            failure(error, capacity, detail.localizedDescription ?: @"Could not create the Metal K16 plan");
            return NULL;
        }
        AkitaK16Plan *plan = [AkitaK16Plan new];
        plan.device = device;
        plan.queue = queue;
        plan.pipeline = pipeline;
        plan.key = storage;
        return (__bridge_retained void *)plan;
    }
}

void akita_k16_destroy(void *pointer) {
    @autoreleasepool {
        __unused AkitaK16Plan *plan = (__bridge_transfer AkitaK16Plan *)pointer;
    }
}

bool akita_k16_run(void *pointer, const uint8_t *selectors, size_t selector_bytes,
                   void *result, size_t result_bytes, const uint32_t *shape,
                   char *error, size_t capacity) {
    @autoreleasepool {
        AkitaK16Plan *plan = (__bridge AkitaK16Plan *)pointer;
        if (selector_bytes > plan.device.maxBufferLength || result_bytes > plan.device.maxBufferLength) {
            failure(error, capacity, @"K16 input or output exceeds Metal device capacity");
            return false;
        }
        id<MTLBuffer> input = [plan.device newBufferWithBytes:selectors length:selector_bytes
                                                     options:MTLResourceStorageModeShared];
        id<MTLBuffer> output = [plan.device newBufferWithLength:result_bytes options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> command = [plan.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!input || !output || !encoder) {
            [encoder endEncoding];
            failure(error, capacity, @"Could not allocate Metal K16 command resources");
            return false;
        }
        [encoder setComputePipelineState:plan.pipeline];
        [encoder setBuffer:plan.key offset:0 atIndex:0];
        [encoder setBuffer:input offset:0 atIndex:1];
        [encoder setBuffer:output offset:0 atIndex:2];
        [encoder setBytes:shape length:3 * sizeof(uint32_t) atIndex:3];
        NSUInteger width = MIN(plan.pipeline.maxTotalThreadsPerThreadgroup, 128);
        [encoder dispatchThreads:MTLSizeMake(shape[2], 1, 1)
            threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            failure(error, capacity, command.error.localizedDescription);
            return false;
        }
        memcpy(result, output.contents, result_bytes);
        return true;
    }
}
