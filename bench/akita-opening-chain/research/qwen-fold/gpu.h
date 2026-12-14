// Helpers shared by the standalone Apple GPU tests.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
constexpr int N = 1024, tiles = 569, cols = tiles * N;
struct Ext {
    uint64_t c[2];
};
static id<MTLDevice> dev;
static Buffer buffer(size_t bytes) {
    auto b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b)
        throw runtime_error("insufficient shared GPU memory");
    return b;
}
[[maybe_unused]] static void readpart(string path, void *p, size_t n) {
    if (!ifstream(path, ios::binary).read((char *)p, n))
        throw runtime_error(path);
}
[[maybe_unused]] static string name(int g) { return string("w") + (g < 10 ? "0" : "") + to_string(g); }
struct Params {
    unsigned j, k, mode, n;
};
static void launch(id<MTLCommandBuffer> cmd, Pipeline k, NSArray<Buffer> *args, uint n, Params opt = {}) {
    auto enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:k];
    for (size_t i = 0; i < args.count; i++)
        [enc setBuffer:args[i] offset:0 atIndex:i];
    if (opt.k)
        [enc setBytes:&opt length:sizeof(opt) atIndex:10];
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
}
