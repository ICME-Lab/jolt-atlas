// Exact Q10 products for the witness. Each incoming tile starts at one
// half of a 2048-element row in the two-column Akita registration.
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#include <cmath>

extern "C" int trace_product(const int16_t *const *tiles_in, const int64_t *x, int64_t *y,
                             uint32_t rows, uint32_t width, uint32_t out, uint32_t check,
                             uint32_t *stats) {
    static id<MTLCommandQueue> queue;
    @autoreleasepool {
        try {
            if (!queue) {
                dev = MTLCreateSystemDefaultDevice();
                if (!dev || !dev.hasUnifiedMemory) throw runtime_error("trace Metal device");
                queue = [dev newCommandQueue];
            }
            if (!rows || rows > 1024 || !width || width > 3072 || width % 1024 ||
                !out || out > 6144 || (out != 384 && out % 1024))
                throw runtime_error("trace geometry");
            const size_t nx = rows * width, ny = rows * out;
            int64_t peak = 0;
            for (size_t i = 0; i < nx; ++i) {
                if (x[i] < -(1ll << 29) || x[i] >= (1ll << 29))
                    throw runtime_error("trace activation width");
                peak = max(peak, abs(x[i]));
            }
            auto wbuf = buffer(sizeof(float) * width * out);
            auto *w = static_cast<float *>(wbuf.contents);
            uint32_t bound = 0;
            for (size_t j = 0; j < out; ++j) {
                uint32_t l1 = 0;
                for (size_t k = 0; k < width; k += 1024) {
                    auto *v = tiles_in[(j / 1024) * (width / 1024) + k / 1024] + (j % 1024) * 2048;
                    for (size_t c = 0; c < 1024; ++c) {
                        int a = v[c];
                        l1 += abs(a);
                        w[j * width + k + c] = float(a);
                    }
                }
                bound = max(bound, l1);
            }
            // W is already checked to fit a signed twelve-bit word.
            // A dot over 3072 words always permits at least radix four.
            unsigned bits = 12;
            while (bits > 2 && uint64_t(bound) << (bits - 1) > (1u << 24)) --bits;
            const int64_t base = 1ll << bits, half = base / 2;
            if (bound * half > (1ll << 24)) throw runtime_error("trace row norm");
            unsigned limbs = 1;
            for (int64_t v = peak; v > half; v = (v + half) >> bits) ++limbs;
            stats[0] = bound;
            stats[1] = bits;
            stats[2] = limbs;
            auto xbuf = buffer(sizeof(float) * limbs * nx);
            auto *a = static_cast<float *>(xbuf.contents);
            for (size_t i = 0; i < nx; ++i) {
                int64_t z = x[i];
                for (unsigned b = 0; b + 1 < limbs; ++b) {
                    int64_t next = (z + half) >> bits;
                    a[nx * b + i] = float(z - next * base);
                    z = next;
                }
                a[nx * (limbs - 1) + i] = float(z);
            }
            auto ybuf = buffer(sizeof(float) * limbs * ny);
            auto matrix = [](Buffer mem, size_t m, size_t n) {
                auto desc = [MPSMatrixDescriptor matrixDescriptorWithRows:m columns:n
                    rowBytes:n * sizeof(float) dataType:MPSDataTypeFloat32];
                return [[MPSMatrix alloc] initWithBuffer:mem descriptor:desc];
            };
            auto mul = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO
                transposeRight:YES resultRows:rows * limbs resultColumns:out interiorColumns:width
                alpha:1.0 beta:0.0];
            auto command = [queue commandBuffer];
            if (!mul || !command) throw runtime_error("trace product initialization");
            [mul encodeToCommandBuffer:command leftMatrix:matrix(xbuf, rows * limbs, width)
                rightMatrix:matrix(wbuf, out, width) resultMatrix:matrix(ybuf, rows * limbs, out)];
            [command commit];
            [command waitUntilCompleted];
            if (command.status != MTLCommandBufferStatusCompleted)
                throw runtime_error("trace product completion");
            auto *c = static_cast<const float *>(ybuf.contents);
            for (size_t i = 0; i < ny; ++i) {
                int64_t z = 0;
                for (unsigned b = limbs; b; --b) {
                    float f = c[ny * (b - 1) + i];
                    if (!(abs(f) <= (1 << 24)) || f != truncf(f))
                        throw runtime_error("invalid partial product");
                    z = z * base + int64_t(f);
                }
                y[i] = z;
            }
            if (check) {
                vector<double> u(x, x + nx), v(w, w + width * out), reference(ny);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, out, width,
                    1.0, u.data(), width, v.data(), width, 0.0, reference.data(), out);
                for (size_t i = 0; i < ny; ++i)
                    if (reference[i] != double(y[i])) throw runtime_error("trace product mismatch");
            }
            return 0;
        } catch (const exception &e) {
            fprintf(stderr, "trace product: %s\n", e.what());
            return 1;
        }
    }
}

