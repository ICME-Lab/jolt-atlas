#include "gpu.h"
constexpr uint weight = 38 * 8192, online = 6 * 4096 + 2048, partials = weight + online, cells = 7 << 24;
int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "expected sources-dir PROBE output.csv\n");
        return 2;
    }
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        auto queue = [dev newCommandQueue];
        NSError *err = nil;
        auto source = [NSMutableString string];
        for (NSString *file in @[ @"projection.metal", @"range.metal", @"partials.metal" ]) {
            auto path = [@(argv[1]) stringByAppendingPathComponent:file];
            [source appendString:[NSString stringWithContentsOfFile:path
                                                           encoding:NSUTF8StringEncoding
                                                              error:nullptr]];
        }
        auto lib = [dev newLibraryWithSource:source options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "%s\n", err.localizedDescription.UTF8String);
            return 2;
        }
        auto kernel = [&](NSString *name) {
            NSError *e = nil;
            auto k = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&e];
            if (!k)
                throw runtime_error(e.localizedDescription.UTF8String);
            if (k.threadExecutionWidth != 32)
                throw runtime_error("expected SIMD width 32");
            return k;
        };
        auto perm = kernel(@"permute_w"), decode = kernel(@"decode4"), wc = kernel(@"w_coefficients"),
             dc = kernel(@"d_coefficients"), dw = kernel(@"direct_w"), dd = kernel(@"direct_d"),
             save = kernel(@"store_all"), first = kernel(@"first_w"), restore = kernel(@"restore_d");
        auto prepare = kernel(@"prepare_limbs"), natural = kernel(@"signed16"),
             physical = kernel(@"aligned_project");
        auto bands = kernel(@"natural_bands");
        auto result = buffer(cols * 16);
        auto raw = buffer(size_t(cols) * N * 2), matrix = buffer(size_t(cols) * N * 2);
        auto digits = buffer(cells * 3 / 8), unpack = buffer(cells);
        auto a = buffer(N * 16), row = buffer(2 * weight * 16), point = buffer(24 * 16),
             coeff = buffer(12288 * 16);
        auto x = buffer(partials * 16), w = buffer(weight * 16), d = buffer(online * 16),
             copy = buffer(partials * 16);
        string dir = string(argv[2]) + "/";
        vector<Ext> expected(partials), projection(2 * weight + N);
        readpart(dir + "partials.bin", expected.data(), partials * 16);
        readpart(dir + "projection.bin", projection.data(), projection.size() * 16);
        memcpy(a.contents, projection.data(), N * 16);
        memcpy(row.contents, projection.data() + N, 2 * weight * 16);
        readpart(dir + "point.bin", point.contents, 24 * 16);
        size_t offset = 0;
        for (int g = 0; g < 38; g++) {
            size_t len = (g < 28 ? 15 : g == 37 ? 5 : 16) * N * N;
            readpart(dir + name(g) + ".i16", (short *)raw.contents + offset, len * 2);
            offset += len;
        }
        if (offset != size_t(cols) * N)
            throw runtime_error("incomplete tiles");
        vector<int8_t> src(cells);
        readpart(dir + "digits.i8", src.data(), cells);
        vector<Ext> control;
        for (int t = 0; t < tiles; t++) {
            auto begin = projection.begin() + N * (1 + t + min(t / 15, 28));
            control.insert(control.end(), begin, begin + N);
            for (int half = 0; half < 2; half++) {
                int norm[N] = {};
                auto v = (const short *)raw.contents + (t * 2 + half) * 512 * N;
                for (int i = 0; i < 512 * N; i++)
                    norm[i % N] += abs(int(v[i]));
                if (*max_element(norm, norm + N) > 65535)
                    throw runtime_error("unsafe i32 half");
            }
        }
        auto packed = (uint8_t *)digits.contents;
        for (uint i = 0; i < cells; i += 8) {
            uint word = 0;
            for (int j = 7; j >= 0; j--) {
                if (src[i + j] < -4 || src[i + j] > 3)
                    throw runtime_error("bad digit");
                word = 8 * word + src[i + j] + 4;
            }
            for (int j = 0; j < 3; j++)
                packed[3 * (i / 8) + j] = uint8_t(word >> (8 * j));
        }
        // Independent logical order, used only to check the decoder.
        vector<int8_t> reordered(cells);
        for (uint i = 0; i < cells; i++) {
            uint a = i < 6u << 24 ? 4 : 2, p = a == 4 ? 8 : 11;
            uint y = (i >> (a + p + 6)) << (a + p + 6);
            y |= (i & ((1 << a) - 1)) | (((i >> (a + p)) & 63) << a) |
                 (((i >> a) & ((1 << p) - 1)) << (a + 6));
            reordered[y] = src[i];
        }
        memset(w.contents, 0, weight * 16);
        auto wait = [](id<MTLCommandBuffer> cmd) {
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted)
                throw runtime_error(cmd.error.localizedDescription.UTF8String);
            double ms = (cmd.GPUEndTime - cmd.GPUStartTime) * 1000;
            if (ms <= 0)
                throw runtime_error("no GPU timestamp");
            return ms;
        };
        auto equal = [&](Buffer v, size_t start, size_t len) {
            auto want = (uint64_t *)expected.data() + start * 2;
            if (memcmp(v.contents, want, len * 16)) {
                for (size_t i = 0; i < len * 2; i++)
                    if (((uint64_t *)v.contents)[i] != want[i]) {
                        fprintf(stderr, "partial start %zu coord %zu got %llx expected %llx\n", start, i,
                                ((uint64_t *)v.contents)[i], want[i]);
                        throw runtime_error("partial mismatch");
                    }
            }
        };
        ofstream log(argv[3]);
        log.precision(10);
        log << "device,iteration,order,method,gpu_ms\n";
        const char *labels[] = {"reorder_w", "decode",      "decode_aligned", "recompute_w", "recompute_dh",
                                "share_all", "row_natural", "row_aligned",    "row_bands"};
        // The warm-up is in dependency order. Each trial then rotates.
        for (int iter = -1; iter < 12; iter++)
            for (int pos = 0; pos < 9; pos++)
                @autoreleasepool {
                    int k = (iter + 1 + pos) % 9;
                    if (k >= 6)
                        memset(result.contents, 0xa5, cols * 16);
                    auto cmd = [queue commandBuffer];
                    switch (k) {
                    case 0:
                        launch(cmd, perm, @[ raw, matrix ], cols * N / 2);
                        break;
                    case 1:
                    case 2:
                        launch(cmd, decode, @[ digits, unpack ], cells / 4, {0, 1, unsigned(k - 1), 0});
                        break;
                    case 3:
                        launch(cmd, wc, @[ a, point, coeff ], 2048);
                        launch(cmd, dw, @[ matrix, coeff, w ], cols / 2 * 32);
                        break;
                    case 4:
                        launch(cmd, dc, @[ point, coeff ], 12288);
                        launch(cmd, dd, @[ digits, coeff, d ], online * 32);
                        break;
                    case 5:
                        launch(cmd, save, @[ x, copy ], partials);
                        break;
                    default:
                        launch(cmd, prepare, @[ a, coeff ], N);
                        if (k == 6)
                            launch(cmd, natural, @[ raw, coeff, result ], cols);
                        else if (k == 7)
                            launch(cmd, physical, @[ matrix, coeff, result ], cols * 8);
                        else
                            launch(cmd, bands, @[ raw, coeff, result ], cols * 8);
                    }
                    double ms = wait(cmd);
                    if (k == 1 || k == 2) {
                        if (memcmp(unpack.contents, k == 1 ? src.data() : reordered.data(), cells))
                            throw runtime_error("decode mismatch");
                    }
                    if (k == 3)
                        equal(w, 0, weight);
                    if (k == 4) {
                        equal(d, weight, online);
                        if (iter < 0) {
                            auto seed = [queue commandBuffer];
                            launch(seed, first, @[ row, point, x ], weight);
                            launch(seed, restore, @[ d, x ], online);
                            wait(seed);
                        }
                    }
                    if (k == 5)
                        equal(copy, 0, partials);
                    if (k >= 6 && memcmp(control.data(), result.contents, cols * 16))
                        throw runtime_error("projection mismatch");
                    if (iter >= 0)
                        log << dev.name.UTF8String << "," << iter << "," << pos << "," << labels[k] << ","
                            << ms << endl;
                }
        fprintf(stderr, "13 full comparisons, 337920 partials, both decoders identical on 117440512 cells, "
                        "three exact projections of 582656 columns\n");
    }
    return 0;
}
