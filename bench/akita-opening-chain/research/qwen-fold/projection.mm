#include "gpu.h"
int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "expected projection.metal PROBE KEYS output.csv\n");
        return 2;
    }
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev)
            throw runtime_error("Metal device unavailable");
        auto queue = [dev newCommandQueue];
        NSError *err = nil;
        auto src = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&err];
        auto lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "%s\n", err.localizedDescription.UTF8String);
            return 2;
        }
        auto kernel = [&](NSString *s) {
            NSError *e = nil;
            auto k = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:s] error:&e];
            if (!k)
                throw runtime_error(e.localizedDescription.UTF8String);
            return k;
        };
        auto prep = kernel(@"prepare_limbs"), sub = kernel(@"prepare_subsets");
        NSArray<Pipeline> *fun = @[
            kernel(@"modular"), kernel(@"signed16"), kernel(@"signed8"), kernel(@"subsets"),
            kernel(@"wide16"), kernel(@"wide8")
        ];
        const char *label[] = {"modular", "signed16", "signed8", "subsets", "wide16", "wide8"};
        auto dense = buffer(size_t(cols) * N * 2), low = buffer(size_t(cols) * N),
             masks = buffer(size_t(cols) * N);
        auto a = buffer(N * 16), limbs = buffer(N * 16), lut = buffer(32768 * 16), out = buffer(cols * 16);
        auto ptr = buffer((cols + 1) * 4);
        auto index = (uint32_t *)ptr.contents;
        vector<uint16_t> extra;
        auto weights = (int16_t *)dense.contents;
        auto bytes = (int8_t *)low.contents;
        string root = string(argv[2]) + "/", key = string(argv[3]) + "/";
        vector<Ext> projection((1 + 38 * 16) * N);
        readpart(root + "projection.bin", projection.data(), projection.size() * 16);
        memcpy(a.contents, projection.data(), N * 16);
        vector<Ext> expected;
        expected.reserve(cols);
        memset(masks.contents, 0, size_t(cols) * N);
        int start = 0, maxNorm = 0, maxLow = 0, bad = 0;
        // The final partial vocabulary tile is explicitly zero-padded.
        for (int g = 0; g < 38; g++) {
            int rows = g < 28 ? 15 * N : min(16 * N, 151936 - (g - 28) * 16 * N);
            int count = (rows + N - 1) / N;
            readpart(root + name(g) + ".i16", weights + start, size_t(count) * N * N * 2);
            readpart(key + name(g) + ".mask", (uint8_t *)masks.contents + start, size_t(rows) * N);
            auto first = projection.begin() + (1 + g * 16) * N;
            expected.insert(expected.end(), first, first + count * N);
            start += count * N * N;
        }
        if (start != cols * N)
            throw runtime_error("tile count");
        for (int i = 0; i < start; i++)
            bytes[i] = int8_t(weights[i]);
        for (int t = 0; t < tiles; t++) {
            int wnorm[2][N] = {}, lnorm[2][N] = {};
            vector<uint16_t> sparse[N];
            for (int i = 0; i < N; i++)
                for (int c = 0; c < N; c++) {
                    int k = t * N * N + i * N + c;
                    int w = weights[k], d = bytes[k], h = (w - d) / 256;
                    if (w < -2048 || w >= 2048 || w != d + 256 * h)
                        throw runtime_error("weight");
                    wnorm[i / 512][c] += abs(w);
                    lnorm[i / 512][c] += abs(d);
                    if (h)
                        sparse[c].push_back(((h + 8) << 10) | i);
                }
            for (int c = 0; c < N; c++) {
                maxNorm = max({maxNorm, wnorm[0][c], wnorm[1][c]});
                maxLow = max({maxLow, lnorm[0][c], lnorm[1][c]});
                bad += wnorm[0][c] + wnorm[1][c] > 65535;
                index[t * N + c] = uint32_t(extra.size());
                extra.insert(extra.end(), sparse[c].begin(), sparse[c].end());
            }
        }
        if (maxNorm > 65535 || maxLow > 65535)
            throw runtime_error("i32 partials uncertified");
        index[cols] = uint32_t(extra.size());
        auto corrections = buffer(extra.size() * 2);
        memcpy(corrections.contents, extra.data(), extra.size() * 2);
        fprintf(stderr, "%s columns %d high %zu unsplit exceptions %d half L1 %d low half L1 %d\n",
                dev.name.UTF8String, cols, extra.size(), bad, maxNorm, maxLow);
        NSArray<NSArray<Buffer> *> *args = @[
            @[ dense, a, out ], @[ dense, limbs, out ], @[ low, limbs, out, ptr, corrections ],
            @[ masks, a, out, ptr, corrections, lut ], @[ dense, a, out ],
            @[ low, a, out, ptr, corrections ]
        ];
        ofstream log(argv[4]);
        log.precision(10);
        log << "device,iteration,order,method,columns,gpu_ms\n";
        // Exclude the warm-up. Rotate order. Each command includes the
        // challenge-dependent digit conversion or subset table setup.
        for (int j = -1; j < 12; j++)
            for (int order = 0; order < 6; order++)
                @autoreleasepool {
                    int k = (order + j + 1) % 6;
                    memset(out.contents, 0xa5, cols * 16);
                    auto cmd = [queue commandBuffer];
                    if (k == 1 || k == 2)
                        launch(cmd, prep, @[ a, limbs ], N);
                    if (k == 3)
                        launch(cmd, sub, @[ a, lut ], 32768);
                    launch(cmd, fun[k], args[k], cols);
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    if (cmd.status != MTLCommandBufferStatusCompleted)
                        throw runtime_error(cmd.error.localizedDescription.UTF8String);
                    if (memcmp(out.contents, expected.data(), cols * 16)) {
                        auto got = (Ext *)out.contents;
                        for (int c = 0; c < cols; c++)
                            if (memcmp(got + c, &expected[c], 16)) {
                                fprintf(stderr, "%s mismatch at %d, got %llx %llx want %llx %llx\n",
                                        label[k], c, got[c].c[0], got[c].c[1], expected[c].c[0],
                                        expected[c].c[1]);
                                return 3;
                            }
                    }
                    double ms = (cmd.GPUEndTime - cmd.GPUStartTime) * 1000;
                    if (ms <= 0)
                        throw runtime_error("missing GPU timestamp");
                    if (j >= 0)
                        log << dev.name.UTF8String << "," << j << "," << order << "," << label[k] << ","
                            << cols << "," << ms << endl;
                }
        fprintf(stderr, "78 exact projections, including six warm-ups\n");
    }
    return 0;
}
