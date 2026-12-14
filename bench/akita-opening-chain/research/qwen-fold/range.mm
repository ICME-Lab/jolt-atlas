#include "gpu.h"
// One slab. Reordering includes every read and scatter of the packed words.
static uint64_t coefficient(unsigned r, unsigned j, int t) {
    const int base[] = {11025, -12916, 1974, -84, 1};
    int64_t c = 1;
    for (unsigned i = 0; i < j; i++)
        c = c * (2 * r - i) / (i + 1);
    c *= base[r];
    for (unsigned i = 0; i < 2 * r; i++)
        c *= (i < j ? 1 - t : t);
    constexpr uint64_t p = 0xffffffffffffffc5ull;
    return uint64_t((__uint128_t(c < 0 ? p - uint64_t(-c) : uint64_t(c)) * 17509995351216488392ull) % p);
}
// Compare eight real D rounds with identical challenges. GPU time
// includes reconstruction, the specified range samples and the folds.
int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "expected sources-dir PROBE rounds.csv third.csv\n");
        return 2;
    }
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        auto queue = [dev newCommandQueue];
        NSError *err = nil;
        auto text = [&](NSString *file) {
            auto path = [@(argv[1]) stringByAppendingPathComponent:file];
            return [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nullptr];
        };
        auto src = [[text(@"projection.metal") stringByAppendingString:text(@"range.metal")]
            stringByAppendingString:text(@"moments.metal")];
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
            if (k.threadExecutionWidth != 32)
                throw runtime_error("expected SIMD width 32");
            return k;
        };
        auto init = kernel(@"init_table"), grow = kernel(@"grow_table"), make = kernel(@"initial");
        auto advance = kernel(@"advance"), read = kernel(@"observe"), sum = kernel(@"reduce_sum"),
             last = kernel(@"finish_sum");
        auto clear = kernel(@"clear_counts"), count = kernel(@"count_words"), offsets = kernel(@"starts");
        auto scatter = kernel(@"scatter_words"), pow9 = kernel(@"powers"), right = kernel(@"right_moments");
        auto cross = kernel(@"cross_moments"), combine = kernel(@"combine");
        auto table = buffer(4096 * 9 * 16), mom = buffer(8192 * 9 * 16), keys = buffer(8 << 20);
        auto freq = buffer(8192 * 4), off = buffer(8193 * 4), coefs = buffer(9 * 25 * 8);
        string dir = string(argv[2]) + "/";
        auto digits = buffer(6 << 20), tau = buffer(24 * 16), point = buffer(24 * 16),
             eq = buffer((16384 + 256) * 16);
        auto lut = buffer(8 << 20), x = buffer(64 << 20), y = buffer(32 << 20);
        auto partial = buffer(9 * (1 << 16) * 16), second = buffer(9 * (1 << 11) * 16),
             result = buffer(9 * 8 * 16);
        vector<int8_t> d(1 << 24);
        readpart(dir + "digits.i8", d.data(), d.size());
        auto packed = (uint8_t *)digits.contents;
        for (uint i = 0; i < d.size(); i += 8) {
            uint v = 0;
            for (int j = 7; j >= 0; j--) {
                if (d[i + j] < -4 || d[i + j] >= 4)
                    throw runtime_error("bad digit");
                v = 8 * v + d[i + j] + 4;
            }
            for (int j = 0; j < 3; j++)
                packed[3 * (i / 8) + j] = uint8_t(v >> (8 * j));
        }
        array<Ext, 24 + 11 * 8> expected;
        readpart(dir + "point.bin", point.contents, 24 * 16);
        readpart(dir + "range.bin", expected.data(), sizeof(expected));
        memcpy(tau.contents, expected.data(), 24 * 16);
        for (uint t = 0; t < 9; t++)
            for (uint r = 0; r <= 4; r++)
                for (uint j = 0; j <= 2 * r; j++) {
                    ((uint64_t *)coefs.contents)[25 * t + r * r + j] =
                        coefficient(r, j, t ? int(t + 1) : int(!(expected[2].c[0] | expected[2].c[1])));
                }

        auto grouped = [&](id<MTLCommandBuffer> cmd, bool sort) {
            if (sort) {
                launch(cmd, clear, @[ freq ], 8192);
                launch(cmd, count, @[ digits, freq ], 1 << 21);
                launch(cmd, offsets, @[ freq, off ], 1);
                launch(cmd, scatter, @[ digits, freq, keys ], 1 << 21);
            }
            launch(cmd, pow9, @[ lut, table ], 4096);
            launch(cmd, right, @[ off, keys, table, eq, mom ], 8192 * 128);
            launch(cmd, cross, @[ table, mom, partial ], 25 * 8192);
            launch(cmd, sum, @ [partial, second], 25 * 256, { 2, 3, 0, 256 });
            launch(cmd, last, @ [second, partial], 25 * 32, { 2, 3, 0, 8 });
            launch(cmd, combine, @[ partial, coefs, result ], 9 * 32);
        };
        auto direct = [&](id<MTLCommandBuffer> cmd, Buffer in, uint j, uint k, uint mode) {
            uint n = 1u << (23 - j);
            uint count = mode == 3 ? 1 : mode == 2 ? 8 : 9;
            launch(cmd, read, @ [digits, lut, in, eq, partial, tau], n, { j, k, mode, n });
            auto a = partial, b = second;
            for (n /= 32; n > 32; n /= 32) {
                launch(cmd, sum, @ [a, b], n * count, { j, k, mode, n });
                swap(a, b);
            }
            launch(cmd, last, @ [a, result], 32 * count, { j, k, mode, n });
        };
        {
            ofstream log(argv[4]);
            log.precision(10);
            log << "device,iteration,order,method,gpu_ms\n";
            const char *names[] = {"direct8", "direct9", "moments", "presorted"};
            for (int rep = -1; rep < 16; rep++)
                for (uint pos = 0; pos < 4; pos++)
                    @autoreleasepool {
                        uint mode = (rep + 1 + pos) % 4;
                        auto cmd = [queue commandBuffer];
                        launch(cmd, init, @[ point, lut, tau, eq ], 16384);

                        if (mode < 2)
                            direct(cmd, x, 2, 3, mode == 0 ? 2 : 1);
                        else
                            grouped(cmd, mode == 2);
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        if (cmd.status != MTLCommandBufferStatusCompleted)
                            throw runtime_error(cmd.error.localizedDescription.UTF8String);
                        if (rep == -1 && mode == 2)
                            fprintf(stderr, "retained %u pairs of 2097152\n",
                                    ((unsigned *)off.contents)[8192]);
                        for (uint s = 0; s < (mode == 0 ? 8u : 9u); s++) {
                            uint t = s ? s + 1 : uint(mode != 1 && !(expected[2].c[0] | expected[2].c[1]));
                            auto v = ((Ext *)result.contents)[s], want = expected[25 + t];
                            if (memcmp(&v, &want, 16)) {
                                fprintf(stderr, "mode %u sample %u: %llx %llx vs %llx %llx\n", mode, s,
                                        v.c[0], v.c[1], want.c[0], want.c[1]);
                                return 3;
                            }
                        }
                        double ms = (cmd.GPUEndTime - cmd.GPUStartTime) * 1000;
                        if (ms <= 0)
                            throw runtime_error("missing GPU timestamp");
                        if (rep >= 0)
                            log << dev.name.UTF8String << "," << rep << "," << pos << "," << names[mode]
                                << "," << ms << endl;
                    }
            fprintf(stderr, "68 exact third-round messages including four warm-ups\n");
        }
        vector<Ext> finalRow(1 << 14);
        array<Ext, 8> check{};
        bool first = true;
        ofstream log(argv[3]);
        log.precision(10);
        log << "device,iteration,position,method,depth,gpu_ms\n";
        const char *name[] = {"four9", "three9", "three8", "read", "grouped"};
        vector<pair<uint, uint>> jobs = {{0, 2}, {1, 2}, {2, 2}, {2, 3}, {2, 4}, {2, 5},
                                         {2, 6}, {2, 7}, {2, 8}, {2, 9}, {2, 10}};
        for (uint k = 2; k <= 10; k++)
            jobs.emplace_back(3, k);
        for (uint k = 3; k <= 10; k++)
            jobs.emplace_back(4, k);
        for (int rep = -1; rep < 7; rep++)
            for (uint pos = 0; pos < jobs.size(); pos++)
                @autoreleasepool {
                    auto [mode, k] = jobs[(pos + 3 * (rep + 1)) % jobs.size()];
                    bool group = mode == 4;
                    uint which = group ? 2 : mode;
                    uint count = which == 3 ? 1 : which == 2 ? 8 : 9;
                    auto cmd = [queue commandBuffer];
                    launch(cmd, init, @[ point, lut, tau, eq ], 16384);
                    auto in = x, next = y;
                    if (k == 2)
                        launch(cmd, make, @[ digits, lut, in ], 1 << 22);
                    for (uint j = 2; j < 10; j++) {
                        if (group && j == 2)
                            grouped(cmd, true);
                        else
                            direct(cmd, in, j, k, which);
                        if (j + 1 < k) {
                            uint width = 4096u << (j - 2);
                            launch(cmd, grow, @ [lut, point], width, { j, k, mode, width });
                        } else {
                            launch(cmd, advance, @[ digits, lut, in, next, point ], 1u << (23 - j),
                                   {j, k, mode, 0});
                            swap(in, next);
                        }
                    }
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    if (cmd.status != MTLCommandBufferStatusCompleted)
                        throw runtime_error(cmd.error.localizedDescription.UTF8String);
                    auto got = (Ext *)result.contents;
                    if (first) {
                        memcpy(finalRow.data(), in.contents, finalRow.size() * 16);
                        first = false;
                    }
                    if (memcmp(finalRow.data(), in.contents, finalRow.size() * 16))
                        throw runtime_error("final row mismatch");
                    for (uint j = 0; j < 8; j++)
                        for (uint s = 0; s < count; s++) {
                            auto val = got[9 * j + s];
                            if (mode == 3 && k == 2)
                                check[j] = val;
                            auto selector = expected[j + 2];
                            bool zero = !(selector.c[0] | selector.c[1]);
                            uint t = s ? s + 1 : uint(which == 2 && zero);
                            auto want = mode == 3 ? check[j] : expected[24 + 11 * j + 1 + t];
                            if (memcmp(&val, &want, 16)) {
                                fprintf(stderr, "mode %u k%u round %u sample %u: %llx %llx vs %llx %llx\n",
                                        mode, k, j + 2, s, val.c[0], val.c[1], want.c[0], want.c[1]);
                                return 3;
                            }
                        }
                    double ms = (cmd.GPUEndTime - cmd.GPUStartTime) * 1000;
                    if (ms <= 0)
                        throw runtime_error("missing GPU timestamp");
                    if (rep >= 0)
                        log << dev.name.UTF8String << "," << rep << "," << pos << "," << name[mode] << ","
                            << k << "," << ms << endl;
                }
        fprintf(stderr, "224 exact runs, 8 rounds each, all 16384 endpoints identical\n");
    }
    return 0;
}
