#include "round.cuh"
#include "shout.cuh"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace qwen_cuda;

#define CUDA(call) do { \
    const auto code = (call); \
    if (code != cudaSuccess) { \
        std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(code)); \
        std::exit(1); \
    } \
} while (false)

template<class T>
struct Device {
    T* ptr{};
    explicit Device(size_t count) { CUDA(cudaMalloc(&ptr, count * sizeof(T))); }
    ~Device() { cudaFree(ptr); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void copy(const T* source, size_t count) {
        CUDA(cudaMemcpy(ptr, source, count * sizeof(T), cudaMemcpyHostToDevice));
    }
};

void check(size_t low_count, size_t high_count, size_t units, Ext e0, Ext e1) {
    const size_t pairs = low_count * high_count * units;
    std::vector<uint64_t> base(pairs * 2);
    std::vector<Ext> extension(pairs * 2), low(low_count), high(high_count);
    for (size_t i = 0; i < base.size(); ++i) {
        base[i] = i % 17;
        extension[i] = {i % 19, i % 23};
    }
    for (size_t i = 0; i < low.size(); ++i) low[i] = {i + 1, i % 7};
    for (size_t i = 0; i < high.size(); ++i) high[i] = {i + 1, i % 11};
    const Ext factor{9, 10}, challenge{27, 13};
    Ext reference[4]{};
    for (size_t i = 0; i < pairs; ++i) {
        const Ext eq = low[(i / units) % low_count] * high[i / (units * low_count)];
        for (unsigned point = 0; point < 4; ++point) {
            const Ext x{point, 0};
            const Ext a = akita_cuda::fold({base[2*i],0}, {base[2*i+1],0}, x);
            const Ext b = akita_cuda::fold(extension[2*i], extension[2*i+1], x);
            reference[point] = reference[point] + a * b * factor * eq * akita_cuda::fold(e0, e1, x);
        }
    }
    Device<uint64_t> d_base(base.size());
    Device<Ext> d_extension(extension.size()), d_low(low.size()), d_high(high.size()), scalars(4);
    d_base.copy(base.data(), base.size());
    d_extension.copy(extension.data(), extension.size());
    d_low.copy(low.data(), low.size());
    d_high.copy(high.data(), high.size());
    const Ext constants[4]{e0, e1, reference[0] + reference[1], challenge};
    scalars.copy(constants, 4);
    const Column columns[2]{{d_base.ptr, nullptr, {}}, {nullptr, d_extension.ptr, {}}};
    Device<Column> d_columns(2);
    d_columns.copy(columns, 2);
    Device<Term> d_terms(1);
    const Term term{factor, 0, 1};
    d_terms.copy(&term, 1);
    const RoundInput input{d_columns.ptr, d_terms.ptr, d_low.ptr, d_high.ptr, scalars.ptr,
        scalars.ptr + 1, scalars.ptr + 2, low_count, high_count, units, 1};
    Device<RoundSums> scratch(round_scratch(input));
    Device<RoundSamples> samples(1);
    Device<Ext> folded(pairs);
    cudaStream_t stream;
    CUDA(cudaStreamCreate(&stream));
    CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    CUDA(record_round(input, scratch.ptr, {samples.ptr}, stream));
    CUDA(record_fold(columns[1], scalars.ptr + 3, pairs, folded.ptr, stream));
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    CUDA(cudaStreamEndCapture(stream, &graph));
    CUDA(cudaGraphInstantiate(&executable, graph, 0));
    CUDA(cudaGraphLaunch(executable, stream));
    CUDA(cudaStreamSynchronize(stream));
    RoundSamples actual{};
    std::vector<Ext> folded_values(pairs);
    CUDA(cudaMemcpy(&actual, samples.ptr, sizeof(actual), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(folded_values.data(), folded.ptr, pairs * sizeof(Ext), cudaMemcpyDeviceToHost));
    const auto equal = [](Ext l, Ext r) { return l.c0 == r.c0 && l.c1 == r.c1; };
    if (!equal(actual.at_zero, reference[0]) || !equal(actual.at_two, reference[2]) ||
        !equal(actual.at_three, reference[3])) std::exit(2);
    for (size_t i = 0; i < pairs; ++i) {
        if (!equal(folded_values[i], akita_cuda::fold(extension[2*i], extension[2*i+1], challenge))) {
            std::exit(3);
        }
    }
    CUDA(cudaGraphExecDestroy(executable));
    CUDA(cudaGraphDestroy(graph));
    CUDA(cudaStreamDestroy(stream));
}

void check_buckets(size_t rows) {
    std::vector<uint8_t> keys(rows);
    std::vector<Ext> weights(rows);
    LaneSums reference{};
    for (size_t i = 0; i < rows; ++i) {
        const uint8_t key = i % 15 != 0 ? (i % 16) : absent;
        keys[i] = key;
        weights[i] = {akita_cuda::modulus - 1 - i, i};
        if (key != absent) reference.lane[key] = reference.lane[key] + weights[i];
    }
    Device<uint8_t> d_keys(rows);
    Device<Ext> d_weights(rows);
    d_keys.copy(keys.data(), rows);
    d_weights.copy(weights.data(), rows);
    Device<LaneSums> scratch(shout_scratch(rows)), sums(1);
    Device<unsigned> invalid(1);
    const unsigned valid = 0;
    invalid.copy(&valid, 1);
    CUDA(record_lane_sums(d_keys.ptr, d_weights.ptr, rows, scratch.ptr, sums.ptr,
                          invalid.ptr, nullptr));
    LaneSums got{};
    unsigned flag = 0;
    CUDA(cudaMemcpy(&got, sums.ptr, sizeof(got), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&flag, invalid.ptr, sizeof(flag), cudaMemcpyDeviceToHost));
    if (flag) std::exit(4);
    for (unsigned lane = 0; lane < shout_lanes; ++lane) {
        if (!is_zero(got.lane[lane] - reference.lane[lane])) std::exit(5);
    }
}

int main() {
    check(91, 1, 3, one, one);
    check(267, 31, 1, Ext{11, 2}, Ext{13, 4});
    check(2, 5003, 1, Ext{1, 7}, zero);
    check_buckets(97);
    check_buckets(8197);
    std::puts("CUDA Graph round samples, column folds and Shout buckets match direct evaluation");
}
