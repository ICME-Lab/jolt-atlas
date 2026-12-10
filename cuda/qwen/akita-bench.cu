#include "dense_opening.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace akita_cuda;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

uint64_t word(std::istream& input) {
    uint64_t value{};
    if (!input.read(reinterpret_cast<char*>(&value), sizeof(value)))
        throw std::runtime_error("incomplete fixture");
    return value;
}

std::vector<uint8_t> bytes(std::istream& input) {
    std::vector<uint8_t> result(word(input));
    if (!input.read(reinterpret_cast<char*>(result.data()), result.size()))
        throw std::runtime_error("incomplete fixture bytes");
    return result;
}

template<class T> struct Buffer {
    T* pointer{};
    Buffer() = default;
    explicit Buffer(size_t count) {
        if (count) check(cudaMalloc(&pointer, count * sizeof(T)), "allocate device buffer");
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (pointer) cudaFree(pointer); }
};

__global__ void fill_dense(uint64_t* data, size_t count, uint64_t seed) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        if (seed) {
            data[i] = seed % 17 + 1 + (i & 1);
        } else {
            const uint64_t row = i >> 4;
            uint64_t value = row + UINT64_C(0x9e3779b97f4a7c15);
            value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
            value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
            const unsigned index = (value ^ (value >> 31)) & 15;
            data[i] = row % 97 != 0 && index == (i & 15);
        }
    }
}

struct Source {
    std::unique_ptr<CommitmentPlan, decltype(&free_commitment)> plan{nullptr, free_commitment};
    Buffer<uint8_t> data;
    Buffer<uint8_t> digest;
    Buffer<Ext> claim;
    OpeningRootGroup root{};
    size_t logical;

    struct Spec {
        uint64_t seed;
        bool onehot;
        std::vector<uint8_t> prefix;
    };

    Source(Spec spec, std::istream& input, const OpeningLayout& layout, unsigned i,
           const uint64_t* matrix, size_t fields, cudaStream_t stream)
        : Source(spec.seed, spec.onehot, std::move(spec.prefix), input, layout, i, matrix, fields, stream) {}

    Source(uint64_t seed, bool onehot, std::vector<uint8_t> prefix, std::istream& input,
           const OpeningLayout& layout, unsigned i, const uint64_t* matrix, size_t fields, cudaStream_t stream)
        : data(layout.levels[0].groups[i].source_length * (onehot ? 1 : 128) / 16),
          digest(prefix.size()), claim(layout.levels[0].groups[i].source_variables + 1),
          logical(layout.levels[0].groups[i].source_length) {
        const unsigned variables = layout.levels[0].groups[i].source_variables;
        std::vector<Ext> point(variables + 1);
        for (auto& x : point) { x.c0 = word(input); x.c1 = word(input); }
        check(cudaMemcpy(digest.pointer, prefix.data(), prefix.size(), cudaMemcpyHostToDevice), "digest upload");
        check(cudaMemcpy(claim.pointer, point.data(), point.size() * sizeof(Ext), cudaMemcpyHostToDevice), "point upload");
        if (onehot) {
            check(cudaMemsetAsync(data.pointer, seed & 15, logical / 16, stream), "initialize one-hot data");
        } else {
            fill_dense<<<4096, 256, 0, stream>>>(reinterpret_cast<uint64_t*>(data.pointer), logical, seed);
            check(cudaGetLastError(), "initialize dense data");
        }
        CommitmentPlan* raw{};
        check(prepare_group_commitment(&raw, layout, i, onehot ? 16 : 0, matrix, fields, stream, true), "prepare root commitment");
        plan.reset(raw);
        root = {data.pointer, commitment_view(raw), claim.pointer, claim.pointer + variables,
            digest.pointer, unsigned(prefix.size()), false, logical};
    }
};

struct Peak {
    std::atomic<bool> stop{false};
    std::atomic<size_t> bytes{0};
    std::thread sampler{[this] {
        while (!stop.load()) {
            size_t available{}, total{};
            if (cudaMemGetInfo(&available, &total) == cudaSuccess)
                bytes.store(std::max(bytes.load(), total - available));
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
        }
    }};
    ~Peak() { stop.store(true); sampler.join(); }
};

template<class Launch> float median(cudaStream_t stream, unsigned repeats, Launch launch) {
    cudaEvent_t begin{}, end{};
    check(cudaEventCreate(&begin), "create timing event");
    check(cudaEventCreate(&end), "create timing event");
    std::vector<float> times;
    for (unsigned i = 0; i <= repeats; ++i) {
        check(cudaEventRecord(begin, stream), "start sample");
        launch();
        check(cudaEventRecord(end, stream), "end sample");
        check(cudaEventSynchronize(end), "finish sample");
        float ms{};
        check(cudaEventElapsedTime(&ms, begin, end), "read sample");
        if (i) times.push_back(ms);
    }
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("expected CASE_DIR REPEATS");
    const std::string dir = argv[1];
    const unsigned repeats = std::stoul(argv[2]);
    if (!repeats) throw std::runtime_error("expected nonzero repeats");
    std::ifstream input(dir + "/input", std::ios::binary);
    std::ofstream proof(dir + "/proof", std::ios::binary), payload(dir + "/payload", std::ios::binary);
    const size_t stages = word(input), fields = word(input);
    std::vector<uint64_t> host_matrix(fields);
    if (!input.read(reinterpret_cast<char*>(host_matrix.data()), fields * sizeof(uint64_t)))
        throw std::runtime_error("missing setup matrix");
    check(cudaFree(nullptr), "CUDA initialization");
    Peak peak;
    Buffer<uint64_t> matrix(fields);
    check(cudaMemcpy(matrix.pointer, host_matrix.data(), fields * sizeof(uint64_t), cudaMemcpyHostToDevice), "setup upload");
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
    std::unique_ptr<ResidentOpening, decltype(&free_opening_carry)> carry{nullptr, free_opening_carry};
    std::unique_ptr<Buffer<uint8_t>> carry_prefix;
    for (size_t i = 0; i < stages; ++i) {
        OpeningLayout layout{};
        std::ifstream layout_file(dir + "/layout-" + std::to_string(i));
        if (!read_opening_layout(layout_file, layout)) throw std::runtime_error("read opening layout");
        auto preamble_bytes = bytes(input);
        if (preamble_bytes.size() % 8) throw std::runtime_error("bad preamble alignment");
        std::vector<uint64_t> preamble(preamble_bytes.size() / 8);
        std::memcpy(preamble.data(), preamble_bytes.data(), preamble_bytes.size());
        auto prefix = bytes(input);
        auto next_prefix = std::make_unique<Buffer<uint8_t>>(prefix.size());
        if (!prefix.empty()) check(cudaMemcpy(next_prefix->pointer, prefix.data(), prefix.size(), cudaMemcpyHostToDevice), "carry prefix upload");

        std::vector<std::unique_ptr<Source>> sources;
        std::vector<OpeningRootGroup> groups;
        size_t dense_bytes = 0, onehot_bytes = 0;
        const auto& root = layout.levels.front();
        for (unsigned j = unsigned(i != 0); j < root.groups.size(); ++j) {
            Source::Spec spec{word(input), word(input) != 0, bytes(input)};
            auto source = std::make_unique<Source>(std::move(spec), input, layout, j, matrix.pointer, fields, stream);
            groups.push_back(source->root);
            if (source->root.commitment.onehot_k) onehot_bytes += source->logical / 16;
            else dense_bytes += source->logical * 8;
            sources.push_back(std::move(source));
        }
        CommitmentWorkspace work{};
        for (const auto& source : sources) {
            const auto size = commitment_workspace(source->plan.get());
            work.input_words = std::max(work.input_words, size.input_words);
            work.product_words = std::max(work.product_words, size.product_words);
        }
        const size_t scratch_bytes = (work.input_words + work.product_words) * sizeof(uint32_t);
        float commit_ms{};
        {
            Buffer<uint32_t> inputs(work.input_words), products(work.product_words);
            work.inputs = inputs.pointer;
            work.products = products.pointer;
            cudaGraph_t graph{};
            cudaGraphExec_t commit{};
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture commit");
            for (const auto& source : sources)
                check(record_commitment(source->plan.get(), source->data.pointer, source->logical,
                                        stream, nullptr, work), "record commitment");
            check(cudaStreamEndCapture(stream, &graph), "finish commit capture");
            check(cudaGraphInstantiate(&commit, graph, 0), "instantiate commit");
            commit_ms = median(stream, repeats, [&] { check(cudaGraphLaunch(commit, stream), "commit"); });
            cudaGraphExecDestroy(commit);
            cudaGraphDestroy(graph);
        }

        OpeningInput request{};
        request.shared_matrix = matrix.pointer;
        request.setup_fields = fields;
        request.preamble = preamble.data();
        request.preamble_words = preamble.size();
        request.groups = groups.data();
        request.group_count = groups.size();
        const auto prior = carry ? opening_carry(*carry) : OpeningCarry{};
        request.carry = carry ? &prior : nullptr;
        request.carry_only = i + 1 < stages;
        request.successor_digest_prefix = next_prefix->pointer;
        request.successor_digest_prefix_bytes = prefix.size();
        OpeningPlan* raw{};
        check(build_opening(&raw, layout, request, stream), "build grouped opening");
        std::unique_ptr<OpeningPlan, decltype(&free_opening)> opening(raw, free_opening);
        const auto* execution = opening_graph(raw);
        const float opening_ms = median(stream, repeats, [&] { check(launch_opening_graph(execution, stream), "open grouped stage"); });
        OpeningWireRecords output{};
        check(cudaMemcpy(&output, opening_records(execution), sizeof(output), cudaMemcpyDeviceToHost), "read proof status");
        if (!output.success) {
            for (unsigned j = 0; j < (request.carry_only ? 1 : layout.levels.size()); ++j) {
                OpeningLevelStatus status{};
                check(read_opening_level_status(execution, j, status), "read stage status");
                std::cerr << "fold=" << j << " payload=" << status.payload << " search=" << status.fold_search
                          << " binding=" << status.binding << " stage1=" << status.stage1 << " stage2=" << status.stage2 << '\n';
            }
            throw std::runtime_error("grouped opening failed");
        }
        std::vector<char> proof_bytes(output.size);
        check(cudaMemcpy(proof_bytes.data(), opening_bytes(execution), output.size, cudaMemcpyDeviceToHost), "read proof bytes");
        proof.write(proof_bytes.data(), proof_bytes.size());
        for (const auto& group : groups) {
            const uint64_t count = group.commitment.public_coefficients;
            std::vector<char> coeffs(count * 8);
            check(cudaMemcpy(coeffs.data(), group.commitment.public_payload, coeffs.size(), cudaMemcpyDeviceToHost), "read public commitment");
            payload.write(reinterpret_cast<const char*>(&count), sizeof(count));
            payload.write(coeffs.data(), coeffs.size());
        }
        std::cout << "stage=" << i << " groups=" << root.groups.size() << " dense_bytes=" << dense_bytes
                  << " onehot_index_bytes=" << onehot_bytes << " commit_ms=" << commit_ms << " opening_ms=" << opening_ms
                  << " commitment_scratch_bytes=" << scratch_bytes
                  << " carry_input_bytes=" << (carry ? (prior.live * prior.group.commitment.input_digit_bits + 7) / 8 : 0)
                  << " sampled_peak_vram_bytes=" << peak.bytes.load() << " proof_bytes=" << output.size << std::endl;
        carry.reset(take_opening_carry(raw));
        carry_prefix = std::move(next_prefix);
    }
    if (input.peek() != EOF || !proof || !payload) throw std::runtime_error("fixture or proof output incomplete");
    cudaStreamDestroy(stream);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
