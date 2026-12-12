#include "arithmetic.cuh"
#include "opening_graph.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace qwen_cuda;
using akita_cuda::OpeningRootGroup;

void require(bool result, const char* message) {
    if (!result) throw std::runtime_error(message);
}

void check(cudaError_t result, const char* message) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(message) + ": " + cudaGetErrorString(result));
}

void check(cublasStatus_t result, const char* message) {
    if (result != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(message) + ": " + cublasGetStatusString(result));
}

std::ifstream read_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("open " + path);
    return file;
}

template<class T> T read(std::istream& in) {
    T result{};
    require(bool(in.read(reinterpret_cast<char*>(&result), sizeof result)), "truncated Qwen input");
    return result;
}

template<class T> std::vector<T> read(std::istream& in, size_t count) {
    std::vector<T> result(count);
    require(bool(in.read(reinterpret_cast<char*>(result.data()), count * sizeof(T))), "truncated Qwen input");
    return result;
}

template<class T> std::vector<T> read_all(const std::string& path) {
    auto file = read_file(path);
    file.seekg(0, std::ios::end);
    const auto bytes = file.tellg();
    require(bytes >= 0 && uint64_t(bytes) % sizeof(T) == 0, "invalid Qwen artifact size");
    file.seekg(0);
    return read<T>(file, size_t(bytes) / sizeof(T));
}

std::vector<int32_t> signed_words(std::istream& in, size_t count) {
    std::vector<int32_t> result(count);
    std::array<int64_t, 2048> block{};
    for (size_t i = 0; i < count; i += block.size()) {
        const size_t n = std::min(block.size(), count - i);
        require(bool(in.read(reinterpret_cast<char*>(block.data()), n * sizeof(int64_t))), "truncated Qwen parameters");
        for (size_t j = 0; j < n; ++j) {
            require(block[j] >= INT32_MIN && block[j] <= INT32_MAX, "Qwen integer outside signed word");
            result[i + j] = int32_t(block[j]);
        }
    }
    return result;
}

struct Memory {
    std::vector<void*> allocations;
    ~Memory() { for (auto p : allocations) cudaFree(p); }

    template<class T> T* allocate(size_t n) {
        allocations.push_back(nullptr);
        T* p{};
        if (n) check(cudaMalloc(&p, n * sizeof(T)), "allocate Qwen device buffer");
        allocations.back() = p;
        return p;
    }

    template<class T> T* upload(const std::vector<T>& v) {
        auto* p = allocate<T>(v.size());
        if (!v.empty())
            check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload Qwen layer");
        return p;
    }
};

struct Device {
    cudaStream_t stream{};
    cublasHandle_t blas{};
    Device() {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create Qwen stream");
        check(cublasCreate(&blas), "create Qwen BLAS");
        check(cublasSetStream(blas, stream), "bind Qwen BLAS stream");
    }
    ~Device() { if (blas) cublasDestroy(blas); if (stream) cudaStreamDestroy(stream); }
};

struct Event {
    cudaEvent_t value{};
    Event() { check(cudaEventCreate(&value), "create timer"); }
    ~Event() { cudaEventDestroy(value); }
};

void save(const std::string& path, const void* device, size_t bytes) {
    std::vector<char> host(bytes);
    check(cudaMemcpy(host.data(), device, bytes, cudaMemcpyDeviceToHost), "read proof result");
    std::ofstream output(path, std::ios::binary);
    require(bool(output.write(host.data(), host.size())), "write proof result");
}

size_t device_used() {
    size_t available{}, total{};
    check(cudaMemGetInfo(&available, &total), "read CUDA memory");
    return total - available;
}

struct Peak {
    std::atomic<bool> stopped{false};
    std::atomic<size_t> bytes{};
    std::thread sample{[&] {
        while (!stopped.load()) {
            size_t free{}, total{};
            if (cudaMemGetInfo(&free, &total) == cudaSuccess)
                bytes.store(std::max(bytes.load(), total - free));
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
        }
    }};
    ~Peak() { stop(); }
    void stop() {
        stopped.store(true);
        if (sample.joinable()) sample.join();
    }
};

} // namespace

using Commitment = std::unique_ptr<akita_cuda::CommitmentPlan, decltype(&akita_cuda::free_commitment)>;
using Carry = std::unique_ptr<akita_cuda::ResidentOpening, decltype(&akita_cuda::free_opening_carry)>;

struct Submission {
    const LayerPlan* layer;
    Event model_start, model_end, opening_start, end;

    explicit Submission(const LayerPlan* layer) : layer(layer) {}
};

struct Pipeline {
    std::string base;
    unsigned count;
    cudaStream_t opening{};
    std::vector<const Submission*> layers;
    std::vector<Commitment> commitments;
    std::vector<Carry> carries;
    double device_ms{};
    size_t peak_vram{};

    Pipeline(std::string directory, unsigned count, bool overlap)
        : base(std::move(directory)), count(count) {
        if (overlap)
            check(cudaStreamCreateWithFlags(&opening, cudaStreamNonBlocking), "create opening stream");
    }

    ~Pipeline() { if (opening) cudaStreamDestroy(opening); }

    void run(cudaStream_t model) {
        const auto fold = opening ? opening : model;
        Peak peak;
        try {
            for (const auto* job : layers) {
                check(cudaEventRecord(job->model_start.value, model), "start model");
                check(launch_layer_model(job->layer, model), "launch model graph");
                check(cudaEventRecord(job->model_end.value, model), "finish model");
                if (opening)
                    check(cudaStreamWaitEvent(fold, job->model_end.value), "wait for opening claims");
                check(cudaEventRecord(job->opening_start.value, fold), "start opening");
                check(launch_layer_opening(job->layer, fold), "launch opening graph");
                check(cudaEventRecord(job->end.value, fold), "finish opening");
            }
            check(cudaEventSynchronize(layers.back()->end.value), "finish proof chain");
        } catch (...) {
            // The captured buffers belong to the callers on the stack.
            cudaStreamSynchronize(model);
            if (opening) cudaStreamSynchronize(opening);
            throw;
        }
        peak.stop();
        peak_vram = peak.bytes.load();
        const auto origin = layers.front()->model_start.value;
        const auto elapsed = [&](cudaEvent_t until) {
            float ms{};
            check(cudaEventElapsedTime(&ms, origin, until), "read pipeline timer");
            return ms;
        };
        device_ms = elapsed(layers.back()->end.value);
        for (size_t i = 0; i < layers.size(); ++i) {
            const auto& job = *layers[i];
            std::cout << "pipeline_layer " << i << " model " << elapsed(job.model_start.value) << ' '
                      << elapsed(job.model_end.value) << " opening " << elapsed(job.opening_start.value)
                      << ' ' << elapsed(job.end.value) << '\n';
        }
    }
};

struct Chain {
    Memory memory;
    uint64_t* matrix{};
    size_t matrix_fields{}, state_size{};
    unsigned tokens{}, hidden{}, activation_bits{};
    std::vector<int32_t*> boundary;
    std::vector<uint64_t*> boundary_fields;
    Commitment commitment{nullptr, akita_cuda::free_commitment};
    Carry carry{nullptr, akita_cuda::free_opening_carry};
    double gpu_ms{};
    size_t peak_vram{};
};

void prove_layer(std::istream& checkpoint, const std::string& dir, const std::string& layout_path,
                 Device& device, Chain* chain, unsigned index, bool carry_only, int argc = 0, char** argv = nullptr,
                 Pipeline* pipeline = nullptr) {
    const bool has_carry = chain && index != 0;
    const auto magic = read<std::array<char, 8>>(checkpoint);
    const bool mlp_q8 = magic == std::array<char, 8>{'Q','W','E','N','3','S','1','4'};
    const bool mixed_windows = magic == std::array<char, 8>{'Q','W','E','N','3','S','1','5'};
    const bool reuse_quotient = mixed_windows || mlp_q8 || magic == std::array<char, 8>{'Q','W','E','N','3','S','1','3'};
    const bool compact = reuse_quotient || magic == std::array<char, 8>{'Q','W','E','N','3','S','1','2'};
    require(compact || magic == std::array<char, 8>{'Q','W','E','N','3','S','1','1'},
            "invalid Qwen checkpoint stream");
    const auto sizes = read<int64_t>(checkpoint, 12);
    const int64_t gated_bits = compact ? read<int64_t>(checkpoint) : 30;
    require(gated_bits >= 2 && gated_bits <= 30, "unsupported gated output width");
    const auto dim = [&](unsigned i, unsigned limit) {
        require(sizes[i] > 0 && uint64_t(sizes[i]) <= limit, "unsupported Qwen shape");
        return unsigned(sizes[i]);
    };
    const unsigned t = dim(0, 65535), hidden = dim(1, 8192), heads = dim(2, 256), kv = dim(3, 256),
        width = dim(4, 8192), middle = dim(5, 8192), activation = dim(6, 24), weight = dim(7, 30),
        gq = dim(10, 30), gk = dim(11, 30);
    const size_t state = size_t(t) * hidden, q = size_t(t) * heads * width,
        k = size_t(t) * kv * width, ff = size_t(t) * middle;
    require(width % 2 == 0 && heads % kv == 0 && sizes[8] > 0 && sizes[9] >= 0 && sizes[9] <= 32,
            "invalid Qwen attention metadata");
    std::vector<unsigned> windows;
    if (mixed_windows) {
        for (auto value : read<int64_t>(checkpoint, heads)) {
            require(value >= 0 && value <= 65535 &&
                    (windows.size() % (heads / kv) == 0 || windows.back() == unsigned(value)),
                    "invalid Qwen attention window");
            windows.push_back(unsigned(value));
        }
    }
    const auto cos = signed_words(checkpoint, size_t(t) * width / 2);
    const auto sin = signed_words(checkpoint, size_t(t) * width / 2);
    auto exp = signed_words(checkpoint, 4096);
    while (!exp.empty() && !exp.back()) exp.pop_back();
    require(!exp.empty(), "empty Qwen exponent table");
    exp.push_back(0);
    const unsigned exponent_limbs = std::all_of(exp.begin(), exp.end(), [](int32_t value) {
        return value >= 0 && value <= 127;
    }) && !std::getenv("QWEN_GPU_TWO_LIMB_EXPONENT") ? 1 : 2;
    const auto silu = signed_words(checkpoint, compact ? 513 : 32769);
    const auto tile_rows = [t](const char* name) {
        const char* value = std::getenv(name);
        char* end = nullptr;
        const auto rows = value ? std::strtoul(value, &end, 10) : 32ul;
        require(rows > 0 && rows <= 1024 && (!value || !*end), "invalid CUDA forward tile size");
        return std::min(t, unsigned(rows));
    };
    // The pack kernels reject unrepresentable values before a proof can be accepted.
    const auto qkv_limbs = std::getenv("QWEN_GPU_QKV3") ? 3u : std::max(3u, activation / 8 + 1);
    const auto weight_limbs = std::getenv("QWEN_GPU_WEIGHT2") ? 2u : weight / 8 + 1;
    const ForwardShape shape{{t, heads, kv, width, tile_rows("QWEN_GPU_ATTN_ROWS"), activation, qkv_limbs,
        unsigned(sizes[9]), unsigned(exp.size()), exponent_limbs, reuse_quotient, windows.empty() ? nullptr : windows.data()}, hidden, middle, weight, weight_limbs, gq, gk, tile_rows("QWEN_GPU_PROJ_ROWS"), uint64_t(sizes[8]), compact, unsigned(gated_bits), mlp_q8};
    const size_t weight_count = size_t(2 * heads * width + 2 * kv * width + 3 * middle) * hidden + 2 * (hidden + width);
    if (chain) {
        if (index == 0) {
            chain->state_size = state;
            chain->tokens = t;
            chain->hidden = hidden;
            const unsigned count = pipeline ? pipeline->count + 1 : 2;
            for (unsigned i = 0; i < count; ++i) {
                chain->boundary.push_back(chain->memory.allocate<int32_t>(state));
                chain->boundary_fields.push_back(chain->memory.allocate<uint64_t>(state));
            }
        } else {
            require(t == chain->tokens && hidden == chain->hidden && state == chain->state_size &&
                    chain->commitment && chain->carry, "incompatible Qwen layer boundary");
        }
    }
    Memory memory;
    const size_t baseline_memory = device_used();
    size_t last_memory = baseline_memory;
    const auto snapshot = [&](const char* tag) {
        const size_t current = device_used();
        std::cout << "vram " << tag << " used_bytes=" << current << " delta_bytes="
                  << int64_t(current) - int64_t(last_memory) << std::endl;
        last_memory = current;
    };
    snapshot("baseline");
    const auto stream = device.stream;
    auto* valid = memory.upload(std::vector<unsigned>{1});
    ForwardInput input{};
    const unsigned input_slot = pipeline ? index : index % 2;
    const unsigned output_slot = pipeline ? index + 1 : (index + 1) % 2;
    // Keep the incoming commitment and carry alive while later plans are built.
    if (has_carry && pipeline) {
        pipeline->commitments.push_back(std::move(chain->commitment));
        pipeline->carries.push_back(std::move(chain->carry));
    }
    const auto* input_commitment = has_carry
        ? (pipeline ? pipeline->commitments.back().get() : chain->commitment.get()) : nullptr;
    const auto* input_carry = has_carry
        ? (pipeline ? pipeline->carries.back().get() : chain->carry.get()) : nullptr;
    auto* hidden_input = chain ? chain->boundary[input_slot] : nullptr;
    if (!has_carry) {
        const auto host = signed_words(checkpoint, state);
        if (chain) check(cudaMemcpy(hidden_input, host.data(), state * sizeof(int32_t), cudaMemcpyHostToDevice),
                         "upload first hidden state");
        else hidden_input = memory.upload(host);
    }
    input.hidden = hidden_input;
    input.cosine = memory.upload(cos);
    input.sine = memory.upload(sin);
    input.exponent = memory.upload(exp);
    input.silu = memory.upload(silu);
    auto* weights = memory.upload(signed_words(checkpoint, weight_count));
    if (!chain) require(checkpoint.peek() == std::istream::traits_type::eof(), "extra data after first layer");
    size_t next = 0;
    for (unsigned i = 0; i < 7; ++i) {
        const auto projection = forward_projection_shape(shape, i);
        const size_t bytes = projection_weight_bytes(projection);
        require(bytes != 0, "unsupported Qwen projection shape");
        auto* packed = memory.allocate<int8_t>(bytes);
        check(record_projection_weights(projection, weights + next, packed, valid, stream), "pack Qwen weight");
        input.weight[i] = packed;
        next += size_t(projection.input) * projection.output;
    }
    for (unsigned i = 0; i < 4; ++i) {
        input.gain[i] = weights + next;
        next += i == 0 || i == 3 ? hidden : width;
    }
    require(next == weight_count, "incorrect Qwen weight geometry");

    const bool check_input_range = !has_carry || chain->activation_bits > activation;
    if (chain) chain->activation_bits = activation;
    NativeDigits native{};
    {
        auto file = read_file(dir + "/selectors");
        require(read_native_digits(file, shape, nullptr, 0, native), "parse native Qwen selector layout");
        require(native.forward.input.bits == (check_input_range ? activation : 0),
                "native Qwen input range differs from chain policy");
    }
    auto* keys = memory.allocate<uint8_t>(native.rows);
    {
        auto file = read_file(dir + "/selectors");
        require(read_native_digits(file, shape, keys, native.rows, native), "bind native Qwen selector layout");
    }
    auto* rows = memory.upload(native.attention);
    ForwardTrace trace{memory.allocate<int32_t>(state), memory.allocate<int32_t>(q), memory.allocate<int32_t>(k),
        memory.allocate<int32_t>(k), memory.allocate<int32_t>(q), memory.allocate<int32_t>(state),
        memory.allocate<int32_t>(state), memory.allocate<int32_t>(state), memory.allocate<int32_t>(ff),
        memory.allocate<int32_t>(ff), memory.allocate<int32_t>(ff), chain ? chain->boundary[output_slot] : memory.allocate<int32_t>(state),
        memory.allocate<int64_t>(native.score_rows), rows, valid,
        memory.allocate<int64_t>(size_t(heads) * t), memory.allocate<uint16_t>(size_t(heads) * t)};

    snapshot("weights_and_trace");
    akita_cuda::OpeningLayout layout{};
    auto layout_file = read_file(layout_path);
    require(akita_cuda::read_opening_layout(layout_file, layout) && !layout.levels.empty(), "parse Akita CUDA layout");
    auto commitments = read_file(dir + "/commitments");
    require(read<std::array<char, 8>>(commitments) == std::array<char, 8>{'Q','W','1','7','C','O','M','1'},
            "invalid Qwen commitment metadata");
    const size_t count = read<uint64_t>(commitments);
    require(count >= 4 && count + unsigned(has_carry) == layout.levels.front().groups.size() &&
            count <= 65535, "wrong Akita group count");
    std::vector<OpeningRootGroup> group_claims;
    std::vector<unsigned> variables, fresh(count);
    std::vector<size_t> offsets, payload_counts;
    constexpr unsigned weights_group = 1;
    std::iota(fresh.begin(), fresh.end(), 0u);
    fresh.erase(fresh.begin() + weights_group);
    if (has_carry) fresh.erase(fresh.begin());
    for (size_t i = 0; i < count; ++i) {
        offsets.push_back(read<uint64_t>(commitments));
        payload_counts.push_back(read<uint64_t>(commitments));
        const auto prefix = read<uint8_t>(commitments, read<uint64_t>(commitments));
        const auto vars = layout.levels.front().groups[i + unsigned(has_carry)].source_variables;
        variables.push_back(vars);
        auto* point = memory.allocate<Ext>(vars + 1);
        group_claims.push_back({nullptr, {}, point, point + vars, memory.upload(prefix), unsigned(prefix.size())});
    }

    const NativeSources sources{input.hidden, weights, trace.output,
        chain ? chain->boundary_fields[input_slot] : memory.allocate<uint64_t>(state),
        memory.allocate<uint64_t>(weight_count),
        chain ? chain->boundary_fields[output_slot] : memory.allocate<uint64_t>(state),
        state, weight_count, keys, native.rows};
    if (has_carry) group_claims[0].commitment = akita_cuda::commitment_view(input_commitment);
    for (const auto source : native.derived_source) {
        if (source == 1 && !trace.raw_query) trace.raw_query = memory.allocate<int32_t>(q);
        if (source == 2 && !trace.raw_key) trace.raw_key = memory.allocate<int32_t>(k);
    }
    const ArithmeticSources operands{{input.hidden, weights, trace.output}, {state, weight_count, state}, keys, &native,
        {trace.raw_query, trace.raw_key, trace.value, trace.attention_output, trace.gate, trace.up, trace.output}};
    std::vector<LayerGroup> group_sources;
    check(bind_native_sources(group_sources, layout, sources, group_claims.data(), unsigned(count), has_carry), "bind Qwen PCS sources");
    const auto host_matrix = chain ? std::vector<uint64_t>{} : read_all<uint64_t>(dir + "/matrix");
    auto* matrix = chain ? chain->matrix : memory.upload(host_matrix);
    const size_t matrix_fields = chain ? chain->matrix_fields : host_matrix.size();
    snapshot("pcs_input_and_setup");
    LayerPcs* raw_pcs{};
    check(prepare_layer_pcs(&raw_pcs, layout, group_sources.data(), unsigned(count), has_carry, matrix, matrix_fields, stream),
          "prepare Qwen commitments");
    std::unique_ptr<LayerPcs, decltype(&free_layer_pcs)> pcs(raw_pcs, free_layer_pcs);
    snapshot("root_commitment_plans");
    const auto binding = read_all<uint64_t>(dir + "/binding");
    require(binding.size() == 6 + 4 * count && binding[4] == 3 && binding[5] == count - 3,
            "invalid compact Qwen binding");
    std::vector<StatementDigest> digests(count);
    for (size_t i = 0; i < count; ++i) {
        // Akita opens the output last. The transcript places it before the selectors.
        const size_t statement_index = i + 1 == count ? 2 : i >= 2 ? i + 1 : i;
        require(offsets[i] == 48 + 32 * statement_index, "invalid statement digest slot");
        check(layer_statement_digest(pcs.get(), unsigned(i), offsets[i], &digests[i]), "bind model commitment digest");
        require(digests[i].field_count == payload_counts[i], "commitment layout and profile disagree");
    }

    const auto public_words = read_all<uint64_t>(dir + "/model-preamble");
    auto* initial = memory.upload(std::vector<akita_cuda::Duplex>{akita_cuda::Duplex{{}, 0, 17}});
    auto* channel = memory.allocate<akita_cuda::Duplex>(1);
    check(record_statement(initial, memory.upload(public_words), public_words.size(), nullptr, 0, stream),
          "initialize model transcript");
    const LayerStatement statement{channel, initial, memory.upload(binding), binding.size(), memory.upload(digests), unsigned(count)};
    const auto session_id = chain ? std::vector<uint64_t>{} : read_all<uint64_t>(dir + "/opening-session-id");
    require(chain || session_id.size() == 4, "invalid standalone Akita session id");
    auto* opening_session = chain ? nullptr : memory.allocate<akita_cuda::Duplex>(1);
    const auto preamble = read_all<uint64_t>(dir + "/opening-preamble");
    akita_cuda::OpeningInput request{};
    request.previous = opening_session;
    const auto prior = has_carry ? akita_cuda::opening_carry(*input_carry) : akita_cuda::OpeningCarry{};
    request.carry = has_carry ? &prior : nullptr;
    request.carry_only = carry_only;
    if (carry_only) {
        const auto prefix = read_all<uint8_t>(dir + "/carry-prefix");
        require(!prefix.empty() && prefix.size() <= UINT32_MAX, "invalid carry commitment prefix");
        request.successor_digest_prefix = chain->memory.upload(prefix);
        request.successor_digest_prefix_bytes = unsigned(prefix.size());
    }
    request.profile = std::getenv("QWEN_GPU_PROFILE_OPENING") != nullptr;
    request.preamble = preamble.data();
    request.preamble_words = unsigned(preamble.size());
    snapshot("public_binding");
    akita_cuda::OpeningPlan* raw_opening{};
    check(build_layer_opening(&raw_opening, pcs.get(), layout, request, stream), "prepare Akita opening");
    std::unique_ptr<akita_cuda::OpeningPlan, decltype(&akita_cuda::free_opening)> opening(raw_opening, akita_cuda::free_opening);

    snapshot("akita_opening_plan");
    ArithmeticPlan* raw_arithmetic{};
    auto arithmetic_file = read_file(dir + "/arithmetic");
    check(prepare_arithmetic(&raw_arithmetic, arithmetic_file, operands, channel, valid), "prepare arithmetic sumcheck");
    std::unique_ptr<ArithmeticPlan, decltype(&free_arithmetic)> arithmetic(raw_arithmetic, free_arithmetic);
    auto projection_file = read_file(dir + "/projections");
    check(prepare_projections(arithmetic.get(), projection_file, operands), "prepare projection sumcheck");
    NonlinearPlan* raw_nonlinear{};
    auto nonlinear_file = read_file(dir + "/nonlinear");
    check(prepare_nonlinear(&raw_nonlinear, arithmetic.get(), nonlinear_file, operands, shape, input, trace),
          "prepare nonlinear reductions");
    std::unique_ptr<NonlinearPlan, decltype(&free_nonlinear)> nonlinear(raw_nonlinear, free_nonlinear);

    const size_t initial_bytes = arithmetic_proof_bytes(arithmetic.get()) + projection_proof_bytes(arithmetic.get()) +
        shifted_score_proof_bytes(nonlinear.get()) + attention_proof_bytes(nonlinear.get()) +
        exponent_lookup_proof_bytes(nonlinear.get()) + silu_proof_bytes(nonlinear.get());
    // One field message can yield at most sixteen digit field messages.
    const size_t reduction_capacity = 17 * initial_bytes + 48 * std::accumulate(variables.begin(), variables.end(), size_t{0}) + 32 * count;
    auto* reductions = memory.allocate<uint8_t>(reduction_capacity);
    uint8_t* proof = reductions;
    std::vector<LayerStep> steps;
    std::vector<unsigned> ends;
    std::vector<size_t> reduction_offsets;
    std::vector<const char*> phases;
    const auto phase = [&](const char* name) {
        ends.push_back(unsigned(steps.size()));
        reduction_offsets.push_back(size_t(proof - reductions));
        phases.push_back(name);
    };
    std::vector<ModelClaim> claims;
    std::vector<ShoutClaim> lookups;
    check(append_arithmetic(arithmetic.get(), proof, steps, claims), "record arithmetic plan");
    proof += arithmetic_proof_bytes(arithmetic.get());
    phase("arithmetic_sumcheck");
    check(append_projections(arithmetic.get(), proof, steps, claims), "record projection plan");
    phase("projection_sumcheck");
    check(append_shifted_scores(nonlinear.get(), proof, steps, claims), "record exponent, maximum and score plan");
    phase("exponent_maximum_score");
    check(append_attention(nonlinear.get(), proof, steps, claims), "record Attention plan");
    phase("attention_division");
    check(append_exponent_lookup(nonlinear.get(), proof, steps, claims, lookups), "record exponent lookup plan");
    phase("exponent_lookup");
    check(append_silu(nonlinear.get(), proof, steps, claims, lookups), "record SiLU plan");
    phase("silu_lookup");
    auto* virtual_begin = proof;
    check(append_virtual_projections(arithmetic.get(), proof, steps, claims), "record virtual projection claims");
    if (proof != virtual_begin) phase("virtual_projections");
    require(size_t(proof - reductions) == initial_bytes, "incorrect model reduction byte count");
    check(append_output_digits(arithmetic.get(), operands, proof, steps, claims), "route internal digits to Shout");
    phase("digit_evaluations");
    const auto shout_phase = phases.size();
    auto* shout_stamps = std::getenv("QWEN_GPU_PROFILE_SHOUT") ? memory.allocate<uint64_t>(3 * (count - 3) + 3) : nullptr;
    check(append_shout(arithmetic.get(), operands, group_claims.data() + 2, variables.data() + 2,
                       unsigned(count - 3), native.score_rows, native.exponent_chunks, lookups,
                       proof, steps, claims, shout_stamps), "record Shout plan");
    phase("shout");
    const OpeningRootGroup dense[]{group_claims[0], group_claims[1], group_claims.back()};
    const unsigned dense_vars[]{variables[0], variables[1], variables.back()};
    check(append_dense_openings(arithmetic.get(), sources, dense, dense_vars, proof, steps, claims), "record dense opening plan");
    phase("dense_evaluations");
    const size_t reduction_bytes = proof - reductions;
    require(reduction_bytes <= reduction_capacity, "proof exceeds allocated space");

    const auto* opening_graph = akita_cuda::opening_graph(opening.get());
    const size_t capacity = chain ? 0 : 16 + reduction_bytes + akita_cuda::opening_capacity(opening_graph);
    auto* output = memory.allocate<uint8_t>(capacity);
    auto* wire_records = memory.allocate<akita_cuda::OpeningWireRecords>(chain ? 0 : 1);
    const auto* records = chain ? akita_cuda::opening_records(opening_graph) : wire_records;
    const LayerProof wire{memory.upload(session_id), opening_session, reductions, reduction_bytes, output, capacity,
        wire_records};
    auto* checkpoints = std::getenv("QWEN_GPU_DIAGNOSTICS") ? memory.allocate<unsigned>(steps.size() + 1) : nullptr;
    auto* stamps = memory.allocate<uint64_t>(7 + phases.size());
    auto* commit_stamps = std::getenv("QWEN_GPU_PROFILE_COMMIT") ? memory.allocate<uint64_t>(2 * fresh.size()) : nullptr;
    const LayerTiming timings{stamps, ends.data(), unsigned(ends.size()), commit_stamps,
        chain ? nullptr : reduction_offsets.data()};
    snapshot("model_reduction_plan");
    const bool stage_commitments = std::getenv("QWEN_GPU_COMMIT_AFTER_FORWARD") == nullptr;
    if (std::getenv("QWEN_GPU_PROFILE_DOWN"))
        trace.down_projection_stamps = memory.allocate<uint64_t>(2);
    const LayerInput job{device.blas, shape, input, trace, &native.forward, pcs.get(), fresh.data(), unsigned(fresh.size()), {},
        statement, steps.data(), unsigned(steps.size()), opening.get(), wire, checkpoints, timings,
        keys, stage_commitments ? native.writes.data() : nullptr, stage_commitments ? native.writes.size() : 0};
    const size_t workspace_bytes = layer_workspace_bytes(job);
    require(workspace_bytes != 0, "invalid CUDA layer workspace");
    auto commit_scratch = layer_commitment_workspace(pcs.get(), weights_group);
    const size_t input_bytes = (commit_scratch.input_words * sizeof(uint32_t) + 255) & ~size_t{255};
    const size_t weight_scratch = input_bytes + commit_scratch.product_words * sizeof(uint32_t);
    auto* workspace = memory.allocate<uint8_t>(std::max(workspace_bytes, weight_scratch));
    snapshot("shared_cuda_arena");
    commit_scratch.inputs = reinterpret_cast<uint32_t*>(workspace);
    commit_scratch.products = reinterpret_cast<uint32_t*>(workspace + input_bytes);
    Event setup_start, setup_end;
    check(cudaEventRecord(setup_start.value, stream), "start model weight commitment timer");
    check(record_layer_commitment(pcs.get(), weights_group, commit_scratch, stream), "commit model weights");
    check(cudaEventRecord(setup_end.value, stream), "end model weight commitment timer");
    check(cudaEventSynchronize(setup_end.value), "finish model setup");
    unsigned setup_valid{};
    check(cudaMemcpy(&setup_valid, valid, sizeof setup_valid, cudaMemcpyDeviceToHost), "read model setup status");
    require(setup_valid != 0, "invalid model weights");
    float setup_ms{};
    check(cudaEventElapsedTime(&setup_ms, setup_start.value, setup_end.value), "read model weight commitment timer");
    std::cout << "setup_ms weight_commit " << setup_ms << '\n';
    const auto& weight_digest = digests[weights_group];
    save(dir + "/model-weight.commitment", weight_digest.fields, weight_digest.field_count * sizeof(uint64_t));
    std::cout << "scratch forward bytes=" << forward_workspace_bytes(shape) << '\n';
    std::cout << "scratch commit bytes=" << (commit_scratch.input_words + commit_scratch.product_words) * 4 << '\n';
    size_t previous = 0;
    for (size_t i = 0; i < ends.size(); ++i) {
        size_t peak = 0;
        for (auto j = previous; j < ends[i]; ++j) peak = std::max(peak, layer_step_workspace_bytes(steps[j]));
        std::cout << "scratch " << phases[i] << " bytes=" << peak << '\n';
        previous = ends[i];
    }
    std::cout << std::flush;
    LayerPlan* raw{};
    check(prepare_layer(&raw, job, workspace, workspace_bytes, stream), "capture complete Qwen layer graph");
    std::unique_ptr<LayerPlan, decltype(&free_layer)> layer(raw, free_layer);
    snapshot("captured_graphs");
    const auto prove = [&](const std::string& destination, const Submission* submitted) {
        float ms{};
        size_t sampled_peak = pipeline ? pipeline->peak_vram : 0;
        if (submitted) {
            check(cudaEventElapsedTime(&ms, submitted->model_start.value, submitted->end.value), "read proof timer");
        } else {
            Peak peak;
            Event start, end;
            check(cudaEventRecord(start.value, stream), "start proof timer");
            check(launch_layer(layer.get(), stream), "launch complete Qwen proof");
            check(cudaEventRecord(end.value, stream), "end proof timer");
            check(cudaEventSynchronize(end.value), "wait for CUDA proof");
            check(cudaEventElapsedTime(&ms, start.value, end.value), "read proof timer");
            peak.stop();
            sampled_peak = peak.bytes.load();
        }
        snapshot("completed");
        const auto memory_peak = std::max(last_memory, sampled_peak);
        std::cout << "peak_vram_bytes=" << memory_peak << " baseline_bytes=" << baseline_memory
                  << " peak_increment_bytes=" << memory_peak - baseline_memory << '\n';
        std::vector<uint64_t> stamps_host(7 + phases.size());
        check(cudaMemcpy(stamps_host.data(), stamps, stamps_host.size() * 8, cudaMemcpyDeviceToHost), "read layer timings");
        std::vector<const char*> labels{"forward", "commit", "public_statement"};
        labels.insert(labels.end(), phases.begin(), phases.end());
        labels.insert(labels.end(), {"opening_session", "akita_opening", "proof_assembly"});
        for (size_t i = 0; i < labels.size(); ++i)
            std::cout << "stage_ms " << labels[i] << ' ' << double(stamps_host[i + 1] - stamps_host[i]) / 1e6 << '\n';
        if (trace.down_projection_stamps) {
            std::array<uint64_t, 2> times{};
            check(cudaMemcpy(times.data(), trace.down_projection_stamps, sizeof(times), cudaMemcpyDeviceToHost),
                  "read down projection timings");
            std::cout << "stage_ms down_projection_forward " << double(times[1] - times[0]) / 1e6 << '\n';
        }
        if (commit_stamps) {
            std::vector<uint64_t> times(2 * fresh.size());
            check(cudaMemcpy(times.data(), commit_stamps, times.size() * 8, cudaMemcpyDeviceToHost),
                  "read commitment timings");
            for (size_t i = 0; i < fresh.size(); ++i)
                std::cout << "commit_group_ms " << fresh[i] << " start "
                          << double(times[2 * i] - stamps_host[0]) / 1e6
                          << " duration " << double(times[2 * i + 1] - times[2 * i]) / 1e6 << '\n';
        }
        if (shout_stamps) {
            std::vector<uint64_t> times(3 * (count - 3) + 3);
            check(cudaMemcpy(times.data(), shout_stamps, times.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost),
                  "read Shout timings");
            const size_t coefficient = 3 * (count - 3);
            std::cout << "shout_coefficient_ms " << double(times[coefficient + 2] - times[coefficient]) / 1e6 << '\n'
                      << "shout_numeric_coefficient_ms " << double(times[coefficient + 1] - times[coefficient]) / 1e6 << '\n'
                      << "shout_lookup_coefficient_ms " << double(times[coefficient + 2] - times[coefficient + 1]) / 1e6 << '\n';
            uint64_t measured = 0;
            for (size_t i = 0; i < coefficient; i += 3) {
                std::cout << "shout_shard_ms " << i / 3 << " address_rounds " << double(times[i + 1] - times[i]) / 1e6
                          << " row_rounds " << double(times[i + 2] - times[i + 1]) / 1e6 << '\n';
                measured += times[i + 2] - times[i];
            }
            const uint64_t total = stamps_host[shout_phase + 4] - stamps_host[shout_phase + 3];
            std::cout << "shout_other_ms " << double(total - measured) / 1e6 << '\n';
        }
        if (request.profile) {
            std::vector<akita_cuda::OpeningLevelTiming> levels(carry_only ? 1 : layout.levels.size());
            akita_cuda::OpeningTailTiming tail{};
            check(akita_cuda::read_opening_timing(akita_cuda::opening_graph(opening.get()),
                                                 levels.data(), levels.size(), tail), "read Akita opening timings");
            for (size_t i = 0; i < levels.size(); ++i) {
                const auto& t = levels[i];
                std::cout << "akita_level_ns " << i << ' ' << t.begin << ' ' << t.preparation << ' '
                          << t.commitment << ' ' << t.payload << ' ' << t.search << ' ' << t.fold.witness << ' '
                          << t.fold.commitment << ' ' << t.fold.challenges << ' ' << t.fold.binding << ' '
                          << t.fold.prefix.begin << ' ' << t.fold.prefix.first << ' ' << t.fold.prefix.second << ' '
                          << t.fold.prefix.third << ' ' << t.end << '\n';
            }
            if (!carry_only)
                std::cout << "akita_tail_ns " << tail.begin << ' ' << tail.rows << ' ' << tail.search << ' '
                          << tail.response << ' ' << tail.wire << '\n';
        }
        std::cout << std::flush;

        akita_cuda::OpeningWireRecords completed{};
        check(cudaMemcpy(&completed, records, sizeof completed, cudaMemcpyDeviceToHost), "read completed proof status");
        unsigned model_valid{};
        check(cudaMemcpy(&model_valid, valid, sizeof model_valid, cudaMemcpyDeviceToHost), "read model proof status");
        if (!completed.success) {
            std::cerr << "model_valid=" << model_valid << " elapsed_ms=" << ms << '\n';
            if (checkpoints) {
                std::vector<unsigned> history(steps.size() + 1);
                check(cudaMemcpy(history.data(), checkpoints, history.size() * sizeof(unsigned), cudaMemcpyDeviceToHost),
                      "read model diagnostic status");
                const auto bad = std::find(history.begin(), history.end(), 0);
                if (bad == history.begin()) std::cerr << "first failure: forward\n";
                else if (bad != history.end()) {
                    const size_t i = size_t(bad - history.begin()) - 1;
                    std::cerr << "first failure: step=" << i << " kind=" << steps[i].index() << '\n';
                }
            }
            for (unsigned i = 0; i < (carry_only ? 1 : layout.levels.size()); ++i) {
                akita_cuda::OpeningLevelStatus status{};
                check(akita_cuda::read_opening_level_status(akita_cuda::opening_graph(opening.get()), i, status),
                      "read Akita opening status");
                std::cerr << "fold=" << i << " payload=" << status.payload << " search=" << status.fold_search
                          << " binding=" << status.binding << " stage1=" << status.stage1 << " stage2=" << status.stage2 << '\n';
            }
            throw std::runtime_error("CUDA layer proof did not complete");
        }
        if (chain) {
            require(model_valid != 0, "CUDA layer reduction failed");
            save(destination + "/reductions", reductions, reduction_bytes);
            save(destination + "/opening", akita_cuda::opening_bytes(opening_graph), completed.size);
            chain->gpu_ms += ms;
            chain->peak_vram = std::max(chain->peak_vram, memory_peak);
        } else save(destination + "/proof", output, completed.size);
        std::ofstream payload(destination + "/payload", std::ios::binary);
        for (const auto& digest : digests) {
            std::vector<uint64_t> host(digest.field_count);
            check(cudaMemcpy(host.data(), digest.fields, host.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost),
                  "read public commitment payload");
            payload.write(reinterpret_cast<char*>(host.data()), host.size() * sizeof(uint64_t));
        }
        payload.flush();
        require(bool(payload), "write public commitment payload");
        std::cout << "tokens=" << t << " gpu_ms=" << ms << " reduction_bytes=" << reduction_bytes
                  << " proof_bytes=" << completed.size << " shared_workspace_bytes=" << workspace_bytes << '\n';
    };
    const auto handoff = [&] {
        chain->carry.reset(akita_cuda::take_opening_carry(opening.get()));
        chain->commitment.reset(take_layer_commitment(pcs.get(), unsigned(count - 1)));
        require(chain->carry && chain->commitment, "missing next-layer CUDA state");
    };
    if (pipeline) {
        Submission submission{layer.get()};
        pipeline->layers.push_back(&submission);
        if (carry_only) {
            handoff();
            const auto next = pipeline->base + "/" + std::to_string(index + 1);
            prove_layer(checkpoint, next, next + "/layout", device, chain, index + 1,
                        index + 2 < pipeline->count, 0, nullptr, pipeline);
        } else {
            pipeline->run(stream);
        }
        std::cout << "layer=" << index << '\n';
        prove(dir, &submission);
        pipeline->layers.pop_back();
        return;
    }
    prove(dir, nullptr);
    if (carry_only) handoff();
    for (int i = 4; i < argc; i += 2) {
        auto file = read_file(argv[i]);
        const auto hidden = signed_words(file, state);
        require(file.peek() == std::istream::traits_type::eof(), "extra data after hidden input");
        check(cudaMemcpy(hidden_input, hidden.data(), hidden.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
              "upload fresh hidden input");
        prove(argv[i + 1], nullptr);
    }
}

int main(int argc, char** argv) try {
    if (argc == 5 && std::string(argv[1]) == "--chain") {
        const unsigned count = std::stoul(argv[4]);
        require(count >= 1 && count <= 5, "expected one to five checkpoint layers");
        const auto begin = std::chrono::steady_clock::now();
        Device device;
        Chain chain;
        auto checkpoint = read_file(argv[2]);
        const std::string base = argv[3];
        const auto matrix = read_all<uint64_t>(base + "/matrix");
        chain.matrix = chain.memory.upload(matrix);
        chain.matrix_fields = matrix.size();
        const auto* schedule = std::getenv("QWEN_GPU_CHAIN_SCHEDULE");
        double pipeline_ms{};
        if (schedule) {
            const std::string mode(schedule);
            require(mode == "serial" || mode == "overlap", "invalid Qwen GPU chain schedule");
            Pipeline pipeline(base, count, mode == "overlap");
            const auto dir = base + "/0";
            prove_layer(checkpoint, dir, dir + "/layout", device, &chain, 0, count > 1, 0, nullptr, &pipeline);
            pipeline_ms = pipeline.device_ms;
        } else {
            for (unsigned i = 0; i < count; ++i) {
                const auto dir = base + "/" + std::to_string(i);
                std::cout << "layer=" << i << std::endl;
                prove_layer(checkpoint, dir, dir + "/layout", device, &chain, i, i + 1 < count);
            }
        }
        require(checkpoint.peek() == std::istream::traits_type::eof(), "extra data after final layer");
        std::cout << "layers=" << count
                  << " selector_commit_start=" << (std::getenv("QWEN_GPU_COMMIT_AFTER_FORWARD") ? "after_forward" : "as_ready")
                  << " chain_schedule=" << (schedule ? schedule : "streaming_serial")
                  << " accumulated_device_ms=" << chain.gpu_ms
                  << " critical_device_ms=" << (schedule ? pipeline_ms : chain.gpu_ms)
                  << " peak_vram_bytes=" << chain.peak_vram << " elapsed_ms=" << std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - begin).count() << '\n';
    } else {
        require(argc >= 4 && (argc - 4) % 2 == 0,
                "expected CHECKPOINT_INPUT CUDA_PUBLIC_DIR CUDA_AKITA_LAYOUT [HIDDEN_INPUT OUTPUT_DIR]...");
        auto checkpoint = read_file(argv[1]);
        Device device;
        prove_layer(checkpoint, argv[2], argv[3], device, nullptr, 0, false, argc, argv);
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
