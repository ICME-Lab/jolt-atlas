#include "stage3.cuh"
#include "scheduled_stage3.cuh"
#include "duplex.cuh"
#include "fold_prefix.cuh"
#include "kernel_common.cuh"
#include "proof_wire.cuh"
#include "workspace.cuh"

#include <new>

namespace akita_cuda {
namespace {

constexpr unsigned threads = 256, max_blocks = 1024, window_bits = 8;

struct Product {
    Ext value, weight;
};

struct Polynomial {
    Ext constant, at_one, quadratic;

    __device__ Polynomial operator+(Polynomial rhs) const {
        return {constant + rhs.constant, at_one + rhs.at_one, quadratic + rhs.quadratic};
    }
};

struct State {
    Duplex transcript;
    Ext claim, challenge;
    unsigned valid, bad_recipe;
};

struct Slot {
    const uint64_t* words;
    unsigned count;
};

unsigned grid(size_t n) {
    return unsigned(std::min<size_t>(max_blocks, (n + threads - 1) / threads));
}

__device__ Ext warp_sum(Ext value) {
    return {warp_field_sum(0xffffffff, value.c0), warp_field_sum(0xffffffff, value.c1)};
}

__device__ Polynomial block_sum(Polynomial sum, Polynomial* warps) {
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    sum = {warp_sum(sum.constant), warp_sum(sum.at_one), warp_sum(sum.quadratic)};
    if (lane == 0) warps[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = lane < threads / 32 ? warps[lane] : Polynomial{};
        sum = {warp_sum(sum.constant), warp_sum(sum.at_one), warp_sum(sum.quadratic)};
    }
    return sum;
}

__device__ Product bind(Product a, Product b, Ext r) {
    return {fold(a.value, b.value, r), fold(a.weight, b.weight, r)};
}

__device__ Polynomial product(Product a, Product b) {
    const Ext dv = b.value - a.value, dw = b.weight - a.weight;
    return {a.value * a.weight, b.value * b.weight, dv * dw};
}

__device__ void absorb_extension(DuplexWarp& transcript, Ext value) {
    transcript.absorb_words(threadIdx.x == 0 ? value.c0 : value.c1, 2);
}

__device__ void bind_input(DuplexWarp& transcript, State* state, Stage3Records* output,
                           Ext claim, Slot slot) {
    for (unsigned i = 0; i < slot.count; i += 32) {
        const unsigned count = min(32u, slot.count - i);
        transcript.absorb_words(threadIdx.x < count ? slot.words[i + threadIdx.x] : 0, count);
    }
    claim = {lane_word(claim.c0, 0), lane_word(claim.c1, 0)};
    absorb_extension(transcript, claim);  // Stage 3 proof atom
    absorb_extension(transcript, claim);  // Public sumcheck input binding
    if (threadIdx.x == 0) {
        state->claim = claim;
        output->input_claim = claim;
    }
}

__device__ void emit(Polynomial sum, State* state, Stage3Records* output,
                     unsigned round, Slot slot) {
    DuplexWarp transcript(state->transcript);
    const Ext input_claim = sum.constant + sum.at_one;
    if (round == 0) bind_input(transcript, state, output, input_claim, slot);
    const unsigned lane = threadIdx.x;
    const uint64_t constant0 = lane_word(sum.constant.c0, 0);
    const uint64_t constant1 = lane_word(sum.constant.c1, 0);
    const uint64_t quadratic0 = lane_word(sum.quadratic.c0, 0);
    const uint64_t quadratic1 = lane_word(sum.quadratic.c1, 0);
    const uint64_t words[] = {constant0, constant1, quadratic0, quadratic1};
    transcript.absorb_words(words[lane & 3], 4);
    Ext challenge;
    const bool accepted = transcript.challenge(challenge);
    transcript.store(state->transcript);
    if (lane == 0) {
        const Ext check = state->claim - input_claim;
        if (round && (check.c0 || check.c1)) state->valid = 0;
        if (!accepted) state->valid = 0;
        state->challenge = challenge;
        const Ext linear = sum.at_one - sum.constant - sum.quadratic;
        state->claim = sum.constant + challenge * (linear + challenge * sum.quadratic);
        output->rounds[round] = {sum.constant, sum.quadratic};
        output->point[round] = challenge;
    }
}

__global__ void begin(const Stage2Records* second, State* state) {
    DuplexWarp(second->transcript).store(state->transcript);
    if (threadIdx.x == 0) {
        state->valid = second->success;
        state->bad_recipe = 0;
    }
}

__global__ void equality_windows(const Ext* point, unsigned bits, Ext* windows) {
    const unsigned start = blockIdx.x * window_bits;
    const unsigned width = min(window_bits, bits - start);
    if (threadIdx.x < (1u << width))
        windows[blockIdx.x * threads + threadIdx.x] = eq_table(point + start, width, threadIdx.x);
}

__global__ void setup_weights(Stage3Setup setup, unsigned bits, unsigned windows,
                              const Ext* eq, Ext* weight, unsigned* bad_recipe) {
    for (size_t row = blockIdx.x * threads + threadIdx.x; row < setup.active_rows; row += gridDim.x * threads) {
        Ext sum{};
        const unsigned begin = setup.row_offsets[row], end = setup.row_offsets[row + 1];
        if (begin > end || end > setup.term_count || (!row && begin) ||
            (row + 1 == setup.active_rows && end != setup.term_count)) {
            atomicOr(bad_recipe, 1u);
            weight[row] = {};
            continue;
        }
        for (unsigned i = begin; i < end; ++i) {
            const auto term = setup.terms[i];
            if (size_t(term.lane) >= (size_t{1} << bits)) {
                atomicOr(bad_recipe, 1u);
                continue;
            }
            Ext value = term.scale;
            unsigned lane = term.lane;
            for (unsigned w = 0; w < windows; ++w, lane >>= window_bits)
                value = value * eq[w * threads + (lane & (threads - 1))];
            sum = sum + value;
        }
        weight[row] = sum;
    }
}

__device__ Ext mul_base(uint64_t value, Ext weight) {
    return {reduce(wide(value, weight.c0)), reduce(wide(value, weight.c1))};
}

struct SetupDot {
    DotProduct real, imaginary;

    __device__ void accumulate(uint64_t value, Ext weight) {
        real.accumulate(value, weight.c0);
        imaginary.accumulate(value, weight.c1);
    }

    __device__ Ext value() const { return {real.value(), imaginary.value()}; }
};

// Scan active rows in base-field form and contract across rows before the
// coefficient rounds. Keep a bounded number of partials per coefficient tile.
template<bool single_tile>
__global__ void contract_coefficients(const uint64_t* matrix, size_t active_rows, size_t width,
                                      const Ext* weight, unsigned tiles, Ext* partials,
                                      const Ext* coefficient_weight, Product* output) {
    __shared__ Ext values[threads];
    const unsigned tile = min(size_t{32}, width);
    const unsigned col = threadIdx.x % tile;
    const unsigned lane_row = threadIdx.x / tile;
    const unsigned rows_per_block = threads / tile;
    const size_t coefficient = (blockIdx.x / tiles) * tile + col;
    const unsigned row_tile = blockIdx.x % tiles;
    Ext sum{};
    const size_t start = row_tile * rows_per_block + lane_row;
    const size_t stride = tiles * rows_per_block;
    if (active_rows <= stride) {
        if (start < active_rows) sum = mul_base(matrix[start * width + coefficient], weight[start]);
    } else {
        SetupDot dot{};
        for (size_t row = start; row < active_rows; row += stride)
            dot.accumulate(matrix[row * width + coefficient], weight[row]);
        sum = dot.value();
    }
    values[threadIdx.x] = sum;
    for (unsigned step = threads / 2; step >= tile; step >>= 1) {
        __syncthreads();
        if (threadIdx.x < step) values[threadIdx.x] = values[threadIdx.x] + values[threadIdx.x + step];
    }
    if (!lane_row) {
        if constexpr (single_tile) output[coefficient] = {values[col], coefficient_weight[coefficient]};
        else partials[coefficient * tiles + row_tile] = values[col];
    }
}

// Pack several short columns into each block. Larger columns use a full
// block each so the reduction also scales when the matrix is narrow.
__global__ void finish_short_coefficients(const Ext* partials, unsigned count, size_t width,
                                         unsigned group, const Ext* weight, Product* output) {
    const unsigned lane = threadIdx.x % group;
    const unsigned mask = (0xffffffffu >> (32 - group)) << (threadIdx.x % 32 - lane);
    for (size_t col = (blockIdx.x * threads + threadIdx.x) / group; col < width;
         col += gridDim.x * (threads / group)) {
        const Ext value = lane < count ? partials[col * count + lane] : Ext{};
        const Ext sum{warp_field_sum(mask, value.c0), warp_field_sum(mask, value.c1)};
        if (lane == 0) output[col] = {sum, weight[col]};
    }
}

__global__ void finish_coefficients(const Ext* partials, unsigned count, size_t width,
                                    const Ext* weight, Product* output) {
    __shared__ Ext warps[threads / 32];
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (size_t col = blockIdx.x; col < width; col += gridDim.x) {
        Ext sum{};
        const Ext* column = partials + col * count;
        for (unsigned i = threadIdx.x; i < count; i += threads) sum = sum + column[i];
        sum = warp_sum(sum);
        if (lane == 0) warps[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            sum = warp_sum(lane < threads / 32 ? warps[lane] : Ext{});
            if (lane == 0) output[col] = {sum, weight[col]};
        }
        __syncthreads();
    }
}

__global__ void coefficient_equality(const Stage3Records* output, unsigned bits, Ext* eq) {
    const size_t width = size_t{1} << bits;
    for (size_t col = blockIdx.x * threads + threadIdx.x; col < width; col += gridDim.x * threads)
        eq[col] = eq_table(output->point, bits, col);
}

__global__ void contract_rows(Stage3Setup setup, const Ext* weight, const Ext* eq,
                              const Product* folded, Product* output) {
    const size_t width = size_t{1} << setup.coefficient_bits;
    const unsigned group_size = min(size_t{32}, width);
    const unsigned lane = threadIdx.x % group_size;
    const unsigned mask = (0xffffffffu >> (32 - group_size)) << (threadIdx.x % 32 - lane);
    const size_t rows = size_t{1} << setup.row_bits;
    const Ext scale = folded ? folded->weight : setup.coefficient_weight[0];
    for (size_t row = (blockIdx.x * threads + threadIdx.x) / group_size; row < rows;
         row += gridDim.x * (threads / group_size)) {
        const auto* coefficients = setup.matrix + row * width;
        Ext sum{};
        if (width == 1) {
            output[row] = {{coefficients[0], 0}, row < setup.active_rows ? scale * weight[row] : Ext{}};
            continue;
        }
        if (width == group_size) {
            sum = mul_base(coefficients[lane], eq[lane]);
        } else {
            SetupDot dot{};
            for (size_t col = lane; col < width; col += group_size)
                dot.accumulate(coefficients[col], eq[col]);
            sum = dot.value();
        }
        sum = {warp_field_sum(mask, sum.c0), warp_field_sum(mask, sum.c1)};
        if (lane == 0) output[row] = {sum, row < setup.active_rows ? scale * weight[row] : Ext{}};
    }
}

// Fold with the preceding challenge while producing the next round's partials.
// Each thread owns a consecutive pair in the current round's table.
template<bool previous>
__global__ void round_partials(const Product* input, Product* folded, size_t pairs,
                               const State* state, Polynomial* partials) {
    __shared__ Polynomial warps[threads / 32];
    Polynomial sum{};
    for (size_t i = blockIdx.x * threads + threadIdx.x; i < pairs; i += gridDim.x * threads) {
        Product a, b;
        if constexpr (previous) {
            const Ext r = state->challenge;
            a = bind(input[4 * i], input[4 * i + 1], r);
            b = bind(input[4 * i + 2], input[4 * i + 3], r);
            folded[2 * i] = a;
            folded[2 * i + 1] = b;
        } else {
            a = input[2 * i];
            b = input[2 * i + 1];
        }
        sum = sum + product(a, b);
    }
    sum = block_sum(sum, warps);
    if (threadIdx.x == 0) partials[blockIdx.x] = sum;
}

__global__ void finish_round(const Polynomial* partials, unsigned count, State* state,
                             Stage3Records* output, unsigned round, Slot slot) {
    __shared__ Polynomial warps[threads / 32];
    Polynomial sum{};
    for (unsigned i = threadIdx.x; i < count; i += threads) sum = sum + partials[i];
    sum = block_sum(sum, warps);
    if (threadIdx.x < 32) emit(sum, state, output, round, slot);
}

template<bool previous>
__global__ void tail(const Product* input, size_t len, Product* endpoint, State* state,
                     Stage3Records* output, unsigned round, Slot slot) {
    __shared__ Product table[2][threads];
    __shared__ Polynomial warps[threads / 32];
    const unsigned i = threadIdx.x;
    if (i < len) {
        if constexpr (previous)
            table[0][i] = bind(input[2 * i], input[2 * i + 1], state->challenge);
        else table[0][i] = input[i];
    }
    __syncthreads();
    unsigned read = 0;
    for (; len > 1; ++round) {
        len /= 2;
        Polynomial sum = i < len ? product(table[read][2 * i], table[read][2 * i + 1]) : Polynomial{};
        sum = block_sum(sum, warps);
        if (i < 32) emit(sum, state, output, round, slot);
        __syncthreads();
        if (i < len) table[read ^ 1][i] = bind(table[read][2 * i], table[read][2 * i + 1], state->challenge);
        __syncthreads();
        read ^= 1;
    }
    if (i == 0) *endpoint = table[read][0];
}

__global__ void finish(State* state, const Product* endpoint, Stage3Records* output,
                       unsigned rounds, Slot slot) {
    const unsigned lane = threadIdx.x;
    if (!state->valid || state->bad_recipe) {
        if (lane == 0) {
            output->success = 0;
            output->proof_size = 0;
        }
        return;
    }
    const Product result = *endpoint;
    DuplexWarp transcript(state->transcript);
    if (!rounds) bind_input(transcript, state, output, result.value * result.weight, slot);
    absorb_extension(transcript, result.value);
    transcript.store(output->transcript);
    const unsigned elements = 2 * rounds + 2;
    for (unsigned i = lane; i < elements; i += 32) {
        const Ext element = i == 0 ? output->input_claim : i == elements - 1 ? result.value :
            i & 1 ? output->rounds[(i - 1) / 2].constant : output->rounds[(i - 1) / 2].quadratic;
        encode_extension(output->proof + i * sizeof(Ext), element);
    }
    if (lane == 0) {
        const Ext check = state->claim - result.value * result.weight;
        output->success = check.c0 == 0 && check.c1 == 0;
        output->proof_size = output->success ? elements * sizeof(Ext) : 0;
        output->setup_evaluation = result.value;
    }
}

template<typename T>
cudaError_t allocate(T*& out, size_t count) {
    if (count > SIZE_MAX / sizeof(T)) return cudaErrorInvalidValue;
    return scratch_allocate(reinterpret_cast<void**>(&out), count * sizeof(T));
}

}  // namespace

struct Stage3Plan {
    State* state{};
    Ext* weight{};
    Ext* eq{};  // Reused for coefficient equality after the row weights are built.
    Product *table{}, *scratch{}, *endpoint{};
    void* partials{};  // Coefficient contraction and sumcheck use this in turn.
    uint64_t* slot{};
};

void free_stage3(Stage3Plan* plan) {
    if (!plan) return;
    scratch_release(plan->state);
    scratch_release(plan->weight);
    scratch_release(plan->eq);
    scratch_release(plan->table);
    scratch_release(plan->scratch);
    scratch_release(plan->endpoint);
    scratch_release(plan->partials);
    scratch_release(plan->slot);
    delete plan;
}

namespace {

void record_rounds(Stage3Plan& plan, size_t len, unsigned round, Stage3Records* output,
                   Slot slot, Product* endpoint, cudaStream_t stream) {
    Product* input = plan.table;
    Product* out = plan.scratch;
    auto* partials = static_cast<Polynomial*>(plan.partials);
    bool previous = false;
    for (; len > threads; len /= 2, ++round) {
        const unsigned blocks = grid(len / 2);
        if (previous) {
            round_partials<true><<<blocks, threads, 0, stream>>>(
                input, out, len / 2, plan.state, partials);
            std::swap(input, out);
        } else {
            round_partials<false><<<blocks, threads, 0, stream>>>(
                input, nullptr, len / 2, plan.state, partials);
        }
        finish_round<<<1, threads, 0, stream>>>(partials, blocks, plan.state, output, round, slot);
        previous = true;
    }
    if (previous) tail<true><<<1, threads, 0, stream>>>(input, len, endpoint, plan.state, output, round, slot);
    else tail<false><<<1, threads, 0, stream>>>(input, len, endpoint, plan.state, output, round, slot);
}

}  // namespace

cudaError_t build_stage3_child(Stage3Plan** result, Stage3Setup setup, unsigned stage2_variables,
                               const Stage2Records* second, Stage3Records* third, cudaGraph_t* graph) {
    if (!result || !graph) return cudaErrorInvalidValue;
    *result = nullptr;
    *graph = nullptr;
    if (!second || !third || stage2_variables > 32 ||
        !setup.matrix || !setup.coefficient_weight ||
        (!setup.scheduled && (!setup.row_offsets || (setup.term_count && !setup.terms))) ||
        !setup.slot || !setup.slot_size || setup.slot_size > UINT32_MAX - 7 ||
        setup.row_bits > 32 || setup.coefficient_bits > 32 ||
        setup.row_bits + setup.coefficient_bits > stage3_max_rounds ||
        setup.stage2_coefficient_bits > stage2_variables || !setup.active_rows ||
        setup.active_rows > (size_t{1} << setup.row_bits))
        return cudaErrorInvalidValue;
    auto* plan = new (std::nothrow) Stage3Plan{};
    if (!plan) return cudaErrorMemoryAllocation;
    const unsigned bits = stage2_variables - setup.stage2_coefficient_bits;
    const unsigned windows = (bits + window_bits - 1) / window_bits;
    const size_t width = size_t{1} << setup.coefficient_bits;
    const size_t rows = size_t{1} << setup.row_bits;
    const unsigned tile = unsigned(std::min<size_t>(32, width));
    const unsigned tiles = unsigned(std::min({size_t{max_blocks},
        (size_t(setup.active_rows) * tile + threads - 1) / threads,
        (size_t{1} << 31) / (width / tile) - 1}));
    const size_t length = std::max(width, rows);
    const unsigned slot_words = unsigned((setup.slot_size + 7) / 8);
    auto status = allocate(plan->state, 1);
    if (status == cudaSuccess) status = allocate(plan->weight, setup.active_rows);
    if (status == cudaSuccess) status = allocate(plan->eq, std::max<size_t>(width, windows * threads));
    if (status == cudaSuccess) status = allocate(plan->table, length);
    if (status == cudaSuccess && length > threads) status = allocate(plan->scratch, length / 2);
    if (status == cudaSuccess) status = allocate(plan->endpoint, 2);
    const size_t coefficient_bytes = setup.coefficient_bits && tiles > 1 ? width * tiles * sizeof(Ext) : 0;
    const size_t round_bytes = length > threads ? grid(length / 2) * sizeof(Polynomial) : 0;
    if (status == cudaSuccess)
        status = scratch_allocate(&plan->partials, std::max(coefficient_bytes, round_bytes));
    if (status == cudaSuccess) status = allocate(plan->slot, slot_words);
    cudaStream_t stream{};
    if (status == cudaSuccess) status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (status == cudaSuccess)
        status = cudaMemsetAsync(plan->slot + slot_words - 1, 0, sizeof(uint64_t), stream);
    if (status == cudaSuccess)
        status = cudaMemcpyAsync(plan->slot, setup.slot, setup.slot_size, cudaMemcpyHostToDevice, stream);
    if (stream) {
        const auto uploaded = cudaStreamSynchronize(stream);
        if (status == cudaSuccess) status = uploaded;
    }
    if (status == cudaSuccess) status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (status == cudaSuccess) {
        const Slot slot{plan->slot, slot_words};
        begin<<<1, 32, 0, stream>>>(second, plan->state);
        if (setup.scheduled) {
            status = record_scheduled_stage3(setup.scheduled, second, plan->weight, stream);
        } else {
            if (windows) equality_windows<<<windows, threads, 0, stream>>>(
                second->point + setup.stage2_coefficient_bits, bits, plan->eq);
            setup_weights<<<grid(setup.active_rows), threads, 0, stream>>>(setup, bits, windows, plan->eq, plan->weight,
                &plan->state->bad_recipe);
        }
        if (setup.coefficient_bits) {
            auto* partials = static_cast<Ext*>(plan->partials);
            if (tiles == 1) {
                contract_coefficients<true><<<width / tile, threads, 0, stream>>>(
                    setup.matrix, setup.active_rows, width, plan->weight, 1, nullptr,
                    setup.coefficient_weight, plan->table);
            } else {
                contract_coefficients<false><<<tiles * (width / tile), threads, 0, stream>>>(
                    setup.matrix, setup.active_rows, width, plan->weight, tiles, partials, nullptr, nullptr);
                if (tiles <= 32) {
                    unsigned group = 2;
                    while (group < tiles) group *= 2;
                    finish_short_coefficients<<<grid(width * group), threads, 0, stream>>>(
                        partials, tiles, width, group, setup.coefficient_weight, plan->table);
                } else {
                    finish_coefficients<<<std::min<size_t>(max_blocks, width), threads, 0, stream>>>(
                        partials, tiles, width, setup.coefficient_weight, plan->table);
                }
            }
            record_rounds(*plan, width, 0, third, slot, plan->endpoint, stream);
            coefficient_equality<<<grid(width), threads, 0, stream>>>(third, setup.coefficient_bits, plan->eq);
        }
        contract_rows<<<grid(rows * tile), threads, 0, stream>>>(
            setup, plan->weight, setup.coefficient_bits ? plan->eq : nullptr,
            setup.coefficient_bits ? plan->endpoint : nullptr, plan->table);
        record_rounds(*plan, rows, setup.coefficient_bits, third, slot, plan->endpoint + 1, stream);
        finish<<<1, 32, 0, stream>>>(plan->state, plan->endpoint + 1, third,
                                    setup.coefficient_bits + setup.row_bits, slot);
        if (status == cudaSuccess) status = cudaGetLastError();
        const auto end = cudaStreamEndCapture(stream, graph);
        if (status == cudaSuccess) status = end;
    }
    if (stream) cudaStreamDestroy(stream);
    if (status == cudaSuccess) *result = plan;
    else {
        if (*graph) cudaGraphDestroy(*graph);
        *graph = nullptr;
        free_stage3(plan);
    }
    return status;
}

}  // namespace akita_cuda
