#include "scheduled_stage3.cuh"
#include "opening_layout.cuh"
#include "kernel_common.cuh"

#include <algorithm>
#include <memory>
#include <new>

namespace akita_cuda {
namespace {

constexpr unsigned threads = 256, window_bits = 8, window = 1 << window_bits;

struct Group {
    size_t z, e, t;
    unsigned da, db, dd, a_rows, b_rows, a_columns, b_columns, d_first, d_columns;
    unsigned first_a, first_b, slices, fold_digits, fold_bits, t_stride;
    const CommitmentSlice* blocks;
};

struct Setup {
    const WitnessBindingRecords* binding;
    const Group* groups;
    unsigned group_count, rows, row_bits, first_d, d_rows, d_columns;
    unsigned base, relation_base, stage2_variables, max_degree, active;
    Ext* powers;
    Ext* equality;
    Ext* windows;
};

__device__ Ext power(Ext x, unsigned n) {
    Ext value{1, 0};
    for (; n; n >>= 1) {
        if (n & 1) value = value * x;
        x = square(x);
    }
    return value;
}

__device__ Ext scale(Ext v, uint64_t x) {
    return {reduce(wide(v.c0, x)), reduce(wide(v.c1, x))};
}

__global__ void prepare(Setup s, const Stage2Records* second) {
    if (!s.binding->success || !second->success) return;
    if (!blockIdx.x) {
        for (unsigned i = threadIdx.x; i < s.max_degree; i += blockDim.x)
            s.powers[i] = power(s.binding->alpha, i);
        for (unsigned i = threadIdx.x; i < s.rows; i += blockDim.x)
            s.equality[i] = eq_table(s.binding->tau1, s.row_bits, i);
    } else {
        const unsigned start = (blockIdx.x - 1) * window_bits;
        const unsigned bits = __ffs(s.relation_base) - 1;
        const unsigned count = min(window_bits, s.stage2_variables - bits - start);
        if (threadIdx.x < (1u << count))
            s.windows[(blockIdx.x - 1) * window + threadIdx.x] =
                eq_table(second->point + bits + start, count, threadIdx.x);
    }
}

__device__ Ext equality(Setup s, size_t index) {
    const unsigned bits = s.stage2_variables - (__ffs(s.relation_base) - 1);
    if (index >> bits) return {};
    Ext value{1, 0};
    for (unsigned i = 0; i < (bits + window_bits - 1) / window_bits; ++i, index >>= window_bits)
        value = value * s.windows[i * window + (index & (window - 1))];
    return value;
}

__device__ Ext project(Setup s, size_t first, unsigned degree) {
    Ext value = equality(s, first);
    for (unsigned k = s.relation_base; k < degree; k += s.relation_base)
        value = value + equality(s, first + k / s.relation_base) * s.powers[k];
    return value;
}

__global__ void project_rows(Setup s, const Stage2Records* second, Ext* output) {
    if (!s.binding->success || !second->success) return;
    for (size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         index < s.active; index += size_t(gridDim.x) * blockDim.x) {
        Ext sum{};
        for (unsigned i = 0; i < s.group_count; ++i) {
            const auto g = s.groups[i];
            const unsigned a_ratio = g.da / s.base, b_ratio = g.db / s.base, d_ratio = g.dd / s.base;
            const auto setup_a = index / a_ratio, setup_b = index / b_ratio, setup_d = index / d_ratio;
            if (setup_a < size_t(g.a_rows) * g.a_columns) {
                const auto a_row = setup_a / g.a_columns, col = setup_a % g.a_columns;
                const unsigned lanes = g.da / s.relation_base;
                Ext value{};
                for (unsigned digit = 0; digit < g.fold_digits; ++digit) {
                    const unsigned exponent = digit * g.fold_bits;
                    const uint64_t word = uint64_t{1} << (exponent & 63);
                    const auto gadget = exponent < 64 ? word : reduce({0, word});
                    value = value + scale(project(s, g.z + (col * g.fold_digits + digit) * lanes, g.da), gadget);
                }
                sum = sum - value * s.equality[g.first_a + a_row] * s.powers[(index % a_ratio) * s.base];
            }
            if (setup_b < size_t(g.b_rows) * g.b_columns) {
                const auto b_row = setup_b / g.b_columns, col = setup_b % g.b_columns;
                const unsigned local_block = col / g.t_stride;
                const unsigned lanes = g.db / s.relation_base;
                Ext value{};
                for (unsigned slice = 0; slice < g.slices; ++slice) {
                    const auto range = g.blocks[slice];
                    const auto block = range.begin_block + local_block;
                    if (block < range.end_block) {
                        const auto address = g.t + (size_t(block) * g.t_stride + col % g.t_stride) * lanes;
                        value = value + project(s, address, g.db) * s.equality[g.first_b + slice * g.b_rows + b_row];
                    }
                }
                sum = sum + value * s.powers[(index % b_ratio) * s.base];
            }
            if (setup_d < size_t(s.d_rows) * s.d_columns) {
                const auto d_row = setup_d / s.d_columns, col = setup_d % s.d_columns;
                if (col >= g.d_first && col - g.d_first < g.d_columns) {
                    const auto address = g.e + (col - g.d_first) * (g.dd / s.relation_base);
                    sum = sum + project(s, address, g.dd) * s.equality[s.first_d + d_row] *
                        s.powers[(index % d_ratio) * s.base];
                }
            }
        }
        output[index] = sum;
    }
}

} // namespace

struct ScheduledStage3 {
    Setup setup{};
    Stage3Setup view{};
    std::vector<Group> groups;
    std::vector<CommitmentSlice> slices;
    std::vector<size_t> offsets;
    std::vector<uint8_t> slot;
    Group* device_groups{};
    CommitmentSlice* device_slices{};
};

cudaError_t prepare_scheduled_stage3(ScheduledStage3** out, const OpeningLevelLayout& level,
                                     const uint64_t* matrix, const WitnessBindingRecords* binding,
                                     cudaStream_t stream) {
    if (!out) return cudaErrorInvalidValue;
    *out = nullptr;
    if (!matrix || !binding || level.setup_slot.empty() || !level.setup_base_degree ||
        !level.setup_active_rows || level.setup_active_rows > UINT32_MAX || !level.setup_prefix_fields ||
        level.coefficient_bits >= 32 || level.variables > 32 || level.coefficient_bits > level.variables)
        return cudaErrorInvalidValue;
    std::unique_ptr<ScheduledStage3, decltype(&free_scheduled_stage3)> plan(
        new (std::nothrow) ScheduledStage3, free_scheduled_stage3);
    if (!plan) return cudaErrorMemoryAllocation;
    auto& s = plan->setup;
    s.binding = binding;
    s.rows = unsigned(level.rows.size());
    s.row_bits = level.tau1_bits;
    s.base = level.setup_base_degree;
    s.relation_base = 1u << level.coefficient_bits;
    s.stage2_variables = level.variables;
    s.active = unsigned(level.setup_active_rows);
    s.d_rows = level.d_rows;
    s.max_degree = s.base;
    s.first_d = UINT32_MAX;
    try {
        plan->slot = level.setup_slot;
        plan->groups.reserve(level.groups.size());
        std::vector<unsigned> order(level.groups.size());
        for (unsigned i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](auto a, auto b) { return level.groups[a].z.offset < level.groups[b].z.offset; });
        for (unsigned r = 0; r < s.rows; ++r)
            if (level.rows[r].kind == LayoutRowKind::D) s.first_d = std::min(s.first_d, r);
        for (unsigned i : order) {
            const auto& g = level.groups[i];
            if (!g.d_a || !g.d_b || !level.d_degree || g.d_a % s.base || g.d_b % s.base || level.d_degree % s.base ||
                g.d_a % s.relation_base || g.d_b % s.relation_base || level.d_degree % s.relation_base ||
                g.z.offset % s.relation_base || g.e.offset % s.relation_base || g.t.offset % s.relation_base ||
                g.z_planes == 0 || (g.z_planes - 1) * g.e_bits > 127 || g.e.length % level.d_degree ||
                g.e.length / level.d_degree > UINT32_MAX - s.d_columns)
                return cudaErrorInvalidValue;
            unsigned a = UINT32_MAX, b = UINT32_MAX;
            for (unsigned r = 0; r < s.rows; ++r) {
                const auto& row = level.rows[r];
                if (row.group != i) continue;
                if (row.kind == LayoutRowKind::A) a = std::min(a, r);
                if (row.kind == LayoutRowKind::B) b = std::min(b, r);
            }
            if (a == UINT32_MAX || b == UINT32_MAX) return cudaErrorInvalidValue;
            const unsigned d = unsigned(g.e.length / level.d_degree);
            plan->groups.push_back({g.z.offset / s.relation_base, g.e.offset / s.relation_base,
                g.t.offset / s.relation_base, g.d_a, g.d_b, level.d_degree, g.a_rows, g.b_rows, g.positions * g.a_planes,
                g.b_columns, s.d_columns, d, a, b, unsigned(g.slices.size()), g.z_planes, g.e_bits,
                g.a_rows * (g.d_a / g.d_b) * g.t_planes, nullptr});
            s.d_columns += d;
            s.max_degree = std::max({s.max_degree, g.d_a, g.d_b, level.d_degree});
            plan->offsets.push_back(plan->slices.size());
            plan->slices.insert(plan->slices.end(), g.slices.begin(), g.slices.end());
        }
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
    if (plan->groups.empty() || plan->slices.empty() || s.first_d == UINT32_MAX ||
        level.setup_prefix_fields % s.base) return cudaErrorInvalidValue;

    const unsigned bits = level.variables - level.coefficient_bits;
    const unsigned windows = (bits + window_bits - 1) / window_bits;
    auto status = cudaMalloc(&s.powers, s.max_degree * sizeof(Ext));
    if (status == cudaSuccess) status = cudaMalloc(&s.equality, s.rows * sizeof(Ext));
    if (status == cudaSuccess && windows) status = cudaMalloc(&s.windows, windows * window * sizeof(Ext));
    if (status == cudaSuccess) status = cudaMalloc(&plan->device_slices, plan->slices.size() * sizeof(CommitmentSlice));
    if (status == cudaSuccess) status = cudaMalloc(&plan->device_groups, plan->groups.size() * sizeof(Group));
    if (status == cudaSuccess) {
        for (unsigned i = 0; i < plan->groups.size(); ++i)
            plan->groups[i].blocks = plan->device_slices + plan->offsets[i];
        status = cudaMemcpyAsync(plan->device_slices, plan->slices.data(), plan->slices.size() * sizeof(CommitmentSlice),
                                 cudaMemcpyHostToDevice, stream);
    }
    if (status == cudaSuccess)
        status = cudaMemcpyAsync(plan->device_groups, plan->groups.data(), plan->groups.size() * sizeof(Group),
                                 cudaMemcpyHostToDevice, stream);
    if (status == cudaSuccess) {
        s.groups = plan->device_groups;
        s.group_count = unsigned(plan->groups.size());
        plan->view = {matrix, s.powers, nullptr, nullptr, plan->slot.data(), plan->slot.size(), 0, s.active,
            unsigned(__builtin_ctzll(level.setup_prefix_fields / s.base)), unsigned(__builtin_ctz(s.base)),
            level.coefficient_bits, plan.get()};
        *out = plan.release();
    }
    return status;
}

Stage3Setup scheduled_stage3_view(const ScheduledStage3* plan) { return plan ? plan->view : Stage3Setup{}; }

cudaError_t record_scheduled_stage3(const ScheduledStage3* plan, const Stage2Records* second,
                                    Ext* weights, cudaStream_t stream) {
    if (!plan || !second || !weights) return cudaErrorInvalidValue;
    const auto& s = plan->setup;
    const unsigned bits = s.stage2_variables - (__builtin_ctz(s.relation_base));
    prepare<<<1 + (bits + window_bits - 1) / window_bits, threads, 0, stream>>>(s, second);
    project_rows<<<std::min(4096u, (s.active - 1) / threads + 1), threads, 0, stream>>>(s, second, weights);
    return cudaGetLastError();
}

void free_scheduled_stage3(ScheduledStage3* plan) {
    if (!plan) return;
    cudaFree(plan->device_slices);
    cudaFree(plan->device_groups);
    cudaFree(plan->setup.powers);
    cudaFree(plan->setup.equality);
    cudaFree(plan->setup.windows);
    delete plan;
}

} // namespace akita_cuda
