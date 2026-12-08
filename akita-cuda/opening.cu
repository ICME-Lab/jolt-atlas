#include "duplex.cuh"
#include "opening_kernels.cuh"
#include "proof_wire.cuh"
#include "workspace.cuh"

#include <new>

namespace akita_cuda {
namespace {

struct Tables {
    Ext classes[2][32 * 8]{};
    Ext polynomials[8][5]{};
};

struct State {
    Duplex transcript;
    Ext equality[32], next_point[32], weights[8];
    Ext claim, leaf[5], range_claim, merge;
    unsigned substage_ok;
};

unsigned products(unsigned basis) { return basis <= 8 ? 0 : basis == 64 ? 2 : 1; }
unsigned lanes_at(unsigned basis, unsigned stage) { return stage ? 8 : basis == 32 ? 4 : 2; }
unsigned leaf_degree(unsigned basis) { return basis == 4 ? 2 : 4; }

Tables make_tables(unsigned basis) {
    Tables table;
    const unsigned classes = basis / 2, degree = leaf_degree(basis);
    const unsigned leaves = classes / degree;
    for (unsigned group = 0; group < leaves; ++group) {
        auto* leaf = table.polynomials[group];
        leaf[0] = {1, 0};
        for (unsigned i = 0; i < degree; ++i) {
            const unsigned k = group * degree + i;
            const Ext root{k * (k + 1), 0};
            for (unsigned j = i + 1; j > 0; --j) leaf[j] = leaf[j - 1] - root * leaf[j];
            leaf[0] = Ext{} - root * leaf[0];
        }
    }
    for (unsigned stage = 0; stage < products(basis); ++stage) {
        const unsigned lanes = lanes_at(basis, stage), span = classes / lanes;
        for (unsigned c = 0; c < classes; ++c) {
            for (unsigned lane = 0; lane < lanes; ++lane) {
                Ext value{1, 0};
                for (unsigned r = lane * span; r < (lane + 1) * span; ++r)
                    value = value * signed_digit(int(c * (c + 1)) - int(r * (r + 1)));
                table.classes[stage][c * lanes + lane] = value;
            }
        }
    }
    return table;
}

__global__ void initialize(const Stage1Source* source, State* state, Stage1Records* records,
                           unsigned variables) {
    const unsigned i = threadIdx.x;
    if (i < variables) {
        const unsigned low = source->equality_low_bits;
        // Akita draws columns before ring slots. The flat digit table binds ring slots first.
        const unsigned index = i < low ? variables - low + i : i - low;
        state->equality[i] = source->equality[index];
    }
    if (i < 8) state->weights[i] = {uint64_t(i == 0), 0};
    if (i < 25) state->transcript.words[i] = source->transcript->words[i];
    if (i == 0) {
        state->transcript.absorb = source->transcript->absorb;
        state->transcript.squeeze = source->transcript->squeeze;
        state->claim = {};
        records->success = 1;
    }
    if (i < 3) records->nonces[i] = 0;
    if (i == 0) records->norm = {};
    if (i == 1) records->norm_evaluation = {};
}

__global__ void bind_children(State* state, Stage1Records* records, unsigned stage, unsigned lanes) {
    const unsigned i = threadIdx.x;
    uint64_t value = 0;
    if (i < 2 * lanes) {
        const Ext child = records->children[stage][i / 2];
        value = i % 2 ? child.c1 : child.c0;
    }
    DuplexWarp transcript(state->transcript);
    transcript.absorb_words(value, 2 * lanes);
    transcript.store(state->transcript);
    if (i == 0 && !state->substage_ok) records->success = 0;
}

__global__ void batch_children(State* state, Stage1Records* records, unsigned stage,
                               unsigned lanes, unsigned variables) {
    const unsigned i = threadIdx.x;
    DuplexWarp transcript(state->transcript);
    Ext gamma{};
    const bool valid = transcript.challenge(gamma);
    transcript.store(state->transcript);
    if (i < variables) state->equality[i] = state->next_point[i];
    if (i == 0) {
        if (!valid) records->success = 0;
        Ext weight{1, 0}, claim{};
        for (unsigned j = 0; j < lanes; ++j) {
            state->weights[j] = weight;
            claim = claim + weight * records->children[stage][j];
            weight = weight * gamma;
        }
        state->claim = claim;
    }
}

__global__ void prepare_leaf(State* state, const Tables* tables, unsigned leaves, unsigned degree) {
    const unsigned i = threadIdx.x;
    if (i > degree) return;
    Ext value{};
    for (unsigned j = 0; j < leaves; ++j) value = value + state->weights[j] * tables->polynomials[j][i];
    state->leaf[i] = value;
}

__global__ void bind_norm(State* state, Stage1Records* records, const ExactNorm* result, Wide cap) {
    const auto norm = result->sum;
    const unsigned i = threadIdx.x;
    DuplexWarp transcript(state->transcript);
    transcript.absorb_words(i == 0 ? norm.lo : norm.hi, 2);
    transcript.store(state->transcript);
    if (i == 0) {
        records->norm = norm;
        if (result->overflow || norm.hi || norm.lo >= modulus || (!cap.hi && norm.lo > cap.lo))
            records->success = 0;
    }
}

__global__ void merge_norm(State* state, Stage1Records* records) {
    DuplexWarp transcript(state->transcript);
    Ext merge{};
    const bool valid = transcript.challenge(merge);
    transcript.store(state->transcript);
    if (threadIdx.x == 0) {
        if (!valid) records->success = 0;
        state->range_claim = state->claim;
        state->merge = merge;
        state->claim = state->claim + merge * Ext{reduce(records->norm), 0};
    }
}

__global__ void finish(Stage1Records* records, State* state, bool norm) {
    const unsigned i = threadIdx.x;
    const auto virtual_value = records->norm_evaluation;
    const auto range = records->range_image;
    DuplexWarp transcript(state->transcript);
    const uint64_t word = i == 0 ? virtual_value.c0 : i == 1 ? virtual_value.c1 : i == 2 ? range.c0 : range.c1;
    const uint64_t range_word = i == 0 ? range.c0 : range.c1;
    transcript.absorb_words(norm ? word : range_word, norm ? 4 : 2);
    transcript.store(records->transcript);
    if (i == 0 && !state->substage_ok) records->success = 0;
}

__device__ void append_words(uint8_t* bytes, unsigned offset, const Ext* words, unsigned count) {
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x)
        encode_extension(bytes + offset + i * sizeof(Ext), words[i]);
}

// Write Akita's headerless atoms directly. Nonces vary in byte length, so
// field messages must remain little-endian even at an unaligned offset.
__global__ void encode(Stage1Records* records, unsigned variables, unsigned stages,
                       unsigned first_lanes, unsigned degree, bool norm, unsigned nonce_mask) {
    auto* proof = records->proof;
    unsigned offset = 0;
    for (unsigned stage = 0; stage < stages; ++stage) {
        const unsigned lanes = stage ? 8 : first_lanes;
        const unsigned arity = stage || lanes == 4 ? 4 : 2;
        for (unsigned i = threadIdx.x; i < variables * arity; i += blockDim.x)
            encode_extension(proof + offset + i * sizeof(Ext), records->range[stage][i / arity].terms[i % arity]);
        offset += variables * arity * sizeof(Ext);
        append_words(proof, offset, records->children[stage], lanes);
        offset += lanes * sizeof(Ext);
        if (nonce_mask >> stage & 1) offset = encode_nonce(proof, offset, records->nonces[stage]);
    }
    if (norm) {
        if (threadIdx.x < 16) {
            const unsigned i = threadIdx.x;
            const uint64_t word = i < 8 ? records->norm.lo : records->norm.hi;
            proof[offset + i] = uint8_t(word >> (8 * (i % 8)));
        }
        offset += sizeof(Wide);
        if (nonce_mask & 4) offset = encode_nonce(proof, offset, records->nonces[2]);
    }
    const unsigned leaf_terms = degree + norm;
    for (unsigned i = threadIdx.x; i < variables * leaf_terms; i += blockDim.x) {
        const unsigned r = i / leaf_terms, term = i % leaf_terms;
        const Ext value = norm ? records->norm_rounds[r].terms[term] : records->range[stages][r].terms[term];
        encode_extension(proof + offset + i * sizeof(Ext), value);
    }
    offset += variables * leaf_terms * sizeof(Ext);
    if (norm) {
        append_words(proof, offset, &records->norm_evaluation, 1);
        offset += sizeof(Ext);
    }
    append_words(proof, offset, &records->range_image, 1);
    if (threadIdx.x == 0) records->proof_size = records->success ? offset + sizeof(Ext) : 0;
}

template <typename T>
cudaError_t allocate(T** result) {
    return scratch_allocate(reinterpret_cast<void**>(result), sizeof(T));
}

}  // namespace

struct Stage1ProofPlan {
    cudaGraphExec_t graph{};
    Stage1Plan* direct{};
    Stage1TreePlan* tree{};
    PhysicalPlan* physical{};
    GrindWork* grind{};
    Tables* tables{};
    State* state{};
};

void free_stage1_proof(Stage1ProofPlan* plan) {
    if (!plan) return;
    if (plan->graph) cudaGraphExecDestroy(plan->graph);
    free_stage1(plan->direct);
    free_stage1_tree(plan->tree);
    free_physical(plan->physical);
    scratch_release(plan->grind);
    scratch_release(plan->tables);
    scratch_release(plan->state);
    delete plan;
}

namespace {

cudaError_t capture(Stage1ProofPlan& plan, Stage1Input witness, Stage1Schedule schedule,
                    const Stage1Source* source, Stage1Records* records, unsigned grind_blocks,
                    cudaStream_t stream, cudaGraph_t* child) {
    auto* state = plan.state;
    const auto count = products(schedule.basis);
    const bool norm = plan.physical != nullptr;
    auto status = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (status != cudaSuccess) return status;
    initialize<<<1, 32, 0, stream>>>(source, state, records, schedule.variables);
    for (unsigned i = 0; i < count && status == cudaSuccess; ++i) {
        const unsigned lanes = lanes_at(schedule.basis, i);
        const unsigned arity = i || lanes == 4 ? 4 : 2;
        Stage1TreeInput input{witness, &state->claim, plan.tables->classes[i], state->weights,
                             nullptr, lanes, arity};
        Stage1TreeOutput output{records->range[i], state->next_point, records->children[i],
                               &records->final_claim, &state->transcript, &state->substage_ok};
        status = record_stage1_tree(plan.tree, input, output, stream);
        if (status != cudaSuccess) break;
        bind_children<<<1, 32, 0, stream>>>(state, records, i, lanes);
        status = record_grind(&state->transcript, schedule.interstage_work[i], grind_blocks,
                              plan.grind, records->nonces + i, &records->success, stream);
        if (status == cudaSuccess) batch_children<<<1, 32, 0, stream>>>(state, records, i, lanes, schedule.variables);
    }
    if (status == cudaSuccess && plan.direct) {
        const Stage1Output output{records->range[0], records->point, &records->range_image,
            &records->final_claim, &state->transcript, &state->substage_ok};
        status = record_stage1_range(plan.direct, witness, output, stream);
    } else if (status == cudaSuccess) {
        const unsigned degree = leaf_degree(schedule.basis);
        prepare_leaf<<<1, 32, 0, stream>>>(state, plan.tables, schedule.basis / (2 * degree), degree);
        if (norm) {
            status = record_physical(plan.physical, stream);
            if (status == cudaSuccess) {
                bind_norm<<<1, 32, 0, stream>>>(state, records, physical_norm(plan.physical), schedule.physical.norm_cap);
                status = record_grind(&state->transcript, schedule.norm_merge_work, grind_blocks,
                                      plan.grind, records->nonces + 2, &records->success, stream);
            }
            if (status == cudaSuccess) merge_norm<<<1, 32, 0, stream>>>(state, records);
        }
        Stage1TreeInput leaf{witness, &state->claim, nullptr, nullptr, state->leaf, 1, 0};
        Stage1TreeOutput output{records->range[count], records->point, &records->range_image,
                               &records->final_claim, &state->transcript, &state->substage_ok};
        if (norm) {
            leaf.norm_response = physical_response(plan.physical);
            leaf.norm_response_len = schedule.physical.length;
            leaf.norm_range_claim = &state->range_claim;
            leaf.norm_merge = &state->merge;
            output.norm_messages = records->norm_rounds;
            output.norm_evaluation = &records->norm_evaluation;
        }
        if (status == cudaSuccess) status = record_stage1_tree(plan.tree, leaf, output, stream);
    }
    if (status == cudaSuccess) {
        finish<<<1, 32, 0, stream>>>(records, state, norm);
        const unsigned mask = bool(schedule.interstage_work[0])
            | (unsigned(bool(schedule.interstage_work[1])) << 1)
            | (unsigned(bool(schedule.norm_merge_work)) << 2);
        encode<<<1, 128, 0, stream>>>(records, schedule.variables, count,
            lanes_at(schedule.basis, 0), leaf_degree(schedule.basis), norm, mask);
    }
    const auto launch = cudaGetLastError();
    cudaGraph_t graph = nullptr;
    const auto end = cudaStreamEndCapture(stream, &graph);
    if (status == cudaSuccess) status = launch;
    if (status == cudaSuccess) status = end;
    if (status == cudaSuccess && child) {
        *child = graph;
        graph = nullptr;
    } else if (status == cudaSuccess) status = cudaGraphInstantiate(&plan.graph, graph, 0);
    if (graph) cudaGraphDestroy(graph);
    return status;
}

}  // namespace

cudaError_t build_stage1_child(Stage1ProofPlan** result, Stage1Schedule schedule,
                               const Stage1Source* source, Stage1Records* records, cudaGraph_t* child) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    const auto basis = schedule.basis, variables = schedule.variables;
    if (!source || !records || basis < 4 || basis > 64 || (basis & (basis - 1)) ||
        !variables || variables > 32 || !schedule.digit_bits || schedule.digit_bits > 8 ||
        schedule.live_digits > (size_t{1} << variables) || schedule.interstage_work[0] > 57 ||
        schedule.interstage_work[1] > 57 || schedule.norm_merge_work > 57 ||
        (!products(basis) && schedule.interstage_work[0]) ||
        (products(basis) < 2 && schedule.interstage_work[1]) ||
        (!schedule.physical.length && (schedule.physical.count || schedule.norm_merge_work)) ||
        (schedule.physical.length && schedule.physical.length > (size_t{1} << variables)))
        return cudaErrorInvalidValue;

    auto* plan = new (std::nothrow) Stage1ProofPlan{};
    if (!plan) return cudaErrorMemoryAllocation;
    auto status = allocate(&plan->state);
    if (status == cudaSuccess) status = allocate(&plan->tables);
    if (status != cudaSuccess) {
        free_stage1_proof(plan);
        return status;
    }
    const Stage1Input witness{reinterpret_cast<const uint8_t*>(&source->digits), plan->state->equality,
        &plan->state->transcript, schedule.live_digits, schedule.digit_bits, variables, basis, 1};
    if (status == cudaSuccess && schedule.physical.length)
        status = build_physical(&plan->physical, witness, schedule.physical);
    if (status == cudaSuccess && !plan->physical && !products(basis)) {
        status = prepare_stage1_range(&plan->direct, witness);
    } else if (status == cudaSuccess) {
        Stage1TreeInput largest{witness, &plan->state->claim, nullptr, nullptr, nullptr, 1, 0};
        if (plan->physical) {
            largest.norm_response = physical_response(plan->physical);
            largest.norm_response_len = schedule.physical.length;
        }
        const unsigned count = products(basis);
        status = prepare_stage1_tree(&plan->tree, largest, count ? lanes_at(basis, count - 1) : 1);
    }
    int blocks = 0;
    const auto largest_work = std::max({schedule.interstage_work[0], schedule.interstage_work[1],
                                       schedule.norm_merge_work});
    if (status == cudaSuccess && largest_work > single_block_grind_bits) {
        int device;
        status = cudaGetDevice(&device);
        if (status == cudaSuccess) status = cudaDeviceGetAttribute(&blocks, cudaDevAttrMultiProcessorCount, device);
        if (status == cudaSuccess) status = allocate(&plan->grind);
    }
    if (status == cudaSuccess) {
        const auto tables = make_tables(basis);
        status = cudaMemcpy(plan->tables, &tables, sizeof(tables), cudaMemcpyHostToDevice);
    }
    cudaStream_t stream = nullptr;
    if (status == cudaSuccess) status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (status == cudaSuccess) status = capture(*plan, witness, schedule, source, records, blocks * 4, stream, child);
    if (stream) cudaStreamDestroy(stream);
    if (status == cudaSuccess) *result = plan;
    else free_stage1_proof(plan);
    return status;
}

cudaError_t build_stage1_proof(Stage1ProofPlan** result, Stage1Schedule schedule,
                              const Stage1Source* source, Stage1Records* records) {
    return build_stage1_child(result, schedule, source, records, nullptr);
}

cudaError_t launch_stage1_proof(const Stage1ProofPlan* plan, cudaStream_t stream) {
    return plan ? cudaGraphLaunch(plan->graph, stream) : cudaErrorInvalidValue;
}

}  // namespace akita_cuda
