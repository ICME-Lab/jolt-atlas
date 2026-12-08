#include "commitment_handoff.cuh"
#include "duplex.cuh"
#include "kernel_common.cuh"
#include "opening_kernels.cuh"
#include "proof_wire.cuh"

#include <new>

namespace akita_cuda {
namespace {

constexpr size_t max_nonce_bytes = 10;

// DigestHasher under Akita's default transcript-keccak feature is SHA3-256.
// The proof sponge itself remains the ordinary Keccak overwrite duplex.
__device__ uint64_t field_digest_lane(const uint64_t* fields, unsigned count) {
    constexpr char tag[32] = "akita-pcs/field-digest/v8";
    const unsigned lane = threadIdx.x;
    uint64_t tag_word = 0;
    if (lane < 4) {
        for (unsigned byte = 0; byte < 8; ++byte)
            tag_word |= uint64_t(uint8_t(tag[lane * 8 + byte])) << (byte * 8);
    }
    uint64_t state = 0;
    for (size_t begin = 0; begin <= size_t(count) + 4; begin += 17) {
        const size_t i = begin + lane;
        uint64_t word = 0;
        if (lane < 17) {
            if (i < 4) word = tag_word;
            else if (i < size_t(count) + 4) word = fields[i - 4];
            if (begin + 17 > size_t(count) + 4) {
                if (i == size_t(count) + 4) word ^= 0x06;
                if (lane == 16) word ^= uint64_t{1} << 63;
            }
        }
        state = keccak(state ^ word, lane);
    }
    return state;
}

__global__ void put_binding(const uint64_t* payload, size_t fields, unsigned tail,
                            const uint8_t* witness, const Duplex* seed, uint8_t* proof,
                            WitnessBindingRecords* records) {
    auto* words = reinterpret_cast<uint64_t*>(proof);
    const size_t prefix = fields - tail;
    if (threadIdx.x == 0) {
        records->success = seed->absorb <= 17 && seed->squeeze <= 17;
        records->proof_bytes = 0;
        records->source = tail ? Stage1Source{} : Stage1Source{witness, records->tau0, &records->transcript};
    }
    if (seed->absorb > 17 || seed->squeeze > 17) return;

    DuplexWarp transcript(*seed);
    for (size_t start = 0; start < prefix; start += 32) {
        const unsigned take = unsigned(min(size_t{32}, prefix - start));
        uint64_t word = 0;
        if (threadIdx.x < take) {
            const size_t i = start + threadIdx.x;
            word = payload[i];
            words[i] = word;
        }
        transcript.absorb_words(word, take);
    }
    if (tail) {
        const uint64_t word = field_digest_lane(payload + prefix, tail);
        if (threadIdx.x < 4) words[prefix + threadIdx.x] = word;
        transcript.absorb_words(word, 4);
    }
    transcript.store(records->transcript);
    if (threadIdx.x == 0) records->proof_bytes = (prefix + (tail ? 4 : 0)) * 8;
}

unsigned challenge_words(unsigned count) {
    const unsigned needed = 2 * count;
    for (unsigned spare = 0;; ++spare) {
        unsigned log = 0;
        for (unsigned x = needed + spare - 1; x; x >>= 1) ++log;
        // Jolt's pooled rejection rule: 64 - ceil_log2(59) = 58.
        if ((spare + 1) * (58 - log) >= 161) return needed + spare;
    }
}

__global__ void ring_challenges(unsigned slot, unsigned count, unsigned candidates,
                                unsigned work, uint8_t* proof, WitnessBindingRecords* records) {
    if (!records->success) return;
    if (work) {
        const unsigned length = encode_nonce(proof, unsigned(records->proof_bytes), records->nonces[slot]);
        if (threadIdx.x == 0) records->proof_bytes = length;
    }
    Ext* output = slot == 0 ? &records->alpha : slot == 1 ? records->tau0 : records->tau1;
    DuplexWarp transcript(records->transcript);
    transcript.absorb_at = 0;
    unsigned accepted = 0;
    while (candidates) {
        if (transcript.squeeze_at == 17) {
            transcript.word = keccak(transcript.word, threadIdx.x);
            transcript.squeeze_at = 0;
        }
        const unsigned take = min(candidates, 17 - transcript.squeeze_at);
        const bool active = threadIdx.x < take;
        const uint64_t value = lane_word(transcript.word, active ? transcript.squeeze_at + threadIdx.x : 0);
        const unsigned mask = __ballot_sync(0xffffffffu, active && value < modulus);
        if (mask & (1u << threadIdx.x)) {
            const unsigned index = accepted + __popc(mask & ((1u << threadIdx.x) - 1));
            if (index < 2 * count) {
                if (index & 1) output[index / 2].c1 = value;
                else output[index / 2].c0 = value;
            }
        }
        accepted += __popc(mask);
        candidates -= take;
        transcript.squeeze_at += take;
    }
    transcript.store(records->transcript);
    if (threadIdx.x == 0) records->success = accepted >= 2 * count;
}

constexpr unsigned rhs_threads = 256;

__global__ void alpha_powers(const WitnessBindingRecords* binding, unsigned count, Ext* result) {
    __shared__ Ext squares[11];
    if (threadIdx.x == 0) {
        Ext value = binding->success ? binding->alpha : Ext{};
        for (auto& square_power : squares) {
            square_power = value;
            value = square(value);
        }
    }
    __syncthreads();
    for (unsigned k = threadIdx.x; k < count; k += blockDim.x) {
        Ext value{1, 0};
        for (unsigned bits = k, i = 0; bits; bits >>= 1, ++i)
            if (bits & 1) value = value * squares[i];
        result[k] = value;
    }
}

__device__ Ext block_sum_rhs(Ext value, Ext (&warp_sums)[rhs_threads / 32]) {
    for (unsigned offset = 16; offset; offset >>= 1) value = value + shuffle_down(value, offset);
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (!lane) warp_sums[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = lane < rhs_threads / 32 ? warp_sums[lane] : Ext{};
        for (unsigned offset = 16; offset; offset >>= 1) value = value + shuffle_down(value, offset);
    }
    return value;
}

__global__ void evaluate_rows(WitnessBindingRecords* binding, unsigned tau1_count,
                               const uint64_t* rhs, size_t coefficients,
                               const RingRhsRow* rows, unsigned max_width,
                               const Ext* powers, Ext* partials) {
    __shared__ Ext warp_sums[rhs_threads / 32];
    __shared__ unsigned active;
    const unsigned row = blockIdx.x;
    if (threadIdx.x == 0) active = atomicAdd(&binding->success, 0u);
    __syncthreads();
    if (!active) {
        if (threadIdx.x == 0) partials[row] = {};
        return;
    }
    const auto item = rows[row];
    if (item.offset > coefficients || item.width > coefficients - item.offset
        || (!item.must_be_zero && item.width > max_width)) {
        if (threadIdx.x == 0) {
            atomicExch(&binding->success, 0u);
            partials[row] = {};
        }
        return;
    }
    DotProduct c0{}, c1{};
    bool valid = true;
    for (unsigned i = threadIdx.x; i < item.width; i += blockDim.x) {
        const uint64_t coefficient = rhs[item.offset + i];
        valid &= coefficient < modulus && (!item.must_be_zero || coefficient == 0);
        if (!item.must_be_zero) {
            c0.accumulate(coefficient, powers[i].c0);
            c1.accumulate(coefficient, powers[i].c1);
        }
    }
    if (!valid) atomicExch(&binding->success, 0u);
    const auto sum = block_sum_rhs({c0.value(), c1.value()}, warp_sums);
    if (threadIdx.x == 0)
        partials[row] = sum * eq_table(binding->tau1, tau1_count, row);
}

__global__ void reduce_rows(const WitnessBindingRecords* binding, const Ext* partials,
                             unsigned count, Ext* claim) {
    __shared__ Ext warp_sums[rhs_threads / 32];
    Ext value{};
    if (binding->success)
        for (unsigned i = threadIdx.x; i < count; i += blockDim.x) value = value + partials[i];
    value = block_sum_rhs(value, warp_sums);
    if (threadIdx.x == 0) *claim = value;
}

} // namespace

struct WitnessBindingPlan {
    CommitmentPlan* commitment;
    CommitmentView view;
    WitnessBindingSchedule schedule;
    GrindWork* scratch{};
    unsigned blocks{};
};

cudaError_t prepare_witness_binding(WitnessBindingPlan** output, CommitmentPlan* commitment,
                                    WitnessBindingSchedule schedule) {
    if (!output) return cudaErrorInvalidValue;
    *output = nullptr;
    if (!commitment || schedule.alpha_work > 57 || schedule.tau0_work > 57 || schedule.tau1_work > 57
        || schedule.tau0_count > 32 || schedule.tau1_count > 32)
        return cudaErrorInvalidValue;
    const auto view = commitment_view(commitment);
    if (!view.input_digit_bits || view.public_coefficients > (UINT32_MAX - 3 * max_nonce_bytes) / 8
        || (schedule.terminal_tail_fields > view.public_coefficients)
        || (schedule.terminal_tail_fields && (view.outer || schedule.tau0_count || schedule.tau1_count
            || schedule.alpha_work || schedule.tau0_work || schedule.tau1_work))
        || (!schedule.terminal_tail_fields && (!view.outer || !schedule.tau0_count))
        || (!schedule.tau1_count && schedule.tau1_work))
        return cudaErrorInvalidValue;
    auto* plan = new (std::nothrow) WitnessBindingPlan{commitment, view, schedule};
    if (!plan) return cudaErrorMemoryAllocation;
    if (schedule.alpha_work > single_block_grind_bits || schedule.tau0_work > single_block_grind_bits
        || schedule.tau1_work > single_block_grind_bits) {
        int device, blocks;
        auto status = cudaGetDevice(&device);
        if (status == cudaSuccess) status = cudaDeviceGetAttribute(&blocks, cudaDevAttrMultiProcessorCount, device);
        if (status == cudaSuccess) status = cudaMalloc(&plan->scratch, sizeof(GrindWork));
        if (status != cudaSuccess) {
            free_witness_binding(plan);
            return status;
        }
        plan->blocks = unsigned(blocks);
    }
    *output = plan;
    return cudaSuccess;
}

size_t witness_binding_capacity(const WitnessBindingPlan* plan) {
    if (!plan) return 0;
    const auto s = plan->schedule;
    if (s.terminal_tail_fields) return (plan->view.public_coefficients - s.terminal_tail_fields + 4) * 8;
    return plan->view.public_coefficients * 8 + max_nonce_bytes *
        (unsigned(s.alpha_work != 0) + unsigned(s.tau0_work != 0) + unsigned(s.tau1_work != 0));
}

WitnessBindingSchedule witness_binding_schedule(const WitnessBindingPlan* plan) {
    return plan ? plan->schedule : WitnessBindingSchedule{};
}

unsigned witness_binding_digit_bits(const WitnessBindingPlan* plan) {
    return plan ? plan->view.input_digit_bits : 0;
}

cudaError_t record_witness_binding(const WitnessBindingPlan* plan, const uint8_t* witness,
                                   size_t digits, const Duplex* seed, uint8_t* proof,
                                   size_t capacity, WitnessBindingRecords* records, cudaStream_t stream) {
    if (!plan || !seed || !proof || reinterpret_cast<uintptr_t>(proof) % 8
        || !records || capacity < witness_binding_capacity(plan))
        return cudaErrorInvalidValue;
    auto status = record_commitment(plan->commitment, witness, digits, stream);
    if (status != cudaSuccess) return status;
    const auto s = plan->schedule;
    put_binding<<<1, 32, 0, stream>>>(plan->view.public_payload, plan->view.public_coefficients,
                                     s.terminal_tail_fields, witness, seed, proof, records);
    status = cudaGetLastError();
    if (status != cudaSuccess || s.terminal_tail_fields) return status;
    const unsigned work[] = {s.alpha_work, s.tau0_work, s.tau1_work};
    const unsigned count[] = {1, s.tau0_count, s.tau1_count};
    for (unsigned i = 0; i < 3 && status == cudaSuccess; ++i) {
        if (!count[i]) continue;
        status = record_grind(&records->transcript, work[i], plan->blocks, plan->scratch,
                              records->nonces + i, &records->success, stream);
        if (status != cudaSuccess) return status;
        ring_challenges<<<1, 32, 0, stream>>>(i, count[i], challenge_words(count[i]), work[i], proof, records);
        status = cudaGetLastError();
    }
    return status;
}

cudaError_t record_ring_rhs_claim(WitnessBindingRecords* binding, unsigned tau1_count,
                                 const uint64_t* rhs, size_t rhs_coefficients,
                                 const RingRhsRow* rows, unsigned row_count,
                                 unsigned max_width, Ext* powers, Ext* partials,
                                 Ext* claim, cudaStream_t stream) {
    if (!binding || !rhs || !rhs_coefficients || !rows || !row_count || row_count > INT32_MAX
        || tau1_count > 32 || row_count > (uint64_t{1} << tau1_count)
        || !max_width || max_width > 2048 || !powers || !partials || !claim)
        return cudaErrorInvalidValue;
    alpha_powers<<<1, rhs_threads, 0, stream>>>(binding, max_width, powers);
    evaluate_rows<<<row_count, rhs_threads, 0, stream>>>(binding, tau1_count, rhs, rhs_coefficients,
                                                        rows, max_width, powers, partials);
    reduce_rows<<<1, rhs_threads, 0, stream>>>(binding, partials, row_count, claim);
    return cudaGetLastError();
}

void free_witness_binding(WitnessBindingPlan* plan) {
    if (!plan) return;
    if (plan->scratch) cudaFree(plan->scratch);
    delete plan;
}

} // namespace akita_cuda
