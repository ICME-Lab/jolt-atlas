#include "fold_prefix.cuh"
#include "coefficient_packing.cuh"
#include "eor.cuh"
#include "fold_response.cuh"
#include "fold_search.cuh"
#include "opening_wire.cuh"
#include "terminal.cuh"
#include "terminal_opening.cuh"
#include "witness.cuh"
#include "range_math.cuh"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace akita_cuda;

static constexpr Ext one{1, 0};

static void check(cudaError_t error) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
        std::exit(1);
    }
}

static void require(bool condition, const char* what, unsigned round = 0) {
    if (!condition) {
        std::fprintf(stderr, "%s (round %u)\n", what, round);
        std::exit(1);
    }
}

static bool same(Ext a, Ext b) { return a.c0 == b.c0 && a.c1 == b.c1; }

template <typename T>
class Buffer {
public:
    explicit Buffer(size_t count) { check(cudaMalloc(&device, count * sizeof(T))); }
    ~Buffer() { cudaFree(device); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void upload(const T* src, size_t count = 1) {
        check(cudaMemcpy(device, src, count * sizeof(T), cudaMemcpyHostToDevice));
    }

    void download(T* dst, size_t count = 1) {
        check(cudaMemcpy(dst, device, count * sizeof(T), cudaMemcpyDeviceToHost));
    }

    T* device{};
};

// Scalar coordinate-form Keccak for the CPU comparison.
static void permute(uint64_t* words) {
    constexpr unsigned rotations[25] = {
        0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21,
        8, 18, 2, 61, 56, 14,
    };
    auto rotate = [](uint64_t x, unsigned n) { return n ? (x << n) | (x >> (64 - n)) : x; };
    uint8_t lfsr = 1;
    for (unsigned round = 0; round < 24; ++round) {
        uint64_t parity[5]{}, shuffled[25]{};
        for (unsigned i = 0; i < 25; ++i) parity[i % 5] ^= words[i];
        for (unsigned y = 0; y < 5; ++y) {
            for (unsigned x = 0; x < 5; ++x) {
                const unsigned i = x + 5 * y;
                const uint64_t theta = words[i] ^ parity[(x + 4) % 5] ^ rotate(parity[(x + 1) % 5], 1);
                shuffled[y + 5 * ((2 * x + 3 * y) % 5)] = rotate(theta, rotations[i]);
            }
        }
        for (unsigned y = 0; y < 25; y += 5) {
            for (unsigned x = 0; x < 5; ++x) {
                words[y + x] = shuffled[y + x] ^
                    ((~shuffled[y + (x + 1) % 5]) & shuffled[y + (x + 2) % 5]);
            }
        }
        for (unsigned j = 0; j < 7; ++j) {
            if (lfsr & 1) words[0] ^= uint64_t{1} << ((1u << j) - 1);
            lfsr = uint8_t((lfsr << 1) ^ (lfsr & 128 ? 0x71 : 0));
        }
    }
}

static void absorb_word(Duplex& state, uint64_t word) {
    state.squeeze = 17;
    if (state.absorb == 17) {
        permute(state.words);
        state.absorb = 0;
    }
    state.words[state.absorb++] = word;
}

static void absorb(Duplex& state, Ext value) {
    absorb_word(state, value.c0);
    absorb_word(state, value.c1);
}

static Ext sample(Duplex& state) {
    state.absorb = 0;
    unsigned selected = 0;
    uint64_t out[2]{};
    for (unsigned i = 0; i < 4; ++i) {
        if (state.squeeze == 17) {
            permute(state.words);
            state.squeeze = 0;
        }
        const uint64_t word = state.words[state.squeeze++];
        if (word < modulus && selected < 2) out[selected++] = word;
    }
    require(selected == 2, "challenge pool exhausted");
    return {out[0], out[1]};
}

static Ext eq_at(Ext t, Ext x) { return one - t + (t + t - one) * x; }

static Ext eq_at_bits(const std::vector<Ext>& point, unsigned start, size_t bits) {
    Ext result = one;
    for (unsigned i = start; i < point.size(); ++i) {
        result = result * (bits & 1 ? point[i] : one - point[i]);
        bits >>= 1;
    }
    return result;
}

static Ext formula(Ext w, Ext weight, Ext eq) { return eq * (w * (w + one)) + w * weight; }

static void run(unsigned n, unsigned digit_bits, unsigned start, unsigned factor_bits = 0,
                bool compressed = false, bool dense_linear = true, unsigned trace_bits = 0,
                size_t linear_live = 0, size_t witness_live = 0) {
    const size_t size = size_t{1} << n;
    const size_t live = witness_live ? witness_live : size - 3;
    std::mt19937_64 random(n);
    auto ext = [&] { return Ext{random() % modulus, random() % modulus}; };
    std::vector<uint8_t> digits((live * digit_bits + 7) / 8);
    std::vector<Ext> w(size), weight(size), point(n);
    for (auto& r : point) r = ext();
    if (dense_linear) for (size_t i = 0; i < (linear_live ? linear_live : size); ++i) weight[i] = ext();
    const std::vector<Ext> linear_weight = weight;
    const size_t coeff_count = size_t{1} << factor_bits;
    std::vector<Ext> coefficients(coeff_count), lanes(factor_bits ? size / coeff_count : 1);
    if (factor_bits) {
        for (auto& r : coefficients) r = ext();
        for (auto& r : lanes) r = ext();
        for (size_t i = 0; i < size; ++i) weight[i] = weight[i] + coefficients[i % coeff_count] * lanes[i / coeff_count];
    }
    const size_t trace_width = size_t{1} << trace_bits;
    const unsigned trace_lanes = trace_bits ? (size / trace_width - 1) : 0;
    constexpr unsigned source_lanes = 3;
    std::vector<Ext> traces(trace_width * source_lanes);
    std::vector<uint32_t> trace_offsets{0};
    std::vector<TraceTerm> trace_terms;
    if (trace_bits) {
        for (auto& r : traces) r = ext();
        for (unsigned lane = 0; lane < trace_lanes; ++lane) {
            for (unsigned term = 0; term < lane % 3; ++term) {
                const unsigned source = (lane + term) % source_lanes;
                const Ext factor = ext();
                trace_terms.push_back({source, factor});
                for (size_t j = 0; j < trace_width; ++j) {
                    const size_t i = lane * trace_width + j;
                    weight[i] = weight[i] + factor * traces[source * trace_width + j];
                }
            }
            trace_offsets.push_back(trace_terms.size());
        }
    }
    std::vector<uint32_t> indices;
    std::vector<SparseWeight> sparse;
    std::vector<Ext> binary(size);
    if (compressed) {
        for (size_t i = 0; i < size; ++i) {
            if (i % 17 < 3) {
                const SparseWeight v{ext(), ext()};
                indices.push_back(uint32_t(i));
                sparse.push_back(v);
                weight[i] = weight[i] + v.linear;
                binary[i] = v.binary;
            }
        }
    }
    for (size_t i = 0; i < live; ++i) {
        const unsigned raw = unsigned(random()) & ((1u << digit_bits) - 1);
        const unsigned sign = 1u << (digit_bits - 1);
        w[i] = signed_digit(int(raw ^ sign) - int(sign));
        for (unsigned j = 0; j < digit_bits; ++j) {
            const size_t bit = i * digit_bits + j;
            digits[bit / 8] |= ((raw >> j) & 1) << (bit % 8);
        }
    }
    const Ext gamma = ext();
    Ext claim{};
    for (size_t i = 0; i < live; ++i) {
        claim = claim + formula(w[i], weight[i], gamma * eq_at_bits(point, 0, i) + binary[i]);
    }

    Duplex transcript{};
    for (auto& word : transcript.words) word = random();
    transcript.absorb = start;
    transcript.squeeze = 17;

    Buffer<uint8_t> d_digits(digits.size());
    const size_t dense_count = linear_live ? linear_live : size;
    Buffer<Ext> d_weight(dense_linear ? dense_count : 1), d_point(n), d_claim(1), d_gamma(1), d_challenges(n),
                d_evaluation(1), d_final(1);
    Buffer<Ext> d_coefficients(coeff_count), d_lanes(lanes.size());
    Buffer<SparseWeight> d_sparse(compressed ? sparse.size() : 1);
    Buffer<Ext> d_traces(traces.size());
    Buffer<uint32_t> d_offsets(trace_offsets.size());
    Buffer<TraceTerm> d_terms(trace_bits ? trace_terms.size() : 1);
    Buffer<Duplex> d_seed(1), d_transcript(1);
    Buffer<Round> d_messages(n);
    Buffer<unsigned> d_success(1);
    d_digits.upload(digits.data(), digits.size());
    if (dense_linear) d_weight.upload(linear_weight.data(), dense_count);
    if (factor_bits) {
        d_coefficients.upload(coefficients.data(), coefficients.size());
        d_lanes.upload(lanes.data(), lanes.size());
    }
    if (compressed) d_sparse.upload(sparse.data(), sparse.size());
    TraceWeights trace{};
    if (trace_bits) {
        d_traces.upload(traces.data(), traces.size());
        d_offsets.upload(trace_offsets.data(), trace_offsets.size());
        d_terms.upload(trace_terms.data(), trace_terms.size());
        trace = {d_traces.device, d_offsets.device, d_terms.device, source_lanes, trace_lanes, trace_bits};
    }
    d_point.upload(point.data(), n);
    d_claim.upload(&claim);
    d_gamma.upload(&gamma);
    d_seed.upload(&transcript);

    Stage2Plan* plan = nullptr;
    check(build_stage2(&plan, {d_digits.device, dense_linear ? d_weight.device : nullptr, d_point.device,
                              d_seed.device, d_claim.device, d_gamma.device, live, digit_bits, n,
                              factor_bits ? d_coefficients.device : nullptr,
                              factor_bits ? d_lanes.device : nullptr, factor_bits, 0,
                              compressed ? indices.data() : nullptr,
                              compressed ? d_sparse.device : nullptr, sparse.size(), trace, linear_live},
                        {d_messages.device, d_challenges.device, d_evaluation.device, d_final.device,
                         d_transcript.device, d_success.device}));
    check(launch_stage2(plan, nullptr));
    check(launch_stage2(plan, nullptr));
    check(cudaDeviceSynchronize());
    free_stage2(plan);

    unsigned success;
    d_success.download(&success);
    require(success == 1, "terminal relation mismatch");
    std::vector<Round> rounds(n);
    std::vector<Ext> challenges(n);
    d_messages.download(rounds.data(), n);
    d_challenges.download(challenges.data(), n);

    // Compare evaluations directly, without the CUDA coefficient identities.
    absorb(transcript, claim);
    Ext prefix = gamma;
    for (unsigned round = 0; round < n; ++round) {
        const Round msg = rounds[round];
        const Ext linear = claim - msg.constant - msg.constant - msg.quadratic - msg.cubic;
        for (unsigned x = 0; x < 4; ++x) {
            const Ext t{x, 0};
            Ext sum{};
            for (size_t i = 0; i < w.size() / 2; ++i) {
                const Ext eq = prefix * eq_at(point[round], t) * eq_at_bits(point, round + 1, i)
                               + fold(binary[2 * i], binary[2 * i + 1], t);
                sum = sum + formula(fold(w[2 * i], w[2 * i + 1], t),
                                    fold(weight[2 * i], weight[2 * i + 1], t), eq);
            }
            require(same(sum, msg.constant + t * (linear + t * (msg.quadratic + t * msg.cubic))),
                    "round polynomial differs from direct summation", round);
        }
        absorb(transcript, msg.constant);
        absorb(transcript, msg.quadratic);
        absorb(transcript, msg.cubic);
        const Ext r = sample(transcript);
        require(same(r, challenges[round]), "challenge differs from CPU duplex", round);
        claim = msg.constant + r * (linear + r * (msg.quadratic + r * msg.cubic));
        prefix = prefix * eq_at(point[round], r);
        for (size_t i = 0; i < w.size() / 2; ++i) {
            w[i] = fold(w[2 * i], w[2 * i + 1], r);
            weight[i] = fold(weight[2 * i], weight[2 * i + 1], r);
            binary[i] = fold(binary[2 * i], binary[2 * i + 1], r);
        }
        w.resize(w.size() / 2);
        weight.resize(weight.size() / 2);
        binary.resize(binary.size() / 2);
    }
    Ext witness, final_claim;
    Duplex final_state;
    d_evaluation.download(&witness);
    d_final.download(&final_claim);
    d_transcript.download(&final_state);
    require(same(witness, w[0]), "witness evaluation mismatch");
    require(same(final_claim, claim), "final claim mismatch");
    require(std::memcmp(&final_state, &transcript, sizeof(Duplex)) == 0, "duplex state mismatch");
    std::printf("Stage 2 passed at 2^%u entries (%u-bit digits)\n", n, digit_bits);
}

static Ext range_eval(Ext input, unsigned basis) {
    Ext result = one;
    for (unsigned i = 0; i < basis / 2; ++i) result = result * (input - Ext{i * (i + 1), 0});
    return result;
}

static void run_range(unsigned n, unsigned basis, size_t live, bool bad_digit = false) {
    const size_t size = size_t{1} << n;
    const unsigned digit_bits = basis == 4 ? 3 : 5;
    const unsigned degree = basis / 2;
    std::mt19937_64 random(n + basis);
    auto ext = [&] { return Ext{random() % modulus, random() % modulus}; };
    std::vector<uint8_t> digits((live * digit_bits + 7) / 8);
    std::vector<Ext> image(size), point(n);
    for (auto& r : point) r = ext();
    for (size_t i = 0; i < live; ++i) {
        // Favor repeated nonzero classes to exercise grouped histogram updates.
        const int value = bad_digit && i == 0 ? int(degree) :
            (i % 64 < 32 ? 1 : int(random() % basis) - int(degree));
        const unsigned raw = unsigned(value) & ((1u << digit_bits) - 1);
        image[i] = {uint64_t(value * (value + 1)), 0};
        for (unsigned j = 0; j < digit_bits; ++j) {
            const size_t bit = i * digit_bits + j;
            digits[bit / 8] |= ((raw >> j) & 1) << (bit % 8);
        }
    }

    Duplex transcript{};
    for (auto& word : transcript.words) word = random();
    transcript.absorb = 16;
    transcript.squeeze = 17;

    Buffer<uint8_t> d_digits(digits.size());
    Buffer<Ext> d_point(n), d_challenges(n), d_image(1), d_final(1);
    Buffer<Duplex> d_seed(1), d_transcript(1);
    Buffer<RangeRound> d_messages(n);
    Buffer<unsigned> d_success(1);
    d_digits.upload(digits.data(), digits.size());
    d_point.upload(point.data(), n);
    d_seed.upload(&transcript);
    Stage1Plan* plan = nullptr;
    check(build_stage1(&plan, {d_digits.device, d_point.device, d_seed.device, live, digit_bits, n, basis},
                              {d_messages.device, d_challenges.device, d_image.device, d_final.device,
                               d_transcript.device, d_success.device}));
    check(launch_stage1(plan, nullptr));
    check(launch_stage1(plan, nullptr));
    check(cudaDeviceSynchronize());
    free_stage1(plan);

    unsigned success;
    d_success.download(&success);
    require(success == !bad_digit, "direct range acceptance mismatch");
    if (bad_digit) return;

    std::vector<RangeRound> rounds(n);
    std::vector<Ext> challenges(n);
    d_messages.download(rounds.data(), n);
    d_challenges.download(challenges.data(), n);
    absorb(transcript, {});
    Ext claim{};
    for (unsigned round = 0; round < n; ++round) {
        Ext at_one{};
        for (unsigned i = 0; i < degree; ++i) {
            at_one = at_one + rounds[round].terms[i];
            absorb(transcript, rounds[round].terms[i]);
        }
        for (unsigned i = degree; i < 4; ++i) {
            require(same(rounds[round].terms[i], {}), "unexpected coefficient", round);
        }
        const auto polynomial = [&](Ext t) {
            Ext sum{};
            for (unsigned i = degree; i > 0; --i) sum = (sum + rounds[round].terms[i - 1]) * t;
            return claim - point[round] * at_one + sum;
        };

        std::vector<Ext> weights(1, one);
        for (unsigned i = n; i > round + 1; --i) {
            const size_t count = weights.size();
            weights.resize(2 * count);
            for (size_t j = count; j > 0; --j) {
                const Ext weight = weights[j - 1];
                weights[2 * (j - 1)] = weight * (one - point[i - 1]);
                weights[2 * (j - 1) + 1] = weight * point[i - 1];
            }
        }
        for (unsigned x = 0; x <= degree; ++x) {
            const Ext t{x, 0};
            Ext expected{};
            for (size_t i = 0; i < weights.size(); ++i) {
                expected = expected + weights[i] * range_eval(fold(image[2 * i], image[2 * i + 1], t), basis);
            }
            require(same(expected, polynomial(t)), "range polynomial differs from direct summation", round);
        }
        const Ext r = sample(transcript);
        require(same(r, challenges[round]), "range challenge differs from CPU duplex", round);
        claim = polynomial(r);
        const size_t half = image.size() / 2;
        for (size_t i = 0; i < half; ++i) image[i] = fold(image[2 * i], image[2 * i + 1], r);
        image.resize(half);
    }
    Ext final_image, final_claim;
    Duplex final_state;
    d_image.download(&final_image);
    d_final.download(&final_claim);
    d_transcript.download(&final_state);
    require(same(image[0], final_image) && same(claim, final_claim), "final range claim mismatch");
    require(std::memcmp(&final_state, &transcript, sizeof(Duplex)) == 0, "range duplex state mismatch");
    std::printf("Stage 1 passed at 2^%u entries (basis %u)\n", n, basis);
}

// Compare the canonical Stage 1 product or batched leaf against direct
// evaluations of each polynomial, including the fused direct norm route.
static void run_tree(unsigned n, unsigned basis, unsigned arity, unsigned lanes, bool norm) {
    using Row = std::array<Ext, 8>;
    const size_t size = size_t{1} << n;
    const size_t live = size / 2 + 3;
    const size_t response_len = size / 8 + 1;
    const unsigned degree = arity ? arity : 4;
    std::mt19937_64 random(n + basis + lanes);
    auto ext = [&] { return Ext{random() % modulus, random() % modulus}; };
    std::vector<Ext> point(n), class_nodes(basis / 2 * lanes), parents(arity ? lanes / arity : 1);
    std::array<Ext, 5> leaf{};
    for (auto& tau : point) tau = ext();
    for (auto& weight : parents) weight = ext();
    for (auto& c : leaf) c = ext();
    for (unsigned c = 0; c < basis / 2; ++c) {
        for (unsigned lane = 0; lane < lanes; ++lane) {
            Ext value = one;
            const unsigned span = basis / (2 * lanes);
            for (unsigned j = 0; j < span; ++j) value = value * (range_image(c) - range_image(lane * span + j));
            class_nodes[c * lanes + lane] = value;
        }
    }
    const auto evaluate = [&](Row row) {
        Ext result{};
        if (arity) {
            for (unsigned parent = 0; parent < lanes / arity; ++parent) {
                Ext value = parents[parent];
                for (unsigned i = 0; i < arity; ++i) value = value * row[parent * arity + i];
                result = result + value;
            }
        } else {
            for (unsigned i = 5; i > 0; --i) result = result * row[0] + leaf[i - 1];
        }
        return result;
    };
    const auto fold_row = [&](Row a, Row b, Ext at) {
        for (unsigned lane = 0; lane < lanes; ++lane) a[lane] = fold(a[lane], b[lane], at);
        return a;
    };
    std::vector<Row> rows(size);
    std::vector<uint8_t> digits(live);
    for (size_t i = 0; i < size; ++i) {
        const unsigned c = i < live ? unsigned(random() % (basis / 2)) : 0;
        if (i < live) digits[i] = uint8_t(i % 2 ? -int(c) - 1 : int(c));
        for (unsigned j = 0; j < lanes; ++j) rows[i][j] = arity ? class_nodes[c * lanes + j] : range_image(c);
    }
    std::vector<Ext> response(size);
    for (size_t i = 0; i < response_len; ++i) response[i] = signed_digit(int(random() % 99) - 49);
    const Ext merge = ext();
    Ext claim{}, norm_claim{};
    for (size_t i = 0; i < size; ++i) {
        claim = claim + eq_at_bits(point, 0, i) * evaluate(rows[i]);
        norm_claim = norm_claim + square(response[i]);
    }
    const Ext range_claim = claim;
    if (norm) claim = claim + merge * norm_claim;
    Duplex seed{};
    for (auto& word : seed.words) word = random();
    seed.absorb = 15;
    seed.squeeze = 17;
    Buffer<Ext> d_point(n), d_nodes(class_nodes.size()), d_parents(parents.size()), d_leaf(5);
    Buffer<Ext> d_claim(1), d_range_claim(1), d_merge(1), d_response(response_len), d_challenge(n);
    Buffer<Ext> d_terminal(lanes), d_final(1), d_norm_evaluation(1);
    Buffer<uint8_t> d_digits(digits.size());
    Buffer<Duplex> d_seed(1), d_end(1);
    Buffer<unsigned> d_success(1);
    Buffer<RangeRound> d_message(n);
    Buffer<NormRound> d_norm_message(n);
    d_digits.upload(digits.data(), digits.size());
    d_nodes.upload(class_nodes.data(), class_nodes.size());
    d_parents.upload(parents.data(), parents.size());
    d_leaf.upload(leaf.data(), leaf.size());
    d_response.upload(response.data(), response_len);
    d_claim.upload(&claim);
    d_range_claim.upload(&range_claim);
    d_merge.upload(&merge);
    d_point.upload(point.data(), n);
    d_seed.upload(&seed);
    Stage1TreePlan* plan = nullptr;
    check(build_stage1_tree(&plan, {{d_digits.device, d_point.device, d_seed.device, live, 8, n, basis},
        d_claim.device, d_nodes.device, d_parents.device, d_leaf.device, lanes, arity,
        norm ? d_response.device : nullptr, norm ? response_len : 0, norm ? d_range_claim.device : nullptr,
        norm ? d_merge.device : nullptr}, {d_message.device, d_challenge.device, d_terminal.device,
        d_final.device, d_end.device, d_success.device, norm ? d_norm_message.device : nullptr,
        norm ? d_norm_evaluation.device : nullptr}));
    check(launch_stage1_tree(plan, nullptr));
    check(cudaDeviceSynchronize());
    free_stage1_tree(plan);
    unsigned success;
    d_success.download(&success);
    require(success == 1, "tree sumcheck terminal check failed");
    std::vector<RangeRound> messages(n);
    std::vector<NormRound> norm_messages(n);
    std::vector<Ext> challenges(n);
    d_message.download(messages.data(), n);
    d_norm_message.download(norm_messages.data(), n);
    d_challenge.download(challenges.data(), n);
    absorb(seed, claim);
    Ext prefix = one;
    for (unsigned round = 0; round < n; ++round) {
        const unsigned bound = norm ? 5 : degree;
        std::array<Ext, 6> poly{};
        Ext sum{};
        if (norm) {
            poly[0] = norm_messages[round].terms[0];
            absorb(seed, poly[0]);
            for (unsigned j = 2; j <= bound; ++j) {
                poly[j] = norm_messages[round].terms[j - 1];
                sum = sum + poly[j];
                absorb(seed, poly[j]);
            }
            poly[1] = claim - poly[0] - poly[0] - sum;
        } else {
            for (unsigned j = 1; j <= bound; ++j) {
                poly[j] = messages[round].terms[j - 1];
                sum = sum + poly[j];
                absorb(seed, poly[j]);
            }
            poly[0] = claim - point[round] * sum;
        }
        const auto eval_poly = [&](Ext x) {
            Ext value{};
            for (int j = int(bound); j >= 0; --j) value = value * x + poly[j];
            return value;
        };
        for (unsigned at = 0; at <= bound; ++at) {
            Ext q{}, l2{}, x{at, 0};
            for (size_t i = 0; i < rows.size() / 2; ++i) {
                q = q + eq_at_bits(point, round + 1, i) * evaluate(fold_row(rows[2 * i], rows[2 * i + 1], x));
                if (norm) l2 = l2 + square(fold(response[2 * i], response[2 * i + 1], x));
            }
            if (norm) q = q * prefix * eq_at(point[round], x) + merge * l2;
            require(same(q, eval_poly(x)), "tree polynomial differs from direct sum", round);
        }
        const auto challenge = sample(seed);
        require(same(challenge, challenges[round]), "tree challenge differs from CPU duplex", round);
        claim = eval_poly(challenge);
        prefix = prefix * eq_at(point[round], challenge);
        for (size_t i = 0; i < rows.size() / 2; ++i) {
            rows[i] = fold_row(rows[2 * i], rows[2 * i + 1], challenge);
            response[i] = fold(response[2 * i], response[2 * i + 1], challenge);
        }
        rows.resize(rows.size() / 2);
    }
    Row terminal{};
    Ext final_claim{}, norm_evaluation{};
    Duplex end{};
    d_terminal.download(terminal.data(), lanes);
    d_final.download(&final_claim);
    d_end.download(&end);
    for (unsigned lane = 0; lane < lanes; ++lane) require(same(terminal[lane], rows[0][lane]), "tree child claim mismatch");
    if (norm) {
        d_norm_evaluation.download(&norm_evaluation);
        require(same(norm_evaluation, response[0]), "physical response evaluation mismatch");
    }
    require(same(final_claim, claim), "tree final claim mismatch");
    require(std::memcmp(&end, &seed, sizeof(Duplex)) == 0, "tree duplex state mismatch");
}

// Read the wire proof, independently recompute the round sums and carry the
// scalar Keccak transcript over each substage. No CUDA round buffers are used.
struct ProofReader {
    const uint8_t* proof;
    unsigned size;
    Duplex transcript;
    unsigned offset = 0;

    uint64_t word() {
        require(offset + 8 <= size, "opening proof truncated");
        uint64_t result = 0;
        for (unsigned j = 0; j < 8; ++j) result |= uint64_t(proof[offset++]) << (8 * j);
        return result;
    }

    Ext field() {
        const Ext value{word(), word()};
        require(value.c0 < modulus && value.c1 < modulus, "noncanonical field atom");
        absorb(transcript, value);
        return value;
    }

    Ext challenge(unsigned work) {
        if (work) {
            uint64_t nonce = 0;
            unsigned shift = 0, byte;
            do {
                require(offset < size && shift < 63, "invalid opening work record");
                byte = proof[offset++];
                nonce |= uint64_t(byte & 127) << shift;
                shift += 7;
            } while (byte & 128);
            require(shift == 7 || byte != 0, "noncanonical nonce");
            for (uint64_t trial = 0; trial <= nonce; ++trial) {
                auto state = transcript;
                if (state.absorb == 17) {
                    permute(state.words);
                    state.absorb = 0;
                }
                state.words[state.absorb] = trial;
                permute(state.words);
                if (state.words[0] & ((1u << work) - 1)) continue;
                require(trial == nonce, "CUDA did not choose the first valid nonce");
                state.absorb = 0;
                state.squeeze = 1;
                transcript = state;
                return sample(transcript);
            }
            require(false, "invalid stage 1 work");
        }
        return sample(transcript);
    }
};

static void check_eor(unsigned n, unsigned ring_bits, unsigned work, bool reject = false) {
    constexpr unsigned bits = 3;
    const size_t count = size_t{1} << n;
    const size_t live = n == 1 ? count : count - 3;
    std::vector<uint8_t> digits((live * bits + 7) / 8);
    std::vector<Ext> point(n), packed(count / 2), equality(count / 2);
    std::mt19937_64 random(0xe012 + n);
    for (auto& r : point) r = {random() % modulus, random() % modulus};
    for (size_t i = 0; i < live; ++i) {
        const int x = int(random() % 8) - 4;
        const uint64_t field = x < 0 ? modulus - uint64_t(-x) : unsigned(x);
        if (i & 1) packed[i / 2].c1 = field;
        else packed[i / 2].c0 = field;
        for (unsigned b = 0; b < bits; ++b)
            digits[(i * bits + b) / 8] |= (unsigned(x) >> b & 1) << ((i * bits + b) % 8);
    }
    Ext partials[2]{};
    for (size_t i = 0; i < equality.size(); ++i) {
        const Ext w = equality[i] = eq_at_bits(point, 1, i);
        partials[0] = partials[0] + w * Ext{packed[i].c0, 0};
        partials[1] = partials[1] + w * Ext{packed[i].c1, 0};
    }
    const Ext opening = fold(partials[0], partials[1], point[0]) + (reject ? one : Ext{});
    Duplex seed{};
    seed.squeeze = 17;
    Buffer<uint8_t> device_digits(digits.size());
    Buffer<Ext> device_point(n), device_opening(1);
    Buffer<Duplex> device_seed(1);
    Buffer<EorRecords> device_records(1);
    device_digits.upload(digits.data(), digits.size());
    device_point.upload(point.data(), n);
    device_opening.upload(&opening);
    device_seed.upload(&seed);
    EorPlan* plan = nullptr;
    check(prepare_eor(&plan, {device_digits.device, device_point.device, device_opening.device,
                             device_seed.device, live, bits, n, ring_bits, work}, device_records.device));
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    check(record_eor(plan, stream));
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    EorRecords records{};
    device_records.download(&records);
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
    free_eor(plan);
    if (reject) {
        require(!records.success && !records.proof_size, "EOR accepted a false input opening");
        return;
    }
    require(records.success && records.proof_size <= eor_proof_capacity, "EOR failed");
    ProofReader proof{records.proof, records.proof_size, seed};
    absorb(proof.transcript, opening);
    require(same(proof.field(), partials[0]) && same(proof.field(), partials[1]), "EOR column partials");
    const Ext eta = proof.challenge(work);
    require(same(eta, records.eta), "EOR eta");
    Ext claim = fold({partials[0].c0, partials[1].c0}, {partials[0].c1, partials[1].c1}, eta);
    require(same(claim, records.input_claim), "EOR public claim");
    absorb(proof.transcript, claim);
    for (auto& w : equality) w = (one - eta) * Ext{w.c0, 0} + eta * Ext{w.c1, 0};
    for (unsigned round = 0; round < n - 1; ++round) {
        Ext c{}, q{}, at_one{};
        for (size_t i = 0; i < packed.size(); i += 2) {
            c = c + packed[i] * equality[i];
            at_one = at_one + packed[i + 1] * equality[i + 1];
            q = q + (packed[i + 1] - packed[i]) * (equality[i + 1] - equality[i]);
        }
        require(same(c, proof.field()) && same(q, proof.field()) && same(c + at_one, claim), "EOR round");
        const Ext r = proof.challenge(0);
        const unsigned physical_bit = round + unsigned(round >= ring_bits - 1);
        require(same(r, records.point[physical_bit]), "EOR point ordering");
        claim = c + r * (at_one - c - q + r * q);
        for (size_t i = 0; i < packed.size() / 2; ++i) {
            packed[i] = fold(packed[2 * i], packed[2 * i + 1], r);
            equality[i] = fold(equality[2 * i], equality[2 * i + 1], r);
        }
        packed.resize(packed.size() / 2);
        equality.resize(equality.size() / 2);
    }
    require(same(records.point[ring_bits - 1], Ext{}), "EOR subfield coordinate");
    require(same(packed[0] * equality[0], claim) && same(proof.field(), claim) &&
            same(records.final_claim, claim) && same(records.packed_evaluation, packed[0]) &&
            same(records.factor, equality[0]) && proof.offset == records.proof_size &&
            !std::memcmp(&proof.transcript, &records.transcript, sizeof(Duplex)), "EOR final handoff");
}

static void check_terminal(unsigned low_bits, bool reject) {
    constexpr unsigned count = 1031, cap = 4096;
    std::vector<int64_t> response(count);
    Wide norm{};
    std::vector<uint8_t> expected(4);
    size_t next_bit = 32;
    const auto push = [&](bool bit) {
        if (next_bit / 8 == expected.size()) expected.push_back(0);
        expected[next_bit / 8] |= unsigned(bit) << (next_bit % 8);
        ++next_bit;
    };
    for (unsigned i = 0; i < count; ++i) {
        const int64_t value = response[i] = int(i * 17 % 33) - 16;
        norm.lo += value * value;
        const uint64_t code = value < 0 ? 2 * uint64_t(-value) - 1 : 2 * uint64_t(value);
        for (unsigned j = 0; j < code >> low_bits; ++j) push(true);
        push(false);
        for (unsigned j = 0; j < low_bits; ++j) push((code >> j) & 1);
    }
    const unsigned bytes = unsigned(expected.size() - 4);
    for (unsigned k = 0; k < 4; ++k) expected[k] = uint8_t(bytes >> (8 * k));
    Duplex transcript{};
    transcript.squeeze = 17;
    Buffer<int64_t> values(count);
    Buffer<Duplex> seed(1);
    Buffer<TerminalRecords> output(1);
    values.upload(response.data(), count);
    seed.upload(&transcript);
    TerminalPlan* plan = nullptr;
    const Wide norm_cap{norm.lo - unsigned(reject), 0};
    check(prepare_terminal(&plan, {values.device, seed.device, count, low_bits, 6, cap, 16, norm_cap, true},
                           output.device));
    Buffer<uint8_t> proof(terminal_proof_capacity(plan));
    check(record_terminal(plan, proof.device, terminal_proof_capacity(plan), nullptr));
    check(cudaDeviceSynchronize());
    TerminalRecords records{};
    output.download(&records);
    free_terminal(plan);
    require(records.l2_sq.hi == 0 && records.l2_sq.lo == norm.lo, "terminal norm");
    if (reject) {
        require(!records.success && !records.proof_size, "terminal accepted over-budget norm");
        return;
    }
    require(records.success && records.proof_size == expected.size(), "terminal size");
    std::vector<uint8_t> actual(records.proof_size);
    proof.download(actual.data(), actual.size());
    require(actual == expected, "terminal encoding");
    absorb_word(transcript, bytes);
    for (size_t start = 4; start < expected.size(); start += 8) {
        uint64_t word = 0;
        for (unsigned b = 0; b < 8 && start + b < expected.size(); ++b)
            word |= uint64_t(expected[start + b]) << (8 * b);
        absorb_word(transcript, word);
    }
    require(!std::memcmp(&records.transcript, &transcript, sizeof(Duplex)), "terminal transcript");
}

static void check_witness_layout() {
    const uint64_t coefficients[]{3, modulus - 3};
    const int64_t centered[]{1, 5};
    const uint8_t negative_binary = 0x05, packed = 0x0d;
    Buffer<uint64_t> matrix(2);
    Buffer<int64_t> responses(2);
    Buffer<uint8_t> binary(1), signed_digits(1);
    matrix.upload(coefficients, 2);
    responses.upload(centered, 2);
    binary.upload(&negative_binary);
    signed_digits.upload(&packed);
    const WitnessSegment segments[]{
        {1, 4, matrix.device, 2, WitnessEncoding::CanonicalRows, 2, 2, 2},
        {5, 4, responses.device, 2, WitnessEncoding::CenteredRows, 2, 2, 2},
        {11, 5, binary.device, 3, WitnessEncoding::NegativeBinary},
        {17, 3, signed_digits.device, 2, WitnessEncoding::PackedSigned, 0, 0, 2},
    };
    const std::vector<int> digits{0, -1, 1, 1, -1, 1, 1, 0, 1, 0, 0, -1, 0, -1, 0, 0, 0, 1, -1, 0, 0};
    std::vector<uint8_t> expected((digits.size() * 3 + 7) / 8);
    for (size_t i = 0; i < digits.size(); ++i)
        for (unsigned bit = 0; bit < 3; ++bit)
            expected[(3 * i + bit) / 8] |= ((unsigned(digits[i]) >> bit) & 1) << ((3 * i + bit) % 8);
    WitnessPlan* plan = nullptr;
    check(prepare_witness(&plan, segments, 4, digits.size(), 3, nullptr));
    Buffer<uint8_t> output(witness_bytes(plan));
    Buffer<unsigned> ok(1);
    check(record_witness(plan, output.device, witness_bytes(plan), ok.device, nullptr));
    check(cudaDeviceSynchronize());
    std::vector<uint8_t> actual(witness_bytes(plan));
    output.download(actual.data(), actual.size());
    unsigned success = 0;
    ok.download(&success);
    require(success && actual == expected, "recursive witness order and padding");
    const int64_t too_large = 6; // two balanced base-4 digits top out at 5
    responses.upload(&too_large);
    check(record_witness(plan, output.device, witness_bytes(plan), ok.device, nullptr));
    check(cudaDeviceSynchronize());
    ok.download(&success);
    require(!success, "recursive witness accepted a truncated response");
    free_witness(plan);
}

static void check_fold_response(bool packed, unsigned degree) {
    constexpr unsigned blocks = 11, positions = 3, bits = 3;
    const size_t live = size_t(blocks) * positions * degree - 29;
    std::vector<uint8_t> digits((live * bits + 7) / 8);
    std::vector<uint64_t> fields(live);
    std::vector<int> base(live);
    std::vector<uint32_t> offsets{0};
    std::vector<FoldTerm> terms;
    for (size_t i = 0; i < live; ++i) {
        const int x = base[i] = int(i % 8) - 4;
        fields[i] = x < 0 ? modulus - uint64_t(-x) : unsigned(x);
        for (unsigned b = 0; b < bits; ++b)
            digits[(i * bits + b) / 8] |= ((unsigned(x) >> b) & 1) << ((i * bits + b) % 8);
    }
    std::vector<int64_t> expected(positions * degree);
    for (unsigned b = 0; b < blocks; ++b) {
        terms.push_back({uint16_t(2 * b), 1});
        terms.push_back({uint16_t(degree - 1 - b), -2});
        offsets.push_back(unsigned(terms.size()));
        for (unsigned position = 0; position < positions; ++position)
            for (unsigned i = 0; i < degree; ++i) {
                const size_t at = (size_t(b) * positions + position) * degree + i;
                if (at >= live) continue;
                for (const FoldTerm term : {terms[2 * b], terms[2 * b + 1]}) {
                    const unsigned q = i + term.position;
                    const int coefficient = q >= degree ? -term.coefficient : term.coefficient;
                    expected[position * degree + (q % degree)] += base[at] * coefficient;
                }
            }
    }
    Buffer<uint8_t> device_digits(digits.size());
    Buffer<uint64_t> device_fields(fields.size());
    Buffer<uint32_t> device_offsets(offsets.size());
    Buffer<FoldTerm> device_terms(terms.size());
    device_digits.upload(digits.data(), digits.size());
    device_fields.upload(fields.data(), fields.size());
    device_offsets.upload(offsets.data(), offsets.size());
    device_terms.upload(terms.data(), terms.size());
    FoldResponsePlan* plan = nullptr;
    const void* source = packed ? static_cast<void*>(device_digits.device) : device_fields.device;
    check(prepare_fold_response(&plan, {source, live, device_offsets.device, device_terms.device,
        unsigned(terms.size()), blocks, positions, degree, 1, bits, packed}));
    require(fold_response_coefficients(plan) == expected.size(), "fold response shape");
    Buffer<int64_t> response(expected.size());
    Buffer<unsigned> ok(1);
    check(record_fold_response(plan, response.device, ok.device, nullptr));
    check(cudaDeviceSynchronize());
    unsigned success = 0;
    ok.download(&success);
    std::vector<int64_t> actual(expected.size());
    response.download(actual.data(), actual.size());
    require(success && actual == expected, "native sparse ring fold response");
    terms[1].position = degree;
    device_terms.upload(terms.data(), terms.size());
    check(record_fold_response(plan, response.device, ok.device, nullptr));
    check(cudaDeviceSynchronize());
    ok.download(&success);
    response.download(actual.data(), actual.size());
    free_fold_response(plan);
    require(!success && actual == std::vector<int64_t>(expected.size()), "native fold accepted an invalid position");
}

static void check_opening_wire() {
    const uint8_t bytes[]{10, 20, 30, 40, 50, 60, 70};
    const unsigned two = 2, one = 1, zero = 0;
    const size_t wide = 1;
    Buffer<uint8_t> source(sizeof(bytes));
    Buffer<unsigned> narrow(1), success(1);
    Buffer<size_t> wide_length(1);
    source.upload(bytes, sizeof(bytes));
    narrow.upload(&two);
    success.upload(&one);
    wide_length.upload(&wide);
    const OpeningFragment parts[]{
        {source.device, 2},
        {source.device + 2, 3, narrow.device, nullptr, success.device},
        {source.device + 5, 2, nullptr, wide_length.device},
    };
    OpeningWirePlan* plan = nullptr;
    check(prepare_opening_wire(&plan, parts, 3, nullptr));
    Buffer<uint8_t> proof(opening_wire_capacity(plan));
    Buffer<OpeningWireRecords> output(1);
    require(record_opening_wire(plan, source.device, sizeof(bytes), output.device, nullptr) == cudaErrorInvalidValue,
            "opening wire accepted overlapping source and output");
    check(record_opening_wire(plan, proof.device, opening_wire_capacity(plan), output.device, nullptr));
    check(cudaDeviceSynchronize());
    OpeningWireRecords state{};
    output.download(&state);
    uint8_t actual[5]{};
    proof.download(actual, sizeof(actual));
    require(state.success && state.size == 5 && !std::memcmp(actual, bytes, 4) && actual[4] == 60, "opening wire");
    success.upload(&zero);
    check(record_opening_wire(plan, proof.device, opening_wire_capacity(plan), output.device, nullptr));
    check(cudaDeviceSynchronize());
    output.download(&state);
    require(!state.success && !state.size, "opening wire accepted a failed fragment");
    free_opening_wire(plan);
}

static Ext product_at(unsigned begin, unsigned end, Ext x) {
    Ext value = one;
    for (unsigned i = begin; i < end; ++i) value = value * (x - range_image(i));
    return value;
}

static void verify_stage1_opening(const Stage1Records& records, Stage1Schedule schedule, Duplex seed,
                                  std::vector<Ext> point, const std::vector<uint8_t>& digits) {
    using Row = std::array<Ext, 8>;
    if (!records.success || records.proof_size > stage1_proof_capacity) {
        std::fprintf(stderr, "Stage 1 status=%u proof_bytes=%u norm=(%llu,%llu) norm_nonce=%llu\n",
            records.success, records.proof_size, static_cast<unsigned long long>(records.norm.lo),
            static_cast<unsigned long long>(records.norm.hi),
            static_cast<unsigned long long>(records.nonces[2]));
        require(false, "standalone Stage 1 rejected");
    }
    ProofReader oracle{records.proof, records.proof_size, seed};
    const unsigned n = schedule.variables, basis = schedule.basis;
    const unsigned stages = basis <= 8 ? 0 : basis == 64 ? 2 : 1;
    const unsigned leaf_degree = basis == 4 ? 2 : 4;
    const size_t size = size_t{1} << n;
    std::vector<Ext> images(size), response(size);
    std::vector<Ext> weights(1, one);
    Ext claim{}, merge{};
    for (size_t i = 0; i < digits.size(); ++i) {
        const int d = int(int8_t(digits[i]));
        images[i] = signed_digit(d * (d + 1));
    }
    const bool norm = schedule.physical.length != 0;
    for (unsigned stage = 0; stage <= stages; ++stage) {
        const bool leaf = stage == stages;
        const bool fused = leaf && norm;
        const unsigned lanes = leaf ? 1 : stage ? 8 : basis == 32 ? 4 : 2;
        const unsigned arity = leaf ? 1 : lanes / weights.size();
        const unsigned degree = leaf ? leaf_degree + fused : arity;
        if (fused) {
            unsigned __int128 exact = 0;
            const auto& layout = schedule.physical;
            for (size_t s = 0; s < layout.count; ++s) {
                const auto segment = layout.segments[s];
                for (size_t i = 0; i < segment.length; ++i) {
                    const size_t row = (i / layout.ring) * layout.ring * layout.limbs;
                    int value = 0;
                    for (unsigned l = 0; l < layout.limbs; ++l) {
                        const size_t address = segment.witness_offset + row + l * layout.ring + i % layout.ring;
                        value += int(int8_t(digits[address])) * int(1u << (l * layout.basis_bits));
                    }
                    response[segment.response_offset + i] = signed_digit(value);
                    exact += value * value;
                }
            }
            const uint64_t low = oracle.word(), high = oracle.word();
            require(exact == (static_cast<unsigned __int128>(high) << 64 | low), "wrong integer norm in proof");
            absorb(oracle.transcript, {low, high});
            merge = oracle.challenge(schedule.norm_merge_work);
            claim = claim + merge * Ext{uint64_t(exact % modulus), 0};
        }
        // The prover binds each substage's input claim before the first round.
        absorb(oracle.transcript, claim);
        std::vector<Row> rows(size);
        const unsigned span = basis / (2 * lanes);
        for (size_t i = 0; i < size; ++i) {
            for (unsigned j = 0; j < lanes; ++j)
                rows[i][j] = leaf ? images[i] : product_at(j * span, (j + 1) * span, images[i]);
        }
        auto evaluate = [&](const Row& row) {
            Ext value{};
            for (unsigned g = 0; g < weights.size(); ++g) {
                Ext term = weights[g];
                if (leaf) term = term * product_at(g * leaf_degree, (g + 1) * leaf_degree, row[0]);
                else for (unsigned l = 0; l < arity; ++l) term = term * row[g * arity + l];
                value = value + term;
            }
            return value;
        };
        std::vector<Ext> next_point(n);
        Ext prefix = one;
        for (unsigned round = 0; round < n; ++round) {
            Ext coefficients[6]{}, rest{};
            if (fused) coefficients[0] = oracle.field();
            for (unsigned j = fused ? 2 : 1; j <= degree; ++j) {
                coefficients[j] = oracle.field();
                rest = rest + coefficients[j];
            }
            if (fused) coefficients[1] = claim - coefficients[0] - coefficients[0] - rest;
            else coefficients[0] = claim - point[round] * rest;
            auto polynomial = [&](Ext x) {
                Ext value{};
                for (unsigned j = degree + 1; j--;) value = value * x + coefficients[j];
                return value;
            };
            for (unsigned x = 0; x <= degree; ++x) {
                const Ext at{x, 0};
                Ext expected{}, square_sum{};
                for (size_t i = 0; i < rows.size() / 2; ++i) {
                    Row value{};
                    for (unsigned j = 0; j < lanes; ++j) value[j] = fold(rows[2 * i][j], rows[2 * i + 1][j], at);
                    expected = expected + eq_at_bits(point, round + 1, i) * evaluate(value);
                    if (fused) square_sum = square_sum + square(fold(response[2 * i], response[2 * i + 1], at));
                }
                if (fused) expected = prefix * eq_at(point[round], at) * expected + merge * square_sum;
                require(same(expected, polynomial(at)), "standalone Stage 1 round differs from direct sum", round);
            }
            const Ext at = oracle.challenge(0);
            next_point[round] = at;
            claim = polynomial(at);
            prefix = prefix * eq_at(point[round], at);
            const size_t half = rows.size() / 2;
            for (size_t i = 0; i < half; ++i) {
                for (unsigned j = 0; j < lanes; ++j) rows[i][j] = fold(rows[2 * i][j], rows[2 * i + 1][j], at);
                if (fused) response[i] = fold(response[2 * i], response[2 * i + 1], at);
            }
            rows.resize(half);
        }
        point.swap(next_point);
        if (!leaf) {
            Ext children[8]{};
            for (unsigned j = 0; j < lanes; ++j) {
                children[j] = oracle.field();
                require(same(children[j], rows[0][j]), "wrong child in proof");
            }
            const auto gamma = oracle.challenge(schedule.interstage_work[stage]);
            weights.assign(lanes, one);
            claim = {};
            for (unsigned j = 0; j < lanes; ++j) {
                if (j) weights[j] = weights[j - 1] * gamma;
                claim = claim + weights[j] * children[j];
            }
        } else {
            if (norm) require(same(oracle.field(), response[0]), "wrong norm evaluation in proof");
            require(same(oracle.field(), rows[0][0]), "wrong range image in proof");
        }
    }
    for (unsigned i = 0; i < n; ++i) require(same(records.point[i], point[i]), "wrong handoff point");
    require(same(records.final_claim, claim) && oracle.offset == records.proof_size &&
            std::memcmp(&records.transcript, &oracle.transcript, sizeof(Duplex)) == 0, "wrong standalone handoff");
}

static void check_stage1_opening(unsigned n, unsigned basis, bool norm) {
    std::printf("checking Stage 1 opening: witness_log2=%u basis=%u physical=%u\n",
                n, basis, unsigned(norm));
    std::fflush(stdout);
    const size_t size = size_t{1} << n, live = size - 3, len = size / 4;
    const PhysicalSegment segments[] = {{0, len / 2, 0}, {len / 2, len / 2, len + 4}};
    Stage1Schedule schedule{live, 8, n, basis};
    if (basis >= 16) schedule.interstage_work[0] = 4;
    if (basis == 64) schedule.interstage_work[1] = 5;
    if (norm) {
        schedule.physical = {segments, 2, len, 4, 2, 4, {UINT64_MAX, UINT64_MAX}};
        schedule.norm_merge_work = 5;
    }
    std::vector<Ext> point(n);
    Duplex seed{};
    seed.absorb = 17;
    seed.squeeze = 17;
    for (unsigned j = 0; j < n; ++j) point[j] = {17 + uint64_t(j), 91 + uint64_t(j)};
    Buffer<uint8_t> first(live), second(live);
    Buffer<Ext> d_point(n);
    Buffer<Duplex> d_seed(1);
    Buffer<Stage1Source> source(1);
    Buffer<Stage1Records> output(1);
    d_seed.upload(&seed);
    Stage1ProofPlan* plan = nullptr;
    check(build_stage1_proof(&plan, schedule, source.device, output.device));
    std::vector<uint8_t> digits(live);
    for (unsigned trial = 0; trial < 2; ++trial) {
        std::mt19937_64 random(basis + trial);
        for (auto& d : digits) d = uint8_t(int(random() % basis) - int(basis / 2));
        auto& packed = trial ? second : first;
        packed.upload(digits.data(), digits.size());
        const unsigned low_bits = trial ? 3 : 0;
        auto transcript_point = point;
        std::rotate(transcript_point.begin(), transcript_point.begin() + low_bits, transcript_point.end());
        d_point.upload(transcript_point.data(), n);
        const Stage1Source in{packed.device, d_point.device, d_seed.device, low_bits};
        source.upload(&in);
        check(launch_stage1_proof(plan, nullptr));
        Stage1Records records{};
        output.download(&records);
        verify_stage1_opening(records, schedule, seed, point, digits);
    }
    free_stage1_proof(plan);
}

static void verify_stage2_opening(const Stage2Records& records, const Stage1Records& first,
                                  Stage1Schedule schedule1, Stage2Schedule schedule2,
                                  const std::vector<uint8_t>& digits, std::vector<Ext> weights,
                                  const std::vector<uint32_t>& support,
                                  const std::vector<uint8_t>& binary_support, Ext relation_claim, Ext opening_claim) {
    require(records.success && records.proof_size <= stage2_proof_capacity, "standalone Stage 2 rejected");
    ProofReader oracle{records.proof, records.proof_size, first.transcript};
    const unsigned vars = schedule1.variables;
    const std::vector<Ext> point(first.point, first.point + vars);
    const bool norm = schedule1.physical.length != 0;
    const Ext eta = norm ? oracle.challenge(schedule2.l2_virtual_work) : Ext{};
    const Ext beta = schedule2.compressed ? oracle.challenge(schedule2.compression_work) : Ext{};
    const Ext gamma = oracle.challenge(schedule2.batch_work);
    const size_t domain = size_t{1} << vars;
    std::vector<Ext> binary(domain), witness(domain);
    for (size_t i = 0; i < digits.size(); ++i) witness[i] = signed_digit(int(int8_t(digits[i])));
    for (size_t i = 0; i < support.size(); ++i) {
        if (binary_support[i]) binary[support[i]] = beta * eq_at_bits(point, 0, support[i]);
    }
    if (norm) {
        const auto& geometry = schedule1.physical;
        for (size_t s = 0; s < geometry.count; ++s) {
            const auto segment = geometry.segments[s];
            for (size_t i = 0; i < segment.length; ++i) {
                const size_t row = (i / geometry.ring) * geometry.ring * geometry.limbs;
                const Ext factor = eta * eq_at_bits(point, 0, segment.response_offset + i);
                for (unsigned l = 0; l < geometry.limbs; ++l) {
                    const size_t target = segment.witness_offset + row + l * geometry.ring + i % geometry.ring;
                    weights[target] = weights[target] + factor * Ext{uint64_t{1} << (l * geometry.basis_bits), 0};
                }
            }
        }
    }
    Ext prefix = gamma;
    Ext claim = gamma * first.range_image + relation_claim + opening_claim + eta * first.norm_evaluation;
    absorb(oracle.transcript, claim);
    for (unsigned round = 0; round < vars; ++round) {
        const Ext a0 = oracle.field(), a2 = oracle.field(), a3 = oracle.field();
        const Ext a1 = claim - a0 - a0 - a2 - a3;
        const auto polynomial = [&](Ext x) { return a0 + x * (a1 + x * (a2 + x * a3)); };
        const size_t half = witness.size() / 2;
        for (unsigned x = 0; x <= 3; ++x) {
            const Ext at{x, 0};
            Ext expected{};
            for (size_t i = 0; i < half; ++i) {
                const Ext eq = prefix * eq_at(point[round], at) * eq_at_bits(point, round + 1, i)
                             + fold(binary[2 * i], binary[2 * i + 1], at);
                expected = expected + formula(fold(witness[2 * i], witness[2 * i + 1], at),
                    fold(weights[2 * i], weights[2 * i + 1], at), eq);
            }
            require(same(expected, polynomial(at)), "standalone Stage 2 differs from direct sum", round);
        }
        const Ext at = oracle.challenge(0);
        require(same(records.point[round], at), "wrong Stage 2 handoff point", round);
        claim = polynomial(at);
        prefix = prefix * eq_at(point[round], at);
        for (size_t i = 0; i < half; ++i) {
            witness[i] = fold(witness[2 * i], witness[2 * i + 1], at);
            weights[i] = fold(weights[2 * i], weights[2 * i + 1], at);
            binary[i] = fold(binary[2 * i], binary[2 * i + 1], at);
        }
        witness.resize(half);
    }
    require(same(oracle.field(), witness[0]) && same(records.witness_evaluation, witness[0]) &&
            same(records.final_claim, claim) && oracle.offset == records.proof_size &&
            std::memcmp(&records.transcript, &oracle.transcript, sizeof(Duplex)) == 0,
            "wrong standalone Stage 2 handoff");
}

static void verify_stage3_opening(const Stage3Records& records, const Stage2Records& second,
                                  const Stage3Setup& setup, unsigned stage2_variables,
                                  const std::vector<uint64_t>& matrix, const std::vector<Ext>& coefficient,
                                  const std::vector<uint32_t>& offsets, const std::vector<SetupWeightTerm>& terms) {
    const unsigned rounds = setup.row_bits + setup.coefficient_bits;
    require(records.success && records.proof_size == (2 * rounds + 2) * sizeof(Ext), "Stage 3 proof size");
    ProofReader oracle{records.proof, records.proof_size, second.transcript};
    oracle.transcript.squeeze = 17;
    for (size_t i = 0; i < setup.slot_size; i += 8) {
        if (oracle.transcript.absorb == 17) {
            permute(oracle.transcript.words);
            oracle.transcript.absorb = 0;
        }
        uint64_t word = 0;
        for (unsigned j = 0; j < 8 && i + j < setup.slot_size; ++j)
            word |= uint64_t(setup.slot[i + j]) << (8 * j);
        oracle.transcript.words[oracle.transcript.absorb++] = word;
    }
    const std::vector<Ext> stage2_point(second.point, second.point + stage2_variables);
    std::vector<Ext> values(matrix.size()), weights(matrix.size());
    const size_t width = coefficient.size();
    Ext expected{};
    for (size_t row = 0; row < matrix.size() / width; ++row) {
        Ext factor{};
        if (row < setup.active_rows)
            for (unsigned j = offsets[row]; j < offsets[row + 1]; ++j)
                factor = factor + terms[j].scale * eq_at_bits(stage2_point, setup.stage2_coefficient_bits, terms[j].lane);
        for (size_t col = 0; col < width; ++col) {
            const size_t i = row * width + col;
            values[i] = {matrix[i], 0};
            weights[i] = factor * coefficient[col];
            expected = expected + values[i] * weights[i];
        }
    }
    Ext claim = oracle.field();
    require(same(claim, expected) && same(claim, records.input_claim), "Stage 3 input claim");
    absorb(oracle.transcript, claim);
    for (unsigned round = 0; round < rounds; ++round) {
        const Ext a0 = oracle.field(), a2 = oracle.field();
        const Ext a1 = claim - a0 - a0 - a2;
        const auto polynomial = [&](Ext x) { return a0 + x * (a1 + x * a2); };
        const size_t half = values.size() / 2;
        for (unsigned x = 0; x <= 2; ++x) {
            const Ext at{x, 0};
            Ext direct{};
            for (size_t i = 0; i < half; ++i)
                direct = direct + fold(values[2 * i], values[2 * i + 1], at)
                                * fold(weights[2 * i], weights[2 * i + 1], at);
            require(same(polynomial(at), direct), "Stage 3 round differs from direct product", round);
        }
        const Ext at = oracle.challenge(0);
        require(same(at, records.point[round]), "Stage 3 challenge", round);
        claim = polynomial(at);
        for (size_t i = 0; i < half; ++i) {
            values[i] = fold(values[2 * i], values[2 * i + 1], at);
            weights[i] = fold(weights[2 * i], weights[2 * i + 1], at);
        }
        values.resize(half);
        weights.resize(half);
    }
    require(same(oracle.field(), values[0]) && same(records.setup_evaluation, values[0]) &&
            same(claim, values[0] * weights[0]) && oracle.offset == oracle.size &&
            std::memcmp(&records.transcript, &oracle.transcript, sizeof(Duplex)) == 0,
            "Stage 3 endpoint or checkpoint");
}

static void check_fold_prefix(unsigned n, unsigned coefficient_bits, bool physical,
                              bool compressed, bool with_trace, unsigned replays = 0,
                              bool benchmark_dense = false) {
    size_t free_before{}, capacity{};
    if (replays) check(cudaMemGetInfo(&free_before, &capacity));
    else std::printf("checking fold prefix: witness_log2=%u physical=%u compressed=%u trace=%u\n",
                     n, unsigned(physical), unsigned(compressed), unsigned(with_trace));
    std::fflush(stdout);
    const size_t size = size_t{1} << n, live = size - 3, len = size / 4;
    const size_t width = size_t{1} << coefficient_bits, lanes = size / width;
    const unsigned ring = replays ? unsigned(width) : 8;
    const PhysicalSegment segments[] = {{0, len / 2, 0}, {len / 2, len / 2, len + ring}};
    Stage1Schedule schedule1{live, 3, n, 8};
    if (physical) {
        schedule1.physical = {segments, 2, len, ring, 2, 3, {UINT64_MAX, UINT64_MAX}};
        schedule1.norm_merge_work = 3;
    }
    const bool grind = replays || n != 13;
    const Stage2Schedule schedule2{compressed, physical && grind ? 4u : 0u,
                                  compressed && grind ? 5u : 0u, grind ? 3u : 0u, coefficient_bits};
    const bool dense_input = replays ? benchmark_dense : n == 10 || n == 14;
    const size_t dense_len = dense_input ? size - 13 : 0;
    std::mt19937_64 random(n + coefficient_bits);
    const auto ext = [&] { return Ext{random() % modulus, random() % modulus}; };
    std::vector<uint8_t> digits(replays ? 0 : live), packed((3 * live + 7) / 8), flags;
    std::vector<uint32_t> support;
    std::vector<Ext> sparse, coefficients(width), lane_weights(lanes), source_rows(2 * width);
    std::vector<uint32_t> offsets(lanes + 1);
    std::vector<TraceTerm> terms(lanes);
    std::vector<Ext> total(replays ? 0 : size), point(n), dense(dense_len);
    for (auto& v : coefficients) v = ext();
    for (auto& v : lane_weights) v = ext();
    for (auto& v : source_rows) v = ext();
    for (auto& v : point) v = ext();
    for (auto& v : dense) v = ext();
    for (size_t i = 0; i < lanes; ++i) {
        offsets[i] = i;
        terms[i] = {unsigned(i % 2), ext()};
    }
    offsets.back() = lanes;
    Ext relation_claim{}, opening_claim{};
    for (size_t i = 0; i < live; ++i) {
        int d = int(random() % 8) - 4;
        Ext weight{};
        if (compressed && i % 19 <= 2) {
            const bool binary = i % 19 != 2;
            if (binary) d = i % 2 ? -1 : 0;
            support.push_back(uint32_t(i));
            flags.push_back(uint8_t(binary));
            sparse.push_back(ext());
            weight = sparse.back();
        }
        if (!replays) digits[i] = uint8_t(d);
        for (unsigned j = 0; j < 3; ++j) {
            const size_t bit = 3 * i + j;
            packed[bit / 8] |= ((unsigned(d) >> j) & 1) << (bit % 8);
        }
        weight = weight + coefficients[i % width] * lane_weights[i / width];
        if (i < dense_len) weight = weight + dense[i];
        relation_claim = relation_claim + signed_digit(d) * weight;
        if (with_trace) {
            const auto term = terms[i / width];
            const Ext trace_weight = source_rows[term.source_lane * width + i % width] * term.factor;
            opening_claim = opening_claim + signed_digit(d) * trace_weight;
            weight = weight + trace_weight;
        }
        if (!replays) total[i] = weight;
    }
    for (size_t i = live; i < total.size(); ++i) {
        total[i] = coefficients[i % width] * lane_weights[i / width];
        if (with_trace) {
            const auto term = terms[i / width];
            total[i] = total[i] + source_rows[term.source_lane * width + i % width] * term.factor;
        }
    }
    Duplex seed{};
    seed.absorb = 17;
    seed.squeeze = 17;
    Buffer<uint8_t> d_packed(packed.size()), d_flags(std::max<size_t>(1, flags.size()));
    Buffer<Ext> d_coefficients(width), d_lanes(lanes), d_rows(source_rows.size()), d_point(n),
        d_sparse(std::max<size_t>(1, sparse.size())), d_dense(std::max<size_t>(1, dense_len)),
        d_relation_claim(1), d_opening_claim(1);
    Buffer<uint32_t> d_offsets(offsets.size());
    Buffer<TraceTerm> d_terms(terms.size());
    Buffer<Duplex> d_seed(1);
    Buffer<Stage1Source> d_source(1);
    Buffer<Stage1Records> d_first(1);
    Buffer<Stage2Records> d_second(1);
    d_packed.upload(packed.data(), packed.size());
    d_coefficients.upload(coefficients.data(), width);
    d_lanes.upload(lane_weights.data(), lanes);
    d_rows.upload(source_rows.data(), source_rows.size());
    d_offsets.upload(offsets.data(), offsets.size());
    d_terms.upload(terms.data(), terms.size());
    if (dense_len) d_dense.upload(dense.data(), dense_len);
    if (compressed) {
        d_sparse.upload(sparse.data(), sparse.size());
        d_flags.upload(flags.data(), flags.size());
    }
    d_point.upload(point.data(), n);
    d_seed.upload(&seed);
    d_relation_claim.upload(&relation_claim);
    d_opening_claim.upload(&opening_claim);
    const Stage1Source source{d_packed.device, d_point.device, d_seed.device};
    d_source.upload(&source);
    Stage2Relation relation{d_relation_claim.device, d_opening_claim.device,
                           dense_len ? d_dense.device : nullptr, dense_len, d_coefficients.device, d_lanes.device};
    if (with_trace) relation.trace = {d_rows.device, d_offsets.device, d_terms.device, 2, unsigned(lanes), coefficient_bits};
    if (compressed) {
        relation.sparse_indices = support.data();
        relation.sparse_count = support.size();
        relation.sparse_linear = d_sparse.device;
        relation.binary_support = d_flags.device;
    }
    const unsigned setup_rows = replays ? std::min(n, 22u) - 7 : n <= 9 ? 0 : n == 13 ? 14 : 6;
    const unsigned setup_columns = replays ? 7 : n == 8 ? 0 : n == 9 ? 1 : n == 12 ? 10 : 5;
    const size_t setup_width = size_t{1} << setup_columns;
    const size_t active_rows = (size_t{1} << setup_rows) - (setup_rows ? 3 : 0);
    std::vector<uint64_t> matrix(size_t{1} << (setup_rows + setup_columns));
    std::vector<Ext> coeff(setup_width);
    std::vector<uint32_t> row_offsets(active_rows + 1);
    std::vector<SetupWeightTerm> setup_terms;
    std::array<uint8_t, 157> slot{};
    for (auto& value : matrix) value = random() % modulus;
    for (auto& value : coeff) value = ext();
    for (auto& value : slot) value = uint8_t(random());
    for (size_t row = 0; row < active_rows; ++row) {
        row_offsets[row] = setup_terms.size();
        for (unsigned term = 0; term < 2 + row % 5; ++term)
            setup_terms.push_back({unsigned(random() % lanes), ext()});
    }
    row_offsets.back() = setup_terms.size();
    Buffer<uint64_t> d_matrix(matrix.size());
    Buffer<Ext> d_setup_coeff(coeff.size());
    Buffer<uint32_t> d_setup_offsets(row_offsets.size());
    Buffer<SetupWeightTerm> d_setup_terms(setup_terms.size());
    Buffer<Stage3Records> d_third(1);
    d_matrix.upload(matrix.data(), matrix.size());
    d_setup_coeff.upload(coeff.data(), coeff.size());
    d_setup_offsets.upload(row_offsets.data(), row_offsets.size());
    d_setup_terms.upload(setup_terms.data(), setup_terms.size());
    const Stage3Setup setup{d_matrix.device, d_setup_coeff.device, d_setup_offsets.device, d_setup_terms.device,
        slot.data(), slot.size(), unsigned(setup_terms.size()), unsigned(active_rows), setup_rows, setup_columns,
        coefficient_bits};
    FoldPrefixPlan* plan = nullptr;
    const bool run_stage3 = replays || n != 10;
    FoldPrefixEvents events{};
    if (replays) {
        check(cudaEventCreate(&events.begin));
        check(cudaEventCreate(&events.after_first));
        check(cudaEventCreate(&events.after_second));
        check(cudaEventCreate(&events.after_third));
    }
    check(build_fold_prefix(&plan, schedule1, schedule2, d_source.device, relation, d_first.device, d_second.device,
                            run_stage3 ? &setup : nullptr, run_stage3 ? d_third.device : nullptr,
                            replays ? &events : nullptr));
    check(launch_fold_prefix(plan, nullptr));
    check(launch_fold_prefix(plan, nullptr));
    if (replays) {
        check(cudaStreamSynchronize(nullptr));
        size_t free_after{};
        check(cudaMemGetInfo(&free_after, &capacity));
        const size_t resident = free_after < free_before ? free_before - free_after : 0;
        std::printf("case=synthetic stage2=%s witness_digits=%zu setup_fields=%zu resident_delta_bytes=%zu\n",
                    benchmark_dense ? "dense_weight" : "factored_weight", live, matrix.size(), resident);
        for (unsigned r = 0; r < replays; ++r) {
            check(launch_fold_prefix(plan, nullptr));
            check(cudaStreamSynchronize(nullptr));
            float first{}, second{}, third{}, total_ms{};
            check(cudaEventElapsedTime(&first, events.begin, events.after_first));
            check(cudaEventElapsedTime(&second, events.after_first, events.after_second));
            check(cudaEventElapsedTime(&third, events.after_second, events.after_third));
            check(cudaEventElapsedTime(&total_ms, events.begin, events.after_third));
            std::printf("sample=%u stage1_ms=%.6f stage2_ms=%.6f stage3_ms=%.6f total_ms=%.6f\n",
                        r + 1, first, second, third, total_ms);
        }
        Stage3Records third{};
        d_third.download(&third);
        require(third.success && third.proof_size, "timed Stage 3 graph rejected");
        free_fold_prefix(plan);
        check(cudaEventDestroy(events.after_third));
        check(cudaEventDestroy(events.after_second));
        check(cudaEventDestroy(events.after_first));
        check(cudaEventDestroy(events.begin));
        return;
    }
    Stage1Records first{};
    Stage2Records second{};
    d_second.download(&second);
    d_first.download(&first);
    verify_stage1_opening(first, schedule1, seed, point, digits);
    verify_stage2_opening(second, first, schedule1, schedule2, digits, std::move(total),
                         support, flags, relation_claim, opening_claim);
    if (run_stage3) {
        Stage3Records third{};
        d_third.download(&third);
        verify_stage3_opening(third, second, setup, n, matrix, coeff, row_offsets, setup_terms);
        if (n == 9) {
            // An otherwise in-bounds CSR range must consume the entire term buffer.
            const uint32_t missing = row_offsets.back() - 1;
            check(cudaMemcpy(d_setup_offsets.device + active_rows, &missing, sizeof(missing),
                             cudaMemcpyHostToDevice));
            check(launch_fold_prefix(plan, nullptr));
            d_third.download(&third);
            require(!third.success && !third.proof_size, "Stage 3 accepted a truncated recipe");

            d_setup_offsets.upload(row_offsets.data(), row_offsets.size());
            check(launch_fold_prefix(plan, nullptr));
            d_third.download(&third);
            verify_stage3_opening(third, second, setup, n, matrix, coeff, row_offsets, setup_terms);
        }
    }
    free_fold_prefix(plan);
}

static void benchmark_range(bool skewed) {
    constexpr unsigned variables = 26;
    constexpr size_t live = 62418560;
    constexpr unsigned samples = 8;
    std::mt19937_64 random(17);
    std::vector<uint8_t> packed(live * 3 / 8);
    for (size_t i = 0; i < live; i += 8) {
        uint32_t word = 0;
        for (unsigned digit = 0; digit < 8; ++digit) {
            const uint64_t draw = random();
            const unsigned bits = skewed && ((draw >> 3) & 3) ? 0 : unsigned(draw & 7);
            word |= bits << (3 * digit);
        }
        for (unsigned byte = 0; byte < 3; ++byte)
            packed[3 * (i / 8) + byte] = uint8_t(word >> (8 * byte));
    }
    std::array<Ext, variables> point{};
    for (auto& r : point) r = {random() % modulus, random() % modulus};
    Duplex seed{};
    seed.absorb = seed.squeeze = 17;
    Buffer<uint8_t> digits(packed.size());
    Buffer<Ext> equality(variables), challenges(variables), terminal(2);
    Buffer<Duplex> input_transcript(1), output_transcript(1);
    Buffer<RangeRound> messages(variables);
    Buffer<unsigned> success(1);
    digits.upload(packed.data(), packed.size());
    equality.upload(point.data(), point.size());
    input_transcript.upload(&seed);
    const Stage1Input input{digits.device, equality.device, input_transcript.device, live, 3, variables, 8};
    const Stage1Output output{messages.device, challenges.device, terminal.device, terminal.device + 1,
                              output_transcript.device, success.device};
    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    Stage1Plan* plans[2]{};
    RangeBenchmark timings[2]{};
    for (unsigned i = 0; i < 2; ++i) {
        auto& timer = timings[i];
        check(cudaEventCreate(&timer.histogram_start));
        check(cudaEventCreate(&timer.histogram_done));
        check(cudaEventCreate(&timer.merge_done));
        timer.integer_bins = i;
        check(build_stage1(&plans[i], input, output, &timer));
    }
    struct RangeProof {
        std::array<RangeRound, variables> messages{};
        std::array<Ext, variables> challenges{};
        std::array<Ext, 2> terminal{};
        Duplex transcript{};
    } reference{}, actual{};
    for (unsigned i = 0; i < 2; ++i) {
        check(launch_stage1(plans[i], nullptr));
        unsigned passed{};
        success.download(&passed);
        require(passed == 1, "Stage 1 range check");
        auto& proof = i ? actual : reference;
        messages.download(proof.messages.data(), variables);
        challenges.download(proof.challenges.data(), variables);
        terminal.download(proof.terminal.data(), 2);
        output_transcript.download(&proof.transcript);
    }
    require(!std::memcmp(reference.messages.data(), actual.messages.data(), sizeof(reference.messages))
         && !std::memcmp(reference.challenges.data(), actual.challenges.data(), sizeof(reference.challenges))
         && !std::memcmp(reference.terminal.data(), actual.terminal.data(), sizeof(reference.terminal))
         && !std::memcmp(&reference.transcript, &actual.transcript, sizeof(Duplex)),
         "integer histogram changed the range proof");
    for (unsigned sample = 0; sample < samples; ++sample) {
        for (unsigned order = 0; order < 2; ++order) {
            const unsigned i = (order + sample) % 2;
            check(cudaEventRecord(begin));
            check(launch_stage1(plans[i], nullptr));
            check(cudaEventRecord(end));
            check(cudaEventSynchronize(end));
            float histogram, merge, total;
            check(cudaEventElapsedTime(&histogram, timings[i].histogram_start, timings[i].histogram_done));
            check(cudaEventElapsedTime(&merge, timings[i].histogram_done, timings[i].merge_done));
            check(cudaEventElapsedTime(&total, begin, end));
            std::printf("range_case=%s bins=%s live=%zu sample=%u histogram_ms=%.6f merge_ms=%.6f stage1_range_ms=%.6f\n",
                        skewed ? "skewed" : "uniform", i ? "integer" : "field", live, sample + 1,
                        histogram, merge, total);
        }
    }
    std::fflush(stdout);
    for (unsigned i = 0; i < 2; ++i) {
        free_stage1(plans[i]);
        check(cudaEventDestroy(timings[i].histogram_start));
        check(cudaEventDestroy(timings[i].histogram_done));
        check(cudaEventDestroy(timings[i].merge_done));
    }
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
}

static uint64_t fold_search_word(Duplex& state) {
    state.absorb = 0;
    if (state.squeeze == 17) {
        permute(state.words);
        state.squeeze = 0;
    }
    return state.words[state.squeeze++];
}

static void check_fold_search(bool filtered, bool impossible) {
    constexpr unsigned degree = 32, pow_bits = 3, draws = 2;
    // The two responses share one group-wide norm cap. Their individual
    // norms are 1, so a cap of 1 must reject every nonce.
    const uint64_t value = 1;
    Buffer<uint64_t> source(2 * degree);
    std::array<uint64_t, 2 * degree> coefficients{};
    coefficients[0] = coefficients[degree] = value;
    source.upload(coefficients.data(), coefficients.size());
    Buffer<int64_t> responses(2 * degree);
    Buffer<FoldTerm> terms(draws);
    Buffer<FoldSearchRecords> records(1);
    Buffer<uint8_t> proof(12);
    Buffer<Duplex> seed(1);
    Buffer<int64_t> roots(degree * (degree / 2));
    std::array<int64_t, degree * (degree / 2)> zero_roots{};
    roots.upload(zero_roots.data(), zero_roots.size());
    Duplex initial{};
    initial.words[24] = 918121;
    initial.squeeze = 17;
    seed.upload(&initial);

    const FoldSearchResponse jobs[]{
        {{source.device, degree, nullptr, nullptr, 0, 1, 1, degree, 1, 2, false}, 0, responses.device},
        {{source.device + degree, degree, nullptr, nullptr, 0, 1, 1, degree, 1, 2, false}, 1, responses.device + degree}
    };
    const unsigned candidates = filtered ? 32 : draws;
    const FoldSearchGroup group{
        {degree, degree, 1, 0, draws, candidates, 6, filtered ? roots.device : nullptr,
         filtered ? roots.device : nullptr, 0, filtered ? 1u : 0u, filtered ? 1u : 0u},
        terms.device, jobs, 2, {0, 1, {impossible ? 1u : 2u, 0}, true}
    };
    FoldSearchPlan* plan = nullptr;
    check(build_fold_search(&plan, seed.device, pow_bits, 4, &group, 1, records.device, proof.device));
    check(launch_fold_search(plan, nullptr));
    check(cudaDeviceSynchronize());
    FoldSearchRecords actual{};
    records.download(&actual);

    if (impossible) {
        require(!actual.success && !actual.proof_size && actual.nonce == 4096, "fold search exhaustion");
        free_fold_search(plan);
        return;
    }
    // Enumerate the transcript and signed monomials independently of CUDA.
    Duplex expected{};
    unsigned nonce = 0, work = 0;
    std::array<unsigned, draws> positions{};
    for (;; ++nonce) {
        auto prefix = initial;
        absorb_word(prefix, nonce);
        for (work = 0;; ++work) {
            expected = prefix;
            absorb_word(expected, work);
            if (!(fold_search_word(expected) & 7)) break;
        }
        uint64_t words[3]{};
        for (unsigned i = 0; i < (candidates * 6 + 63) / 64; ++i) words[i] = fold_search_word(expected);
        bool negative = false;
        for (unsigned i = 0; i < draws; ++i) {
            const unsigned term = (words[0] >> (6 * i)) & 63;
            negative |= term & 1;
            positions[i] = term >> 1;
        }
        if (!negative) break;
    }
    require(actual.success && actual.nonce == nonce && actual.work_nonce == work &&
            !std::memcmp(&actual.transcript, &expected, sizeof(Duplex)), "fold search transcript/nonce");
    std::array<FoldTerm, draws> accepted{};
    std::array<int64_t, 2 * degree> values{};
    terms.download(accepted.data(), accepted.size());
    responses.download(values.data(), values.size());
    for (unsigned i = 0; i < draws; ++i) {
        require(accepted[i].position == positions[i] && accepted[i].coefficient == 1, "fold search challenge");
        for (unsigned j = 0; j < degree; ++j)
            require(values[i * degree + j] == int64_t(j == positions[i]), "fold search accepted response");
    }
    free_fold_search(plan);
}

static void check_terminal_opening() {
    constexpr unsigned variables = 5, degree = 32;
    std::array<uint8_t, 12> zeros{}; // 32 logical digits, three bits per digit
    std::array<Ext, variables> point{};
    for (unsigned i = 0; i < variables; ++i) point[i] = {i + 2, i + 3};
    Buffer<uint8_t> witness(zeros.size());
    Buffer<Ext> logical_point(variables), opening(1);
    Buffer<Duplex> seed(1);
    Buffer<unsigned> predecessor(1);
    witness.upload(zeros.data(), zeros.size());
    logical_point.upload(point.data(), point.size());
    const Ext zero{};
    opening.upload(&zero);
    Duplex initial{};
    initial.words[24] = 517;
    initial.squeeze = 17;
    seed.upload(&initial);
    const unsigned live = 1;
    predecessor.upload(&live);
    const TerminalOpeningInput input{
        {witness.device, logical_point.device, opening.device, seed.device, degree, 3, variables, variables, 0,
         predecessor.device},
        {degree, degree, 1, 0, 1, 1, 6}, {0, 0, {}, false, 0, 2, 4},
        1, 1, 1, 3, 0, 4
    };
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    cudaGraphNode_t terminal{}, assemble{};
    TerminalOpeningPlan* suffix = nullptr;
    OpeningWirePlan* wire = nullptr;
    check(cudaGraphCreate(&graph, 0));
    check(append_terminal_opening(&suffix, input, graph, nullptr, &terminal));
    const auto* fragments = terminal_opening_fragments(suffix);
    check(prepare_opening_wire(&wire, fragments, terminal_opening_fragment_count, nullptr));
    Buffer<uint8_t> proof(opening_wire_capacity(wire));
    Buffer<OpeningWireRecords> output(1);
    cudaStream_t stream{};
    cudaGraph_t captured{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    check(record_opening_wire(wire, proof.device, opening_wire_capacity(wire), output.device, stream));
    check(cudaStreamEndCapture(stream, &captured));
    check(cudaGraphAddChildGraphNode(&assemble, graph, &terminal, 1, captured));
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphDestroy(captured));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
    check(cudaGraphLaunch(exec, nullptr));
    check(cudaDeviceSynchronize());

    // Two column partials, four quadratic sumcheck messages and the final
    // claim all vanish. The first nonce is admissible. The zero Z encoding
    // has 32 one-bit codewords and one four-byte length.
    constexpr unsigned eor_size = 32 + (variables - 1) * 32 + 16;
    constexpr unsigned expected_size = eor_size + 32 + 1 + 8;
    OpeningWireRecords record{};
    output.download(&record);
    require(record.success && record.size == expected_size, "terminal suffix wire length");
    std::array<uint8_t, expected_size> bytes{};
    proof.download(bytes.data(), bytes.size());
    for (unsigned i = 0; i < eor_size; ++i) require(bytes[i] == 0, "terminal suffix EOR");
    // SHA3-256 over the upstream field-digest tag followed by one zero ring.
    constexpr uint8_t digest[]{
        0x77, 0x38, 0x64, 0xe6, 0xba, 0x30, 0x2e, 0xe5, 0x57, 0xa0, 0x63, 0xfb, 0x4a, 0xb6, 0xd4, 0x43, 0x74, 0xa8, 0x48, 0x1f, 0x53, 0xa9, 0x52, 0x3e, 0x22, 0x86, 0xaf, 0xcd, 0x07, 0xa8, 0xb1, 0x2d
    };
    require(!std::memcmp(bytes.data() + eor_size, digest, sizeof(digest)), "terminal suffix E digest");
    const uint8_t z[]{0, 4, 0, 0, 0, 0, 0, 0, 0};
    require(!std::memcmp(bytes.data() + eor_size + 32, z, sizeof(z)), "terminal suffix nonce and Golomb–Rice wire");
    const unsigned rejected = 0;
    predecessor.upload(&rejected);
    check(cudaGraphLaunch(exec, nullptr));
    check(cudaDeviceSynchronize());
    output.download(&record);
    require(!record.success && record.size == 0, "terminal suffix consumed a rejected predecessor");
    check(cudaGraphExecDestroy(exec));
    free_opening_wire(wire);
    free_terminal_opening(suffix);
}

template<unsigned degree, unsigned subring>
static void check_coefficient_packing() {
    constexpr unsigned positions = 2, blocks = 2, stride = degree / subring;
    constexpr unsigned packing_bits = __builtin_ctz(stride), tail_bits = __builtin_ctz(subring);
    constexpr unsigned ring_bits = packing_bits + tail_bits, variables = ring_bits + 2;
    constexpr size_t live = degree * positions * blocks - 3;
    const Ext unit{1, 0};
    std::array<Ext, variables> point{};
    std::vector<uint64_t> source(live);
    for (unsigned i = 0; i < variables; ++i) point[i] = {3 + i, 5 + i};
    for (size_t i = 0; i < live; ++i) source[i] = (i * 13) % 79;
    Buffer<uint64_t> coefficients(source.size()), partials(2 * subring * blocks);
    Buffer<uint64_t> reduced(2 * subring), quotient(2 * subring);
    Buffer<FoldTerm> challenges(2 * blocks);
    Buffer<Ext> logical_point(variables), evaluation(1);
    Buffer<unsigned> success(1);
    coefficients.upload(source.data(), source.size());
    logical_point.upload(point.data(), point.size());
    const FoldTerm terms[]{{0, -1}, {degree - 2, 2}, {degree / 4, 1}, {degree / 2, -2}};
    challenges.upload(terms, std::size(terms));
    PackingPlan* plan = nullptr;
    check(prepare_packing(&plan, {coefficients.device, logical_point.device, live,
        variables, degree, subring, positions, blocks}, partials.device, evaluation.device, success.device));
    check(record_packing(plan, nullptr));
    check(record_packing_fold(plan, challenges.device, 2, success.device, reduced.device, quotient.device, nullptr));
    check(cudaDeviceSynchronize());

    const auto eq = [&](unsigned start, unsigned bits, unsigned index) {
        Ext value = unit;
        for (unsigned i = 0; i < bits; ++i)
            value = value * ((index & (1u << i)) ? point[start + i] : unit - point[start + i]);
        return value;
    };
    std::array<uint64_t, 2 * subring * blocks> expected{};
    Ext scalar{};
    for (unsigned b = 0; b < blocks; ++b) {
        for (unsigned c = 0; c < subring; ++c) {
            Ext value{};
            for (unsigned p = 0; p < positions; ++p) {
                for (unsigned l = 0; l < stride; ++l) {
                    const size_t i = (b * positions + p) * degree + stride * c + l;
                    if (i < live) value = value + Ext{source[i], 0} * eq(0, packing_bits, l) * eq(ring_bits, 1, p);
                }
            }
            expected[2 * b * subring + c] = value.c0;
            expected[(2 * b + 1) * subring + c] = value.c1;
            scalar = scalar + value * eq(packing_bits, tail_bits, c) * eq(ring_bits + 1, 1, b);
        }
    }
    std::array<uint64_t, 2 * subring> expected_reduced{}, expected_quotient{}, actual_reduced{}, actual_quotient{};
    for (unsigned b = 0; b < blocks; ++b)
        for (unsigned plane = 0; plane < 2; ++plane)
            for (unsigned c = 0; c < subring; ++c)
                for (unsigned t = 0; t < 2; ++t) {
                    const auto term = terms[2 * b + t];
                    const unsigned target = c + term.position / stride;
                    const unsigned index = plane * subring + target % subring;
                    const uint64_t value = reduce(wide(expected[(2 * b + plane) * subring + c],
                        signed_digit(term.coefficient).c0));
                    if (target >= subring) {
                        expected_reduced[index] = sub(expected_reduced[index], value);
                        expected_quotient[index] = add(expected_quotient[index], value);
                    } else {
                        expected_reduced[index] = add(expected_reduced[index], value);
                    }
                }
    std::array<uint64_t, 2 * subring * blocks> actual{};
    Ext folded{};
    partials.download(actual.data(), actual.size());
    reduced.download(actual_reduced.data(), actual_reduced.size());
    quotient.download(actual_quotient.data(), actual_quotient.size());
    evaluation.download(&folded);
    require(actual == expected && folded.c0 == scalar.c0 && folded.c1 == scalar.c1, "coefficient packing partials");
    require(expected_reduced == actual_reduced && expected_quotient == actual_quotient, "coefficient packing products");
    free_packing(plan);
}

static void check_opening_components() {
    check_coefficient_packing<64, 32>();
    check_coefficient_packing<64, 8>();
    check_coefficient_packing<128, 8>();
    check_coefficient_packing<2048, 64>();
    check_coefficient_packing<2048, 32>();
    check_terminal_opening();
    check_fold_search(false, false);
    check_fold_search(true, false);
    check_fold_search(true, true);
    check_eor(1, 1, 0);
    check_eor(2, 2, 0);
    check_eor(9, 6, 3);
    check_eor(10, 6, 0);
    check_eor(12, 6, 7);
    check_eor(3, 2, 0, true);
    check_witness_layout();
    check_terminal(0, false);
    check_terminal(4, false);
    check_terminal(4, true);
    check_fold_response(false, 64);
    check_fold_response(true, 64);
    check_fold_response(false, 512);
    check_fold_response(false, 1024);
    check_fold_response(false, 2048);
    check_opening_wire();
}

int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--check-opening-components")) {
        check_opening_components();
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--bench-range")) {
        benchmark_range(false);
        benchmark_range(true);
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--check-stage1-norm")) {
        check_stage1_opening(7, 4, true);
        check_stage1_opening(10, 4, true);
        return 0;
    }
    if (argc > 1) {
        if ((argc != 4 && argc != 5) || std::strcmp(argv[1], "--bench")) {
            std::fprintf(stderr, "usage: %s [--check-opening-components | --check-stage1-norm | --bench WITNESS_LOG2 REPLAYS [dense|factored]]\n", argv[0]);
            return 2;
        }
        char *end_n{}, *end_replays{};
        const auto n = std::strtoul(argv[2], &end_n, 10);
        const auto replays = std::strtoul(argv[3], &end_replays, 10);
        const bool dense = argc == 5 && !std::strcmp(argv[4], "dense");
        if (*end_n || *end_replays || n < 12 || n > 32 || !replays || replays > UINT32_MAX ||
            (argc == 5 && !dense && std::strcmp(argv[4], "factored"))) {
            std::fprintf(stderr, "expected witness log2 12 through 32, positive replays and dense or factored\n");
            return 2;
        }
        check_fold_prefix(unsigned(n), 6, true, false, true, unsigned(replays), dense);
        return 0;
    }
    check_opening_components();
    check_fold_prefix(8, 3, false, true, false);
    check_fold_prefix(9, 3, false, false, false);
    check_fold_prefix(12, 3, true, true, true);
    check_fold_prefix(13, 3, true, false, false);
    check_fold_prefix(10, 4, true, true, true);
    check_fold_prefix(14, 4, true, true, true);
    check_stage1_opening(7, 4, false);
    check_stage1_opening(7, 4, true);
    check_stage1_opening(10, 4, true);
    check_stage1_opening(8, 8, true);
    check_stage1_opening(10, 16, false);
    check_stage1_opening(11, 32, true);
    check_stage1_opening(12, 64, false);
    check_stage1_opening(13, 64, true);
    run_range(3, 4, 7);
    run_range(10, 8, 1001);
    run_range(12, 4, 4001);
    run_range(19, 8, 262151);
    run_range(3, 4, 7, true);
    run_tree(7, 16, 2, 2, false);
    run_tree(10, 16, 2, 2, false);
    run_tree(11, 32, 4, 4, false);
    run_tree(12, 64, 4, 8, false);
    run_tree(10, 32, 0, 1, true);
    run_tree(13, 64, 0, 1, true);
    run(2, 3, 17);
    run(9, 4, 16);
    run(10, 5, 15);
    run(11, 6, 0);
    run(18, 8, 16, 8, true);
    run(12, 4, 17, 1, true);
    run(13, 4, 17, 3, true, false);
    run(15, 4, 17, 3, true, false, 3);
    run(11, 3, 15, 4, true, false, 3, 0, 633);
    run(12, 3, 16, 4, true, false, 3, 0, 1343);
    run(15, 3, 17, 4, true, false, 3, 0, 15921);
    run(12, 2, 17, 3, true, false, 3, 0, 2971);
    run(15, 3, 16, 6, true, false, 6, 0, 16639);
    run(16, 3, 16, 7, true, false, 7, 0, 33417);
    run(18, 3, 16, 7, true, false, 7, 0, 130123);
    run(12, 4, 15, 4, true, true, 3, 1239, 1511);
    run(9, 4, 16, 4, true);
}
