#include "sumcheck.cuh"
#include "range_math.cuh"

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

static void absorb(Duplex& state, Ext value) {
    const uint64_t words[] = {value.c0, value.c1};
    state.squeeze = 17;
    for (uint64_t word : words) {
        if (state.absorb == 17) {
            permute(state.words);
            state.absorb = 0;
        }
        state.words[state.absorb++] = word;
    }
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
    if (norm) {
        // Keep both allocations live so replay must read the newly bound response.
        Buffer<Ext> other_response(response_len);
        auto values = response;
        const size_t changed = response_len - 1;
        values[changed] = values[changed] + one;
        other_response.upload(values.data(), response_len);
        const Ext other_claim = claim + merge * (square(values[changed]) - square(response[changed]));
        HostResult result{};
        for (unsigned alternate : {0u, 1u, 0u}) {
            const Stage1TreeInput input{{d_digits.device, point.data(), &seed, live, 8, n, basis},
                alternate ? &other_claim : &claim, nullptr, nullptr, leaf.data(), lanes, 0,
                alternate ? other_response.device : d_response.device, response_len, &range_claim, &merge};
            check(cudaError_t(akita_cuda_stage1(&input, &result)));
            require(result.success, "norm graph replay used stale response pointer");
            const auto& expected = alternate ? values : response;
            require(!alternate || !same(result.coefficients[0][0], norm_messages[0].terms[0]) ||
                    !same(result.coefficients[0][1], norm_messages[0].terms[1]),
                    "rebinding the norm input did not change the round");
            Ext evaluation{};
            for (size_t i = 0; i < response_len; ++i) {
                Ext weight = one;
                for (unsigned j = 0; j < n; ++j) {
                    const Ext at = result.challenges[j];
                    weight = weight * ((i >> j & 1) ? at : one - at);
                }
                evaluation = evaluation + weight * expected[i];
            }
            require(same(evaluation, result.norm), "norm graph replay returned a wrong evaluation");
        }
    }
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

static void check_bridge_replay() {
    // Both allocations stay live so their addresses are distinct. Replaying
    // the same graph must read the newly bound witness and transcript inputs.
    const uint8_t first = 4, second = 0;
    void* witnesses[2]{};
    check(cudaError_t(akita_cuda_upload_witness(&first, 1, &witnesses[0])));
    check(cudaError_t(akita_cuda_upload_witness(&second, 1, &witnesses[1])));
    require(witnesses[0] != witnesses[1], "bridge test needs different allocations");
    Duplex transcript{};
    transcript.squeeze = 17;
    Ext tau{9, 1};
    HostResult result{};
    for (unsigned trial : {0u, 1u, 0u}) {
        Stage1TreeInput input{};
        input.witness = {static_cast<const uint8_t*>(witnesses[trial]), &tau,
                         &transcript, 2, 2, 1, 4};
        check(cudaError_t(akita_cuda_stage1(&input, &result)));
        const Ext range = fold({}, trial ? Ext{} : Ext{2, 0}, result.challenges[0]);
        require(result.success && same(result.terminal[0], range) &&
                same(result.claim, range_polynomial<2>(range)), "cached range graph read stale inputs");
        tau = tau + one;
    }
    const Ext gamma{7, 4};
    for (unsigned trial : {0u, 1u, 0u}) {
        const Ext claim = trial ? Ext{} : tau * (gamma + gamma);
        Stage2Input input{static_cast<const uint8_t*>(witnesses[trial]), nullptr, &tau,
                          &transcript, &claim, &gamma, 2, 2, 1};
        check(cudaError_t(akita_cuda_stage2(&input, 0, &result)));
        const Ext r = result.challenges[0];
        const Ext witness = trial ? Ext{} : r;
        const Ext expected = gamma * eq_at(tau, r) * witness * (witness + one);
        require(result.success && same(result.terminal[0], witness) &&
                same(result.claim, expected), "cached relation graph read stale inputs");
        tau = tau + one;
    }
    // Equal cardinalities can still have different compression topology.
    // Alternate identities, then repeat the first with a new weight.
    uint8_t identities[2][32]{};
    identities[1][31] = 1;
    const uint32_t support[] = {0, 1};
    for (unsigned trial = 0; trial < 4; ++trial) {
        const unsigned index = trial % 2;
        const SparseWeight sparse{{11 + trial, 2}, {5, 4}};
        const Ext claim = tau * (gamma + gamma) + (index ? sparse.linear + sparse.binary + sparse.binary : Ext{});
        Stage2Input input{static_cast<const uint8_t*>(witnesses[0]), nullptr, &tau,
                          &transcript, &claim, &gamma, 2, 2, 1};
        input.sparse_indices = support + index;
        input.sparse_weights = &sparse;
        input.sparse_count = 1;
        input.sparse_identity = trial == 3 ? nullptr : identities[index];
        check(cudaError_t(akita_cuda_stage2(&input, 0, &result)));
        const Ext r = result.challenges[0];
        const Ext basis = index ? r : one - r;
        const Ext expected = (gamma * eq_at(tau, r) + basis * sparse.binary) * r * (r + one)
                           + basis * sparse.linear * r;
        require(result.success && same(result.terminal[0], r) && same(result.claim, expected),
                "cached relation graph used different compression support");
    }
    for (void* witness : witnesses) akita_cuda_free_witness(witness);
}

static void check_physical() {
    constexpr unsigned ring = 4, limbs = 3, bits = 5, base_bits = 3;
    constexpr PhysicalSegment segments[] = {{0, 4, 0}, {4, 8, 15}};
    constexpr size_t count = 39;
    std::array<uint8_t, (count * bits + 7) / 8> digits{};
    int signed_digits[count];
    for (unsigned i = 0; i < count; ++i) {
        signed_digits[i] = int(i % 7) - 3;
        const unsigned raw = unsigned(signed_digits[i]) & 31;
        for (unsigned bit = 0; bit < bits; ++bit)
            digits[(i * bits + bit) / 8] |= ((raw >> bit) & 1) << ((i * bits + bit) % 8);
    }
    Buffer<uint8_t> witness(digits.size());
    witness.upload(digits.data(), digits.size());
    Ext* device{};
    uint64_t norm[2]{};
    check(cudaError_t(akita_cuda_prepare_physical(witness.device, count, bits, segments, 2, 12,
                                                ring, limbs, base_bits, &device, norm)));
    Ext actual[12];
    check(cudaMemcpy(actual, device, sizeof(actual), cudaMemcpyDeviceToHost));
    akita_cuda_free_physical(device);
    uint64_t sum = 0;
    for (const auto& segment : segments) for (size_t i = 0; i < segment.length; ++i) {
        int value = 0;
        for (unsigned limb = 0; limb < limbs; ++limb) {
            const size_t index = segment.witness_offset + (i / ring) * ring * limbs + limb * ring + i % ring;
            value += signed_digits[index] * int(1u << (limb * base_bits));
        }
        sum += uint64_t(value * value);
        require(same(actual[segment.response_offset + i], signed_digit(value)), "physical response differs");
    }
    require(norm[0] == sum && norm[1] == 0, "physical norm differs");
}

static void check_grinding() {
    for (unsigned absorb : {0u, 16u, 17u}) {
        Duplex start{};
        start.absorb = absorb;
        start.squeeze = absorb ? 17 : 11;
        for (unsigned i = 0; i < 25; ++i) start.words[i] = i * 0x123456789abcdefULL + absorb;
        constexpr unsigned bits = 11;
        Duplex expected{};
        uint64_t first = 0;
        for (;; ++first) {
            expected = start;
            if (expected.absorb == 17) {
                permute(expected.words);
                expected.absorb = 0;
            }
            expected.words[expected.absorb] = first;
            permute(expected.words);
            expected.absorb = 0;
            expected.squeeze = 1;
            if ((expected.words[0] & ((1u << bits) - 1)) == 0) break;
        }
        Duplex actual{};
        uint64_t nonce{};
        check(cudaError_t(akita_cuda_grind(&start, bits, &nonce, &actual)));
        require(nonce == first && std::memcmp(&expected, &actual, sizeof(actual)) == 0,
                "CUDA PoW differs from the native nonce search");
    }
}

int main() {
    check_physical();
    check_grinding();
    check_bridge_replay();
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
    run(12, 4, 15, 4, true, true, 3, 1239, 1511);
    run(9, 4, 16, 4, true);
}
