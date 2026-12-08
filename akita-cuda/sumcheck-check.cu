#include "sumcheck.cuh"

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
                bool compressed = false, bool dense_linear = true) {
    const size_t size = size_t{1} << n;
    const size_t live = size - 3;
    std::mt19937_64 random(n);
    auto ext = [&] { return Ext{random() % modulus, random() % modulus}; };
    std::vector<uint8_t> digits((live * digit_bits + 7) / 8);
    std::vector<Ext> w(size), weight(size), point(n);
    for (auto& r : point) r = ext();
    if (dense_linear) for (auto& r : weight) r = ext();
    const std::vector<Ext> linear_weight = weight;
    const size_t coeff_count = size_t{1} << factor_bits;
    std::vector<Ext> coefficients(coeff_count), lanes(factor_bits ? size / coeff_count : 1);
    if (factor_bits) {
        for (auto& r : coefficients) r = ext();
        for (auto& r : lanes) r = ext();
        for (size_t i = 0; i < size; ++i) weight[i] = weight[i] + coefficients[i % coeff_count] * lanes[i / coeff_count];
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
    Buffer<Ext> d_weight(dense_linear ? size : 1), d_point(n), d_claim(1), d_gamma(1), d_challenges(n),
                d_evaluation(1), d_final(1);
    Buffer<Ext> d_coefficients(coeff_count), d_lanes(lanes.size());
    Buffer<SparseWeight> d_sparse(compressed ? sparse.size() : 1);
    Buffer<Duplex> d_seed(1), d_transcript(1);
    Buffer<Round> d_messages(n);
    Buffer<unsigned> d_success(1);
    d_digits.upload(digits.data(), digits.size());
    if (dense_linear) d_weight.upload(linear_weight.data(), size);
    if (factor_bits) {
        d_coefficients.upload(coefficients.data(), coefficients.size());
        d_lanes.upload(lanes.data(), lanes.size());
    }
    if (compressed) d_sparse.upload(sparse.data(), sparse.size());
    d_point.upload(point.data(), n);
    d_claim.upload(&claim);
    d_gamma.upload(&gamma);
    d_seed.upload(&transcript);

    Stage2Plan* plan = nullptr;
    check(build_stage2(&plan, {d_digits.device, dense_linear ? d_weight.device : nullptr, d_point.device,
                              d_seed.device, d_claim.device, d_gamma.device, live, digit_bits, n,
                              factor_bits ? d_coefficients.device : nullptr,
                              factor_bits ? d_lanes.device : nullptr, factor_bits,
                              compressed ? indices.data() : nullptr,
                              compressed ? d_sparse.device : nullptr, sparse.size()},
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

int main() {
    run_range(3, 4, 7);
    run_range(10, 8, 1001);
    run_range(12, 4, 4001);
    run_range(19, 8, 262151);
    run_range(3, 4, 7, true);
    run(2, 3, 17);
    run(9, 4, 16);
    run(10, 5, 15);
    run(11, 6, 0);
    run(18, 8, 16, 8, true);
    run(12, 4, 17, 1, true);
    run(13, 4, 17, 3, true, false);
    run(9, 4, 16, 4, true);
}
