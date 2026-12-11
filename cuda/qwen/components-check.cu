#include "claims.cuh"
#include "coefficient_packing.cuh"
#include "commitment.cuh"
#include "forward.cuh"
#include "lookup.cuh"
#include "maximum.cuh"
#include "native.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <string_view>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

using namespace qwen_cuda;
using akita_cuda::Duplex;
using akita_cuda::fold;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(status));
}
void require(bool good, const char* message) {
    if (!good) throw std::runtime_error(message);
}

struct Event {
    cudaEvent_t value{};
    Event() { check(cudaEventCreate(&value)); }
    ~Event() { cudaEventDestroy(value); }
};

float elapsed(cudaEvent_t first, cudaEvent_t last) {
    float ms;
    check(cudaEventElapsedTime(&ms, first, last));
    return ms;
}

template<class F> void measure(cudaStream_t stream, const char* label, F run) {
    Event begin, end;
    check(cudaEventRecord(begin.value, stream));
    check(run());
    check(cudaEventRecord(end.value, stream));
    check(cudaEventSynchronize(end.value));
    std::cout << "gpu_ms " << label << ' ' << elapsed(begin.value, end.value) << std::endl;
}

template<class T> struct Device {
    T* data{};
    size_t size;
    explicit Device(size_t n) : size(n) { check(cudaMalloc(&data, n * sizeof(T))); }
    explicit Device(const std::vector<T>& host) : Device(host.size()) {
        check(cudaMemcpy(data, host.data(), size * sizeof(T), cudaMemcpyHostToDevice));
    }
    template<class U = T, std::enable_if_t<!std::is_same_v<U, size_t>, int> = 0>
    explicit Device(T host) : Device(std::vector<T>{host}) {}
    ~Device() { cudaFree(data); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    std::vector<T> read() const {
        std::vector<T> host(size);
        check(cudaMemcpy(host.data(), data, size * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }
};

bool same(Ext a, Ext b) { return a.c0 == b.c0 && a.c1 == b.c1; }

Ext wire(const std::vector<uint8_t>& proof, size_t offset) {
    Ext x{};
    for (unsigned i = 0; i < 8; ++i) {
        x.c0 |= uint64_t(proof.at(offset + i)) << (8 * i);
        x.c1 |= uint64_t(proof.at(offset + 8 + i)) << (8 * i);
    }
    return x;
}

Ext equality(const Ext* p, unsigned bits, size_t i) {
    Ext value{1, 0};
    for (unsigned j = 0; j < bits; ++j, i >>= 1)
        value = value * (i & 1 ? p[j] : Ext{1, 0} - p[j]);
    return value;
}

void compare_staged_commitment(const akita_cuda::CommitmentSchedule& schedule, const void* source,
                                size_t live, akita_cuda::CommitmentView reference, cudaStream_t stream) {
    using namespace akita_cuda;
    CommitmentPlan* raw{};
    check(prepare_commitment(&raw, schedule, stream));
    const std::unique_ptr<CommitmentPlan, decltype(&free_commitment)> plan(raw, free_commitment);
    const auto staged = commitment_view(plan.get());
    check(cudaMemsetAsync(const_cast<uint64_t*>(staged.inner), 0, staged.inner_coefficients * sizeof(uint64_t), stream));
    const size_t rows_per_block = commitment_onehot_rows_per_block(plan.get());
    require(rows_per_block * schedule.onehot_k == schedule.inner.degree * schedule.positions_per_block,
            "wrong selector inner block extent");
    const unsigned live_blocks = unsigned(1 + (live / schedule.onehot_k - 1) / rows_per_block);
    for (unsigned block = live_blocks; block; --block)
        check(record_commitment_inner(plan.get(), source, live, block - 1, 1, stream, {}));
    check(finish_commitment(plan.get(), live, stream, {}));
    check(cudaStreamSynchronize(stream));
    const auto compare = [](const uint64_t* a, const uint64_t* b, size_t count, const char* message) {
        if (!count) return;
        std::vector<uint64_t> left(count), right(count);
        check(cudaMemcpy(left.data(), a, count * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(right.data(), b, count * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        require(left == right, message);
    };
    compare(staged.inner, reference.inner, reference.inner_coefficients, "staged inner image differs");
    compare(staged.outer, reference.outer, reference.outer_coefficients, "staged outer image differs");
    if (schedule.retain_outer_quotients)
        compare(staged.outer_quotients, reference.outer_quotients, reference.outer_coefficients,
                "staged outer quotient differs");
    compare(staged.public_payload, reference.public_payload, reference.public_coefficients,
            "staged public commitment differs");
}

void staged_onehot_check(cudaStream_t stream) {
    using namespace akita_cuda;
    constexpr unsigned lanes = 16, degree = 1024, positions = 8, blocks = 4;
    constexpr unsigned outer_degree = 128, outer_digits = 22;
    constexpr unsigned outer_columns = 2 * degree / outer_degree * outer_digits;
    constexpr unsigned compression_columns = 2 * 64;
    std::vector<uint8_t> keys(3 * degree * positions / lanes - 17);
    for (size_t i = 0; i < keys.size(); ++i) keys[i] = uint8_t((i * 13 + i / 17) % lanes);
    const Device<uint8_t> source(keys);
    const auto matrix = [](size_t count) {
        std::vector<uint64_t> values(count);
        for (size_t i = 0; i < count; ++i) values[i] = 1 + i % 97;
        return values;
    };
    const Device<uint64_t> inner(matrix(degree * positions));
    const Device<uint64_t> outer(matrix(outer_degree * outer_columns));
    const Device<uint64_t> compression(matrix(outer_degree * compression_columns));
    const CommitmentSlice slices[]{{0, 2}, {2, blocks}};
    const CommitmentCompression map{{outer_degree, 1, compression_columns, compression.data}, true};
    CommitmentSchedule schedule{};
    schedule.inner = {degree, 1, positions, inner.data};
    schedule.blocks = blocks;
    schedule.positions_per_block = positions;
    schedule.inner_digits = {1, 3};
    schedule.outer = {outer_degree, 1, outer_columns, outer.data};
    schedule.outer_digits = {outer_digits, 3};
    schedule.slices = slices;
    schedule.slice_count = 2;
    schedule.maps = &map;
    schedule.map_count = 1;
    schedule.retain_outer_quotients = true;
    schedule.onehot_k = lanes;

    CommitmentPlan* raw{};
    check(prepare_commitment(&raw, schedule, stream));
    const std::unique_ptr<CommitmentPlan, decltype(&free_commitment)> plan(raw, free_commitment);
    const size_t live = keys.size() * lanes;
    check(record_commitment(plan.get(), source.data, live, stream));
    check(cudaStreamSynchronize(stream));
    compare_staged_commitment(schedule, source.data, live, commitment_view(plan.get()), stream);
}

void byte_onehot_check(cudaStream_t stream) {
    using namespace akita_cuda;
    constexpr unsigned variables = 11, lanes = 256, positions = 2, subring = 64;
    constexpr size_t domain = size_t{1} << variables, live = domain - lanes;
    const std::vector<uint8_t> keys{255, 128, 0, 127, 254, 1, 42};
    std::vector<uint64_t> dense(live);
    for (size_t i = 0; i < keys.size(); ++i) dense[i * lanes + keys[i]] = 1;
    Device<uint8_t> sparse_source(keys);
    Device<uint64_t> dense_source(dense);
    Device<Ext> point(std::vector<Ext>(variables, Ext{47, 31}));
    for (const unsigned degree : {128u, 1024u}) {
        const unsigned blocks = domain / (degree * positions);
        std::vector<uint64_t> coefficients(degree * positions);
        for (size_t i = 0; i < coefficients.size(); ++i) coefficients[i] = 1 + i % 97;
        Device<uint64_t> matrix(coefficients);
        std::vector<uint32_t> offsets(blocks + 1);
        std::vector<FoldTerm> terms;
        for (unsigned i = 0; i < blocks; ++i) {
            offsets[i] = unsigned(terms.size());
            terms.push_back({uint16_t(i + 1), 1});
            terms.push_back({uint16_t(degree - 1 - i), -2});
        }
        offsets.back() = unsigned(terms.size());
        Device<uint32_t> term_offsets(offsets);
        Device<FoldTerm> challenges(terms);

        std::vector<uint64_t> commitment, packing;
        std::vector<Ext> packed_claims;
        std::vector<int64_t> response;
        for (const unsigned width : {0u, lanes}) {
            const void* source = width ? static_cast<const void*>(sparse_source.data) : dense_source.data;
            CommitmentSchedule schedule{};
            schedule.inner = {degree, 1, positions, matrix.data};
            schedule.blocks = blocks;
            schedule.positions_per_block = positions;
            schedule.inner_digits = {1, 3};
            schedule.onehot_k = width;
            CommitmentPlan* raw{};
            check(prepare_commitment(&raw, schedule, stream));
            const std::unique_ptr<CommitmentPlan, decltype(&free_commitment)> plan(raw, free_commitment);
            check(record_commitment(plan.get(), source, live, stream));
            const auto view = commitment_view(plan.get());
            std::vector<uint64_t> payload(view.public_coefficients);
            check(cudaStreamSynchronize(stream));
            check(cudaMemcpy(payload.data(), view.public_payload, payload.size() * sizeof(uint64_t),
                             cudaMemcpyDeviceToHost));
            if (width) compare_staged_commitment(schedule, source, live, view, stream);

            Device<uint64_t> partials(size_t(blocks) * 2 * subring);
            Device<Ext> opening(blocks);
            Device<unsigned> packed_ok(0u), folded_ok(0u);
            PackingPlan* packing_raw{};
            check(prepare_packing(&packing_raw, {source, point.data, live, variables, degree, subring,
                    positions, blocks, 0, false, nullptr, width}, partials.data, opening.data, packed_ok.data));
            const std::unique_ptr<PackingPlan, decltype(&free_packing)> packed(packing_raw, free_packing);
            check(record_packing(packed.get(), stream));
            FoldResponsePlan* fold_raw{};
            check(prepare_fold_response(&fold_raw, {source, live, term_offsets.data, challenges.data,
                    unsigned(terms.size()), blocks, positions, degree, 1, 3, false, false, 0, width}));
            const std::unique_ptr<FoldResponsePlan, decltype(&free_fold_response)> folded(fold_raw, free_fold_response);
            Device<int64_t> output(fold_response_coefficients(folded.get()));
            check(record_fold_response(folded.get(), output.data, folded_ok.data, stream));
            check(cudaStreamSynchronize(stream));
            require(packed_ok.read()[0] && folded_ok.read()[0], "one-hot kernel rejected the input");
            if (width) {
                require(commitment == payload, "one-hot byte commitment mismatch");
                require(packing == partials.read(), "one-hot byte packing mismatch");
                const auto claims = opening.read();
                require(std::equal(claims.begin(), claims.end(), packed_claims.begin(), same),
                        "one-hot byte packed claim mismatch");
                require(response == output.read(), "one-hot byte response mismatch");
            } else {
                commitment = std::move(payload);
                packing = partials.read();
                packed_claims = opening.read();
                response = output.read();
            }
        }
    }
}

void product_case(cudaStream_t stream, bool cubic) {
    constexpr unsigned bits = 11, unweighted = 2;
    const size_t rows = size_t{1} << bits;
    std::vector<Ext> a(rows), b(rows), c(rows);
    std::vector<int64_t> score(rows);
    for (size_t i = 0; i < rows; ++i) {
        score[i] = (int64_t(i) - 1000) * (int64_t{1} << 34) + 7;
        a[i] = {score[i] < 0 ? akita_cuda::modulus - uint64_t(-score[i]) : uint64_t(score[i]), 0};
        b[i] = {i % 73, i % 11};
        c[i] = {i % 29, i % 37};
    }
    std::vector<Ext> anchor(bits - unweighted, Ext{47, 31});
    anchor[0] = {};
    Ext claim{};
    for (size_t i = 0; i < rows; ++i)
        claim = claim + equality(anchor.data(), anchor.size(), i >> unweighted) * a[i] * b[i] * (cubic ? c[i] : Ext{1, 0});
    Device<int64_t> left(score);
    const unsigned count = cubic ? 3 : 2;
    Device<Ext> right(b), third(c), z(anchor), root(claim), point(bits), terminal{size_t(count)}, final(size_t{1});
    Device<Duplex> transcript(Duplex{{}, 0, 17});
    Device<unsigned> valid(1u);
    ProductColumn causal{nullptr, nullptr, rows};
    causal.score = left.data;
    Device<ProductColumn> columns(std::vector<ProductColumn>{causal, {nullptr, right.data, rows}, {nullptr, third.data, rows}});
    Device<ProductTerm> term(ProductTerm{nullptr, 0, 1, 0, cubic ? 2u : UINT32_MAX});
    const ProductInput input{columns.data, term.data, count, 1, bits, unweighted, z.data, root.data, transcript.data, nullptr, cubic};
    Device<uint8_t> work(product_workspace_bytes(input)),
        proof(size_t(bits * (cubic ? 64 : 48) - unweighted * 16 + 16 * count));
    measure(stream, cubic ? "product_cubic_2048" : "product_2048", [&] { return record_product(input, {proof.data, point.data, terminal.data, valid.data, final.data}, work.data, work.size,
                         stream); });
    check(cudaStreamSynchronize(stream));
    require(valid.read()[0] == 1, "product flagged invalid");
    const auto points = point.read();
    const auto encoded = proof.read();
    Ext prefix{1, 0};
    size_t offset = 0;
    for (unsigned round = 0; round < bits; ++round) {
        const bool weighted = round >= unweighted;
        const unsigned consumed = weighted ? round - unweighted : 0;
        const Ext r = points[round];
        const unsigned retained = weighted ? 0 : unweighted - round - 1;
        const unsigned skip = consumed + unsigned(weighted);
        for (unsigned k = 0; k < (2u + unsigned(weighted) + unsigned(cubic)); ++k) {
            const Ext t{k ? k + 1 : 0, 0};
            Ext value{};
            for (size_t i = 0; i < a.size() / 2; ++i)
                value = value + equality(anchor.data() + skip, anchor.size() - skip, i >> retained) *
                    fold(a[2 * i], a[2 * i + 1], t) * fold(b[2 * i], b[2 * i + 1], t) *
                    (cubic ? fold(c[2 * i], c[2 * i + 1], t) : Ext{1, 0});
            if (weighted) value = value * prefix * fold(Ext{1, 0} - anchor[consumed], anchor[consumed], t);
            require(same(value, wire(encoded, offset)), "incorrect compressed product sample");
            offset += 16;
        }
        if (weighted) prefix = prefix * fold(Ext{1, 0} - anchor[consumed], anchor[consumed], r);
        for (size_t i = 0; i < a.size() / 2; ++i) {
            a[i] = fold(a[2 * i], a[2 * i + 1], r);
            b[i] = fold(b[2 * i], b[2 * i + 1], r);
            c[i] = fold(c[2 * i], c[2 * i + 1], r);
        }
        a.resize(a.size() / 2);
        b.resize(b.size() / 2);
        c.resize(c.size() / 2);
    }
    require(same(a[0], wire(encoded, offset)) && same(b[0], wire(encoded, offset + 16)),
            "incorrect product terminal");
    if (cubic) require(same(c[0], wire(encoded, offset + 32)), "incorrect cubic terminal");
    require(same(prefix * a[0] * b[0] * (cubic ? c[0] : Ext{1, 0}), final.read()[0]), "incorrect product final claim");
}

void product_check(cudaStream_t stream) {
    product_case(stream, false);
    product_case(stream, true);
}

void lookup_check(cudaStream_t stream) {
    constexpr size_t live = 523;
    constexpr unsigned bits = 10, entries = 35;
    std::vector<int32_t> table(entries);
    std::vector<uint8_t> lo(live), hi(live);
    std::vector<Ext> anchor(bits, Ext{13, 17});
    const Ext gamma{19, 23}, tag{11, 9};
    Ext claim{};
    for (unsigned i = 0; i < entries; ++i) table[i] = 12 - int(i) * 3;
    for (size_t i = 0; i < live; ++i) {
        const unsigned key = (i * 31) % entries;
        lo[i] = key & 15;
        hi[i] = key >> 4;
        claim = claim + equality(anchor.data(), bits, i) *
            (akita_cuda::signed_digit(table[key]) + gamma * Ext{key, 0});
    }
    Device<uint8_t> left(lo), right(hi);
    Device<int32_t> public_table(table);
    Device<Ext> z(anchor), q(claim), g(gamma), t(tag);
    Device<Duplex> transcript(Duplex{{}, 0, 17});
    Device<unsigned> valid(1u);
    Device<Ext> address(size_t{8}), point(bits), lanes(size_t{32}), values(size_t{2});
    const LookupInput input{{left.data, right.data}, public_table.data, z.data, q.data, g.data, t.data,
        live, entries, 2, bits, transcript.data};
    Device<uint8_t> proof(lookup_proof_bytes(input)), work(lookup_workspace_bytes(input));
    measure(stream, "lookup_523", [&] { return record_lookup(input, {proof.data, address.data, point.data, lanes.data, values.data, valid.data},
                        work.data, work.size, stream); });
    check(cudaStreamSynchronize(stream));
    require(valid.read()[0] == 1, "lookup terminal identity failed");
    const auto actual = values.read(), row = point.read(), addr = address.read();
    for (unsigned chunk = 0; chunk < 2; ++chunk) {
        Ext expected{};
        for (size_t i = 0; i < live; ++i)
            expected = expected + equality(row.data(), bits, i) *
                equality(addr.data() + 4 * chunk, 4, chunk ? hi[i] : lo[i]);
        require(same(expected, actual[chunk]), "incorrect live lookup claim");
    }
}

void selector_case(cudaStream_t stream, unsigned bits, size_t live, size_t split, const char* label,
                   bool fuse = false) {
    std::vector<uint8_t> key(live);
    std::vector<Ext> anchor(bits + 4, Ext{19, 7}), digit(split), form(live - split), values(16);
    for (unsigned i = 0; i < anchor.size(); ++i) anchor[i] = {19 + i, 7 + 2 * i};
    const Ext gamma{3, 2}, beta{7, 4}, tag{9, 5};
    Ext expected{}, hamming{};
    for (unsigned lane = 0; lane < 16; ++lane) values[lane] = {lane * lane, 3};
    for (size_t i = 0; i < live; ++i) {
        key[i] = (i * 21) % (i < split ? 4 : 16);
        const Ext w = equality(anchor.data() + 4, bits, i);
        hamming = hamming + gamma * w;
        if (i < split) {
            digit[i] = {i % 19, i % 23};
            expected = expected + digit[i] * Ext{key[i], 0};
        } else {
            form[i - split] = {i % 13, i % 31};
            expected = expected + form[i - split] * values[key[i]];
        }
    }
    Device<uint8_t> keys(key);
    Device<Ext> z(anchor), weights(digit), form_weight(form), lane_values(values), g(gamma), b(beta), t(tag);
    Device<SelectorInterval> intervals(std::vector<SelectorInterval>{
        {0, split, weights.data, nullptr, nullptr, nullptr, 2},
        {split, live, nullptr, nullptr, form_weight.data, lane_values.data, 4}});
    Device<Duplex> transcript(Duplex{{}, 0, 17});
    Device<unsigned> valid(1u);
    Device<Ext> point(bits + 4), value(size_t{1}), root(size_t{1}), h(size_t{1});
    const SelectorInput input{keys.data, intervals.data, 2, live, bits, z.data, g.data, b.data, t.data, transcript.data};
    Device<uint8_t> proof(size_t(32 + 48 * (bits + 4))), work(selector_workspace_bytes(input));
    measure(stream, label, [&] { return record_selector(input, {proof.data, point.data, value.data, root.data, h.data, valid.data},
                          work.data, work.size, stream); });
    check(cudaStreamSynchronize(stream));
    require(valid.read()[0] == 1, "selector terminal identity failed");
    require(same(hamming, h.read()[0]) && same(hamming + expected, root.read()[0]), "incorrect selector root");
    const auto r = point.read();
    Ext evaluation{};
    for (size_t i = 0; i < live; ++i)
        evaluation = evaluation + equality(r.data() + 4, bits, i) * equality(r.data(), 4, key[i]);
    require(same(evaluation, value.read()[0]), "incorrect selector opening evaluation");
    if (!fuse) return;

    const auto baseline = proof.read();
    const auto tile_count = 1 + (live - 1) / claim_weight_tile_rows;
    const auto active_tiles = 1 + (split - 1) / claim_weight_tile_rows;
    std::vector<unsigned> offsets(tile_count + 1);
    for (size_t i = 0; i <= tile_count; ++i) offsets[i] = std::min(i, active_tiles);
    const Ext correction{3, 9};
    digit[1] = digit[1] - correction;
    Device<Ext> regular_values(digit), coefficients(live);
    Device<unsigned> starts(offsets), ids{std::vector<unsigned>(active_tiles)}, touched(tile_count);
    Device<uint32_t> destination(1u);
    Device<ClaimBlock> block(ClaimBlock{0, 0});
    ClaimForm regular{};
    regular.constant = {1, 0};
    regular.axis[0] = {nullptr, regular_values.data, 0, 1, split, nullptr};
    regular.dimensions = 1;
    regular.count = split;
    regular.stride = 1;
    Device<ClaimForm> normal(regular);
    ClaimForm irregular{};
    irregular.constant = correction;
    irregular.count = 1;
    irregular.stride = 1;
    irregular.cells = destination.data;
    Device<ClaimForm> indexed(irregular);
    ClaimWeights weights_job{indexed.data, 1, coefficients.data, live, 1, valid.data};
    weights_job.tiles = {normal.data, starts.data, ids.data};
    weights_job.grid = {block.data, 1};
    check(prepare_claim_tiles(weights_job, touched.data, stream));
    weights_job.tiles.touched = touched.data;
    check(record_claim_weights(weights_job, stream));
    Device<SelectorInterval> fused_intervals(std::vector<SelectorInterval>{
        {0, split, coefficients.data, nullptr, nullptr, nullptr, 2},
        {split, live, coefficients.data + split, nullptr, form_weight.data, lane_values.data, 4}});
    Device<Duplex> fresh(Duplex{{}, 0, 17});
    auto fused = input;
    fused.intervals = fused_intervals.data;
    fused.transcript = fresh.data;
    fused.numeric_tiles = weights_job.tiles;
    fused.numeric = coefficients.data;
    Device<uint8_t> fused_work(selector_workspace_bytes(fused));
    check(record_selector(fused, {proof.data, point.data, value.data, root.data, h.data, valid.data},
                          fused_work.data, fused_work.size, stream));
    check(cudaStreamSynchronize(stream));
    require(valid.read()[0] == 1 && baseline == proof.read(), "fused selector differs from prefilled coefficients");

}

void selector_check(cudaStream_t stream) {
    selector_case(stream, 7, 69, 31, "shout_69");
    selector_case(stream, 9, 449, 303, "shout_449");
    selector_case(stream, 10, 769, 311, "shout_769");
    selector_case(stream, 11, 1091, 1021, "shout_1091");
    selector_case(stream, 13, 4103, 3001, "shout_4103", true);
}

void claim_check(cudaStream_t stream) {
    constexpr size_t count = 513;
    constexpr uint64_t bias = 128;
    std::vector<uint8_t> lo(count), hi(count);
    std::vector<Ext> weights(count);
    Ext expected[2]{}, claim{};
    for (size_t i = 0; i < count; ++i) {
        const unsigned encoded = (i * 61 + 7) % 256;
        lo[i] = encoded & 15;
        hi[i] = encoded >> 4;
        weights[i] = {i % 29, i % 47};
        expected[0] = expected[0] + weights[i] * Ext{lo[i], 0};
        expected[1] = expected[1] + weights[i] * Ext{hi[i], 0};
        claim = claim + weights[i] * akita_cuda::signed_digit(int32_t(encoded) - int32_t(bias));
    }
    Device<uint8_t> low(lo), high(hi);
    ProductDigits descriptor{};
    descriptor.digit[0] = low.data;
    descriptor.digit[1] = high.data;
    descriptor.count = 2;
    descriptor.bias = bias;
    Device<ProductDigits> digits(descriptor);
    Device<Ext> public_weights(weights), combined(size_t{1}), mix(size_t{1}), coefficients(count);
    Device<Ext> message(size_t{2}), first(claim);
    Device<const Ext*> values(first.data);
    Device<Duplex> transcript(Duplex{{}, 0, 17});
    Device<unsigned> valid(1u);
    measure(stream, "claim_batch_1", [&] { return record_claim_batch({values.data, nullptr, mix.data, combined.data, 1, transcript.data, valid.data}, stream); });
    ClaimForm form{};
    form.mixing = mix.data;
    form.constant = {1, 0};
    form.axis[0] = {nullptr, public_weights.data, 0, 1, count, nullptr};
    form.dimensions = 1;
    form.count = count;
    form.stride = 1;
    Device<ClaimForm> forms(form);
    const ProjectionDigitReduction input{{forms.data, 1, coefficients.data, count, count, valid.data},
        digits.data, 2, combined.data, transcript.data};
    Device<uint8_t> proof(size_t{32}), work(projection_digits_workspace_bytes(input));
    measure(stream, "digit_claim_513", [&] { return record_projection_digits(input, {proof.data, message.data}, work.data, work.size, stream); });
    check(cudaStreamSynchronize(stream));
    require(valid.read()[0] == 1 && same(combined.read()[0], claim), "opening form combination is incorrect");
    auto encoded = proof.read();
    require(same(wire(encoded, 0), expected[0]) && same(wire(encoded, 16), expected[1]),
        "projection digits do not match the reference evaluation");
}

void cached_claim_check(cudaStream_t stream) {
    constexpr unsigned small_bits = 3, large_bits = 15;
    constexpr size_t count = 421, split = 31;
    std::vector<Ext> point(large_bits);
    for (unsigned i = 0; i < point.size(); ++i) point[i] = {i + 2, i + 9};
    Device<Ext> z(point), mix(Ext{5, 8}), direct(std::vector<Ext>(count, Ext{9, 2})), reference(count);
    Device<Ext> small(size_t{1} << small_bits);
    Device<Ext> large((size_t{1} << basis_low_bits(large_bits)) + (size_t{1} << (large_bits - basis_low_bits(large_bits))));
    Device<unsigned> valid(1u);
    std::vector<ClaimForm> forms(2);
    for (auto& form : forms) {
        form.constant = {2, 3};
        form.mixing = mix.data;
        form.dimensions = 1;
        form.stride = 1;
    }
    forms[0].axis[0] = {z.data, nullptr, small_bits, 1, size_t{1} << small_bits, nullptr};
    forms[0].count = split;
    forms[1].axis[0] = {z.data, nullptr, large_bits, 1, size_t{1} << large_bits, nullptr};
    forms[1].start = split;
    forms[1].count = count - split;
    forms[1].basis_offset = 4091;
    Device<ClaimForm> uncached(forms);
    forms[0].axis[0].cache = small.data;
    forms[1].axis[0].cache = large.data;
    Device<ClaimForm> cached(forms);
    Device<ClaimBasis> bases(std::vector<ClaimBasis>{{z.data, small.data, small_bits}, {z.data, large.data, large_bits}});
    const auto block_list = [](size_t first, size_t second) {
        std::vector<ClaimBlock> blocks;
        for (unsigned part = 0; part < claim_blocks(first); ++part) blocks.push_back({0, part});
        for (unsigned part = 0; part < claim_blocks(second); ++part) blocks.push_back({1, part});
        return blocks;
    };
    Device<ClaimBlock> basis_blocks(block_list(small.size, large.size));
    Device<ClaimBlock> weight_blocks(block_list(split, count - split));
    check(record_claim_bases({bases.data, {basis_blocks.data, unsigned(basis_blocks.size)}}, stream));
    ClaimWeights packed{cached.data, 2, direct.data, count, count - split, valid.data, true};
    packed.grid = {weight_blocks.data, unsigned(weight_blocks.size)};
    check(record_claim_weights(packed, stream));
    check(record_claim_weights({uncached.data, 2, reference.data, count, count - split, valid.data}, stream));
    check(cudaStreamSynchronize(stream));
    const auto actual = direct.read(), expected = reference.read();
    require(valid.read()[0] == 1, "cached weights failed");
    for (size_t i = 0; i < count; ++i)
        require(same(actual[i], expected[i]), "cached direct weights differ from the general gather");

    // The second form overlaps the first and is clipped to the destination.
    forms[1].start = 11;
    forms[1].stride = 2;
    forms[1].clipped = true;
    Device<ClaimForm> overlap(forms);
    packed.forms = overlap.data;
    packed.overwrite = false;
    check(record_claim_weights(packed, stream));
    check(record_claim_weights({overlap.data, 2, reference.data, count, count - split, valid.data}, stream));
    check(cudaStreamSynchronize(stream));
    const auto overlapped = direct.read(), baseline = reference.read();
    require(valid.read()[0] == 1, "packed scatter failed");
    for (size_t i = 0; i < count; ++i)
        require(same(overlapped[i], baseline[i]), "packed scatter differs from the rectangular launch");
}

void maximum_check(cudaStream_t stream) {
    constexpr unsigned tokens = 73, bits = 7;
    std::vector<int64_t> scores(size_t(tokens) * (tokens + 1) / 2);
    std::vector<uint16_t> winners(tokens);
    std::vector<Ext> anchor(bits);
    for (unsigned i = 0; i < bits; ++i) anchor[i] = {3 + i, 6 + i};
    Ext claim{};
    for (unsigned row = 0; row < tokens; ++row) {
        winners[row] = (row * 11 + 5) % (row + 1);
        for (unsigned key = 0; key <= row; ++key)
            scores[size_t(row) * (row + 1) / 2 + key] = 71 + row - std::abs(int(key) - winners[row]);
        claim = claim + equality(anchor.data(), bits, row) * Ext{71 + row, 0};
    }
    Device<int64_t> score_table(scores);
    Device<uint16_t> winner(winners);
    Device<Ext> z(anchor), root(claim), keys(bits), rows(bits), bit_point(bits), bit_value(bits), score(size_t{1});
    Device<Duplex> transcript(Duplex{{}, 0, 17});
    Device<unsigned> valid(1u);
    const MaximumInput input{score_table.data, winner.data, z.data, root.data, tokens, transcript.data};
    Device<uint8_t> proof(maximum_proof_bytes(input)), work(maximum_workspace_bytes(input));
    measure(stream, "maximum_73", [&] { return record_maximum(input, {proof.data, keys.data, rows.data, bit_point.data, score.data,
        bit_value.data, valid.data}, work.data, work.size, stream); });
    check(cudaStreamSynchronize(stream));
    require(valid.read()[0] == 1, "maximum terminal identity failed");
    const auto k = keys.read(), r = rows.read(), b = bit_point.read(), values = bit_value.read();
    Ext score_value{}, expected_bits[bits]{};
    for (unsigned row = 0; row < tokens; ++row) {
        const Ext row_weight = equality(r.data(), bits, row);
        const Ext bit_weight = equality(b.data(), bits, row);
        for (unsigned j = 0; j < bits; ++j)
            if (winners[row] >> j & 1) expected_bits[j] = expected_bits[j] + bit_weight;
        for (unsigned key = 0; key <= row; ++key)
            score_value = score_value + row_weight * equality(k.data(), bits, key) *
                Ext{uint64_t(scores[size_t(row) * (row + 1) / 2 + key]), 0};
    }
    require(same(score_value, score.read()[0]), "maximum produced an incorrect virtual score evaluation");
    for (unsigned j = 0; j < bits; ++j)
        require(same(expected_bits[j], values[j]), "maximum produced an incorrect winner bit evaluation");
}

template<class T> std::vector<T> read(std::istream& in, size_t count) {
    std::vector<T> bytes(count);
    require(bool(in.read(reinterpret_cast<char*>(bytes.data()), count * sizeof(T))), "truncated Qwen oracle");
    return bytes;
}

void forward_check(cudaStream_t stream, cublasHandle_t blas, const char* path, const char* selector_layout) {
    std::ifstream in(path, std::ios::binary);
    const auto tag = read<char>(in, 8);
    const std::string format(tag.begin(), tag.end());
    const bool mlp_q8 = format == "QWCUTR04";
    const bool mixed_windows = format == "QWCUTR05";
    const bool reuse_quotient = mixed_windows || mlp_q8 || format == "QWCUTR03";
    const bool compact = reuse_quotient || format == "QWCUTR02";
    require(compact || format == "QWCUTR01", "unexpected Qwen oracle");
    const auto x = read<uint64_t>(in, 21);
    const unsigned gated_bits = compact ? unsigned(read<uint64_t>(in, 1)[0]) : 30;
    const auto d = [&](unsigned i) { return unsigned(x[i]); };
    const unsigned tokens = d(0), hidden = d(1), heads = d(2), kv = d(3), width = d(4), intermediate = d(5);
    std::vector<unsigned> windows;
    if (mixed_windows) {
        for (auto value : read<uint64_t>(in, heads)) {
            require(value <= 65535, "invalid oracle attention window");
            windows.push_back(unsigned(value));
        }
        require(selector_layout, "mixed-window oracle requires native selector layout");
    }
    const unsigned tile = std::min(tokens, 32u);
    const ForwardShape s{{tokens, heads, kv, width, tile, d(6), std::max(3u, d(6) / 8 + 1), d(10), d(12), d(13) <= 127 ? 1u : 2u, reuse_quotient, windows.empty() ? nullptr : windows.data()},
                         hidden, intermediate, d(7), d(7) / 8 + 1, d(8), d(9), tile, x[14], compact, gated_bits, mlp_q8};
    const size_t n = size_t(tokens) * hidden, q = size_t(tokens) * heads * width;
    const size_t k = size_t(tokens) * kv * width, m = size_t(tokens) * intermediate;
    Device<int32_t> initial(read<int32_t>(in, n));
    std::vector<std::unique_ptr<Device<int8_t>>> packed;
    std::vector<std::unique_ptr<Device<int32_t>>> weights;
    Device<unsigned> valid(1u);
    ForwardInput input{};
    input.hidden = initial.data;
    for (unsigned i = 0; i < 7; ++i) {
        const auto p = forward_projection_shape(s, i);
        weights.push_back(std::make_unique<Device<int32_t>>(read<int32_t>(in, size_t(p.input) * p.output)));
        packed.push_back(std::make_unique<Device<int8_t>>(projection_weight_bytes(p)));
        input.weight[i] = packed.back()->data;
        check(record_projection_weights(p, weights.back()->data, packed.back()->data, valid.data, stream));
    }
    Device<int32_t> input_gain(read<int32_t>(in, hidden)), query_gain(read<int32_t>(in, width));
    Device<int32_t> key_gain(read<int32_t>(in, width)), mlp_gain(read<int32_t>(in, hidden));
    input.gain[0] = input_gain.data;
    input.gain[1] = query_gain.data;
    input.gain[2] = key_gain.data;
    input.gain[3] = mlp_gain.data;
    Device<int32_t> cosine(read<int32_t>(in, tokens * width / 2)), sine(read<int32_t>(in, tokens * width / 2));
    Device<int32_t> exponent(read<int32_t>(in, d(12))), silu(read<int32_t>(in, compact ? 513 : 32769));
    input.cosine = cosine.data;
    input.sine = sine.data;
    input.exponent = exponent.data;
    input.silu = silu.data;
    const auto expected = read<int32_t>(in, n);
    NativeDigits native{};
    std::unique_ptr<Device<uint8_t>> keys;
    std::vector<uint8_t> expected_keys;
    if (selector_layout) {
        std::ifstream layout(selector_layout, std::ios::binary);
        require(read_native_digits(layout, s, nullptr, 0, native), "invalid CUDA selector layout");
        require(native.rows == x[16] && std::equal(native.banks.begin(), native.banks.end(), x.begin() + 17),
                "native selector layout differs from the verifier oracle");
        keys = std::make_unique<Device<uint8_t>>(native.rows);
        check(cudaMemsetAsync(keys->data, 255, keys->size, stream));
        layout.clear();
        layout.seekg(0);
        require(read_native_digits(layout, s, keys->data, keys->size, native), "invalid bound CUDA selector layout");
        expected_keys = read<uint8_t>(in, native.rows);
    } else {
        native.attention.resize(size_t(tokens) * heads);
        for (auto& row : native.attention) row.gap_excess.bits = d(11) > d(10) ? d(11) - d(10) : 0;
    }
    Device<AttentionRow> rows(native.attention);
    Device<int32_t> norm(n), query(q), key(k), value(k), attended(q), projected(n), residual(n),
        mlp_norm(n), gate(m), up(m), gated(m), output(n);
    Device<uint8_t> work(forward_workspace_bytes(s));
    ForwardTrace trace{norm.data, query.data, key.data, value.data, attended.data, projected.data, residual.data,
        mlp_norm.data, gate.data, up.data, gated.data, output.data, nullptr, rows.data, valid.data};
    constexpr unsigned samples = 21;
    const char* labels[]{"input_norm", "qkv", "qk_norm_rope", "attention", "attention_projection_residual_norm",
        "gate_up", "silu", "down"};
    std::array<Event, forward_boundaries> events;
    std::array<cudaEvent_t, forward_boundaries> boundaries;
    for (unsigned i = 0; i < forward_boundaries; ++i) boundaries[i] = events[i].value;
    Event start, end;
    const auto record = [&](const cudaEvent_t* markers) {
        return record_forward(blas, stream, s, input, trace, native.forward, work.data, work.size, markers);
    };
    check(record(nullptr));
    check(cudaStreamSynchronize(stream));
    require(valid.read()[0] == 1, "forward flagged invalid");
    require(output.read() == expected, "full Qwen block output differs from the CPU oracle");
    if (keys) {
        const auto actual = keys->read();
        const auto mismatch = std::mismatch(actual.begin(), actual.end(), expected_keys.begin());
        if (mismatch.first != actual.end())
            throw std::runtime_error("selector key differs from CPU oracle at row " +
                std::to_string(mismatch.first - actual.begin()) + ": CUDA " + std::to_string(*mismatch.first) +
                ", CPU " + std::to_string(*mismatch.second));
        std::cout << "check native_selectors pass rows=" << native.rows << '\n';
    }
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    const auto recorded = record(nullptr);
    const auto ended = cudaStreamEndCapture(stream, &graph);
    check(recorded);
    check(ended);
    check(cudaGraphInstantiate(&executable, graph, 0));
    check(cudaGraphDestroy(graph));
    check(cudaGraphUpload(executable, stream));
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    require(output.read() == expected, "CUDA graph output differs from the CPU oracle");
    std::vector<float> total, resident, sections[forward_boundaries];
    for (unsigned sample = 0; sample < samples; ++sample) {
        check(cudaEventRecord(start.value, stream));
        check(record(nullptr));
        check(cudaEventRecord(end.value, stream));
        check(cudaEventSynchronize(end.value));
        total.push_back(elapsed(start.value, end.value));
        check(cudaEventRecord(start.value, stream));
        check(cudaGraphLaunch(executable, stream));
        check(cudaEventRecord(end.value, stream));
        check(cudaEventSynchronize(end.value));
        resident.push_back(elapsed(start.value, end.value));
        check(cudaEventRecord(start.value, stream));
        check(record(boundaries.data()));
        check(cudaEventSynchronize(boundaries.back()));
        for (unsigned i = 0; i < forward_boundaries; ++i)
            sections[i].push_back(elapsed(i ? boundaries[i - 1] : start.value, boundaries[i]));
    }
    check(cudaGraphExecDestroy(executable));
    const auto median = [](auto& values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };
    std::cout << "forward tokens=" << tokens << " hidden=" << hidden << " heads=" << heads
              << " kv_heads=" << kv << " samples=" << samples << " query_tile=" << tile << '\n';
    std::cout << "median_gpu_ms forward_direct " << median(total) << '\n';
    std::cout << "median_gpu_ms forward_graph " << median(resident) << '\n';
    for (unsigned i = 0; i < forward_boundaries; ++i)
        std::cout << "median_gpu_ms " << labels[i] << ' ' << median(sections[i]) << '\n';
}

void attention_weights_check(cudaStream_t stream, cublasHandle_t blas, unsigned tokens) {
    constexpr unsigned width = 128, heads = 16, kv = 8;
    const unsigned tile = std::min(tokens, 32u);
    std::vector<int32_t> q(size_t(tokens) * heads * width), k(size_t(tokens) * kv * width), v(k.size());
    for (unsigned t = 0; t < tokens; ++t) {
        for (unsigned h = 0; h < heads; ++h) q[(size_t(t) * heads + h) * width] = 1024;
        for (unsigned h = 0; h < kv; ++h) k[(size_t(t) * kv + h) * width] = (t % 64) * 1024;
    }
    for (size_t i = 0; i < v.size(); ++i) v[i] = int32_t(i * 65539u % 8388593) - 4194296;
    std::vector<int32_t> table(64);
    for (unsigned i = 0; i < table.size(); ++i)
        table[i] = std::min(127, int(std::round(128 * std::exp(-double(i) / std::sqrt(128.0)))));
    require(table.back() == 0, "expected an exponent sentinel");
    std::vector<AttentionRow> digits(size_t(tokens) * heads);
    Device<int32_t> dev_q(q), dev_k(k), dev_v(v), exp(table), output(q.size());
    Device<AttentionRow> rows(digits);
    Device<unsigned> valid(1u);
    const AttentionInput input{dev_q.data, dev_k.data, dev_v.data, exp.data};
    const AttentionOutput result{output.data, rows.data, valid.data};
    std::vector<int32_t> reference;
    for (unsigned limbs : {2u, 1u}) {
        AttentionShape shape{tokens, heads, kv, width, tile, 24, 4, 20, unsigned(table.size()), limbs};
        Device<uint8_t> scratch(attention_workspace_bytes(shape));
        cudaGraph_t graph{};
        cudaGraphExec_t executable{};
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        check(record_attention(blas, stream, shape, input, result, scratch.data, scratch.size));
        check(cudaStreamEndCapture(stream, &graph));
        check(cudaGraphInstantiate(&executable, graph, 0));
        check(cudaGraphLaunch(executable, stream));
        check(cudaStreamSynchronize(stream));
        std::vector<float> times;
        for (unsigned repeat = 0; repeat < 5; ++repeat) {
            Event begin, end;
            check(cudaEventRecord(begin.value, stream));
            check(cudaGraphLaunch(executable, stream));
            check(cudaEventRecord(end.value, stream));
            check(cudaEventSynchronize(end.value));
            times.push_back(elapsed(begin.value, end.value));
        }
        check(cudaGraphExecDestroy(executable));
        check(cudaGraphDestroy(graph));
        require(valid.read()[0] == 1, "invalid attention witness");
        auto actual = output.read();
        if (limbs == 2) reference = std::move(actual);
        else require(actual == reference, "one-byte and two-byte attention outputs differed");
        std::sort(times.begin(), times.end());
        std::cout << "attention_weights " << tokens << ' ' << limbs << ' ' << times[2] << ' '
                  << scratch.size << '\n';
    }
}

} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "attention-weights") {
        cudaStream_t stream{};
        cublasHandle_t blas{};
        check(cudaStreamCreate(&stream));
        check(cublasCreate(&blas));
        check(cublasSetStream(blas, stream));
        std::cout << "tokens weight_limbs median_ms workspace_bytes\n";
        for (unsigned tokens : {65u, 1024u, 2048u, 4096u}) attention_weights_check(stream, blas, tokens);
        check(cublasDestroy(blas));
        check(cudaStreamDestroy(stream));
        return 0;
    }
    require(argc <= 4, "expected [Qwen trace oracle path] [component|forward] [selector layout]");
    const bool run_forward = argc >= 2 && (argc == 2 || std::string_view(argv[2]) == "forward");
    const bool run_components = argc <= 2 || std::string_view(argv[2]) == "component";
    require(run_forward || run_components, "expected component or forward");
    std::cout << std::fixed << std::setprecision(6);
    cudaStream_t stream;
    check(cudaStreamCreate(&stream));
    bool passed = true;
    if (run_components) {
        using Check = void (*)(cudaStream_t);
        const std::pair<const char*, Check> tests[]{{"product", product_check}, {"lookup", lookup_check},
            {"shout", selector_check}, {"byte-onehot", byte_onehot_check}, {"staged-commit", staged_onehot_check}, {"claims", claim_check}, {"cached-claims", cached_claim_check}, {"maximum", maximum_check}};
        for (const auto& [name, test] : tests) {
            try {
                test(stream);
                std::cout << "check " << name << " pass" << std::endl;
            } catch (const std::exception& error) {
                passed = false;
                std::cerr << "check " << name << " fail " << error.what() << std::endl;
            }
        }
    }
    if (run_forward) {
        cublasHandle_t handle;
        check(cublasCreate(&handle));
        check(cublasSetStream(handle, stream));
        forward_check(stream, handle, argv[1], argc == 4 ? argv[3] : nullptr);
        check(cublasDestroy(handle));
    }
    check(cudaStreamDestroy(stream));
    if (passed) std::cout << "CUDA checks passed\n";
    return passed ? 0 : 1;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
