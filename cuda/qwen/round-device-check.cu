#include "round.cuh"
#include "product.cuh"
#include "lookup-row.cuh"
#include "selector.cuh"
#include "projection.cuh"
#include "duplex.cuh"
#include "shout.cuh"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace qwen_cuda;

#define CUDA(call) do { \
    const auto code = (call); \
    if (code != cudaSuccess) { \
        std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(code)); \
        std::exit(1); \
    } \
} while (false)

template<class T>
struct Device {
    T* ptr{};
    explicit Device(size_t count) { CUDA(cudaMalloc(&ptr, count * sizeof(T))); }
    ~Device() { cudaFree(ptr); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void copy(const T* source, size_t count) {
        CUDA(cudaMemcpy(ptr, source, count * sizeof(T), cudaMemcpyHostToDevice));
    }
};

void check(size_t low_count, size_t high_count, size_t units, Ext e0, Ext e1) {
    const size_t pairs = low_count * high_count * units;
    std::vector<uint64_t> base(pairs * 2);
    std::vector<Ext> extension(pairs * 2), low(low_count), high(high_count);
    for (size_t i = 0; i < base.size(); ++i) {
        base[i] = i % 17;
        extension[i] = {i % 19, i % 23};
    }
    for (size_t i = 0; i < low.size(); ++i) low[i] = {i + 1, i % 7};
    for (size_t i = 0; i < high.size(); ++i) high[i] = {i + 1, i % 11};
    const Ext factor{9, 10}, challenge{27, 13};
    Ext reference[4]{};
    for (size_t i = 0; i < pairs; ++i) {
        const Ext eq = low[(i / units) % low_count] * high[i / (units * low_count)];
        for (unsigned point = 0; point < 4; ++point) {
            const Ext x{point, 0};
            const Ext a = akita_cuda::fold({base[2*i],0}, {base[2*i+1],0}, x);
            const Ext b = akita_cuda::fold(extension[2*i], extension[2*i+1], x);
            reference[point] = reference[point] + a * b * factor * eq * akita_cuda::fold(e0, e1, x);
        }
    }
    Device<uint64_t> d_base(base.size());
    Device<Ext> d_extension(extension.size()), d_low(low.size()), d_high(high.size()), scalars(4);
    d_base.copy(base.data(), base.size());
    d_extension.copy(extension.data(), extension.size());
    d_low.copy(low.data(), low.size());
    d_high.copy(high.data(), high.size());
    const Ext constants[4]{e0, e1, reference[0] + reference[1], challenge};
    scalars.copy(constants, 4);
    const Column columns[2]{{d_base.ptr, nullptr, {}}, {nullptr, d_extension.ptr, {}}};
    Device<Column> d_columns(2);
    d_columns.copy(columns, 2);
    Device<Term> d_terms(1);
    const Term term{factor, 0, 1};
    d_terms.copy(&term, 1);
    const RoundInput input{d_columns.ptr, d_terms.ptr, d_low.ptr, d_high.ptr, scalars.ptr,
        scalars.ptr + 1, scalars.ptr + 2, low_count, high_count, units, 1};
    Device<RoundSums> scratch(round_scratch(input));
    Device<RoundSamples> samples(1);
    Device<Ext> folded(pairs);
    cudaStream_t stream;
    CUDA(cudaStreamCreate(&stream));
    CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    CUDA(record_round(input, scratch.ptr, {samples.ptr}, stream));
    CUDA(record_fold(columns[1], scalars.ptr + 3, pairs, folded.ptr, stream));
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    CUDA(cudaStreamEndCapture(stream, &graph));
    CUDA(cudaGraphInstantiate(&executable, graph, 0));
    CUDA(cudaGraphLaunch(executable, stream));
    CUDA(cudaStreamSynchronize(stream));
    RoundSamples actual{};
    std::vector<Ext> folded_values(pairs);
    CUDA(cudaMemcpy(&actual, samples.ptr, sizeof(actual), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(folded_values.data(), folded.ptr, pairs * sizeof(Ext), cudaMemcpyDeviceToHost));
    const auto equal = [](Ext l, Ext r) { return l.c0 == r.c0 && l.c1 == r.c1; };
    if (!equal(actual.at_zero, reference[0]) || !equal(actual.at_two, reference[2]) ||
        !equal(actual.at_three, reference[3])) std::exit(2);
    for (size_t i = 0; i < pairs; ++i) {
        if (!equal(folded_values[i], akita_cuda::fold(extension[2*i], extension[2*i+1], challenge))) {
            std::exit(3);
        }
    }
    CUDA(cudaGraphExecDestroy(executable));
    CUDA(cudaGraphDestroy(graph));
    CUDA(cudaStreamDestroy(stream));
}

void check_buckets(size_t rows) {
    std::vector<uint8_t> keys(rows);
    std::vector<Ext> weights(rows);
    LaneSums reference{};
    for (size_t i = 0; i < rows; ++i) {
        const uint8_t key = i % 15 != 0 ? (i % 16) : absent;
        keys[i] = key;
        weights[i] = {akita_cuda::modulus - 1 - i, i};
        if (key != absent) reference.lane[key] = reference.lane[key] + weights[i];
    }
    Device<uint8_t> d_keys(rows);
    Device<Ext> d_weights(rows);
    d_keys.copy(keys.data(), rows);
    d_weights.copy(weights.data(), rows);
    Device<LaneSums> scratch(shout_scratch(rows)), sums(1);
    Device<unsigned> invalid(1);
    const unsigned valid = 0;
    invalid.copy(&valid, 1);
    CUDA(record_lane_sums(d_keys.ptr, d_weights.ptr, rows, scratch.ptr, sums.ptr,
                          invalid.ptr, nullptr));
    LaneSums got{};
    unsigned flag = 0;
    CUDA(cudaMemcpy(&got, sums.ptr, sizeof(got), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&flag, invalid.ptr, sizeof(flag), cudaMemcpyDeviceToHost));
    if (flag) std::exit(4);
    for (unsigned lane = 0; lane < shout_lanes; ++lane) {
        if (!is_zero(got.lane[lane] - reference.lane[lane])) std::exit(5);
    }
}

void check_product() {
    constexpr unsigned vars = 7, inner = 2, n = 1 << vars;
    const size_t columns_n = 3;
    const Ext coefficient{7, 13};
    const Ext bias{3, 9};
    const Ext equality[vars - inner]{{6, 3}, {0, 0}, {13, 9}, {11, 2}, {2, 8}};
    std::vector<uint64_t> base(n);
    std::vector<Ext> lhs(n), rhs(n);
    Ext total{};
    for (unsigned i = 0; i < n; ++i) {
        base[i] = i + 1;
        lhs[i] = {base[i], 0};
        rhs[i] = {2 * i % 17, i % 9};
        Ext weight = one;
        for (unsigned j = 0; j < vars - inner; ++j)
            weight = weight * ((i >> (j + inner)) & 1 ? equality[j] : one - equality[j]);
        total = total + weight * (coefficient * lhs[i] * rhs[i] + bias * rhs[i]);
    }
    Device<uint64_t> b(n);
    b.copy(base.data(), n);
    Device<Ext> e(n), eq(vars - inner), point(vars), values(columns_n), claim(1), result(1);
    e.copy(rhs.data(), n);
    eq.copy(equality, vars - inner);
    claim.copy(&total, 1);
    const Column columns[]{{b.ptr, nullptr, {}}, {nullptr, e.ptr, {}}, {nullptr, nullptr, bias}};
    const Term terms[]{{coefficient, 0, 1}, {one, 2, 1}};
    Device<Term> d_terms(2);
    d_terms.copy(terms, 2);
    Device<akita_cuda::Duplex> transcript(1);
    const akita_cuda::Duplex initial{};
    transcript.copy(&initial, 1);
    Device<unsigned> valid(1);
    unsigned ok = 1;
    valid.copy(&ok, 1);
    const ProductShape shape{vars, inner, unsigned(columns_n), 2};
    Device<uint8_t> proof(product_proof_bytes(shape));
    Device<uint8_t> workspace(product_workspace_bytes(shape, columns));
    ProductPlan* plan{};
    CUDA(prepare_product(&plan, shape, {columns, d_terms.ptr, eq.ptr, claim.ptr, transcript.ptr},
        {proof.ptr, point.ptr, values.ptr, result.ptr, valid.ptr}, workspace.ptr,
        product_workspace_bytes(shape, columns)));
    cudaStream_t stream;
    CUDA(cudaStreamCreate(&stream));
    CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    CUDA(record_product(plan, stream));
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    CUDA(cudaStreamEndCapture(stream, &graph));
    CUDA(cudaGraphInstantiate(&executable, graph, 0));
    CUDA(cudaGraphLaunch(executable, stream));
    CUDA(cudaStreamSynchronize(stream));
    Ext challenges[vars]{}, terminal[columns_n]{}, final{};
    CUDA(cudaMemcpy(challenges, point.ptr, sizeof(challenges), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(terminal, values.ptr, sizeof(terminal), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&final, result.ptr, sizeof(final), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&ok, valid.ptr, sizeof(ok), cudaMemcpyDeviceToHost));
    Ext weight = one;
    for (unsigned j = 0; j < vars; ++j) {
        const Ext r = challenges[j];
        for (size_t i = 0; i < lhs.size() / 2; ++i) {
            lhs[i] = akita_cuda::fold(lhs[2 * i], lhs[2 * i + 1], r);
            rhs[i] = akita_cuda::fold(rhs[2 * i], rhs[2 * i + 1], r);
        }
        lhs.resize(lhs.size() / 2);
        rhs.resize(rhs.size() / 2);
        if (j >= inner) {
            const Ext b = equality[j - inner];
            weight = weight * (b * r + (one - b) * (one - r));
        }
    }
    if (!ok || !is_zero(terminal[0] - lhs[0]) || !is_zero(terminal[1] - rhs[0]) ||
        !is_zero(terminal[2] - bias) || !is_zero(final - weight * (coefficient * lhs[0] * rhs[0] + bias * rhs[0])))
        std::exit(6);
    CUDA(cudaGraphExecDestroy(executable));
    CUDA(cudaGraphDestroy(graph));
    CUDA(cudaStreamDestroy(stream));
    free_product(plan);
}

Ext eq_weight(const Ext* point, unsigned vars, size_t index) {
    Ext weight = one;
    for (unsigned j = 0; j < vars; ++j) {
        const auto r = point[j];
        weight = weight * ((index >> j) & 1 ? r : one - r);
    }
    return weight;
}

void check_lookup() {
    constexpr unsigned chunks = 2, vars = 7, live = 97, count = 1 << vars, table_entries = 61;
    const Ext anchor[vars]{{3, 5}, {2, 7}, {0, 0}, {1, 0}, {5, 8}, {13, 17}, {19, 11}};
    std::vector<uint8_t> keys(chunks * live);
    std::vector<int32_t> table(table_entries);
    for (unsigned i = 0; i < table_entries; ++i) table[i] = int32_t(i * 27) - 12;
    Ext low[16]{}, high[8]{};
    for (unsigned i = 0; i < 16; ++i) low[i] = eq_weight(anchor, 4, i);
    for (unsigned i = 0; i < 8; ++i) high[i] = eq_weight(anchor + 4, 3, i);
    Ext value{}, address{}, padding{};
    for (unsigned i = 0; i < count; ++i) {
        const Ext weight = low[i % 16] * high[i / 16];
        if (i >= live) {
            padding = padding + weight;
            continue;
        }
        const unsigned key = (13 * i + 7) % table_entries;
        for (unsigned j = 0; j < chunks; ++j) keys[j * live + i] = (key >> (4 * j)) & 15;
        const int32_t v = table[key];
        value = value + weight * Ext{v < 0 ? akita_cuda::modulus - uint64_t(-v) : uint64_t(v), 0};
        address = address + weight * Ext{key, 0};
    }
    Device<uint8_t> d_keys(keys.size());
    d_keys.copy(keys.data(), keys.size());
    Device<int32_t> d_table(table.size());
    d_table.copy(table.data(), table.size());
    Device<Ext> d_low(16), d_high(8), d_anchor(vars), public_values(5);
    d_low.copy(low, 16);
    d_high.copy(high, 8);
    d_anchor.copy(anchor, vars);
    const Ext bases[]{padding, value, address, {7, 22}, {9, 31}};
    public_values.copy(bases, 5);
    Device<akita_cuda::Duplex> transcript(1);
    const akita_cuda::Duplex initial{};
    transcript.copy(&initial, 1);
    Device<Ext> address_point(4 * chunks), row_point(vars), evaluation(1), claim(1), lanes(16 * chunks), values(chunks);
    Device<unsigned> valid(1);
    unsigned ok = 1;
    valid.copy(&ok, 1);
    const size_t address_bytes = lookup_address_workspace_bytes(chunks);
    const size_t row_bytes = lookup_row_workspace_bytes(vars, chunks);
    Device<uint8_t> scratch(address_bytes > row_bytes ? address_bytes : row_bytes);
    Device<uint8_t> proof(32 * chunks * 4 + lookup_row_proof_bytes(vars, chunks));
    LookupAddressInput input{d_keys.ptr, d_table.ptr, d_low.ptr, d_high.ptr, public_values.ptr,
        public_values.ptr + 1, public_values.ptr + 2, public_values.ptr + 3, public_values.ptr + 4,
        transcript.ptr, live, 16, table_entries, chunks};
    LookupAddressOutput output{proof.ptr, address_point.ptr, evaluation.ptr, claim.ptr, valid.ptr};
    LookupAddressPlan* plan{};
    CUDA(prepare_lookup_address(&plan, input, output, scratch.ptr, address_bytes));
    CUDA(record_lookup_address(plan, nullptr));
    LookupRowInput row{d_keys.ptr, address_point.ptr, d_anchor.ptr, evaluation.ptr, claim.ptr,
                       transcript.ptr, live, vars, chunks};
    LookupRowOutput answer{proof.ptr + 32 * chunks * 4, row_point.ptr, lanes.ptr, values.ptr, valid.ptr};
    CUDA(record_lookup_rows(row, answer, scratch.ptr, row_bytes, nullptr));
    Ext at[4 * chunks]{}, rows[vars]{}, got[chunks]{};
    CUDA(cudaMemcpy(at, address_point.ptr, sizeof(at), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(rows, row_point.ptr, sizeof(rows), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(got, values.ptr, sizeof(got), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&ok, valid.ptr, sizeof(ok), cudaMemcpyDeviceToHost));
    if (!ok) std::exit(7);
    for (unsigned c = 0; c < chunks; ++c) {
        Ext want{};
        for (unsigned i = 0; i < live; ++i)
            want = want + eq_weight(rows, vars, i) * eq_weight(at + c * 4, 4, keys[c * live + i]);
        if (!is_zero(got[c] - want)) std::exit(8);
    }
    free_lookup_address(plan);
}

void check_selector() {
    constexpr unsigned vars = 7, live = 83, digits = 24, address_begin = 23, address_count = 9;
    std::vector<uint8_t> keys(live);
    for (unsigned i = 0; i < live; ++i) {
        const unsigned bits = i < 6 ? 1 : i < 12 ? 2 : i < 18 ? 3 : 4;
        keys[i] = (i * 7 + 1) & ((1 << bits) - 1);
    }
    const Ext gamma{8, 1}, beta{3, 7}, range_tag{11, 4};
    const Ext anchor[vars + 4]{{5, 9}, {2, 7}, {0, 0}, {1, 0}, {5, 8}, {13, 17},
                              {19, 11}, {2, 4}, {3, 8}, {6, 6}, {12, 21}};
    Ext digit[digits], address[address_count], weights[live - digits], table[16];
    for (unsigned i = 0; i < digits; ++i) digit[i] = {3 + 2 * i, i};
    for (unsigned i = 0; i < address_count; ++i) address[i] = {4 + i, 3 * i};
    for (unsigned i = 0; i < live - digits; ++i) weights[i] = {7 + i, i};
    for (unsigned i = 0; i < 16; ++i) table[i] = {2 * i, i + 4};
    Ext hamming{}, sum{};
    for (unsigned i = 0; i < live; ++i) {
        hamming = hamming + gamma * eq_weight(anchor + 4, vars, i);
        sum = sum + (i < digits ? digit[i] * Ext{keys[i], 0} : weights[i - digits] * table[keys[i]]);
        if (i >= address_begin && i < address_begin + address_count)
            sum = sum + address[i - address_begin] * Ext{keys[i], 0};
    }
    Device<uint8_t> d_keys(live);
    d_keys.copy(keys.data(), live);
    Device<Ext> d_digits(digits), d_address(address_count), d_weights(live - digits), d_table(16);
    d_digits.copy(digit, digits);
    d_address.copy(address, address_count);
    d_weights.copy(weights, live - digits);
    d_table.copy(table, 16);
    Device<Ext> d_anchor(vars + 4), challenges(3);
    const Ext combined[]{gamma, beta, range_tag};
    challenges.copy(combined, 3);
    d_anchor.copy(anchor, vars + 4);
    Device<akita_cuda::Duplex> transcript(1);
    const akita_cuda::Duplex initial{};
    transcript.copy(&initial, 1);
    Device<unsigned> valid(1);
    unsigned ok = 1;
    valid.copy(&ok, 1);
    const SelectorPart part{digits, live, d_weights.ptr, d_table.ptr};
    const SelectorInput input{d_keys.ptr, d_anchor.ptr, challenges.ptr, challenges.ptr + 1,
        challenges.ptr + 2, d_digits.ptr, d_address.ptr, &part, 1, live, address_begin, address_count,
        {6, 12, 18, 24}, vars, transcript.ptr};
    Device<uint8_t> scratch(selector_workspace_bytes(input)), proof(selector_proof_bytes(vars));
    Device<Ext> point(vars + 4), actual(3);
    const SelectorOutput output{proof.ptr, point.ptr, actual.ptr, actual.ptr + 1, actual.ptr + 2, valid.ptr};
    SelectorPlan* plan{};
    CUDA(prepare_selector(&plan, input, output, scratch.ptr, selector_workspace_bytes(input)));
    CUDA(record_selector(plan, nullptr));
    Ext evaluated[3]{}, r[vars + 4]{};
    CUDA(cudaMemcpy(evaluated, actual.ptr, sizeof(evaluated), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(r, point.ptr, sizeof(r), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&ok, valid.ptr, sizeof(ok), cudaMemcpyDeviceToHost));
    Ext want{};
    for (unsigned i = 0; i < live; ++i) want = want + eq_weight(r, 4, keys[i]) * eq_weight(r + 4, vars, i);
    if (!ok || !is_zero(evaluated[0] - want) || !is_zero(evaluated[1] - sum - hamming) ||
        !is_zero(evaluated[2] - hamming)) std::exit(9);
    free_selector(plan);
}

Ext integer(int64_t v) {
    return {v < 0 ? akita_cuda::modulus - uint64_t(-v) : uint64_t(v), 0};
}

void check_projection() {
    constexpr unsigned tokens = 3, output = 5, inner = 7;
    int32_t x[tokens * inner], w[output * inner], y[tokens * output], prior[tokens * output];
    uint8_t remainder[3][tokens * output];
    for (unsigned i = 0; i < tokens * inner; ++i) x[i] = int(i * 91 % 1007) - 501;
    for (unsigned i = 0; i < output * inner; ++i) w[i] = int(i * 97 % 1297) - 610;
    for (unsigned i = 0; i < tokens; ++i) for (unsigned j = 0; j < output; ++j) {
        const unsigned row = i * output + j;
        prior[row] = int(row) - 9;
        int64_t z = 512;
        for (unsigned k = 0; k < inner; ++k) z += int64_t(x[i * inner + k]) * w[j * inner + k];
        const auto q = z >> 10;
        y[row] = int32_t(q + prior[row]);
        for (unsigned k = 0; k < 3; ++k) remainder[k][row] = ((z - q * 1024) >> (4 * k)) & 15;
    }
    Device<int32_t> a(tokens * inner), b(output * inner), result(tokens * output), skip(tokens * output);
    Device<uint8_t> rem(3 * tokens * output);
    a.copy(x, tokens * inner);
    b.copy(w, output * inner);
    result.copy(y, tokens * output);
    skip.copy(prior, tokens * output);
    rem.copy(&remainder[0][0], 3 * tokens * output);
    ProjectionMatrix p{{a.ptr, nullptr, nullptr, tokens, inner, inner, 1},
        {b.ptr, nullptr, nullptr, output, inner, inner, 1},
        {result.ptr, nullptr, nullptr, tokens, output, output, 1},
        {skip.ptr, nullptr, nullptr, tokens, output, output, 1}, {}};
    for (unsigned i = 0; i < 3; ++i)
        p.remainder[i] = {nullptr, rem.ptr + i * tokens * output, nullptr, tokens, output, output, 1};
    Device<uint8_t> proof(projection_proof_bytes(&p, 1));
    Device<Ext> token_point(2), output_point(3), inner_point(3), evals(5), factors(2);
    Device<akita_cuda::Duplex> transcript(1);
    const akita_cuda::Duplex initial{};
    transcript.copy(&initial, 1);
    Device<unsigned> valid(1);
    unsigned ok = 1;
    valid.copy(&ok, 1);
    ProjectionPlan* plan{};
    CUDA(prepare_projection(&plan, &p, 1, {transcript.ptr, proof.ptr, token_point.ptr,
        output_point.ptr, inner_point.ptr, evals.ptr, factors.ptr, valid.ptr}));
    CUDA(record_projection(plan, nullptr));
    Ext rt[2]{}, ro[3]{}, ri[3]{}, got[5]{}, fact[2]{};
    CUDA(cudaMemcpy(rt, token_point.ptr, sizeof(rt), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(ro, output_point.ptr, sizeof(ro), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(ri, inner_point.ptr, sizeof(ri), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(got, evals.ptr, sizeof(got), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(fact, factors.ptr, sizeof(fact), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&ok, valid.ptr, sizeof(ok), cudaMemcpyDeviceToHost));
    Ext want[5]{}, left{}, right{};
    if (!ok) std::exit(10);
    for (unsigned t = 0; t < tokens; ++t) for (unsigned j = 0; j < output; ++j) {
        const unsigned i = t * output + j;
        const auto v = eq_weight(rt, 2, t) * eq_weight(ro, 3, j);
        want[0] = want[0] + v * integer(y[i]);
        want[1] = want[1] + v * integer(prior[i]);
        for (unsigned k = 0; k < 3; ++k) want[k + 2] = want[k + 2] + v * Ext{remainder[k][i], 0};
    }
    for (unsigned k = 0; k < inner; ++k) {
        const auto v = eq_weight(ri, 3, k);
        for (unsigned i = 0; i < tokens; ++i) left = left + v * eq_weight(rt, 2, i) * integer(x[i * inner + k]);
        for (unsigned i = 0; i < output; ++i) right = right + v * eq_weight(ro, 3, i) * integer(w[i * inner + k]);
    }
    for (unsigned i = 0; i < 5; ++i) if (!is_zero(got[i] - want[i])) std::exit(11);
    if (!is_zero(fact[0] - left) || !is_zero(fact[1] - right)) std::exit(12);
    free_projection(plan);
}

int main() {
    check(91, 1, 3, one, one);
    check(267, 31, 1, Ext{11, 2}, Ext{13, 4});
    check(2, 5003, 1, Ext{1, 7}, zero);
    check_product();
    check_lookup();
    check_selector();
    check_projection();
    check_buckets(97);
    check_buckets(8197);
    std::puts("CUDA Graph rounds, product sumcheck and Shout reductions match direct evaluation");
}
