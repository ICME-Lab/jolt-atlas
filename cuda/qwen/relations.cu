#include "relations.cuh"
#include "layer.cuh"

#include <algorithm>

namespace qwen_cuda {
namespace {

constexpr unsigned division_terms = 6;
constexpr unsigned silu_terms = 15;

unsigned log_size(unsigned n) {
    unsigned result = 0;
    for (; n > 1; n = (n + 1) / 2) ++result;
    return result;
}

struct Arena {
    uint8_t* base;
    size_t bytes{};
    template<class T> T* take(size_t count) {
        bytes = (bytes + alignof(T) - 1) & ~(size_t(alignof(T) - 1));
        auto* p = base ? reinterpret_cast<T*>(base + bytes) : nullptr;
        bytes += count * sizeof(T);
        return p;
    }
};

struct Memory {
    Ext *anchor, *mix, *coefficients, *claim;
    ProductColumn* columns;
    ProductTerm* terms;
    ProductDigits* digits;
    void* scratch;
    size_t scratch_bytes;
};

ProductInput product(Memory m, unsigned bits, unsigned count, unsigned terms, akita_cuda::Duplex* transcript,
                     bool cubic = false) {
    return {m.columns, m.terms, count, terms, bits, 0, m.anchor, m.claim, transcript, nullptr, cubic};
}

Memory layout(Arena& a, unsigned bits, unsigned columns, unsigned terms, unsigned mix, size_t other) {
    Memory m{a.take<Ext>(bits), a.take<Ext>(mix), a.take<Ext>(terms), a.take<Ext>(1),
        a.take<ProductColumn>(columns), a.take<ProductTerm>(terms), a.take<ProductDigits>(2), nullptr, 0};
    a.take<Ext>(0);
    m.scratch_bytes = std::max(other, product_workspace_bytes(product(m, bits, columns, terms, nullptr)));
    m.scratch = a.take<uint8_t>(m.scratch_bytes);
    return m;
}

__device__ void term(Memory m, unsigned i, unsigned a, unsigned b, Ext coefficient,
                     unsigned third = UINT32_MAX) {
    m.coefficients[i] = coefficient;
    m.terms[i] = {m.coefficients + i, a, b, 0, third};
}

__global__ void division_terms_kernel(AttentionDivision in, Memory m, unsigned padded_width) {
    const unsigned thread = threadIdx.x;
    if (thread < 5) {
        ProductColumn column = thread < 4 ? in.witness[thread] : ProductColumn{};
        if (thread == 4) column.constant = {1, 0};
        column.live = size_t(in.tokens) * padded_width;
        column.width = in.width;
        column.pitch = padded_width;
        column.row_stride = thread == 0 ? 1 : in.width;
        column.broadcast = thread == 0;
        m.columns[thread] = column;
    }
    if (!thread) {
        const Ext k = *m.mix, two{2, 0}, unit{1, 0}, zero{};
        term(m, 0, 0, 1, two);
        term(m, 1, 4, 1, two);
        term(m, 2, 2, 4, unit - k);
        term(m, 3, 0, 4, two * k - unit);
        term(m, 4, 4, 4, k - unit);
        term(m, 5, 3, 4, zero - k);
        *m.claim = two * *in.numerator;
    }
}

__device__ Ext prefix_weight(size_t live, const Ext* point, unsigned bits) {
    const Ext unit{1, 0};
    if (live == (size_t{1} << bits)) return unit;
    Ext prefix = unit, sum{};
    for (unsigned i = bits; i; --i) {
        const Ext r = point[i - 1], l = unit - r;
        if (live & (size_t{1} << (i - 1))) {
            sum = sum + prefix * l;
            prefix = prefix * r;
        } else prefix = prefix * l;
    }
    return sum;
}

__global__ void check_mask(RelationResult result, unsigned column, unsigned x, unsigned y,
                           unsigned x_bits, unsigned y_bits) {
    const Ext expected = prefix_weight(x, result.point, x_bits) * prefix_weight(y, result.point + x_bits, y_bits);
    const auto actual = result.terminal[column];
    if (expected.c0 != actual.c0 || expected.c1 != actual.c1) atomicAnd(result.valid, 0u);
}

__global__ void silu_terms_kernel(SiluRelation in, Memory m) {
    const unsigned t = threadIdx.x;
    if (t < 9) {
        ProductColumn column{};
        switch (t) {
        case 5: column.packed = m.digits; break;
        case 6: column.packed = m.digits + 1; break;
        case 7: column.constant = {1, 0}; break;
        case 8: if (in.check_activation) column = in.witness[5]; break;
        default: column = in.witness[t]; break;
        }
        column.live = in.lookup.live;
        m.columns[t] = column;
    }
    if (!t) {
        ProductDigits address{};
        for (unsigned i = 0; i < in.lookup.chunks; ++i) address.digit[i] = in.lookup.digit[i];
        address.count = in.lookup.chunks;
        m.digits[0] = address;
        address.table = in.lookup.table;
        address.entries = in.lookup.entries;
        m.digits[1] = address;
        *m.claim = {};
        const int c = (in.lookup.entries - 1) / 2, d = 2 * c, scale = in.product_shift ? 1 << in.product_shift : c / 16;
        const int coefficients[silu_terms]{
            c, -c, -c*c, 1, -c, 1, -d, d, 1, -d*scale, -d, d*(scale/2), d, -d, -1};
        constexpr unsigned relations[silu_terms]{0,0,0,0,0,1,1,2,2,2,2,2,3,3,3};
        constexpr unsigned left[silu_terms]{5,0,7,5,2,2,2,6,5,4,3,7,8,6,5};
        constexpr unsigned right[silu_terms]{7,7,7,2,7,5,5,1,2,7,7,7,7,7,2};
        for (unsigned i = 0; i < (in.check_activation ? silu_terms : 12); ++i)
            term(m, i, left[i], right[i], m.mix[relations[i]] * akita_cuda::signed_digit(coefficients[i]),
                 i == 5 ? 5 : i == 8 ? 1 : UINT32_MAX);
    }
}

__global__ void lookup_claim(const Ext* result, const Ext* gamma, Ext* claim) {
    *claim = result[6] + *gamma * result[5];
}

__host__ __device__ unsigned limb_groups(unsigned bits) {
    return unsigned(bits >= 4) + unsigned(bits % 4 != 0);
}

bool valid(ExponentRelation in) {
    return in.variables <= 30 && in.shift <= 32 && in.high_bits <= 63 && in.sentinel < 65536;
}

__global__ void exponent_terms(ExponentRelation in, Memory m) {
    const unsigned low = limb_groups(in.shift), high = limb_groups(in.high_bits);
    const unsigned unity = 3 + low + high, row = threadIdx.x;
    if (row < unity) m.columns[row] = in.witness[row];
    if (row == unity) {
        ProductColumn c{};
        c.live = size_t{1} << in.variables;
        c.constant = {1, 0};
        m.columns[unity] = c;
    }
    if (row) return;
    const Ext zero{}, unit{1, 0}, shift{uint64_t{1} << in.shift, 0};
    const Ext batch = *m.mix, masked = shift + batch * Ext{in.sentinel, 0};
    term(m, 0, 0, unity, unit);
    term(m, 1, 1, unity, zero - unit);
    term(m, 2, 2, unity, zero - shift);
    unsigned column = 3, index = 3;
    for (unsigned part = 0; part < 2; ++part) {
        const unsigned bits = part ? in.high_bits : in.shift;
        for (unsigned rem = 0; rem < 2; ++rem) {
            if ((!rem && bits < 4) || (rem && !(bits % 4))) continue;
            const Ext scale{rem ? (uint64_t{1} << (bits & ~3u)) : uint64_t{1}, 0};
            if (part) term(m, index++, column, 2, batch * scale);
            term(m, index++, column, unity, zero - (part ? masked * scale : scale));
            ++column;
        }
    }
    *m.claim = zero;
}

bool valid(AttentionDivision in) {
    return in.tokens && in.tokens <= 65535 && in.width && in.width <= 1024;
}

bool valid(RelationResult out) { return out.proof && out.point && out.terminal && out.valid; }

} // namespace

size_t attention_division_workspace_bytes(AttentionDivision in) {
    if (!valid(in)) return 0;
    Arena a{nullptr};
    layout(a, log_size(in.tokens) + log_size(in.width), 5, division_terms, 1, 0);
    return a.bytes;
}

cudaError_t record_attention_division(AttentionDivision in, RelationResult out,
                                      void* workspace, size_t bytes, cudaStream_t stream) {
    const size_t need = attention_division_workspace_bytes(in);
    if (!need || !workspace || bytes < need || uintptr_t(workspace) % alignof(Ext) ||
        !in.witness || !in.anchor || !in.numerator || !in.transcript || !valid(out)) return cudaErrorInvalidValue;
    const unsigned col = log_size(in.width), row = log_size(in.tokens);
    Arena a{static_cast<uint8_t*>(workspace)};
    auto m = layout(a, col + row, 5, division_terms, 1, 0);
    m.anchor = const_cast<Ext*>(in.anchor);
    const auto challenge = record_challenges({in.transcript, m.mix, 1, out.valid}, stream);
    if (challenge != cudaSuccess) return challenge;
    division_terms_kernel<<<1, 32, 0, stream>>>(in, m, 1u << col);
    const auto status = record_product(product(m, col + row, 5, division_terms, in.transcript),
        {out.proof, out.point, out.terminal, out.valid}, m.scratch, m.scratch_bytes, stream);
    if (status != cudaSuccess) return status;
    check_mask<<<1, 1, 0, stream>>>(out, 4, in.width, in.tokens, col, row);
    return cudaPeekAtLastError();
}

size_t silu_relation_workspace_bytes(SiluRelation in) {
    const auto other = lookup_workspace_bytes(in.lookup);
    if (!other) return 0;
    Arena a{nullptr};
    layout(a, in.lookup.row_variables, 9, silu_terms, 4, other);
    return a.bytes;
}

cudaError_t record_silu_relation(SiluRelation in, SiluResult out,
                                 void* workspace, size_t bytes, cudaStream_t stream) {
    const size_t need = silu_relation_workspace_bytes(in);
    if (!need || !workspace || bytes < need || uintptr_t(workspace) % alignof(Ext) ||
        !in.witness || !in.lookup.transcript || !valid(out.relation) ||
        out.lookup.valid != out.relation.valid) return cudaErrorInvalidValue;
    for (unsigned c = 0; c < in.lookup.chunks; ++c) if (!in.lookup.digit[c]) return cudaErrorInvalidValue;
    const auto transcript = in.lookup.transcript;
    const unsigned bits = in.lookup.row_variables, count = 3 + unsigned(in.check_activation);
    Arena a{static_cast<uint8_t*>(workspace)};
    const auto m = layout(a, bits, 9, silu_terms, 4, lookup_workspace_bytes(in.lookup));
    auto status = record_challenges({transcript, m.anchor, bits, out.relation.valid}, stream);
    if (status == cudaSuccess) status = record_challenges({transcript, m.mix, count, out.relation.valid}, stream);
    if (status != cudaSuccess) return status;
    silu_terms_kernel<<<1, 32, 0, stream>>>(in, m);
    status = record_product(product(m, bits, 8 + unsigned(in.check_activation), in.check_activation ? silu_terms : 12, transcript, true),
        {out.relation.proof, out.relation.point, out.relation.terminal, out.relation.valid}, m.scratch, m.scratch_bytes, stream);
    if (status != cudaSuccess) return status;
    check_mask<<<1, 1, 0, stream>>>(out.relation, 7, in.lookup.live, 1, bits, 0);
    status = record_challenges({transcript, m.mix, 1, out.relation.valid}, stream);
    if (status == cudaSuccess) status = record_challenges({transcript, m.mix + 1, 1, out.relation.valid}, stream);
    if (status != cudaSuccess) return status;
    lookup_claim<<<1, 1, 0, stream>>>(out.relation.terminal, m.mix, m.claim);
    in.lookup.anchor = out.relation.point;
    in.lookup.claim = m.claim;
    in.lookup.gamma = m.mix;
    in.lookup.range_tag = m.mix + 1;
    return record_lookup(in.lookup, out.lookup, m.scratch, m.scratch_bytes, stream);
}

size_t exponent_relation_workspace_bytes(ExponentRelation in) {
    if (!valid(in)) return 0;
    Arena a{nullptr};
    const unsigned low = limb_groups(in.shift), high = limb_groups(in.high_bits);
    layout(a, in.variables, 4 + low + high, 3 + low + 2 * high, 1, 0);
    return a.bytes;
}

cudaError_t record_exponent_relation(ExponentRelation in, RelationResult out,
                                     void* workspace, size_t bytes, cudaStream_t stream) {
    const size_t need = exponent_relation_workspace_bytes(in);
    if (!need || !workspace || bytes < need || uintptr_t(workspace) % alignof(Ext) ||
        !in.witness || !in.transcript || !valid(out)) return cudaErrorInvalidValue;
    Arena a{static_cast<uint8_t*>(workspace)};
    const unsigned low = limb_groups(in.shift), high = limb_groups(in.high_bits);
    const unsigned columns = 4 + low + high, terms = 3 + low + 2 * high;
    const auto m = layout(a, in.variables, columns, terms, 1, 0);
    auto status = record_challenges({in.transcript, m.anchor, in.variables, out.valid}, stream);
    if (status == cudaSuccess) status = record_challenges({in.transcript, m.mix, 1, out.valid}, stream);
    if (status != cudaSuccess) return status;
    exponent_terms<<<1, 32, 0, stream>>>(in, m);
    status = record_product(product(m, in.variables, columns, terms, in.transcript),
        {out.proof, out.point, out.terminal, out.valid}, m.scratch, m.scratch_bytes, stream);
    if (status != cudaSuccess) return status;
    check_mask<<<1, 1, 0, stream>>>(out, columns - 1, 1u << in.variables, 1, in.variables, 0);
    return cudaPeekAtLastError();
}

} // namespace qwen_cuda
