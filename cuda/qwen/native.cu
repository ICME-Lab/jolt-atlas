#include "native.cuh"

#include <algorithm>
#include <cstring>
#include <limits>

namespace qwen_cuda {
namespace {

enum class Kind { Input, Projection, NormRows, NormEntries, Rotary, Residual, Winner, Gap, Denominator, Attention, Silu };
constexpr size_t kinds = 11, fields = 10;

struct Column {
    size_t start;
    unsigned stride;
};
struct Field {
    unsigned bits;
    uint64_t bias;
    Column columns[16];
};
struct Region {
    size_t len;
    std::vector<Field> values;
};

bool word(std::istream& reader, size_t& result) {
    uint8_t bytes[8];
    if (!reader.read(reinterpret_cast<char*>(bytes), sizeof bytes)) return false;
    uint64_t v = 0;
    for (unsigned i = 0; i < 8; ++i) v |= uint64_t(bytes[i]) << (8 * i);
    if (v > SIZE_MAX) return false;
    result = size_t(v);
    return true;
}

unsigned bits(size_t n) {
    unsigned count = 0;
    for (size_t i = n - 1; i; i >>= 1) ++count;
    return count;
}

bool parse_field(std::istream& reader, Region& region, Field& field,
                 const std::array<size_t, 4>& banks, const std::array<size_t, 4>& offsets,
                 std::array<size_t, 4>* allocated, bool virtual_allowed = false) {
    size_t width, bias;
    if (!word(reader, width) || !word(reader, bias) || width > 62 ||
        (bias && (width ? bias != uint64_t{1} << (width - 1) :
                  !virtual_allowed || (bias != 1 && bias != 2 && bias != 3 && bias != 5 && bias != 6))))
        return false;
    field.bits = unsigned(width);
    field.bias = bias;
    for (unsigned i = 0; i < (width + 3) / 4; ++i) {
        size_t bank, start, stride;
        if (!word(reader, bank) || !word(reader, start) || !word(reader, stride) ||
            bank != std::min<size_t>(4, width - 4 * i) - 1 ||
            !stride || stride > UINT32_MAX || start > banks[bank] ||
            (region.len && (start == banks[bank] || region.len - 1 > (banks[bank] - start - 1) / stride)) ||
            (allocated && region.len > banks[bank] - (*allocated)[bank])) return false;
        field.columns[i] = {offsets[bank] + start, unsigned(stride)};
        if (allocated) (*allocated)[bank] += region.len;
    }
    return true;
}

Digits view(const Field& field, uint8_t* keys, size_t first = 0) {
    Digits result{};
    result.bits = field.bits;
    result.bias = field.bias;
    for (unsigned i = 0; i < (field.bits + 3) / 4; ++i) {
        const auto c = field.columns[i];
        result.column[i] = keys ? keys + c.start + first * c.stride : nullptr;
        result.stride[i] = c.stride;
    }
    return result;
}

Digits lookup(uint8_t* keys, size_t start, size_t rows, unsigned chunks) {
    Digits result{};
    result.bits = 4 * chunks;
    for (unsigned i = 0; keys && i < chunks; ++i) result.column[i] = keys + start + size_t(i) * rows;
    return result;
}

} // namespace

bool read_native_digits(std::istream& reader, ForwardShape shape, uint8_t* keys, size_t capacity,
                        NativeDigits& out) {
    char magic[8];
    size_t count, tokens, heads, width, intermediate, exponent_entries, silu_entries;
    NativeDigits target{};
    if (!reader.read(magic, sizeof magic) || std::memcmp(magic, shape.attention.quotient_lookup ? "QW17DIG3" : "QW16DIG3", 8) ||
        !word(reader, target.rows)) return false;
    std::array<size_t, 4> offsets{};
    size_t digits = 0;
    for (unsigned i = 0; i < offsets.size(); ++i) {
        offsets[i] = digits;
        if (!word(reader, target.banks[i]) || target.banks[i] > target.rows - digits) return false;
        digits += target.banks[i];
    }
    if (!word(reader, count) || !word(reader, tokens) || !word(reader, heads) || !word(reader, width) ||
        !word(reader, intermediate) || !word(reader, exponent_entries) || !word(reader, silu_entries) ||
        !tokens || tokens > 65535 || !heads || heads > 256 || !width || width > 8192 || !shape.hidden ||
        !intermediate || intermediate > 8192 || tokens != shape.attention.tokens ||
        heads != shape.attention.heads || width != shape.attention.width || intermediate != shape.intermediate ||
        exponent_entries != shape.attention.exponent_entries || exponent_entries < 2 || exponent_entries > 65536 ||
        silu_entries != (shape.compact_nonlinear ? 513 : 32769) || count != 21 + 3 * heads || (keys && capacity < target.rows)) return false;
    for (unsigned h = 0; h < heads; ++h) {
        const AttentionWindow window{shape.attention.windows ? shape.attention.windows[h] : 0, target.score_rows};
        target.windows.push_back(window);
        target.score_rows += window.pairs(unsigned(tokens));
    }
    const size_t score_rows = target.score_rows, silu_rows = tokens * intermediate;
    size_t chunk_count = (bits(exponent_entries) + 3) / 4;
    if (shape.attention.quotient_lookup && (!word(reader, chunk_count) || chunk_count < 2 || chunk_count > 5))
        return false;
    const unsigned exponent_chunks = unsigned(chunk_count), silu_chunks = (bits(silu_entries) + 3) / 4;
    target.exponent_chunks = exponent_chunks;
    if (score_rows * exponent_chunks + silu_rows * silu_chunks != target.rows - digits) return false;

    std::array<std::vector<Region>, kinds> regions;
    std::array<size_t, 4> allocated{};
    for (size_t i = 0; i < count; ++i) {
        size_t kind, len, n;
        if (!word(reader, kind) || !word(reader, len) || !word(reader, n) || kind >= kinds || n > fields)
            return false;
        Region region{len, std::vector<Field>(n)};
        for (auto& field : region.values)
            if (!parse_field(reader, region, field, target.banks, offsets, &allocated)) return false;
        regions[kind].push_back(std::move(region));
    }
    size_t virtual_fields;
    if (allocated != target.banks || !word(reader, virtual_fields) || virtual_fields > 256 + heads ||
        !word(reader, target.derived_group) || !word(reader, target.digit_group)) return false;
    for (size_t i = 0; i < virtual_fields; ++i) {
        Region descriptor{};
        Field field{};
        if (!word(reader, descriptor.len) || !descriptor.len ||
            !parse_field(reader, descriptor, field, target.banks, offsets, nullptr, true) ||
            (!field.bits && !field.bias)) return false;
        target.derived_source.push_back(field.bits ? 0 : unsigned(field.bias));
        if (!field.bits) field.bias = 0;
        target.derived.push_back(view(field, keys));
        target.derived_length.push_back(descriptor.len);
    }
    if (reader.peek() != std::istream::traits_type::eof()) return false;
    const auto kind = [&](Kind k) -> const std::vector<Region>& { return regions[size_t(k)]; };
    const size_t expected_counts[]{1, 7, 4, 4, 2, 1, heads, heads, heads, 1, 1};
    const size_t expected_fields[]{1, 2, 10, 4, 2, 1, 1, 2, 1, 3, 5};
    for (size_t i = 0; i < kinds; ++i) {
        if (regions[i].size() != expected_counts[i]) return false;
        for (const auto& region : regions[i])
            if (region.values.size() != expected_fields[i]) return false;
    }
    if (kind(Kind::Silu)[0].values[1].bits || kind(Kind::Input)[0].len != tokens * shape.hidden ||
        kind(Kind::Residual)[0].len != tokens * shape.hidden ||
        kind(Kind::Attention)[0].len != tokens * heads * width ||
        kind(Kind::Silu)[0].len != silu_rows) return false;
    auto& f = target.forward;
    f.input = view(kind(Kind::Input)[0].values[0], keys);
    f.residual = view(kind(Kind::Residual)[0].values[0], keys);
    for (unsigned i = 0; i < 7; ++i) {
        const auto& p = kind(Kind::Projection)[i];
        if (p.len != tokens * forward_projection_shape(shape, i).output) return false;
        f.projection[i] = {view(p.values[0], keys), view(p.values[1], keys)};
    }
    const size_t row_counts[]{tokens, tokens * heads, tokens * shape.attention.kv_heads, tokens};
    const size_t widths[]{shape.hidden, width, width, shape.hidden};
    for (unsigned i = 0; i < 4; ++i) {
        const auto& norm = kind(Kind::NormRows)[i];
        const auto& entries = kind(Kind::NormEntries)[i];
        if (norm.len != row_counts[i] || entries.len != row_counts[i] * widths[i] ||
            entries.values[0].bits != (shape.compact_nonlinear ? 24 : 26) || entries.values[1].bits || entries.values[2].bits ||
            entries.values[3].bits != shape.attention.activation_bits) return false;
        for (unsigned j = 0; j < 10; ++j) f.normal[i].rows[j] = view(norm.values[j], keys);
        for (unsigned j = 0; j < 4; ++j) f.normal[i].entries[j] = view(entries.values[j], keys);
    }
    for (unsigned i = 0; i < 2; ++i) {
        const auto& rope = kind(Kind::Rotary)[i];
        if (rope.len != row_counts[i + 1] * width || rope.values[0].bits != (shape.compact_nonlinear ? 4 : 10)) return false;
        f.rotary[i] = {view(rope.values[0], keys), view(rope.values[1], keys)};
    }
    const auto& silu = kind(Kind::Silu)[0];
    if (silu.values[3].bits != shape.gated_bits ||
        silu.values[2].bits != (shape.mlp_q8 ? 16u : shape.compact_nonlinear ? 4u : 10u)) return false;
    for (unsigned i = 0; i < 5; ++i) f.silu[i] = view(silu.values[i], keys);
    f.silu[5] = lookup(keys, digits + score_rows * exponent_chunks, silu_rows, silu_chunks);

    target.attention.resize(tokens * heads);
    const auto& a = kind(Kind::Attention)[0].values;
    for (size_t h = 0; h < heads; ++h) {
        const auto& winner = kind(Kind::Winner)[h];
        const auto& gap = kind(Kind::Gap)[h];
        const auto& denominator = kind(Kind::Denominator)[h];
        const auto window = target.windows[h];
        if (winner.values[0].bits != 1 || gap.len != window.pairs(unsigned(tokens)) || (shape.attention.quotient_lookup && gap.values[1].bits) || denominator.len != tokens) return false;
        size_t offset = 0;
        for (size_t t = 0; t < tokens; ++t) {
            auto& row = target.attention[h * tokens + t];
            const auto winner_bits = bits(window.live(unsigned(t)));
            if (winner_bits > winner.len - offset) return false;
            for (unsigned b = 0; keys && b < winner_bits; ++b)
                row.winner[b] = view(winner.values[0], keys, offset + b).column[0];
            offset += winner_bits;
            const size_t first = window.pairs(unsigned(t));
            row.gap_low = view(gap.values[0], keys, first);
            row.gap_excess = view(gap.values[1], keys, first);
            row.address = lookup(keys, digits + window.offset + first, score_rows, exponent_chunks);
            row.denominator = view(denominator.values[0], keys, t);
            const size_t start = (h * tokens + t) * width;
            row.quotient = view(a[0], keys, start);
            row.remainder = view(a[1], keys, start);
            row.remainder_limit = view(a[2], keys, start);
        }
        if (offset != winner.len) return false;
    }
    if (keys) {
        const auto writes = [&](Kind type, size_t first, size_t count, ForwardBoundary ready) {
            for (size_t i = first; i < first + count; ++i) {
                const auto& region = kind(type)[i];
                if (!region.len) continue;
                for (const auto& field : region.values)
                    for (unsigned j = 0; j < (field.bits + 3) / 4; ++j) {
                        const auto column = field.columns[j];
                        target.writes.push_back({column.start, region.len, column.stride, ready});
                    }
            }
        };
        constexpr ForwardBoundary projection_ready[]{
            qkv_projection, qkv_projection, qkv_projection, attention_residual,
            mlp_gate_up, mlp_gate_up, down_projection
        };
        constexpr ForwardBoundary norm_ready[]{
            input_normalization, qk_rotation, qk_rotation, attention_residual
        };
        writes(Kind::Input, 0, 1, input_normalization);
        for (unsigned i = 0; i < 7; ++i) writes(Kind::Projection, i, 1, projection_ready[i]);
        for (unsigned i = 0; i < 4; ++i) {
            writes(Kind::NormRows, i, 1, norm_ready[i]);
            writes(Kind::NormEntries, i, 1, norm_ready[i]);
        }
        writes(Kind::Rotary, 0, 2, qk_rotation);
        writes(Kind::Residual, 0, 1, attention_residual);
        for (const auto type : {Kind::Winner, Kind::Gap, Kind::Denominator})
            writes(type, 0, heads, attention_value);
        writes(Kind::Attention, 0, 1, attention_value);
        writes(Kind::Silu, 0, 1, mlp_silu);
        target.writes.push_back({digits, score_rows * exponent_chunks, 1, attention_value});
        target.writes.push_back({digits + score_rows * exponent_chunks, silu_rows * silu_chunks, 1, mlp_silu});
    }
    out = std::move(target);
    return true;
}

} // namespace qwen_cuda
