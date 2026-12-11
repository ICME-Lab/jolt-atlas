#include "arithmetic.cuh"

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <new>

namespace qwen_cuda {
namespace {

constexpr size_t sequence_block = 256;

struct Storage {
    std::vector<void*> blocks;
    ~Storage() { for (auto p : blocks) cudaFree(p); }

    template<class T> cudaError_t allocate(T*& out, size_t count) {
        out = nullptr;
        if (!count) return cudaSuccess;
        // Register ownership before asking CUDA for the allocation.
        blocks.push_back(nullptr);
        const auto status = cudaMalloc(&out, count * sizeof(T));
        blocks.back() = out;
        return status;
    }

    template<class T> cudaError_t upload(T*& out, const std::vector<T>& host) {
        auto status = allocate(out, host.size());
        if (status == cudaSuccess && !host.empty())
            status = cudaMemcpy(out, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice);
        return status;
    }
};

void append_claim_blocks(std::vector<ClaimBlock>& grid, unsigned form, size_t items) {
    const unsigned count = claim_blocks(items);
    for (unsigned part = 0; part < count; ++part) grid.push_back({form, part});
}

cudaError_t upload_claim_grid(Storage& memory, const std::vector<ClaimBlock>& blocks,
                              ClaimGrid& grid) {
    if (blocks.size() > INT32_MAX) return cudaErrorInvalidValue;
    ClaimBlock* device{};
    const auto status = memory.upload(device, blocks);
    if (status == cudaSuccess) grid = {device, unsigned(blocks.size())};
    return status;
}

cudaError_t prepare_claim_weights(Storage& memory, const std::vector<ClaimForm>& forms,
                                  Ext* coefficients, size_t extent, unsigned* valid, ClaimWeights& out) {
    if (forms.size() > 65535) return cudaErrorInvalidValue;
    size_t maximum = 0;
    std::vector<ClaimBlock> grid;
    for (unsigned i = 0; i < forms.size(); ++i) {
        const auto& form = forms[i];
        if (form.dimensions > 3) return cudaErrorInvalidValue;
        maximum = std::max(maximum, form.count);
        append_claim_blocks(grid, i, form.count);
    }
    ClaimForm* device{};
    const auto status = memory.upload(device, forms);
    if (status != cudaSuccess) return status;
    out = {device, unsigned(forms.size()), coefficients, extent, maximum, valid};
    return upload_claim_grid(memory, grid, out.grid);
}

struct Reader {
    std::istream& in;
    size_t remaining{SIZE_MAX};

    bool bytes(void* out, size_t count) {
        if (count > remaining || !in.read(static_cast<char*>(out), count)) return false;
        remaining -= count;
        return true;
    }
    bool word(uint64_t& out) {
        uint8_t buffer[8];
        if (!bytes(buffer, sizeof buffer)) return false;
        out = 0;
        for (unsigned i = 0; i < 8; ++i) out |= uint64_t(buffer[i]) << (i * 8);
        return true;
    }
};

struct Claim {
    size_t group;
    ClaimForm form;
    unsigned column;
};
struct Equation {
    ProductInput in;
    ProductOutput out;
    std::vector<Claim> claims;
    size_t bytes;
    unsigned mix_count{};
};

struct Projection {
    ProjectionProofJob job;
    Claim left, right;
    std::vector<ProjectionProofResult> results;
    std::vector<Claim> claims;
};
struct VirtualProjection {
    size_t group;
    unsigned rows, width;
    const int32_t* source;
    Ext *point, *evaluation;
};

struct ProjectionGroup {
    ProjectionBatch in;
    ProjectionBatchOutput out;
    std::vector<ModelClaim> claims;
    std::vector<VirtualProjection> given;
    size_t bytes;
};

Ext from_signed(uint64_t n) {
    return {n >> 63 ? akita_cuda::sub(0, uint64_t{0} - n) : n, 0};
}

bool power_of_two(uint64_t n) { return n && !(n & (n - 1)); }

unsigned log2(uint64_t n) {
    unsigned count = 0;
    for (; n > 1; n >>= 1) ++count;
    return count;
}

// Decode a canonical group ID to its existing device storage. The high IDs
// belong to virtual integer tensors and the four native digit banks.
bool resolve(ArithmeticSources src, size_t group, ProductColumn& column, size_t& length,
             const ProductDigits* derived) {
    if (group < 3) {
        column.signed_word = src.dense[group];
        length = src.lengths[group];
        return column.signed_word && length;
    }
    if (group >= src.native->digit_group) {
        const size_t bank = group - src.native->digit_group;
        if (bank >= src.native->banks.size()) return false;
        size_t offset = 0;
        for (size_t j = 0; j < bank; ++j) offset += src.native->banks[j];
        column.digit = src.selector_keys + offset;
        length = src.native->banks[bank];
        return length;
    }
    if (group <= src.native->derived_group) {
        const size_t index = src.native->derived_group - group;
        if (index >= src.native->derived.size()) return false;
        const auto source = src.native->derived_source[index];
        if (source) {
            column.signed_word = src.projection[source - 1];
            if (!column.signed_word) return false;
        } else {
            column.packed = derived + index;
        }
        length = src.native->derived_length[index];
        return length;
    }
    return false;
}

cudaError_t prepare_column(Storage& memory, Reader& in, size_t rows, size_t pitch,
                           ArithmeticSources sources, const ProductDigits* derived, ProductColumn& out,
                           Claim& claim, bool& private_column) {
    uint8_t opcode{}, committed{};
    uint64_t group{}, live = rows * pitch, width = pitch;
    size_t source_length = SIZE_MAX;
    if (!in.bytes(&opcode, 1)) return cudaErrorInvalidValue;
    if (opcode == 2) {
        uint64_t value;
        if (!in.word(value)) return cudaErrorInvalidValue;
        out.constant = from_signed(value);
        out.live = live;
        return cudaSuccess;
    }
    if (opcode == 3) {
        if (!in.word(width) || !width || width > pitch || !in.bytes(&committed, 1) || committed > 1 ||
            (committed && !in.word(group)) || !in.word(live) || !live || live % width || live / width > rows)
            return cudaErrorInvalidValue;
    } else if (opcode == 1) {
        committed = 1;
        if (!in.word(group)) return cudaErrorInvalidValue;
    } else if (opcode != 0) return cudaErrorInvalidValue;
    if (committed && !resolve(sources, group, out, source_length, derived)) return cudaErrorInvalidValue;
    out.live = (live / width) * pitch;
    if (width != pitch) {
        out.width = unsigned(width);
        out.pitch = unsigned(pitch);
        out.row_stride = unsigned(width);
    }

    // Keep strided blocks compact and move only genuinely irregular entries.
    std::vector<SequenceBlock> blocks((live - 1) / sequence_block + 1);
    std::vector<size_t> offsets(blocks.size(), SIZE_MAX);
    std::vector<uint64_t> values;
    for (size_t b = 0; b < blocks.size(); ++b) {
        const size_t count = std::min<size_t>(sequence_block, live - sequence_block * b);
        uint8_t explicit_block = 1;
        if (opcode == 3 && (!in.bytes(&explicit_block, 1) || explicit_block > 1))
            return cudaErrorInvalidValue;
        auto& block = blocks[b];
        if (!explicit_block) {
            if (!in.word(block.first) || !in.word(block.stride)) return cudaErrorInvalidValue;
            const uint64_t last = block.first + block.stride * (count - 1);
            if (committed && (block.first >= source_length || last >= source_length)) return cudaErrorInvalidValue;
        } else {
            offsets[b] = values.size();
            for (size_t i = 0; i < count; ++i) {
                uint64_t v;
                if (!in.word(v)) return cudaErrorInvalidValue;
                if (opcode == 1) v = v ? v - 1 : UINT64_MAX;
                if (committed && v >= source_length && !(opcode == 1 && v == UINT64_MAX))
                    return cudaErrorInvalidValue;
                values.push_back(v);
            }
        }
    }
    uint64_t* device_values{};
    auto status = memory.upload(device_values, values);
    if (status != cudaSuccess) return status;
    for (size_t b = 0; b < blocks.size(); ++b)
        if (offsets[b] != SIZE_MAX) blocks[b].explicit_values = device_values + offsets[b];
    SequenceBlock* device_blocks{};
    status = memory.upload(device_blocks, blocks);
    if (status != cudaSuccess) return status;
    out.sequence = device_blocks;
    out.sequence_public = !committed;
    if (committed) {
        private_column = true;
        claim.group = group;
        claim.form.constant = {1, 0};
        claim.form.count = live;
        claim.form.stride = 1;
        claim.form.sequence = device_blocks;
        claim.form.live_inner = width;
        claim.form.padded_inner = pitch;
    }
    return cudaSuccess;
}

} // namespace

struct ArithmeticPlan {
    Storage memory;
    std::vector<Equation> equations;
    Ext* zero;
    ProductDigits* device_digits;
    std::vector<ProjectionGroup> projections;
    size_t bytes{}, projection_bytes{};
};

cudaError_t prepare_arithmetic(ArithmeticPlan** result, std::istream& input, ArithmeticSources src,
                              akita_cuda::Duplex* transcript, unsigned* valid) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    if (!src.native || !src.selector_keys || !transcript || !valid) return cudaErrorInvalidValue;
    try {
        auto plan = std::make_unique<ArithmeticPlan>();
        char magic[8];
        uint64_t count;
        Reader frames{input};
        if (!frames.bytes(magic, sizeof magic) || std::memcmp(magic, "QW16AR01", 8) ||
            !frames.word(count) || !count || count > 1024) return cudaErrorInvalidValue;
        auto status = plan->memory.upload(plan->zero, std::vector<Ext>(1));
        if (status != cudaSuccess) return status;

        std::vector<ProductDigits> digits(src.native->derived.size());
        for (size_t i = 0; i < digits.size(); ++i) {
            const auto& source = src.native->derived[i];
            auto& dest = digits[i];
            dest.count = (source.bits + 3) / 4;
            dest.bias = source.bias;
            std::copy_n(source.column, dest.count, dest.digit);
            std::copy_n(source.stride, dest.count, dest.stride);
        }
        status = plan->memory.upload(plan->device_digits, digits);
        if (status != cudaSuccess) return status;
        struct Batch {
            std::vector<ProductColumn> columns;
            std::vector<ProductTerm> terms;
            std::vector<Ext> factors;
            std::vector<Claim> claims;
            unsigned equations{};
        };
        std::map<std::tuple<size_t, size_t, bool>, Batch> batches;
        for (size_t i = 0; i < count; ++i) {
            uint64_t frame, rows, pitch, columns;
            if (!frames.word(frame) || frame > SIZE_MAX) return cudaErrorInvalidValue;
            Reader in{input, size_t(frame)};
            if (!in.word(rows) || !in.word(pitch) || !in.word(columns) || !power_of_two(rows) ||
                !power_of_two(pitch) || rows > (uint64_t{1} << 30) / pitch ||
                !columns || columns > 128) return cudaErrorInvalidValue;
            Batch equation;
            equation.columns.resize(columns);
            for (unsigned c = 0; c < columns; ++c) {
                Claim claim{};
                bool private_column = false;
                status = prepare_column(plan->memory, in, rows, pitch, src, plan->device_digits,
                    equation.columns[c], claim, private_column);
                if (status != cudaSuccess) return status;
                if (private_column) {
                    claim.column = c;
                    equation.claims.push_back(claim);
                }
            }
            uint64_t term_count;
            constexpr uint64_t cubic_flag = uint64_t{1} << 31;
            if (!in.word(term_count)) return cudaErrorInvalidValue;
            const bool cubic = term_count & cubic_flag;
            term_count &= ~cubic_flag;
            if (!term_count || term_count > 256) return cudaErrorInvalidValue;
            auto& batch = batches[{rows, pitch, cubic}];
            const unsigned offset = unsigned(batch.columns.size());
            batch.columns.insert(batch.columns.end(), equation.columns.begin(), equation.columns.end());
            for (auto claim : equation.claims) {
                claim.column += offset;
                batch.claims.push_back(claim);
            }
            for (size_t t = 0; t < term_count; ++t) {
                uint64_t c, l, r, third = columns;
                if (!in.word(c) || !in.word(l) || !in.word(r) || l >= columns || r >= columns ||
                    (cubic && (!in.word(third) || third > columns)))
                    return cudaErrorInvalidValue;
                batch.factors.push_back(from_signed(c));
                batch.terms.push_back({nullptr, offset + unsigned(l), offset + unsigned(r), batch.equations,
                                       third == columns ? UINT32_MAX : offset + unsigned(third)});
            }
            if (in.remaining) return cudaErrorInvalidValue;
            ++batch.equations;
        }
        for (auto& [shape, batch] : batches) {
            const auto [rows, pitch, cubic] = shape;
            const unsigned inner = log2(pitch), outer = log2(rows), vars = inner + outer;
            auto& layout = batch.columns;
            auto& terms = batch.terms;
            const size_t columns = layout.size();
            Equation equation{};
            equation.claims = std::move(batch.claims);
            Ext *coefficients{}, *point{}, *anchor{}, *terminal{};
            ProductColumn* device_columns{};
            ProductTerm* device_terms{};
            status = plan->memory.upload(coefficients, batch.factors);
            if (status != cudaSuccess) return status;
            for (size_t t = 0; t < terms.size(); ++t) terms[t].coefficient = coefficients + t;
            if ((status = plan->memory.upload(device_terms, terms)) != cudaSuccess ||
                (status = plan->memory.upload(device_columns, layout)) != cudaSuccess ||
                (status = plan->memory.allocate(point, vars)) != cudaSuccess ||
                (status = plan->memory.allocate(anchor, outer)) != cudaSuccess ||
                (status = plan->memory.allocate(terminal, columns)) != cudaSuccess) return status;
            equation.mix_count = batch.equations > 1 ? batch.equations : 0;
            Ext* mixing{};
            if ((status = plan->memory.allocate(mixing, equation.mix_count)) != cudaSuccess) return status;
            equation.in = {device_columns, device_terms, unsigned(columns), unsigned(terms.size()), vars,
                           inner, anchor, plan->zero, transcript, mixing, cubic};
            equation.out = {nullptr, point, terminal, valid};
            for (auto& claim : equation.claims) {
                claim.form.dimensions = 1;
                claim.form.axis[0] = {point, nullptr, vars, 1, size_t{1} << vars, nullptr};
            }
            equation.bytes = 32 * inner + 48 * outer + 16 * (columns + (cubic ? vars : 0));
            plan->bytes += equation.bytes;
            plan->equations.push_back(std::move(equation));
        }
        if (input.peek() != std::istream::traits_type::eof()) return cudaErrorInvalidValue;
        *result = plan.release();
        return cudaSuccess;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

size_t arithmetic_proof_bytes(const ArithmeticPlan* plan) { return plan ? plan->bytes : 0; }

cudaError_t append_arithmetic(ArithmeticPlan* plan, uint8_t* proof, std::vector<LayerStep>& steps,
                              std::vector<ModelClaim>& claims) {
    if (!plan || !proof) return cudaErrorInvalidValue;
    try {
        for (const auto& equation : plan->equations) {
            auto out = equation.out;
            out.proof = proof;
            proof += equation.bytes;
            const auto in = equation.in;
            const unsigned weighted = in.variables - in.unweighted;
            steps.emplace_back(Draw{in.transcript, const_cast<Ext*>(in.anchor), weighted, out.valid});
            if (equation.mix_count) steps.emplace_back(Draw{in.transcript, const_cast<Ext*>(in.mixing), equation.mix_count, out.valid});
            steps.emplace_back(Reduction<ProductInput, ProductOutput>{in, out});
            for (const auto& claim : equation.claims)
                claims.push_back({claim.group, claim.form, out.terminal + claim.column});
        }
        return cudaSuccess;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

cudaError_t prepare_projections(ArithmeticPlan* plan, std::istream& input, ArithmeticSources src) {
    if (!plan || !src.native || !src.selector_keys || !plan->projections.empty()) return cudaErrorInvalidValue;
    try {
        char magic[8];
        uint64_t frames;
        Reader reader{input};
        if (!reader.bytes(magic, sizeof magic) || std::memcmp(magic, "QW16PJ01", 8) || !reader.word(frames) ||
            !frames || frames > 128) return cudaErrorInvalidValue;
        std::map<std::pair<bool, unsigned>, std::vector<Projection>> batches;
        for (size_t j = 0; j < frames; ++j) {
            uint64_t bytes, tokens, inner, output, shift, count;
            if (!reader.word(bytes) || bytes > SIZE_MAX) return cudaErrorInvalidValue;
            Reader frame{input, size_t(bytes)};
            if (!frame.word(tokens) || !frame.word(inner) || !frame.word(output) ||
                !frame.word(shift) || !frame.word(count) || !tokens || tokens > 65535 ||
                !inner || inner > 8192 || !output || output > 8192 || shift > 32 || !count || count > 16)
                return cudaErrorInvalidValue;
            Projection p{};
            p.job.tokens = unsigned(tokens);
            p.job.width = unsigned(output);
            p.job.inner = unsigned(inner);
            p.job.shift = unsigned(shift);
            const auto column = [&](size_t rows, size_t width, ProductColumn& out, Claim& claim) {
                bool committed = false;
                const auto status = prepare_column(plan->memory, frame, rows, width, src,
                    plan->device_digits, out, claim, committed);
                return status == cudaSuccess && !committed ? cudaErrorInvalidValue : status;
            };
            auto status = column(tokens, inner, p.job.activations, p.left);
            if (status == cudaSuccess) status = column(output, inner, p.job.weights, p.right);
            if (status != cudaSuccess) return status;
            for (size_t i = 0; i < count; ++i) {
                uint64_t coefficient;
                if (!frame.word(coefficient)) return cudaErrorInvalidValue;
                ProjectionProofResult r{};
                r.coefficient = int64_t(coefficient);
                Claim claim{};
                status = column(tokens, output, r.values, claim);
                if (status != cudaSuccess) return status;
                p.results.push_back(r);
                p.claims.push_back(claim);
            }
            if (frame.remaining) return cudaErrorInvalidValue;
            const size_t id = src.native->derived_group - p.claims.front().group;
            const bool deferred = id < src.native->derived_source.size() && src.native->derived_source[id];
            batches[{deferred, log2(inner * 2 - 1)}].push_back(std::move(p));
        }
        if (input.peek() != std::istream::traits_type::eof()) return cudaErrorInvalidValue;

        for (auto& [key, projections] : batches) {
            const auto [deferred, inner] = key;
            ProjectionGroup group{};
            std::vector<ProjectionProofJob> jobs;
            std::vector<ProjectionProofResult> results;
            unsigned max_tokens = 0, max_output = 0;
            for (auto& p : projections) {
                auto job = p.job;
                if (deferred) {
                    const unsigned vars = log2(2 * job.tokens - 1) + log2(2 * job.width - 1);
                    Ext *point{}, *value{};
                    auto status = plan->memory.allocate(point, vars);
                    if (status == cudaSuccess) status = plan->memory.allocate(value, 1);
                    if (status != cudaSuccess) return status;
                    group.given.push_back({p.claims.front().group, job.tokens, job.width,
                                           p.results.front().values.signed_word, point, value});
                    job.given_point = point;
                    p.results.front().given = value;
                    plan->projection_bytes += 32 * vars + 32;
                }
                job.first_result = unsigned(results.size());
                job.result_count = unsigned(p.results.size());
                for (auto r : p.results) {
                    r.job = unsigned(jobs.size());
                    results.push_back(r);
                }
                jobs.push_back(job);
                max_tokens = std::max(max_tokens, job.tokens);
                max_output = std::max(max_output, job.width);
            }
            ProjectionProofJob* device_jobs{};
            ProjectionProofResult* device_results{};
            auto* channel = plan->equations.front().in.transcript;
            auto* valid = plan->equations.front().out.valid;
            auto& out = group.out;
            out.valid = valid;
            auto status = plan->memory.upload(device_jobs, jobs);
            if (status != cudaSuccess || (status = plan->memory.upload(device_results, results)) != cudaSuccess ||
                (status = plan->memory.allocate(out.token_point, std::max(1u, log2(2 * max_tokens - 1)))) != cudaSuccess ||
                (status = plan->memory.allocate(out.output_point, std::max(1u, log2(2 * max_output - 1)))) != cudaSuccess ||
                (status = plan->memory.allocate(out.inner_point, std::max(1u, inner))) != cudaSuccess ||
                (status = plan->memory.allocate(out.result_values, results.size())) != cudaSuccess ||
                (status = plan->memory.allocate(out.terminal_values, 2 * jobs.size())) != cudaSuccess) return status;
            group.in = {device_jobs, device_results, unsigned(jobs.size()), unsigned(results.size()),
                        max_tokens, max_output, inner, channel, deferred};
            if (!projection_batch_workspace_bytes(group.in)) return cudaErrorInvalidValue;
            const auto claim = [&](Claim c, unsigned rows, unsigned cols, const Ext* r, const Ext* k, const Ext* value) {
                c.form.dimensions = 2;
                c.form.padded_inner = 0;
                c.form.axis[0] = {r, nullptr, log2(2 * rows - 1), cols, rows, nullptr};
                c.form.axis[1] = {k, nullptr, log2(2 * cols - 1), 1, cols, nullptr};
                group.claims.push_back({c.group, c.form, value});
            };
            for (size_t i = 0; i < projections.size(); ++i) {
                const auto& p = projections[i];
                const auto& j = jobs[i];
                for (size_t k = deferred ? 1 : 0; k < p.claims.size(); ++k)
                    claim(p.claims[k], j.tokens, j.width,
                          deferred ? j.given_point + log2(2 * j.width - 1) : out.token_point,
                          deferred ? j.given_point : out.output_point, out.result_values + j.first_result + k);
            }
            for (size_t i = 0; i < projections.size(); ++i) {
                const auto& p = projections[i];
                const auto& j = jobs[i];
                claim(p.left, j.tokens, j.inner, deferred ? j.given_point + log2(2 * j.width - 1) : out.token_point,
                      out.inner_point, out.terminal_values + 2 * i);
                const unsigned bits = log2(2 * j.inner - 1);
                claim(p.right, j.width, j.inner, deferred ? j.given_point : out.output_point,
                      out.inner_point, out.terminal_values + 2 * i + 1);
                // The contraction's inner domain is shared across the batch.
                for (size_t k = group.claims.size() - 2; k < group.claims.size(); ++k)
                    group.claims[k].form.axis[1].bits = std::max(inner, bits);
            }
            group.bytes = 16 * (results.size() + 2 * jobs.size()) + 32 * inner;
            plan->projection_bytes += group.bytes;
            plan->projections.push_back(std::move(group));
        }
        return cudaSuccess;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

size_t projection_proof_bytes(const ArithmeticPlan* plan) { return plan ? plan->projection_bytes : 0; }

cudaError_t append_projections(ArithmeticPlan* plan, uint8_t*& proof, std::vector<LayerStep>& steps,
                               std::vector<ModelClaim>& claims) {
    if (!plan || !proof) return cudaErrorInvalidValue;
    try {
        for (const auto& batch : plan->projections) {
            if (!batch.given.empty()) continue;
            auto out = batch.out;
            out.proof = proof;
            proof += batch.bytes;
            steps.emplace_back(Reduction<ProjectionBatch, ProjectionBatchOutput>{batch.in, out});
            claims.insert(claims.end(), batch.claims.begin(), batch.claims.end());
        }
        return cudaSuccess;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

cudaError_t append_output_digits(ArithmeticPlan* plan, const ArithmeticSources& src, uint8_t*& proof,
                                 std::vector<LayerStep>& steps, std::vector<ModelClaim>& claims) {
    if (!plan || !proof || !src.native || !src.selector_keys) return cudaErrorInvalidValue;
    try {
        const auto& n = *src.native;
        auto* channel = plan->equations.front().in.transcript;
        auto* valid = plan->equations.front().out.valid;
        size_t extent = 0;
        std::map<size_t, std::vector<ModelClaim>> batches;
        std::vector<ModelClaim> reduced;
        for (const auto c : claims) {
            const size_t id = n.derived_group - c.group;
            if (id >= n.derived.size()) reduced.push_back(c);
            else {
                extent = std::max(extent, n.derived_length[id]);
                batches[c.group].push_back(c);
            }
        }
        Ext* coefficients{};
        auto status = plan->memory.allocate(coefficients, extent);
        if (status != cudaSuccess) return status;
        for (auto& [group, batch] : batches) {
            const size_t id = n.derived_group - group;
            const auto& digits = n.derived[id];
            const size_t len = n.derived_length[id];
            const unsigned count = (digits.bits + 3) / 4;
            const unsigned size = unsigned(batch.size());
            std::vector<const Ext*> inputs;
            std::vector<ClaimForm> forms;
            Ext *mixing{}, *point{}, *expected{}, *values{};
            const Ext** device_inputs{};
            if ((status = plan->memory.allocate(mixing, size)) != cudaSuccess ||
                (status = plan->memory.allocate(point, log2(2 * size - 1))) != cudaSuccess ||
                (status = plan->memory.allocate(expected, 1)) != cudaSuccess ||
                (status = plan->memory.allocate(values, count)) != cudaSuccess) return status;
            for (unsigned i = 0; i < size; ++i) {
                auto form = batch[i].form;
                if (form.mixing || form.source_mixing || form.cells) return cudaErrorInvalidValue;
                inputs.push_back(batch[i].value);
                form.mixing = mixing + i;
                forms.push_back(form);
            }
            ClaimWeights weights{};
            if ((status = plan->memory.upload(device_inputs, inputs)) != cudaSuccess ||
                (status = prepare_claim_weights(plan->memory, forms, coefficients, len, valid, weights)) != cudaSuccess)
                return status;
            steps.emplace_back(ClaimBatch{device_inputs, point, mixing, expected, size, channel, valid});
            steps.emplace_back(Reduction<ProjectionDigitReduction, ProjectionDigitResult>{
                {weights, plan->device_digits + id, count, expected, channel}, {proof, values}});
            proof += 16 * count;

            const size_t offsets[4]{0, n.banks[0], n.banks[0] + n.banks[1], n.banks[0] + n.banks[1] + n.banks[2]};
            for (unsigned d = 0; d < count; ++d) {
                const unsigned bank = std::min(4u, digits.bits - 4 * d) - 1;
                const size_t start = uintptr_t(digits.column[d]) - uintptr_t(src.selector_keys) - offsets[bank];
                for (auto route : forms) {
                    route.start = start + route.start * digits.stride[d];
                    route.stride *= digits.stride[d];
                    route.source_mixing = route.mixing;
                    route.mixing = nullptr;
                    reduced.push_back({n.digit_group + bank, route, values + d});
                }
            }
        }
        claims = std::move(reduced);
        return cudaSuccess;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

cudaError_t append_dense_openings(ArithmeticPlan* plan, const NativeSources& src,
                                 const akita_cuda::OpeningRootGroup* dense, const unsigned* variables,
                                 uint8_t*& proof, std::vector<LayerStep>& steps,
                                 const std::vector<ModelClaim>& claims) {
    if (!plan || !proof || !dense || !variables || !src.input_fields || !src.weight_fields ||
        !src.output_fields || !src.state_count || !src.weight_count || claims.size() > 65535)
        return cudaErrorInvalidValue;
    try {
        auto* channel = plan->equations.front().in.transcript;
        auto* valid = plan->equations.front().out.valid;
        const size_t lengths[]{src.state_count, src.weight_count, src.state_count};
        const uint64_t* polynomials[]{src.input_fields, src.weight_fields, src.output_fields};
        const Ext** values{};
        std::vector<const Ext*> host;
        for (const auto& c : claims) {
            if (c.group >= 3) return cudaErrorInvalidValue;
            host.push_back(c.value);
        }
        Ext *mixing{}, *batch_point{}, *total{}, *coefficients{}, *terminal{};
        auto status = plan->memory.upload(values, host);
        if (status != cudaSuccess ||
            (status = plan->memory.allocate(mixing, claims.size())) != cudaSuccess ||
            (status = plan->memory.allocate(batch_point, log2(std::max<size_t>(1, 2 * claims.size() - !claims.empty())))) != cudaSuccess ||
            (status = plan->memory.allocate(total, 1)) != cudaSuccess ||
            (status = plan->memory.allocate(terminal, 2)) != cudaSuccess ||
            (status = plan->memory.allocate(coefficients, std::max(src.state_count, src.weight_count))) != cudaSuccess)
            return status;
        steps.emplace_back(ClaimBatch{values, batch_point, mixing, total, unsigned(claims.size()), channel, valid});
        for (unsigned g = 0; g < 3; ++g) {
            if (variables[g] > 30 || lengths[g] > (size_t{1} << variables[g]) || !dense[g].point || !dense[g].value)
                return cudaErrorInvalidValue;
            std::vector<unsigned> ids;
            std::vector<ClaimForm> forms;
            for (unsigned i = 0; i < claims.size(); ++i) {
                if (claims[i].group != g) continue;
                auto form = claims[i].form;
                if (form.mixing) return cudaErrorInvalidValue;
                form.mixing = mixing + i;
                ids.push_back(i);
                forms.push_back(form);
            }
            unsigned* device_ids{};
            ClaimWeights weights{};
            if ((status = plan->memory.upload(device_ids, ids)) != cudaSuccess ||
                (status = prepare_claim_weights(plan->memory, forms, coefficients, lengths[g], valid, weights)) != cudaSuccess)
                return status;
            steps.emplace_back(ClaimTotal{values, device_ids, mixing, total, unsigned(ids.size())});
            steps.emplace_back(Reduction<DenseOpening, DenseOpeningResult>{
                {weights, {polynomials[g], nullptr, lengths[g]}, variables[g], total, false, channel},
                {proof, const_cast<Ext*>(dense[g].point), terminal, nullptr, const_cast<Ext*>(dense[g].value)}});
            proof += 32 * variables[g] + 32;
        }
        return cudaSuccess;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

struct NonlinearPlan {
    struct Attention {
        AttentionClaim weighted;
        AttentionClaimOutput contraction;
        AttentionDivision division;
        RelationResult result;
        std::vector<ModelClaim> claims;
    };
    struct Exponent {
        ExponentRelation in;
        RelationResult out;
        std::vector<ModelClaim> claims;
    };
    std::vector<Attention> heads;
    std::vector<Exponent> exponent;
    std::vector<std::pair<size_t, size_t>> score_groups;
    ArithmeticPlan* owner;
    ArithmeticSources sources;
    AttentionShape shape;
    ForwardTrace trace;
    LookupInput end_lookup;
    const ProductDigits* exponent_digits;
    AttentionWindow* device_windows{};
    size_t shifted_bytes{}, exponent_lookup_bytes{}, digit_count{};
    SiluRelation silu;
    SiluResult silu_out;
    std::vector<ModelClaim> silu_claims;
    size_t silu_start, attention_bytes, silu_relation_bytes, silu_bytes;
};

namespace {

ClaimForm contiguous(size_t start, size_t count, const Ext* point, unsigned bits) {
    ClaimForm form{};
    form.constant = {1, 0};
    form.start = start;
    form.count = count;
    form.stride = 1;
    form.dimensions = 1;
    form.axis[0] = {point, nullptr, bits, 1, size_t{1} << bits, nullptr};
    return form;
}

ClaimForm rectangle(size_t start, unsigned rows, unsigned cols, const Ext* row, const Ext* col) {
    auto form = contiguous(start, size_t(rows) * cols, row, log2(2 * rows - 1));
    form.dimensions = 2;
    form.axis[0].divisor = cols;
    form.axis[1] = {col, nullptr, log2(2 * cols - 1), 1, size_t{1} << log2(2 * cols - 1), nullptr};
    return form;
}

bool derived_view(const ArithmeticSources& src, const ProductDigits* derived, size_t group,
                  size_t start, size_t count, ProductColumn& out) {
    size_t length = 0;
    if (!resolve(src, group, out, length, derived) || start > length || count > length - start) return false;
    out.start = start;
    out.live = count;
    return true;
}

} // namespace

namespace {

cudaError_t mix_forms(ArithmeticPlan* owner, size_t group, std::vector<ModelClaim>& claims,
                      std::vector<LayerStep>& steps, std::vector<ClaimForm>& forms, Ext*& expected) {
    auto* channel = owner->equations.front().in.transcript;
    auto* valid = owner->equations.front().out.valid;
    std::vector<const Ext*> values;
    std::vector<ModelClaim> kept;
    for (const auto& c : claims) {
        if (c.group == group) {
            if (c.form.mixing || !c.value) return cudaErrorInvalidValue;
            values.push_back(c.value);
            forms.push_back(c.form);
        } else kept.push_back(c);
    }
    claims = std::move(kept);
    if (forms.empty() || forms.size() > 65535) return cudaErrorInvalidValue;
    const Ext** device{};
    Ext *point{}, *mixing{};
    auto status = owner->memory.upload(device, values);
    if (status != cudaSuccess || (status = owner->memory.allocate(point, log2(2 * values.size() - 1))) != cudaSuccess ||
        (status = owner->memory.allocate(mixing, forms.size())) != cudaSuccess ||
        (status = owner->memory.allocate(expected, 1)) != cudaSuccess) return status;
    steps.emplace_back(ClaimBatch{device, point, mixing, expected, unsigned(forms.size()), channel, valid});
    for (size_t i = 0; i < forms.size(); ++i) forms[i].mixing = mixing + i;
    return cudaSuccess;
}

cudaError_t route(ArithmeticPlan* plan, const std::vector<ClaimForm>& forms, Ext* coefficients, size_t extent,
                  std::vector<LayerStep>* steps, ClaimWeights& out) {
    const auto status = prepare_claim_weights(plan->memory, forms, coefficients, extent,
                                              plan->equations.front().out.valid, out);
    if (status == cudaSuccess && steps) steps->emplace_back(out);
    return status;
}

cudaError_t route_shout_numbers(ArithmeticPlan* plan, const std::vector<ClaimForm>& forms,
                                 Ext* coefficients, size_t extent, ClaimWeights& out) {
    std::vector<ClaimForm> regular, scatter;
    const size_t tile_count = 1 + (extent - 1) / claim_weight_tile_rows;
    std::vector<std::vector<unsigned>> tiles(tile_count);
    for (const auto& form : forms) {
        const unsigned limbs = std::max(1u, form.radix_limbs);
        if (form.cells || form.sequence || form.causal_pairs || form.destination_width ||
            form.clipped || form.causal_pitch || form.stride < limbs) {
            auto clipped = form;
            clipped.clipped = true;
            clipped.clip_begin = 0;
            scatter.push_back(clipped);
            continue;
        }
        if (!form.count) continue;
        const size_t first = form.start + form.source_offset * form.stride;
        const size_t end = std::min(extent, first + (form.count - 1) * form.stride + limbs);
        if (first >= end) continue;
        if (form.dimensions > 3) return cudaErrorInvalidValue;
        const unsigned id = unsigned(regular.size());
        regular.push_back(form);
        for (size_t tile = first / claim_weight_tile_rows;
             tile <= (end - 1) / claim_weight_tile_rows; ++tile) {
            tiles[tile].push_back(id);
        }
    }
    if (regular.empty()) return route(plan, scatter, coefficients, extent, nullptr, out);
    std::vector<unsigned> offsets{0}, ids;
    for (const auto& tile : tiles) {
        if (tile.size() > UINT32_MAX - ids.size()) return cudaErrorInvalidValue;
        ids.insert(ids.end(), tile.begin(), tile.end());
        offsets.push_back(unsigned(ids.size()));
    }
    ClaimForm* device_forms{};
    unsigned *device_offsets{}, *device_ids{};
    auto status = route(plan, scatter, coefficients, extent, nullptr, out);
    if (status != cudaSuccess ||
        (status = plan->memory.upload(device_forms, regular)) != cudaSuccess ||
        (status = plan->memory.upload(device_offsets, offsets)) != cudaSuccess ||
        (status = plan->memory.upload(device_ids, ids)) != cudaSuccess) return status;
    out.tiles = {device_forms, device_offsets, device_ids};
    return cudaSuccess;
}

unsigned score_tiles(AttentionShape dims) {
    unsigned excluded = 0;
    for (unsigned head = 0; dims.windows && head < dims.heads; ++head) {
        const auto recent = dims.windows[head];
        if (recent && dims.tokens > recent + AttentionWindow::sinks)
            excluded = std::max(excluded, dims.tokens - recent - AttentionWindow::sinks);
    }
    return 2 * dims.tokens - 1 + (excluded ? 2 * excluded - 1 : 0);
}

unsigned score_variables(AttentionShape dims) {
    return log2(2 * score_tiles(dims) - 1) + log2(2 * dims.width - 1);
}

cudaError_t prepare_shifted(NonlinearPlan& plan, unsigned high_bits, const int32_t* table) {
    const auto dims = plan.shape;
    const unsigned t = dims.tokens, h = dims.heads, shift = dims.exponent_shift;
    const unsigned row = log2(2 * t - 1), vars = score_variables(dims);
    const size_t pairs = size_t(t) * (t + 1) / 2;
    auto& owner = *plan.owner;
    auto* channel = owner.equations.front().in.transcript;
    auto* valid = owner.equations.front().out.valid;
    const auto& n = *plan.sources.native;
    const size_t rows = n.score_rows;
    const auto* keys = plan.sources.selector_keys;
    const size_t offsets[]{0, n.banks[0], n.banks[0] + n.banks[1], n.banks[0] + n.banks[1] + n.banks[2]};
    const size_t maximum_id = n.derived_group + 1, score_id = n.derived_group + 3;
    const unsigned chunks = plan.end_lookup.chunks;
    ProductDigits address{};
    address.count = chunks;
    for (unsigned c = 0; c < chunks; ++c) address.digit[c] = plan.end_lookup.digit[c];
    ProductDigits exponent = address;
    exponent.entries = dims.exponent_entries;
    exponent.table = table;
    ProductDigits* getter{};
    auto status = owner.memory.upload(getter, std::vector<ProductDigits>{address, exponent});
    if (status != cudaSuccess) return status;
    plan.exponent_digits = getter + 1;

    struct Parts { ProductColumn column; ClaimForm form; unsigned bank; };
    std::vector<Parts> limbs;
    for (unsigned high = 0; high < 2; ++high) {
        const unsigned bits = high ? high_bits : shift;
        for (unsigned tail = 0; tail < 2; ++tail) {
            const unsigned count = tail ? unsigned(bits % 4 != 0) : bits / 4;
            const unsigned bank = tail ? (bits % 4 ? bits % 4 - 1 : 0) : 3;
            if (!count) continue;
            const unsigned first = tail ? bits / 4 : 0;
            std::vector<ProductDigits> per_head(h);
            std::vector<DigitPlane> planes(h);
            for (unsigned head = 0; head < h; ++head) {
                const auto& a = n.attention[size_t(head) * t];
                const auto& d = high ? a.gap_excess : a.gap_low;
                if (d.bits != bits) return cudaErrorInvalidValue;
                auto& p = per_head[head];
                p.count = count;
                for (unsigned limb = 0; limb < count; ++limb) {
                    p.digit[limb] = d.column[first + limb];
                    p.stride[limb] = d.stride[first + limb];
                }
                planes[head] = {uintptr_t(p.digit[0]) - uintptr_t(keys) - offsets[bank], p.stride[0]};
            }
            ProductDigits* packed{};
            DigitPlane* device_planes{};
            if ((status = owner.memory.upload(packed, per_head)) != cudaSuccess ||
                (status = owner.memory.upload(device_planes, planes)) != cudaSuccess) return status;
            Parts part{};
            part.column.packed = packed;
            part.column.causal_pairs = pairs;
            part.column.windows = plan.device_windows;
            part.column.window_heads = h;
            part.form.causal_pairs = pairs;
            part.form.radix_limbs = count;
            part.form.planes = device_planes;
            part.bank = bank;
            limbs.push_back(part);
        }
    }

    for (size_t start = 0; start < rows;) {
        const unsigned bits = log2(rows - start);
        const size_t size = size_t{1} << bits;
        const unsigned count = unsigned(4 + limbs.size());
        std::vector<ProductColumn> columns(count);
        columns[0].score = plan.trace.attention_maximum;
        columns[0].causal_pairs = pairs;
        columns[0].head_rows = t;
        columns[0].windows = plan.device_windows;
        columns[0].window_heads = h;
        columns[1].score = plan.trace.attention_scores;
        columns[2].packed = getter;
        for (size_t i = 0; i < limbs.size(); ++i) columns[i + 3] = limbs[i].column;
        for (unsigned i = 0; i + 1 < count; ++i) {
            columns[i].start = start;
            columns[i].live = size;
        }
        columns.back().live = size;
        columns.back().constant = {1, 0};
        ProductColumn* device{};
        Ext *point{}, *terminal{};
        if ((status = owner.memory.upload(device, columns)) != cudaSuccess ||
            (status = owner.memory.allocate(point, std::max(1u, bits))) != cudaSuccess ||
            (status = owner.memory.allocate(terminal, count)) != cudaSuccess) return status;
        auto& x = plan.exponent.emplace_back();
        x.in = {device, bits, shift, high_bits, dims.exponent_entries - 1, channel};
        x.out = {nullptr, point, terminal, valid};
        auto claim = contiguous(0, size, point, bits);
        claim.source_offset = start;
        claim.causal_pairs = pairs;
        claim.head_rows = t;
        claim.windows = plan.device_windows;
        claim.window_heads = h;
        x.claims.push_back({maximum_id, claim, terminal});
        x.claims.push_back({score_id, contiguous(start, size, point, bits), terminal + 1});
        x.claims.push_back({n.digit_group - 1, contiguous(start, size, point, bits), terminal + 2});
        for (size_t i = 0; i < limbs.size(); ++i) {
            const auto& part = limbs[i];
            auto route = contiguous(0, size, point, bits);
            route.source_offset = start;
            route.causal_pairs = pairs;
            route.windows = plan.device_windows;
            route.window_heads = h;
            route.planes = part.form.planes;
            route.radix_limbs = part.form.radix_limbs;
            x.claims.push_back({n.digit_group + part.bank, route, terminal + i + 3});
        }
        plan.shifted_bytes += 48 * bits + 16 * count;
        start += size;
    }

    const MaximumInput m{plan.trace.attention_scores, plan.trace.attention_winner, nullptr, nullptr, t, channel};
    plan.shifted_bytes += h * (16 + 32 * row + 32 + maximum_proof_bytes(m));
    plan.shifted_bytes += 64 * row + 32 * vars + 64 * h;
    plan.exponent_lookup_bytes = 32 * plan.end_lookup.row_variables + 32 + lookup_proof_bytes(plan.end_lookup);
    return cudaSuccess;
}

} // namespace

cudaError_t prepare_nonlinear(NonlinearPlan** result, ArithmeticPlan* owner, std::istream& input,
                              const ArithmeticSources& src, ForwardShape shape, ForwardInput model,
                              ForwardTrace trace) {
    if (!result) return cudaErrorInvalidValue;
    *result = nullptr;
    if (!owner || !src.native || !src.selector_keys || !model.exponent || !model.silu || !trace.value ||
        !trace.query || !trace.key || !trace.attention_scores || !trace.attention_maximum || !trace.attention_winner)
        return cudaErrorInvalidValue;
    const auto dims = shape.attention;
    if (!dims.tokens || !dims.heads || !dims.kv_heads || dims.heads % dims.kv_heads ||
        !dims.width || !dims.exponent_entries) return cudaErrorInvalidValue;
    try {
        auto plan = std::make_unique<NonlinearPlan>();
        auto* channel = owner->equations.front().in.transcript;
        auto* valid = owner->equations.front().out.valid;
        Reader in{input};
        char magic[8];
        uint64_t high_bits, heads;
        plan->owner = owner;
        plan->sources = src;
        plan->shape = dims;
        plan->trace = trace;
        if (!in.bytes(magic, sizeof magic) || std::memcmp(magic, "QW16NL03", 8) ||
            !in.word(high_bits) || high_bits > 62) return cudaErrorInvalidValue;
        for (unsigned h = 0; h < dims.heads; ++h) {
            uint64_t q, qo, k, ko;
            if (!in.word(q) || !in.word(qo) || !in.word(k) || !in.word(ko) ||
                qo != size_t(h) * dims.width || ko != size_t(h / (dims.heads / dims.kv_heads)) * dims.width)
                return cudaErrorInvalidValue;
            plan->score_groups.emplace_back(q, k);
        }
        if (!in.word(heads) || heads != dims.heads) return cudaErrorInvalidValue;
        const unsigned tokens = dims.tokens, width = dims.width;
        const unsigned row = log2(2 * tokens - 1), col = log2(2 * width - 1), vars = row + col;
        const unsigned chunks = src.native->exponent_chunks;
        const size_t cells = size_t(tokens) * width;
        const auto& n = *src.native;
        const size_t digit_count = n.banks[0] + n.banks[1] + n.banks[2] + n.banks[3];
        const size_t exp_value_group = n.derived_group + 2;
        if (!chunks || chunks > 5 || (dims.quotient_lookup && high_bits)) return cudaErrorInvalidValue;
        plan->digit_count = digit_count;
        plan->silu_start = digit_count + n.score_rows * chunks;
        auto& exp = plan->end_lookup;
        for (unsigned c = 0; c < chunks; ++c) exp.digit[c] = src.selector_keys + digit_count + c * n.score_rows;
        exp.table = model.exponent;
        exp.entries = dims.exponent_entries;
        exp.live = n.score_rows;
        exp.chunks = chunks;
        exp.quotient_lookup = dims.quotient_lookup;
        exp.row_variables = log2(2 * exp.live - 1);
        exp.transcript = channel;
        if (dims.windows) {
            const auto status = owner->memory.upload(plan->device_windows, n.windows);
            if (status != cudaSuccess) return status;
        }
        auto init = prepare_shifted(*plan, unsigned(high_bits), model.exponent);
        if (init != cudaSuccess) return init;
        for (size_t h = 0; h < heads; ++h) {
            const auto window = n.windows[h];
            const size_t pairs = window.pairs(tokens);
            uint64_t start, value_group, value_offset, denominator, output_offset, rounded[3];
            if (!in.word(start) || !in.word(value_group) || !in.word(value_offset) || !in.word(denominator) ||
                !in.word(output_offset) || !in.word(rounded[0]) || !in.word(rounded[1]) || !in.word(rounded[2]) ||
                start != window.offset || output_offset != h * cells ||
                value_offset != h / (dims.heads / dims.kv_heads) * width) return cudaErrorInvalidValue;
            auto& head = plan->heads.emplace_back();
            Ext *anchor{}, *point{}, *evaluation{}, *key{};
            auto status = owner->memory.allocate(anchor, std::max(1u, vars));
            if (status != cudaSuccess || (status = owner->memory.allocate(point, std::max(1u, vars))) != cudaSuccess ||
                (status = owner->memory.allocate(evaluation, 9)) != cudaSuccess ||
                (status = owner->memory.allocate(key, std::max(1u, row))) != cudaSuccess) return status;
            auto& w = head.weighted;
            if (chunks > (dims.quotient_lookup ? 5u : 4u)) return cudaErrorInvalidValue;
            for (unsigned i = 0; i < chunks; ++i)
                w.exponent_digit[i] = src.selector_keys + digit_count + i * n.score_rows + start;
            w.exponent = model.exponent;
            w.value = trace.value + value_offset;
            w.entries = dims.exponent_entries;
            w.chunks = chunks;
            w.tokens = tokens;
            w.width = width;
            w.value_stride = dims.kv_heads * width;
            w.anchor = anchor;
            w.transcript = channel;
            w.quotient_lookup = dims.quotient_lookup;
            w.window = window;
            head.contraction = {nullptr, key, evaluation, evaluation + 1, evaluation + 2, evaluation + 3, valid};
            std::vector<ProductColumn> witness(4);
            if (!derived_view(src, owner->device_digits, denominator, 0, tokens, witness[0])) return cudaErrorInvalidValue;
            for (unsigned i = 0; i < 3; ++i)
                if (!derived_view(src, owner->device_digits, rounded[i], output_offset, cells, witness[i + 1]))
                    return cudaErrorInvalidValue;
            ProductColumn* device{};
            if ((status = owner->memory.upload(device, witness)) != cudaSuccess) return status;
            head.division = {device, tokens, width, anchor, evaluation, channel};
            head.result = {nullptr, point, evaluation + 4, valid};

            auto exponent = contiguous(start, pairs, anchor + col, row);
            exponent.dimensions = 2;
            exponent.axis[0].triangular = 1;
            exponent.axis[1] = {key, nullptr, row, 1, size_t{1} << row, nullptr, 3};
            exponent.axis[0].window = window;
            exponent.axis[1].window = window;
            head.claims.push_back({exp_value_group, exponent, evaluation + 1});
            auto value = rectangle(value_offset, tokens, width, key, anchor);
            value.destination_width = width;
            value.destination_pitch = dims.kv_heads * width;
            head.claims.push_back({value_group, value, evaluation + 2});
            head.claims.push_back({denominator, contiguous(0, tokens, anchor + col, row), evaluation + 3});
            auto folded_denominator = rectangle(0, tokens, width, point + col, point);
            folded_denominator.destination_width = width;
            head.claims.push_back({denominator, folded_denominator, evaluation + 4});
            for (unsigned i = 0; i < 3; ++i)
                head.claims.push_back({rounded[i], rectangle(output_offset, tokens, width, point + col, point),
                                       evaluation + 5 + i});
            plan->attention_bytes += 64 + 32 * row + 48 * vars + 80;
        }

        uint64_t live, activation;
        const unsigned silu_chunks = shape.compact_nonlinear ? 3 : 4;
        if (!in.word(live) || live != size_t(tokens) * shape.intermediate || !in.word(activation) ||
            activation > 1 || plan->silu_start > n.rows || silu_chunks * live != n.rows - plan->silu_start)
            return cudaErrorInvalidValue;
        const unsigned bits = log2(2 * live - 1), count = 8 + unsigned(activation);
        std::vector<ProductColumn> witness(5 + activation);
        Ext *point{}, *terminal{}, *address{}, *lookup_point{}, *lanes{}, *values{};
        auto status = owner->memory.allocate(point, std::max(1u, bits));
        if (status != cudaSuccess || (status = owner->memory.allocate(terminal, count)) != cudaSuccess ||
            (status = owner->memory.allocate(address, 16)) != cudaSuccess ||
            (status = owner->memory.allocate(lookup_point, std::max(1u, bits))) != cudaSuccess ||
            (status = owner->memory.allocate(lanes, 64)) != cudaSuccess ||
            (status = owner->memory.allocate(values, 4)) != cudaSuccess) return status;
        for (unsigned i = 0; i < witness.size(); ++i) {
            uint64_t g, start;
            if (!in.word(g) || !in.word(start) || !derived_view(src, owner->device_digits, g, start, live, witness[i]))
                return cudaErrorInvalidValue;
            plan->silu_claims.push_back({g, contiguous(start, live, point, bits), terminal + (i < 5 ? i : 8)});
        }
        if (input.peek() != std::istream::traits_type::eof()) return cudaErrorInvalidValue;
        ProductColumn* device{};
        if ((status = owner->memory.upload(device, witness)) != cudaSuccess) return status;
        LookupInput lookup{};
        for (unsigned i = 0; i < silu_chunks; ++i) lookup.digit[i] = src.selector_keys + plan->silu_start + i * live;
        lookup.table = model.silu;
        lookup.live = live;
        lookup.entries = shape.compact_nonlinear ? 513 : 32769;
        lookup.chunks = silu_chunks;
        lookup.row_variables = bits;
        lookup.transcript = channel;
        plan->silu = {device, lookup, bool(activation), shape.mlp_q8 ? 16u : 0u};
        plan->silu_out = {{nullptr, point, terminal, valid}, {nullptr, address, lookup_point, lanes, values, valid}};
        plan->silu_relation_bytes = 64 * bits + 16 * count;
        plan->silu_bytes = plan->silu_relation_bytes + lookup_proof_bytes(lookup);
        *result = plan.release();
        return cudaSuccess;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

cudaError_t append_virtual_projections(ArithmeticPlan* plan, uint8_t*& proof,
                                       std::vector<LayerStep>& steps, std::vector<ModelClaim>& claims) {
    if (!plan || !proof) return cudaErrorInvalidValue;
    try {
        size_t capacity = 0;
        for (const auto& batch : plan->projections)
            for (const auto& job : batch.given)
                capacity = std::max(capacity, size_t{1} << log2(2 * job.width - 1) << log2(2 * job.rows - 1));
        if (!capacity) return cudaSuccess;
        Ext* coefficients{};
        auto status = plan->memory.allocate(coefficients, capacity);
        auto* valid = plan->equations.front().out.valid;
        for (const auto& batch : plan->projections) {
            if (batch.given.empty()) continue;
            for (const auto& job : batch.given) {
                std::vector<ClaimForm> forms;
                Ext *expected{}, *terminal{};
                status = mix_forms(plan, job.group, claims, steps, forms, expected);
                if (status != cudaSuccess || (status = plan->memory.allocate(terminal, 2)) != cudaSuccess)
                    return status;
                const unsigned col = log2(2 * job.width - 1), row = log2(2 * job.rows - 1);
                const unsigned pitch = 1u << col;
                ClaimWeights weights{};
                status = prepare_claim_weights(plan->memory, forms, coefficients, size_t{1} << (col + row), valid, weights);
                if (status != cudaSuccess) return status;
                weights.projection_width = job.width;
                weights.projection_pitch = pitch;
                ProductColumn source{};
                source.signed_word = job.source;
                source.live = size_t(job.rows) * pitch;
                source.width = job.width;
                source.pitch = pitch;
                source.row_stride = job.width;
                steps.emplace_back(Reduction<DenseOpening, DenseOpeningResult>{
                    {weights, source, col + row, expected, false, batch.in.transcript, true, false},
                    {proof, job.point, terminal, nullptr, job.evaluation}});
                proof += 32 * (col + row) + 32;
            }
            auto out = batch.out;
            out.proof = proof;
            steps.emplace_back(Reduction<ProjectionBatch, ProjectionBatchOutput>{batch.in, out});
            proof += batch.bytes;
            claims.insert(claims.end(), batch.claims.begin(), batch.claims.end());
        }
        return cudaSuccess;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

size_t attention_proof_bytes(const NonlinearPlan* plan) { return plan ? plan->attention_bytes : 0; }
size_t silu_proof_bytes(const NonlinearPlan* plan) { return plan ? plan->silu_bytes : 0; }

cudaError_t append_attention(NonlinearPlan* plan, uint8_t*& proof, std::vector<LayerStep>& steps,
                             std::vector<ModelClaim>& claims) {
    if (!plan || !proof) return cudaErrorInvalidValue;
    try {
        for (const auto& h : plan->heads) {
            const unsigned row = log2(2 * h.weighted.tokens - 1), col = log2(2 * h.weighted.width - 1);
            const unsigned vars = row + col;
            steps.emplace_back(Draw{h.weighted.transcript, const_cast<Ext*>(h.weighted.anchor), vars,
                                   h.contraction.valid});
            auto out = h.contraction;
            out.proof = proof;
            proof += 64 + 32 * row;
            steps.emplace_back(Reduction<AttentionClaim, AttentionClaimOutput>{h.weighted, out});
            auto divided = h.result;
            divided.proof = proof;
            proof += 48 * vars + 80;
            steps.emplace_back(Reduction<AttentionDivision, RelationResult>{h.division, divided});
            claims.insert(claims.end(), h.claims.begin(), h.claims.end());
        }
        return cudaSuccess;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

cudaError_t append_silu(NonlinearPlan* plan, uint8_t*& proof, std::vector<LayerStep>& steps,
                        std::vector<ModelClaim>& claims, std::vector<ShoutClaim>& lookups) {
    if (!plan || !proof) return cudaErrorInvalidValue;
    try {
        auto out = plan->silu_out;
        const auto in = plan->silu;
        out.relation.proof = proof;
        out.lookup.proof = proof + plan->silu_relation_bytes;
        proof += plan->silu_bytes;
        steps.emplace_back(Reduction<SiluRelation, SiluResult>{in, out});
        claims.insert(claims.end(), plan->silu_claims.begin(), plan->silu_claims.end());
        for (unsigned i = 0; i < in.lookup.chunks; ++i)
            lookups.push_back({plan->silu_start + i * in.lookup.live, in.lookup.live,
                               out.lookup.row_point, out.lookup.lanes + 16 * i, out.lookup.value + i});
        return cudaSuccess;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

size_t shifted_score_proof_bytes(const NonlinearPlan* plan) { return plan ? plan->shifted_bytes : 0; }
size_t exponent_lookup_proof_bytes(const NonlinearPlan* plan) { return plan ? plan->exponent_lookup_bytes : 0; }

cudaError_t append_shifted_scores(NonlinearPlan* plan, uint8_t*& proof, std::vector<LayerStep>& steps,
                                  std::vector<ModelClaim>& claims) {
    if (!plan || !proof) return cudaErrorInvalidValue;
    try {
        auto* owner = plan->owner;
        auto* channel = owner->equations.front().in.transcript;
        auto* valid = owner->equations.front().out.valid;
        const auto& n = *plan->sources.native;
        const unsigned tokens = plan->shape.tokens, heads = plan->shape.heads, width = plan->shape.width;
        const unsigned row = log2(2 * tokens - 1), score_bits = score_variables(plan->shape);
        const size_t pairs = size_t(tokens) * (tokens + 1) / 2, square = size_t{1} << (2 * row);
        for (const auto& x : plan->exponent) {
            auto out = x.out;
            out.proof = proof;
            proof += 48 * x.in.variables + 16 * (x.claims.size() + 1);
            steps.emplace_back(Reduction<ExponentRelation, RelationResult>{x.in, out});
            claims.insert(claims.end(), x.claims.begin(), x.claims.end());
        }

        std::vector<ClaimForm> forms;
        Ext *maximum_expected{}, *maximum_weights{}, *maximum_sums{};
        auto status = mix_forms(owner, n.derived_group + 1, claims, steps, forms, maximum_expected);
        if (status != cudaSuccess || (status = owner->memory.allocate(maximum_weights, size_t(heads) * tokens)) != cudaSuccess ||
            (status = owner->memory.allocate(maximum_sums, heads)) != cudaSuccess) return status;
        ClaimWeights weights{};
        status = route(owner, forms, maximum_weights, size_t(heads) * tokens, &steps, weights);
        if (status != cudaSuccess) return status;
        steps.emplace_back(MaximumSums{maximum_weights, plan->trace.attention_maximum, tokens, heads, maximum_sums});
        steps.emplace_back(CheckClaimTotal{maximum_sums, nullptr, maximum_expected, heads, valid});
        steps.emplace_back(Send{channel, maximum_sums, heads, proof});
        proof += 16 * heads;
        for (unsigned h = 0; h < heads; ++h) {
            const auto window = n.windows[h];
            Ext *point{}, *terminal{}, *key{}, *query{}, *winner_point{}, *winner_bits{}, *score{};
            auto& m = owner->memory;
            if ((status = m.allocate(point, std::max(1u, row))) != cudaSuccess ||
                (status = m.allocate(terminal, 2)) != cudaSuccess ||
                (status = m.allocate(key, std::max(1u, row))) != cudaSuccess ||
                (status = m.allocate(query, std::max(1u, row))) != cudaSuccess ||
                (status = m.allocate(winner_point, std::max(1u, row))) != cudaSuccess ||
                (status = m.allocate(winner_bits, std::max(1u, row))) != cudaSuccess ||
                (status = m.allocate(score, 1)) != cudaSuccess) return status;
            const size_t offset = size_t(h) * tokens;
            const ClaimWeights precomputed{nullptr, 0, maximum_weights + offset, tokens, 0, valid};
            ProductColumn source{nullptr, nullptr, tokens};
            source.score = plan->trace.attention_maximum + offset;
            steps.emplace_back(Reduction<DenseOpening, DenseOpeningResult>{
                {precomputed, source, row, maximum_sums + h, false, channel, true, true},
                {proof, point, terminal}});
            proof += 32 * row + 32;
            MaximumInput in{plan->trace.attention_scores + window.offset, plan->trace.attention_winner + offset,
                            point, terminal + 1, tokens, channel, window};
            steps.emplace_back(Reduction<MaximumInput, MaximumOutput>{
                in, {proof, key, query, winner_point, score, winner_bits, valid}});
            proof += maximum_proof_bytes(in);
            auto causal = contiguous(window.offset, window.pairs(tokens), query, row);
            causal.dimensions = 2;
            causal.axis[0].triangular = 1;
            causal.axis[1] = {key, nullptr, row, 1, size_t{1} << row, nullptr, 2};
            causal.axis[0].window = window;
            causal.axis[1].window = window;
            claims.push_back({n.derived_group + 3, causal, score});
            for (unsigned b = 0; b < row; ++b) {
                auto form = contiguous(0, tokens, winner_point, row);
                std::vector<uint32_t> indices(tokens, UINT32_MAX);
                for (unsigned t = 0; t < tokens; ++t) {
                    if (const auto* digit = n.attention[offset + t].winner[b]) {
                        const size_t i = uintptr_t(digit) - uintptr_t(plan->sources.selector_keys);
                        if (i >= UINT32_MAX) return cudaErrorInvalidValue;
                        indices[t] = uint32_t(i);
                    }
                }
                uint32_t* index{};
                if ((status = m.upload(index, indices)) != cudaSuccess) return status;
                form.cells = index;
                claims.push_back({n.digit_group, form, winner_bits + b});
            }
        }

        forms.clear();
        Ext *score_expected{}, *weight{};
        status = mix_forms(owner, n.derived_group + 3, claims, steps, forms, score_expected);
        if (status != cudaSuccess ||
            (status = owner->memory.allocate(weight, square * heads)) != cudaSuccess) return status;
        std::vector<ScoreHead> score_heads;
        std::vector<const Ext*> score_claims;
        std::vector<ProductColumn> score_columns;
        std::vector<ProductTerm> score_terms;
        Ext *point{}, *terminal{}, *score_point{}, *score_terminal{}, *cw{}, *score_mix{}, *batch_point{}, *batch_total{};
        auto& memory = owner->memory;
        if ((status = memory.allocate(point, std::max(1u, 2 * row))) != cudaSuccess ||
            (status = memory.allocate(terminal, 2 * heads)) != cudaSuccess ||
            (status = memory.allocate(score_point, std::max(1u, score_bits))) != cudaSuccess ||
            (status = memory.allocate(score_terminal, 2 * heads)) != cudaSuccess ||
            (status = memory.allocate(cw, width)) != cudaSuccess ||
            (status = memory.allocate(score_mix, heads)) != cudaSuccess ||
            (status = memory.allocate(batch_point, log2(2 * heads - 1))) != cudaSuccess ||
            (status = memory.allocate(batch_total, 1)) != cudaSuccess) return status;
        if ((status = route(owner, forms, weight, square * heads, nullptr, weights)) != cudaSuccess)
            return status;
        weights.score_head_pairs = pairs;
        weights.score_head_pitch = size_t{1} << row;
        weights.windows = plan->device_windows;
        weights.window_heads = heads;
        steps.emplace_back(weights);
        for (unsigned h = 0; h < heads; ++h) {
            const auto window = n.windows[h];
            auto* coefficients = weight + square * h;
            Ext *qw{}, *kw{};
            if ((status = memory.allocate(qw, tokens)) != cudaSuccess ||
                (status = memory.allocate(kw, tokens)) != cudaSuccess) return status;
            ProductColumn source{nullptr, nullptr, tokens * (size_t{1} << row)};
            source.score = plan->trace.attention_scores + window.offset;
            source.pitch = 1u << row;
            source.width = tokens;
            source.causal = true;
            source.window = window;
            score_columns.push_back({nullptr, coefficients, square});
            score_columns.push_back(source);
            score_terms.push_back({nullptr, 2 * h, 2 * h + 1});
            const unsigned kv = h / (heads / plan->shape.kv_heads);
            const unsigned qstride = heads * width, kstride = plan->shape.kv_heads * width;
            score_heads.push_back({plan->trace.query + h * width, plan->trace.key + kv * width,
                point + row, point, qw, kw, AttentionWindow::sinks, window.recent});
            score_claims.push_back(terminal + 2 * h + 1);
            auto q = rectangle(h * width, tokens, width, nullptr, nullptr);
            q.destination_width = width;
            q.destination_pitch = qstride;
            q.axis[0].weights = qw;
            q.axis[1].weights = cw;
            auto k = q;
            k.start = kv * width;
            k.destination_pitch = kstride;
            k.axis[0].weights = kw;
            claims.push_back({plan->score_groups[h].first, q, score_terminal + 2 * h});
            claims.push_back({plan->score_groups[h].second, k, score_terminal + 2 * h + 1});
        }
        ProductColumn* device_score_columns{};
        ProductTerm* device_score_terms{};
        if ((status = memory.upload(device_score_columns, score_columns)) != cudaSuccess ||
            (status = memory.upload(device_score_terms, score_terms)) != cudaSuccess) return status;
        steps.emplace_back(Reduction<ProductInput, ProductOutput>{
            {device_score_columns, device_score_terms, 2 * heads, heads, 2 * row, 2 * row,
             nullptr, score_expected, channel},
            {proof, point, terminal, valid}});
        proof += 64 * row + 32 * heads;
        ScoreHead* device_heads{};
        const Ext** device_score_claims{};
        if ((status = memory.upload(device_heads, score_heads)) != cudaSuccess ||
            (status = memory.upload(device_score_claims, score_claims)) != cudaSuccess) return status;
        steps.emplace_back(ClaimBatch{device_score_claims, batch_point, score_mix, batch_total, heads, channel, valid});
        steps.emplace_back(Reduction<ScoreBatch, ScoreBatchOutput>{
            {device_heads, heads, tokens, width, heads * width, plan->shape.kv_heads * width,
             batch_total, score_mix, channel, score_tiles(plan->shape)},
            {proof, score_point, score_terminal, cw, valid}});
        proof += 32 * score_bits + 32 * heads;
        return cudaSuccess;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

cudaError_t append_exponent_lookup(NonlinearPlan* plan, uint8_t*& proof, std::vector<LayerStep>& steps,
                                   std::vector<ModelClaim>& claims, std::vector<ShoutClaim>& lookups) {
    if (!plan || !proof) return cudaErrorInvalidValue;
    try {
        auto* owner = plan->owner;
        auto* valid = owner->equations.front().out.valid;
        auto in = plan->end_lookup;
        auto* channel = in.transcript;
        const unsigned bits = in.row_variables;
        std::vector<ClaimForm> forms;
        Ext *expected{}, *coefficients{}, *anchor{}, *terminal{}, *tag{}, *address{}, *point{}, *lanes{}, *values{};
        auto status = mix_forms(owner, plan->sources.native->derived_group + 2, claims, steps, forms, expected);
        if (status != cudaSuccess ||
            (status = owner->memory.allocate(coefficients, in.live)) != cudaSuccess ||
            (status = owner->memory.allocate(anchor, std::max(1u, bits))) != cudaSuccess ||
            (status = owner->memory.allocate(terminal, 2)) != cudaSuccess ||
            (status = owner->memory.allocate(tag, 1)) != cudaSuccess ||
            (status = owner->memory.allocate(address, 4 * in.chunks)) != cudaSuccess ||
            (status = owner->memory.allocate(point, std::max(1u, bits))) != cudaSuccess ||
            (status = owner->memory.allocate(lanes, 16 * in.chunks)) != cudaSuccess ||
            (status = owner->memory.allocate(values, in.chunks)) != cudaSuccess) return status;
        ClaimWeights weights{};
        status = route(owner, forms, coefficients, in.live, nullptr, weights);
        if (status != cudaSuccess) return status;
        ProductColumn source{nullptr, nullptr, in.live};
        source.packed = plan->exponent_digits;
        steps.emplace_back(Reduction<DenseOpening, DenseOpeningResult>{
            {weights, source, bits, expected, false, channel, true}, {proof, anchor, terminal}});
        proof += 32 * bits + 32;
        steps.emplace_back(Draw{channel, tag, 1, valid});
        in.anchor = anchor;
        in.claim = terminal + 1;
        in.range_tag = tag;
        steps.emplace_back(Reduction<LookupInput, LookupOutput>{
            in, {proof, address, point, lanes, values, valid}});
        proof += lookup_proof_bytes(in);
        for (unsigned i = 0; i < in.chunks; ++i)
            lookups.push_back({plan->digit_count + i * in.live, in.live, point, lanes + 16 * i, values + i});
        return cudaSuccess;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

void free_nonlinear(NonlinearPlan* plan) { delete plan; }

cudaError_t append_shout(ArithmeticPlan* plan, const ArithmeticSources& src,
                         const akita_cuda::OpeningRootGroup* shards, const unsigned* variables,
                         unsigned shard_count, size_t address_rows, unsigned address_chunks,
                         const std::vector<ShoutClaim>& lookups, uint8_t*& proof,
                         std::vector<LayerStep>& steps, std::vector<ModelClaim>& remaining,
                         uint64_t* timing) {
    if (!plan || !src.native || !src.selector_keys || !shards || !variables || !shard_count ||
        shard_count > 65535 || address_chunks > 5 || !proof) return cudaErrorInvalidValue;
    try {
        const auto& native = *src.native;
        size_t offsets[5]{};
        for (unsigned i = 0; i < 4; ++i) offsets[i + 1] = offsets[i] + native.banks[i];
        const size_t digit_rows = offsets[4];
        size_t next = digit_rows;
        for (const auto& lookup : lookups) {
            if (lookup.start != next || !lookup.rows || !lookup.row_point || !lookup.lanes ||
                !lookup.value || lookup.rows > native.rows - next) return cudaErrorInvalidValue;
            next += lookup.rows;
        }
        if (next != native.rows || address_rows * address_chunks > native.rows - digit_rows)
            return cudaErrorInvalidValue;
        size_t remaining_rows = native.rows;
        for (unsigned s = 0; s < shard_count; ++s) {
            if (variables[s] < 5 || variables[s] > 32 || !remaining_rows) return cudaErrorInvalidValue;
            const size_t live = std::min(size_t{1} << (variables[s] - 4), remaining_rows);
            remaining_rows -= live;
        }
        if (remaining_rows) return cudaErrorInvalidValue;
        auto* channel = plan->equations.front().in.transcript;
        auto* valid = plan->equations.front().out.valid;
        std::vector<ModelClaim> dense, digits, addresses;
        for (auto c : remaining) {
            if (c.group < 3) dense.push_back(c);
            else if (c.group == native.digit_group - 1) addresses.push_back(c);
            else if (c.group >= native.digit_group && c.group - native.digit_group < 4) digits.push_back(c);
            else return cudaErrorInvalidValue;
        }
        std::vector<const Ext*> host;
        std::vector<size_t> digit_ids;
        const Ext* current = nullptr;
        for (const auto c : digits) {
            // Forms for a batched output digit occur consecutively and share
            // its single authenticated evaluation.
            if (!c.form.source_mixing || c.value != current) host.push_back(c.value);
            current = c.form.source_mixing ? c.value : nullptr;
            digit_ids.push_back(host.size() - 1);
        }
        const size_t digit_claims = host.size();
        for (const auto c : lookups) host.push_back(c.value);
        for (const auto c : addresses) host.push_back(c.value);
        if (host.empty() || host.size() > 65535) return cudaErrorInvalidValue;
        const Ext** values{};
        Ext *mixing{}, *point{}, *expected{}, *numeric{}, *lookup_weights{}, *roots{}, *hamming{};
        auto status = plan->memory.upload(values, host);
        if (status != cudaSuccess ||
            (status = plan->memory.allocate(mixing, host.size())) != cudaSuccess ||
            (status = plan->memory.allocate(point, log2(2 * host.size() - 1))) != cudaSuccess ||
            (status = plan->memory.allocate(expected, 1)) != cudaSuccess ||
            (status = plan->memory.allocate(numeric, native.rows)) != cudaSuccess ||
            (status = plan->memory.allocate(lookup_weights, native.rows - digit_rows)) != cudaSuccess ||
            (status = plan->memory.allocate(roots, shard_count)) != cudaSuccess ||
            (status = plan->memory.allocate(hamming, shard_count)) != cudaSuccess) return status;
        steps.emplace_back(ClaimBatch{values, point, mixing, expected, unsigned(host.size()), channel, valid});

        const size_t bases_step = steps.size();
        std::vector<ClaimBasis> bases;
        const auto cache_axes = [&](ClaimForm& form) {
            for (unsigned j = 0; j < form.dimensions; ++j) {
                auto& axis = form.axis[j];
                if (!axis.point || axis.weights || axis.bits < 2 || axis.bits > 30) continue;
                const auto existing = std::find_if(bases.begin(), bases.end(), [&](const ClaimBasis& basis) {
                    return basis.point == axis.point && basis.bits == axis.bits;
                });
                if (existing != bases.end()) {
                    axis.cache = existing->cache;
                    continue;
                }
                const unsigned low = basis_low_bits(axis.bits), high = axis.bits - low;
                const size_t length = (size_t{1} << low) + (high ? size_t{1} << high : 0);
                Ext* table{};
                const auto status = plan->memory.allocate(table, length);
                if (status != cudaSuccess) return status;
                bases.push_back({axis.point, table, axis.bits});
                axis.cache = table;
            }
            return cudaSuccess;
        };

        std::vector<ClaimForm> number_forms;
        const auto number = [&](ClaimForm form, size_t move, size_t id, Ext scale) {
            if (form.mixing) return false;
            form.constant = form.constant * scale;
            form.start += move;
            form.mixing = mixing + id;
            number_forms.push_back(form);
            return true;
        };
        for (size_t i = 0; i < digits.size(); ++i)
            if (!number(digits[i].form, offsets[digits[i].group - native.digit_group], digit_ids[i], {1, 0}))
                return cudaErrorInvalidValue;
        for (size_t i = 0; i < addresses.size(); ++i)
            for (unsigned j = 0; j < address_chunks; ++j)
                if (!number(addresses[i].form, digit_rows + address_rows * j, i + digit_claims + lookups.size(),
                            {uint64_t{1} << (4 * j), 0})) return cudaErrorInvalidValue;
        if (!addresses.empty() && !address_chunks) return cudaErrorInvalidValue;

        for (auto& form : number_forms)
            if ((status = cache_axes(form)) != cudaSuccess) return status;

        if (timing) steps.emplace_back(Mark{timing + 3 * shard_count});
        ClaimWeights numeric_work{};
        if ((status = route_shout_numbers(plan, number_forms, numeric, native.rows, numeric_work)) != cudaSuccess)
            return status;
        if (numeric_work.tiles.offsets) {
            unsigned* touched{};
            const auto tile_count = 1 + (native.rows - 1) / claim_weight_tile_rows;
            if ((status = plan->memory.allocate(touched, tile_count)) != cudaSuccess) return status;
            status = prepare_claim_tiles(numeric_work, touched, cudaStreamPerThread);
            if (status == cudaSuccess) status = cudaStreamSynchronize(cudaStreamPerThread);
            if (status != cudaSuccess) return status;
            numeric_work.tiles.touched = touched;
        }
        steps.emplace_back(numeric_work);

        if (timing) steps.emplace_back(Mark{timing + 3 * shard_count + 1});
        std::vector<ClaimForm> lookup_forms;
        for (size_t k = 0; k < lookups.size(); ++k) {
            const auto lookup = lookups[k];
            auto form = contiguous(lookup.start - digit_rows, lookup.rows, lookup.row_point,
                                   log2(2 * lookup.rows - 1));
            form.mixing = mixing + digit_claims + k;
            if ((status = cache_axes(form)) != cudaSuccess) return status;
            lookup_forms.push_back(form);
        }
        if (!lookup_forms.empty()) {
            ClaimWeights lookup_work{};
            status = route(plan, lookup_forms, lookup_weights, native.rows - digit_rows, nullptr, lookup_work);
            if (status != cudaSuccess) return status;
            lookup_work.overwrite = true;
            steps.emplace_back(lookup_work);
        }
        if (timing) steps.emplace_back(Mark{timing + 3 * shard_count + 2});
        size_t begin = 0;
        for (unsigned s = 0; s < shard_count; ++s) {
            if (!shards[s].point || !shards[s].value) return cudaErrorInvalidValue;
            const size_t live = std::min(size_t{1} << (variables[s] - 4), native.rows - begin), end = begin + live;
            std::vector<SelectorInterval> intervals;
            for (unsigned k = 0; k < 4; ++k) {
                const size_t lo = std::max(begin, offsets[k]), hi = std::min(end, offsets[k + 1]);
                if (lo < hi) intervals.push_back({lo - begin, hi - begin, numeric + lo, nullptr, nullptr, nullptr, k + 1});
            }
            for (const auto lookup : lookups) {
                const size_t lo = std::max(begin, lookup.start), hi = std::min(end, lookup.start + lookup.rows);
                if (lo >= hi) continue;
                intervals.push_back({lo - begin, hi - begin, numeric + lo, nullptr,
                                     lookup_weights + (lo - digit_rows), lookup.lanes, 4});
            }
            SelectorInterval* gpu_intervals{};
            Ext *anchor{}, *coins{};
            if (intervals.empty()) return cudaErrorInvalidValue;
            if ((status = plan->memory.upload(gpu_intervals, intervals)) != cudaSuccess ||
                (status = plan->memory.allocate(anchor, variables[s])) != cudaSuccess ||
                (status = plan->memory.allocate(coins, 3)) != cudaSuccess) return status;
            steps.emplace_back(Draw{channel, anchor, variables[s], valid});
            for (unsigned i = 0; i < 3; ++i) steps.emplace_back(Draw{channel, coins + i, 1, valid});
            steps.emplace_back(Reduction<SelectorInput, SelectorOutput>{
                {src.selector_keys + begin, gpu_intervals, unsigned(intervals.size()), live, variables[s] - 4,
                 anchor, coins, coins + 1, coins + 2, channel, timing ? timing + 3 * s : nullptr,
                 numeric_work.tiles, numeric, begin},
                {proof, const_cast<Ext*>(shards[s].point), const_cast<Ext*>(shards[s].value), roots + s, hamming + s, valid}});
            proof += 48 * variables[s] + 32;
            begin = end;
        }
        if (!bases.empty()) {
            ClaimBasis* device{};
            if ((status = plan->memory.upload(device, bases)) != cudaSuccess) return status;
            std::vector<ClaimBlock> blocks;
            for (unsigned i = 0; i < bases.size(); ++i) {
                const unsigned low = basis_low_bits(bases[i].bits), high = bases[i].bits - low;
                append_claim_blocks(blocks, i, (size_t{1} << low) + (high ? size_t{1} << high : 0));
            }
            ClaimGrid grid;
            if ((status = upload_claim_grid(plan->memory, blocks, grid)) != cudaSuccess) return status;
            steps.emplace(steps.begin() + bases_step, ClaimBases{device, grid});
        }
        steps.emplace_back(CheckClaimTotal{roots, hamming, expected, shard_count, valid});
        remaining = std::move(dense);
        return cudaSuccess;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

void free_arithmetic(ArithmeticPlan* plan) { delete plan; }

} // namespace qwen_cuda
