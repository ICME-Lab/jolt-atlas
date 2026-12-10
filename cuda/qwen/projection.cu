#include "projection.cuh"

#include <algorithm>

namespace qwen_cuda {
namespace {

constexpr unsigned lanes = 32, groups = 4, threads = groups * lanes, slice = 64;

__device__ uint64_t load(MatrixView source, unsigned row, unsigned c) {
    const size_t i = size_t(row) * source.row_stride + size_t(c) * source.column_stride;
    if (source.fields) return source.fields[i];
    if (source.digits) return source.digits[i];
    const int64_t v = source.integers[i];
    return v < 0 ? akita_cuda::modulus - uint64_t(-v) : uint64_t(v);
}

__global__ void sum_rows(MatrixView source, const Ext* weights, Ext* work) {
    const unsigned col = blockIdx.x * lanes + threadIdx.x % lanes;
    const unsigned group = threadIdx.x / lanes;
    const unsigned begin = blockIdx.y * slice, end = min(source.rows, begin + slice);
    __shared__ Ext parts[groups][lanes];
    akita_cuda::DotProduct re, im;
    if (col < source.columns)
        for (unsigned r = begin + group; r < end; r += groups) {
            const Ext w = weights[r];
            const auto value = load(source, r, col);
            re.accumulate(value, w.c0);
            im.accumulate(value, w.c1);
        }
    parts[group][threadIdx.x % lanes] = {re.value(), im.value()};
    __syncthreads();
    if (!group && col < source.columns) {
        Ext sum{};
        for (unsigned i = 0; i < groups; ++i) sum = sum + parts[i][threadIdx.x];
        work[size_t(blockIdx.y) * source.columns + col] = sum;
    }
}

__global__ void combine(const Ext* values, unsigned slices, unsigned cols, size_t size, Ext* out) {
    for (size_t i = size_t(blockIdx.x) * threads + threadIdx.x; i < size; i += size_t(gridDim.x) * threads) {
        Ext sum{};
        if (i < cols)
            for (unsigned j = 0; j < slices; ++j) sum = sum + values[size_t(j) * cols + i];
        out[i] = sum;
    }
}

__device__ Ext weight(const Ext* point, size_t i, unsigned bits) {
    Ext result = one;
    for (unsigned j = 0; j < bits; ++j, i >>= 1)
        result = result * ((i & 1) ? point[j] : one - point[j]);
    return result;
}

__global__ void weight_axes(const Ext* point, Ext* low, Ext* high, unsigned a, unsigned b) {
    const size_t i = size_t(blockIdx.x) * threads + threadIdx.x;
    if (i < (size_t{1} << a)) low[i] = weight(point, i, a);
    if (i < (size_t{1} << b)) high[i] = weight(a ? point + a : point, i, b);
}

__global__ void weight_prefix(const Ext* low, const Ext* high, unsigned split, size_t live, Ext* output) {
    const size_t mask = (size_t{1} << split) - 1;
    for (size_t i = size_t(blockIdx.x) * threads + threadIdx.x; i < live; i += size_t(gridDim.x) * threads)
        output[i] = low[i & mask] * high[i >> split];
}

} // namespace

size_t projection_scratch(MatrixView matrix) {
    return ((size_t(matrix.rows) + slice - 1) / slice) * matrix.columns;
}

size_t lagrange_scratch(unsigned variables) {
    return variables <= 32 ? (size_t{1} << ((variables + 1) / 2)) + (size_t{1} << (variables / 2)) : 0;
}

cudaError_t record_lagrange(const Ext* point, unsigned variables, size_t live, Ext* workspace,
                             Ext* output, cudaStream_t stream) {
    if (variables > 32 || (variables && !point) || !live || live > (size_t{1} << variables) ||
        !workspace || !output) return cudaErrorInvalidValue;
    const unsigned a = (variables + 1) / 2;
    const size_t low = size_t{1} << a;
    weight_axes<<<(low + threads - 1) / threads, threads, 0, stream>>>(point, workspace, workspace + low, a, variables / 2);
    const unsigned blocks = unsigned(std::min<size_t>((live + threads - 1) / threads, 4096));
    weight_prefix<<<blocks, threads, 0, stream>>>(workspace, workspace + low, a, live, output);
    return cudaPeekAtLastError();
}

cudaError_t record_project_axis(MatrixView matrix, const Ext* row_weights,
    Ext* partial, Ext* output, size_t output_columns, cudaStream_t stream) {
    if (!matrix.rows || matrix.rows > 65535 * slice || !matrix.columns ||
        unsigned(bool(matrix.integers)) + unsigned(bool(matrix.digits)) + unsigned(bool(matrix.fields)) != 1 ||
        !matrix.row_stride || !matrix.column_stride || !row_weights || !partial ||
        !output || output_columns < matrix.columns || output_columns > uint64_t{1} << 32)
        return cudaErrorInvalidValue;
    const unsigned slices = (matrix.rows + slice - 1) / slice;
    const unsigned blocks = unsigned(std::min<size_t>((output_columns + threads - 1) / threads, 4096));
    sum_rows<<<dim3(unsigned((size_t(matrix.columns) + lanes - 1) / lanes), slices), threads, 0, stream>>>(
        matrix, row_weights, partial);
    combine<<<blocks, threads, 0, stream>>>(partial, slices, matrix.columns, output_columns, output);
    return cudaPeekAtLastError();
}

} // namespace qwen_cuda
