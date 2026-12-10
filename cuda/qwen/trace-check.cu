#include "trace.cuh"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T>
std::vector<T> read(std::istream& in, size_t count) {
    std::vector<T> result(count);
    if (!in.read(reinterpret_cast<char*>(result.data()), count * sizeof(T)))
        throw std::runtime_error("truncated CUDA trace fixture");
    return result;
}

template<class T>
struct Device {
    T* ptr{};
    size_t count;
    explicit Device(size_t size) : count(size) { check(cudaMalloc(&ptr, size * sizeof(T))); }
    explicit Device(const std::vector<T>& values) : Device(values.size()) {
        check(cudaMemcpy(ptr, values.data(), count * sizeof(T), cudaMemcpyHostToDevice));
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { cudaFree(ptr); }
    std::vector<T> copy() const {
        std::vector<T> result(count);
        check(cudaMemcpy(result.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        return result;
    }
};

template<class T>
void compare(const char* name, const std::vector<T>& expected, const std::vector<T>& actual) {
    const auto diff = std::mismatch(expected.begin(), expected.end(), actual.begin());
    if (diff.first != expected.end())
        throw std::runtime_error(std::string(name) + " differs at " +
            std::to_string(diff.first - expected.begin()) + " expected " + std::to_string(*diff.first) +
            " actual " + std::to_string(*diff.second));
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 2 && (argc != 3 || std::string(argv[2]) != "--layout"))
        throw std::runtime_error("expected TRACE_FIXTURE [--layout]");
    std::ifstream in(argv[1], std::ios::binary);
    const auto tag = read<char>(in, 8);
    if (std::string(tag.begin(), tag.end()) != "QWCUTR01")
        throw std::runtime_error("invalid CUDA trace fixture");
    const auto x = read<uint64_t>(in, 21);
    const auto dim = [&](size_t i) {
        if (x[i] > UINT32_MAX) throw std::runtime_error("invalid fixture dimension");
        return unsigned(x[i]);
    };
    const qwen_cuda::TraceShape shape{dim(0), dim(1), dim(2), dim(3), dim(4), dim(5),
        dim(6), dim(7), dim(8), dim(9), dim(10), dim(11), dim(12), dim(13), x[14]};
    const bool check_silu = x[15] != 0;
    qwen_cuda::TraceSizes sizes{};
    check(qwen_cuda::trace_sizes(shape, check_silu, sizes));
    const std::vector<size_t> banks(sizes.range_digits.begin(), sizes.range_digits.end());
    compare("range banks", std::vector<size_t>(x.begin() + 17, x.end()), banks);
    if (sizes.selectors != x[16]) throw std::runtime_error("selector size differs");
    if (argc == 3) {
        std::cout << "layout matches CPU; selectors=" << sizes.selectors << '\n';
        return 0;
    }
    const size_t hidden = size_t(shape.tokens) * shape.hidden;
    const size_t rotary = size_t(shape.tokens) * shape.head_width / 2;
    const Device<int32_t> x0(read<int32_t>(in, hidden));
    const Device<int32_t> w(read<int32_t>(in, sizes.weights));
    const Device<int32_t> cos(read<int32_t>(in, rotary));
    const Device<int32_t> sin(read<int32_t>(in, rotary));
    const Device<int32_t> exp(read<int32_t>(in, shape.exponent_entries));
    const Device<int32_t> silu(read<int32_t>(in, 32769));
    const auto expected_hidden = read<int32_t>(in, hidden);
    const auto expected_keys = read<uint8_t>(in, sizes.selectors);
    if (in.peek() != EOF) throw std::runtime_error("trailing trace fixture bytes");
    const Device<int32_t> y(hidden);
    const Device<uint8_t> keys(sizes.selectors + 17);
    const Device<unsigned> ok(1);
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    qwen_cuda::TracePlan* plan{};
    const qwen_cuda::TraceInput input{x0.ptr,w.ptr,cos.ptr,sin.ptr,exp.ptr,silu.ptr,check_silu};
    const qwen_cuda::TraceOutput output{y.ptr,keys.ptr,keys.count,ok.ptr};
    check(qwen_cuda::prepare_trace(&plan, shape, input, output, stream));
    for (unsigned pass = 0; pass < 2; ++pass) {
        check(qwen_cuda::launch_trace(plan, stream));
        check(cudaStreamSynchronize(stream));
        if (ok.copy()[0] != 1) throw std::runtime_error("trace arithmetic exceeded its admitted bounds");
        compare("hidden state", expected_hidden, y.copy());
        auto actual_keys = keys.copy();
        if (!std::all_of(actual_keys.begin() + sizes.selectors, actual_keys.end(), [](uint8_t k){return k == 255;}))
            throw std::runtime_error("selector padding differs");
        actual_keys.resize(sizes.selectors);
        compare("selector keys", expected_keys, actual_keys);
    }
    qwen_cuda::free_trace(plan);
    check(cudaStreamDestroy(stream));
    std::cout << "trace and native selectors match CPU on two graph replays\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
