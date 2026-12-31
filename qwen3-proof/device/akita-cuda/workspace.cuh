#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace akita_cuda {

// Graph buffers are released only after the graph's final launch completes.
// Retain a bounded set of exact-size allocations to reuse across shapes.
struct ScratchBuffer {
    void* pointer;
    size_t bytes;
    int device;
};

struct ScratchPool {
    std::mutex lock;
    std::unordered_map<void*, ScratchBuffer> live;
    std::vector<ScratchBuffer> free;
    size_t free_bytes = 0;
};

inline ScratchPool& scratch_pool() {
    // CUDA may already be shutting down when thread-local graph entries die.
    static auto* pool = new ScratchPool;
    return *pool;
}

inline thread_local size_t scratch_requested = 0;

inline cudaError_t consume_allocation_error() {
    const auto pending = cudaGetLastError();
    return pending == cudaErrorMemoryAllocation ? cudaSuccess : pending;
}

inline cudaError_t scratch_allocate(void** out, size_t bytes) {
    *out = nullptr;
    if (!bytes) return cudaSuccess;
    int device;
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    auto& pool = scratch_pool();
    std::lock_guard guard(pool.lock);
    const auto found = std::find_if(pool.free.begin(), pool.free.end(), [&](const ScratchBuffer& entry) {
        return entry.device == device && entry.bytes == bytes;
    });
    if (found != pool.free.end()) {
        *out = found->pointer;
        pool.free_bytes -= bytes;
        pool.free.erase(found);
    } else {
        status = cudaMalloc(out, bytes);
        if (status == cudaErrorMemoryAllocation) {
            status = consume_allocation_error();
            if (status != cudaSuccess) return status;
            for (auto it = pool.free.begin(); it != pool.free.end();) {
                if (it->device != device) { ++it; continue; }
                cudaFree(it->pointer);
                pool.free_bytes -= it->bytes;
                it = pool.free.erase(it);
            }
            status = cudaMalloc(out, bytes);
            if (status == cudaErrorMemoryAllocation) {
                const auto pending = consume_allocation_error();
                if (pending != cudaSuccess) return pending;
            }
        }
        if (status != cudaSuccess) return status;
    }
    try {
        pool.live.emplace(*out, ScratchBuffer{*out, bytes, device});
    } catch (...) {
        cudaFree(*out);
        *out = nullptr;
        return cudaErrorMemoryAllocation;
    }
    scratch_requested += bytes;
    return cudaSuccess;
}

inline void scratch_release(void* pointer) {
    if (!pointer) return;
    constexpr size_t limit = size_t{64} << 20;
    auto& pool = scratch_pool();
    std::lock_guard guard(pool.lock);
    const auto entry = pool.live.find(pointer);
    if (entry != pool.live.end()) {
        const ScratchBuffer allocation = entry->second;
        pool.live.erase(entry);
        if (allocation.bytes <= limit - pool.free_bytes) {
            try {
                pool.free.push_back(allocation);
                pool.free_bytes += allocation.bytes;
                return;
            } catch (...) {
                // Releasing the resource takes precedence over retaining it.
            }
        }
    }
    cudaFree(pointer);
}

}  // namespace akita_cuda
