// Copies of fewer bytes than a pointer (a scalar, a flag) cannot carry a device pointer, so they must copy exactly
// their bytes and must not pay for the pointer rewrite that larger copies need: the allocation ranges that the
// rewrite checks cost a walk of the whole allocation table, which a program with thousands of allocations would
// pay at every scalar copy. A copy of exactly a pointer, or of a pointer and one more byte, still translates the
// pointer in it, in both directions.
//
// 1. Sizes 0..9, host to device, device to host and device to device, synchronous and stream-ordered, at
//    unaligned offsets, between guard bytes: exactly SIZE bytes arrive and the guards do not change.
// 2. Sizes 8 and 9 carry a pointer into the interior of a device allocation: stored as a GPU address (unchanged
//    when CUMETAL_USE_METAL_DEVICE_ADDRESSES makes the public pointer the GPU address), restored on the way back.
// 3. The cost of a four-byte copy does not grow with the number of live allocations. A wall-clock check with a wide
//    margin (the walk costs about 170 times as much with 3000 allocations; the check allows 10 times, the best of
//    five runs each).

#include "cuda_runtime.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr std::size_t kBytes = 64;
constexpr unsigned char kGuard = 0xAA;

bool fail(const char* what, std::size_t size = 0, const char* detail = "") {
    std::printf("FAIL: %s (size %zu) %s\n", what, size, detail);
    return false;
}

bool ok(cudaError_t status, const char* what) {
    if (status == cudaSuccess) return true;
    std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(status));
    return false;
}

// The 64 bytes at DEVICE, read back whole (64 bytes carry no pointer in these tests' patterns).
bool read_device(const void* device, std::vector<unsigned char>* out) {
    out->assign(kBytes, 0);
    return ok(cudaMemcpy(out->data(), device, kBytes, cudaMemcpyDeviceToHost), "read back");
}

bool guards_intact(const std::vector<unsigned char>& bytes, std::size_t first, std::size_t size) {
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        if (i >= first && i < first + size) continue;
        if (bytes[i] != kGuard) return false;
    }
    return true;
}

bool test_sizes(cudaStream_t stream) {
    unsigned char* a = nullptr;
    unsigned char* b = nullptr;
    if (!ok(cudaMalloc(reinterpret_cast<void**>(&a), kBytes), "cudaMalloc a") ||
        !ok(cudaMalloc(reinterpret_cast<void**>(&b), kBytes), "cudaMalloc b")) {
        return false;
    }
    for (int async = 0; async < 2; ++async) {
        for (std::size_t size = 0; size <= 9; ++size) {
            unsigned char pattern[16];
            for (std::size_t i = 0; i < sizeof pattern; ++i) pattern[i] = static_cast<unsigned char>(0x11 + i);
            const auto copy = [&](void* dst, const void* src, cudaMemcpyKind kind) {
                return async ? cudaMemcpyAsync(dst, src, size, kind, stream) : cudaMemcpy(dst, src, size, kind);
            };
            const auto finish = [&]() { return !async || ok(cudaStreamSynchronize(stream), "stream sync"); };
            std::vector<unsigned char> seen;

            // host -> device, at an unaligned offset
            if (!ok(cudaMemset(a, kGuard, kBytes), "memset a")) return false;
            if (!ok(copy(a + 3, pattern, cudaMemcpyHostToDevice), "H2D") || !finish() || !read_device(a, &seen)) {
                return false;
            }
            if (std::memcmp(seen.data() + 3, pattern, size) != 0 || !guards_intact(seen, 3, size)) {
                return fail(async ? "H2D async" : "H2D", size);
            }

            // device -> host, between guards
            unsigned char host[kBytes];
            std::memset(host, kGuard, sizeof host);
            if (!ok(copy(host + 5, a + 3, cudaMemcpyDeviceToHost), "D2H") || !finish()) return false;
            if (std::memcmp(host + 5, pattern, size) != 0) return fail(async ? "D2H async" : "D2H", size);
            for (std::size_t i = 0; i < sizeof host; ++i) {
                if ((i < 5 || i >= 5 + size) && host[i] != kGuard) {
                    return fail(async ? "D2H async guard" : "D2H guard", size);
                }
            }

            // device -> device
            if (!ok(cudaMemset(b, kGuard, kBytes), "memset b")) return false;
            if (!ok(copy(b + 1, a + 3, cudaMemcpyDeviceToDevice), "D2D") || !finish() || !read_device(b, &seen)) {
                return false;
            }
            if (std::memcmp(seen.data() + 1, pattern, size) != 0 || !guards_intact(seen, 1, size)) {
                return fail(async ? "D2D async" : "D2D", size);
            }
        }
    }
    cudaFree(a);
    cudaFree(b);
    return true;
}

bool test_pointers(cudaStream_t stream) {
    unsigned char* target = nullptr;
    unsigned char* slot = nullptr;
    if (!ok(cudaMalloc(reinterpret_cast<void**>(&target), 256), "cudaMalloc target") ||
        !ok(cudaMalloc(reinterpret_cast<void**>(&slot), kBytes), "cudaMalloc slot")) {
        return false;
    }
    const char* device_addresses = std::getenv("CUMETAL_USE_METAL_DEVICE_ADDRESSES");
    const bool identity = device_addresses != nullptr && device_addresses[0] != '\0' && device_addresses[0] != '0';
    const std::uintptr_t pointer = reinterpret_cast<std::uintptr_t>(target + 16);  // interior pointer
    for (int async = 0; async < 2; ++async) {
        for (std::size_t size = 8; size <= 9; ++size) {
            const char* name = async ? "pointer copy async" : "pointer copy";
            unsigned char source[16] = {};
            std::memcpy(source, &pointer, sizeof pointer);
            source[8] = 0x5A;
            if (!ok(cudaMemset(slot, kGuard, kBytes), "memset slot")) return false;
            const cudaError_t up = async ? cudaMemcpyAsync(slot, source, size, cudaMemcpyHostToDevice, stream)
                                         : cudaMemcpy(slot, source, size, cudaMemcpyHostToDevice);
            if (!ok(up, "H2D pointer") || !ok(cudaStreamSynchronize(stream), "sync")) return false;

            // What the device holds: the pointer as a GPU address, then the ninth byte, then guards. The public
            // pointer of a device allocation is its CPU mapping (shared memory) unless the device-address mode
            // makes it the GPU address, which the CPU cannot read: there a copy back leaves the pointer alone.
            std::vector<unsigned char> raw(kBytes);
            if (identity) {
                if (!read_device(slot, &raw)) return false;
            } else {
                std::memcpy(raw.data(), slot, kBytes);
            }
            std::uintptr_t stored = 0;
            std::memcpy(&stored, raw.data(), sizeof stored);
            if (!identity && stored == pointer) return fail(name, size, "the pointer was not translated");
            if (identity && stored != pointer) return fail(name, size, "the pointer changed in device-address mode");
            if (raw[8] != (size == 9 ? 0x5A : kGuard) || !guards_intact(raw, 0, size)) {
                return fail(name, size, "the byte after the pointer, or a guard, is wrong");
            }

            // And back: the pointer the application was given, the ninth byte, and the guards of the host buffer.
            unsigned char host[16];
            std::memset(host, kGuard, sizeof host);
            const cudaError_t down = async ? cudaMemcpyAsync(host, slot, size, cudaMemcpyDeviceToHost, stream)
                                           : cudaMemcpy(host, slot, size, cudaMemcpyDeviceToHost);
            if (!ok(down, "D2H pointer") || !ok(cudaStreamSynchronize(stream), "sync")) return false;
            std::uintptr_t restored = 0;
            std::memcpy(&restored, host, sizeof restored);
            if (restored != pointer) return fail(name, size, "the pointer did not come back as it went");
            if (host[8] != (size == 9 ? 0x5A : kGuard)) return fail(name, size, "the ninth byte is wrong");
            for (std::size_t i = size; i < sizeof host; ++i) {
                if (host[i] != kGuard) return fail(name, size, "a host guard changed");
            }
        }
    }
    cudaFree(target);
    cudaFree(slot);
    return true;
}

double best_microseconds_per_copy(void* device, const void* host) {
    constexpr int kReps = 5;
    constexpr int kCopies = 1500;
    double best = std::numeric_limits<double>::max();
    for (int rep = 0; rep < kReps; ++rep) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < kCopies; ++i) {
            if (cudaMemcpy(device, host, 4, cudaMemcpyHostToDevice) != cudaSuccess) return -1.0;
        }
        const std::chrono::duration<double, std::micro> elapsed = std::chrono::steady_clock::now() - start;
        best = std::min(best, elapsed.count() / kCopies);
    }
    return best;
}

bool test_cost_does_not_grow() {
    void* scalar = nullptr;
    if (!ok(cudaMalloc(&scalar, 16), "cudaMalloc scalar")) return false;
    const int value = 7;
    const double few = best_microseconds_per_copy(scalar, &value);
    std::vector<void*> others;
    for (int i = 0; i < 3000; ++i) {
        void* other = nullptr;
        if (cudaMalloc(&other, 64) != cudaSuccess) break;
        others.push_back(other);
    }
    const double many = best_microseconds_per_copy(scalar, &value);
    for (void* other : others) cudaFree(other);
    cudaFree(scalar);
    std::printf("four-byte copy: %.2f us with few allocations, %.2f us with %zu more\n", few, many, others.size());
    if (few < 0 || many < 0 || others.size() < 3000) return fail("cost measurement");
    if (many > 10.0 * few && many > 3.0) {
        return fail("a four-byte copy costs more with many live allocations", 4);
    }
    return true;
}

}  // namespace

int main() {
    if (cudaInit(0) != cudaSuccess) {
        std::printf("FAIL: cudaInit failed\n");
        return 1;
    }
    cudaStream_t stream = nullptr;
    if (!ok(cudaStreamCreate(&stream), "cudaStreamCreate")) return 1;
    if (!test_sizes(stream) || !test_pointers(stream) || !test_cost_does_not_grow()) return 1;
    cudaStreamDestroy(stream);
    std::printf("PASS: small copies are exact, pointer-sized copies translate, and the cost does not grow\n");
    return 0;
}
