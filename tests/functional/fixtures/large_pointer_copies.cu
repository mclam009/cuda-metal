// Pointers embedded in copies large enough to be split over the cores (more
// than one chunk of the runtime's copy) between pageable host memory and device
// memory survive as in small copies, in both directions, synchronous and
// stream-ordered, through the runtime and the driver API; plain data is copied
// unchanged. Entries alternate between a pointer into pinned memory, a pointer
// into device memory and plain data, so every chunk has all three.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <cuda_runtime.h>

constexpr int kValues = 1024;
constexpr int kN = 5 << 20;  // 40 MB of pointer-sized entries

__host__ __device__ inline unsigned long long plain(int i) {
    return 0x0123456789abcdefull ^ (static_cast<unsigned long long>(i) * 0x9e3779b97f4a7c15ull);
}

__global__ void write_table(const int* pinned_dev, const int* device_values, unsigned long long* table) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kN) return;
    if (i % 3 == 0)
        table[i] = reinterpret_cast<unsigned long long>(pinned_dev + i % kValues);
    else if (i % 3 == 1)
        table[i] = reinterpret_cast<unsigned long long>(device_values + i % kValues);
    else
        table[i] = plain(i);
}

// The host-to-device cases each upload a table of their own, numbered by PHASE (1, 2, 3; the table that the
// device-to-host cases leave on the device is phase 0). A pointer entry of phase P points at value
// (i + P) % kValues and a plain entry is plain(i) ^ P, so the tables of two phases differ in every entry, and
// every table is valid: a copy that is missing leaves the previous phase's table, which the kernel reads without
// a fault and reports as the wrong value.

// out[i]: the value that a pointer entry points at, or 1 if a plain entry is the one of PHASE.
__global__ void read_table(const unsigned long long* table, int* out, int phase) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kN) return;
    if (i % 3 == 2)
        out[i] = table[i] == (plain(i) ^ static_cast<unsigned long long>(phase)) ? 1 : 0;
    else
        out[i] = *reinterpret_cast<const int*>(table[i]);
}

__global__ void check_pointer(const unsigned long long* table, const int* expected, int* out) {
    *out = *table == reinterpret_cast<unsigned long long>(expected);
}

static int fail(const char* what) {
    std::printf("FAIL: %s\n", what);
    return 1;
}

static int expected(int i, int phase) {
    if (i % 3 == 2) return 1;
    const int slot = (i + phase) % kValues;
    return i % 3 == 0 ? 3 * slot : 1000 + slot;
}

int main() {
    if (cuInit(0) != CUDA_SUCCESS) return fail("cuInit");
    CUdevice device = 0;
    CUcontext context = nullptr;
    if (cuDeviceGet(&device, 0) != CUDA_SUCCESS ||
        cuDevicePrimaryCtxRetain(&context, device) != CUDA_SUCCESS ||
        cuCtxSetCurrent(context) != CUDA_SUCCESS)
        return fail("primary context");
    int* pinned = nullptr;
    if (cudaHostAlloc(reinterpret_cast<void**>(&pinned), kValues * sizeof(int), cudaHostAllocMapped) !=
        cudaSuccess)
        return fail("cudaHostAlloc");
    int* pinned_dev = nullptr;
    if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&pinned_dev), pinned, 0) != cudaSuccess)
        return fail("cudaHostGetDevicePointer");
    int host_values[kValues];
    for (int i = 0; i < kValues; ++i) {
        pinned[i] = 3 * i;
        host_values[i] = 1000 + i;
    }
    int* device_values = nullptr;
    unsigned long long* table = nullptr;
    int* out = nullptr;
    if (cudaMalloc(&device_values, sizeof host_values) != cudaSuccess ||
        cudaMalloc(&table, kN * sizeof(unsigned long long)) != cudaSuccess ||
        cudaMalloc(&out, kN * sizeof(int)) != cudaSuccess)
        return fail("cudaMalloc");
    if (cudaMemcpy(device_values, host_values, sizeof host_values, cudaMemcpyHostToDevice) != cudaSuccess)
        return fail("cudaMemcpy values");

    // Pageable host memory, as an OpenMP runtime copies from and to.
    auto* host_table = static_cast<unsigned long long*>(std::malloc(kN * sizeof(unsigned long long)));
    auto* host_out = static_cast<int*>(std::malloc(kN * sizeof(int)));
    if (host_table == nullptr || host_out == nullptr) return fail("malloc");
    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return fail("stream");
    const int blocks = (kN + 255) / 256;

    // 1. GPU-written pointers (phase 0), copied device-to-host: the host sees the pointers
    //    the application was given.
    const char* d2h[] = {"cudaMemcpyAsync D2H", "cuMemcpyDtoHAsync", "cudaMemcpy D2H"};
    for (int mode = 0; mode < 3; ++mode) {
        for (int i = 0; i < kN; ++i) host_table[i] = 0;
        write_table<<<blocks, 256, 0, stream>>>(pinned_dev, device_values, table);
        if (cudaGetLastError() != cudaSuccess) return fail("write_table launch");
        cudaError_t e = cudaSuccess;
        if (mode == 0) {
            e = cudaMemcpyAsync(host_table, table, kN * sizeof(unsigned long long), cudaMemcpyDeviceToHost,
                                stream);
        } else if (mode == 1) {
            e = cuMemcpyDtoHAsync(host_table, reinterpret_cast<CUdeviceptr>(table),
                                  kN * sizeof(unsigned long long),
                                  reinterpret_cast<CUstream>(stream)) == CUDA_SUCCESS
                    ? cudaSuccess
                    : cudaErrorUnknown;
        } else {
            if (cudaStreamSynchronize(stream) != cudaSuccess) return fail("write_table");
            e = cudaMemcpy(host_table, table, kN * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        }
        if (e != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) return fail(d2h[mode]);
        for (int i = 0; i < kN; ++i) {
            const unsigned long long want =
                i % 3 == 0   ? reinterpret_cast<unsigned long long>(pinned + i % kValues)
                : i % 3 == 1 ? reinterpret_cast<unsigned long long>(device_values + i % kValues)
                             : plain(i);
            if (host_table[i] != want) {
                std::printf("FAIL: %s: entry %d is %#llx, want %#llx\n", d2h[mode], i, host_table[i], want);
                return 1;
            }
        }
    }

    // 2. Host-written pointers, copied host-to-device and dereferenced by a
    //    kernel queued behind the copy. Each case uploads the table of its own phase over the
    //    one that the case before it left on the device.
    const char* h2d[] = {"cudaMemcpyAsync H2D", "cuMemcpyHtoDAsync", "cudaMemcpy H2D"};
    for (int mode = 0; mode < 3; ++mode) {
        const int phase = mode + 1;
        for (int i = 0; i < kN; ++i) {
            const int slot = (i + phase) % kValues;
            host_table[i] = i % 3 == 0   ? reinterpret_cast<unsigned long long>(pinned + slot)
                            : i % 3 == 1 ? reinterpret_cast<unsigned long long>(device_values + slot)
                                         : plain(i) ^ static_cast<unsigned long long>(phase);
        }
        if (cudaMemsetAsync(out, 0, kN * sizeof(int), stream) != cudaSuccess) return fail("cudaMemsetAsync");
        cudaError_t e = cudaSuccess;
        if (mode == 0) {
            e = cudaMemcpyAsync(table, host_table, kN * sizeof(unsigned long long), cudaMemcpyHostToDevice,
                                stream);
        } else if (mode == 1) {
            e = cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(table), host_table,
                                  kN * sizeof(unsigned long long),
                                  reinterpret_cast<CUstream>(stream)) == CUDA_SUCCESS
                    ? cudaSuccess
                    : cudaErrorUnknown;
        } else {
            if (cudaStreamSynchronize(stream) != cudaSuccess) return fail("cudaMemsetAsync");
            e = cudaMemcpy(table, host_table, kN * sizeof(unsigned long long), cudaMemcpyHostToDevice);
        }
        // The source may be reused as soon as an asynchronous copy from
        // pageable memory returns.
        for (int i = 0; i < kN; ++i) host_table[i] = 0;
        read_table<<<blocks, 256, 0, stream>>>(table, out, phase);
        if (cudaGetLastError() != cudaSuccess) return fail("read_table launch");
        if (e != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess ||
            cudaMemcpy(host_out, out, kN * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess)
            return fail(h2d[mode]);
        for (int i = 0; i < kN; ++i)
            if (host_out[i] != expected(i, phase)) {
                std::printf("FAIL: %s: entry %d gave %d, want %d\n", h2d[mode], i, host_out[i],
                            expected(i, phase));
                return 1;
            }
    }

    // Pinned H2D must relocate embedded public pointers on the stream, not just copy their bytes.
    int** pinned_table = nullptr;
    if (cudaHostAlloc(reinterpret_cast<void**>(&pinned_table), sizeof(*pinned_table), 0) != cudaSuccess)
        return fail("allocate pinned pointer");
    *pinned_table = pinned + 1;
    if (cudaMemcpyAsync(table, pinned_table, sizeof(*pinned_table), cudaMemcpyHostToDevice, stream) != cudaSuccess)
        return fail("upload pinned pointer");
    check_pointer<<<1, 1, 0, stream>>>(table, pinned_dev + 1, out);
    int matches = 0;
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess ||
        cudaMemcpy(&matches, out, sizeof(matches), cudaMemcpyDeviceToHost) != cudaSuccess || matches != 1)
        return fail("relocate pinned pointer");
    if (cudaFreeHost(pinned_table) != cudaSuccess) return fail("free pinned pointer");

    std::printf("PASS: embedded pointers survive large copies\n");
    return 0;
}
