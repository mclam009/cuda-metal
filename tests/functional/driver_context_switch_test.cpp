#include "cuda.h"

#include <atomic>
#include <cstdio>
#include <thread>

int main() {
    if (cuInit(0) != CUDA_SUCCESS) {
        std::fprintf(stderr, "FAIL: cuInit failed\n");
        return 1;
    }

    CUdevice device = 0;
    if (cuDeviceGet(&device, 0) != CUDA_SUCCESS) {
        std::fprintf(stderr, "FAIL: cuDeviceGet failed\n");
        return 1;
    }

    CUcontext ctx1 = nullptr;
    CUcontext ctx2 = nullptr;
    if (cuCtxCreate(&ctx1, 0, device) != CUDA_SUCCESS || ctx1 == nullptr) {
        std::fprintf(stderr, "FAIL: cuCtxCreate(ctx1) failed\n");
        return 1;
    }
    if (cuCtxCreate(&ctx2, 0, device) != CUDA_SUCCESS || ctx2 == nullptr) {
        std::fprintf(stderr, "FAIL: cuCtxCreate(ctx2) failed\n");
        return 1;
    }
    CUcontext ctx3 = nullptr;
    const unsigned int create_flags = CU_CTX_SCHED_BLOCKING_SYNC | CU_CTX_MAP_HOST;
    if (cuCtxCreate(&ctx3, create_flags, device) != CUDA_SUCCESS || ctx3 == nullptr) {
        std::fprintf(stderr, "FAIL: cuCtxCreate(ctx3, flags) failed\n");
        return 1;
    }

    std::atomic<bool> worker_ok{true};
    std::thread worker([&]() {
        CUcontext worker_current = reinterpret_cast<CUcontext>(0x1);
        worker_ok = cuCtxGetCurrent(&worker_current) == CUDA_SUCCESS &&
                    worker_current == nullptr;
        worker_ok = worker_ok && cuCtxPushCurrent(ctx2) == CUDA_SUCCESS;
        worker_ok = worker_ok && cuCtxGetCurrent(&worker_current) == CUDA_SUCCESS &&
                    worker_current == ctx2;
        CUcontext popped = nullptr;
        worker_ok = worker_ok && cuCtxPopCurrent(&popped) == CUDA_SUCCESS &&
                    popped == ctx2;
        worker_ok = worker_ok && cuCtxGetCurrent(&worker_current) == CUDA_SUCCESS &&
                    worker_current == nullptr;
    });
    worker.join();
    if (!worker_ok) {
        std::fprintf(stderr, "FAIL: worker thread context stack is not isolated\n");
        return 1;
    }

    CUcontext current = reinterpret_cast<CUcontext>(0x1);
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != ctx1) {
        std::fprintf(stderr, "FAIL: expected ctx1 as initial current context\n");
        return 1;
    }
    unsigned int current_flags = 0xdeadbeefu;
    if (cuCtxGetFlags(&current_flags) != CUDA_SUCCESS || current_flags != 0u) {
        std::fprintf(stderr, "FAIL: expected cuCtxGetFlags to report context creation flags\n");
        return 1;
    }
    const unsigned int updated_flags = CU_CTX_SCHED_YIELD | CU_CTX_MAP_HOST;
    if (cuCtxSetFlags(updated_flags) != CUDA_SUCCESS) {
        std::fprintf(stderr, "FAIL: cuCtxSetFlags(valid) failed\n");
        return 1;
    }
    if (cuCtxGetFlags(&current_flags) != CUDA_SUCCESS || current_flags != updated_flags) {
        std::fprintf(stderr, "FAIL: cuCtxGetFlags should return updated context flags\n");
        return 1;
    }
    if (cuCtxSetFlags(CU_CTX_SCHED_SPIN | CU_CTX_SCHED_YIELD) != CUDA_ERROR_INVALID_VALUE) {
        std::fprintf(stderr, "FAIL: cuCtxSetFlags should reject conflicting schedule flags\n");
        return 1;
    }
    if (cuCtxSetFlags(0x80u) != CUDA_ERROR_INVALID_VALUE) {
        std::fprintf(stderr, "FAIL: cuCtxSetFlags should reject unsupported flags\n");
        return 1;
    }
    CUdevice current_device = -1;
    if (cuCtxGetDevice(&current_device) != CUDA_SUCCESS || current_device != device) {
        std::fprintf(stderr, "FAIL: expected cuCtxGetDevice to report active device\n");
        return 1;
    }

    if (cuCtxSetCurrent(ctx2) != CUDA_SUCCESS) {
        std::fprintf(stderr, "FAIL: cuCtxSetCurrent(ctx2) failed\n");
        return 1;
    }
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != ctx2) {
        std::fprintf(stderr, "FAIL: expected ctx2 as current context\n");
        return 1;
    }
    if (cuCtxSetCurrent(ctx3) != CUDA_SUCCESS) {
        std::fprintf(stderr, "FAIL: cuCtxSetCurrent(ctx3) failed\n");
        return 1;
    }
    if (cuCtxGetFlags(&current_flags) != CUDA_SUCCESS || current_flags != create_flags) {
        std::fprintf(stderr, "FAIL: cuCtxGetFlags should reflect flags passed to cuCtxCreate\n");
        return 1;
    }
    if (cuCtxSetCurrent(ctx2) != CUDA_SUCCESS) {
        std::fprintf(stderr, "FAIL: cuCtxSetCurrent(ctx2) second switch failed\n");
        return 1;
    }

    if (cuCtxSetCurrent(nullptr) != CUDA_SUCCESS) {
        std::fprintf(stderr, "FAIL: cuCtxSetCurrent(nullptr) failed\n");
        return 1;
    }
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != nullptr) {
        std::fprintf(stderr, "FAIL: expected null current context\n");
        return 1;
    }
    if (cuCtxGetFlags(&current_flags) != CUDA_ERROR_INVALID_CONTEXT) {
        std::fprintf(stderr, "FAIL: expected CUDA_ERROR_INVALID_CONTEXT from cuCtxGetFlags without context\n");
        return 1;
    }
    if (cuCtxSetFlags(CU_CTX_SCHED_AUTO) != CUDA_ERROR_INVALID_CONTEXT) {
        std::fprintf(stderr, "FAIL: expected CUDA_ERROR_INVALID_CONTEXT from cuCtxSetFlags without context\n");
        return 1;
    }
    if (cuCtxGetDevice(&current_device) != CUDA_ERROR_INVALID_CONTEXT) {
        std::fprintf(stderr, "FAIL: expected CUDA_ERROR_INVALID_CONTEXT from cuCtxGetDevice without context\n");
        return 1;
    }
    if (cuCtxSynchronize() != CUDA_ERROR_INVALID_CONTEXT) {
        std::fprintf(stderr, "FAIL: expected CUDA_ERROR_INVALID_CONTEXT without current context\n");
        return 1;
    }

    if (cuCtxSetCurrent(ctx1) != CUDA_SUCCESS) {
        std::fprintf(stderr, "FAIL: cuCtxSetCurrent(ctx1) failed\n");
        return 1;
    }
    if (cuCtxSynchronize() != CUDA_SUCCESS) {
        std::fprintf(stderr, "FAIL: cuCtxSynchronize with ctx1 failed\n");
        return 1;
    }
    if (cuCtxGetDevice(&current_device) != CUDA_SUCCESS || current_device != device) {
        std::fprintf(stderr, "FAIL: cuCtxGetDevice should succeed after restoring current context\n");
        return 1;
    }
    if (cuCtxGetFlags(&current_flags) != CUDA_SUCCESS || current_flags != updated_flags) {
        std::fprintf(stderr, "FAIL: cuCtxGetFlags should succeed after restoring current context\n");
        return 1;
    }

    // The device has one primary context, counted: each retain returns it, a release that is not the last keeps it,
    // and the last one destroys it and nothing else, also when another context is current.
    CUcontext primary = nullptr;
    CUcontext retained_again = nullptr;
    if (cuDevicePrimaryCtxRetain(&primary, device) != CUDA_SUCCESS || primary == nullptr ||
        cuDevicePrimaryCtxRetain(&retained_again, device) != CUDA_SUCCESS || retained_again != primary ||
        primary == ctx1 || primary == ctx2 || primary == ctx3) {
        std::fprintf(stderr, "FAIL: cuDevicePrimaryCtxRetain should return the one primary context\n");
        return 1;
    }
    int active = -1;
    if (cuDevicePrimaryCtxGetState(device, nullptr, &active) != CUDA_SUCCESS || active != 1) {
        std::fprintf(stderr, "FAIL: a retained primary context should be active\n");
        return 1;
    }
    if (cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS || cuCtxSetCurrent(primary) != CUDA_SUCCESS ||
        cuCtxSetCurrent(ctx1) != CUDA_SUCCESS) {
        std::fprintf(stderr, "FAIL: a release that is not the last should keep the primary context\n");
        return 1;
    }
    if (cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS || cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
        current != ctx1 || cuCtxGetDevice(&current_device) != CUDA_SUCCESS) {
        std::fprintf(stderr, "FAIL: releasing the primary context should leave the current context alone\n");
        return 1;
    }
    if (cuCtxSetCurrent(primary) != CUDA_ERROR_INVALID_CONTEXT ||
        cuDevicePrimaryCtxGetState(device, nullptr, &active) != CUDA_SUCCESS || active != 0) {
        std::fprintf(stderr, "FAIL: the last release should destroy the primary context\n");
        return 1;
    }
    if (cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS || cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
        current != ctx1) {
        std::fprintf(stderr, "FAIL: a release without a retain should change nothing\n");
        return 1;
    }

    if (cuCtxDestroy(ctx2) != CUDA_SUCCESS) {
        std::fprintf(stderr, "FAIL: cuCtxDestroy(ctx2) failed\n");
        return 1;
    }
    if (cuCtxDestroy(ctx3) != CUDA_SUCCESS) {
        std::fprintf(stderr, "FAIL: cuCtxDestroy(ctx3) failed\n");
        return 1;
    }
    if (cuCtxDestroy(ctx1) != CUDA_SUCCESS) {
        std::fprintf(stderr, "FAIL: cuCtxDestroy(ctx1) failed\n");
        return 1;
    }

    std::printf("PASS: driver context current-context APIs behave correctly\n");
    return 0;
}
