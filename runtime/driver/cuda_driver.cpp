// This file defines the driver entry points under their exported names
// (both cuGetProcAddress ABIs, CUDA 11's 5-argument cuGraphInstantiate), so
// it opts out of cuda.h's source-level versioned-name mappings.
#define CUMETAL_DRIVER_API_IMPLEMENTATION 1
#include "cuda.h"

#include "cumetal/air_emitter/emitter.h"
#include "cumetal/common/metal_support_path.h"
#include "cumetal/common/metallib.h"
#include "cumetal/ptx/lower_to_llvm.h"
#include "cumetal/ptx/lower_to_metal.h"
#include "cumetal/ptx/parser.h"
#include "metal_math_mode.h"
#include "cumetal_diag.h"
#include "cuda_runtime.h"
#include "fatbin_elf.h"
#include "fatbin_ptx.h"
#include "metal_backend.h"
#include "module_cache.h"

#include <dlfcn.h>
#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <map>
#include <mutex>
#include <new>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct CUctx_st {
    CUdevice device = 0;
    unsigned int flags = 0;
};

struct CUfunc_st;

// A promoted module global is a hidden Metal buffer the caller never passes.
// Under the driver API nothing registers it, so the module itself has to own
// the storage: allocate once, seed it with the compiler-recorded initializer,
// and bind the same allocation on every launch so GPU writes persist.
struct DriverGlobalSymbol {
    std::string name;
    std::uint32_t size = 0;
    std::uint32_t alignment = 1;
    std::vector<std::uint8_t> initializer;
};

struct SidecarKernel {
    std::string name;
    std::vector<cumetalKernelArgInfo_t> info;
    std::vector<DriverGlobalSymbol> globals;
};

// The ABI records of one metallib, shared by the lookups of its module.
using AbiRecords = std::shared_ptr<const std::vector<SidecarKernel>>;

// What a caller's sidecar file was when it was read: rewriting or replacing it changes at least one of these.
struct SidecarStamp {
    dev_t device = 0;
    ino_t inode = 0;
    off_t size = 0;
    std::int64_t modified_ns = 0;
    std::int64_t changed_ns = 0;
    bool operator==(const SidecarStamp&) const = default;
};

struct CachedSidecar {
    std::string metallib_path;
    SidecarStamp stamp;
    AbiRecords records;
};

struct CUmod_st {
    CUcontext owner = nullptr;
    std::string metallib_path;
    bool owns_metallib_path = false;
    // The ABI of each metallib of a packed image or of a JIT module, read before the module is published: the driver
    // owns those files, so they cannot change and no lookup reads them again. Unset for a caller's metallib, whose
    // sidecar is read where it is used and parsed again when it changes on disk (`read_sidecar`, guarded by the
    // driver mutex, keeps the last parse).
    std::optional<std::map<std::string, AbiRecords>> abi;
    CachedSidecar read_sidecar;
    // The legacy driver JIT lowers one PTX entry per metallib, so a module it
    // built holds one metallib per entry (owned like metallib_path). Empty for
    // every other module: all its kernels live in metallib_path.
    std::map<std::string, std::string> entry_metallibs;
    // Entry names of a module the driver JIT built from PTX; looking up any
    // other name is CUDA_ERROR_NOT_FOUND, as in CUDA. Unset for modules whose
    // kernel list the driver does not know (prebuilt metallibs).
    bool entry_names_known = false;
    std::vector<std::string> entry_names;
    std::vector<CUfunc_st*> functions;
    // One allocation per symbol per module: two kernels in the same module that
    // reference the same device global must see the same storage.
    std::map<std::string, std::pair<void*, std::uint32_t>> global_storage;
};

struct CUfunc_st {
    CUmod_st* module = nullptr;
    std::string kernel_name;
    // The metallib holding this kernel: the module's, or its own entry's.
    std::string metallib_path;
    std::uint32_t argument_count = 0;
    bool has_argument_count = false;
    std::vector<cumetalKernelArgInfo_t> argument_info;
    std::vector<DriverGlobalSymbol> global_symbols;
};

namespace {

extern "C" int cumetalRuntimeIsDevicePointer(const void* ptr);
extern "C" cudaError_t cumetalFuncAttributesFromKernelProperties(
    const cumetal::metal_backend::KernelProperties& kernel, cudaFuncAttributes* attr);
extern "C" cudaError_t cumetalSetMaxDynamicSharedBytes(
    const cumetal::metal_backend::KernelProperties& kernel, int value);
extern "C" int cumetalRuntimeGetAllocationInfo(const void* ptr, void** base_out, size_t* size_out);
extern "C" int cumetalRuntimeIsManaged(const void* ptr);
extern "C" void* cumetalRuntimeGetHostPointer(const void* ptr, size_t count);
extern "C" cudaError_t cumetalRuntimeMemsetElements(void* dev_ptr, size_t pitch, unsigned int value,
                                                    size_t element_size, size_t width,
                                                    size_t height, cudaStream_t stream,
                                                    int synchronous);

constexpr int kCudaCompatVersion = 12000;
constexpr std::uint32_t kFatbinWrapperMagic = 0x466243b1u;
constexpr std::size_t kMaxImageBytes = 64ull * 1024ull * 1024ull;
// Raw PTX text is a NUL-terminated string. It is only read once its first
// directive has been seen, so the bound exists to stop a missing terminator,
// not to cap real modules: generated PTX passes 64 MiB (COLMAP's PatchMatch
// module is 63 MB, and Warp loads PTX rather than cubin).
constexpr std::size_t kMaxPtxTextBytes = 1024ull * 1024ull * 1024ull;

struct FatbinWrapper {
    std::uint32_t magic = 0;
    std::uint32_t version = 0;
    const void* data = nullptr;
    const void* unknown = nullptr;
};

struct DriverState {
    struct VmmHandleRecord {
        std::size_t size = 0;
        CUmemAllocationProp prop{};
    };
    struct VmmReservationRecord {
        std::size_t size = 0;
        bool mapped = false;
        bool access_enabled = false;
        CUmemAllocationProp mapped_prop{};
    };

    std::mutex mutex;
    bool initialized = false;
    std::unordered_set<CUctx_st*> contexts;
    std::unordered_set<CUmod_st*> modules;
    std::unordered_set<CUfunc_st*> functions;
    std::unordered_map<CUmemGenericAllocationHandle, VmmHandleRecord> vmm_handles;
    std::unordered_map<CUdeviceptr, VmmReservationRecord> vmm_reservations;
    CUmemGenericAllocationHandle next_vmm_handle = 1;
    // The device's primary context, which the runtime API and cuDevicePrimaryCtxRetain share. It lives while it is
    // retained, and for good once cudaSetDevice activated it (CUDA's runtime holds a reference to it too).
    CUctx_st* runtime_primary_context = nullptr;
    unsigned int primary_retains = 0;
    bool runtime_holds_primary = false;
    unsigned int primary_ctx_flags = 0;
};

thread_local CUctx_st* g_current_context = nullptr;
thread_local std::vector<CUctx_st*> g_context_stack;

struct DriverStreamCallbackPayload {
    CUstream stream = nullptr;
    CUstreamCallback callback = nullptr;
    void* user_data = nullptr;
};

DriverState& driver_state() {
    // Immortal on purpose. This is process-lifetime state guarded by a mutex, and a
    // function-local static gets an atexit destructor: anything that touches it during
    // teardown -- another static's destructor, a detached worker, a Metal completion
    // handler -- then locks a destroyed mutex. That surfaced as an intermittent
    // "mutex lock failed: Invalid argument" abort *after* a test had already printed
    // PASS. Leaking one object at exit is the fix; the OS reclaims it.
    static DriverState* state = new DriverState();
    return *state;
}

CUresult map_cuda_error(cudaError_t error) {
    switch (error) {
        case cudaSuccess:
            return CUDA_SUCCESS;
        case cudaErrorInvalidValue:
        case cudaErrorInvalidDevicePointer:
            return CUDA_ERROR_INVALID_VALUE;
        case cudaErrorMemoryAllocation:
            return CUDA_ERROR_OUT_OF_MEMORY;
        case cudaErrorInitializationError:
            return CUDA_ERROR_NOT_INITIALIZED;
        case cudaErrorLaunchTimeout:
            return CUDA_ERROR_LAUNCH_TIMEOUT;
        case cudaErrorCooperativeLaunchTooLarge:
            return CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES;
        case cudaErrorNotReady:
            return CUDA_ERROR_NOT_READY;
        case cudaErrorIllegalAddress:
            return CUDA_ERROR_ILLEGAL_ADDRESS;
        case cudaErrorDevicesUnavailable:
            return CUDA_ERROR_DEVICES_UNAVAILABLE;
        // Neither has a CUresult spelling CuMetal declares; both mean the
        // request cannot be served by this driver.
        case cudaErrorCallRequiresNewerDriver:
        case cudaErrorOperatingSystem:
        case cudaErrorNotSupported:
            return CUDA_ERROR_NOT_SUPPORTED;
        case cudaErrorCudartUnloading:
            return CUDA_ERROR_DEINITIALIZED;
        case cudaErrorNoDevice:
            return CUDA_ERROR_NO_DEVICE;
        case cudaErrorInvalidDevice:
            return CUDA_ERROR_INVALID_DEVICE;
        case cudaErrorInvalidDeviceFunction:
            return CUDA_ERROR_NOT_FOUND;
        case cudaErrorInvalidConfiguration:
        case cudaErrorInvalidMemcpyDirection:
            return CUDA_ERROR_INVALID_VALUE;
        case cudaErrorInvalidResourceHandle:
            return CUDA_ERROR_INVALID_HANDLE;
        case cudaErrorLaunchOutOfResources:
            return CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES;
        case cudaErrorLaunchFailure:
            return CUDA_ERROR_LAUNCH_FAILED;
        case cudaErrorAssert:
            return CUDA_ERROR_ASSERT;
        case cudaErrorNotPermitted:
            return CUDA_ERROR_NOT_PERMITTED;
        case cudaErrorInsufficientDriver:
            return CUDA_ERROR_NOT_SUPPORTED;
        case cudaErrorPeerAccessAlreadyEnabled:
            return CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED;
        case cudaErrorPeerAccessNotEnabled:
            return CUDA_ERROR_PEER_ACCESS_NOT_ENABLED;
        case cudaErrorGraphExecUpdateFailure:
            return CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE;
        case cudaErrorUnknown:
        default:
            // The CUDA 12 enum has codes the driver never produces; report
            // them as unknown rather than guessing a CUresult.
            return CUDA_ERROR_UNKNOWN;
    }
}

bool has_current_context_locked(const DriverState& state) {
    return g_current_context != nullptr &&
           state.contexts.find(g_current_context) != state.contexts.end();
}

CUresult require_initialized_context() {
    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.initialized) {
        return CUDA_ERROR_NOT_INITIALIZED;
    }
    if (!has_current_context_locked(state)) {
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    return CUDA_SUCCESS;
}

bool is_valid_function_locked(const DriverState& state, CUfunction function) {
    return function != nullptr && state.functions.find(function) != state.functions.end();
}

CUresult query_function_properties(
    CUfunction function,
    cumetal::metal_backend::KernelProperties* properties) {
    if (properties == nullptr) return CUDA_ERROR_INVALID_VALUE;
    std::string metallib_path;
    std::string kernel_name;
    {
        DriverState& state = driver_state();
        std::lock_guard<std::mutex> lock(state.mutex);
        if (!state.initialized) return CUDA_ERROR_NOT_INITIALIZED;
        if (!has_current_context_locked(state)) return CUDA_ERROR_INVALID_CONTEXT;
        if (!is_valid_function_locked(state, function) || function->module == nullptr)
            return CUDA_ERROR_INVALID_VALUE;
        metallib_path = function->metallib_path;
        kernel_name = function->kernel_name;
    }
    std::string error;
    return map_cuda_error(cumetal::metal_backend::query_kernel_properties(
        metallib_path, kernel_name, properties, &error));
}

// Strict unsigned parse for ABI sidecar fields: the whole token must be digits,
// and the value must fit the field's documented bound.
bool parse_unsigned(const std::string& text, unsigned long long limit,
                    unsigned long long* out) {
    if (text.empty() || text.size() > 20 ||
        !std::all_of(text.begin(), text.end(),
                     [](unsigned char c) { return std::isdigit(c) != 0; })) {
        return false;
    }
    const unsigned long long value = std::strtoull(text.c_str(), nullptr, 10);
    if (value > limit) return false;
    *out = value;
    return true;
}

// The most that the driver reads from, or writes to, one ABI sidecar. Every kernel's block repeats the initializer of
// each global it binds (a global of the largest size is 131,072 hex digits), so what bounds a sidecar is its size and
// not the number of its records; the writer refuses to publish what the reader would refuse.
constexpr std::uintmax_t kMaxSidecarBytes = std::uintmax_t{64} << 20;
// A kernel binds at most 31 Metal buffers, its arguments and its hidden global buffers together.
constexpr std::size_t kMaxKernelBindings = 31;

enum class SidecarStatus {
    kAbsent,   // there is no sidecar: a prebuilt metallib that never had one
    kValid,    // every block was read
    kInvalid,  // unreadable, over budget or malformed; nothing of it is returned
};

// The whitespace-separated tokens of a sidecar, one at a time.
class SidecarTokens {
public:
    explicit SidecarTokens(std::istream& in) : in_(in) {}
    // The next token, not consumed; false at the end of the file.
    bool peek(std::string* out) {
        if (!has_ && !(in_ >> token_)) return false;
        has_ = true;
        *out = token_;
        return true;
    }
    bool next(std::string* out) {
        if (!peek(out)) return false;
        has_ = false;
        return true;
    }

private:
    std::istream& in_;
    std::string token_;
    bool has_ = false;
};

// A V2 sidecar carries one block per kernel in the metallib -- NVIDIA Warp
// emits a forward and a backward kernel per @wp.kernel, so a generated module
// routinely holds a dozen. A V1 file holds exactly one block and parses the
// same way. A record is read by its arity, and `kernel` starts a block only
// where a record can start. The whole file is validated before anything is
// returned: a malformed block anywhere makes it kInvalid with no kernels, with
// the reason in WHY, and never a partial success. A file that does not exist is
// kAbsent, which is legitimate for a prebuilt metallib.
SidecarStatus parse_abi_records(std::istream& abi, std::vector<SidecarKernel>* kernels, std::string* why) {
    kernels->clear();
    const auto invalid = [&](const std::string& reason) {
        if (why != nullptr) *why = reason;
        return SidecarStatus::kInvalid;
    };
    std::string header;
    if (!abi || !std::getline(abi, header)) return invalid("cannot be read");
    if (header != "CUMETAL_ABI_V1" && header != "CUMETAL_ABI_V2") return invalid("has an unknown header");

    const auto nibble = [](char value) -> int {
        if (value >= '0' && value <= '9') return value - '0';
        if (value >= 'a' && value <= 'f') return value - 'a' + 10;
        if (value >= 'A' && value <= 'F') return value - 'A' + 10;
        return -1;
    };
    SidecarTokens tokens(abi);
    std::vector<SidecarKernel> parsed;
    std::string token;
    while (tokens.next(&token)) {
        if (token != "kernel") return invalid("expected 'kernel', found '" + token + "'");
        SidecarKernel kernel;
        if (!tokens.next(&kernel.name)) return invalid("ends after 'kernel'");
        const auto bad = [&](const std::string& what) {
            return invalid("kernel '" + kernel.name + "': " + what);
        };

        std::string keyword;
        while (tokens.peek(&keyword) && keyword != "kernel") {
            tokens.next(&keyword);
            if (keyword == "shared") {
                std::string value;
                unsigned long long shared_bytes = 0;
                if (!tokens.next(&value) || !parse_unsigned(value, 16ull * 1024ull * 1024ull, &shared_bytes)) {
                    return bad("invalid 'shared' record");
                }
                continue;
            }
            if (keyword == "global") {
                // global <name> <size> <alignment> <hex-initializer|->
                std::string name, size_text, alignment_text, encoded;
                unsigned long long size = 0;
                unsigned long long alignment = 0;
                if (!tokens.next(&name) || !tokens.next(&size_text) || !tokens.next(&alignment_text) ||
                    !tokens.next(&encoded)) {
                    return bad("truncated 'global' record");
                }
                if (!parse_unsigned(size_text, 64ull * 1024ull, &size) || size == 0 ||
                    !parse_unsigned(alignment_text, 256, &alignment) || alignment == 0) {
                    return bad("global '" + name + "' has a size outside 1..65536 or an alignment outside 1..256");
                }
                if (kernel.info.size() + kernel.globals.size() >= kMaxKernelBindings) {
                    return bad("binds more than 31 buffers");
                }
                DriverGlobalSymbol symbol{
                    .name = std::move(name),
                    .size = static_cast<std::uint32_t>(size),
                    .alignment = static_cast<std::uint32_t>(alignment),
                };
                if (encoded != "-") {
                    if (encoded.size() != size * 2) {
                        return bad("global '" + symbol.name + "' has an initializer that does not fill its " +
                                   size_text + " bytes");
                    }
                    symbol.initializer.reserve(size);
                    for (std::size_t byte = 0; byte < encoded.size(); byte += 2) {
                        const int high = nibble(encoded[byte]);
                        const int low = nibble(encoded[byte + 1]);
                        if (high < 0 || low < 0) {
                            return bad("global '" + symbol.name + "' has a non-hexadecimal initializer");
                        }
                        symbol.initializer.push_back(static_cast<std::uint8_t>((high << 4) | low));
                    }
                }
                kernel.globals.push_back(std::move(symbol));
                continue;
            }
            std::string kind, size_text;
            unsigned long long size = 0;
            if (keyword != "arg" || !tokens.next(&kind) || !tokens.next(&size_text) ||
                (kind != "buffer" && kind != "bytes") || !parse_unsigned(size_text, 4096, &size) || size == 0) {
                return bad("invalid record '" + keyword + "'");
            }
            if (kernel.info.size() + kernel.globals.size() >= kMaxKernelBindings) {
                return bad("binds more than 31 buffers");
            }
            kernel.info.push_back(cumetalKernelArgInfo_t{
                .kind = kind == "buffer" ? CUMETAL_ARG_BUFFER : CUMETAL_ARG_BYTES,
                .size_bytes = static_cast<std::uint32_t>(size),
            });
        }
        parsed.push_back(std::move(kernel));
    }
    *kernels = std::move(parsed);
    return SidecarStatus::kValid;
}

SidecarStatus parse_abi_sidecar(const std::string& metallib_path, std::vector<SidecarKernel>* kernels,
                                std::string* why = nullptr) {
    kernels->clear();
    const std::filesystem::path path = metallib_path + ".cumetal-abi";
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec == std::errc::no_such_file_or_directory) return SidecarStatus::kAbsent;
    if (ec || size > kMaxSidecarBytes) {
        if (why) *why = ec ? ec.message() : "sidecar exceeds " + std::to_string(kMaxSidecarBytes) + " bytes";
        return SidecarStatus::kInvalid;
    }
    std::ifstream abi(path, std::ios::binary);
    return parse_abi_records(abi, kernels, why);
}

// The ABI records of METALLIB_PATH, a metallib of MODULE: those read before the module was published, or for a
// caller's metallib its sidecar as it is now, parsed again only when the file changed, so that a lookup costs a stat
// and not a parse of every initializer. kAbsent when a caller's metallib has no sidecar; kInvalid, with WHY, when the
// sidecar cannot be read.
SidecarStatus module_abi(CUmod_st* module, const std::string& metallib_path, AbiRecords* records, std::string* why) {
    if (module->abi) {
        const auto found = module->abi->find(metallib_path);
        if (found == module->abi->end()) return SidecarStatus::kAbsent;
        *records = found->second;
        return SidecarStatus::kValid;
    }
    struct stat info {};
    const bool stamped = ::stat((metallib_path + ".cumetal-abi").c_str(), &info) == 0;
    const SidecarStamp stamp{info.st_dev, info.st_ino, info.st_size,
                             info.st_mtimespec.tv_sec * 1'000'000'000LL + info.st_mtimespec.tv_nsec,
                             info.st_ctimespec.tv_sec * 1'000'000'000LL + info.st_ctimespec.tv_nsec};
    DriverState& state = driver_state();
    if (stamped) {
        std::lock_guard<std::mutex> lock(state.mutex);
        const CachedSidecar& cached = module->read_sidecar;
        if (cached.records != nullptr && cached.metallib_path == metallib_path && cached.stamp == stamp) {
            *records = cached.records;
            return SidecarStatus::kValid;
        }
    }
    // A file that changes between the stat and the parse leaves a stamp that no longer matches it: the next lookup
    // parses it again.
    std::vector<SidecarKernel> kernels;
    const SidecarStatus status = parse_abi_sidecar(metallib_path, &kernels, why);
    if (status != SidecarStatus::kValid) return status;
    AbiRecords parsed = std::make_shared<const std::vector<SidecarKernel>>(std::move(kernels));
    if (stamped) {
        std::lock_guard<std::mutex> lock(state.mutex);
        module->read_sidecar = {metallib_path, stamp, parsed};
    }
    *records = std::move(parsed);
    return SidecarStatus::kValid;
}

// The sidecars that the PTX JIT wrote beside the metallibs of a module, read before the module is published: the
// module owns them, so they cannot change, and its lookups do not depend on them staying in $TMPDIR.
CUresult read_jit_abi(const std::string& metallib_path, const std::map<std::string, std::string>& entry_metallibs,
                      std::map<std::string, AbiRecords>* abi) {
    std::vector<std::string> owners = {metallib_path};
    for (const auto& [entry, path] : entry_metallibs) {
        (void)entry;
        if (path != metallib_path) owners.push_back(path);
    }
    for (const std::string& owner : owners) {
        std::vector<SidecarKernel> kernels;
        std::string why;
        if (parse_abi_sidecar(owner, &kernels, &why) != SidecarStatus::kValid) {
            std::fprintf(stderr, "cumetal: cannot read the ABI sidecar that the PTX JIT wrote for %s: %s\n",
                         owner.c_str(), why.empty() ? "it is missing" : why.c_str());
            return CUDA_ERROR_INVALID_IMAGE;
        }
        abi->emplace(owner, std::make_shared<const std::vector<SidecarKernel>>(std::move(kernels)));
    }
    return CUDA_SUCCESS;
}

CUresult load_function_argument_count(CUfunc_st* function) {
    if (function == nullptr || function->module == nullptr) {
        return CUDA_SUCCESS;
    }
    // The block naming this function is authoritative, also for a kernel with no explicit arguments: its count is
    // known to be zero, and its hidden global buffers are in the block. A sidecar that is absent is a prebuilt
    // metallib, which the scan below handles. One that is present but invalid fails the lookup
    // (CUDA_ERROR_INVALID_IMAGE, as cuModuleGetGlobal answers): the module's ABI is in it, and without it a launch
    // would bind none of the kernel's globals and guess its argument count at a NULL terminator that CUDA does not
    // promise, reading past the caller's array (a launch of a kernel that used no global crashed so).
    AbiRecords records;
    std::string why;
    const SidecarStatus status = module_abi(function->module, function->metallib_path, &records, &why);
    if (status == SidecarStatus::kInvalid) {
        std::fprintf(stderr, "cumetal: cuModuleGetFunction cannot read the ABI sidecar of %s: %s\n",
                     function->metallib_path.c_str(), why.c_str());
        return CUDA_ERROR_INVALID_IMAGE;
    }
    if (records != nullptr) {
        for (const SidecarKernel& kernel : *records) {
            if (kernel.name != function->kernel_name) continue;
            function->argument_count = static_cast<std::uint32_t>(kernel.info.size());
            function->has_argument_count = true;
            function->argument_info = kernel.info;
            function->global_symbols = kernel.globals;
            return CUDA_SUCCESS;
        }
    }

    std::string error;
    const auto bytes =
        cumetal::common::read_file_bytes(function->metallib_path, &error);
    if (bytes.empty()) {
        return CUDA_SUCCESS;
    }
    const auto summary = cumetal::common::inspect_metallib_bytes(
        function->metallib_path, bytes, 0);
    for (const auto& kernel : summary.kernels) {
        if (kernel.name != function->kernel_name) {
            continue;
        }
        for (const auto& field : kernel.metadata) {
            if (field.key != "kernel.arg_count") {
                continue;
            }
            char* end = nullptr;
            const unsigned long count = std::strtoul(field.value.c_str(), &end, 10);
            if (end != field.value.c_str() && *end == '\0' && count <= 31) {
                function->argument_count = static_cast<std::uint32_t>(count);
                function->has_argument_count = true;
            }
            return CUDA_SUCCESS;
        }
    }
    return CUDA_SUCCESS;
}

bool is_valid_module_locked(const DriverState& state, CUmodule module) {
    return module != nullptr && state.modules.find(module) != state.modules.end();
}

CUresult create_module_from_path(const std::string& path, bool owns_path, CUmodule* out_module,
                                 std::optional<std::map<std::string, AbiRecords>> abi = std::nullopt,
                                 const cumetal::ptx::ModuleInfo* jit_module = nullptr,
                                 const std::map<std::string, std::string>& entry_paths = {}) {
    if (out_module == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (!std::filesystem::exists(path)) {
        return CUDA_ERROR_INVALID_IMAGE;
    }

    std::unique_ptr<CUmod_st> loaded(new (std::nothrow) CUmod_st{});
    if (loaded == nullptr) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    loaded->metallib_path = path;
    loaded->owns_metallib_path = owns_path;
    loaded->abi = std::move(abi);
    loaded->entry_metallibs = entry_paths;
    if (jit_module != nullptr) {
        for (const auto& entry : jit_module->entries) loaded->entry_names.push_back(entry.name);
        loaded->entry_names_known = true;
    }

    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!has_current_context_locked(state)) return CUDA_ERROR_INVALID_CONTEXT;
    loaded->owner = g_current_context;
    state.modules.insert(loaded.get());
    *out_module = loaded.release();
    return CUDA_SUCCESS;
}

void detach_module_locked(DriverState& state, CUmodule module) {
    for (CUfunction function : module->functions) state.functions.erase(function);
    state.modules.erase(module);
}

// Detached handles are no longer visible. Runtime synchronization and filesystem I/O must run without the driver lock.
// The handles are gone whatever happens here, so a failure is reported and not returned: a caller could not retry it.
void release_module(CUmodule module) {
    for (CUfunction function : module->functions) delete function;
    for (const auto& [name, storage] : module->global_storage) {
        const cudaError_t freed = cudaFree(storage.first);
        if (freed != cudaSuccess) {
            std::fprintf(stderr, "cumetal: cannot free the storage of module global %s: %s\n", name.c_str(),
                         cudaGetErrorString(freed));
        }
    }
    const auto remove_file = [](const std::string& path) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        if (ec) std::fprintf(stderr, "cumetal: cannot remove %s: %s\n", path.c_str(), ec.message().c_str());
    };
    if (module->owns_metallib_path) {
        remove_file(module->metallib_path);
        remove_file(module->metallib_path + ".cumetal-abi");
        for (const auto& entry : module->entry_metallibs) {
            if (entry.second == module->metallib_path) continue;
            remove_file(entry.second);
            remove_file(entry.second + ".cumetal-abi");
        }
    }
    delete module;
}

bool parse_metallib_size(const void* image, std::size_t* out_size) {
    if (image == nullptr || out_size == nullptr) {
        return false;
    }

    const auto* bytes = static_cast<const std::uint8_t*>(image);
    if (std::memcmp(bytes, "MTLB", 4) != 0) {
        return false;
    }

    std::uint64_t raw_size = 0;
    std::memcpy(&raw_size, bytes + 0x10, sizeof(raw_size));
    if (raw_size < 0x20 || raw_size > (1ull << 31)) {
        return false;
    }

    *out_size = static_cast<std::size_t>(raw_size);
    return true;
}

bool parse_metallib_path_image(const void* image, std::string* out_path) {
    if (image == nullptr || out_path == nullptr) {
        return false;
    }

    const auto* chars = static_cast<const char*>(image);
    constexpr std::size_t kMaxPathBytes = 4096;
    std::size_t len = 0;
    for (; len < kMaxPathBytes; ++len) {
        if (chars[len] == '\0') {
            break;
        }
    }
    if (len == 0 || len == kMaxPathBytes) {
        return false;
    }

    std::error_code ec;
    std::filesystem::path candidate(std::string(chars, len));
    if (!std::filesystem::exists(candidate, ec) || ec) {
        return false;
    }
    if (!std::filesystem::is_regular_file(candidate, ec) || ec) {
        return false;
    }

    *out_path = candidate.string();
    return true;
}

bool extract_ptx_cstr(const char* chars, std::size_t max_bytes, std::string* out_ptx) {
    if (chars == nullptr || out_ptx == nullptr || max_bytes == 0) {
        return false;
    }

    const void* terminator = std::memchr(chars, '\0', max_bytes);
    if (terminator == nullptr) {
        return false;
    }

    const std::size_t size = static_cast<const char*>(terminator) - chars;
    if (size == 0) {
        return false;
    }

    const std::string candidate(chars, size);
    if (candidate.find(".version") == std::string::npos ||
        candidate.find(".entry") == std::string::npos) {
        return false;
    }

    *out_ptx = candidate;
    return true;
}

bool parse_direct_ptx_image(const void* image, std::string* out_ptx) {
    if (image == nullptr || out_ptx == nullptr) {
        return false;
    }

    // PTX from NVRTC, nvcc and Clang opens with a `//` banner, so the first
    // directive comes after any whitespace and comments. Only a bounded
    // prefix is scanned: binary images must not be walked byte by byte.
    const char* chars = static_cast<const char*>(image);
    constexpr std::size_t kMaxPreamble = 64 * 1024;
    std::size_t i = 0;
    while (i < kMaxPreamble) {
        const char c = chars[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            ++i;
        } else if (c == '/' && chars[i + 1] == '/') {
            while (i < kMaxPreamble && chars[i] != '\n' && chars[i] != '\0') ++i;
        } else if (c == '/' && chars[i + 1] == '*') {
            i += 2;
            while (i + 1 < kMaxPreamble && chars[i] != '\0' &&
                   !(chars[i] == '*' && chars[i + 1] == '/')) {
                ++i;
            }
            if (chars[i] == '\0' || i + 1 >= kMaxPreamble) return false;
            i += 2;
        } else {
            break;
        }
    }
    if (i >= kMaxPreamble || chars[i] != '.') {
        return false;
    }

    if (!extract_ptx_cstr(chars, kMaxPtxTextBytes, out_ptx)) {
        std::fprintf(stderr,
                     "cumetal: PTX image is not NUL-terminated within %zu bytes or has no "
                     ".version/.entry; refusing it\n",
                     kMaxPtxTextBytes);
        return false;
    }
    return true;
}

bool parse_fatbin_blob_ptx(const void* image, std::string* out_ptx) {
    return cumetal::fatbin::extract_fatbin_ptx(
               image, kMaxImageBytes, out_ptx) ==
           cumetal::fatbin::PtxExtractStatus::kFound;
}

bool parse_fatbin_wrapper_ptx(const void* image, std::string* out_ptx) {
    if (image == nullptr || out_ptx == nullptr) {
        return false;
    }

    // Some fatbin wrappers prepend private fields before the canonical wrapper.
    const auto* raw = static_cast<const std::uint8_t*>(image);
    constexpr std::size_t kOffsets[] = {0u, 16u};
    for (const std::size_t offset : kOffsets) {
        std::uint32_t magic = 0;
        std::uint32_t version = 0;
        std::memcpy(&magic, raw + offset, sizeof(magic));
        std::memcpy(&version, raw + offset + sizeof(magic), sizeof(version));
        if (magic != kFatbinWrapperMagic || version == 0 || version > 3) {
            continue;
        }

        const void* data = nullptr;
        std::memcpy(&data, raw + offset + sizeof(magic) + sizeof(version), sizeof(data));
        if (data == nullptr) {
            continue;
        }

        if (parse_direct_ptx_image(data, out_ptx)) {
            return true;
        }
        if (parse_fatbin_blob_ptx(data, out_ptx)) {
            return true;
        }
        if (cumetal::fatbin::extract_elf_ptx(
                data, kMaxImageBytes, out_ptx) ==
            cumetal::fatbin::ElfPtxStatus::kFound) {
            return true;
        }
    }
    return false;
}

bool parse_ptx_image(const void* image, std::string* out_ptx) {
    if (image == nullptr || out_ptx == nullptr) {
        return false;
    }

    if (parse_direct_ptx_image(image, out_ptx)) {
        return true;
    }
    if (parse_fatbin_blob_ptx(image, out_ptx)) {
        return true;
    }
    if (parse_fatbin_wrapper_ptx(image, out_ptx)) {
        return true;
    }
    return cumetal::fatbin::extract_elf_ptx(
               image, kMaxImageBytes, out_ptx) ==
           cumetal::fatbin::ElfPtxStatus::kFound;
}

// Why the ABI sidecar cannot describe GLOBAL, a promoted device global of KERNEL; empty if it can. The sidecar
// records 1 to 65536 bytes aligned to at most 256 (the sizes of CUDA's own globals go well beyond that: this is
// the sidecar's policy), and an initializer is the bytes of the declaration, never anything else.
std::string sidecar_global_problem(const std::string& kernel, const cumetal::ptx::PromotedGlobal& global) {
    const std::string what = "kernel '" + kernel + "': device global '" + global.name + "'";
    if (global.size == 0 || global.size > 64u * 1024u || global.alignment == 0 || global.alignment > 256u) {
        return what + " has size " + std::to_string(global.size) + " and alignment " +
               std::to_string(global.alignment) +
               "; the module's ABI metadata describes 1 to 65536 bytes aligned to at most 256";
    }
    if (!global.initializer.empty() && global.initializer.size() != global.size) {
        return what + " has an initializer of " + std::to_string(global.initializer.size()) + " bytes for " +
               std::to_string(global.size) + " bytes of storage";
    }
    return {};
}

// An xcrun-built metallib carries no kernel.arg_count metadata, so both
// driver JIT paths write the ABI sidecar the driver reads for exact argument
// counts and static shared sizes. Without it cuLaunchKernel falls back to
// scanning kernelParams for a NULL terminator CUDA never promises, which can
// walk off the caller's array (#222).
//
// The sidecar is metadata that a launch cannot do without once a kernel binds a
// device global, so it is never published unless the driver's own reader reads
// back exactly what was meant: a global it cannot describe, a record the reader
// would refuse, or more than the reader's budget is kUnsupported (with the
// reason in WHY), not a file that later parses as "no globals".
enum class SidecarWrite {
    kOk,
    kUnsupported,  // the module's ABI cannot be described in a sidecar
    kIoError,      // the file could not be written
};

bool same_sidecar_kernels(const std::vector<SidecarKernel>& a, const std::vector<SidecarKernel>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t k = 0; k < a.size(); ++k) {
        if (a[k].name != b[k].name || a[k].info.size() != b[k].info.size() ||
            a[k].globals.size() != b[k].globals.size()) {
            return false;
        }
        for (std::size_t i = 0; i < a[k].info.size(); ++i) {
            if (a[k].info[i].kind != b[k].info[i].kind || a[k].info[i].size_bytes != b[k].info[i].size_bytes) {
                return false;
            }
        }
        for (std::size_t i = 0; i < a[k].globals.size(); ++i) {
            const DriverGlobalSymbol& x = a[k].globals[i];
            const DriverGlobalSymbol& y = b[k].globals[i];
            if (x.name != y.name || x.size != y.size || x.alignment != y.alignment ||
                x.initializer != y.initializer) {
                return false;
            }
        }
    }
    return true;
}

SidecarWrite write_driver_abi_sidecar(const cumetal::ptx::ModuleInfo& module, const std::string& ptx,
                                      const std::filesystem::path& metallib, const std::string& only_entry,
                                      const std::vector<std::vector<cumetal::ptx::PromotedGlobal>>* entry_globals,
                                      std::string* why) {
    const auto unsupported = [&](const std::string& reason) {
        *why = reason;
        return SidecarWrite::kUnsupported;
    };
    std::string sidecar = "CUMETAL_ABI_V2\n";
    std::vector<SidecarKernel> expected;
    for (std::size_t entry_index = 0; entry_index < module.entries.size(); ++entry_index) {
        const auto& entry = module.entries[entry_index];
        if (!only_entry.empty() && entry.name != only_entry) continue;
        SidecarKernel kernel;
        kernel.name = entry.name;
        sidecar += "kernel " + entry.name + "\n";
        sidecar += "shared " +
                   std::to_string(cumetal::ptx::compute_static_shared_bytes(ptx, entry.name)) +
                   "\n";
        for (const auto& param : entry.params) {
            const std::size_t bytes = param.byte_size == 0 ? std::size_t{8} : param.byte_size;
            sidecar += param.is_pointer ? "arg buffer 8\n" : "arg bytes " + std::to_string(bytes) + "\n";
            kernel.info.push_back(cumetalKernelArgInfo_t{
                .kind = param.is_pointer ? CUMETAL_ARG_BUFFER : CUMETAL_ARG_BYTES,
                .size_bytes = static_cast<std::uint32_t>(param.is_pointer ? 8 : bytes),
            });
        }
        // global <name> <size> <alignment> <hex-initializer|->, in hidden-buffer binding order
        // (omp-examples patch: OpenMP `declare target` variables need cuModuleGetGlobal on raw PTX)
        if (entry_globals != nullptr && entry_index < entry_globals->size()) {
            for (const cumetal::ptx::PromotedGlobal& global : (*entry_globals)[entry_index]) {
                if (const std::string problem = sidecar_global_problem(entry.name, global); !problem.empty()) {
                    return unsupported(problem);
                }
                sidecar += "global " + global.name + " " + std::to_string(global.size) + " " +
                           std::to_string(global.alignment) + " ";
                if (!global.initializer.empty()) {
                    static constexpr char kHex[] = "0123456789abcdef";
                    for (const std::uint8_t byte : global.initializer) {
                        sidecar += kHex[byte >> 4];
                        sidecar += kHex[byte & 0xF];
                    }
                } else {
                    sidecar += "-";
                }
                sidecar += "\n";
                kernel.globals.push_back(DriverGlobalSymbol{.name = global.name,
                                                            .size = global.size,
                                                            .alignment = global.alignment,
                                                            .initializer = global.initializer});
            }
        }
        expected.push_back(std::move(kernel));
    }
    if (sidecar.size() > kMaxSidecarBytes) {
        return unsupported("the module's ABI metadata is " + std::to_string(sidecar.size()) + " bytes, over the " +
                           std::to_string(kMaxSidecarBytes) + " that the driver reads");
    }
    const std::vector<std::uint8_t> sidecar_bytes(sidecar.begin(), sidecar.end());
    std::string sidecar_error;
    const std::string sidecar_path = metallib.string() + ".cumetal-abi";
    if (!cumetal::common::write_file_bytes(sidecar_path, sidecar_bytes, &sidecar_error)) {
        *why = sidecar_error.empty() ? "cannot write " + sidecar_path : sidecar_error;
        return SidecarWrite::kIoError;
    }
    std::vector<SidecarKernel> written;
    std::string reason;
    if (parse_abi_sidecar(metallib.string(), &written, &reason) != SidecarStatus::kValid ||
        !same_sidecar_kernels(expected, written)) {
        std::error_code ec;
        std::filesystem::remove(sidecar_path, ec);
        return unsupported("the module's ABI metadata does not read back as written" +
                           (reason.empty() ? std::string() : ": " + reason));
    }
    return SidecarWrite::kOk;
}

// Why a PTX module produced no metallib, apart from "this backend declined it", which the next backend may retry.
// The ABI and I/O flags are terminal: they end the load, and no other backend is tried.
struct PtxJitFailure {
    // Apple's offline Metal compiler is not installed (CUDA_ERROR_JIT_COMPILER_NOT_FOUND). Not terminal: the legacy
    // lowering is still tried, as it always was, and reports the missing toolchain itself. Generated code that the
    // installed compiler rejects is no missing toolchain: that backend declined the module, and says why
    // (report_metal_compile_failure).
    bool toolchain_missing = false;
    // The module needs an ABI that its metallib's metadata cannot carry: a device global of a size or alignment the
    // sidecar cannot describe, a hidden buffer of a lowering that records none, or more metadata than the driver
    // reads. Another backend would publish a metallib whose launches leave that storage unbound, or a module whose
    // lookups lose the symbol, so the load fails (CUDA_ERROR_INVALID_PTX). The reason has been printed.
    bool unsupported_abi = false;
    // A metallib or sidecar could not be written (CUDA_ERROR_UNKNOWN). The reason has been printed.
    bool io_error = false;

    [[nodiscard]] bool terminal() const { return unsupported_abi || io_error; }
};

// Whether Apple's offline Metal compiler is installed (asked once per process), for the xcrun that the emitter runs
// (CUMETAL_TOOL_XCRUN or the one on PATH). The emitter falls back to its experimental container whenever `xcrun metal`
// fails, for a missing compiler and for a compile or link error alike.
bool metal_toolchain_present() {
    static const bool present = cumetal::air_emitter::metal_compiler_available();
    return present;
}

// The installed Metal compiler rejected the code a backend made of the module (an internal error of the lowering,
// not of the program): the backend's diagnostic, from the emitter's log, in strict typed mode always and otherwise
// with CUMETAL_DEBUG_ERRORS, as for a backend that declines the module.
void report_metal_compile_failure(const char* backend, const cumetal::air_emitter::EmitResult& emitted,
                                  bool always) {
    if (!always && !cumetal::diag_env_truthy("CUMETAL_DEBUG_ERRORS")) return;
    // The emitter logs the compiler's output and again its own error, which quotes that output: each line once.
    std::string diagnostic;
    std::unordered_set<std::string> shown;
    for (const std::string& log : emitted.logs) {
        std::size_t begin = 0;
        while (begin < log.size()) {
            const std::size_t end = std::min(log.find('\n', begin), log.size());
            const std::string line = log.substr(begin, end - begin);
            if (line.find("error") != std::string::npos && diagnostic.size() < 2000 && shown.insert(line).second) {
                diagnostic += (diagnostic.empty() ? "" : "; ") + line;
            }
            begin = end + 1;
        }
    }
    if (diagnostic.empty()) diagnostic = emitted.error.empty() ? "no diagnostic" : emitted.error;
    std::fprintf(stderr, "%s: the Metal compiler rejected the %s lowering of the module: %s\n",
                 always ? "CuMetal" : "CUMETAL_DEBUG_ERRORS", backend, diagnostic.c_str());
}

// Ends the JIT of a module whose ABI cannot be carried, saying why: unlike a backend's refusal, this is the only
// explanation the caller gets.
bool refuse_unsupported_abi(PtxJitFailure* failure, const std::string& reason) {
    std::fprintf(stderr, "cumetal: PTX module cannot be loaded: %s\n", reason.c_str());
    if (failure != nullptr) failure->unsupported_abi = true;
    return false;
}

// Ends the JIT of a module whose sidecar could not be published.
bool publish_sidecar(SidecarWrite written, const std::string& why, const std::filesystem::path& metallib,
                     PtxJitFailure* failure) {
    if (written == SidecarWrite::kOk) return true;
    std::error_code ec;
    std::filesystem::remove(metallib, ec);
    std::filesystem::remove(metallib.string() + ".cumetal-abi", ec);
    if (written == SidecarWrite::kUnsupported) return refuse_unsupported_abi(failure, why);
    std::fprintf(stderr, "cumetal: cannot write the ABI metadata of a PTX module: %s\n", why.c_str());
    if (failure != nullptr) failure->io_error = true;
    return false;
}

// Typed-first PTX JIT for the driver path, mirroring the registration
// JIT's backend policy: cumetal-ir by default with a legacy retry on
// typed refusals, strict under CUMETAL_PTX_BACKEND=cumetal-ir, and
// skipped entirely under =legacy. Entries are lowered one at a time and
// linked into a single metallib; modules whose MSL needs same-TU
// support files (FP64/libdevice helpers) keep the legacy path, whose
// FP64 emulation semantics the driver path has always used.
bool try_typed_ptx_to_temp_metallib(const std::string& ptx, std::string* out_path, PtxJitFailure* failure) {
    const char* backend_env = std::getenv("CUMETAL_PTX_BACKEND");
    const std::string backend = backend_env == nullptr ? "" : backend_env;
    if (backend == "legacy") return false;

    const cumetal::ptx::ParseResult parsed = cumetal::ptx::parse_ptx(ptx);
    if (!parsed.ok || parsed.module.entries.empty()) return false;

    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path tmp = std::filesystem::temp_directory_path();
    std::vector<std::filesystem::path> metal_paths;
    const auto cleanup_metal = [&]() {
        std::error_code ec;
        for (const auto& path : metal_paths) std::filesystem::remove(path, ec);
    };

    bool needs_fp64_support = false;
    bool needs_libdevice_support = false;
    cumetal::ptx::LowerToMetalOptions options;
    options.backend = cumetal::ptx::PtxMetalBackend::kCumetalIr;
    // As on the registration path: an entry the typed backend declines is
    // retried with the legacy MSL lowering, so one entry cannot send the whole
    // module to the per-entry LLVM path. Strict typed selection keeps a
    // refusal a refusal.
    options.allow_legacy_fallback = backend != "cumetal-ir";
    options.fp64_mode = std::string(
        cumetal::ptx::fp64_mode_name(cumetal::ptx::fp64_mode_from_env()));
    // Promoted module globals each entry binds as hidden buffers, in binding order (omp-examples patch).
    std::vector<std::vector<cumetal::ptx::PromotedGlobal>> entry_globals;
    for (std::size_t i = 0; i < parsed.module.entries.size(); ++i) {
        options.entry_name = parsed.module.entries[i].name;
        const cumetal::ptx::LowerToMetalResult lowered =
            cumetal::ptx::lower_ptx_to_metal_source(ptx, options);
        if (!lowered.ok || lowered.metal_source.empty() || lowered.approximate) {
            // Say why (#231). When the typed backend declines and the legacy
            // MSL retry also produces nothing, the typed reason survives only
            // as a fallback warning, so report the warnings too.
            std::string reason = lowered.error;
            if (reason.empty() && lowered.approximate) {
                reason = "the lowering is approximate";
            }
            if (lowered.error.empty()) {
                for (const std::string& warning : lowered.warnings) {
                    reason += (reason.empty() ? "" : "; ") + warning;
                }
            }
            if (reason.empty()) reason = "no MSL produced";
            // Strict typed selection turns this into a load failure, so the
            // reason is printed unconditionally there; otherwise the module
            // continues on the legacy JIT and the reason is a diagnostic.
            if (backend == "cumetal-ir") {
                std::fprintf(stderr,
                             "CuMetal: CUMETAL_PTX_BACKEND=cumetal-ir cannot load kernel "
                             "'%s': %s\n",
                             options.entry_name.c_str(), reason.c_str());
            } else if (cumetal::diag_env_truthy("CUMETAL_DEBUG_ERRORS")) {
                std::fprintf(stderr,
                             "CUMETAL_DEBUG_ERRORS: typed PTX lowering declined "
                             "'%s', using the legacy JIT for this module: %s\n",
                             options.entry_name.c_str(), reason.c_str());
            }
            cleanup_metal();
            return false;
        }
        // A global that the sidecar cannot describe would launch with an unpopulated hidden buffer. Declining is no
        // help: the legacy lowering gives it a hidden buffer too, and would publish a module that has lost the
        // symbol. The load fails here, before the module is compiled.
        for (const cumetal::ptx::PromotedGlobal& global : lowered.promoted_globals) {
            if (const std::string problem = sidecar_global_problem(options.entry_name, global); !problem.empty()) {
                cleanup_metal();
                return refuse_unsupported_abi(failure, problem);
            }
        }
        entry_globals.push_back(lowered.promoted_globals);
        // FP64 and libdevice helpers must share each kernel's translation
        // unit, as on the registration path. Sending such modules to the
        // legacy lowering instead lost every entry but the first (#222).
        if (lowered.metal_source.find("cm_fp64_") != std::string::npos ||
            lowered.metal_source.find("vf64_") != std::string::npos) {
            needs_fp64_support = true;
        }
        if (lowered.metal_source.find("cm_libdevice_") != std::string::npos) {
            needs_libdevice_support = true;
        }
        const std::filesystem::path metal_path =
            tmp / ("cumetal-driver-typed-" + std::to_string(stamp) + "-" +
                   std::to_string(i) + ".metal");
        std::string io_error;
        const std::vector<std::uint8_t> metal_bytes(lowered.metal_source.begin(),
                                                    lowered.metal_source.end());
        if (!cumetal::common::write_file_bytes(metal_path, metal_bytes, &io_error)) {
            cleanup_metal();
            return false;
        }
        metal_paths.push_back(metal_path);
    }

    const std::filesystem::path metallib_path =
        tmp / ("cumetal-driver-typed-" + std::to_string(stamp) + ".metallib");
    cumetal::air_emitter::EmitOptions emit_options;
    emit_options.input = metal_paths.front();
    emit_options.output = metallib_path;
    emit_options.mode = cumetal::air_emitter::EmitMode::kXcrun;
    emit_options.overwrite = true;
    emit_options.validate_output = true;
    emit_options.fallback_to_experimental = true;
    emit_options.kernel_name = parsed.module.entries.front().name;
    emit_options.math_mode =
        cumetal::metal_math_mode_name(cumetal::current_metal_math_mode());
    const std::filesystem::path fp64_support =
        cumetal::common::metal_support_path("cumetal_fp64_inline_support.metal", CUMETAL_SOURCE_DIR);
    const std::filesystem::path libdevice_support =
        cumetal::common::metal_support_path("cumetal_libdevice_support.metal", CUMETAL_SOURCE_DIR);
    if (needs_fp64_support) emit_options.precise_textual_include_inputs.push_back(fp64_support);
    if (needs_libdevice_support) emit_options.textual_include_inputs.push_back(libdevice_support);
    const std::size_t entry_files = metal_paths.size();
    for (std::size_t i = 1; i < entry_files; ++i) {
        if (!needs_fp64_support && !needs_libdevice_support) {
            emit_options.additional_link_inputs.push_back(metal_paths[i]);
            continue;
        }
        // The emitter applies textual includes to its primary input only, so
        // every other entry gets the same framing written out: the FP64
        // helpers compiled IEEE-safe without contraction, then the caller's
        // math mode for the kernel itself.
        std::string combined;
        if (needs_fp64_support) {
            combined += "#pragma METAL fp math_mode(safe)\n#pragma METAL fp contract(off)\n";
            combined += "#include \"" + std::filesystem::absolute(fp64_support).string() + "\"\n";
            combined += std::string("#pragma METAL fp math_mode(") +
                        (emit_options.math_mode == "fast" ? "fast" : "safe") + ")\n" +
                        "#pragma METAL fp contract(" +
                        (emit_options.fp_contract ? "fast" : "off") + ")\n";
        }
        if (needs_libdevice_support) {
            combined +=
                "#include \"" + std::filesystem::absolute(libdevice_support).string() + "\"\n";
        }
        combined += "#include \"" + std::filesystem::absolute(metal_paths[i]).string() + "\"\n";
        const std::filesystem::path combined_path =
            tmp / ("cumetal-driver-typed-" + std::to_string(stamp) + "-" + std::to_string(i) +
                   "-tu.metal");
        std::string io_error;
        const std::vector<std::uint8_t> combined_bytes(combined.begin(), combined.end());
        if (!cumetal::common::write_file_bytes(combined_path, combined_bytes, &io_error)) {
            cleanup_metal();
            return false;
        }
        metal_paths.push_back(combined_path);
        if (needs_fp64_support) {
            emit_options.precise_link_inputs.push_back(combined_path);
        } else {
            emit_options.additional_link_inputs.push_back(combined_path);
        }
    }
    const cumetal::air_emitter::EmitResult emitted =
        cumetal::air_emitter::emit_metallib(emit_options);
    cleanup_metal();
    const bool experimental = emitted.ok && !emitted.output.empty() &&
                              emitted.mode_used == cumetal::air_emitter::EmitMode::kExperimentalContainer;
    if (!emitted.ok || emitted.output.empty() || experimental) {
        if (experimental) {
            std::error_code ec;
            std::filesystem::remove(emitted.output, ec);
        }
        if (emitted.refused_by_size_limit) {
            // The toolchain is fine; the source was refused before it ran.
            std::fprintf(stderr, "cumetal: %s\n", emitted.error.c_str());
            return false;
        }
        if (!metal_toolchain_present()) {
            if (failure != nullptr) failure->toolchain_missing = true;
            return false;
        }
        report_metal_compile_failure("typed", emitted, backend == "cumetal-ir");
        return false;
    }
    std::string why;
    if (!publish_sidecar(
            write_driver_abi_sidecar(parsed.module, ptx, emitted.output, {}, &entry_globals, &why), why,
            emitted.output, failure)) {
        return false;
    }
    *out_path = emitted.output.string();
    return true;
}

void warn_metal_toolchain_missing() {
    cumetal::warn_once(
        "metal-toolchain-missing",
        "kernel JIT needs Apple's offline Metal compiler (`xcrun metal`), which was "
        "not found; kernels that require it cannot run. Install Xcode, then run "
        "`xcodebuild -downloadComponent MetalToolchain`.");
}

// One PTX entry through the legacy PTX -> LLVM -> AIR lowering, with the
// ABI sidecar describing that entry.
bool emit_legacy_entry_metallib(const std::string& ptx,
                                const cumetal::ptx::LowerToLlvmOptions& lower_opts,
                                const cumetal::ptx::ModuleInfo& module, std::string* out_path,
                                PtxJitFailure* failure) {
    const auto lowered = cumetal::ptx::lower_ptx_to_llvm_ir(ptx, lower_opts);
    if (!lowered.ok || lowered.llvm_ir.empty()) {
        if (cumetal::diag_env_truthy("CUMETAL_DEBUG_ERRORS")) {
            std::fprintf(stderr,
                         "CUMETAL_DEBUG_ERRORS: PTX lowering failed: %s\n",
                         lowered.error.empty() ? "empty LLVM IR" : lowered.error.c_str());
        }
        return false;
    }
    // This lowering binds each module global the entry uses as a hidden buffer after the explicit arguments, but
    // its sidecar (the entry's PTX parameter list) records none of them: the driver would launch the kernel with
    // those buffers unbound, and cuModuleGetGlobal would not find the symbols. Nothing further can run it.
    if (!lowered.hidden_global_buffers.empty()) {
        // The typed attempt may have ended on the toolchain, which is then the answer (it is no reason of the
        // module's): report it as the end of this path does, instead of an ABI that nothing could have used.
        if (failure != nullptr && failure->toolchain_missing) {
            warn_metal_toolchain_missing();
            return false;
        }
        const cumetal::ptx::HiddenGlobalBuffer& global = lowered.hidden_global_buffers.front();
        return refuse_unsupported_abi(
            failure, "kernel '" + lowered.entry_name + "': device global '" + global.name + "' (" +
                         std::to_string(global.size_bytes) +
                         " bytes) needs a module-owned buffer, which only the typed PTX lowering can describe in the "
                         "module's ABI metadata, and the typed lowering did not accept the module (set "
                         "CUMETAL_PTX_BACKEND=cumetal-ir for its reason)");
    }
    if (lowered.fp64_libdevice_via_f32) {
        cumetal::warn_fp64_libdevice_via_f32(cumetal::ptx::fp64_mode_name(lower_opts.fp64_mode));
    }

    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    static std::atomic<std::uint64_t> sequence{0};
    const std::string stem = "cumetal-driver-" + std::to_string(stamp) + "-" +
                             std::to_string(sequence.fetch_add(1));
    const std::filesystem::path ll_path = std::filesystem::temp_directory_path() / (stem + ".ll");
    const std::filesystem::path metallib_path =
        std::filesystem::temp_directory_path() / (stem + ".metallib");

    std::string io_error;
    const std::vector<std::uint8_t> ll_bytes(lowered.llvm_ir.begin(), lowered.llvm_ir.end());
    if (!cumetal::common::write_file_bytes(ll_path, ll_bytes, &io_error)) {
        if (cumetal::diag_env_truthy("CUMETAL_DEBUG_ERRORS")) {
            std::fprintf(stderr,
                         "CUMETAL_DEBUG_ERRORS: failed to stage PTX LLVM IR: %s\n",
                         io_error.c_str());
        }
        return false;
    }

    cumetal::air_emitter::EmitOptions emit_options;
    emit_options.input = ll_path;
    emit_options.output = metallib_path;
    emit_options.mode = cumetal::air_emitter::EmitMode::kXcrun;
    emit_options.overwrite = true;
    emit_options.validate_output = false;
    emit_options.fallback_to_experimental = true;
    emit_options.kernel_name = lowered.entry_name.empty() ? "vector_add" : lowered.entry_name;
    if ((ptx.find(".f64") != std::string::npos &&
         cumetal::ptx::fp64_mode_links_vf64_support(lower_opts.fp64_mode)) ||
        lowered.llvm_ir.find("vf64_") != std::string::npos) {
        emit_options.precise_link_inputs.push_back(
            cumetal::common::metal_support_path("cumetal_fp64_support.metal", CUMETAL_SOURCE_DIR)
        );
    }
    if (lowered.llvm_ir.find("cm_libdevice_") != std::string::npos) {
        emit_options.additional_link_inputs.push_back(
            cumetal::common::metal_support_path("cumetal_libdevice_support.metal", CUMETAL_SOURCE_DIR)
        );
    }

    const auto emitted = cumetal::air_emitter::emit_metallib(emit_options);
    std::error_code ec;
    std::filesystem::remove(ll_path, ec);
    if (!emitted.ok || emitted.output.empty()) {
        if (emitted.refused_by_size_limit) {
            std::fprintf(stderr, "cumetal: %s\n", emitted.error.c_str());
        } else if (cumetal::diag_env_truthy("CUMETAL_DEBUG_ERRORS")) {
            std::fprintf(stderr,
                         "CUMETAL_DEBUG_ERRORS: PTX metallib emission failed: %s\n",
                         emitted.error.empty() ? "empty output path" : emitted.error.c_str());
        }
        std::filesystem::remove(metallib_path, ec);
        return false;
    }
    if (emitted.mode_used == cumetal::air_emitter::EmitMode::kExperimentalContainer) {
        // A test container without AIR: loading it would succeed and every
        // launch would then fail without naming the cause.
        std::filesystem::remove(emitted.output, ec);
        if (metal_toolchain_present()) {
            report_metal_compile_failure("legacy", emitted, false);
            return false;
        }
        warn_metal_toolchain_missing();
        if (failure != nullptr) failure->toolchain_missing = true;
        return false;
    }

    // The legacy lowering keeps the entry's PTX parameter list, so the same
    // sidecar format describes it.
    std::string why;
    if (!publish_sidecar(write_driver_abi_sidecar(module, ptx, emitted.output, lowered.entry_name, nullptr, &why),
                         why, emitted.output, failure)) {
        return false;
    }
    *out_path = emitted.output.string();
    return true;
}

bool emit_ptx_to_temp_metallib(const std::string& ptx, std::string* out_path, PtxJitFailure* failure,
                               std::map<std::string, std::string>* out_entry_metallibs) {
    if (ptx.empty() || out_path == nullptr) {
        return false;
    }
    if (try_typed_ptx_to_temp_metallib(ptx, out_path, failure)) {
        return true;
    }
    // A terminal failure of the typed attempt (an ABI that no sidecar can carry, a sidecar that cannot be written)
    // ends the load: the legacy lowering would only publish a module that has lost what the typed one could not keep.
    // A missing toolchain does not: the legacy lowering is tried as ever, and says so itself.
    if (failure != nullptr && failure->terminal()) return false;
    const char* backend_env = std::getenv("CUMETAL_PTX_BACKEND");
    if (backend_env != nullptr && std::string(backend_env) == "cumetal-ir") {
        // Strict typed selection: a typed refusal stays a refusal.
        return false;
    }

    // Default to kEmulate: Apple Silicon GPU rejects double-precision ALU ops
    // (fmul double, @llvm.fma.f64) at pipeline-creation time even though the
    // xcrun metal compiler accepts them.  kEmulate uses Dekker FP32-pair
    // arithmetic (~48-bit significand) which runs on all Apple Silicon hardware.
    // Set CUMETAL_FP64_MODE=native to force kNative (IEEE 754 double, fails
    // at runtime on current hardware but useful for testing the compilation path).
    cumetal::ptx::LowerToLlvmOptions lower_opts;
    lower_opts.fp64_mode = cumetal::ptx::fp64_mode_from_env();
    // Emulated FP64 uses Dekker FP32-pair arithmetic (~48-bit significand), not full
    // IEEE-754 double. Warn once when a kernel actually contains double-precision
    // ops so numerically sensitive code knows the reduced precision is in effect.
    if (lower_opts.fp64_mode == cumetal::ptx::Fp64Mode::kEmulate &&
        ptx.find(".f64") != std::string::npos) {
        cumetal::warn_once(
            "fp64-emulate",
            "kernel uses FP64 (double) instructions, emulated with Dekker FP32-pair "
            "arithmetic (~48-bit significand with binary32 exponent range, not full "
            "precision. Set CUMETAL_FP64_MODE=native to compile true doubles (fails "
            "at launch on current Apple Silicon)");
    }
    // The legacy lowering emits one entry per LLVM module, and the emitter
    // cannot link several of those into one metallib, so every entry gets its
    // own metallib. Loading only the first entry left the rest of the module
    // unlaunchable (#222).
    const cumetal::ptx::ParseResult parsed = cumetal::ptx::parse_ptx(ptx);
    if (!parsed.ok || parsed.module.entries.empty()) return false;
    std::vector<std::pair<std::string, std::string>> built;
    const auto discard_built = [&]() {
        std::error_code ec;
        for (const auto& [name, path] : built) {
            (void)name;
            std::filesystem::remove(path, ec);
            std::filesystem::remove(path + ".cumetal-abi", ec);
        }
    };
    for (const auto& entry : parsed.module.entries) {
        lower_opts.entry_name = entry.name;
        std::string entry_path;
        if (!emit_legacy_entry_metallib(ptx, lower_opts, parsed.module, &entry_path, failure)) {
            discard_built();
            return false;
        }
        built.emplace_back(entry.name, std::move(entry_path));
    }
    *out_path = built.front().second;
    if (out_entry_metallibs != nullptr && built.size() > 1) {
        for (const auto& [name, path] : built) (*out_entry_metallibs)[name] = path;
    }
    return true;
}

bool stage_module_image_to_tempfile(const void* image, std::size_t size, std::string* out_path) {
    if (image == nullptr || size == 0 || out_path == nullptr) {
        return false;
    }

    const std::string filename =
        "cumetal_module_" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".metallib";
    const std::filesystem::path path = std::filesystem::temp_directory_path() / filename;

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        return false;
    }
    out.write(static_cast<const char*>(image), static_cast<std::streamsize>(size));
    out.close();
    if (!out.good()) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        return false;
    }

    *out_path = path.string();
    return true;
}

bool valid_context_flags(unsigned int flags) {
    constexpr unsigned int kSupportedContextFlags =
        CU_CTX_SCHED_SPIN | CU_CTX_SCHED_YIELD | CU_CTX_SCHED_BLOCKING_SYNC | CU_CTX_MAP_HOST |
        CU_CTX_LMEM_RESIZE_TO_MAX;

    if ((flags & ~kSupportedContextFlags) != 0) {
        return false;
    }

    const unsigned int schedule_bits =
        flags & (CU_CTX_SCHED_SPIN | CU_CTX_SCHED_YIELD | CU_CTX_SCHED_BLOCKING_SYNC);
    if (schedule_bits == (CU_CTX_SCHED_SPIN | CU_CTX_SCHED_YIELD) ||
        schedule_bits == (CU_CTX_SCHED_SPIN | CU_CTX_SCHED_BLOCKING_SYNC) ||
        schedule_bits == (CU_CTX_SCHED_YIELD | CU_CTX_SCHED_BLOCKING_SYNC) ||
        schedule_bits == (CU_CTX_SCHED_SPIN | CU_CTX_SCHED_YIELD | CU_CTX_SCHED_BLOCKING_SYNC)) {
        return false;
    }

    return true;
}

void driver_stream_callback_bridge(cudaStream_t stream, cudaError_t status, void* user_data) {
    (void)stream;
    auto* payload = static_cast<DriverStreamCallbackPayload*>(user_data);
    if (payload == nullptr || payload->callback == nullptr) {
        return;
    }

    payload->callback(payload->stream, map_cuda_error(status), payload->user_data);
    delete payload;
}

bool is_runtime_device_pointer_word(CUdeviceptr value) {
    const std::uintptr_t raw = static_cast<std::uintptr_t>(value);
    if (raw == 0) {
        return false;
    }
    return cumetalRuntimeIsDevicePointer(reinterpret_cast<const void*>(raw)) != 0;
}

constexpr std::size_t kDriverVmmGranularity = 64u * 1024u;

bool is_power_of_two(std::size_t value) {
    return value != 0 && (value & (value - 1)) == 0;
}

bool valid_vmm_prop(const CUmemAllocationProp& prop) {
    return prop.type == CU_MEM_ALLOCATION_TYPE_PINNED &&
           prop.requestedHandleTypes == CU_MEM_HANDLE_TYPE_NONE &&
           prop.location.type == CU_MEM_LOCATION_TYPE_DEVICE &&
           prop.location.id == 0 && prop.win32HandleMetaData == nullptr &&
           (prop.allocFlags.compressionType == CU_MEM_ALLOCATION_COMP_NONE ||
            prop.allocFlags.compressionType == CU_MEM_ALLOCATION_COMP_GENERIC) &&
           prop.allocFlags.gpuDirectRDMACapable == 0 && prop.allocFlags.usage == 0;
}

// The device's primary context, made on first use with the flags of cuDevicePrimaryCtxSetFlags.
CUctx_st* primary_context_locked(DriverState& state) {
    if (state.runtime_primary_context == nullptr) {
        auto* context = new (std::nothrow) CUctx_st{};
        if (context == nullptr) return nullptr;
        context->device = 0;
        context->flags = state.primary_ctx_flags;
        state.contexts.insert(context);
        state.runtime_primary_context = context;
    }
    return state.runtime_primary_context;
}

// Takes CTX, and the modules that it owns, out of the driver's state; finish_context_destroy releases them.
std::vector<CUmodule> detach_context_locked(DriverState& state, CUcontext ctx) {
    std::vector<CUmodule> owned;
    for (CUmodule module : state.modules) {
        if (module->owner == ctx) owned.push_back(module);
    }
    for (CUmodule module : owned) detach_module_locked(state, module);
    state.contexts.erase(ctx);
    if (state.runtime_primary_context == ctx) {
        state.runtime_primary_context = nullptr;
        state.primary_retains = 0;
        state.runtime_holds_primary = false;
    }
    if (g_current_context == ctx) {
        g_current_context = nullptr;
        g_context_stack.clear();
    }
    return owned;
}

// Without the driver lock: releasing a module synchronizes the device and removes files.
void finish_context_destroy(CUcontext ctx, const std::vector<CUmodule>& owned) {
    for (CUmodule module : owned) release_module(module);
    delete ctx;
}

}  // namespace

extern "C" {

int cumetalDriverRuntimeActivatePrimaryContext(int device) {
    if (device != 0) return 0;
    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.initialized = true;
    CUctx_st* primary = primary_context_locked(state);
    if (primary == nullptr) return 0;
    // As CUDA's runtime does, the runtime API keeps its reference: releases of driver retains do not destroy it.
    state.runtime_holds_primary = true;
    if (g_current_context == nullptr) {
        g_current_context = primary;
    }
    return 1;
}

CUresult cuInit(unsigned int flags) {
    if (flags != 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    const CUresult status = map_cuda_error(cudaInit(0));
    if (status != CUDA_SUCCESS) {
        return status;
    }

    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.initialized = true;
    return CUDA_SUCCESS;
}

// Driver-API entry-point table. NVIDIA's libcuda answers this with a
// versioned symbol table; CuMetal exports each entry point once, under its
// unversioned name, with the CUDA 12 ABI. The lookup therefore resolves
// against this library's own exported symbols, so a new driver function
// becomes reachable through cuGetProcAddress the moment it is exported and
// the table cannot drift from the real surface. The per-thread-default-stream
// flag has no distinct entry points here: CuMetal's null stream already
// follows the per-thread policy set at build time.
//
// Two exported functions, as in NVIDIA's libcuda: `cuGetProcAddress_v2` is
// the CUDA 12 form with symbolStatus, and the unsuffixed `cuGetProcAddress`
// keeps the original CUDA 11.3 4-argument ABI, so a caller that dlsyms the
// plain name and calls it with four arguments never has a garbage fifth
// argument dereferenced. cuda.h maps source-level calls to `_v2`.
extern "C" CUresult cuGetProcAddress(const char* symbol, void** pfn, int cudaVersion,
                                     uint64_t flags);
extern "C" CUresult cuGraphInstantiate(CUgraphExec* phGraphExec, CUgraph hGraph,
                                       CUgraphNode* phErrorNode, char* logBuffer,
                                       size_t bufferSize);

CUresult cuGetProcAddress_v2(const char* symbol, void** pfn, int cudaVersion,
                             uint64_t /*flags*/, CUdriverProcAddressQueryResult* symbolStatus) {
    if (symbolStatus != nullptr) *symbolStatus = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    if (symbol == nullptr || pfn == nullptr || cudaVersion < 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *pfn = nullptr;
    static void* const self_handle = [] {
        Dl_info info{};
        if (dladdr(reinterpret_cast<const void*>(&cuGetProcAddress_v2), &info) == 0 ||
            info.dli_fname == nullptr) {
            return static_cast<void*>(nullptr);
        }
        return dlopen(info.dli_fname, RTLD_NOW | RTLD_NOLOAD);
    }();
    if (self_handle == nullptr) return CUDA_ERROR_NOT_FOUND;
    // CUDA rejects names that are not driver entry points before looking at
    // the version. Only the exported `cu*` surface is reachable here.
    if (std::strncmp(symbol, "cu", 2) != 0 || symbol[2] < 'A' || symbol[2] > 'Z') {
        return CUDA_ERROR_NOT_FOUND;
    }
    // Names whose ABI changed at CUDA 12.0 and that CuMetal implements in
    // both forms: a caller asking with cudaVersion >= 12000 expects the
    // PFN_*_v12000 signature, an older one the previous form. Every other
    // versioned name is an alias of one implementation.
    struct VersionedName {
        const char* name;
        void* before_12000;
        void* from_12000;
    };
    const VersionedName versioned[] = {
        {"cuGetProcAddress", reinterpret_cast<void*>(&cuGetProcAddress),
         reinterpret_cast<void*>(&cuGetProcAddress_v2)},
        {"cuGraphInstantiate", reinterpret_cast<void*>(&cuGraphInstantiate),
         reinterpret_cast<void*>(&cuGraphInstantiateWithFlags)},
    };
    for (const VersionedName& entry : versioned) {
        if (std::strcmp(symbol, entry.name) != 0) continue;
        *pfn = cudaVersion >= 12000 ? entry.from_12000 : entry.before_12000;
        if (symbolStatus != nullptr) *symbolStatus = CU_GET_PROC_ADDRESS_SUCCESS;
        return CUDA_SUCCESS;
    }
    void* resolved = dlsym(self_handle, symbol);
    if (resolved == nullptr) return CUDA_ERROR_NOT_FOUND;
    *pfn = resolved;
    if (symbolStatus != nullptr) *symbolStatus = CU_GET_PROC_ADDRESS_SUCCESS;
    return CUDA_SUCCESS;
}

CUresult cuGetProcAddress(const char* symbol, void** pfn, int cudaVersion, uint64_t flags) {
    return cuGetProcAddress_v2(symbol, pfn, cudaVersion, flags, nullptr);
}

CUresult cuDriverGetVersion(int* driverVersion) {
    if (driverVersion == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    *driverVersion = kCudaCompatVersion;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetCount(int* count) {
    if (count == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.initialized) {
        return CUDA_ERROR_NOT_INITIALIZED;
    }

    *count = 1;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGet(CUdevice* device, int ordinal) {
    if (device == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.initialized) {
        return CUDA_ERROR_NOT_INITIALIZED;
    }

    if (ordinal != 0) {
        return CUDA_ERROR_INVALID_DEVICE;
    }

    *device = 0;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetName(char* name, int len, CUdevice dev) {
    if (name == nullptr || len <= 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    DriverState& state = driver_state();
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (!state.initialized) {
            return CUDA_ERROR_NOT_INITIALIZED;
        }
    }

    if (dev != 0) {
        return CUDA_ERROR_INVALID_DEVICE;
    }

    cudaDeviceProp prop{};
    const cudaError_t status = cudaGetDeviceProperties(&prop, dev);
    if (status != cudaSuccess) {
        return map_cuda_error(status);
    }

    std::strncpy(name, prop.name, static_cast<std::size_t>(len - 1));
    name[len - 1] = '\0';
    return CUDA_SUCCESS;
}

CUresult cuDeviceTotalMem(size_t* bytes, CUdevice dev) {
    if (bytes == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    DriverState& state = driver_state();
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (!state.initialized) {
            return CUDA_ERROR_NOT_INITIALIZED;
        }
    }

    if (dev != 0) {
        return CUDA_ERROR_INVALID_DEVICE;
    }

    cudaDeviceProp prop{};
    const cudaError_t status = cudaGetDeviceProperties(&prop, dev);
    if (status != cudaSuccess) {
        return map_cuda_error(status);
    }

    *bytes = prop.totalGlobalMem;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetAttribute(int* pi, CUdevice_attribute attrib, CUdevice dev) {
    if (pi == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    DriverState& state = driver_state();
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (!state.initialized) {
            return CUDA_ERROR_NOT_INITIALIZED;
        }
    }

    if (dev != 0) {
        return CUDA_ERROR_INVALID_DEVICE;
    }

    cudaDeviceProp prop{};
    const cudaError_t status = cudaGetDeviceProperties(&prop, dev);
    if (status != cudaSuccess) {
        return map_cuda_error(status);
    }

    switch (attrib) {
        case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK:
            *pi = prop.maxThreadsPerBlock;
            break;
        case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X:
            *pi = prop.maxThreadsDim[0];
            break;
        case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y:
            *pi = prop.maxThreadsDim[1];
            break;
        case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z:
            *pi = prop.maxThreadsDim[2];
            break;
        case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X:
            *pi = prop.maxGridSize[0];
            break;
        case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y:
            *pi = prop.maxGridSize[1];
            break;
        case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z:
            *pi = prop.maxGridSize[2];
            break;
        case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK:
            *pi = static_cast<int>(prop.sharedMemPerBlock);
            break;
        // Past Metal's threadgroup limit a kernel's shared memory spills to
        // device memory, up to the opt-in ceiling the runtime reports.
        case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN:
            *pi = static_cast<int>(prop.sharedMemPerBlockOptin);
            break;
        // Apple Silicon exposes no PCI enumeration. A host asking for the PCI
        // triple is building a device identity or comparing two ordinals, and
        // both work against a stable synthetic triple; failing the query would
        // take out otherwise fine device-setup code.
        case CU_DEVICE_ATTRIBUTE_PCI_BUS_ID:
        case CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID:
        case CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID:
            *pi = 0;
            break;
        case CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED:
            *pi = 1;  // cuMemAllocAsync / cudaMemPool* are implemented
            break;
        case CU_DEVICE_ATTRIBUTE_WARP_SIZE:
            *pi = prop.warpSize;
            break;
        case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT:
            *pi = prop.multiProcessorCount;
            break;
        case CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK:
            *pi = 65536;
            break;
        case CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR:
            *pi = prop.regsPerMultiprocessor;
            break;
        case CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR:
            *pi = prop.maxBlocksPerMultiProcessor;
            break;
        case CU_DEVICE_ATTRIBUTE_CLOCK_RATE:
            *pi = 1296000;  // kHz — conservative estimate for M-series GPU
            break;
        case CU_DEVICE_ATTRIBUTE_GPU_OVERLAP:
            *pi = 1;  // Metal supports async compute + copy overlap
            break;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR:
            *pi = 8;  // Ampere-equivalent feature set (spec §6.8)
            break;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR:
            *pi = 0;  // Ampere-equivalent feature set (spec §6.8)
            break;
        case CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING:
        case CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY:
        case CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED:
        case CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED:
            *pi = 1;
            break;
        case CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS:
            // 0: sharing an address space is not the promise this attribute
            // makes. See cudaDeviceProp::concurrentManagedAccess in
            // runtime/rt/cuda_runtime.cpp for why Metal cannot honour it.
            *pi = 0;
            break;
        default:
            return CUDA_ERROR_INVALID_VALUE;
    }

    return CUDA_SUCCESS;
}

CUresult cuCtxCreate(CUcontext* pctx, unsigned int flags, CUdevice dev) {
    if (pctx == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (!valid_context_flags(flags)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (dev != 0) {
        return CUDA_ERROR_INVALID_DEVICE;
    }

    DriverState& state = driver_state();
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (!state.initialized) {
            return CUDA_ERROR_NOT_INITIALIZED;
        }
    }

    auto* context = new (std::nothrow) CUctx_st{};
    if (context == nullptr) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    context->device = dev;
    context->flags = flags;

    {
        std::lock_guard<std::mutex> lock(state.mutex);
        state.contexts.insert(context);
        if (g_current_context == nullptr) {
            g_current_context = context;
        }
    }

    *pctx = context;
    return CUDA_SUCCESS;
}

CUresult cuCtxDestroy(CUcontext ctx) {
    if (ctx == nullptr) {
        return CUDA_ERROR_INVALID_CONTEXT;
    }

    DriverState& state = driver_state();
    std::vector<CUmodule> owned;
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (state.contexts.find(ctx) == state.contexts.end()) {
            return CUDA_ERROR_INVALID_CONTEXT;
        }
        owned = detach_context_locked(state, ctx);
    }
    finish_context_destroy(ctx, owned);
    return CUDA_SUCCESS;
}

CUresult cuCtxSetCurrent(CUcontext ctx) {
    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.initialized) {
        return CUDA_ERROR_NOT_INITIALIZED;
    }

    if (ctx != nullptr && state.contexts.find(ctx) == state.contexts.end()) {
        return CUDA_ERROR_INVALID_CONTEXT;
    }

    g_current_context = ctx;
    return CUDA_SUCCESS;
}

CUresult cuCtxGetCurrent(CUcontext* pctx) {
    if (pctx == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.initialized) {
        return CUDA_ERROR_NOT_INITIALIZED;
    }

    *pctx = has_current_context_locked(state) ? g_current_context : nullptr;
    return CUDA_SUCCESS;
}

CUresult cuCtxPushCurrent(CUcontext ctx) {
    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.initialized) {
        return CUDA_ERROR_NOT_INITIALIZED;
    }
    if (ctx == nullptr || state.contexts.find(ctx) == state.contexts.end()) {
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    g_context_stack.push_back(g_current_context);
    g_current_context = ctx;
    return CUDA_SUCCESS;
}

CUresult cuCtxPopCurrent(CUcontext* pctx) {
    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.initialized) {
        return CUDA_ERROR_NOT_INITIALIZED;
    }
    if (!has_current_context_locked(state)) {
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    if (pctx != nullptr) {
        *pctx = g_current_context;
    }
    g_current_context = g_context_stack.empty() ? nullptr : g_context_stack.back();
    if (!g_context_stack.empty()) {
        g_context_stack.pop_back();
    }
    return CUDA_SUCCESS;
}

// The primary context: one per device, shared with the runtime API and counted, as in CUDA. A retain makes it current
// when the calling thread has none, as CuMetal's retain always did.
CUresult cuDevicePrimaryCtxRetain(CUcontext* pctx, CUdevice dev) {
    if (pctx == nullptr) return CUDA_ERROR_INVALID_VALUE;
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.initialized) return CUDA_ERROR_NOT_INITIALIZED;
    CUctx_st* primary = primary_context_locked(state);
    if (primary == nullptr) return CUDA_ERROR_OUT_OF_MEMORY;
    ++state.primary_retains;
    if (g_current_context == nullptr) g_current_context = primary;
    *pctx = primary;
    return CUDA_SUCCESS;
}

// The last release destroys the primary context, unless the runtime API holds it. It never destroys another context
// for being current, and a release without a retain does nothing.
CUresult cuDevicePrimaryCtxRelease(CUdevice dev) {
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    DriverState& state = driver_state();
    CUcontext primary = nullptr;
    std::vector<CUmodule> owned;
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (state.primary_retains == 0 || --state.primary_retains != 0 || state.runtime_holds_primary ||
            state.runtime_primary_context == nullptr) {
            return CUDA_SUCCESS;
        }
        primary = state.runtime_primary_context;
        owned = detach_context_locked(state, primary);
    }
    finish_context_destroy(primary, owned);
    return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxGetState(CUdevice dev, unsigned int* flags, int* active) {
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (flags != nullptr) *flags = state.primary_ctx_flags;
    if (active != nullptr) *active = state.runtime_primary_context != nullptr ? 1 : 0;
    return CUDA_SUCCESS;
}

CUresult cuDevicePrimaryCtxSetFlags(CUdevice dev, unsigned int flags) {
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.primary_ctx_flags = flags;
    return CUDA_SUCCESS;
}

// Destroys the primary context, and what it owns, whatever its count: a later retain gets a new one, and releases of
// earlier retains do nothing (CUDA keeps them safe after a reset).
CUresult cuDevicePrimaryCtxReset(CUdevice dev) {
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    DriverState& state = driver_state();
    CUcontext primary = nullptr;
    std::vector<CUmodule> owned;
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        primary = state.runtime_primary_context;
        if (primary == nullptr) return CUDA_SUCCESS;
        owned = detach_context_locked(state, primary);
    }
    finish_context_destroy(primary, owned);
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetUuid(CUuuid* uuid, CUdevice dev) {
    if (uuid == nullptr) return CUDA_ERROR_INVALID_VALUE;
    if (dev != 0) return CUDA_ERROR_INVALID_DEVICE;
    // Return a deterministic fixed UUID for the single Apple Silicon device.
    // Bytes: "CuMetal1" prefix + zeros + version byte 1.
    static const unsigned char kUuid[16] = {
        0x43, 0x75, 0x4d, 0x65, 0x74, 0x61, 0x6c, 0x31,  // "CuMetal1"
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01
    };
    for (int i = 0; i < 16; ++i) uuid->bytes[i] = kUuid[i];
    return CUDA_SUCCESS;
}

CUresult cuCtxGetDevice(CUdevice* device) {
    if (device == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.initialized) {
        return CUDA_ERROR_NOT_INITIALIZED;
    }
    if (!has_current_context_locked(state)) {
        return CUDA_ERROR_INVALID_CONTEXT;
    }

    *device = g_current_context->device;
    return CUDA_SUCCESS;
}

CUresult cuCtxGetFlags(unsigned int* flags) {
    if (flags == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.initialized) {
        return CUDA_ERROR_NOT_INITIALIZED;
    }
    if (!has_current_context_locked(state)) {
        return CUDA_ERROR_INVALID_CONTEXT;
    }

    *flags = g_current_context->flags;
    return CUDA_SUCCESS;
}

CUresult cuCtxSetFlags(unsigned int flags) {
    if (!valid_context_flags(flags)) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.initialized) {
        return CUDA_ERROR_NOT_INITIALIZED;
    }
    if (!has_current_context_locked(state)) {
        return CUDA_ERROR_INVALID_CONTEXT;
    }

    g_current_context->flags = flags;
    return CUDA_SUCCESS;
}

CUresult cuCtxSynchronize(void) {
    DriverState& state = driver_state();
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (!state.initialized) {
            return CUDA_ERROR_NOT_INITIALIZED;
        }
        if (!has_current_context_locked(state)) {
            return CUDA_ERROR_INVALID_CONTEXT;
        }
    }

    return map_cuda_error(cudaDeviceSynchronize());
}

CUresult cuStreamCreate(CUstream* phStream, unsigned int flags) {
    if (flags != CU_STREAM_DEFAULT && flags != CU_STREAM_NON_BLOCKING) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaStreamCreateWithFlags(reinterpret_cast<cudaStream_t*>(phStream), flags));
}

CUresult cuStreamDestroy(CUstream hStream) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaStreamDestroy(reinterpret_cast<cudaStream_t>(hStream)));
}

CUresult cuStreamSynchronize(CUstream hStream) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(hStream)));
}

CUresult cuStreamQuery(CUstream hStream) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaStreamQuery(reinterpret_cast<cudaStream_t>(hStream)));
}

// Stream getters — Metal has no stream priority; both return 0.
CUresult cuStreamGetPriority(CUstream /*hStream*/, int* priority) {
    if (priority == nullptr) return CUDA_ERROR_INVALID_VALUE;
    *priority = 0;
    return CUDA_SUCCESS;
}

CUresult cuStreamGetFlags(CUstream hStream, unsigned int* flags) {
    if (flags == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(
        cudaStreamGetFlags(reinterpret_cast<cudaStream_t>(hStream), flags));
}

CUresult cuStreamGetCtx(CUstream /*hStream*/, CUcontext* pctx) {
    if (pctx == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    // Every CuMetal stream belongs to the single device's current context;
    // the driver does not track per-stream contexts separately.
    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.initialized) {
        return CUDA_ERROR_NOT_INITIALIZED;
    }
    if (!has_current_context_locked(state)) {
        return CUDA_ERROR_INVALID_CONTEXT;
    }
    *pctx = g_current_context;
    return CUDA_SUCCESS;
}

CUresult cuStreamAddCallback(CUstream hStream,
                             CUstreamCallback callback,
                             void* userData,
                             unsigned int flags) {
    if (callback == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }

    auto* payload = new (std::nothrow) DriverStreamCallbackPayload{};
    if (payload == nullptr) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    payload->stream = hStream;
    payload->callback = callback;
    payload->user_data = userData;

    const cudaError_t status = cudaStreamAddCallback(reinterpret_cast<cudaStream_t>(hStream),
                                                     driver_stream_callback_bridge,
                                                     payload,
                                                     flags);
    if (status != cudaSuccess) {
        delete payload;
        return map_cuda_error(status);
    }

    return CUDA_SUCCESS;
}

CUresult cuStreamWaitEvent(CUstream hStream, CUevent hEvent, unsigned int flags) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(hStream),
                                              reinterpret_cast<cudaEvent_t>(hEvent),
                                              flags));
}

CUresult cuLaunchHostFunc(CUstream hStream, CUhostFn fn, void* userData) {
    if (fn == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    // Wrap CUhostFn as a stream callback.
    struct Payload {
        CUhostFn fn;
        void* userData;
    };
    auto* payload = new Payload{fn, userData};
    auto wrapper = [](cudaStream_t, cudaError_t, void* arg) {
        auto* p = static_cast<Payload*>(arg);
        p->fn(p->userData);
        delete p;
    };
    cudaError_t status = cudaStreamAddCallback(reinterpret_cast<cudaStream_t>(hStream),
                                               wrapper, payload, 0);
    if (status != cudaSuccess) {
        delete payload;
        return map_cuda_error(status);
    }
    return CUDA_SUCCESS;
}

CUresult cuEventCreate(CUevent* phEvent, unsigned int flags) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaEventCreateWithFlags(reinterpret_cast<cudaEvent_t*>(phEvent), flags));
}

CUresult cuEventDestroy(CUevent hEvent) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaEventDestroy(reinterpret_cast<cudaEvent_t>(hEvent)));
}

CUresult cuEventRecord(CUevent hEvent, CUstream hStream) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaEventRecord(reinterpret_cast<cudaEvent_t>(hEvent),
                                          reinterpret_cast<cudaStream_t>(hStream)));
}

CUresult cuEventRecordWithFlags(CUevent hEvent, CUstream hStream, unsigned int flags) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaEventRecordWithFlags(reinterpret_cast<cudaEvent_t>(hEvent),
                                                   reinterpret_cast<cudaStream_t>(hStream),
                                                   flags));
}

CUresult cuEventSynchronize(CUevent hEvent) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(hEvent)));
}

CUresult cuEventQuery(CUevent hEvent) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaEventQuery(reinterpret_cast<cudaEvent_t>(hEvent)));
}

CUresult cuEventElapsedTime(float* pMilliseconds, CUevent hStart, CUevent hEnd) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaEventElapsedTime(pMilliseconds,
                                               reinterpret_cast<cudaEvent_t>(hStart),
                                               reinterpret_cast<cudaEvent_t>(hEnd)));
}

// Module-owned storage for a promoted device global: allocated on first use,
// seeded with the compiler-recorded initializer, and shared by every kernel in
// the module that references the same symbol.
CUresult ensure_module_global_storage(CUmod_st* module,
                                      const DriverGlobalSymbol& symbol,
                                      void** out_storage) {
    DriverState& state = driver_state();
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        const auto existing = module->global_storage.find(symbol.name);
        if (existing != module->global_storage.end()) {
            if (existing->second.second != symbol.size) {
                return CUDA_ERROR_INVALID_VALUE;
            }
            *out_storage = existing->second.first;
            return CUDA_SUCCESS;
        }
    }

    void* storage = nullptr;
    if (cudaMalloc(&storage, symbol.size) != cudaSuccess || storage == nullptr) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    // CUDA zero-initializes a `__device__` variable with no initializer; an
    // initialized one starts at its source value.
    const cudaError_t seeded =
        symbol.initializer.size() == symbol.size
            ? cudaMemcpy(storage, symbol.initializer.data(), symbol.size,
                         cudaMemcpyHostToDevice)
            : cudaMemset(storage, 0, symbol.size);
    if (seeded != cudaSuccess) {
        cudaFree(storage);
        return map_cuda_error(seeded);
    }

    void* surplus = nullptr;
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        const auto [entry, inserted] = module->global_storage.emplace(
            symbol.name, std::make_pair(storage, symbol.size));
        // Another thread may have won the race; keep one allocation per symbol.
        if (!inserted) surplus = storage;
        *out_storage = entry->second.first;
    }
    if (surplus != nullptr) cudaFree(surplus);
    return CUDA_SUCCESS;
}

// cuModuleGetGlobal — global device variable lookup. A promoted module global
// has module-owned storage, so the address and size are real; anything the
// compiler did not record stays NOT_FOUND.
CUresult cuModuleGetGlobal(CUdeviceptr* dptr, size_t* bytes,
                            CUmodule hmod, const char* name) {
    if (name == nullptr) return CUDA_ERROR_INVALID_VALUE;
    if (dptr)  *dptr  = 0;
    if (bytes) *bytes = 0;
    if (hmod == nullptr) return CUDA_ERROR_INVALID_VALUE;
    {
        DriverState& state = driver_state();
        std::lock_guard<std::mutex> lock(state.mutex);
        if (!is_valid_module_locked(state, hmod)) {
            return CUDA_ERROR_INVALID_VALUE;
        }
    }
    const auto resolve = [&](const DriverGlobalSymbol& symbol) -> CUresult {
        void* storage = nullptr;
        const CUresult ready = ensure_module_global_storage(hmod, symbol, &storage);
        if (ready != CUDA_SUCCESS) return ready;
        if (dptr) {
            *dptr = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(storage));
        }
        if (bytes) *bytes = symbol.size;
        return CUDA_SUCCESS;
    };
    const auto lookup = [&](const std::string& owner) -> CUresult {
        AbiRecords records;
        std::string why;
        // A prebuilt metallib may have no sidecar, and then holds no global. One that has a sidecar the driver
        // cannot read has globals that it cannot find, which is not the same as there being none.
        const SidecarStatus status = module_abi(hmod, owner, &records, &why);
        if (status == SidecarStatus::kInvalid) {
            std::fprintf(stderr, "cumetal: cuModuleGetGlobal cannot read the ABI sidecar of %s: %s\n", owner.c_str(),
                         why.c_str());
            return CUDA_ERROR_INVALID_IMAGE;
        }
        if (records != nullptr) {
            for (const SidecarKernel& kernel : *records) {
                for (const DriverGlobalSymbol& symbol : kernel.globals) {
                    if (symbol.name == name) return resolve(symbol);
                }
            }
        }
        return CUDA_ERROR_NOT_FOUND;
    };
    // A global is part of the module, not of whichever kernels the caller has
    // looked up so far: search every kernel block the compiler recorded.
    if (const CUresult found = lookup(hmod->metallib_path); found != CUDA_ERROR_NOT_FOUND) return found;
    for (const auto& [entry, path] : hmod->entry_metallibs) {
        (void)entry;
        if (path == hmod->metallib_path) continue;
        if (const CUresult found = lookup(path); found != CUDA_ERROR_NOT_FOUND) return found;
    }
    return CUDA_ERROR_NOT_FOUND;
}

CUresult cuModuleLoad(CUmodule* module, const char* fname) {
    if (module == nullptr || fname == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    DriverState& state = driver_state();
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (!state.initialized) {
            return CUDA_ERROR_NOT_INITIALIZED;
        }
        if (!has_current_context_locked(state)) {
            return CUDA_ERROR_INVALID_CONTEXT;
        }
    }

    return create_module_from_path(fname, /*owns_path=*/false, module);
}

struct CUlinkState_st {
    std::vector<char> image;
    bool has_input = false;
};

CUresult cuLinkCreate(unsigned int /*numOptions*/, CUjit_option* /*options*/,
                      void** /*optionValues*/, CUlinkState* stateOut) {
    if (stateOut == nullptr) return CUDA_ERROR_INVALID_VALUE;
    *stateOut = new (std::nothrow) CUlinkState_st();
    return *stateOut != nullptr ? CUDA_SUCCESS : CUDA_ERROR_OUT_OF_MEMORY;
}

CUresult cuLinkAddData(CUlinkState state, CUjitInputType type, void* data, size_t size,
                       const char* /*name*/, unsigned int /*numOptions*/,
                       CUjit_option* /*options*/, void** /*optionValues*/) {
    if (state == nullptr || data == nullptr || size == 0) return CUDA_ERROR_INVALID_VALUE;
    if (type != CU_JIT_INPUT_CUBIN && type != CU_JIT_INPUT_PTX &&
        type != CU_JIT_INPUT_FATBINARY) {
        // Relocatable objects, archives and NVVM IR need a device linker.
        return type >= CU_JIT_NUM_INPUT_TYPES ? CUDA_ERROR_INVALID_VALUE
                                              : CUDA_ERROR_NOT_SUPPORTED;
    }
    // Resolving symbols across two images is the linker's job; refuse rather
    // than hand back only one of them.
    if (state->has_input) return CUDA_ERROR_NOT_SUPPORTED;
    const char* bytes = static_cast<const char*>(data);
    state->image.assign(bytes, bytes + size);
    // PTX is text and cuModuleLoadData reads it as a C string.
    if (type == CU_JIT_INPUT_PTX && state->image.back() != '\0') state->image.push_back('\0');
    state->has_input = true;
    return CUDA_SUCCESS;
}

CUresult cuLinkAddFile(CUlinkState state, CUjitInputType type, const char* path,
                       unsigned int numOptions, CUjit_option* options, void** optionValues) {
    if (state == nullptr || path == nullptr) return CUDA_ERROR_INVALID_VALUE;
    std::ifstream file(path, std::ios::binary);
    if (!file) return CUDA_ERROR_FILE_NOT_FOUND;
    std::vector<char> bytes((std::istreambuf_iterator<char>(file)),
                            std::istreambuf_iterator<char>());
    if (bytes.empty()) return CUDA_ERROR_INVALID_IMAGE;
    return cuLinkAddData(state, type, bytes.data(), bytes.size(), path, numOptions, options,
                         optionValues);
}

CUresult cuLinkComplete(CUlinkState state, void** cubinOut, size_t* sizeOut) {
    if (state == nullptr || cubinOut == nullptr) return CUDA_ERROR_INVALID_VALUE;
    if (!state->has_input) return CUDA_ERROR_INVALID_VALUE;
    *cubinOut = state->image.data();
    if (sizeOut != nullptr) *sizeOut = state->image.size();
    return CUDA_SUCCESS;
}

CUresult cuLinkDestroy(CUlinkState state) {
    if (state == nullptr) return CUDA_ERROR_INVALID_HANDLE;
    delete state;
    return CUDA_SUCCESS;
}

CUresult cuModuleLoadData(CUmodule* module, const void* image) {
    if (module == nullptr || image == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    DriverState& state = driver_state();
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (!state.initialized) {
            return CUDA_ERROR_NOT_INITIALIZED;
        }
        if (!has_current_context_locked(state)) {
            return CUDA_ERROR_INVALID_CONTEXT;
        }
    }

    // A CuMetal module image carries the metallib together with the ABI sidecar
    // cumetalc produced for it. Stage both, so the launch binds arguments from
    // recorded metadata rather than guessing at a NULL terminator.
    cumetal::cache::ModuleImageParts parts;
    if (cumetal::cache::parse_module_image(image, kMaxImageBytes, &parts)) {
        const std::string_view sidecar(reinterpret_cast<const char*>(parts.sidecar), parts.sidecar_size);
        std::vector<SidecarKernel> kernels;
        std::string why;
        std::istringstream abi{std::string(sidecar)};
        if (parse_abi_records(abi, &kernels, &why) != SidecarStatus::kValid) {
            std::fprintf(stderr, "cumetal: the ABI sidecar of a module image is invalid: %s\n", why.c_str());
            return CUDA_ERROR_INVALID_IMAGE;
        }
        std::filesystem::path cache_path;
        std::string cache_error;
        if (!cumetal::cache::stage_metallib_bytes(parts.metallib, parts.metallib_size,
                                                  &cache_path, &cache_error, sidecar)) {
            std::fprintf(stderr, "cumetal: cannot stage module image and ABI sidecar: %s\n", cache_error.c_str());
            return CUDA_ERROR_UNKNOWN;
        }
        std::map<std::string, AbiRecords> image_abi;
        image_abi.emplace(cache_path.string(), std::make_shared<const std::vector<SidecarKernel>>(std::move(kernels)));
        return create_module_from_path(cache_path.string(), /*owns_path=*/false, module, std::move(image_abi));
    }

    std::string ptx_text;
    if (parse_ptx_image(image, &ptx_text)) {
        std::string compiled_metallib_path;
        std::map<std::string, std::string> entry_metallibs;
        PtxJitFailure failure;
        if (emit_ptx_to_temp_metallib(ptx_text, &compiled_metallib_path, &failure, &entry_metallibs)) {
            const auto parsed = cumetal::ptx::parse_ptx(ptx_text);
            std::map<std::string, AbiRecords> abi;
            CUresult load_status = read_jit_abi(compiled_metallib_path, entry_metallibs, &abi);
            if (load_status == CUDA_SUCCESS) {
                load_status = create_module_from_path(compiled_metallib_path, true, module, std::move(abi),
                                                      parsed.ok ? &parsed.module : nullptr, entry_metallibs);
            }
            if (load_status != CUDA_SUCCESS) {
                std::error_code ec;
                std::filesystem::remove(compiled_metallib_path, ec);
                std::filesystem::remove(compiled_metallib_path + ".cumetal-abi", ec);
                for (const auto& [name, path] : entry_metallibs) {
                    (void)name;
                    std::filesystem::remove(path, ec);
                    std::filesystem::remove(path + ".cumetal-abi", ec);
                }
                return load_status;
            }
            return load_status;
        }
        if (failure.toolchain_missing) {
            return CUDA_ERROR_JIT_COMPILER_NOT_FOUND;
        }
        // The reason was printed where it was found: this is no compile failure of the module's code.
        if (failure.unsupported_abi) return CUDA_ERROR_INVALID_PTX;
        if (failure.io_error) return CUDA_ERROR_UNKNOWN;
        // The image is PTX, so no metallib parse below can accept it; CUDA
        // reports a PTX module the JIT cannot compile as CUDA_ERROR_INVALID_PTX.
        // Strict typed selection has already printed the typed reason.
        const char* backend_env = std::getenv("CUMETAL_PTX_BACKEND");
        if (backend_env == nullptr || std::string(backend_env) != "cumetal-ir") {
            std::fprintf(stderr,
                         "cumetal: PTX module could not be compiled for the Apple GPU "
                         "(set CUMETAL_DEBUG_ERRORS=1 for the lowering diagnostic)\n");
        }
        return CUDA_ERROR_INVALID_PTX;
    }

    std::size_t size = 0;
    if (parse_metallib_size(image, &size)) {
        std::filesystem::path cache_path;
        if (cumetal::cache::stage_metallib_bytes(image, size, &cache_path, nullptr)) {
            return create_module_from_path(cache_path.string(), /*owns_path=*/false, module);
        }

        std::string staged_path;
        if (!stage_module_image_to_tempfile(image, size, &staged_path)) {
            return CUDA_ERROR_UNKNOWN;
        }

        const CUresult load_status = create_module_from_path(staged_path, /*owns_path=*/true, module);
        if (load_status != CUDA_SUCCESS) {
            std::error_code ec;
            std::filesystem::remove(staged_path, ec);
        }
        return load_status;
    }

    std::string image_path;
    if (parse_metallib_path_image(image, &image_path)) {
        return create_module_from_path(image_path, /*owns_path=*/false, module);
    }

    return CUDA_ERROR_INVALID_IMAGE;
}

CUresult cuModuleLoadDataEx(CUmodule* module,
                            const void* image,
                            unsigned int numOptions,
                            void* options,
                            void* optionValues) {
    if ((numOptions > 0) && (options == nullptr || optionValues == nullptr)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    return cuModuleLoadData(module, image);
}

CUresult cuModuleUnload(CUmodule module) {
    if (module == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }

    DriverState& state = driver_state();
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (!is_valid_module_locked(state, module)) {
            return CUDA_ERROR_INVALID_VALUE;
        }

        detach_module_locked(state, module);
    }
    release_module(module);
    return CUDA_SUCCESS;
}

CUresult cuModuleGetFunction(CUfunction* hfunc, CUmodule hmod, const char* name) {
    if (hfunc == nullptr || hmod == nullptr || name == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    DriverState& state = driver_state();
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (!state.initialized) {
            return CUDA_ERROR_NOT_INITIALIZED;
        }
        if (!has_current_context_locked(state)) {
            return CUDA_ERROR_INVALID_CONTEXT;
        }
        if (!is_valid_module_locked(state, hmod)) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        if (hmod->entry_names_known &&
            std::find(hmod->entry_names.begin(), hmod->entry_names.end(), name) ==
                hmod->entry_names.end()) {
            return CUDA_ERROR_NOT_FOUND;
        }
    }

    auto* function = new (std::nothrow) CUfunc_st{};
    if (function == nullptr) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    function->module = hmod;
    function->kernel_name = name;
    {
        const auto entry = hmod->entry_metallibs.find(function->kernel_name);
        function->metallib_path = entry != hmod->entry_metallibs.end()
                                      ? entry->second
                                      : hmod->metallib_path;
    }
    if (const CUresult abi = load_function_argument_count(function); abi != CUDA_SUCCESS) {
        delete function;
        return abi;
    }

    {
        std::lock_guard<std::mutex> lock(state.mutex);
        hmod->functions.push_back(function);
        state.functions.insert(function);
    }

    *hfunc = function;
    return CUDA_SUCCESS;
}

CUresult cuLaunchKernelEx(const CUlaunchConfig* config, CUfunction f, void** kernelParams,
                          void** extra) {
    if (config == nullptr || (config->numAttrs != 0 && config->attrs == nullptr)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    for (unsigned int i = 0; i < config->numAttrs; ++i) {
        if (config->attrs[i].id != CU_LAUNCH_ATTRIBUTE_IGNORE) return CUDA_ERROR_NOT_SUPPORTED;
    }
    return cuLaunchKernel(f, config->gridDimX, config->gridDimY, config->gridDimZ,
                          config->blockDimX, config->blockDimY, config->blockDimZ,
                          config->sharedMemBytes, config->hStream, kernelParams, extra);
}

CUresult cuLaunchKernel(CUfunction f,
                        unsigned int gridDimX,
                        unsigned int gridDimY,
                        unsigned int gridDimZ,
                        unsigned int blockDimX,
                        unsigned int blockDimY,
                        unsigned int blockDimZ,
                        unsigned int sharedMemBytes,
                        CUstream hStream,
                        void** kernelParams,
                        void** extra) {
    if (f == nullptr || gridDimX == 0 || gridDimY == 0 || gridDimZ == 0 || blockDimX == 0 ||
        blockDimY == 0 || blockDimZ == 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (kernelParams != nullptr && extra != nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    DriverState& state = driver_state();
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        if (!state.initialized) {
            return CUDA_ERROR_NOT_INITIALIZED;
        }
        if (!has_current_context_locked(state)) {
            return CUDA_ERROR_INVALID_CONTEXT;
        }
        if (!is_valid_function_locked(state, f)) {
            return CUDA_ERROR_INVALID_VALUE;
        }
    }

    std::vector<void*> launch_params;
    std::vector<CUdeviceptr> packed_arg_values;
    std::vector<cumetalKernelArgInfo_t> arg_info;

    if (extra != nullptr) {
        void* packed_buffer = nullptr;
        std::size_t packed_size = 0;
        bool have_buffer = false;
        bool have_size = false;

        for (std::size_t i = 0;;) {
            void* key = extra[i++];
            if (key == CU_LAUNCH_PARAM_END) {
                break;
            }
            if (key == CU_LAUNCH_PARAM_BUFFER_POINTER) {
                if (extra[i] == nullptr) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
                packed_buffer = extra[i++];
                have_buffer = true;
                continue;
            }
            if (key == CU_LAUNCH_PARAM_BUFFER_SIZE) {
                if (extra[i] == nullptr) {
                    return CUDA_ERROR_INVALID_VALUE;
                }
                packed_size = *reinterpret_cast<const std::size_t*>(extra[i]);
                have_size = true;
                ++i;
                continue;
            }
            return CUDA_ERROR_INVALID_VALUE;
        }

        if (!have_buffer || !have_size || (packed_size % sizeof(CUdeviceptr) != 0)) {
            return CUDA_ERROR_INVALID_VALUE;
        }

        const std::size_t arg_count = packed_size / sizeof(CUdeviceptr);
        if (arg_count > 31) {
            return CUDA_ERROR_INVALID_VALUE;
        }

        const auto* packed_args = static_cast<const CUdeviceptr*>(packed_buffer);
        packed_arg_values.assign(packed_args, packed_args + arg_count);
        launch_params.reserve(arg_count);
        arg_info.reserve(arg_count);
        for (std::size_t i = 0; i < packed_arg_values.size(); ++i) {
            launch_params.push_back(&packed_arg_values[i]);
            if (is_runtime_device_pointer_word(packed_arg_values[i])) {
                arg_info.push_back(cumetalKernelArgInfo_t{
                    .kind = CUMETAL_ARG_BUFFER,
                    .size_bytes = 0,
                });
            } else {
                const std::uint32_t scalar_size =
                    (packed_arg_values[i] <= 0xFFFFFFFFull) ? 4u : 8u;
                arg_info.push_back(cumetalKernelArgInfo_t{
                    .kind = CUMETAL_ARG_BYTES,
                    .size_bytes = scalar_size,
                });
            }
        }
    } else if (kernelParams != nullptr) {
        std::size_t arg_count = 0;
        if (f->has_argument_count) {
            arg_count = f->argument_count;
        } else {
            // Legacy/prebuilt metallibs do not yet carry CuMetal's ABI
            // metadata. Preserve their existing compatibility path; all
            // source-recompiled modules use the exact metadata count above.
            //
            // CUDA does not require kernelParams to be NULL-terminated, so this
            // scan can run off the end of the caller's array and read whatever
            // follows. Say so: a kernel that reaches here and then misbehaves is
            // almost always missing its .cumetal-abi sidecar.
            cumetal::warn_once(
                "driver_launch_without_abi_metadata",
                "cuLaunchKernel is guessing the argument count by scanning "
                "kernelParams for a NULL terminator, which CUDA does not "
                "guarantee. The metallib has no .cumetal-abi sidecar.");
            for (; arg_count < 31; ++arg_count) {
                if (kernelParams[arg_count] == nullptr) {
                    break;
                }
            }
            if (arg_count == 31 && kernelParams[31] != nullptr) {
                return CUDA_ERROR_INVALID_VALUE;
            }
        }

        launch_params.reserve(arg_count);
        arg_info.reserve(arg_count);
        for (std::size_t i = 0; i < arg_count; ++i) {
            if (reinterpret_cast<std::uintptr_t>(kernelParams[i]) < 4096) {
                std::fprintf(stderr,
                             "CuMetal Driver API: kernel '%s' argument %zu of %zu has invalid address %p\n",
                             f->kernel_name.c_str(), i, arg_count, kernelParams[i]);
                return CUDA_ERROR_INVALID_VALUE;
            }
            launch_params.push_back(kernelParams[i]);
            std::uintptr_t value = 0;
            std::memcpy(&value, kernelParams[i], sizeof(value));
            const bool is_pointer = is_runtime_device_pointer_word(value);
            if (f->argument_info.size() == arg_count) {
                arg_info.push_back(f->argument_info[i]);
            } else {
                arg_info.push_back(cumetalKernelArgInfo_t{
                    .kind = is_pointer ? CUMETAL_ARG_BUFFER : CUMETAL_ARG_BYTES,
                    .size_bytes = is_pointer ? 0u : (value <= 0xFFFFFFFFull ? 4u : 8u),
                });
            }
        }
    }

    // Hidden promoted-global buffers follow the caller's arguments in the same
    // declaration order the compiler bound them in. The module owns them, so
    // the allocation is made once and reused: that is what makes a device
    // global keep its value from one launch to the next.
    std::vector<std::uintptr_t> global_words;
    if (!f->global_symbols.empty()) {
        global_words.reserve(f->global_symbols.size());
        launch_params.reserve(launch_params.size() + f->global_symbols.size());
        arg_info.reserve(arg_info.size() + f->global_symbols.size());
        if (arg_info.size() + f->global_symbols.size() > 31) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        for (const DriverGlobalSymbol& symbol : f->global_symbols) {
            void* storage = nullptr;
            const CUresult ready =
                ensure_module_global_storage(f->module, symbol, &storage);
            if (ready != CUDA_SUCCESS) return ready;
            global_words.push_back(reinterpret_cast<std::uintptr_t>(storage));
        }
        for (std::uintptr_t& word : global_words) {
            launch_params.push_back(&word);
            arg_info.push_back(cumetalKernelArgInfo_t{
                .kind = CUMETAL_ARG_BUFFER,
                .size_bytes = 0,
            });
        }
    }

    const cumetalKernel_t kernel{
        .metallib_path = f->metallib_path.c_str(),
        .kernel_name = f->kernel_name.c_str(),
        .arg_count = static_cast<std::uint32_t>(arg_info.size()),
        .arg_info = arg_info.empty() ? nullptr : arg_info.data(),
    };

    const cudaError_t status = cudaLaunchKernel(&kernel,
                                                dim3(gridDimX, gridDimY, gridDimZ),
                                                dim3(blockDimX, blockDimY, blockDimZ),
                                                launch_params.empty() ? nullptr : launch_params.data(),
                                                sharedMemBytes,
                                                reinterpret_cast<cudaStream_t>(hStream));
    return map_cuda_error(status);
}

CUresult cuMemAlloc(CUdeviceptr* dptr, size_t bytesize) {
    if (dptr == nullptr || bytesize == 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }

    void* allocated = nullptr;
    const cudaError_t status = cudaMalloc(&allocated, bytesize);
    if (status != cudaSuccess) {
        return map_cuda_error(status);
    }

    *dptr = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(allocated));
    return CUDA_SUCCESS;
}

CUresult cuMemAllocManaged(CUdeviceptr* dptr, size_t bytesize, unsigned int flags) {
    if (dptr == nullptr || bytesize == 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }

    void* allocated = nullptr;
    const cudaError_t status = cudaMallocManaged(&allocated, bytesize, flags);
    if (status != cudaSuccess) {
        return map_cuda_error(status);
    }

    *dptr = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(allocated));
    return CUDA_SUCCESS;
}

CUresult cuMemFree(CUdeviceptr dptr) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    {
        DriverState& state = driver_state();
        std::lock_guard<std::mutex> lock(state.mutex);
        if (state.vmm_reservations.contains(dptr)) {
            // VMM allocations have a distinct unmap/address-free lifecycle.
            return CUDA_ERROR_INVALID_VALUE;
        }
    }
    return map_cuda_error(cudaFree(reinterpret_cast<void*>(static_cast<std::uintptr_t>(dptr))));
}

CUresult cuMemGetAllocationGranularity(
    size_t* granularity, const CUmemAllocationProp* prop,
    CUmemAllocationGranularity_flags option) {
    if (granularity == nullptr || prop == nullptr ||
        (option != CU_MEM_ALLOC_GRANULARITY_MINIMUM &&
         option != CU_MEM_ALLOC_GRANULARITY_RECOMMENDED)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) return ready;
    if (!valid_vmm_prop(*prop)) return CUDA_ERROR_INVALID_VALUE;
    *granularity = kDriverVmmGranularity;
    return CUDA_SUCCESS;
}

CUresult cuMemAddressReserve(CUdeviceptr* ptr, size_t size, size_t alignment,
                             CUdeviceptr addr, unsigned long long flags) {
    if (ptr == nullptr || size == 0 || size % kDriverVmmGranularity != 0 ||
        (alignment != 0 &&
         (!is_power_of_two(alignment) || alignment < kDriverVmmGranularity)) ||
        addr != 0 || flags != 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) return ready;

    void* allocation = nullptr;
    const cudaError_t status = cudaMalloc(&allocation, size);
    if (status != cudaSuccess) return map_cuda_error(status);
    const CUdeviceptr device_ptr =
        static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(allocation));
    {
        DriverState& state = driver_state();
        std::lock_guard<std::mutex> lock(state.mutex);
        state.vmm_reservations.emplace(
            device_ptr, DriverState::VmmReservationRecord{.size = size});
    }
    *ptr = device_ptr;
    return CUDA_SUCCESS;
}

CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size) {
    if (ptr == 0 || size == 0) return CUDA_ERROR_INVALID_VALUE;
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) return ready;

    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    const auto found = state.vmm_reservations.find(ptr);
    if (found == state.vmm_reservations.end() || found->second.size != size ||
        found->second.mapped) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const cudaError_t status =
        cudaFree(reinterpret_cast<void*>(static_cast<std::uintptr_t>(ptr)));
    if (status != cudaSuccess) return map_cuda_error(status);
    state.vmm_reservations.erase(found);
    return CUDA_SUCCESS;
}

CUresult cuMemCreate(CUmemGenericAllocationHandle* handle, size_t size,
                     const CUmemAllocationProp* prop,
                     unsigned long long flags) {
    if (handle == nullptr || prop == nullptr || size == 0 ||
        size % kDriverVmmGranularity != 0 || flags != 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) return ready;
    if (!valid_vmm_prop(*prop)) return CUDA_ERROR_INVALID_VALUE;

    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    CUmemGenericAllocationHandle candidate = state.next_vmm_handle++;
    if (candidate == 0) candidate = state.next_vmm_handle++;
    state.vmm_handles.emplace(
        candidate, DriverState::VmmHandleRecord{.size = size, .prop = *prop});
    *handle = candidate;
    return CUDA_SUCCESS;
}

CUresult cuMemRelease(CUmemGenericAllocationHandle handle) {
    if (handle == 0) return CUDA_ERROR_INVALID_VALUE;
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) return ready;
    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    return state.vmm_handles.erase(handle) == 1 ? CUDA_SUCCESS
                                                : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuMemGetAllocationPropertiesFromHandle(
    CUmemAllocationProp* prop, CUmemGenericAllocationHandle handle) {
    if (prop == nullptr || handle == 0) return CUDA_ERROR_INVALID_VALUE;
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) return ready;
    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    const auto found = state.vmm_handles.find(handle);
    if (found == state.vmm_handles.end()) return CUDA_ERROR_INVALID_VALUE;
    *prop = found->second.prop;
    return CUDA_SUCCESS;
}

CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset,
                  CUmemGenericAllocationHandle handle,
                  unsigned long long flags) {
    if (ptr == 0 || size == 0 || offset != 0 || handle == 0 || flags != 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) return ready;
    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    const auto reservation = state.vmm_reservations.find(ptr);
    const auto allocation = state.vmm_handles.find(handle);
    if (reservation == state.vmm_reservations.end() ||
        allocation == state.vmm_handles.end() || reservation->second.mapped ||
        reservation->second.size != size || allocation->second.size != size) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    reservation->second.mapped = true;
    reservation->second.access_enabled = false;
    reservation->second.mapped_prop = allocation->second.prop;
    return CUDA_SUCCESS;
}

CUresult cuMemUnmap(CUdeviceptr ptr, size_t size) {
    if (ptr == 0 || size == 0) return CUDA_ERROR_INVALID_VALUE;
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) return ready;
    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    const auto found = state.vmm_reservations.find(ptr);
    if (found == state.vmm_reservations.end() || found->second.size != size ||
        !found->second.mapped) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    found->second.mapped = false;
    found->second.access_enabled = false;
    return CUDA_SUCCESS;
}

CUresult cuMemSetAccess(CUdeviceptr ptr, size_t size,
                        const CUmemAccessDesc* desc, size_t count) {
    if (ptr == 0 || size == 0 || desc == nullptr || count != 1 ||
        desc[0].location.type != CU_MEM_LOCATION_TYPE_DEVICE ||
        desc[0].location.id != 0 ||
        (desc[0].flags != CU_MEM_ACCESS_FLAGS_PROT_READ &&
         desc[0].flags != CU_MEM_ACCESS_FLAGS_PROT_READWRITE)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) return ready;
    DriverState& state = driver_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    const auto found = state.vmm_reservations.find(ptr);
    if (found == state.vmm_reservations.end() || found->second.size != size ||
        !found->second.mapped) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    found->second.access_enabled = true;
    return CUDA_SUCCESS;
}

CUresult cuMemAllocHost(void** pp, size_t bytesize) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaHostAlloc(pp, bytesize, cudaHostAllocDefault));
}

CUresult cuMemHostAlloc(void** pp, size_t bytesize, unsigned int flags) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaHostAlloc(pp, bytesize, flags));
}

CUresult cuMemHostGetDevicePointer(CUdeviceptr* pdptr, void* p, unsigned int flags) {
    if (pdptr == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }

    void* device_ptr = nullptr;
    const cudaError_t status = cudaHostGetDevicePointer(&device_ptr, p, flags);
    if (status != cudaSuccess) {
        return map_cuda_error(status);
    }

    *pdptr = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(device_ptr));
    return CUDA_SUCCESS;
}

CUresult cuMemHostGetFlags(unsigned int* pFlags, void* p) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaHostGetFlags(pFlags, p));
}

CUresult cuMemFreeHost(void* p) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaFreeHost(p));
}

CUresult cuMemcpyHtoD(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaMemcpy(reinterpret_cast<void*>(static_cast<std::uintptr_t>(dstDevice)),
                                     srcHost,
                                     ByteCount,
                                     cudaMemcpyHostToDevice));
}

CUresult cuMemcpyDtoH(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaMemcpy(dstHost,
                                     reinterpret_cast<void*>(static_cast<std::uintptr_t>(srcDevice)),
                                     ByteCount,
                                     cudaMemcpyDeviceToHost));
}

CUresult cuMemcpyDtoD(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaMemcpy(reinterpret_cast<void*>(static_cast<std::uintptr_t>(dstDevice)),
                                     reinterpret_cast<void*>(static_cast<std::uintptr_t>(srcDevice)),
                                     ByteCount,
                                     cudaMemcpyDeviceToDevice));
}

CUresult cuMemcpyHtoDAsync(CUdeviceptr dstDevice,
                           const void* srcHost,
                           size_t ByteCount,
                           CUstream hStream) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaMemcpyAsync(reinterpret_cast<void*>(static_cast<std::uintptr_t>(dstDevice)),
                                          srcHost,
                                          ByteCount,
                                          cudaMemcpyHostToDevice,
                                          reinterpret_cast<cudaStream_t>(hStream)));
}

CUresult cuMemcpyDtoHAsync(void* dstHost,
                           CUdeviceptr srcDevice,
                           size_t ByteCount,
                           CUstream hStream) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaMemcpyAsync(dstHost,
                                          reinterpret_cast<void*>(static_cast<std::uintptr_t>(srcDevice)),
                                          ByteCount,
                                          cudaMemcpyDeviceToHost,
                                          reinterpret_cast<cudaStream_t>(hStream)));
}

CUresult cuMemcpyDtoDAsync(CUdeviceptr dstDevice,
                           CUdeviceptr srcDevice,
                           size_t ByteCount,
                           CUstream hStream) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaMemcpyAsync(reinterpret_cast<void*>(static_cast<std::uintptr_t>(dstDevice)),
                                          reinterpret_cast<void*>(static_cast<std::uintptr_t>(srcDevice)),
                                          ByteCount,
                                          cudaMemcpyDeviceToDevice,
                                          reinterpret_cast<cudaStream_t>(hStream)));
}

// cuMemcpyAsync — generic async D2D copy (direction inferred; on UMA, same as D2D).
CUresult cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src, size_t byteCount, CUstream hStream) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) return ready;
    return map_cuda_error(cudaMemcpyAsync(
        reinterpret_cast<void*>(static_cast<std::uintptr_t>(dst)),
        reinterpret_cast<const void*>(static_cast<std::uintptr_t>(src)),
        byteCount, cudaMemcpyDefault,
        reinterpret_cast<cudaStream_t>(hStream)));
}

// cuMemcpyPeer / cuMemcpyPeerAsync — single GPU on Apple Silicon; same as D2D copy.
CUresult cuMemcpyPeer(CUdeviceptr dstDevice, CUcontext /*dstContext*/,
                      CUdeviceptr srcDevice, CUcontext /*srcContext*/,
                      size_t ByteCount) {
    return cuMemcpyDtoD(dstDevice, srcDevice, ByteCount);
}

CUresult cuMemcpyPeerAsync(CUdeviceptr dstDevice, CUcontext /*dstContext*/,
                            CUdeviceptr srcDevice, CUcontext /*srcContext*/,
                            size_t ByteCount, CUstream hStream) {
    return cuMemcpyDtoDAsync(dstDevice, srcDevice, ByteCount, hStream);
}

namespace {

struct ResolvedMemcpy3D {
    const char* src_base = nullptr;
    char* dst_base = nullptr;
    size_t src_pitch = 0;
    size_t dst_pitch = 0;
    size_t src_height = 0;
    size_t dst_height = 0;
    CUDA_MEMCPY3D copy{};
};

CUresult resolve_memcpy3d(const CUDA_MEMCPY3D* pCopy, ResolvedMemcpy3D* out) {
    if (pCopy == nullptr) return CUDA_ERROR_INVALID_VALUE;
    out->copy = *pCopy;
    out->src_pitch = pCopy->srcPitch ? pCopy->srcPitch : pCopy->WidthInBytes;
    out->dst_pitch = pCopy->dstPitch ? pCopy->dstPitch : pCopy->WidthInBytes;
    out->src_height = pCopy->srcHeight ? pCopy->srcHeight : pCopy->Height;
    out->dst_height = pCopy->dstHeight ? pCopy->dstHeight : pCopy->Height;
    if (pCopy->WidthInBytes == 0 || pCopy->Height == 0 || pCopy->Depth == 0) return CUDA_SUCCESS;
    const size_t src_span =
        (pCopy->srcZ + pCopy->Depth - 1) * out->src_pitch * out->src_height +
        (pCopy->srcY + pCopy->Height - 1) * out->src_pitch + pCopy->srcXInBytes + pCopy->WidthInBytes;
    const size_t dst_span =
        (pCopy->dstZ + pCopy->Depth - 1) * out->dst_pitch * out->dst_height +
        (pCopy->dstY + pCopy->Height - 1) * out->dst_pitch + pCopy->dstXInBytes + pCopy->WidthInBytes;
    out->src_base =
        (pCopy->srcMemoryType == CU_MEMORYTYPE_HOST)
            ? static_cast<const char*>(pCopy->srcHost)
            : static_cast<const char*>(cumetalRuntimeGetHostPointer(
                  reinterpret_cast<const void*>(static_cast<std::uintptr_t>(pCopy->srcDevice)),
                  src_span));
    out->dst_base =
        (pCopy->dstMemoryType == CU_MEMORYTYPE_HOST)
            ? static_cast<char*>(pCopy->dstHost)
            : static_cast<char*>(cumetalRuntimeGetHostPointer(
                  reinterpret_cast<const void*>(static_cast<std::uintptr_t>(pCopy->dstDevice)),
                  dst_span));
    if (out->src_base == nullptr || out->dst_base == nullptr) return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

void perform_memcpy3d(const ResolvedMemcpy3D& resolved) {
    const CUDA_MEMCPY3D& copy = resolved.copy;
    if (copy.WidthInBytes == 0 || copy.Height == 0 || copy.Depth == 0) return;
    for (size_t z = 0; z < copy.Depth; ++z) {
        const size_t sz_off = (copy.srcZ + z) * resolved.src_pitch * resolved.src_height;
        const size_t dz_off = (copy.dstZ + z) * resolved.dst_pitch * resolved.dst_height;
        for (size_t y = 0; y < copy.Height; ++y) {
            const char* src_row =
                resolved.src_base + sz_off + (copy.srcY + y) * resolved.src_pitch + copy.srcXInBytes;
            char* dst_row =
                resolved.dst_base + dz_off + (copy.dstY + y) * resolved.dst_pitch + copy.dstXInBytes;
            std::memcpy(dst_row, src_row, copy.WidthInBytes);
        }
    }
}

}  // namespace

CUresult cuMemcpy3D(const CUDA_MEMCPY3D* pCopy) {
    if (pCopy == nullptr) return CUDA_ERROR_INVALID_VALUE;
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) return ready;
    ResolvedMemcpy3D resolved;
    const CUresult status = resolve_memcpy3d(pCopy, &resolved);
    if (status != CUDA_SUCCESS) return status;
    perform_memcpy3d(resolved);
    return CUDA_SUCCESS;
}

// The host-func callback runs on a worker thread with no current context, so
// the operands are resolved here rather than by re-entering cuMemcpy3D there.
CUresult cuMemcpy3DAsync(const CUDA_MEMCPY3D* pCopy, CUstream hStream) {
    if (pCopy == nullptr) return CUDA_ERROR_INVALID_VALUE;
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) return ready;
    if (pCopy->WidthInBytes == 0 || pCopy->Height == 0 || pCopy->Depth == 0) {
        return CUDA_SUCCESS;
    }
    if ((pCopy->srcMemoryType == CU_MEMORYTYPE_HOST && pCopy->srcHost == nullptr) ||
        (pCopy->srcMemoryType == CU_MEMORYTYPE_DEVICE && pCopy->srcDevice == 0) ||
        (pCopy->dstMemoryType == CU_MEMORYTYPE_HOST && pCopy->dstHost == nullptr) ||
        (pCopy->dstMemoryType == CU_MEMORYTYPE_DEVICE && pCopy->dstDevice == 0)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    auto* payload = new (std::nothrow) ResolvedMemcpy3D;
    if (payload == nullptr) return CUDA_ERROR_OUT_OF_MEMORY;
    const CUresult status = resolve_memcpy3d(pCopy, payload);
    if (status != CUDA_SUCCESS) {
        delete payload;
        return status;
    }
    const cudaError_t launched = cudaLaunchHostFunc(
        reinterpret_cast<cudaStream_t>(hStream),
        +[](void* raw) {
            std::unique_ptr<ResolvedMemcpy3D> owned(static_cast<ResolvedMemcpy3D*>(raw));
            perform_memcpy3d(*owned);
        },
        payload);
    if (launched != cudaSuccess) delete payload;
    return map_cuda_error(launched);
}

namespace {

// Resolve a 2D copy operand to a host-visible byte pointer. Device memory is
// unified on Apple Silicon, so the tracked host mapping is the copy target.
const char* memcpy2d_source(const CUDA_MEMCPY2D& copy, size_t span) {
    switch (copy.srcMemoryType) {
        case CU_MEMORYTYPE_HOST:
            return static_cast<const char*>(copy.srcHost);
        case CU_MEMORYTYPE_DEVICE:
        case CU_MEMORYTYPE_UNIFIED:
            return static_cast<const char*>(cumetalRuntimeGetHostPointer(
                reinterpret_cast<const void*>(static_cast<std::uintptr_t>(copy.srcDevice)), span));
        default:
            return nullptr;
    }
}

char* memcpy2d_destination(const CUDA_MEMCPY2D& copy, size_t span) {
    switch (copy.dstMemoryType) {
        case CU_MEMORYTYPE_HOST:
            return static_cast<char*>(copy.dstHost);
        case CU_MEMORYTYPE_DEVICE:
        case CU_MEMORYTYPE_UNIFIED:
            return static_cast<char*>(cumetalRuntimeGetHostPointer(
                reinterpret_cast<const void*>(static_cast<std::uintptr_t>(copy.dstDevice)), span));
        default:
            return nullptr;
    }
}

CUresult validate_memcpy2d(const CUDA_MEMCPY2D* pCopy) {
    if (pCopy == nullptr) return CUDA_ERROR_INVALID_VALUE;
    if (pCopy->srcMemoryType == CU_MEMORYTYPE_ARRAY ||
        pCopy->dstMemoryType == CU_MEMORYTYPE_ARRAY) {
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    const size_t src_pitch = pCopy->srcPitch ? pCopy->srcPitch : pCopy->WidthInBytes;
    const size_t dst_pitch = pCopy->dstPitch ? pCopy->dstPitch : pCopy->WidthInBytes;
    if (pCopy->WidthInBytes > src_pitch || pCopy->WidthInBytes > dst_pitch) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    return CUDA_SUCCESS;
}

}  // namespace

namespace {

struct ResolvedMemcpy2D {
    const char* src_base = nullptr;
    char* dst_base = nullptr;
    size_t src_pitch = 0;
    size_t dst_pitch = 0;
    CUDA_MEMCPY2D copy{};
};

// Host-func callbacks run on a worker thread that holds no current CUDA
// context, so the operands must be resolved before the copy is enqueued.
CUresult resolve_memcpy2d(const CUDA_MEMCPY2D* pCopy, ResolvedMemcpy2D* out) {
    const CUresult valid = validate_memcpy2d(pCopy);
    if (valid != CUDA_SUCCESS) return valid;
    out->copy = *pCopy;
    out->src_pitch = pCopy->srcPitch ? pCopy->srcPitch : pCopy->WidthInBytes;
    out->dst_pitch = pCopy->dstPitch ? pCopy->dstPitch : pCopy->WidthInBytes;
    if (pCopy->WidthInBytes == 0 || pCopy->Height == 0) return CUDA_SUCCESS;
    const size_t src_span =
        (pCopy->srcY + pCopy->Height - 1) * out->src_pitch + pCopy->srcXInBytes + pCopy->WidthInBytes;
    const size_t dst_span =
        (pCopy->dstY + pCopy->Height - 1) * out->dst_pitch + pCopy->dstXInBytes + pCopy->WidthInBytes;
    out->src_base = memcpy2d_source(*pCopy, src_span);
    out->dst_base = memcpy2d_destination(*pCopy, dst_span);
    if (out->src_base == nullptr || out->dst_base == nullptr) return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

// A host-typed operand that the allocation table does not know is pageable
// memory: ordinary malloc/stack storage the caller controls.
bool memcpy2d_touches_pageable_host(const CUDA_MEMCPY2D& copy) {
    const bool src_pageable = copy.srcMemoryType == CU_MEMORYTYPE_HOST &&
                              copy.srcHost != nullptr &&
                              cumetalRuntimeIsDevicePointer(copy.srcHost) == 0;
    const bool dst_pageable = copy.dstMemoryType == CU_MEMORYTYPE_HOST &&
                              copy.dstHost != nullptr &&
                              cumetalRuntimeIsDevicePointer(copy.dstHost) == 0;
    return src_pageable || dst_pageable;
}

void perform_memcpy2d(const ResolvedMemcpy2D& resolved) {
    const CUDA_MEMCPY2D& copy = resolved.copy;
    if (copy.WidthInBytes == 0 || copy.Height == 0) return;
    for (size_t y = 0; y < copy.Height; ++y) {
        const char* src_row =
            resolved.src_base + (copy.srcY + y) * resolved.src_pitch + copy.srcXInBytes;
        char* dst_row = resolved.dst_base + (copy.dstY + y) * resolved.dst_pitch + copy.dstXInBytes;
        std::memmove(dst_row, src_row, copy.WidthInBytes);
    }
}

}  // namespace

CUresult cuMemcpy2D(const CUDA_MEMCPY2D* pCopy) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) return ready;
    ResolvedMemcpy2D resolved;
    const CUresult status = resolve_memcpy2d(pCopy, &resolved);
    if (status != CUDA_SUCCESS) return status;
    perform_memcpy2d(resolved);
    return CUDA_SUCCESS;
}

CUresult cuMemcpy2DAsync(const CUDA_MEMCPY2D* pCopy, CUstream hStream) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) return ready;
    auto* payload = new (std::nothrow) ResolvedMemcpy2D;
    if (payload == nullptr) return CUDA_ERROR_OUT_OF_MEMORY;
    const CUresult status = resolve_memcpy2d(pCopy, payload);
    if (status != CUDA_SUCCESS) {
        delete payload;
        return status;
    }
    if (payload->copy.WidthInBytes == 0 || payload->copy.Height == 0) {
        delete payload;
        return CUDA_SUCCESS;
    }
    // CUDA's pageable-memory contract: a copy with a pageable host end is
    // synchronous with respect to the host, because the caller may free or
    // reuse that memory as soon as the call returns. Keep the copy stream-
    // ordered by enqueueing it, then wait for it when either end is pageable.
    // Pinned (tracked) host memory and device memory stay asynchronous.
    const bool pageable = memcpy2d_touches_pageable_host(payload->copy);
    const cudaError_t launched = cudaLaunchHostFunc(
        reinterpret_cast<cudaStream_t>(hStream),
        +[](void* raw) {
            std::unique_ptr<ResolvedMemcpy2D> owned(static_cast<ResolvedMemcpy2D*>(raw));
            perform_memcpy2d(*owned);
        },
        payload);
    if (launched != cudaSuccess) {
        delete payload;
        return map_cuda_error(launched);
    }
    if (pageable) {
        return cuStreamSynchronize(hStream);
    }
    return CUDA_SUCCESS;
}

CUresult cuMemcpyBatchAsync(CUdeviceptr* dsts, CUdeviceptr* srcs, size_t* sizes, size_t count,
                            CUmemcpyAttributes* attrs, size_t* attrsIdxs, size_t numAttrs,
                            size_t* failIdx, CUstream hStream) {
    if (failIdx != nullptr) *failIdx = SIZE_MAX;
    if (count == 0) return CUDA_SUCCESS;
    if (dsts == nullptr || srcs == nullptr || sizes == nullptr) return CUDA_ERROR_INVALID_VALUE;
    // CUDA requires the attribute index list to start at copy 0 and be
    // ascending; the attributes themselves are hints on unified memory.
    if (numAttrs != 0) {
        if (attrs == nullptr || attrsIdxs == nullptr || attrsIdxs[0] != 0) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        for (size_t i = 1; i < numAttrs; ++i) {
            if (attrsIdxs[i] <= attrsIdxs[i - 1] || attrsIdxs[i] >= count) {
                return CUDA_ERROR_INVALID_VALUE;
            }
        }
        for (size_t i = 0; i < numAttrs; ++i) {
            if (attrs[i].srcAccessOrder == CU_MEMCPY_SRC_ACCESS_ORDER_INVALID) {
                return CUDA_ERROR_INVALID_VALUE;
            }
        }
    }
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) return ready;
    for (size_t i = 0; i < count; ++i) {
        const cudaError_t status = cudaMemcpyAsync(
            reinterpret_cast<void*>(static_cast<std::uintptr_t>(dsts[i])),
            reinterpret_cast<const void*>(static_cast<std::uintptr_t>(srcs[i])),
            sizes[i], cudaMemcpyDefault, reinterpret_cast<cudaStream_t>(hStream));
        if (status != cudaSuccess) {
            if (failIdx != nullptr) *failIdx = i;
            return map_cuda_error(status);
        }
    }
    return CUDA_SUCCESS;
}

CUresult cuMemGetInfo(size_t* freeBytes, size_t* totalBytes) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaMemGetInfo(freeBytes, totalBytes));
}

CUresult cuMemsetD8(CUdeviceptr dstDevice, unsigned char uc, size_t N) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaMemset(reinterpret_cast<void*>(static_cast<std::uintptr_t>(dstDevice)),
                                     static_cast<int>(uc),
                                     N));
}

CUresult cuMemsetD8Async(CUdeviceptr dstDevice, unsigned char uc, size_t N, CUstream hStream) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cudaMemsetAsync(reinterpret_cast<void*>(static_cast<std::uintptr_t>(dstDevice)),
                                          static_cast<int>(uc),
                                          N,
                                          reinterpret_cast<cudaStream_t>(hStream)));
}

CUresult cuGetErrorName(CUresult error, const char** pStr) {
    if (pStr == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    switch (error) {
        case CUDA_SUCCESS:
            *pStr = "CUDA_SUCCESS";
            break;
        case CUDA_ERROR_INVALID_VALUE:
            *pStr = "CUDA_ERROR_INVALID_VALUE";
            break;
        case CUDA_ERROR_OUT_OF_MEMORY:
            *pStr = "CUDA_ERROR_OUT_OF_MEMORY";
            break;
        case CUDA_ERROR_NOT_INITIALIZED:
            *pStr = "CUDA_ERROR_NOT_INITIALIZED";
            break;
        case CUDA_ERROR_DEVICES_UNAVAILABLE:
            *pStr = "CUDA_ERROR_DEVICES_UNAVAILABLE";
            break;
        case CUDA_ERROR_INVALID_DEVICE:
            *pStr = "CUDA_ERROR_INVALID_DEVICE";
            break;
        case CUDA_ERROR_INVALID_IMAGE:
            *pStr = "CUDA_ERROR_INVALID_IMAGE";
            break;
        case CUDA_ERROR_INVALID_CONTEXT:
            *pStr = "CUDA_ERROR_INVALID_CONTEXT";
            break;
        case CUDA_ERROR_NO_BINARY_FOR_GPU:
            *pStr = "CUDA_ERROR_NO_BINARY_FOR_GPU";
            break;
        case CUDA_ERROR_INVALID_PTX:
            *pStr = "CUDA_ERROR_INVALID_PTX";
            break;
        case CUDA_ERROR_JIT_COMPILER_NOT_FOUND:
            *pStr = "CUDA_ERROR_JIT_COMPILER_NOT_FOUND";
            break;
        case CUDA_ERROR_FILE_NOT_FOUND:
            *pStr = "CUDA_ERROR_FILE_NOT_FOUND";
            break;
        case CUDA_ERROR_NOT_FOUND:
            *pStr = "CUDA_ERROR_NOT_FOUND";
            break;
        case CUDA_ERROR_NOT_READY:
            *pStr = "CUDA_ERROR_NOT_READY";
            break;
        case CUDA_ERROR_ILLEGAL_ADDRESS:
            *pStr = "CUDA_ERROR_ILLEGAL_ADDRESS";
            break;
        case CUDA_ERROR_LAUNCH_TIMEOUT:
            *pStr = "CUDA_ERROR_LAUNCH_TIMEOUT";
            break;
        case CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED:
            *pStr = "CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED";
            break;
        case CUDA_ERROR_PEER_ACCESS_NOT_ENABLED:
            *pStr = "CUDA_ERROR_PEER_ACCESS_NOT_ENABLED";
            break;
        case CUDA_ERROR_DEINITIALIZED:
            *pStr = "CUDA_ERROR_DEINITIALIZED";
            break;
        case CUDA_ERROR_NO_DEVICE:
            *pStr = "CUDA_ERROR_NO_DEVICE";
            break;
        case CUDA_ERROR_INVALID_HANDLE:
            *pStr = "CUDA_ERROR_INVALID_HANDLE";
            break;
        case CUDA_ERROR_LAUNCH_FAILED:
            *pStr = "CUDA_ERROR_LAUNCH_FAILED";
            break;
        case CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES:
            *pStr = "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES";
            break;
        case CUDA_ERROR_ASSERT:
            *pStr = "CUDA_ERROR_ASSERT";
            break;
        case CUDA_ERROR_NOT_PERMITTED:
            *pStr = "CUDA_ERROR_NOT_PERMITTED";
            break;
        case CUDA_ERROR_NOT_SUPPORTED:
            *pStr = "CUDA_ERROR_NOT_SUPPORTED";
            break;
        case CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE:
            *pStr = "CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE";
            break;
        case CUDA_ERROR_UNKNOWN:
            *pStr = "CUDA_ERROR_UNKNOWN";
            break;
        default:
            *pStr = "CUDA_ERROR_UNKNOWN";
            break;
    }
    return CUDA_SUCCESS;
}

CUresult cuGetErrorString(CUresult error, const char** pStr) {
    return cuGetErrorName(error, pStr);
}

CUresult cuProfilerStart(void) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return CUDA_SUCCESS;
}

CUresult cuProfilerStop(void) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return CUDA_SUCCESS;
}

// Stream with priority — priority ignored; Metal has no priority queue.
CUresult cuStreamCreateWithPriority(CUstream* phStream, unsigned int flags, int /*priority*/) {
    return cuStreamCreate(phStream, flags);
}

// Priority range — Metal has no stream priority; both bounds are 0.
CUresult cuCtxGetStreamPriorityRange(int* leastPriority, int* greatestPriority) {
    if (leastPriority) *leastPriority = 0;
    if (greatestPriority) *greatestPriority = 0;
    return CUDA_SUCCESS;
}

// Cooperative launches share the runtime's device-wide sense-reversing
// barrier and its conservative resident-set bound (four threadgroups), so a
// waiting group cannot starve an undispatched one.
CUresult cuLaunchCooperativeKernel(CUfunction f,
                                    unsigned int gridDimX, unsigned int gridDimY,
                                    unsigned int gridDimZ, unsigned int blockDimX,
                                    unsigned int blockDimY, unsigned int blockDimZ,
                                    unsigned int sharedMemBytes, CUstream hStream,
                                    void** kernelParams) {
    const std::uint64_t block_count =
        static_cast<std::uint64_t>(gridDimX) * gridDimY * gridDimZ;
    if (block_count == 0 || block_count > 4) {
        return CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES;
    }
    return cuLaunchKernel(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
                          sharedMemBytes, hStream, kernelParams, nullptr);
}

// 16/32-bit and pitched memsets share the runtime's element fill, so the
// synchronous forms are ordered after prior device work like cuMemsetD8 and
// the *Async forms are ordered on their stream (and captured into graphs).
namespace {
CUresult memset_elements(CUdeviceptr dst, size_t pitch, unsigned int value, size_t element_size,
                         size_t width, size_t height, CUstream stream, bool synchronous) {
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) {
        return ready;
    }
    return map_cuda_error(cumetalRuntimeMemsetElements(
        reinterpret_cast<void*>(static_cast<std::uintptr_t>(dst)), pitch, value, element_size,
        width, height, reinterpret_cast<cudaStream_t>(stream), synchronous ? 1 : 0));
}
}  // namespace

CUresult cuMemsetD16(CUdeviceptr dstDevice, unsigned short us, size_t N) {
    return memset_elements(dstDevice, N * sizeof(unsigned short), us, sizeof(unsigned short), N, 1,
                           nullptr, true);
}

CUresult cuMemsetD32(CUdeviceptr dstDevice, unsigned int ui, size_t N) {
    return memset_elements(dstDevice, N * sizeof(unsigned int), ui, sizeof(unsigned int), N, 1,
                           nullptr, true);
}

CUresult cuMemsetD16Async(CUdeviceptr dstDevice, unsigned short us, size_t N, CUstream hStream) {
    return memset_elements(dstDevice, N * sizeof(unsigned short), us, sizeof(unsigned short), N, 1,
                           hStream, false);
}

CUresult cuMemsetD32Async(CUdeviceptr dstDevice, unsigned int ui, size_t N, CUstream hStream) {
    return memset_elements(dstDevice, N * sizeof(unsigned int), ui, sizeof(unsigned int), N, 1,
                           hStream, false);
}

// 2D strided memset — fills Width elements per row for Height rows (pitch stride).
CUresult cuMemsetD2D8(CUdeviceptr dstDevice, size_t dstPitch,
                       unsigned char uc, size_t Width, size_t Height) {
    return memset_elements(dstDevice, dstPitch, uc, 1, Width, Height, nullptr, true);
}

CUresult cuMemsetD2D16(CUdeviceptr dstDevice, size_t dstPitch,
                        unsigned short us, size_t Width, size_t Height) {
    return memset_elements(dstDevice, dstPitch, us, sizeof(unsigned short), Width, Height, nullptr,
                           true);
}

CUresult cuMemsetD2D32(CUdeviceptr dstDevice, size_t dstPitch,
                        unsigned int ui, size_t Width, size_t Height) {
    return memset_elements(dstDevice, dstPitch, ui, sizeof(unsigned int), Width, Height, nullptr,
                           true);
}

CUresult cuMemsetD2D8Async(CUdeviceptr d, size_t p, unsigned char uc,
                            size_t W, size_t H, CUstream s) {
    return memset_elements(d, p, uc, 1, W, H, s, false);
}

CUresult cuMemsetD2D16Async(CUdeviceptr d, size_t p, unsigned short us,
                             size_t W, size_t H, CUstream s) {
    return memset_elements(d, p, us, sizeof(unsigned short), W, H, s, false);
}

CUresult cuMemsetD2D32Async(CUdeviceptr d, size_t p, unsigned int ui,
                             size_t W, size_t H, CUstream s) {
    return memset_elements(d, p, ui, sizeof(unsigned int), W, H, s, false);
}

// cuMemGetAddressRange — returns the base address and size of the allocation
// that contains dptr.
CUresult cuMemGetAddressRange(CUdeviceptr* pbase, size_t* psize, CUdeviceptr dptr) {
    if (pbase == nullptr && psize == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) return ready;
    void* base = nullptr;
    size_t sz = 0;
    const void* raw = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(dptr));
    if (!cumetalRuntimeGetAllocationInfo(raw, &base, &sz)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (pbase) *pbase = static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(base));
    if (psize) *psize = sz;
    return CUDA_SUCCESS;
}

// cuPointerGetAttribute — query a single attribute of a device pointer.
CUresult cuPointerGetAttribute(void* data, CUpointer_attribute attribute, CUdeviceptr ptr) {
    if (data == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) return ready;
    const void* raw = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(ptr));
    const bool is_known = (cumetalRuntimeIsDevicePointer(raw) != 0);
    switch (attribute) {
        case CU_POINTER_ATTRIBUTE_MEMORY_TYPE: {
            auto* out = static_cast<unsigned int*>(data);
            // On UMA all allocations are accessible from both host and device.
            // Return CU_MEMORYTYPE_UNIFIED for known allocations, HOST for host ptrs.
            *out = is_known ? static_cast<unsigned int>(CU_MEMORYTYPE_UNIFIED)
                            : static_cast<unsigned int>(CU_MEMORYTYPE_HOST);
            return CUDA_SUCCESS;
        }
        case CU_POINTER_ATTRIBUTE_DEVICE_POINTER: {
            auto* out = static_cast<CUdeviceptr*>(data);
            *out = ptr;  // on UMA, device ptr == host ptr
            return CUDA_SUCCESS;
        }
        case CU_POINTER_ATTRIBUTE_HOST_POINTER: {
            auto* out = static_cast<void**>(data);
            *out = reinterpret_cast<void*>(static_cast<std::uintptr_t>(ptr));
            return CUDA_SUCCESS;
        }
        case CU_POINTER_ATTRIBUTE_IS_MANAGED: {
            auto* out = static_cast<unsigned int*>(data);
            *out = static_cast<unsigned int>(cumetalRuntimeIsManaged(raw));
            return CUDA_SUCCESS;
        }
        case CU_POINTER_ATTRIBUTE_MAPPED: {
            auto* out = static_cast<unsigned int*>(data);
            *out = is_known ? 1u : 0u;
            return CUDA_SUCCESS;
        }
        case CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE: {
            // CuMetal's async allocations come from the same allocator as the
            // synchronous ones -- there is no separate pooled arena a pointer
            // could belong to. CUDA reports a null handle for an allocation
            // that did not come from a pool, and that is the honest answer for
            // every CuMetal pointer.
            auto* out = static_cast<void**>(data);
            *out = nullptr;
            return CUDA_SUCCESS;
        }
        case CU_POINTER_ATTRIBUTE_CONTEXT: {
            auto* out = static_cast<CUcontext*>(data);
            cuCtxGetCurrent(out);
            return CUDA_SUCCESS;
        }
        case CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL: {
            // CUDA fails this for memory no device owns; there is one device.
            if (!is_known) return CUDA_ERROR_INVALID_VALUE;
            *static_cast<int*>(data) = 0;
            return CUDA_SUCCESS;
        }
        default:
            return CUDA_ERROR_INVALID_VALUE;
    }
}

// cuPointerGetAttributes — the batch form. CUDA's contract differs from the
// singular one in a way callers depend on: an attribute that does not apply to
// the pointer leaves its slot untouched and does *not* fail the call, so a
// caller asking only for IS_MANAGED about a plain host pointer expects
// CUDA_SUCCESS with the value it pre-initialized. AMReX::isManaged() is written
// exactly that way, and returning an error for an ordinary host pointer would
// make it report every allocation as unmanaged.
CUresult cuPointerGetAttributes(unsigned int numAttributes,
                                CUpointer_attribute* attributes,
                                void** data,
                                CUdeviceptr ptr) {
    if (numAttributes == 0) return CUDA_SUCCESS;
    if (attributes == nullptr || data == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    const CUresult ready = require_initialized_context();
    if (ready != CUDA_SUCCESS) return ready;
    for (unsigned int i = 0; i < numAttributes; ++i) {
        if (data[i] == nullptr) continue;
        // A per-attribute failure is not a call failure here.
        (void) cuPointerGetAttribute(data[i], attributes[i], ptr);
    }
    return CUDA_SUCCESS;
}

// Compute capability — synthetic 8.0 (Ampere-equivalent, spec §6.8).
CUresult cuDeviceComputeCapability(int* major, int* minor, CUdevice dev) {
    if (major == nullptr || minor == nullptr || dev != 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *major = 8;
    *minor = 0;
    return CUDA_SUCCESS;
}

// Peer access — Apple Silicon is single GPU; no peer-to-peer.
CUresult cuDeviceCanAccessPeer(int* canAccessPeer, CUdevice /*dev*/, CUdevice /*peerDev*/) {
    if (canAccessPeer == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *canAccessPeer = 0;
    return CUDA_SUCCESS;
}

// Peer context access — Apple Silicon has a single GPU; always rejected.
CUresult cuCtxEnablePeerAccess(CUcontext /*peerContext*/, unsigned int /*flags*/) {
    return CUDA_ERROR_INVALID_VALUE;
}

CUresult cuCtxDisablePeerAccess(CUcontext /*peerContext*/) {
    return CUDA_ERROR_INVALID_VALUE;
}

// Pitched 2D allocation — align pitch to 512 bytes (matching texture alignment).
CUresult cuMemAllocPitch(CUdeviceptr* dptr, size_t* pPitch, size_t WidthInBytes,
                          size_t Height, unsigned int /*ElementSizeBytes*/) {
    if (dptr == nullptr || pPitch == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    constexpr size_t kAlign = 512;
    *pPitch = (WidthInBytes + kAlign - 1) & ~(kAlign - 1);
    return cuMemAlloc(dptr, *pPitch * Height);
}

// Occupancy API — kernel-specific Metal-backed estimates. Metal does not expose
// CUDA SM register occupancy, but pipeline thread and threadgroup-memory limits
// provide a meaningful safe bound.
CUresult cuOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks,
                                                     CUfunction func,
                                                     int blockSize,
                                                     size_t dynamicSMemSize) {
    if (numBlocks == nullptr || blockSize <= 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    cumetal::metal_backend::KernelProperties kernel{};
    const CUresult query = query_function_properties(func, &kernel);
    if (query != CUDA_SUCCESS) return query;
    if (blockSize > kernel.max_threads_per_threadgroup)
        return CUDA_ERROR_INVALID_VALUE;
    cudaDeviceProp device{};
    if (cudaGetDeviceProperties(&device, 0) != cudaSuccess)
        return CUDA_ERROR_INVALID_VALUE;
    const int thread_bound =
        std::max(1, kernel.max_threads_per_threadgroup / blockSize);
    int memory_bound = thread_bound;
    const size_t total_shared =
        kernel.static_threadgroup_memory_bytes + dynamicSMemSize;
    if (total_shared > device.sharedMemPerBlockOptin)
        return CUDA_ERROR_INVALID_VALUE;
    if (total_shared > 0)
        memory_bound = std::max(
            1, static_cast<int>(device.sharedMemPerMultiprocessor / total_shared));
    *numBlocks = std::min(thread_bound, memory_bound);
    return CUDA_SUCCESS;
}

CUresult cuOccupancyMaxPotentialBlockSize(int* minGridSize,
                                          int* blockSize,
                                          CUfunction func,
                                          CUoccupancyB2DSize blockSizeToDynamicSMemSize,
                                          size_t dynamicSMemSize,
                                          int blockSizeLimit) {
    if (minGridSize == nullptr || blockSize == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    cumetal::metal_backend::KernelProperties kernel{};
    const CUresult query = query_function_properties(func, &kernel);
    if (query != CUDA_SUCCESS) return query;
    int chosen = kernel.max_threads_per_threadgroup;
    if (blockSizeLimit > 0) chosen = std::min(chosen, blockSizeLimit);
    const int width = std::max(1, kernel.thread_execution_width);
    chosen = std::max(width, (chosen / width) * width);
    // CUDA ignores dynamicSMemSize when the per-block-size callback is given.
    if (blockSizeToDynamicSMemSize != nullptr) {
        dynamicSMemSize = blockSizeToDynamicSMemSize(chosen);
    }
    int active_blocks = 0;
    const CUresult occupancy = cuOccupancyMaxActiveBlocksPerMultiprocessor(
        &active_blocks, func, chosen, dynamicSMemSize);
    if (occupancy != CUDA_SUCCESS) return occupancy;
    *blockSize = chosen;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.multiProcessorCount > 0) {
        *minGridSize = prop.multiProcessorCount * active_blocks;
    } else {
        *minGridSize = 16;
    }
    return CUDA_SUCCESS;
}

CUresult cuOccupancyMaxPotentialBlockSizeWithFlags(int* minGridSize,
                                                   int* blockSize,
                                                   CUfunction func,
                                                   CUoccupancyB2DSize blockSizeToDynamicSMemSize,
                                                   size_t dynamicSMemSize,
                                                   int blockSizeLimit,
                                                   unsigned int flags) {
    if ((flags & ~static_cast<unsigned int>(CU_OCCUPANCY_DISABLE_CACHING_OVERRIDE)) != 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    return cuOccupancyMaxPotentialBlockSize(minGridSize, blockSize, func,
                                            blockSizeToDynamicSMemSize, dynamicSMemSize,
                                            blockSizeLimit);
}

CUresult cuFuncLoad(CUfunction function) {
    std::string metallib_path;
    std::string kernel_name;
    {
        DriverState& state = driver_state();
        std::lock_guard<std::mutex> lock(state.mutex);
        if (!state.initialized) return CUDA_ERROR_NOT_INITIALIZED;
        if (!has_current_context_locked(state)) return CUDA_ERROR_INVALID_CONTEXT;
        if (!is_valid_function_locked(state, function) || function->module == nullptr)
            return CUDA_ERROR_INVALID_HANDLE;
        metallib_path = function->metallib_path;
        kernel_name = function->kernel_name;
    }
    // The driver mutex is released before preparation: Apple's compiler runs
    // inside this call, and holding the driver lock across it would stall every
    // other driver entry point, cuFuncIsLoaded included.
    std::string error;
    const cudaError_t prepared = cumetal::metal_backend::prepare_kernel_pipeline(
        metallib_path, kernel_name, &error);
    if (prepared != cudaSuccess && !error.empty()) {
        // Preserve which stage failed. Collapsing library compilation, entry
        // lookup and pipeline creation into a bare CUDA_ERROR_INVALID_VALUE is
        // what made a failed launch look like an argument-binding problem.
        cumetal::warn_once("cuFuncLoad:" + metallib_path + "::" + kernel_name,
                           "cuFuncLoad failed to prepare '" + kernel_name + "': " + error);
    }
    return map_cuda_error(prepared);
}

CUresult cuFuncIsLoaded(CUfunctionLoadingState* state_out, CUfunction function) {
    if (state_out == nullptr) return CUDA_ERROR_INVALID_VALUE;
    std::string metallib_path;
    std::string kernel_name;
    {
        DriverState& state = driver_state();
        std::lock_guard<std::mutex> lock(state.mutex);
        if (!state.initialized) return CUDA_ERROR_NOT_INITIALIZED;
        if (!has_current_context_locked(state)) return CUDA_ERROR_INVALID_CONTEXT;
        // Readiness is a property of a live function in the current context,
        // not of the process-wide pipeline cache. An unloaded module destroys
        // its functions, so a stale handle fails here rather than reporting
        // loaded because the same path and name are still cached.
        if (!is_valid_function_locked(state, function) || function->module == nullptr)
            return CUDA_ERROR_INVALID_HANDLE;
        metallib_path = function->metallib_path;
        kernel_name = function->kernel_name;
    }
    // Query only: this must not start a compilation, so it asks the backend
    // whether one already finished rather than routing through preparation.
    *state_out = cumetal::metal_backend::kernel_pipeline_is_ready(metallib_path, kernel_name)
                     ? CU_FUNCTION_LOADING_STATE_LOADED
                     : CU_FUNCTION_LOADING_STATE_UNLOADED;
    return CUDA_SUCCESS;
}

CUresult cuFuncGetAttribute(int* pi, CUfunc_attribute attrib, CUfunction hfunc) {
    if (pi == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    cumetal::metal_backend::KernelProperties kernel{};
    const CUresult query = query_function_properties(hfunc, &kernel);
    if (query != CUDA_SUCCESS) return query;
    switch (attrib) {
        case CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK:
            *pi = kernel.max_threads_per_threadgroup;
            break;
        case CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES:
            *pi = static_cast<int>(kernel.static_threadgroup_memory_bytes);
            break;
        case CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES:
        case CU_FUNC_ATTRIBUTE_NUM_REGS:
        case CU_FUNC_ATTRIBUTE_PTX_VERSION:
        case CU_FUNC_ATTRIBUTE_BINARY_VERSION: {
            // Same answers as cudaFuncGetAttributes: one source of truth.
            cudaFuncAttributes attributes{};
            const cudaError_t status = cumetalFuncAttributesFromKernelProperties(kernel, &attributes);
            if (status != cudaSuccess) return CUDA_ERROR_INVALID_VALUE;
            *pi = attrib == CU_FUNC_ATTRIBUTE_NUM_REGS      ? attributes.numRegs
                  : attrib == CU_FUNC_ATTRIBUTE_PTX_VERSION ? attributes.ptxVersion
                  : attrib == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
                      ? attributes.maxDynamicSharedSizeBytes
                      : attributes.binaryVersion;
            break;
        }
        case CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES:
        case CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES:
        case CU_FUNC_ATTRIBUTE_CACHE_MODE_CA:
        case CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT:
            // No user-visible constant bank, local frame, L1 cache mode or
            // carveout on Metal; zero is the honest value.
            *pi = 0;
            break;
        default:
            return CUDA_ERROR_INVALID_VALUE;
    }
    return CUDA_SUCCESS;
}

// Advisory only — Metal has no L1/shared-memory cache configuration.
CUresult cuFuncSetCacheConfig(CUfunction hfunc, CUfunc_cache config) {
    if (config < CU_FUNC_CACHE_PREFER_NONE || config > CU_FUNC_CACHE_PREFER_EQUAL)
        return CUDA_ERROR_INVALID_VALUE;
    cumetal::metal_backend::KernelProperties kernel{};
    const CUresult query = query_function_properties(hfunc, &kernel);
    if (query != CUDA_SUCCESS) return query;
    return CUDA_SUCCESS;
}

// Validated advisory only — Metal manages the corresponding tuning automatically.
CUresult cuFuncSetAttribute(CUfunction hfunc, CUfunc_attribute attrib, int value) {
    if (attrib != CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES &&
        attrib != CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    cumetal::metal_backend::KernelProperties kernel{};
    const CUresult query = query_function_properties(hfunc, &kernel);
    if (query != CUDA_SUCCESS) return query;
    if (attrib == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES) {
        return map_cuda_error(cumetalSetMaxDynamicSharedBytes(kernel, value));
    }
    if (value < -1 || value > 100) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    return CUDA_SUCCESS;
}

// Delegates to base function, ignoring flags.
CUresult cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* numBlocks,
                                                              CUfunction func,
                                                              int blockSize,
                                                              size_t dynamicSMemSize,
                                                              unsigned int flags) {
    if (flags != 0) return CUDA_ERROR_INVALID_VALUE;
    return cuOccupancyMaxActiveBlocksPerMultiprocessor(numBlocks, func, blockSize, dynamicSMemSize);
}

// ── CUDA Graphs (Driver API) ─────────────────────────────────────────────────

CUresult cuGraphCreate(CUgraph* phGraph, unsigned int flags) {
    if (phGraph == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    cudaGraph_t g = nullptr;
    cudaError_t err = cudaGraphCreate(&g, flags);
    *phGraph = reinterpret_cast<CUgraph>(g);
    return err == cudaSuccess ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuGraphDestroy(CUgraph hGraph) {
    cudaError_t err = cudaGraphDestroy(reinterpret_cast<cudaGraph_t>(hGraph));
    return err == cudaSuccess ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

// CUDA 11's 5-argument form, exported as cuGraphInstantiate and (through the
// alias list) cuGraphInstantiate_v2. CUDA 12 callers reach the 3-argument
// cuGraphInstantiateWithFlags instead: cuda.h maps the source spelling and
// cuGetProcAddress maps the name by requested version.
CUresult cuGraphInstantiate(CUgraphExec* phGraphExec, CUgraph hGraph,
                            CUgraphNode* phErrorNode, char* logBuffer,
                            size_t bufferSize) {
    if (phErrorNode != nullptr) *phErrorNode = nullptr;
    // No instantiation diagnostics are produced; leave an empty log.
    if (logBuffer != nullptr && bufferSize != 0) logBuffer[0] = '\0';
    return cuGraphInstantiateWithFlags(phGraphExec, hGraph, 0);
}

CUresult cuGraphInstantiateWithFlags(CUgraphExec* phGraphExec, CUgraph hGraph,
                                     unsigned long long flags) {
    if (phGraphExec == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    // cudaGraphInstantiateWithFlags honours AUTO_FREE_ON_LAUNCH and refuses
    // every other bit: UPLOAD applies only to the WithParams form, and device
    // launch and node priorities are not implemented.
    static_assert(static_cast<unsigned long long>(CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH) ==
                  static_cast<unsigned long long>(cudaGraphInstantiateFlagAutoFreeOnLaunch));
    cudaGraphExec_t exec = nullptr;
    const cudaError_t err = cudaGraphInstantiateWithFlags(
        &exec, reinterpret_cast<cudaGraph_t>(hGraph), flags);
    *phGraphExec = reinterpret_cast<CUgraphExec>(exec);
    return err == cudaSuccess ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream) {
    cudaError_t err = cudaGraphLaunch(
        reinterpret_cast<cudaGraphExec_t>(hGraphExec),
        reinterpret_cast<cudaStream_t>(hStream));
    return err == cudaSuccess ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuGraphExecDestroy(CUgraphExec hGraphExec) {
    cudaError_t err = cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(hGraphExec));
    return err == cudaSuccess ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

// Texture objects are part of the public Driver API surface, but CuMetal does
// not yet wire Metal texture sampling. Keep unsupported callers deterministic.
CUresult cuArray3DCreate(CUarray* pHandle, const CUDA_ARRAY3D_DESCRIPTOR* pAllocateArray) {
    if (pHandle == nullptr || pAllocateArray == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *pHandle = nullptr;
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuArrayDestroy(CUarray hArray) {
    return hArray == nullptr ? CUDA_SUCCESS : CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuTexObjectCreate(CUtexObject* pTexObject,
                           const CUDA_RESOURCE_DESC* pResDesc,
                           const CUDA_TEXTURE_DESC* pTexDesc,
                           const CUDA_RESOURCE_VIEW_DESC* /*pResViewDesc*/) {
    if (pTexObject == nullptr || pResDesc == nullptr || pTexDesc == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *pTexObject = 0;
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuTexObjectDestroy(CUtexObject texObject) {
    return texObject == 0 ? CUDA_SUCCESS : CUDA_ERROR_NOT_SUPPORTED;
}

}  // extern "C"
