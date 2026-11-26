#include "module_cache.h"

#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <unistd.h>

#include <cstdio>
#include <mutex>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string_view>
#include <vector>

namespace cumetal::cache {
namespace {

std::string digest(const void* bytes, CC_LONG size) {
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(bytes, size, hash);
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (unsigned char byte : hash) out << std::setw(2) << static_cast<unsigned>(byte);
    return out.str();
}

std::filesystem::path default_cache_root() {
    // CUMETAL_CACHE_DIR has always meant the kernels directory itself for
    // this cache (not <dir>/kernels); keep that.
    if (const char* explicit_root = std::getenv("CUMETAL_CACHE_DIR");
        explicit_root != nullptr && explicit_root[0] != '\0') {
        return std::filesystem::path(explicit_root);
    }
    return cache_base_dir() / "kernels";
}

std::filesystem::path resolve_cache_base_dir() {
    namespace fs = std::filesystem;
    if (const char* explicit_root = std::getenv("CUMETAL_CACHE_DIR");
        explicit_root != nullptr && explicit_root[0] != '\0') {
        return fs::path(explicit_root);
    }
    const fs::path bundled = bundled_cache_dir();
    std::error_code ec;
    if (!bundled.empty() && fs::is_directory(bundled, ec)) {
        if (::access(bundled.c_str(), W_OK) == 0) {
            return bundled;
        }
        static std::once_flag warned;
        std::call_once(warned, [&] {
            std::fprintf(stderr,
                         "cumetal: warning: bundled cache %s is not writable; using the per-user "
                         "cache instead (set CUMETAL_CACHE_DIR to choose one explicitly)\n",
                         bundled.c_str());
        });
    }
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
        return fs::path(home) / "Library" / "Caches" / "io.cumetal";
    }
    return fs::temp_directory_path(ec) / "io.cumetal";
}

bool ensure_directory(const std::filesystem::path& path, std::string* error_message) {
    std::error_code ec;
    std::filesystem::create_directories(path, ec);
    if (!ec) {
        return true;
    }
    if (error_message != nullptr) {
        *error_message = "failed to create cache directory: " + path.string() + " (" + ec.message() +
                         ")";
    }
    return false;
}

bool write_file_bytes(const std::filesystem::path& path,
                      const std::uint8_t* bytes,
                      std::size_t size,
                      std::string* error_message) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        if (error_message != nullptr) {
            *error_message = "failed to open cache file for write: " + path.string();
        }
        return false;
    }

    out.write(reinterpret_cast<const char*>(bytes), static_cast<std::streamsize>(size));
    out.close();
    if (!out.good()) {
        if (error_message != nullptr) {
            *error_message = "failed to write cache file: " + path.string();
        }
        return false;
    }
    return true;
}

bool file_size_matches(const std::filesystem::path& path, std::size_t expected_size) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    return !ec && size == expected_size;
}

// A published file is reused only if it holds exactly these bytes. Matching
// the size alone kept a damaged file forever: a sidecar whose last byte had
// been overwritten, or a zeroed metallib, is the same length as a good one.
bool file_matches(const std::filesystem::path& path, const std::uint8_t* bytes, std::size_t size) {
    if (!file_size_matches(path, size)) return false;
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) return false;
    std::vector<char> existing(size);
    in.read(existing.data(), static_cast<std::streamsize>(size));
    return in.gcount() == static_cast<std::streamsize>(size) &&
           std::memcmp(existing.data(), bytes, size) == 0;
}

bool publish_bytes(const std::filesystem::path& target, const std::uint8_t* bytes, std::size_t size,
                   std::string* error_message) {
    if (file_matches(target, bytes, size)) return true;
    static std::atomic<std::uint64_t> sequence{0};
    const std::filesystem::path temp = target.string() + ".tmp." + std::to_string(getpid()) + "." +
                                       std::to_string(sequence.fetch_add(1, std::memory_order_relaxed));
    std::error_code ec;
    if (write_file_bytes(temp, bytes, size, error_message)) {
        std::filesystem::rename(temp, target, ec);
        if (!ec) return true;
        if (error_message) *error_message = "failed to publish " + target.string() + ": " + ec.message();
    }
    std::filesystem::remove(temp, ec);
    return false;
}

}  // namespace

std::filesystem::path bundled_cache_dir() {
    Dl_info info{};
    // Any symbol in this image resolves to the loaded libcumetal.dylib (or to
    // the executable it is statically linked into).
    if (dladdr(reinterpret_cast<const void*>(&bundled_cache_dir), &info) == 0 ||
        info.dli_fname == nullptr || info.dli_fname[0] == '\0') {
        return {};
    }
    std::error_code ec;
    std::filesystem::path image = std::filesystem::weakly_canonical(info.dli_fname, ec);
    if (ec) image = info.dli_fname;
    return image.parent_path().parent_path() / "share" / "cumetal-cache";
}

std::filesystem::path cache_base_dir() {
    return resolve_cache_base_dir();
}

bool stage_metallib_bytes(const void* image,
                          std::size_t size,
                          std::filesystem::path* out_path,
                          std::string* error_message,
                          std::string_view sidecar) {
    constexpr auto max_size = std::numeric_limits<CC_LONG>::max();
    if (image == nullptr || size == 0 || out_path == nullptr || size > max_size || sidecar.size() > max_size) {
        if (error_message != nullptr) {
            *error_message = "stage_metallib_bytes invalid argument";
        }
        return false;
    }

    const auto* bytes = static_cast<const std::uint8_t*>(image);
    const std::filesystem::path root = default_cache_root();
    if (!ensure_directory(root, error_message)) {
        return false;
    }

    const auto abi = sidecar.empty() ? "bare" : digest(sidecar.data(), static_cast<CC_LONG>(sidecar.size()));
    const std::filesystem::path target =
        root / ("metallib-" + digest(bytes, static_cast<CC_LONG>(size)) + "-" + abi + ".metallib");
    if (!sidecar.empty() && !publish_bytes(target.string() + ".cumetal-abi",
                                           reinterpret_cast<const std::uint8_t*>(sidecar.data()),
                                           sidecar.size(), error_message)) {
        return false;
    }
    if (!publish_bytes(target, bytes, size, error_message)) return false;
    *out_path = target;
    return true;
}


namespace {

constexpr char kModuleImageMagic[8] = {'C', 'U', 'M', 'T', 'L', 'M', 'D', '1'};
constexpr std::size_t kModuleImageHeader = sizeof(kModuleImageMagic) + 2 * sizeof(std::uint64_t);

}  // namespace

std::string pack_module_image(const void* metallib,
                              std::size_t metallib_size,
                              const void* sidecar,
                              std::size_t sidecar_size) {
    std::string image;
    image.reserve(kModuleImageHeader + metallib_size + sidecar_size);
    image.append(kModuleImageMagic, sizeof(kModuleImageMagic));

    const std::uint64_t sizes[2] = {static_cast<std::uint64_t>(metallib_size),
                                    static_cast<std::uint64_t>(sidecar_size)};
    image.append(reinterpret_cast<const char*>(sizes), sizeof(sizes));
    image.append(static_cast<const char*>(metallib), metallib_size);
    image.append(static_cast<const char*>(sidecar), sidecar_size);
    return image;
}

bool parse_module_image(const void* image, std::size_t max_size, ModuleImageParts* out) {
    if (image == nullptr || out == nullptr || max_size < kModuleImageHeader) {
        return false;
    }

    const auto* bytes = static_cast<const std::uint8_t*>(image);
    if (std::memcmp(bytes, kModuleImageMagic, sizeof(kModuleImageMagic)) != 0) {
        return false;
    }

    std::uint64_t sizes[2] = {0, 0};
    std::memcpy(sizes, bytes + sizeof(kModuleImageMagic), sizeof(sizes));
    // A sidecar of zero length is not a container worth writing, and either
    // length overrunning the caller's bound means the header is not ours.
    if (sizes[0] == 0 || sizes[1] == 0 || sizes[0] > max_size || sizes[1] > max_size ||
        kModuleImageHeader + sizes[0] + sizes[1] > max_size) {
        return false;
    }

    out->metallib = bytes + kModuleImageHeader;
    out->metallib_size = static_cast<std::size_t>(sizes[0]);
    out->sidecar = out->metallib + out->metallib_size;
    out->sidecar_size = static_cast<std::size_t>(sizes[1]);
    return true;
}

}  // namespace cumetal::cache
