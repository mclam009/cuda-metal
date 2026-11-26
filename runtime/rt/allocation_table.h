#pragma once

#include "metal_backend.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <utility>
#include <vector>

namespace cumetal::rt {

enum class AllocationKind {
    kDevice,
    kHost,
};

class AllocationTable {
public:
    struct ResolvedAllocation {
        std::shared_ptr<metal_backend::Buffer> buffer;
        std::size_t offset = 0;
        std::size_t remaining_size = 0;
        AllocationKind kind = AllocationKind::kDevice;
        unsigned int host_alloc_flags = 0;
    };

    bool insert(void* base,
                std::size_t size,
                AllocationKind kind,
                unsigned int host_alloc_flags,
                std::shared_ptr<metal_backend::Buffer> buffer,
                std::string* error_message,
                bool alias = false);
    bool erase(void* base);
    bool resolve(const void* ptr, ResolvedAllocation* resolved) const;
    // Sorted, non-overlapping [base, end) intervals of the current entries.
    // Bulk scans (pointer relocation in memcpy) take one snapshot and filter
    // every word against it without the lock, calling resolve() only for words
    // that actually fall inside an allocation.
    std::vector<std::pair<std::uintptr_t, std::uintptr_t>> snapshot_ranges() const;
    // The intervals of snapshot_ranges() whose words a memcpy actually rewrites:
    // for to_device, the entries whose base is not their buffer's device
    // address (a pointer into them is rewritten to that address); for host
    // restore, the entries whose base is not their buffer's host contents
    // address, without the device allocations when skip_device_kind (their
    // pointers are handed back unchanged). A word in any other entry would be
    // rewritten to itself, so a scan only needs these.
    std::vector<std::pair<std::uintptr_t, std::uintptr_t>> snapshot_relocated_ranges(
        bool to_device, bool skip_device_kind) const;
    // True when rewriting every embedded pointer would be a no-op: for
    // to_device, every entry base already equals its buffer's device
    // address; for host restore, every entry base already equals its
    // buffer's host contents address. Empty tables are identity.
    bool pointer_relocation_is_identity(bool to_device) const;
    std::size_t total_allocated_size() const;
    void clear();

private:
    struct Entry {
        std::size_t size = 0;
        AllocationKind kind = AllocationKind::kDevice;
        unsigned int host_alloc_flags = 0;
        std::shared_ptr<metal_backend::Buffer> buffer;
        bool alias = false;
        // The buffer's device address and host contents, which do not change in its lifetime, read once at insert:
        // every copy of a pointer or more takes the relocated ranges, and asking each buffer again there (an
        // Objective-C message to its MTLBuffer) cost a message per allocation per copy.
        std::uintptr_t device_address = 0;
        std::uintptr_t host_address = 0;
    };

    std::map<std::uintptr_t, Entry> entries_;
    mutable std::shared_mutex mutex_;
    // Bump on every successful mutation; thread-local resolve caches key on it.
    mutable std::atomic<std::uint64_t> generation_{0};
};

}  // namespace cumetal::rt
