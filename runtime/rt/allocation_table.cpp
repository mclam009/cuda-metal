#include "allocation_table.h"

namespace cumetal::rt {

bool AllocationTable::insert(void* base,
                             std::size_t size,
                             AllocationKind kind,
                             unsigned int host_alloc_flags,
                             std::shared_ptr<metal_backend::Buffer> buffer,
                             std::string* error_message,
                             bool alias) {
    if (base == nullptr || size == 0 || buffer == nullptr) {
        if (error_message != nullptr) {
            *error_message = "allocation table insert received invalid arguments";
        }
        return false;
    }

    const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(base);
    const std::uintptr_t device_address = buffer->device_address();
    const std::uintptr_t host_address = reinterpret_cast<std::uintptr_t>(buffer->contents());

    std::unique_lock lock(mutex_);

    auto next = entries_.lower_bound(address);
    if (next != entries_.end()) {
        const std::uintptr_t next_base = next->first;
        if (address + size > next_base) {
            if (error_message != nullptr) {
                *error_message = "allocation overlaps existing entry";
            }
            return false;
        }
    }

    if (next != entries_.begin()) {
        auto prev = next;
        --prev;
        const std::uintptr_t prev_base = prev->first;
        const std::size_t prev_size = prev->second.size;
        if (prev_base + prev_size > address) {
            if (error_message != nullptr) {
                *error_message = "allocation overlaps previous entry";
            }
            return false;
        }
    }

    entries_[address] = Entry{
        .size = size,
        .kind = kind,
        .host_alloc_flags = host_alloc_flags,
        .buffer = std::move(buffer),
        .alias = alias,
        .device_address = device_address,
        .host_address = host_address,
    };
    generation_.fetch_add(1, std::memory_order_release);
    return true;
}

bool AllocationTable::erase(void* base) {
    if (base == nullptr) {
        return false;
    }

    const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(base);
    std::unique_lock lock(mutex_);
    const auto found = entries_.find(address);
    if (found == entries_.end()) {
        return false;
    }

    const auto allocation = found->second.buffer;
    for (auto it = entries_.begin(); it != entries_.end();) {
        if (it->second.buffer == allocation) {
            it = entries_.erase(it);
        } else {
            ++it;
        }
    }
    generation_.fetch_add(1, std::memory_order_release);
    return true;
}

bool AllocationTable::resolve(const void* ptr, ResolvedAllocation* resolved) const {
    if (ptr == nullptr || resolved == nullptr) {
        return false;
    }

    const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(ptr);

    // Thread-local 1-entry MRU: consecutive launches/memcpys almost always
    // resolve pointers into the same allocation. Valid only for the exact
    // table generation it was filled under; any insert/erase/clear bumps
    // the generation and invalidates it without taking the lock.
    //
    // It does not own the buffer. An owning cache would keep the buffer of a
    // freed allocation alive on every thread that last resolved into it until
    // that thread resolves something else, and an idle worker thread of a
    // parallel copy never does: the device memory would stay allocated after
    // cudaFree. The caller owns what it is handed (ResolvedAllocation); a
    // hit takes a new reference from the weak one, and falls back to the
    // locked lookup if the buffer is gone.
    struct MruCache {
        const AllocationTable* table = nullptr;
        std::uint64_t generation = 0;
        std::uintptr_t base = 0;
        std::uintptr_t end = 0;
        std::weak_ptr<metal_backend::Buffer> buffer;
        AllocationKind kind = AllocationKind::kDevice;
        unsigned int host_alloc_flags = 0;
    };
    static thread_local MruCache mru;
    const std::uint64_t generation = generation_.load(std::memory_order_acquire);
    if (mru.table == this && mru.generation == generation && address >= mru.base &&
        address < mru.end) {
        if (std::shared_ptr<metal_backend::Buffer> buffer = mru.buffer.lock()) {
            resolved->buffer = std::move(buffer);
            resolved->offset = static_cast<std::size_t>(address - mru.base);
            resolved->remaining_size = static_cast<std::size_t>(mru.end - address);
            resolved->kind = mru.kind;
            resolved->host_alloc_flags = mru.host_alloc_flags;
            return true;
        }
    }

    std::shared_lock lock(mutex_);
    auto upper = entries_.upper_bound(address);
    if (upper == entries_.begin()) {
        return false;
    }

    --upper;
    const std::uintptr_t base = upper->first;
    const Entry& entry = upper->second;

    if (address < base || address >= base + entry.size) {
        return false;
    }

    resolved->buffer = entry.buffer;
    resolved->offset = static_cast<std::size_t>(address - base);
    resolved->remaining_size = entry.size - resolved->offset;
    resolved->kind = entry.kind;
    resolved->host_alloc_flags = entry.host_alloc_flags;
    // Refill only if no mutation raced us while the lock was held.
    if (generation_.load(std::memory_order_acquire) == generation) {
        mru.table = this;
        mru.generation = generation;
        mru.base = base;
        mru.end = base + entry.size;
        mru.buffer = entry.buffer;
        mru.kind = entry.kind;
        mru.host_alloc_flags = entry.host_alloc_flags;
    }
    return true;
}

bool AllocationTable::pointer_relocation_is_identity(bool to_device) const {
    std::shared_lock lock(mutex_);
    for (const auto& [base, entry] : entries_) {
        if (entry.buffer == nullptr) return false;
        const std::uintptr_t target = to_device ? entry.device_address : entry.host_address;
        if (target == 0 || target != base) return false;
    }
    return true;
}

std::vector<std::pair<std::uintptr_t, std::uintptr_t>> AllocationTable::snapshot_ranges() const {
    std::shared_lock lock(mutex_);
    std::vector<std::pair<std::uintptr_t, std::uintptr_t>> ranges;
    ranges.reserve(entries_.size());
    for (const auto& [base, entry] : entries_) {
        ranges.emplace_back(base, base + entry.size);
    }
    return ranges;
}

std::vector<std::pair<std::uintptr_t, std::uintptr_t>> AllocationTable::snapshot_relocated_ranges(
    bool to_device, bool skip_device_kind) const {
    std::shared_lock lock(mutex_);
    std::vector<std::pair<std::uintptr_t, std::uintptr_t>> ranges;
    for (const auto& [base, entry] : entries_) {
        if (entry.buffer == nullptr) continue;
        // The conditions under which relocate_embedded_device_pointers and
        // restore_embedded_host_pointers rewrite a word of this entry to a
        // different value. The addresses are the ones read at insert: no
        // buffer is asked here.
        std::uintptr_t target = 0;
        if (to_device) {
            target = entry.device_address;
        } else if (!(skip_device_kind && entry.kind == AllocationKind::kDevice)) {
            target = entry.host_address;
        }
        if (target != 0 && target != base) {
            ranges.emplace_back(base, base + entry.size);
        }
    }
    return ranges;
}

std::size_t AllocationTable::total_allocated_size() const {
    std::shared_lock lock(mutex_);
    std::size_t total = 0;
    for (const auto& [address, entry] : entries_) {
        (void)address;
        if (!entry.alias) {
            total += entry.size;
        }
    }
    return total;
}

void AllocationTable::clear() {
    std::unique_lock lock(mutex_);
    entries_.clear();
    generation_.fetch_add(1, std::memory_order_release);
}

}  // namespace cumetal::rt
