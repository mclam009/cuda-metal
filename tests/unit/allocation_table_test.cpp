#include "allocation_table.h"

#include <cstdint>
#include <cstdio>
#include <future>
#include <memory>
#include <string>
#include <thread>

namespace {

class FakeBuffer final : public cumetal::metal_backend::Buffer {
public:
    FakeBuffer(void* base, std::size_t size, std::uintptr_t device_address = 0)
        : base_(base), size_(size), device_address_(device_address) {}

    void* contents() const override {
        return base_;
    }

    std::uintptr_t device_address() const override {
        return device_address_ == 0 ? reinterpret_cast<std::uintptr_t>(base_) : device_address_;
    }

    std::size_t length() const override {
        return size_;
    }

private:
    void* base_;
    std::size_t size_;
    std::uintptr_t device_address_;
};

// A buffer that counts how often it is asked for its addresses (each an Objective-C message for a Metal buffer).
class CountingBuffer final : public cumetal::metal_backend::Buffer {
public:
    CountingBuffer(void* base, std::size_t size, std::uintptr_t device_address)
        : base_(base), size_(size), device_address_(device_address) {}

    void* contents() const override {
        ++queries;
        return base_;
    }

    std::uintptr_t device_address() const override {
        ++queries;
        return device_address_;
    }

    std::size_t length() const override {
        return size_;
    }

    mutable int queries = 0;

private:
    void* base_;
    std::size_t size_;
    std::uintptr_t device_address_;
};

bool expect(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        return false;
    }
    return true;
}

}  // namespace

int main() {
    cumetal::rt::AllocationTable table;

    std::uintptr_t memory[256]{};
    void* base = &memory[0];
    auto buffer = std::make_shared<FakeBuffer>(base, sizeof(memory));

    std::string error;
    if (!expect(table.insert(base,
                             sizeof(memory),
                             cumetal::rt::AllocationKind::kDevice,
                             0,
                             buffer,
                             &error),
                "insert base allocation")) {
        return 1;
    }
    if (!expect(table.total_allocated_size() == sizeof(memory), "total allocated tracks insert")) {
        return 1;
    }

    cumetal::rt::AllocationTable::ResolvedAllocation resolved;
    if (!expect(table.resolve(base, &resolved), "resolve base pointer")) {
        return 1;
    }
    if (!expect(resolved.offset == 0, "base resolve offset is zero")) {
        return 1;
    }
    if (!expect(resolved.remaining_size == sizeof(memory), "base remaining size")) {
        return 1;
    }
    if (!expect(resolved.kind == cumetal::rt::AllocationKind::kDevice, "base allocation kind")) {
        return 1;
    }

    std::uintptr_t alias_storage[256]{};
    void* alias = &alias_storage[0];
    if (!expect(table.insert(alias,
                             sizeof(memory),
                             cumetal::rt::AllocationKind::kDevice,
                             0,
                             buffer,
                             &error,
                             true),
                "insert device alias")) {
        return 1;
    }
    if (!expect(table.total_allocated_size() == sizeof(memory),
                "alias does not double-count allocation size")) {
        return 1;
    }
    if (!expect(table.resolve(alias, &resolved) && resolved.offset == 0,
                "resolve device alias")) {
        return 1;
    }

    void* offset_ptr = reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(base) + 64);
    if (!expect(table.resolve(offset_ptr, &resolved), "resolve offset pointer")) {
        return 1;
    }
    if (!expect(resolved.offset == 64, "offset resolve offset bytes")) {
        return 1;
    }

    auto overlap_buffer = std::make_shared<FakeBuffer>(offset_ptr, 32);
    error.clear();
    if (!expect(!table.insert(offset_ptr,
                              32,
                              cumetal::rt::AllocationKind::kDevice,
                              0,
                              overlap_buffer,
                              &error),
                "reject overlapping insert")) {
        return 1;
    }
    if (!expect(!error.empty(), "overlap insert returns error message")) {
        return 1;
    }

    void* miss_ptr = reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(base) + sizeof(memory) + 8);
    if (!expect(!table.resolve(miss_ptr, &resolved), "resolve miss pointer")) {
        return 1;
    }

    if (!expect(table.erase(base), "erase existing allocation")) {
        return 1;
    }
    if (!expect(table.total_allocated_size() == 0, "total allocated tracks erase")) {
        return 1;
    }
    if (!expect(!table.resolve(base, &resolved), "resolve after erase fails")) {
        return 1;
    }
    if (!expect(!table.resolve(alias, &resolved), "erase primary removes alias")) {
        return 1;
    }

    if (!expect(!table.erase(base), "erase missing allocation returns false")) {
        return 1;
    }

    // Relocation identity: default FakeBuffer device address == contents.
    {
        cumetal::rt::AllocationTable identity_table;
        std::uintptr_t mem[16]{};
        auto identity_buffer = std::make_shared<FakeBuffer>(&mem[0], sizeof(mem));
        if (!expect(identity_table.pointer_relocation_is_identity(true),
                    "empty table relocation is identity (device)")) {
            return 1;
        }
        if (!expect(identity_table.insert(&mem[0], sizeof(mem),
                                          cumetal::rt::AllocationKind::kDevice, 0,
                                          identity_buffer, &error),
                    "insert identity allocation")) {
            return 1;
        }
        if (!expect(identity_table.pointer_relocation_is_identity(true),
                    "host==device relocation is identity (device)")) {
            return 1;
        }
        if (!expect(identity_table.pointer_relocation_is_identity(false),
                    "host==device relocation is identity (host)")) {
            return 1;
        }
        cumetal::rt::AllocationTable shifted_table;
        auto shifted_buffer = std::make_shared<FakeBuffer>(
            &mem[0], sizeof(mem), reinterpret_cast<std::uintptr_t>(&mem[0]) + 0x100000);
        if (!expect(shifted_table.insert(&mem[0], sizeof(mem),
                                         cumetal::rt::AllocationKind::kDevice, 0,
                                         shifted_buffer, &error),
                    "insert shifted allocation")) {
            return 1;
        }
        if (!expect(!shifted_table.pointer_relocation_is_identity(true),
                    "shifted device address is not identity (device)")) {
            return 1;
        }
        if (!expect(shifted_table.pointer_relocation_is_identity(false),
                    "shifted device address is identity (host)")) {
            return 1;
        }

        // The ranges a copy scans: only the entries whose words it rewrites.
        if (!expect(identity_table.snapshot_relocated_ranges(true, false).empty() &&
                        identity_table.snapshot_relocated_ranges(false, false).empty(),
                    "host==device allocation needs no relocation scan")) {
            return 1;
        }
        const auto shifted_to_device = shifted_table.snapshot_relocated_ranges(true, false);
        if (!expect(shifted_to_device.size() == 1 &&
                        shifted_to_device[0].first == reinterpret_cast<std::uintptr_t>(&mem[0]) &&
                        shifted_to_device[0].second ==
                            reinterpret_cast<std::uintptr_t>(&mem[0]) + sizeof(mem),
                    "shifted device address is scanned (device)")) {
            return 1;
        }
        if (!expect(shifted_table.snapshot_relocated_ranges(false, false).empty(),
                    "shifted device address is not scanned (host)")) {
            return 1;
        }
        // An entry at the device address (as with CUMETAL_USE_METAL_DEVICE_ADDRESSES):
        // restored to the host mapping, unless device allocations are skipped.
        cumetal::rt::AllocationTable device_base_table;
        const std::uintptr_t device_address = reinterpret_cast<std::uintptr_t>(&mem[0]) + 0x100000;
        if (!expect(device_base_table.insert(reinterpret_cast<void*>(device_address), sizeof(mem),
                                             cumetal::rt::AllocationKind::kDevice, 0,
                                             shifted_buffer, &error),
                    "insert allocation at its device address")) {
            return 1;
        }
        if (!expect(device_base_table.snapshot_relocated_ranges(true, false).empty(),
                    "device-address entry is not scanned (device)")) {
            return 1;
        }
        if (!expect(device_base_table.snapshot_relocated_ranges(false, false).size() == 1 &&
                        device_base_table.snapshot_relocated_ranges(false, true).empty(),
                    "device-address entry is scanned (host) unless device kind is skipped")) {
            return 1;
        }
    }

    // MRU cache must not serve stale results across erase + reinsert.
    {
        cumetal::rt::AllocationTable mru_table;
        std::uintptr_t mem[64]{};
        auto mru_buffer = std::make_shared<FakeBuffer>(&mem[0], sizeof(mem));
        if (!expect(mru_table.insert(&mem[0], sizeof(mem),
                                     cumetal::rt::AllocationKind::kDevice, 0,
                                     mru_buffer, &error),
                    "insert MRU allocation")) {
            return 1;
        }
        cumetal::rt::AllocationTable::ResolvedAllocation mru_resolved;
        void* inner = reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(&mem[0]) + 32);
        if (!expect(mru_table.resolve(inner, &mru_resolved) && mru_resolved.offset == 32,
                    "MRU first resolve")) {
            return 1;
        }
        if (!expect(mru_table.resolve(inner, &mru_resolved) && mru_resolved.offset == 32 &&
                        mru_resolved.kind == cumetal::rt::AllocationKind::kDevice,
                    "MRU cached resolve")) {
            return 1;
        }
        if (!expect(mru_table.erase(&mem[0]), "MRU erase")) {
            return 1;
        }
        if (!expect(!mru_table.resolve(inner, &mru_resolved),
                    "MRU invalidated after erase")) {
            return 1;
        }
        if (!expect(mru_table.insert(&mem[0], sizeof(mem),
                                     cumetal::rt::AllocationKind::kHost, 0,
                                     mru_buffer, &error),
                    "MRU reinsert as host")) {
            return 1;
        }
        if (!expect(mru_table.resolve(inner, &mru_resolved) &&
                        mru_resolved.kind == cumetal::rt::AllocationKind::kHost,
                    "MRU sees reinserted kind, not stale cache")) {
            return 1;
        }
    }

    // The MRU cache must not own a buffer: erasing an allocation (or clearing the table) frees it as soon as
    // the last real owner lets go, also when a thread that resolved into it is still alive and idle, as a
    // worker of a parallel copy is.
    {
        std::uintptr_t mem[64]{};
        void* inner = reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(&mem[0]) + 32);
        for (const int mode : {0, 1, 2}) {  // erase the base, erase through an alias, clear the table
            const char* what = mode == 0 ? "erase" : mode == 1 ? "alias erase" : "clear";
            cumetal::rt::AllocationTable life_table;
            auto owned = std::make_shared<FakeBuffer>(&mem[0], sizeof(mem));
            const std::weak_ptr<cumetal::metal_backend::Buffer> witness = owned;
            if (!expect(life_table.insert(&mem[0], 32, cumetal::rt::AllocationKind::kDevice, 0, owned, &error) &&
                            life_table.insert(&mem[4], sizeof(mem) - 32, cumetal::rt::AllocationKind::kDevice, 0,
                                              owned, &error, /*alias=*/true),
                        "insert lifetime allocation")) {
                return 1;
            }
            owned.reset();  // the table owns the buffer now

            cumetal::rt::AllocationTable::ResolvedAllocation seen;
            if (!expect(life_table.resolve(inner, &seen) && life_table.resolve(inner, &seen) &&
                            seen.buffer != nullptr && seen.offset == 0,
                        "resolve fills and hits the MRU cache")) {
                return 1;
            }
            // Another thread resolves into the allocation and stays alive, idle, until released.
            std::promise<void> resolved_there;
            std::promise<void> release;
            std::shared_future<void> release_future = release.get_future().share();
            std::thread idle([&] {
                cumetal::rt::AllocationTable::ResolvedAllocation there;
                (void)life_table.resolve(inner, &there);
                (void)life_table.resolve(inner, &there);  // a cache hit
                there = {};  // it keeps nothing of its own
                resolved_there.set_value();
                release_future.wait();
            });
            resolved_there.get_future().wait();

            // Erasing either entry removes both: they share the buffer.
            if (mode == 0) {
                if (!expect(life_table.erase(&mem[0]), "erase the allocation")) {
                    release.set_value();
                    idle.join();
                    return 1;
                }
            } else if (mode == 1) {
                if (!expect(life_table.erase(&mem[4]), "erase through the alias")) {
                    release.set_value();
                    idle.join();
                    return 1;
                }
            } else {
                life_table.clear();
            }
            // The caller's own result is the one owner left, and keeps the buffer alive.
            if (!expect(!witness.expired(), (std::string("a resolved result keeps its buffer alive after ") + what)
                                                .c_str())) {
                release.set_value();
                idle.join();
                return 1;
            }
            seen = {};
            const bool freed = witness.expired();
            release.set_value();
            idle.join();
            if (!expect(freed, (std::string("the last owner frees the buffer after ") + what +
                                " although another thread resolved into it").c_str())) {
                return 1;
            }
        }
    }

    // Every copy of a pointer or more takes the relocated ranges of all allocations: the addresses that decide them
    // are read once at insert, not asked of each buffer on each copy, and they still decide the same ranges.
    {
        cumetal::rt::AllocationTable counted_table;
        std::uintptr_t first[32]{};
        std::uintptr_t second[32]{};
        auto shifted = std::make_shared<CountingBuffer>(
            &first[0], sizeof(first), reinterpret_cast<std::uintptr_t>(&first[0]) + 0x100000);
        auto identity = std::make_shared<CountingBuffer>(
            &second[0], sizeof(second), reinterpret_cast<std::uintptr_t>(&second[0]));
        if (!expect(counted_table.insert(&first[0], sizeof(first), cumetal::rt::AllocationKind::kDevice, 0,
                                         shifted, &error) &&
                        counted_table.insert(&second[0], sizeof(second), cumetal::rt::AllocationKind::kHost, 0,
                                             identity, &error),
                    "insert counted allocations")) {
            return 1;
        }
        const int after_insert = shifted->queries + identity->queries;
        const auto to_device = counted_table.snapshot_relocated_ranges(true, false);
        const auto to_host = counted_table.snapshot_relocated_ranges(false, false);
        const bool identity_to_host = counted_table.pointer_relocation_is_identity(false);
        if (!expect(shifted->queries + identity->queries == after_insert,
                    "the relocated ranges of a copy ask no buffer for its addresses")) {
            return 1;
        }
        if (!expect(to_device.size() == 1 &&
                        to_device[0].first == reinterpret_cast<std::uintptr_t>(&first[0]) &&
                        to_host.empty() && identity_to_host,
                    "the addresses read at insert decide the relocated ranges")) {
            return 1;
        }
    }

    std::printf("PASS: allocation table unit tests\n");
    return 0;
}
