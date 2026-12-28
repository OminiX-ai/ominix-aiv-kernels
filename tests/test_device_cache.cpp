// CPU-only fault checks. Export the mock aclrtGetDevice for the runtime lookup.
#include "ominix_aiv.h"
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed at %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

namespace {
thread_local int selected = -1;
thread_local bool fail_select = false;
thread_local bool fail_lookup = false;
thread_local bool group = false;
std::array<std::atomic<int>, 8> loaded{}, resolved{}, unloaded{};
std::mutex mu;
std::condition_variable changed;
int arrived = 0;
int slots[8];

int select_device(int32_t n) {
    if (fail_select) return -29;
    CHECK(n >= 0 && n < 8);
    selected = n;
    return 0;
}

int load(const void*, size_t bytes, const void*, void** bin) {
    CHECK(bytes > 0 && selected >= 0 && selected < 8);
    ++loaded[selected];
    if (group) {
        // A global lock held throughout image loading would deadlock here.
        std::unique_lock<std::mutex> guard(mu);
        ++arrived;
        changed.notify_all();
        CHECK(changed.wait_for(guard, std::chrono::seconds(10), [] { return arrived == 8; }));
    }
    *bin = &slots[selected];
    return 0;
}

int unload(void* bin) {
    CHECK(bin == &slots[selected]);
    ++unloaded[selected];
    return 0;
}

int lookup(void* bin, const char* name, void** fn) {
    CHECK(bin == &slots[selected]);
    ++resolved[selected];
    if (fail_lookup && std::strcmp(name, "ominix_euler_step_f16") == 0) return -7;
    *fn = bin;
    return 0;
}

int unused(void*, uint32_t, void*, void*, void*, size_t, void*, size_t) {
    std::abort();
}
} // namespace

extern "C" int32_t aclrtGetDevice(int32_t* id) {
    *id = selected;
    return selected < 0 ? -1 : 0;
}

int main() {
    const ominix_aiv_acl_vtable_t vt{select_device, load, unload, lookup, unused};
    ominix_aiv_acl_vtable_t bad{};
    ominix_aiv_handle_t* tmp = nullptr;
    CHECK(ominix_aiv_load(0, &bad, &tmp) != 0 && !tmp);
    CHECK(!ominix_aiv_get_device_handle(-1, &vt));
    CHECK(!ominix_aiv_get_device_handle(16, &vt));
    fail_select = true;
    CHECK(ominix_aiv_load(3, &vt, &tmp) == -29 && !tmp);
    CHECK(!ominix_aiv_get_device_handle(3, &vt));
    CHECK(loaded[3] == 0);
    fail_select = false;
    fail_lookup = true;
    CHECK(!ominix_aiv_get_device_handle(2, &vt));
    CHECK(loaded[2] == 1 && unloaded[2] == 1);
    const int failed_lookups = resolved[2];
    fail_lookup = false;

    std::vector<std::thread> pool;
    std::array<ominix_aiv_handle_t*, 32> results{};
    for (int i = 0; i < 32; ++i) {
        pool.emplace_back([&, i] {
            group = true;
            selected = i % 8;
            results[i] = ominix_aiv_get_device_handle(i < 16 ? -1 : selected, &vt);
            CHECK(results[i]);
            CHECK(ominix_aiv_get_device_handle(selected, &vt) == results[i]);
            CHECK(ominix_aiv_get_device_handle(-1, &vt) == results[i]);
        });
    }
    for (auto& t : pool) t.join();
    for (int i = 0; i < 32; ++i) {
        CHECK(results[i] == results[i % 8]);
        for (int j = 0; j < 8; ++j) CHECK((results[i] == results[j]) == (i % 8 == j));
    }
    for (int i = 0; i < 8; ++i) {
        CHECK(loaded[i] == 1 + (i == 2));
        CHECK(unloaded[i] == (i == 2));
        CHECK(resolved[i] == 28 + (i == 2 ? failed_lookups : 0));
    }
    CHECK(!ominix_aiv_get_device_handle(16, &vt));
    std::puts("PASS 8 simultaneous devices, 32 callers, no cross-device reuse, retry after failure");
}
