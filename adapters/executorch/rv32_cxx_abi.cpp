/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Minimal freestanding-friendly C++17 ABI & stdlib runtime shim for pure RV32IMA
 * (`-march=rv32ima -mabi=ilp32 -fno-exceptions -fno-rtti -fno-threadsafe-statics
 *  -D_GLIBCXX_EXTERN_TEMPLATE=0 -nodefaultlibs`) linking against musl libc/libm +
 * pure rv32ia libgcc.a without pulling in Vitis's RV32IMAC libstdc++.a.
 */

#include <chrono>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <new>

extern "C" {

void __cxa_pure_virtual(void)
{
    std::abort();
}

void __cxa_deleted_virtual(void)
{
    std::abort();
}

int __cxa_atexit(void (*func)(void *), void *arg, void *dso_handle)
{
    (void)func;
    (void)arg;
    (void)dso_handle;
    return 0;
}

int __cxa_guard_acquire(int64_t *guard_object)
{
    if (guard_object == nullptr) {
        return 0;
    }
    auto *b = reinterpret_cast<volatile uint8_t *>(guard_object);
    return (*b == 0u) ? 1 : 0;
}

void __cxa_guard_release(int64_t *guard_object)
{
    if (guard_object != nullptr) {
        auto *b = reinterpret_cast<volatile uint8_t *>(guard_object);
        *b = 1u;
    }
}

void __cxa_guard_abort(int64_t *guard_object)
{
    (void)guard_object;
}

} /* extern "C" */

void *operator new(std::size_t size)
{
    void *p = std::malloc(size == 0u ? 1u : size);
    if (p == nullptr) {
        std::abort();
    }
    return p;
}

void *operator new[](std::size_t size)
{
    return ::operator new(size);
}

void *operator new(std::size_t size, const std::nothrow_t &) noexcept
{
    return std::malloc(size == 0u ? 1u : size);
}

void *operator new[](std::size_t size, const std::nothrow_t &) noexcept
{
    return std::malloc(size == 0u ? 1u : size);
}

void *operator new(std::size_t size, std::align_val_t align)
{
    const std::size_t a = static_cast<std::size_t>(align);
    void *p = nullptr;
    if (a <= sizeof(void *)) {
        p = std::malloc(size == 0u ? 1u : size);
    } else if (::posix_memalign(&p, a, size == 0u ? 1u : size) != 0) {
        p = nullptr;
    }
    if (p == nullptr) {
        std::abort();
    }
    return p;
}

void *operator new[](std::size_t size, std::align_val_t align)
{
    return ::operator new(size, align);
}

void *operator new(std::size_t size, std::align_val_t align, const std::nothrow_t &) noexcept
{
    const std::size_t a = static_cast<std::size_t>(align);
    void *p = nullptr;
    if (a <= sizeof(void *)) {
        return std::malloc(size == 0u ? 1u : size);
    }
    if (::posix_memalign(&p, a, size == 0u ? 1u : size) != 0) {
        return nullptr;
    }
    return p;
}

void *operator new[](std::size_t size, std::align_val_t align, const std::nothrow_t &nt) noexcept
{
    return ::operator new(size, align, nt);
}

void operator delete(void *ptr) noexcept
{
    std::free(ptr);
}

void operator delete[](void *ptr) noexcept
{
    std::free(ptr);
}

void operator delete(void *ptr, std::size_t) noexcept
{
    std::free(ptr);
}

void operator delete[](void *ptr, std::size_t) noexcept
{
    std::free(ptr);
}

void operator delete(void *ptr, std::align_val_t) noexcept
{
    std::free(ptr);
}

void operator delete[](void *ptr, std::align_val_t) noexcept
{
    std::free(ptr);
}

void operator delete(void *ptr, std::size_t, std::align_val_t) noexcept
{
    std::free(ptr);
}

void operator delete[](void *ptr, std::size_t, std::align_val_t) noexcept
{
    std::free(ptr);
}

void operator delete(void *ptr, const std::nothrow_t &) noexcept
{
    std::free(ptr);
}

void operator delete[](void *ptr, const std::nothrow_t &) noexcept
{
    std::free(ptr);
}

namespace std {

const nothrow_t nothrow{};

[[noreturn]] static void rv32_throw_abort(const char *msg) noexcept
{
    if (msg != nullptr) {
        std::fprintf(stderr, "[LiteNPU RV32 C++ ABI] fatal: %s\n", msg);
    }
    std::abort();
}

void __throw_bad_alloc()
{
    rv32_throw_abort("bad_alloc");
}

void __throw_bad_array_new_length()
{
    rv32_throw_abort("bad_array_new_length");
}

void __throw_length_error(const char *msg)
{
    rv32_throw_abort(msg);
}

void __throw_logic_error(const char *msg)
{
    rv32_throw_abort(msg);
}

void __throw_out_of_range(const char *msg)
{
    rv32_throw_abort(msg);
}

void __throw_out_of_range_fmt(const char *fmt, ...)
{
    char buf[160];
    std::va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt != nullptr ? fmt : "out_of_range", ap);
    va_end(ap);
    rv32_throw_abort(buf);
}

void __throw_runtime_error(const char *msg)
{
    rv32_throw_abort(msg);
}

void __throw_invalid_argument(const char *msg)
{
    rv32_throw_abort(msg);
}

void __throw_bad_function_call()
{
    rv32_throw_abort("bad_function_call");
}

void __throw_bad_optional_access()
{
    rv32_throw_abort("bad_optional_access");
}

void __throw_bad_variant_access(const char *msg)
{
    rv32_throw_abort(msg);
}

void __throw_bad_exception()
{
    rv32_throw_abort("bad_exception");
}

namespace chrono {
inline namespace _V2 {

steady_clock::time_point steady_clock::now() noexcept
{
    struct timespec ts {};
    ::clock_gettime(CLOCK_MONOTONIC, &ts);
    const auto ns = static_cast<int64_t>(ts.tv_sec) * 1000000000LL +
                    static_cast<int64_t>(ts.tv_nsec);
    return time_point(duration(ns));
}

} // namespace _V2
} // namespace chrono

} // namespace std
