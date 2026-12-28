"""Stage 1 WP D1.2 contract tests: BO memory-kind enum & versioned backend mem_ext registry.

Fast host-only C99/C++17 probe suite (no board/hardware access):
  1. Verifies frozen `litenpu_backend_ops_t` v1 layout (`ABI_VERSION == 1`,
     12 pointer slots) is untouched and `litenpu_backend_mem_ext_ops_t` v1 +
     `litenpu_mem_kind_t` + `litenpu_bo_alloc_caps_t` compile cleanly in C99
     and C++17 (standalone and alongside `driver/include/litenpu.h` in either
     include order).
  2. Verifies dual registration/lookup in link-time section mode
     (`LITENPU_CFG_USE_LINK_TIME_REGISTRY == 1`) across multiple translation
     units, including section discovery, explicit fallback registration,
     idempotency, conflict/exhaustion errors, and deterministic NULL rejection
     of malformed section/table entries.
  3. Verifies explicit non-section mode (`LITENPU_CFG_USE_LINK_TIME_REGISTRY == 0`)
     across multiple translation units with zero linker-section symbol
     references (`__start_litenpu_reg_backend_mem_ext` /
     `__stop_litenpu_reg_backend_mem_ext` absent from `.o`).
  4. Verifies `-D__KERNEL__` integration with `litenpu_runtime_config.h` in
     both include orders (`LITENPU_CFG_USE_LINK_TIME_REGISTRY == 0`,
     `LITENPU_BACKEND_MEM_EXT_USE_SECTION == 0`, zero section references).
  5. Verifies `driver/backends/linux_backends_init.c` compiles cleanly under
     `-Wall -Wextra -Werror` and links cleanly both standalone (weak fallback)
     and alongside a strong `LITENPU_DEFINE_BACKEND_MEM_EXT_REGISTRY()` owner
     (matching D1.1b `litenpu_bo.c`).
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import get_build_dir, get_tool_env  # noqa: E402
from litenpu.driver import (  # noqa: E402
    get_driver_include_dir,
    get_driver_internal_include_dir,
)


def _find_tool(env_var: str, *names: str) -> str | None:
    candidate = os.environ.get(env_var, "").strip()
    if candidate:
        resolved = shutil.which(candidate)
        return resolved or candidate
    for name in names:
        resolved = shutil.which(name)
        if resolved:
            return resolved
    return None


class BackendMemExtContractTest(unittest.TestCase):
    """Verify frozen backend ops v1 and dual-mode `litenpu_backend_mem_ext_ops_t` registry."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cc = _find_tool("CC", "gcc", "cc", "clang")
        cls.cxx = _find_tool("CXX", "g++", "c++", "clang++")
        cls.nm = _find_tool("NM", "nm")
        cls.env = get_tool_env(include_vivado=False)
        cls.work = get_build_dir("verify", "test_backend_mem_ext")
        shutil.rmtree(cls.work, ignore_errors=True)
        cls.work.mkdir(parents=True, exist_ok=True)
        cls.inc_flags = [
            f"-I{get_driver_include_dir()}",
            f"-I{get_driver_internal_include_dir()}",
            f"-I{_REPO_ROOT / 'driver' / 'common'}",
        ]

    def _run(self, cmd: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            env=self.env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    def _require_cc(self) -> str:
        if self.cc is None:
            self.skipTest("host C compiler unavailable")
        return self.cc

    def test_01_header_self_contained_c99_cpp17_and_public_parity(self) -> None:
        cc = self._require_cc()
        common_probe_body = """
#define SA(cond, id) typedef char d12_sa_##id[(cond) ? 1 : -1]

/* Frozen backend_ops v1 invariants */
SA(LITENPU_BACKEND_OPS_ABI_VERSION == 1u, v1_abi);
SA(LITENPU_BACKEND_OPS_PTR_FIELDS == 12u, v1_ptrs);
SA(sizeof(litenpu_backend_ops_t) == (12u * sizeof(void *)), v1_size);
SA(LITENPU_BACKEND_OPS_STRUCT_SIZE == (uint32_t)sizeof(litenpu_backend_ops_t), v1_macro_size);

/* Explicit BO memory-kind enum values */
SA((int)LITENPU_MEM_KIND_HOST_VISIBLE     == 0, mk_host);
SA((int)LITENPU_MEM_KIND_ONCHIP           == 1, mk_onchip);
SA((int)LITENPU_MEM_KIND_DEVICE_ONLY      == 2, mk_devonly);
SA((int)LITENPU_MEM_KIND_IMPORTED_USERPTR == 3, mk_userptr);
SA((int)LITENPU_MEM_KIND_IMPORTED_DMABUF  == 4, mk_dmabuf);
SA((int)LITENPU_MEM_KIND_MODEL_OWNED      == 5, mk_model);
SA(LITENPU_MEM_KIND_COUNT == 6u, mk_count);

/* Public BO flags & capability bit parity */
SA(LITENPU_BO_FLAG_DEVICE_ONLY == (1u << 8), flag_devonly);
SA(LITENPU_BO_IMPORT_FLAG_WRITE == (1u << 16), flag_imp_write);
SA(LITENPU_BO_ALLOC_CAPS_ABI_VERSION == 1u, caps_abi);
SA(LITENPU_BO_CAP_HOST_VISIBLE == (1u << 0), cap_hv);
SA(LITENPU_BO_CAP_DEVICE_ONLY == (1u << 1), cap_do);
SA(LITENPU_BO_CAP_SUBVIEW == (1u << 2), cap_sv);
SA(LITENPU_BO_CAP_BO_RW == (1u << 3), cap_rw);
SA(LITENPU_BO_CAP_IMPORT_USERPTR == (1u << 4), cap_uptr);
SA(LITENPU_BO_CAP_DEVICE_ONLY_DIRECT_IO == (1u << 5), cap_dio);
SA(sizeof(litenpu_bo_alloc_caps_t) == 64u, caps_size);

/* Versioned backend_mem_ext_ops v1 invariants */
SA(LITENPU_BACKEND_MEM_EXT_ABI_VERSION == 1u, ext_abi);
SA(LITENPU_BACKEND_MEM_EXT_PTR_FIELDS == 8u, ext_ptrs);
SA(sizeof(litenpu_backend_mem_ext_ops_t) ==
       ((4u * sizeof(uint32_t)) + (8u * sizeof(void *))), ext_size);
SA(LITENPU_BACKEND_MEM_EXT_STRUCT_SIZE ==
       (uint32_t)sizeof(litenpu_backend_mem_ext_ops_t), ext_macro_size);

/* Signature compatibility check for all 8 callbacks */
static int cb_caps(void *ctx, litenpu_bo_alloc_caps_t *out) { (void)ctx; (void)out; return 0; }
static int cb_alloc_ex(
    void *ctx, uint64_t sz, uint64_t al, uint32_t usage, uint32_t flags,
    litenpu_mem_kind_t *kind_out, uint64_t *dev_out, void **host_out, void **hdl_out)
{
    (void)ctx; (void)sz; (void)al; (void)usage; (void)flags;
    (void)kind_out; (void)dev_out; (void)host_out; (void)hdl_out;
    return 0;
}
static void cb_free_ex(void *ctx, void *hdl, litenpu_mem_kind_t kind)
{
    (void)ctx; (void)hdl; (void)kind;
}
static int cb_write(void *ctx, void *hdl, uint64_t off, const void *src, uint64_t sz)
{
    (void)ctx; (void)hdl; (void)off; (void)src; (void)sz;
    return 0;
}
static int cb_read(void *ctx, void *hdl, uint64_t off, void *dst, uint64_t sz)
{
    (void)ctx; (void)hdl; (void)off; (void)dst; (void)sz;
    return 0;
}
static int cb_imp_uptr(
    void *ctx, uint32_t usage, void *ptr, uint64_t sz, uint32_t flags,
    uint64_t *dev_out, void **hdl_out)
{
    (void)ctx; (void)usage; (void)ptr; (void)sz; (void)flags;
    (void)dev_out; (void)hdl_out;
    return 0;
}
static int cb_imp_dmabuf(
    void *ctx, int fd, uint32_t flags, uint64_t *sz_out,
    uint64_t *dev_out, void **hdl_out)
{
    (void)ctx; (void)fd; (void)flags; (void)sz_out; (void)dev_out; (void)hdl_out;
    return LITENPU_ERR_UNSUPPORTED_OP;
}
static int cb_exp_dmabuf(void *ctx, void *hdl, uint32_t flags, int *fd_out)
{
    (void)ctx; (void)hdl; (void)flags; (void)fd_out;
    return LITENPU_ERR_UNSUPPORTED_OP;
}

int probe_mem_ext_hdr(void)
{
    litenpu_backend_mem_ext_ops_t ext;
    ext.abi_version        = LITENPU_BACKEND_MEM_EXT_ABI_VERSION;
    ext.struct_size        = LITENPU_BACKEND_MEM_EXT_STRUCT_SIZE;
    ext.caps               = LITENPU_BO_CAP_HOST_VISIBLE | LITENPU_BO_CAP_DEVICE_ONLY;
    ext.reserved0          = 0u;
    ext.get_alloc_caps     = cb_caps;
    ext.mem_alloc_ex       = cb_alloc_ex;
    ext.mem_free_ex        = cb_free_ex;
    ext.mem_write          = cb_write;
    ext.mem_read           = cb_read;
    ext.mem_import_userptr = cb_imp_uptr;
    ext.mem_import_dmabuf  = cb_imp_dmabuf;
    ext.mem_export_dmabuf  = cb_exp_dmabuf;
    return (litenpu_backend_mem_ext_validate(&ext) == &ext) ? 0 : 1;
}
"""
        variants = (
            ("backend_only", '#include "litenpu_backend.h"\n'),
            ("public_then_backend", '#include "litenpu.h"\n#include "litenpu_backend.h"\n'),
            ("backend_then_public", '#include "litenpu_backend.h"\n#include "litenpu.h"\n'),
        )
        compilers: list[tuple[str, str, str, str]] = [(cc, "c99", "c", ".c")]
        if self.cxx is not None:
            compilers.append((self.cxx, "c++17", "c++", ".cpp"))

        for variant_name, includes in variants:
            for compiler, std, lang, suffix in compilers:
                src = self.work / f"hdr_{variant_name}_{std.replace('+', 'p')}{suffix}"
                obj = src.with_suffix(".o")
                src.write_text(includes + common_probe_body, encoding="utf-8")
                proc = self._run([
                    compiler,
                    f"-std={std}",
                    "-x", lang,
                    "-Wall", "-Wextra", "-Werror",
                    "-I", str(get_driver_include_dir()),
                    "-I", str(get_driver_internal_include_dir()),
                    "-c", str(src),
                    "-o", str(obj),
                ])
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"header compile failed ({variant_name}, {std}):\n{proc.stderr}",
                )

    def test_02_link_time_section_and_explicit_fallback_mode(self) -> None:
        cc = self._require_cc()

        shared_hdr = self.work / "sec_probe_shared.h"
        shared_hdr.write_text(
            """
#ifndef SEC_PROBE_SHARED_H
#define SEC_PROBE_SHARED_H
#include "litenpu_backend.h"
extern const litenpu_backend_ops_t g_ops_sec_a;
extern const litenpu_backend_mem_ext_ops_t g_ext_sec_a;
extern const litenpu_backend_ops_t g_ops_sec_b;
extern const litenpu_backend_mem_ext_ops_t g_ext_sec_b;
extern const litenpu_backend_ops_t g_ops_bad_ver;
extern const litenpu_backend_ops_t g_ops_bad_small;
extern const litenpu_backend_ops_t g_ops_bad_large;
extern const litenpu_backend_ops_t g_ops_bad_rsv;
extern const litenpu_backend_ops_t g_ops_bad_null;
extern const litenpu_backend_ops_t g_ops_unregistered;
#endif
""",
            encoding="utf-8",
        )

        tu_a = self.work / "sec_tu_a.c"
        tu_a.write_text(
            """
#include "sec_probe_shared.h"

static int a_get_caps(void *ctx, litenpu_bo_alloc_caps_t *out)
{
    (void)ctx;
    litenpu_bo_alloc_caps_init_legacy(out, 1u, 1024ULL * 1024ULL);
    out->caps |= LITENPU_BO_CAP_DEVICE_ONLY | LITENPU_BO_CAP_BO_RW;
    out->supported_alloc_flags = LITENPU_BO_FLAG_DEVICE_ONLY;
    return LITENPU_OK;
}

const litenpu_backend_ops_t g_ops_sec_a = {
    "sec_a", NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
};

const litenpu_backend_mem_ext_ops_t g_ext_sec_a = {
    LITENPU_BACKEND_MEM_EXT_ABI_VERSION,
    LITENPU_BACKEND_MEM_EXT_STRUCT_SIZE,
    LITENPU_BO_CAP_HOST_VISIBLE | LITENPU_BO_CAP_DEVICE_ONLY | LITENPU_BO_CAP_BO_RW,
    0u,
    a_get_caps,
    NULL, NULL, NULL, NULL, NULL, NULL, NULL
};

LITENPU_REGISTER_BACKEND_MEM_EXT(g_reg_sec_a, &g_ops_sec_a, &g_ext_sec_a);
""",
            encoding="utf-8",
        )

        tu_b = self.work / "sec_tu_b.c"
        tu_b.write_text(
            """
#include "sec_probe_shared.h"

const litenpu_backend_ops_t g_ops_sec_b = {
    "sec_b", NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
};
const litenpu_backend_mem_ext_ops_t g_ext_sec_b = {
    LITENPU_BACKEND_MEM_EXT_ABI_VERSION,
    LITENPU_BACKEND_MEM_EXT_STRUCT_SIZE,
    LITENPU_BO_CAP_HOST_VISIBLE | LITENPU_BO_CAP_SUBVIEW,
    0u,
    NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
};
LITENPU_REGISTER_BACKEND_MEM_EXT(g_reg_sec_b, &g_ops_sec_b, &g_ext_sec_b);

const litenpu_backend_ops_t g_ops_bad_ver = {
    "bad_ver", NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
};
static const litenpu_backend_mem_ext_ops_t g_ext_bad_ver = {
    2u, LITENPU_BACKEND_MEM_EXT_STRUCT_SIZE, 0u, 0u,
    NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
};
LITENPU_REGISTER_BACKEND_MEM_EXT(g_reg_bad_ver, &g_ops_bad_ver, &g_ext_bad_ver);

const litenpu_backend_ops_t g_ops_bad_small = {
    "bad_small", NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
};
static const litenpu_backend_mem_ext_ops_t g_ext_bad_small = {
    LITENPU_BACKEND_MEM_EXT_ABI_VERSION,
    LITENPU_BACKEND_MEM_EXT_STRUCT_SIZE - (uint32_t)sizeof(void *),
    0u, 0u, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
};
LITENPU_REGISTER_BACKEND_MEM_EXT(g_reg_bad_small, &g_ops_bad_small, &g_ext_bad_small);

const litenpu_backend_ops_t g_ops_bad_large = {
    "bad_large", NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
};
static const litenpu_backend_mem_ext_ops_t g_ext_bad_large = {
    LITENPU_BACKEND_MEM_EXT_ABI_VERSION,
    LITENPU_BACKEND_MEM_EXT_STRUCT_SIZE + 8u,
    0u, 0u, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
};
LITENPU_REGISTER_BACKEND_MEM_EXT(g_reg_bad_large, &g_ops_bad_large, &g_ext_bad_large);

const litenpu_backend_ops_t g_ops_bad_rsv = {
    "bad_rsv", NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
};
static const litenpu_backend_mem_ext_ops_t g_ext_bad_rsv = {
    LITENPU_BACKEND_MEM_EXT_ABI_VERSION,
    LITENPU_BACKEND_MEM_EXT_STRUCT_SIZE,
    0u, 1u, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
};
LITENPU_REGISTER_BACKEND_MEM_EXT(g_reg_bad_rsv, &g_ops_bad_rsv, &g_ext_bad_rsv);

const litenpu_backend_ops_t g_ops_bad_null = {
    "bad_null", NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
};
LITENPU_REGISTER_BACKEND_MEM_EXT(g_reg_bad_null, &g_ops_bad_null, NULL);

const litenpu_backend_ops_t g_ops_unregistered = {
    "unreg", NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
};
""",
            encoding="utf-8",
        )

        tu_main = self.work / "sec_tu_main.c"
        tu_main.write_text(
            """
#include <stdio.h>
#include "sec_probe_shared.h"

LITENPU_DEFINE_BACKEND_MEM_EXT_REGISTRY()

#define CHECK(cond, code) do { if (!(cond)) { fprintf(stderr, "FAIL %d: %s\\n", (code), #cond); return (code); } } while (0)

int main(void)
{
    const litenpu_backend_mem_ext_ops_t *ext;
    litenpu_bo_alloc_caps_t caps;
    litenpu_mem_kind_t kind = LITENPU_MEM_KIND_ONCHIP;
    litenpu_backend_ops_t dyn_ops[LITENPU_BACKEND_MEM_EXT_EXPLICIT_CAP + 1u];
    litenpu_backend_mem_ext_ops_t dyn_ext;
    litenpu_backend_mem_ext_ops_t alt_ext;
    uint32_t i;

    /* 1. Multi-TU link-time section discovery */
    ext = litenpu_backend_mem_ext_lookup(&g_ops_sec_a);
    CHECK(ext == &g_ext_sec_a, 1);
    CHECK(ext->get_alloc_caps != NULL, 2);
    CHECK(ext->get_alloc_caps(NULL, &caps) == LITENPU_OK, 3);
    CHECK(caps.abi_version == LITENPU_BO_ALLOC_CAPS_ABI_VERSION, 4);
    CHECK(caps.struct_size == 64u, 5);
    CHECK((caps.caps & LITENPU_BO_CAP_DEVICE_ONLY) != 0u, 6);
    CHECK(caps.supported_alloc_flags == LITENPU_BO_FLAG_DEVICE_ONLY, 7);
    CHECK(caps.reserved[0] == 0ULL && caps.reserved[1] == 0ULL && caps.reserved[2] == 0ULL, 8);
    CHECK(ext->mem_import_dmabuf == NULL && ext->mem_export_dmabuf == NULL, 9);

    ext = litenpu_backend_mem_ext_lookup(&g_ops_sec_b);
    CHECK(ext == &g_ext_sec_b, 10);

    /* 2. Malformed section entries and NULL/unregistered ops return NULL */
    CHECK(litenpu_backend_mem_ext_lookup(NULL) == NULL, 11);
    CHECK(litenpu_backend_mem_ext_lookup(&g_ops_unregistered) == NULL, 12);
    CHECK(litenpu_backend_mem_ext_lookup(&g_ops_bad_ver) == NULL, 13);
    CHECK(litenpu_backend_mem_ext_lookup(&g_ops_bad_small) == NULL, 14);
    CHECK(litenpu_backend_mem_ext_lookup(&g_ops_bad_large) == NULL, 15);
    CHECK(litenpu_backend_mem_ext_lookup(&g_ops_bad_rsv) == NULL, 16);
    CHECK(litenpu_backend_mem_ext_lookup(&g_ops_bad_null) == NULL, 17);

    /* 3. Explicit registration fallback works in section-enabled builds too */
    dyn_ext = g_ext_sec_b;
    alt_ext = g_ext_sec_a;
    for (i = 0u; i < LITENPU_BACKEND_MEM_EXT_EXPLICIT_CAP + 1u; ++i) {
        dyn_ops[i] = g_ops_unregistered;
    }

    CHECK(litenpu_backend_mem_ext_register_explicit(&dyn_ops[0], &dyn_ext) == LITENPU_OK, 20);
    CHECK(litenpu_backend_mem_ext_lookup(&dyn_ops[0]) == &dyn_ext, 21);
    /* Idempotent re-register with same pointer succeeds; conflicting ext fails */
    CHECK(litenpu_backend_mem_ext_register_explicit(&dyn_ops[0], &dyn_ext) == LITENPU_OK, 22);
    CHECK(litenpu_backend_mem_ext_register_explicit(&dyn_ops[0], &alt_ext) == LITENPU_ERR_INVALID_ARG, 23);

    /* Fill remaining explicit slots and test exhaustion + unregister reclaim */
    for (i = 1u; i < LITENPU_BACKEND_MEM_EXT_EXPLICIT_CAP; ++i) {
        CHECK(litenpu_backend_mem_ext_register_explicit(&dyn_ops[i], &dyn_ext) == LITENPU_OK, 24);
    }
    CHECK(litenpu_backend_mem_ext_register_explicit(
              &dyn_ops[LITENPU_BACKEND_MEM_EXT_EXPLICIT_CAP], &dyn_ext) ==
          LITENPU_ERR_POOL_EXHAUSTED, 25);
    CHECK(litenpu_backend_mem_ext_unregister_explicit(&dyn_ops[2]) == LITENPU_OK, 26);
    CHECK(litenpu_backend_mem_ext_lookup(&dyn_ops[2]) == NULL, 27);
    CHECK(litenpu_backend_mem_ext_unregister_explicit(&dyn_ops[2]) == LITENPU_ERR_NOT_FOUND, 28);
    CHECK(litenpu_backend_mem_ext_register_explicit(
              &dyn_ops[LITENPU_BACKEND_MEM_EXT_EXPLICIT_CAP], &alt_ext) == LITENPU_OK, 29);
    CHECK(litenpu_backend_mem_ext_lookup(
              &dyn_ops[LITENPU_BACKEND_MEM_EXT_EXPLICIT_CAP]) == &alt_ext, 30);

    /* 4. Direct resolve helper & flag/kind helpers */
    CHECK(litenpu_backend_mem_ext_resolve(&g_ops_unregistered, &dyn_ext) == &dyn_ext, 31);
    CHECK(litenpu_backend_mem_ext_resolve(&g_ops_sec_a, NULL) == &g_ext_sec_a, 32);
    alt_ext.abi_version = 99u;
    CHECK(litenpu_backend_mem_ext_resolve(&g_ops_sec_a, &alt_ext) == NULL, 33);

    CHECK(litenpu_bo_alloc_flags_to_mem_kind(0u, &kind) == LITENPU_OK, 34);
    CHECK(kind == LITENPU_MEM_KIND_HOST_VISIBLE, 35);
    CHECK(litenpu_bo_alloc_flags_to_mem_kind(LITENPU_BO_FLAG_DEVICE_ONLY, &kind) == LITENPU_OK, 36);
    CHECK(kind == LITENPU_MEM_KIND_DEVICE_ONLY, 37);
    CHECK(litenpu_bo_alloc_flags_to_mem_kind(1u, &kind) == LITENPU_ERR_INVALID_ARG, 38);
    CHECK(litenpu_bo_alloc_flags_to_mem_kind(LITENPU_BO_IMPORT_FLAG_WRITE, &kind) == LITENPU_ERR_INVALID_ARG, 39);
    CHECK(litenpu_bo_alloc_flags_to_mem_kind(0u, NULL) == LITENPU_ERR_NULL_PTR, 40);
    CHECK(litenpu_mem_kind_is_valid(LITENPU_MEM_KIND_HOST_VISIBLE), 41);
    CHECK(litenpu_mem_kind_is_valid(LITENPU_MEM_KIND_MODEL_OWNED), 42);
    CHECK(!litenpu_mem_kind_is_valid((litenpu_mem_kind_t)6), 43);
    CHECK(!litenpu_mem_kind_is_valid((litenpu_mem_kind_t)-1), 44);
    return 0;
}
""",
            encoding="utf-8",
        )

        bin_path = self.work / "probe_section_mode"
        proc = self._run([
            cc,
            "-std=c99",
            "-Wall", "-Wextra", "-Werror",
            "-DLITENPU_CFG_USE_LINK_TIME_REGISTRY=1",
            "-I", str(self.work),
            "-I", str(get_driver_internal_include_dir()),
            str(tu_a), str(tu_b), str(tu_main),
            "-o", str(bin_path),
        ])
        self.assertEqual(proc.returncode, 0, f"section probe build failed:\n{proc.stderr}")

        run_proc = self._run([str(bin_path)])
        self.assertEqual(
            run_proc.returncode,
            0,
            f"section probe execution failed (rc={run_proc.returncode}):\n{run_proc.stderr}",
        )

    def test_03_non_section_kernel_shared_mode_zero_section_symbols(self) -> None:
        cc = self._require_cc()

        tu_reg = self.work / "nosec_tu_reg.c"
        tu_reg.write_text(
            """
#include "litenpu_backend.h"

/* Must compile as harmless no-op with zero section emission when USE_LINK_TIME_REGISTRY=0 */
static const litenpu_backend_ops_t g_section_ignored_ops = {
    "sec_ignored", NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
};
static const litenpu_backend_mem_ext_ops_t g_section_ignored_ext = {
    LITENPU_BACKEND_MEM_EXT_ABI_VERSION,
    LITENPU_BACKEND_MEM_EXT_STRUCT_SIZE,
    LITENPU_BO_CAP_HOST_VISIBLE,
    0u,
    NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
};
LITENPU_REGISTER_BACKEND_MEM_EXT(g_reg_ignored, &g_section_ignored_ops, &g_section_ignored_ext);

LITENPU_DEFINE_BACKEND_MEM_EXT_REGISTRY()

const litenpu_backend_ops_t *nosec_get_ignored_ops(void)
{
    return &g_section_ignored_ops;
}

int nosec_register_from_tu1(
    const litenpu_backend_ops_t *ops,
    const litenpu_backend_mem_ext_ops_t *ext)
{
    return litenpu_backend_mem_ext_register_explicit(ops, ext);
}
""",
            encoding="utf-8",
        )

        tu_lookup = self.work / "nosec_tu_lookup.c"
        tu_lookup.write_text(
            """
#include <stdio.h>
#include "litenpu_backend.h"

extern const litenpu_backend_ops_t *nosec_get_ignored_ops(void);
extern int nosec_register_from_tu1(
    const litenpu_backend_ops_t *ops,
    const litenpu_backend_mem_ext_ops_t *ext);

#define CHECK(cond, code) do { if (!(cond)) { fprintf(stderr, "FAIL %d: %s\\n", (code), #cond); return (code); } } while (0)

int main(void)
{
    litenpu_backend_ops_t ops_a = {
        "kshared_a", NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
    };
    litenpu_backend_ops_t ops_unreg = {
        "kshared_unreg", NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
    };
    litenpu_backend_mem_ext_ops_t ext_valid = {
        LITENPU_BACKEND_MEM_EXT_ABI_VERSION,
        LITENPU_BACKEND_MEM_EXT_STRUCT_SIZE,
        LITENPU_BO_CAP_HOST_VISIBLE | LITENPU_BO_CAP_DEVICE_ONLY,
        0u,
        NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
    };
    litenpu_backend_mem_ext_ops_t ext_bad;

    /* Compile-time guard: non-section mode active */
    typedef char sa_nosec[(LITENPU_BACKEND_MEM_EXT_USE_SECTION == 0) ? 1 : -1];
    (void)sizeof(sa_nosec);

    /* Section registration macro is a no-op in non-section mode */
    CHECK(litenpu_backend_mem_ext_lookup(nosec_get_ignored_ops()) == NULL, 1);

    /* Direct validator negatives: NULL, bad abi_version, bad struct_size (small & large), reserved0 */
    CHECK(litenpu_backend_mem_ext_validate(NULL) == NULL, 2);

    ext_bad = ext_valid; ext_bad.abi_version = 0u;
    CHECK(litenpu_backend_mem_ext_validate(&ext_bad) == NULL, 3);
    CHECK(nosec_register_from_tu1(&ops_a, &ext_bad) == LITENPU_ERR_BAD_ABI, 4);

    ext_bad = ext_valid; ext_bad.abi_version = 2u;
    CHECK(litenpu_backend_mem_ext_validate(&ext_bad) == NULL, 5);
    CHECK(nosec_register_from_tu1(&ops_a, &ext_bad) == LITENPU_ERR_BAD_ABI, 6);

    ext_bad = ext_valid; ext_bad.struct_size = 0u;
    CHECK(litenpu_backend_mem_ext_validate(&ext_bad) == NULL, 7);
    CHECK(nosec_register_from_tu1(&ops_a, &ext_bad) == LITENPU_ERR_BAD_ABI, 8);

    ext_bad = ext_valid; ext_bad.struct_size = LITENPU_BACKEND_MEM_EXT_STRUCT_SIZE - 1u;
    CHECK(litenpu_backend_mem_ext_validate(&ext_bad) == NULL, 9);
    CHECK(nosec_register_from_tu1(&ops_a, &ext_bad) == LITENPU_ERR_BAD_ABI, 10);

    ext_bad = ext_valid; ext_bad.struct_size = LITENPU_BACKEND_MEM_EXT_STRUCT_SIZE + 8u;
    CHECK(litenpu_backend_mem_ext_validate(&ext_bad) == NULL, 11);
    CHECK(nosec_register_from_tu1(&ops_a, &ext_bad) == LITENPU_ERR_BAD_ABI, 12);

    ext_bad = ext_valid; ext_bad.reserved0 = 0x10u;
    CHECK(litenpu_backend_mem_ext_validate(&ext_bad) == NULL, 13);
    CHECK(nosec_register_from_tu1(&ops_a, &ext_bad) == LITENPU_ERR_BAD_ABI, 14);

    CHECK(nosec_register_from_tu1(NULL, &ext_valid) == LITENPU_ERR_NULL_PTR, 15);
    CHECK(nosec_register_from_tu1(&ops_a, NULL) == LITENPU_ERR_NULL_PTR, 16);

    /* Cross-TU explicit register in TU1 -> lookup in TU2 (proves single registry instance) */
    CHECK(nosec_register_from_tu1(&ops_a, &ext_valid) == LITENPU_OK, 17);
    CHECK(litenpu_backend_mem_ext_lookup(&ops_a) == &ext_valid, 18);
    CHECK(litenpu_backend_mem_ext_lookup(&ops_unreg) == NULL, 19);
    CHECK(litenpu_backend_mem_ext_lookup(NULL) == NULL, 20);

    /* Lookup re-validates even if caller mutates struct after registration */
    ext_valid.struct_size -= 4u;
    CHECK(litenpu_backend_mem_ext_lookup(&ops_a) == NULL, 21);
    ext_valid.struct_size = LITENPU_BACKEND_MEM_EXT_STRUCT_SIZE;
    CHECK(litenpu_backend_mem_ext_lookup(&ops_a) == &ext_valid, 22);

    /* Unregister cleans slot */
    CHECK(litenpu_backend_mem_ext_unregister_explicit(&ops_a) == LITENPU_OK, 23);
    CHECK(litenpu_backend_mem_ext_lookup(&ops_a) == NULL, 24);
    return 0;
}
""",
            encoding="utf-8",
        )

        obj_reg = self.work / "nosec_tu_reg.o"
        obj_lookup = self.work / "nosec_tu_lookup.o"
        bin_path = self.work / "probe_non_section_mode"

        for src, obj in ((tu_reg, obj_reg), (tu_lookup, obj_lookup)):
            proc = self._run([
                cc,
                "-std=c99",
                "-Wall", "-Wextra", "-Werror",
                "-DLITENPU_CFG_USE_LINK_TIME_REGISTRY=0",
                "-I", str(get_driver_internal_include_dir()),
                "-c", str(src),
                "-o", str(obj),
            ])
            self.assertEqual(proc.returncode, 0, f"non-section compile failed ({src.name}):\n{proc.stderr}")

        # Verify zero linker-section symbol references in non-section objects.
        if self.nm is not None:
            for obj in (obj_reg, obj_lookup):
                nm_proc = self._run([self.nm, str(obj)])
                self.assertEqual(nm_proc.returncode, 0, nm_proc.stderr)
                self.assertNotIn("__start_litenpu_reg_backend_mem_ext", nm_proc.stdout)
                self.assertNotIn("__stop_litenpu_reg_backend_mem_ext", nm_proc.stdout)

        link_proc = self._run([cc, str(obj_reg), str(obj_lookup), "-o", str(bin_path)])
        self.assertEqual(link_proc.returncode, 0, f"non-section link failed:\n{link_proc.stderr}")

        run_proc = self._run([str(bin_path)])
        self.assertEqual(
            run_proc.returncode,
            0,
            f"non-section probe execution failed (rc={run_proc.returncode}):\n{run_proc.stderr}",
        )

    def test_04_kernel_macro_config_header_integration(self) -> None:
        cc = self._require_cc()
        shim_dir = self.work / "kshim"
        (shim_dir / "linux").mkdir(parents=True, exist_ok=True)
        (shim_dir / "linux" / "types.h").write_text(
            "#include <stdbool.h>\n#include <stdint.h>\n",
            encoding="utf-8",
        )
        (shim_dir / "linux" / "stddef.h").write_text(
            "#include <stddef.h>\n",
            encoding="utf-8",
        )
        (shim_dir / "linux" / "limits.h").write_text(
            "#include <limits.h>\n",
            encoding="utf-8",
        )

        for label, includes in (
            ("cfg_then_backend", '#include "litenpu_runtime_config.h"\n#include "litenpu_backend.h"\n'),
            ("backend_then_cfg", '#include "litenpu_backend.h"\n#include "litenpu_runtime_config.h"\n'),
        ):
            src = self.work / f"kernel_cfg_{label}.c"
            obj = src.with_suffix(".o")
            src.write_text(
                includes
                + """
typedef char ksa_kb[(LITENPU_CFG_KERNEL_BUILD == 1) ? 1 : -1];
typedef char ksa_reg[(LITENPU_CFG_USE_LINK_TIME_REGISTRY == 0) ? 1 : -1];
typedef char ksa_sec[(LITENPU_BACKEND_MEM_EXT_USE_SECTION == 0) ? 1 : -1];

LITENPU_DEFINE_BACKEND_MEM_EXT_REGISTRY()
""",
                encoding="utf-8",
            )
            proc = self._run([
                cc,
                "-std=c99",
                "-Wall", "-Wextra", "-Werror",
                "-D__KERNEL__",
                "-DLITENPU_FREESTANDING=1",
                "-I", str(shim_dir),
                "-I", str(get_driver_internal_include_dir()),
                "-c", str(src),
                "-o", str(obj),
            ])
            self.assertEqual(proc.returncode, 0, f"kernel-mode compile failed ({label}):\n{proc.stderr}")
            if self.nm is not None:
                nm_proc = self._run([self.nm, str(obj)])
                self.assertEqual(nm_proc.returncode, 0, nm_proc.stderr)
                self.assertNotIn("__start_litenpu_reg_backend_mem_ext", nm_proc.stdout)
                self.assertNotIn("__stop_litenpu_reg_backend_mem_ext", nm_proc.stdout)

    def test_05_linux_backends_init_compile_and_strong_override(self) -> None:
        cc = self._require_cc()
        init_src = _REPO_ROOT / "driver" / "backends" / "linux_backends_init.c"
        init_obj = self.work / "linux_backends_init.o"
        proc = self._run([
            cc,
            "-std=gnu99",
            "-fPIC", "-fvisibility=hidden",
            "-Wall", "-Wextra", "-Werror",
            "-I", str(get_driver_include_dir()),
            "-I", str(get_driver_internal_include_dir()),
            "-I", str(_REPO_ROOT / "driver" / "common"),
            "-c", str(init_src),
            "-o", str(init_obj),
        ])
        self.assertEqual(proc.returncode, 0, f"linux_backends_init.c compile failed:\n{proc.stderr}")

        # Stub the external symbols referenced by linux_backends_init.c and verify:
        #   (a) weak fallback works standalone (pre-D1.1b Linux library link)
        #   (b) strong registry definition overrides weak cleanly (D1.1b litenpu_bo.c link)
        stub_body = """
#include <stdio.h>
#include "litenpu_backend.h"
#include "litenpu_linux.h"

static const litenpu_backend_ops_t g_stub_npu_ops = {
    "npu", NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
};

const litenpu_backend_ops_t *litenpu_backend_npu_dev_ops(void) { return &g_stub_npu_ops; }
int litenpu_get_default_platform_hooks(litenpu_platform_hooks_t *out)
{
    if (out != NULL) { out->user_ctx = NULL; }
    return LITENPU_OK;
}
int litenpu_register_backend(const char *scheme, const litenpu_backend_ops_t *ops)
{
    (void)scheme; (void)ops;
    return LITENPU_OK;
}

#ifdef WITH_STRONG_REGISTRY
LITENPU_DEFINE_BACKEND_MEM_EXT_REGISTRY()
#endif

int main(void)
{
    litenpu_backend_mem_ext_ops_t ext = {
        LITENPU_BACKEND_MEM_EXT_ABI_VERSION,
        LITENPU_BACKEND_MEM_EXT_STRUCT_SIZE,
        LITENPU_BO_CAP_HOST_VISIBLE | LITENPU_BO_CAP_DEVICE_ONLY,
        0u,
        NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
    };
    if (litenpu_linux_init() != LITENPU_OK) { return 1; }
    if (litenpu_backend_mem_ext_lookup(&g_stub_npu_ops) != NULL) { return 2; }
    if (litenpu_backend_mem_ext_register_explicit(&g_stub_npu_ops, &ext) != LITENPU_OK) { return 3; }
    if (litenpu_backend_mem_ext_lookup(&g_stub_npu_ops) != &ext) { return 4; }
    if (litenpu_backend_mem_ext_unregister_explicit(&g_stub_npu_ops) != LITENPU_OK) { return 5; }
    if (litenpu_backend_mem_ext_lookup(&g_stub_npu_ops) != NULL) { return 6; }
    return 0;
}
"""
        for mode, extra_defs in (("weak_fallback", []), ("strong_override", ["-DWITH_STRONG_REGISTRY=1"])):
            stub_src = self.work / f"linux_init_link_{mode}.c"
            stub_bin = self.work / f"linux_init_link_{mode}"
            stub_src.write_text(stub_body, encoding="utf-8")
            link_proc = self._run([
                cc,
                "-std=gnu99",
                "-Wall", "-Wextra", "-Werror",
                *extra_defs,
                "-I", str(get_driver_include_dir()),
                "-I", str(get_driver_internal_include_dir()),
                str(stub_src), str(init_obj),
                "-o", str(stub_bin),
            ])
            self.assertEqual(
                link_proc.returncode,
                0,
                f"linux_backends_init link ({mode}) failed:\n{link_proc.stderr}",
            )
            run_proc = self._run([str(stub_bin)])
            self.assertEqual(
                run_proc.returncode,
                0,
                f"linux_backends_init run ({mode}) failed (rc={run_proc.returncode}):\n{run_proc.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
