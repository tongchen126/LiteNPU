#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause

"""Stage 1 WP D1.5 tests: Mock & Bare-Metal `litenpu_backend_mem_ext_ops_t` implementations.

Standalone C99/RV32 verification harnesses (independent of `litenpu_bo.c` so D1.1b
and D1.5 remain cleanly decoupled):
  1. Mock backend (`driver/backends/backend_mock.c`):
     - Frozen `litenpu_backend_ops_t` v1 layout untouched.
     - Link-time section discovery + `litenpu_backend_mem_ext_validate` pass.
     - `get_alloc_caps` (64B struct) for both shared (`device_local=0`) and discrete
       (`device_local=1`) mock configurations.
     - `mem_alloc_ex` for `HOST_VISIBLE` (`flags=0`) and `DEVICE_ONLY` (`host_ptr == NULL`
       + valid 64-bit `dev_addr`), unknown-flag/zero-size/bad-align rejection, and slab
       `realloc` handle stability under ASAN/UBSAN.
     - `mem_write` / `mem_read` exact roundtrip across full, partial, and unaligned
       offsets plus bounds/overflow/zero-size/stale-handle rejection.
     - `mem_sync64` on `DEVICE_ONLY` returns `LITENPU_ERR_UNSUPPORTED_OP`.
     - Direct 0-ULP mock tile execution on `DEVICE_ONLY` buffers (`host_ptr == NULL`)
       and zero-copy `IMPORTED_USERPTR` buffers (including RO write protection).
     - `mem_import_userptr` positive (RO + RW) and negative (unaligned, unknown flag,
       zero size, NULL ptr, discrete `device_local=1`), plus ASAN proof that
       `mem_free_ex` and `close` NEVER free caller memory.
  2. Explicit non-section mode (`LITENPU_CFG_USE_LINK_TIME_REGISTRY=0`):
     - Both `backend_mock.o` and `backend_baremetal.o` emit zero linker-section
       symbols (`__start_litenpu_reg_backend_mem_ext` / `__stop_*`).
     - Explicit registration makes both extensions lookup-capable and supports
       unregister -> NULL fallback cleanly.
  3. Bare-metal backend (`driver/backends/backend_baremetal.c`) host runtime:
     - Validation, 64B `get_alloc_caps` (`mem_is_device_local=0`, `HOST_VISIBLE |
       SUBVIEW | BO_RW`), `DEVICE_ONLY` and `mem_import_userptr` return
       `LITENPU_ERR_UNSUPPORTED_OP`, `HOST_VISIBLE` `mem_alloc_ex`/`mem_free_ex`
       delegation + handle stability across block splits/coalescing.
     - `mem_write` / `mem_read` validated copy (logical-size bounds, unaligned
       offsets, overflow rejection) + cache maintenance / fence observation.
  4. Bare-metal freestanding RV32 (`riscv64-unknown-elf-gcc`) compile & audit:
     - Compiles with `-std=c99 -ffreestanding -march=rv32im -mabi=ilp32 -Wall -Wextra -Werror`
       in both section and non-section modes and with signed LiteX `MAIN_RAM_BASE`/`SIZE`.
     - Zero heap/libc/64-bit-division undefined symbols via `riscv64-unknown-elf-nm`.
     - Links cleanly with `deploy/baremetal/linker.ld` keeping `_fdata == _fdata_rom`.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DRIVER_DIR = _REPO_ROOT / "driver"
_SOURCES_MK = _DRIVER_DIR / "sources.mk"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from litenpu.common import get_build_dir, get_tool_env  # noqa: E402
from litenpu.driver import (  # noqa: E402
    get_driver_backends_dir,
    get_driver_common_dir,
    get_driver_include_dir,
    get_driver_internal_include_dir,
)

_FORBIDDEN_RV32_UNDEF_SYMS = frozenset({
    "malloc",
    "free",
    "calloc",
    "realloc",
    "aligned_alloc",
    "posix_memalign",
    "sbrk",
    "_sbrk",
    "_malloc_r",
    "_free_r",
    "_calloc_r",
    "_realloc_r",
    "_sbrk_r",
    "printf",
    "fprintf",
    "snprintf",
    "vsnprintf",
    "fopen",
    "fclose",
    "open",
    "close",
    "read",
    "write",
    "mmap",
    "munmap",
    "ioctl",
    "pthread_create",
    "pthread_mutex_lock",
    "__udivdi3",
    "__umoddi3",
    "__divdi3",
    "__moddi3",
})


def _find_tool(env_var: str, *names: str, path: str | None = None) -> str | None:
    candidate = os.environ.get(env_var, "").strip()
    if candidate:
        resolved = shutil.which(candidate, path=path)
        return resolved or candidate
    for name in names:
        resolved = shutil.which(name, path=path)
        if resolved:
            return resolved
    return None


def _manifest_sources(var_name: str) -> list[Path]:
    """Resolve a make source variable from canonical `driver/sources.mk`."""
    if not _SOURCES_MK.is_file():
        raise AssertionError(f"canonical driver source manifest missing: {_SOURCES_MK}")
    clean_lines: list[str] = []
    for raw in _SOURCES_MK.read_text(encoding="utf-8").splitlines():
        if raw.lstrip().startswith("#"):
            clean_lines.append("")
        else:
            clean_lines.append(raw.split("#", 1)[0])
    text = "\n".join(clean_lines).replace("\\\n", " ")
    match = re.search(
        rf"(?m)^\s*{re.escape(var_name)}\s*(?::=|\+=|=)\s*(.*)$",
        text,
    )
    if match is None:
        raise AssertionError(f"{var_name} missing from canonical driver/sources.mk")
    expr = match.group(1).strip().replace("$(LITENPU_DRIVER_DIR)", str(_DRIVER_DIR))

    def _expand_wildcard(m: re.Match[str]) -> str:
        expanded = sorted(glob.glob(m.group(1)))
        if not expanded:
            raise AssertionError(f"{var_name} wildcard matched no sources: {m.group(1)}")
        return " ".join(expanded)

    expr = re.sub(r"\$\(wildcard\s+([^()]+)\)", _expand_wildcard, expr)
    expr = re.sub(
        r"\$\(sort\s+([^()]*)\)",
        lambda m: " ".join(sorted(m.group(1).split())),
        expr,
    )
    sources: list[Path] = []
    for token in expr.split():
        path = Path(token)
        if not path.is_absolute():
            path = _REPO_ROOT / path
        if not path.is_file():
            raise AssertionError(f"{_SOURCES_MK} source does not exist: {path}")
        if path not in sources:
            sources.append(path)
    if not sources:
        raise AssertionError(f"{_SOURCES_MK} missing non-empty {var_name}")
    return sources


class D15BackendMemExtImplTest(unittest.TestCase):
    """Verify WP D1.5 mock & bare-metal `litenpu_backend_mem_ext_ops_t` implementations."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.env = get_tool_env(include_vivado=False)
        tool_path = cls.env.get("PATH")
        cls.cc = _find_tool("CC", "gcc", "cc", "clang", path=tool_path)
        cls.nm = _find_tool("NM", "nm", path=tool_path)
        cls.rv_gcc = shutil.which("riscv64-unknown-elf-gcc", path=tool_path)
        cls.rv_nm = shutil.which("riscv64-unknown-elf-nm", path=tool_path)
        cls.rv_objdump = shutil.which("riscv64-unknown-elf-objdump", path=tool_path)

        cls.work = get_build_dir("verify", "test_d1_5_backend_mem_ext_impl")
        shutil.rmtree(cls.work, ignore_errors=True)
        cls.work.mkdir(parents=True, exist_ok=True)

        cls.inc_dir = Path(get_driver_include_dir())
        cls.int_dir = Path(get_driver_internal_include_dir())
        cls.com_dir = Path(get_driver_common_dir())
        cls.bak_dir = Path(get_driver_backends_dir())
        cls.mock_srcs = _manifest_sources("LITENPU_DRIVER_BACKEND_MOCK_SRCS")
        cls.baremetal_srcs = _manifest_sources("LITENPU_DRIVER_BACKEND_BAREMETAL_SRCS")

        cls.inc_flags = [
            f"-I{cls.inc_dir}",
            f"-I{cls.int_dir}",
            f"-I{cls.com_dir}",
            f"-I{cls.bak_dir}",
        ]

    def _run(
        self,
        cmd: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout: int = 60,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            cmd,
            env=env if env is not None else self.env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    def _require_cc(self) -> str:
        if self.cc is None:
            self.skipTest("host C compiler unavailable")
        return self.cc

    def _asan_env(self) -> dict[str, str]:
        run_env = dict(self.env)
        run_env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
        run_env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
        return run_env

    def test_01_mock_mem_ext_section_and_operations_asan_ubsan(self) -> None:
        cc = self._require_cc()
        probe_dir = self.work / "mock_ext"
        probe_dir.mkdir(parents=True, exist_ok=True)
        harness_c = probe_dir / "mock_ext_harness.c"
        harness_bin = probe_dir / "mock_ext_harness"

        harness_c.write_text(
            r"""
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_internal.h"
#include "litenpu_hw_desc_contract_gen.h"

extern const litenpu_backend_mem_ext_ops_t *litenpu_backend_mock_mem_ext_ops(void);

LITENPU_DEFINE_BACKEND_MEM_EXT_REGISTRY()

/* Frozen backend_ops v1 layout must remain completely untouched. */
LITENPU_STATIC_ASSERT(LITENPU_BACKEND_OPS_ABI_VERSION == 1u, d15_mock_v1_abi);
LITENPU_STATIC_ASSERT(LITENPU_BACKEND_OPS_PTR_FIELDS == 12u, d15_mock_v1_ptrs);
LITENPU_STATIC_ASSERT(sizeof(litenpu_backend_ops_t) == (12u * sizeof(void *)), d15_mock_v1_size);

#define CHECK(cond, code) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL mock_ext step %d: %s\n", (code), #cond); \
        return (code); \
    } \
} while (0)

static uint32_t run_copy2d_tile(
    const litenpu_backend_ops_t *ops,
    void                        *bctx,
    litenpu_dev_addr_t           src_dev,
    litenpu_dev_addr_t           dst_dev,
    uint32_t                     rows,
    uint32_t                     row_bytes)
{
    uint32_t flags =
        (((uint32_t)LP_HWD_OP_MODE_DMA_2D_OP) << LP_HWD_FLAGS_OP_MODE_SHIFT) |
        (((uint32_t)LP_HWD_DTYPE_INT8)        << LP_HWD_FLAGS_IN_DTYPE_SHIFT) |
        (((uint32_t)LP_HWD_DTYPE_INT8)        << LP_HWD_FLAGS_W_DTYPE_SHIFT) |
        ((rows & LP_HWD_FLAGS_M_VALID_MASK)   << LP_HWD_FLAGS_M_VALID_SHIFT) |
        (((uint32_t)LP_HWD_DTYPE_INT8)        << LP_HWD_FLAGS_OUT_DTYPE_SHIFT);
    uint32_t addr_cfg =
        (((uint32_t)LP_HWD_SPACE_INPUT)  << LP_HWD_ADDR_SPACE_CFG_IN_SPACE_SHIFT) |
        (((uint32_t)LP_HWD_SPACE_OUTPUT) << LP_HWD_ADDR_SPACE_CFG_OUT_SPACE_SHIFT);

    ops->reg_write32(bctx, 0u, LITENPU_REG_CTRL, LITENPU_CTRL_SOFT_RESET);
    ops->reg_write32(bctx, 0u, LITENPU_REG_BASE_REG0_LO + (LP_HWD_SPACE_INPUT * 8u),
                     (uint32_t)(src_dev & 0xFFFFFFFFULL));
    ops->reg_write32(bctx, 0u, LITENPU_REG_BASE_REG0_HI + (LP_HWD_SPACE_INPUT * 8u),
                     (uint32_t)(src_dev >> 32));
    ops->reg_write32(bctx, 0u, LITENPU_REG_BASE_REG0_LO + (LP_HWD_SPACE_OUTPUT * 8u),
                     (uint32_t)(dst_dev & 0xFFFFFFFFULL));
    ops->reg_write32(bctx, 0u, LITENPU_REG_BASE_REG0_HI + (LP_HWD_SPACE_OUTPUT * 8u),
                     (uint32_t)(dst_dev >> 32));

    ops->reg_write32(bctx, 0u, LITENPU_REG_FLAGS, flags);
    ops->reg_write32(bctx, 0u, LITENPU_REG_IN_BASE, 0u);
    ops->reg_write32(bctx, 0u, LITENPU_REG_WEIGHT_BASE, 0u);
    ops->reg_write32(bctx, 0u, LITENPU_REG_EPI_BASE, 0u);
    ops->reg_write32(bctx, 0u, LITENPU_REG_OUT_BASE, 0u);
    ops->reg_write32(bctx, 0u, LITENPU_REG_IN_ROW_STRIDE, row_bytes);
    ops->reg_write32(bctx, 0u, LITENPU_REG_OUT_ROW_STRIDE, row_bytes);
    ops->reg_write32(bctx, 0u, LITENPU_REG_K_LEN, row_bytes);
    ops->reg_write32(bctx, 0u, LITENPU_REG_QUANT_CFG, 0u);
    ops->reg_write32(bctx, 0u, LITENPU_REG_IN2_BASE, 0u);
    ops->reg_write32(bctx, 0u, LITENPU_REG_IN2_STRIDE, 0u);
    ops->reg_write32(bctx, 0u, LITENPU_REG_SPATIAL_CFG, rows);
    ops->reg_write32(bctx, 0u, LITENPU_REG_WINDOW_CFG, LP_HWD_DMA_SUBMODE_COPY_2D);
    ops->reg_write32(bctx, 0u, LITENPU_REG_PAD_ZP_CFG, 0u);
    ops->reg_write32(bctx, 0u, LITENPU_REG_TILE_COORD, 0u);
    ops->reg_write32(bctx, 0u, LITENPU_REG_ADDR_SPACE_CFG, addr_cfg);
    ops->reg_write32(bctx, 0u, LITENPU_REG_CTRL, LITENPU_CTRL_START);
    return ops->reg_read32(bctx, 0u, LITENPU_REG_STATUS);
}

int main(void)
{
    const litenpu_backend_ops_t *ops = litenpu_backend_mock_ops();
    const litenpu_backend_mem_ext_ops_t *ext = litenpu_backend_mem_ext_lookup(ops);
    const uint32_t expected_all_caps =
        LITENPU_BO_CAP_HOST_VISIBLE |
        LITENPU_BO_CAP_DEVICE_ONLY |
        LITENPU_BO_CAP_SUBVIEW |
        LITENPU_BO_CAP_BO_RW |
        LITENPU_BO_CAP_IMPORT_USERPTR |
        LITENPU_BO_CAP_DEVICE_ONLY_DIRECT_IO;
    void *bctx_shared = NULL;
    void *bctx_local = NULL;
    litenpu_bo_alloc_caps_t caps;
    int rc;

    /* 1. Link-time section discovery & structural validation */
    CHECK(ops != NULL, 1);
    CHECK(ext != NULL, 2);
    CHECK(ext == litenpu_backend_mock_mem_ext_ops(), 3);
    CHECK(litenpu_backend_mem_ext_validate(ext) == ext, 4);
    CHECK(ext->abi_version == LITENPU_BACKEND_MEM_EXT_ABI_VERSION, 5);
    CHECK(ext->struct_size == sizeof(litenpu_backend_mem_ext_ops_t), 6);
    CHECK(ext->caps == expected_all_caps, 7);
    CHECK(ext->reserved0 == 0u, 8);
    CHECK(ext->get_alloc_caps != NULL, 9);
    CHECK(ext->mem_alloc_ex != NULL, 10);
    CHECK(ext->mem_free_ex != NULL, 11);
    CHECK(ext->mem_write != NULL, 12);
    CHECK(ext->mem_read != NULL, 13);
    CHECK(ext->mem_import_userptr != NULL, 14);
    CHECK(ext->mem_import_dmabuf != NULL, 15);
    CHECK(ext->mem_export_dmabuf != NULL, 16);

    /* 2. Open shared-memory mock (`device_local=0`) and discrete VRAM mock (`device_local=1`, >4GB) */
    CHECK(ops->open("mock://?cores=1&device_local=0&vram=0x1000000&features=0x0f",
                    NULL, &bctx_shared) == LITENPU_OK, 20);
    CHECK(ops->open("mock://?cores=1&device_local=1&base=0x200000000&vram=0x2000000&features=0x0f",
                    NULL, &bctx_local) == LITENPU_OK, 21);

    /* 3. `get_alloc_caps` checks */
    CHECK(ext->get_alloc_caps(NULL, &caps) == LITENPU_ERR_NULL_PTR, 22);
    CHECK(ext->get_alloc_caps(bctx_shared, NULL) == LITENPU_ERR_NULL_PTR, 23);

    memset(&caps, 0xAA, sizeof(caps));
    CHECK(ext->get_alloc_caps(bctx_shared, &caps) == LITENPU_OK, 24);
    CHECK(caps.abi_version == LITENPU_BO_ALLOC_CAPS_ABI_VERSION, 25);
    CHECK(caps.struct_size == 64u, 26);
    CHECK(caps.caps == expected_all_caps, 27);
    CHECK(caps.supported_alloc_flags == LITENPU_BO_FLAG_DEVICE_ONLY, 28);
    CHECK(caps.supported_import_flags == LITENPU_BO_IMPORT_FLAG_WRITE, 29);
    CHECK(caps.min_align_bytes == 64u, 30);
    CHECK(caps.userptr_align_bytes == 64u, 31);
    CHECK(caps.mem_is_device_local == 0u, 32);
    CHECK(caps.max_alloc_bytes == 0x1000000ULL, 33);
    CHECK(caps.reserved[0] == 0ULL && caps.reserved[1] == 0ULL && caps.reserved[2] == 0ULL, 34);

    memset(&caps, 0xAA, sizeof(caps));
    CHECK(ext->get_alloc_caps(bctx_local, &caps) == LITENPU_OK, 35);
    CHECK(caps.abi_version == LITENPU_BO_ALLOC_CAPS_ABI_VERSION, 36);
    CHECK(caps.struct_size == 64u, 37);
    CHECK((caps.caps & LITENPU_BO_CAP_IMPORT_USERPTR) == 0u, 38);
    CHECK((caps.caps & LITENPU_BO_CAP_DEVICE_ONLY) != 0u, 39);
    CHECK((caps.caps & LITENPU_BO_CAP_DEVICE_ONLY_DIRECT_IO) != 0u, 40);
    CHECK(caps.supported_alloc_flags == LITENPU_BO_FLAG_DEVICE_ONLY, 41);
    CHECK(caps.supported_import_flags == 0u, 42);
    CHECK(caps.min_align_bytes == 64u, 43);
    CHECK(caps.userptr_align_bytes == 0u, 44);
    CHECK(caps.mem_is_device_local == 1u, 45);
    CHECK(caps.max_alloc_bytes == 0x2000000ULL, 46);
    CHECK(caps.reserved[0] == 0ULL && caps.reserved[1] == 0ULL && caps.reserved[2] == 0ULL, 47);

    /* 4. `mem_alloc_ex` positive + negative + `DEVICE_ONLY` host_ptr==NULL + >4GB dev_addr */
    {
        litenpu_mem_kind_t kind = LITENPU_MEM_KIND_ONCHIP;
        litenpu_dev_addr_t dev_hv = LITENPU_DEV_ADDR_INVALID;
        litenpu_dev_addr_t dev_do = LITENPU_DEV_ADDR_INVALID;
        void *host_hv = NULL;
        void *host_do = (void *)(uintptr_t)0x1234u;
        void *hdl_hv = NULL;
        void *hdl_do = NULL;
        uint8_t src[128], dst[128], patch[17], verify[128];
        size_t i;

        /* Negatives */
        CHECK(ext->mem_alloc_ex(NULL, 128u, 64u, 0u, 0u, &kind, &dev_hv, &host_hv, &hdl_hv) ==
              LITENPU_ERR_NULL_PTR, 50);
        CHECK(ext->mem_alloc_ex(bctx_local, 128u, 64u, 0u, 1u, &kind, &dev_hv, &host_hv, &hdl_hv) ==
              LITENPU_ERR_INVALID_ARG, 51);
        CHECK(dev_hv == LITENPU_DEV_ADDR_INVALID && host_hv == NULL && hdl_hv == NULL, 52);
        CHECK(ext->mem_alloc_ex(bctx_local, 128u, 64u, 0u, LITENPU_BO_IMPORT_FLAG_WRITE,
                                &kind, &dev_hv, &host_hv, &hdl_hv) == LITENPU_ERR_INVALID_ARG, 53);
        CHECK(ext->mem_alloc_ex(bctx_local, 128u, 64u, 0u, LITENPU_BO_FLAG_DEVICE_ONLY | 1u,
                                &kind, &dev_hv, &host_hv, &hdl_hv) == LITENPU_ERR_INVALID_ARG, 54);
        CHECK(ext->mem_alloc_ex(bctx_local, 0u, 64u, 0u, 0u, &kind, &dev_hv, &host_hv, &hdl_hv) ==
              LITENPU_ERR_INVALID_ARG, 55);
        CHECK(ext->mem_alloc_ex(bctx_local, 128u, 96u, 0u, 0u, &kind, &dev_hv, &host_hv, &hdl_hv) ==
              LITENPU_ERR_ALIGNMENT, 56);

        /* HOST_VISIBLE in discrete mode */
        rc = ext->mem_alloc_ex(bctx_local, 128u, 64u, 3u, 0u, &kind, &dev_hv, &host_hv, &hdl_hv);
        CHECK(rc == LITENPU_OK, 57);
        CHECK(kind == LITENPU_MEM_KIND_HOST_VISIBLE, 58);
        CHECK(host_hv != NULL && hdl_hv != NULL && dev_hv >= 0x200000000ULL, 59);

        /* DEVICE_ONLY in discrete >4GB mode: host_ptr MUST be NULL */
        rc = ext->mem_alloc_ex(bctx_local, 128u, 64u, 3u, LITENPU_BO_FLAG_DEVICE_ONLY,
                               &kind, &dev_do, &host_do, &hdl_do);
        CHECK(rc == LITENPU_OK, 60);
        CHECK(kind == LITENPU_MEM_KIND_DEVICE_ONLY, 61);
        CHECK(host_do == NULL, 62);
        CHECK(hdl_do != NULL && dev_do >= 0x200000000ULL && dev_do != dev_hv, 63);

        /* mem_sync64 on DEVICE_ONLY MUST return LITENPU_ERR_UNSUPPORTED_OP */
        CHECK(ops->mem_sync64(bctx_local, dev_do, NULL, 128u, LITENPU_SYNC_TO_DEV) ==
              LITENPU_ERR_UNSUPPORTED_OP, 64);
        CHECK(ops->mem_sync64(bctx_local, dev_do, src, 128u, LITENPU_SYNC_FROM_DEV) ==
              LITENPU_ERR_UNSUPPORTED_OP, 65);
        CHECK(ops->mem_sync64(bctx_local, dev_do, NULL, 0u, LITENPU_SYNC_TO_DEV) ==
              LITENPU_ERR_UNSUPPORTED_OP, 66);

        /* Full + partial unaligned mem_write/mem_read roundtrip on DEVICE_ONLY */
        for (i = 0u; i < sizeof(src); ++i) {
            src[i] = (uint8_t)((i * 7u + 13u) & 0xFFu);
        }
        CHECK(ext->mem_write(bctx_local, hdl_do, 0u, src, sizeof(src)) == LITENPU_OK, 67);
        memset(dst, 0, sizeof(dst));
        CHECK(ext->mem_read(bctx_local, hdl_do, 0u, dst, sizeof(dst)) == LITENPU_OK, 68);
        CHECK(memcmp(src, dst, sizeof(src)) == 0, 69);

        for (i = 0u; i < sizeof(patch); ++i) {
            patch[i] = (uint8_t)(0xE0u + i);
        }
        CHECK(ext->mem_write(bctx_local, hdl_do, 3u, patch, sizeof(patch)) == LITENPU_OK, 70);
        memcpy(verify, src, sizeof(verify));
        memcpy(verify + 3u, patch, sizeof(patch));
        memset(dst, 0, sizeof(dst));
        CHECK(ext->mem_read(bctx_local, hdl_do, 0u, dst, sizeof(dst)) == LITENPU_OK, 71);
        CHECK(memcmp(verify, dst, sizeof(verify)) == 0, 72);

        memset(dst, 0, sizeof(dst));
        CHECK(ext->mem_read(bctx_local, hdl_do, 3u, dst, sizeof(patch)) == LITENPU_OK, 73);
        CHECK(memcmp(patch, dst, sizeof(patch)) == 0, 74);

        /* Single-byte edge write/read at last byte */
        patch[0] = 0x5Au;
        CHECK(ext->mem_write(bctx_local, hdl_do, 127u, patch, 1u) == LITENPU_OK, 75);
        dst[0] = 0u;
        CHECK(ext->mem_read(bctx_local, hdl_do, 127u, dst, 1u) == LITENPU_OK, 76);
        CHECK(dst[0] == 0x5Au, 77);

        /* HOST_VISIBLE mem_write/mem_read updates both dev_buf & host_buf */
        CHECK(ext->mem_write(bctx_local, hdl_hv, 5u, patch, sizeof(patch)) == LITENPU_OK, 78);
        CHECK(memcmp((const uint8_t *)host_hv + 5u, patch, sizeof(patch)) == 0, 79);
        memset(dst, 0, sizeof(dst));
        CHECK(ext->mem_read(bctx_local, hdl_hv, 5u, dst, sizeof(patch)) == LITENPU_OK, 80);
        CHECK(memcmp(dst, patch, sizeof(patch)) == 0, 81);

        /* Bounds, overflow, zero-size, NULL, and stale-handle rejections */
        CHECK(ext->mem_write(bctx_local, hdl_do, 0u, src, 0u) == LITENPU_ERR_INVALID_ARG, 82);
        CHECK(ext->mem_read(bctx_local, hdl_do, 0u, dst, 0u) == LITENPU_ERR_INVALID_ARG, 83);
        CHECK(ext->mem_write(bctx_local, hdl_do, 128u, src, 1u) == LITENPU_ERR_BOUNDS, 84);
        CHECK(ext->mem_write(bctx_local, hdl_do, 120u, src, 9u) == LITENPU_ERR_BOUNDS, 85);
        CHECK(ext->mem_write(bctx_local, hdl_do, ~(uint64_t)0ULL, src, 1u) == LITENPU_ERR_BOUNDS, 86);
        CHECK(ext->mem_read(bctx_local, hdl_do, 128u, dst, 1u) == LITENPU_ERR_BOUNDS, 87);
        CHECK(ext->mem_read(bctx_local, hdl_do, 127u, dst, 2u) == LITENPU_ERR_BOUNDS, 88);
        CHECK(ext->mem_read(bctx_local, hdl_do, ~(uint64_t)0ULL, dst, 1u) == LITENPU_ERR_BOUNDS, 89);
        CHECK(ext->mem_write(bctx_local, NULL, 0u, src, 4u) == LITENPU_ERR_NULL_PTR, 90);
        CHECK(ext->mem_write(bctx_local, hdl_do, 0u, NULL, 4u) == LITENPU_ERR_NULL_PTR, 91);
        CHECK(ext->mem_read(bctx_local, NULL, 0u, dst, 4u) == LITENPU_ERR_NULL_PTR, 92);
        CHECK(ext->mem_read(bctx_local, hdl_do, 0u, NULL, 4u) == LITENPU_ERR_NULL_PTR, 93);

        /* Direct 0-ULP tile execution on DEVICE_ONLY BOs (host_ptr == NULL on both src & dst!) */
        {
            litenpu_mem_kind_t out_kind = LITENPU_MEM_KIND_ONCHIP;
            litenpu_dev_addr_t dev_do_out = LITENPU_DEV_ADDR_INVALID;
            void *host_do_out = (void *)(uintptr_t)0x99u;
            void *hdl_do_out = NULL;
            uint32_t st;

            CHECK(ext->mem_alloc_ex(bctx_local, 128u, 64u, 4u, LITENPU_BO_FLAG_DEVICE_ONLY,
                                    &out_kind, &dev_do_out, &host_do_out, &hdl_do_out) == LITENPU_OK, 94);
            CHECK(out_kind == LITENPU_MEM_KIND_DEVICE_ONLY && host_do_out == NULL, 95);

            CHECK(ext->mem_write(bctx_local, hdl_do, 0u, src, 128u) == LITENPU_OK, 96);
            st = run_copy2d_tile(ops, bctx_local, dev_do, dev_do_out, 4u, 32u);
            CHECK(st == LITENPU_STATUS_DONE, 97);

            memset(dst, 0, sizeof(dst));
            CHECK(ext->mem_read(bctx_local, hdl_do_out, 0u, dst, 128u) == LITENPU_OK, 98);
            CHECK(memcmp(src, dst, 128u) == 0, 99);

            ext->mem_free_ex(bctx_local, hdl_do_out, LITENPU_MEM_KIND_DEVICE_ONLY);
            CHECK(ext->mem_read(bctx_local, hdl_do_out, 0u, dst, 4u) == LITENPU_ERR_NOT_FOUND, 100);
        }

        /* Stress slab array realloc (>20 allocs) and verify early hdl_do/hdl_hv stay valid! */
        {
            void *extra_hdls[24];
            litenpu_mem_kind_t ek;
            litenpu_dev_addr_t ed;
            void *eh;
            for (i = 0u; i < 24u; ++i) {
                CHECK(ext->mem_alloc_ex(bctx_local, 64u, 64u, 0u, LITENPU_BO_FLAG_DEVICE_ONLY,
                                        &ek, &ed, &eh, &extra_hdls[i]) == LITENPU_OK, 101);
                CHECK(eh == NULL && extra_hdls[i] != NULL, 102);
            }
            memset(dst, 0, sizeof(dst));
            CHECK(ext->mem_read(bctx_local, hdl_do, 0u, dst, 128u) == LITENPU_OK, 103);
            CHECK(memcmp(src, dst, 128u) == 0, 104);
            for (i = 0u; i < 24u; ++i) {
                ext->mem_free_ex(bctx_local, extra_hdls[i], LITENPU_MEM_KIND_DEVICE_ONLY);
            }
        }

        ext->mem_free_ex(bctx_local, hdl_hv, LITENPU_MEM_KIND_HOST_VISIBLE);
        ext->mem_free_ex(bctx_local, hdl_do, LITENPU_MEM_KIND_DEVICE_ONLY);
        CHECK(ext->mem_write(bctx_local, hdl_do, 0u, src, 4u) == LITENPU_ERR_NOT_FOUND, 105);
    }

    /* 5. `mem_import_userptr`: positive zero-copy + RO/RW protection + negatives + no-free */
    {
        void *raw_in = NULL;
        void *raw_out = NULL;
        void *raw_close = NULL;
        uint8_t *user_in;
        uint8_t *user_out;
        uint8_t *user_close;
        litenpu_dev_addr_t dev_in = LITENPU_DEV_ADDR_INVALID;
        litenpu_dev_addr_t dev_out = LITENPU_DEV_ADDR_INVALID;
        litenpu_dev_addr_t dev_close = LITENPU_DEV_ADDR_INVALID;
        void *hdl_in = NULL;
        void *hdl_out = NULL;
        void *hdl_close = NULL;
        uint8_t tmp[128];
        uint32_t st;
        size_t i;

        CHECK(posix_memalign(&raw_in, 64u, 256u) == 0 && raw_in != NULL, 110);
        CHECK(posix_memalign(&raw_out, 64u, 256u) == 0 && raw_out != NULL, 111);
        CHECK(posix_memalign(&raw_close, 64u, 128u) == 0 && raw_close != NULL, 112);
        user_in = (uint8_t *)raw_in;
        user_out = (uint8_t *)raw_out;
        user_close = (uint8_t *)raw_close;
        for (i = 0u; i < 256u; ++i) {
            user_in[i] = (uint8_t)((i * 3u + 5u) & 0xFFu);
            user_out[i] = 0x11u;
        }
        memset(user_close, 0x7Cu, 128u);

        /* Negatives: NULL, bad flags, zero size, unaligned pointers, discrete device_local=1 */
        CHECK(ext->mem_import_userptr(NULL, 3u, user_in, 128u, 0u, &dev_in, &hdl_in) ==
              LITENPU_ERR_NULL_PTR, 113);
        CHECK(ext->mem_import_userptr(bctx_shared, 3u, NULL, 128u, 0u, &dev_in, &hdl_in) ==
              LITENPU_ERR_NULL_PTR, 114);
        CHECK(ext->mem_import_userptr(bctx_shared, 3u, user_in, 128u, 0u, NULL, &hdl_in) ==
              LITENPU_ERR_NULL_PTR, 115);
        CHECK(ext->mem_import_userptr(bctx_shared, 3u, user_in, 128u, 0u, &dev_in, NULL) ==
              LITENPU_ERR_NULL_PTR, 116);
        CHECK(ext->mem_import_userptr(bctx_shared, 3u, user_in, 0u, 0u, &dev_in, &hdl_in) ==
              LITENPU_ERR_INVALID_ARG, 117);
        CHECK(ext->mem_import_userptr(bctx_shared, 3u, user_in, 128u, 1u, &dev_in, &hdl_in) ==
              LITENPU_ERR_INVALID_ARG, 118);
        CHECK(ext->mem_import_userptr(bctx_shared, 3u, user_in, 128u, LITENPU_BO_FLAG_DEVICE_ONLY,
                                      &dev_in, &hdl_in) == LITENPU_ERR_INVALID_ARG, 119);
        CHECK(ext->mem_import_userptr(bctx_shared, 3u, user_in + 1u, 128u, 0u, &dev_in, &hdl_in) ==
              LITENPU_ERR_ALIGNMENT, 120);
        CHECK(ext->mem_import_userptr(bctx_shared, 3u, user_in + 32u, 128u, 0u, &dev_in, &hdl_in) ==
              LITENPU_ERR_ALIGNMENT, 121);
        CHECK(ext->mem_import_userptr(bctx_local, 3u, user_in, 128u, 0u, &dev_in, &hdl_in) ==
              LITENPU_ERR_UNSUPPORTED_OP, 122);

        /* Positive RO import (`flags == 0`) and RW import (`LITENPU_BO_IMPORT_FLAG_WRITE`) */
        CHECK(ext->mem_import_userptr(bctx_shared, 3u, user_in, 128u, 0u, &dev_in, &hdl_in) ==
              LITENPU_OK, 123);
        CHECK(dev_in != LITENPU_DEV_ADDR_INVALID && hdl_in != NULL, 124);

        CHECK(ext->mem_import_userptr(bctx_shared, 4u, user_out, 128u, LITENPU_BO_IMPORT_FLAG_WRITE,
                                      &dev_out, &hdl_out) == LITENPU_OK, 125);
        CHECK(dev_out != LITENPU_DEV_ADDR_INVALID && hdl_out != NULL && dev_out != dev_in, 126);

        /* Zero-copy mutation visible immediately via mem_read & tile execution */
        user_in[7] = 0xABu;
        memset(tmp, 0, sizeof(tmp));
        CHECK(ext->mem_read(bctx_shared, hdl_in, 0u, tmp, 128u) == LITENPU_OK, 127);
        CHECK(tmp[7] == 0xABu && memcmp(tmp, user_in, 128u) == 0, 128);

        /* RO userptr rejects mem_write & device tile write; RW userptr accepts both */
        CHECK(ext->mem_write(bctx_shared, hdl_in, 0u, tmp, 16u) == LITENPU_ERR_UNSUPPORTED_OP, 129);
        st = run_copy2d_tile(ops, bctx_shared, dev_in, dev_out, 4u, 32u);
        CHECK(st == LITENPU_STATUS_DONE, 130);
        CHECK(memcmp(user_out, user_in, 128u) == 0, 131);

        /* Attempt tile write INTO read-only user_in -> DMA error & user_in untouched */
        user_out[0] = 0xFEu;
        st = run_copy2d_tile(ops, bctx_shared, dev_out, dev_in, 4u, 32u);
        CHECK((st & LITENPU_STATUS_DMA_ERR) != 0u, 132);
        CHECK(user_in[0] != 0xFEu, 133);

        /* Free imported userptrs: MUST NOT free caller's host buffers */
        ext->mem_free_ex(bctx_shared, hdl_in, LITENPU_MEM_KIND_IMPORTED_USERPTR);
        ext->mem_free_ex(bctx_shared, hdl_out, LITENPU_MEM_KIND_IMPORTED_USERPTR);
        CHECK(ext->mem_read(bctx_shared, hdl_in, 0u, tmp, 4u) == LITENPU_ERR_NOT_FOUND, 134);
        CHECK(user_in[7] == 0xABu && user_out[7] == 0xABu, 135);

        /* Also verify close() with active imported userptr does NOT free caller memory */
        CHECK(ext->mem_import_userptr(bctx_shared, 3u, user_close, 128u, 0u,
                                      &dev_close, &hdl_close) == LITENPU_OK, 136);
        ops->close(bctx_shared);
        bctx_shared = NULL;
        CHECK(user_close[0] == 0x7Cu && user_close[127] == 0x7Cu, 137);

        free(raw_in);
        free(raw_out);
        free(raw_close);
    }

    ops->close(bctx_local);
    printf("PASS d15_mock_mem_ext_all\n");
    return 0;
}
""",
            encoding="utf-8",
        )

        sources = [harness_c, *self.mock_srcs]
        objs: list[Path] = []
        for src in sources:
            obj = probe_dir / f"{src.stem}.o"
            is_backend = src.parent == self.bak_dir
            comp = self._run([
                cc,
                "-std=gnu99" if is_backend else "-std=c99",
                "-D_POSIX_C_SOURCE=200809L",
                "-O1", "-g", "-fno-omit-frame-pointer",
                "-Wall", "-Wextra", "-Werror",
                "-fsanitize=address,undefined",
                "-pthread",
                *self.inc_flags,
                "-c", str(src),
                "-o", str(obj),
            ])
            self.assertEqual(
                comp.returncode, 0, f"compile failed for {src.name}:\n{comp.stderr}"
            )
            objs.append(obj)

        link = self._run([
            cc,
            "-fsanitize=address,undefined",
            "-pthread",
            *[str(o) for o in objs],
            "-o", str(harness_bin),
        ])
        self.assertEqual(link.returncode, 0, f"link failed:\n{link.stderr}")

        run = self._run([str(harness_bin)], env=self._asan_env())
        self.assertEqual(
            run.returncode,
            0,
            f"mock mem_ext harness failed (rc={run.returncode}):\n"
            f"STDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("PASS d15_mock_mem_ext_all", run.stdout)

    def test_02_mock_and_baremetal_non_section_explicit_mode(self) -> None:
        cc = self._require_cc()
        probe_dir = self.work / "non_section"
        probe_dir.mkdir(parents=True, exist_ok=True)
        shim_dir = probe_dir / "kshim"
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
        harness_c = probe_dir / "non_section_harness.c"
        harness_bin = probe_dir / "non_section_harness"

        harness_c.write_text(
            r"""
#include <stdio.h>
#include "litenpu_internal.h"
#include "litenpu_baremetal.h"

extern const litenpu_backend_mem_ext_ops_t *litenpu_backend_mock_mem_ext_ops(void);
extern const litenpu_backend_mem_ext_ops_t *litenpu_backend_baremetal_mem_ext_ops(void);

LITENPU_DEFINE_BACKEND_MEM_EXT_REGISTRY()

LITENPU_STATIC_ASSERT(LITENPU_CFG_USE_LINK_TIME_REGISTRY == 0, d15_cfg_non_section);
LITENPU_STATIC_ASSERT(LITENPU_BACKEND_MEM_EXT_USE_SECTION == 0, d15_non_section_mode);

#define CHECK(cond, code) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL non_section step %d: %s\n", (code), #cond); \
        return (code); \
    } \
} while (0)

int main(void)
{
    const litenpu_backend_ops_t *mock_ops = litenpu_backend_mock_ops();
    const litenpu_backend_ops_t *bm_ops = litenpu_backend_baremetal_ops();
    const litenpu_backend_mem_ext_ops_t *mock_ext;
    const litenpu_backend_mem_ext_ops_t *bm_ext;
    litenpu_baremetal_cfg_t bm_cfg;
    uint8_t bm_arena[4096] __attribute__((aligned(64)));
    void *mock_bctx = NULL;
    void *bm_bctx = NULL;

    /* Calling `*_ops()` in USE_LINK_TIME_REGISTRY=0 mode auto-registers explicitly */
    mock_ext = litenpu_backend_mem_ext_lookup(mock_ops);
    CHECK(mock_ext != NULL, 1);
    CHECK(mock_ext == litenpu_backend_mock_mem_ext_ops(), 2);
    CHECK(litenpu_backend_mem_ext_validate(mock_ext) == mock_ext, 3);

    bm_ext = litenpu_backend_mem_ext_lookup(bm_ops);
    CHECK(bm_ext != NULL, 4);
    CHECK(bm_ext == litenpu_backend_baremetal_mem_ext_ops(), 5);
    CHECK(litenpu_backend_mem_ext_validate(bm_ext) == bm_ext, 6);

    /* Open paths re-register idempotently without error */
    CHECK(mock_ops->open("mock://?cores=1", NULL, &mock_bctx) == LITENPU_OK, 7);
    CHECK(litenpu_backend_mem_ext_lookup(mock_ops) == mock_ext, 8);
    mock_ops->close(mock_bctx);

    litenpu_drv_memzero(&bm_cfg, sizeof(bm_cfg));
    bm_cfg.arena_base = bm_arena;
    bm_cfg.arena_bytes = sizeof(bm_arena);
    bm_cfg.use_custom_dma_offset = 1u;
    bm_cfg.dma_phys_offset = 0ULL;
    CHECK(bm_ops->open("baremetal://", &bm_cfg, &bm_bctx) == LITENPU_OK, 9);
    CHECK(litenpu_backend_mem_ext_lookup(bm_ops) == bm_ext, 10);
    bm_ops->close(bm_bctx);

    /* Unregister falls back cleanly to NULL; re-register restores */
    CHECK(litenpu_backend_mem_ext_unregister_explicit(mock_ops) == LITENPU_OK, 11);
    CHECK(litenpu_backend_mem_ext_lookup(mock_ops) == NULL, 12);
    CHECK(litenpu_backend_mem_ext_register_explicit(mock_ops, mock_ext) == LITENPU_OK, 13);
    CHECK(litenpu_backend_mem_ext_lookup(mock_ops) == mock_ext, 14);

    printf("PASS d15_non_section_explicit\n");
    return 0;
}
""",
            encoding="utf-8",
        )

        sources = [
            (harness_c, "-std=c99", ["-D__KERNEL__", f"-I{shim_dir}"]),
            *[(src, "-std=gnu99", ["-D__KERNEL__", f"-I{shim_dir}"]) for src in self.mock_srcs],
            *[(src, "-std=c99", ["-DLITENPU_CFG_USE_LINK_TIME_REGISTRY=0"]) for src in self.baremetal_srcs],
        ]
        objs: list[Path] = []
        for src, std, extra_flags in sources:
            obj = probe_dir / f"{src.stem}.o"
            comp = self._run([
                cc,
                std,
                "-D_POSIX_C_SOURCE=200809L",
                "-O1",
                "-Wall", "-Wextra", "-Werror",
                "-pthread",
                *extra_flags,
                *self.inc_flags,
                "-c", str(src),
                "-o", str(obj),
            ])
            self.assertEqual(
                comp.returncode, 0, f"non-section compile failed for {src.name}:\n{comp.stderr}"
            )
            objs.append(obj)

        if self.nm is not None:
            for src in (*self.mock_srcs, *self.baremetal_srcs):
                nm_proc = self._run([self.nm, str(probe_dir / f"{src.stem}.o")])
                self.assertEqual(nm_proc.returncode, 0, nm_proc.stderr)
                self.assertNotIn("__start_litenpu_reg_backend_mem_ext", nm_proc.stdout)
                self.assertNotIn("__stop_litenpu_reg_backend_mem_ext", nm_proc.stdout)
                self.assertNotIn("g_litenpu_mock_mem_ext_registration", nm_proc.stdout)
                self.assertNotIn("g_litenpu_baremetal_mem_ext_registration", nm_proc.stdout)

        link = self._run([cc, "-pthread", *[str(o) for o in objs], "-o", str(harness_bin)])
        self.assertEqual(link.returncode, 0, f"non-section link failed:\n{link.stderr}")

        run = self._run([str(harness_bin)])
        self.assertEqual(
            run.returncode,
            0,
            f"non-section run failed (rc={run.returncode}):\n{run.stdout}\n{run.stderr}",
        )
        self.assertIn("PASS d15_non_section_explicit", run.stdout)

    def test_03_baremetal_mem_ext_host_runtime_and_cache_hooks(self) -> None:
        cc = self._require_cc()
        probe_dir = self.work / "bm_host"
        probe_dir.mkdir(parents=True, exist_ok=True)
        harness_c = probe_dir / "bm_ext_harness.c"
        harness_bin = probe_dir / "bm_ext_harness"
        bm_src = self.baremetal_srcs[0]
        bm_obj = probe_dir / f"{bm_src.stem}.o"
        harness_obj = probe_dir / "bm_ext_harness.o"

        # Compile bare-metal backend with an observable memory fence hook to verify
        # `mem_write` and `mem_read` execute cache-maintenance + fence paths.
        (probe_dir / "fence_hook.h").write_text(
            "#ifndef TEST_BM_FENCE_HOOK_H\n"
            "#define TEST_BM_FENCE_HOOK_H\n"
            "extern void test_bm_fence_hook(void);\n"
            "#endif\n",
            encoding="utf-8",
        )
        comp_bm = self._run([
            cc,
            "-std=c99",
            "-DLITENPU_CFG_USE_LINK_TIME_REGISTRY=1",
            "-DLITENPU_BM_MEMORY_FENCE()=test_bm_fence_hook()",
            "-include", str(probe_dir / "fence_hook.h"),
            "-O1", "-g", "-fno-omit-frame-pointer",
            "-Wall", "-Wextra", "-Werror",
            "-fsanitize=address,undefined",
            *self.inc_flags,
            "-c", str(bm_src),
            "-o", str(bm_obj),
        ])
        self.assertEqual(comp_bm.returncode, 0, f"baremetal host compile failed:\n{comp_bm.stderr}")

        harness_c.write_text(
            r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "litenpu_baremetal.h"

extern const litenpu_backend_mem_ext_ops_t *litenpu_backend_baremetal_mem_ext_ops(void);

LITENPU_DEFINE_BACKEND_MEM_EXT_REGISTRY()

/* Frozen backend_ops v1 layout must remain untouched. */
LITENPU_STATIC_ASSERT(LITENPU_BACKEND_OPS_ABI_VERSION == 1u, d15_bm_v1_abi);
LITENPU_STATIC_ASSERT(LITENPU_BACKEND_OPS_PTR_FIELDS == 12u, d15_bm_v1_ptrs);
LITENPU_STATIC_ASSERT(sizeof(litenpu_backend_ops_t) == (12u * sizeof(void *)), d15_bm_v1_size);

static uint32_t g_fence_count = 0u;
void test_bm_fence_hook(void)
{
    g_fence_count += 1u;
}

static uint8_t g_test_arena[16384] __attribute__((aligned(64)));

#define CHECK(cond, code) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL bm_ext step %d: %s\n", (code), #cond); \
        return (code); \
    } \
} while (0)

int main(void)
{
    const litenpu_backend_ops_t *ops = litenpu_backend_baremetal_ops();
    const litenpu_backend_mem_ext_ops_t *ext = litenpu_backend_mem_ext_lookup(ops);
    const uint32_t expected_bm_caps =
        LITENPU_BO_CAP_HOST_VISIBLE |
        LITENPU_BO_CAP_SUBVIEW |
        LITENPU_BO_CAP_BO_RW;
    litenpu_baremetal_cfg_t cfg;
    litenpu_bo_alloc_caps_t caps;
    void *bctx = NULL;
    litenpu_mem_kind_t kind = LITENPU_MEM_KIND_ONCHIP;
    litenpu_dev_addr_t dev_a = LITENPU_DEV_ADDR_INVALID;
    litenpu_dev_addr_t dev_b = LITENPU_DEV_ADDR_INVALID;
    litenpu_dev_addr_t dev_c = LITENPU_DEV_ADDR_INVALID;
    void *host_a = NULL, *host_b = NULL, *host_c = NULL;
    void *hdl_a = NULL, *hdl_b = NULL, *hdl_c = NULL;
    uint8_t src[100], dst[100], patch[19], verify[100];
    uint32_t fence_before;
    size_t i;

    /* 1. Validation & caps table */
    CHECK(ops != NULL && ext != NULL, 1);
    CHECK(ext == litenpu_backend_baremetal_mem_ext_ops(), 2);
    CHECK(litenpu_backend_mem_ext_validate(ext) == ext, 3);
    CHECK(ext->abi_version == LITENPU_BACKEND_MEM_EXT_ABI_VERSION, 4);
    CHECK(ext->struct_size == sizeof(litenpu_backend_mem_ext_ops_t), 5);
    CHECK(ext->caps == expected_bm_caps, 6);
    CHECK(ext->reserved0 == 0u, 7);
    CHECK(ext->mem_import_dmabuf == NULL && ext->mem_export_dmabuf == NULL, 8);

    /* Open baremetal with static test arena */
    memset(&cfg, 0, sizeof(cfg));
    cfg.arena_base = g_test_arena;
    cfg.arena_bytes = sizeof(g_test_arena);
    cfg.use_custom_dma_offset = 1u;
    cfg.dma_phys_offset = 0ULL;
    CHECK(ops->open("baremetal://", &cfg, &bctx) == LITENPU_OK && bctx != NULL, 9);

    /* 2. `get_alloc_caps` checks */
    CHECK(ext->get_alloc_caps(NULL, &caps) == LITENPU_ERR_NULL_PTR, 10);
    CHECK(ext->get_alloc_caps(bctx, NULL) == LITENPU_ERR_NULL_PTR, 11);
    memset(&caps, 0xCC, sizeof(caps));
    CHECK(ext->get_alloc_caps(bctx, &caps) == LITENPU_OK, 12);
    CHECK(caps.abi_version == LITENPU_BO_ALLOC_CAPS_ABI_VERSION, 13);
    CHECK(caps.struct_size == 64u, 14);
    CHECK(caps.caps == expected_bm_caps, 15);
    CHECK(caps.supported_alloc_flags == 0u, 16);
    CHECK(caps.supported_import_flags == 0u, 17);
    CHECK(caps.min_align_bytes == 64u, 18);
    CHECK(caps.userptr_align_bytes == 0u, 19);
    CHECK(caps.mem_is_device_local == 0u, 20);
    CHECK(caps.max_alloc_bytes == (uint64_t)sizeof(g_test_arena), 21);
    CHECK(caps.reserved[0] == 0ULL && caps.reserved[1] == 0ULL && caps.reserved[2] == 0ULL, 22);

    /* 3. `DEVICE_ONLY` and unknown flags and `mem_import_userptr` rejections */
    CHECK(ext->mem_alloc_ex(bctx, 256u, 64u, 0u, LITENPU_BO_FLAG_DEVICE_ONLY,
                            &kind, &dev_a, &host_a, &hdl_a) == LITENPU_ERR_UNSUPPORTED_OP, 23);
    CHECK(dev_a == LITENPU_DEV_ADDR_INVALID && host_a == NULL && hdl_a == NULL, 24);
    CHECK(ext->mem_alloc_ex(bctx, 256u, 64u, 0u, 1u,
                            &kind, &dev_a, &host_a, &hdl_a) == LITENPU_ERR_INVALID_ARG, 25);
    CHECK(ext->mem_alloc_ex(bctx, 256u, 64u, 0u, LITENPU_BO_IMPORT_FLAG_WRITE,
                            &kind, &dev_a, &host_a, &hdl_a) == LITENPU_ERR_INVALID_ARG, 26);
    CHECK(ext->mem_alloc_ex(bctx, 0u, 64u, 0u, 0u,
                            &kind, &dev_a, &host_a, &hdl_a) == LITENPU_ERR_INVALID_ARG, 27);
    CHECK(ext->mem_alloc_ex(bctx, 128u, 3u, 0u, 0u,
                            &kind, &dev_a, &host_a, &hdl_a) == LITENPU_ERR_ALIGNMENT, 28);
    CHECK(ext->mem_import_userptr(bctx, 3u, g_test_arena, 128u, 0u, &dev_a, &hdl_a) ==
          LITENPU_ERR_UNSUPPORTED_OP, 29);
    CHECK(dev_a == LITENPU_DEV_ADDR_INVALID && hdl_a == NULL, 30);

    /* 4. Allocate 3 HOST_VISIBLE BOs (including non-64B logical size 100B), split/coalesce */
    memset(g_test_arena, 0xEE, sizeof(g_test_arena));
    CHECK(ext->mem_alloc_ex(bctx, 100u, 64u, 3u, 0u, &kind, &dev_a, &host_a, &hdl_a) == LITENPU_OK, 31);
    CHECK(kind == LITENPU_MEM_KIND_HOST_VISIBLE && host_a != NULL && hdl_a != NULL, 32);
    CHECK(((uintptr_t)host_a & 63u) == 0u && dev_a == (uint64_t)(uintptr_t)host_a, 33);
    /* Must be zero-initialized on alloc */
    for (i = 0u; i < 100u; ++i) {
        CHECK(((const uint8_t *)host_a)[i] == 0u, 34);
    }

    CHECK(ext->mem_alloc_ex(bctx, 256u, 64u, 2u, 0u, &kind, &dev_b, &host_b, &hdl_b) == LITENPU_OK, 35);
    CHECK(ext->mem_alloc_ex(bctx, 256u, 128u, 4u, 0u, &kind, &dev_c, &host_c, &hdl_c) == LITENPU_OK, 36);
    CHECK(((uintptr_t)host_c & 127u) == 0u, 37);

    /* Free middle block `b` to shift blocks[] and confirm handles `a` and `c` remain valid! */
    ext->mem_free_ex(bctx, hdl_b, LITENPU_MEM_KIND_HOST_VISIBLE);
    CHECK(ext->mem_write(bctx, hdl_b, 0u, src, 4u) == LITENPU_ERR_NOT_FOUND, 38);

    /* 5. `mem_write` / `mem_read` roundtrip + unaligned offsets + logical bounds + fence hook */
    for (i = 0u; i < sizeof(src); ++i) {
        src[i] = (uint8_t)((i * 11u + 3u) & 0xFFu);
    }
    fence_before = g_fence_count;
    CHECK(ext->mem_write(bctx, hdl_a, 0u, src, sizeof(src)) == LITENPU_OK, 39);
    CHECK(g_fence_count > fence_before, 40);
    CHECK(memcmp(host_a, src, sizeof(src)) == 0, 41);

    for (i = 0u; i < sizeof(patch); ++i) {
        patch[i] = (uint8_t)(0xA0u + i);
    }
    CHECK(ext->mem_write(bctx, hdl_a, 5u, patch, sizeof(patch)) == LITENPU_OK, 42);
    memcpy(verify, src, sizeof(verify));
    memcpy(verify + 5u, patch, sizeof(patch));

    fence_before = g_fence_count;
    memset(dst, 0, sizeof(dst));
    CHECK(ext->mem_read(bctx, hdl_a, 0u, dst, sizeof(dst)) == LITENPU_OK, 43);
    CHECK(g_fence_count > fence_before, 44);
    CHECK(memcmp(dst, verify, sizeof(verify)) == 0, 45);

    /* Exact logical-size (100B, not 128B padded!) bounds enforcement */
    CHECK(ext->mem_write(bctx, hdl_a, 96u, patch, 4u) == LITENPU_OK, 46);
    CHECK(ext->mem_write(bctx, hdl_a, 96u, patch, 5u) == LITENPU_ERR_BOUNDS, 47);
    CHECK(ext->mem_write(bctx, hdl_a, 100u, patch, 1u) == LITENPU_ERR_BOUNDS, 48);
    CHECK(ext->mem_write(bctx, hdl_a, ~(uint64_t)0ULL, patch, 1u) == LITENPU_ERR_BOUNDS, 49);
    CHECK(ext->mem_read(bctx, hdl_a, 96u, dst, 5u) == LITENPU_ERR_BOUNDS, 50);
    CHECK(ext->mem_read(bctx, hdl_a, ~(uint64_t)0ULL, dst, 1u) == LITENPU_ERR_BOUNDS, 51);
    CHECK(ext->mem_write(bctx, hdl_a, 0u, src, 0u) == LITENPU_ERR_INVALID_ARG, 52);
    CHECK(ext->mem_read(bctx, hdl_a, 0u, dst, 0u) == LITENPU_ERR_INVALID_ARG, 53);
    CHECK(ext->mem_write(bctx, hdl_a, 0u, NULL, 4u) == LITENPU_ERR_NULL_PTR, 54);
    CHECK(ext->mem_read(bctx, hdl_a, 0u, NULL, 4u) == LITENPU_ERR_NULL_PTR, 55);

    /* Block `c` remains intact and writable after `b` was freed */
    CHECK(ext->mem_write(bctx, hdl_c, 7u, patch, sizeof(patch)) == LITENPU_OK, 56);
    memset(dst, 0, sizeof(dst));
    CHECK(ext->mem_read(bctx, hdl_c, 7u, dst, sizeof(patch)) == LITENPU_OK, 57);
    CHECK(memcmp(dst, patch, sizeof(patch)) == 0, 58);

    /* Free remaining blocks and verify full arena coalesced back */
    ext->mem_free_ex(bctx, hdl_a, LITENPU_MEM_KIND_HOST_VISIBLE);
    ext->mem_free_ex(bctx, hdl_c, LITENPU_MEM_KIND_HOST_VISIBLE);
    CHECK(ext->mem_alloc_ex(bctx, sizeof(g_test_arena), 64u, 2u, 0u,
                            &kind, &dev_a, &host_a, &hdl_a) == LITENPU_OK, 59);
    ext->mem_free_ex(bctx, hdl_a, LITENPU_MEM_KIND_HOST_VISIBLE);

    ops->close(bctx);
    printf("PASS d15_baremetal_mem_ext_all\n");
    return 0;
}
""",
            encoding="utf-8",
        )

        comp_h = self._run([
            cc,
            "-std=c99",
            "-DLITENPU_CFG_USE_LINK_TIME_REGISTRY=1",
            "-O1", "-g", "-fno-omit-frame-pointer",
            "-Wall", "-Wextra", "-Werror",
            "-fsanitize=address,undefined",
            *self.inc_flags,
            "-c", str(harness_c),
            "-o", str(harness_obj),
        ])
        self.assertEqual(comp_h.returncode, 0, f"baremetal harness compile failed:\n{comp_h.stderr}")

        link = self._run([
            cc,
            "-fsanitize=address,undefined",
            str(harness_obj), str(bm_obj),
            "-o", str(harness_bin),
        ])
        self.assertEqual(link.returncode, 0, f"baremetal host link failed:\n{link.stderr}")

        run = self._run([str(harness_bin)], env=self._asan_env())
        self.assertEqual(
            run.returncode,
            0,
            f"baremetal host harness failed (rc={run.returncode}):\n"
            f"STDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
        )
        self.assertIn("PASS d15_baremetal_mem_ext_all", run.stdout)

    def test_04_baremetal_freestanding_rv32_compile_and_symbol_audit(self) -> None:
        if self.rv_gcc is None or self.rv_nm is None:
            self.skipTest("riscv64-unknown-elf-gcc / nm unavailable")

        rv_dir = self.work / "rv32_audit"
        rv_dir.mkdir(parents=True, exist_ok=True)
        bm_src = self.baremetal_srcs[0]

        variants = (
            ("section_default", ["-DLITENPU_CFG_USE_LINK_TIME_REGISTRY=1"]),
            ("non_section", ["-DLITENPU_CFG_USE_LINK_TIME_REGISTRY=0"]),
            (
                "signed_litex_1gib",
                [
                    "-DLITENPU_CFG_USE_LINK_TIME_REGISTRY=1",
                    "-DMAIN_RAM_BASE=0x40000000L",
                    "-DMAIN_RAM_SIZE=0x40000000",
                ],
            ),
        )

        for name, extra_defs in variants:
            with self.subTest(variant=name):
                obj = rv_dir / f"backend_baremetal_{name}.o"
                comp = self._run([
                    self.rv_gcc,
                    "-std=c99",
                    "-ffreestanding",
                    "-march=rv32im",
                    "-mabi=ilp32",
                    "-O1",
                    "-Wall", "-Wextra", "-Werror",
                    *extra_defs,
                    f"-I{self.inc_dir}",
                    f"-I{self.int_dir}",
                    f"-I{self.com_dir}",
                    "-c", str(bm_src),
                    "-o", str(obj),
                ])
                self.assertEqual(
                    comp.returncode,
                    0,
                    f"RV32 freestanding compile failed ({name}):\n{comp.stderr}",
                )

                nm_u = self._run([self.rv_nm, "-u", str(obj)])
                self.assertEqual(nm_u.returncode, 0, nm_u.stderr)
                undef_syms = {
                    parts[1]
                    for line in nm_u.stdout.splitlines()
                    if len((parts := line.strip().split())) >= 2 and parts[0] == "U"
                }
                bad = sorted(undef_syms & _FORBIDDEN_RV32_UNDEF_SYMS)
                self.assertEqual(
                    bad,
                    [],
                    f"Forbidden undefined symbols in RV32 {name}: {bad}",
                )
                if name == "non_section":
                    self.assertIn("litenpu_backend_mem_ext_register_explicit", undef_syms)
                    self.assertNotIn("__start_litenpu_reg_backend_mem_ext", undef_syms)
                    self.assertNotIn("__stop_litenpu_reg_backend_mem_ext", undef_syms)
                else:
                    self.assertNotIn("litenpu_backend_mem_ext_register_explicit", undef_syms)

                if self.rv_objdump is not None:
                    sec_proc = self._run([self.rv_objdump, "-h", str(obj)])
                    self.assertEqual(sec_proc.returncode, 0, sec_proc.stderr)
                    if name == "non_section":
                        self.assertNotIn("litenpu_reg_backend_mem_ext", sec_proc.stdout)
                    else:
                        self.assertIn("litenpu_reg_backend_mem_ext", sec_proc.stdout)

        # Verify `backend_baremetal.o` links cleanly with `deploy/baremetal/linker.ld`
        # (orphan RO section `litenpu_reg_backend_mem_ext` preserves `_fdata == _fdata_rom`).
        gen_dir = rv_dir / "generated"
        gen_dir.mkdir(parents=True, exist_ok=True)
        (gen_dir / "output_format.ld").write_text(
            'OUTPUT_FORMAT("elf32-littleriscv")\n', encoding="utf-8"
        )
        (gen_dir / "regions.ld").write_text(
            "MEMORY {\n"
            "\trom : ORIGIN = 0x00000000, LENGTH = 0x00020000\n"
            "\tsram : ORIGIN = 0x10000000, LENGTH = 0x00002000\n"
            "\tmain_ram : ORIGIN = 0x40000000, LENGTH = 0x40000000\n"
            "\tcsr : ORIGIN = 0xf0000000, LENGTH = 0x00010000\n"
            "}\n",
            encoding="utf-8",
        )
        stub_c = rv_dir / "rv32_link_stub.c"
        stub_c.write_text(
            '#include "litenpu_baremetal.h"\n'
            "LITENPU_DEFINE_BACKEND_MEM_EXT_REGISTRY()\n"
            "volatile uint32_t g_keep_data = 0x12345678u;\n"
            "const void *rv32_probe_lookup(void)\n"
            "{\n"
            "    return litenpu_backend_mem_ext_lookup(litenpu_backend_baremetal_ops());\n"
            "}\n",
            encoding="utf-8",
        )
        start_s = rv_dir / "rv32_start.S"
        start_s.write_text(
            ".section .text\n"
            ".global _start\n"
            "_start:\n"
            "  la sp, _fstack\n"
            "  call rv32_probe_lookup\n"
            "1:\n"
            "  j 1b\n",
            encoding="utf-8",
        )
        common_rv = ["-march=rv32i2p0_m", "-mabi=ilp32", "-mno-relax"]
        bm_ld_o = rv_dir / "bm_ld.o"
        stub_o = rv_dir / "rv32_link_stub.o"
        start_o = rv_dir / "rv32_start.o"
        for src, obj in ((bm_src, bm_ld_o), (stub_c, stub_o)):
            c_proc = self._run([
                self.rv_gcc, *common_rv,
                "-std=c99", "-ffreestanding", "-O2",
                "-Wall", "-Wextra", "-Werror",
                "-ffunction-sections", "-fdata-sections",
                f"-I{self.inc_dir}",
                f"-I{self.int_dir}",
                f"-I{self.com_dir}",
                "-c", str(src), "-o", str(obj),
            ])
            self.assertEqual(c_proc.returncode, 0, f"RV32 ld compile failed ({src.name}):\n{c_proc.stderr}")
        s_proc = self._run([self.rv_gcc, *common_rv, "-c", str(start_s), "-o", str(start_o)])
        self.assertEqual(s_proc.returncode, 0, f"RV32 start.S compile failed:\n{s_proc.stderr}")

        elf_path = rv_dir / "rv32_bm_mem_ext.elf"
        linker_ld = _REPO_ROOT / "deploy" / "baremetal" / "linker.ld"
        ld_proc = self._run([
            self.rv_gcc, *common_rv,
            "-nostdlib", "-nodefaultlibs", "-no-pie",
            "-T", str(linker_ld), "-N", "-L", str(rv_dir),
            "-Wl,--build-id=none", "-Wl,--gc-sections",
            "-o", str(elf_path),
            str(start_o), str(stub_o), str(bm_ld_o),
        ])
        self.assertEqual(
            ld_proc.returncode,
            0,
            f"RV32 baremetal linker.ld link failed:\n{ld_proc.stdout}\n{ld_proc.stderr}",
        )
        nm_elf = self._run([self.rv_nm, "-n", str(elf_path)])
        self.assertEqual(nm_elf.returncode, 0, nm_elf.stderr)
        syms: dict[str, int] = {}
        for line in nm_elf.stdout.splitlines():
            parts = line.split()
            if len(parts) == 3:
                syms[parts[2]] = int(parts[0], 16)
        self.assertIn("__start_litenpu_reg_backend_mem_ext", syms)
        self.assertIn("__stop_litenpu_reg_backend_mem_ext", syms)
        self.assertLess(
            syms["__start_litenpu_reg_backend_mem_ext"],
            syms["__stop_litenpu_reg_backend_mem_ext"],
            "litenpu_reg_backend_mem_ext section must survive --gc-sections with non-empty entries",
        )
        self.assertEqual(syms["_fdata"], syms["_fdata_rom"])


if __name__ == "__main__":
    unittest.main()
