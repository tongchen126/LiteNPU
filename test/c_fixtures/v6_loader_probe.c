/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Host-only Phase 4 v6 loader/binding probe used by `test/test_plan_loader.py`.
 *
 * Strict C99 host helper (loader/validator themselves remain freestanding).
 * Binary request on stdin (all integers little-endian):
 *   header (72 bytes):
 *     u32 pkg_len
 *     u32 geom_present
 *     u32 available_features
 *     u32 expect_load_rc
 *     u32 admission_check
 *     u32 expect_admission_rc
 *     u32 binding_count
 *     u32 apply_check
 *     u32 expect_apply_rc
 *     u32 expected_patch_present
 *     u32 expected_patch_len
 *     u32 reserved
 *     u64 mem_total
 *     u64 mem_free
 *     u64 onchip_capacity
 *   package bytes (pkg_len)
 *   optional expected geometry wire bytes (40)
 *   binding records (binding_count * 24): u8 valid, u8 space_id, u16 reserved,
 *     u32 reserved2, u64 base_addr64, u64 window_offset
 *   optional expected patched templates bytes (expected_patch_len)
 *
 * Prints deterministic `key=value` lines and exits nonzero on any mismatch.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_plan.h"
#include "litenpu_reloc.h"
#include "litenpu_plan_loader.h"

#define PROBE_MAX_PKG_BYTES (80u * 1024u * 1024u)
#define PROBE_HEADER_BYTES 72u
#define PROBE_BINDING_BYTES 24u

static uint32_t probe_rd16(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8);
}

static uint32_t probe_rd32(const uint8_t *p)
{
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t probe_rd64(const uint8_t *p)
{
    return (uint64_t)probe_rd32(p) |
           ((uint64_t)probe_rd32(p + 4) << 32);
}

static int probe_read_exact(void *buf, size_t len)
{
    if (len == 0u) {
        return 1;
    }
    return fread(buf, 1u, len, stdin) == len;
}

static int probe_ptr_in_blob(const uint8_t *pkg, uint32_t pkg_len,
                             const uint8_t *ptr, size_t need)
{
    size_t off;
    if (ptr == NULL) {
        return 0;
    }
    if ((uintptr_t)ptr < (uintptr_t)pkg) {
        return 0;
    }
    off = (size_t)((uintptr_t)ptr - (uintptr_t)pkg);
    if (off > (size_t)pkg_len) {
        return 0;
    }
    return need <= (size_t)pkg_len - off;
}

static void probe_print_diag(const char *prefix, const lp_load_diag_t *d)
{
    printf("%s_code=%d\n", prefix, d->code);
    printf("%s_section=%u\n", prefix, (unsigned)d->section_id);
    printf("%s_step=%u\n", prefix, (unsigned)d->step_index);
    printf("%s_tile=%u\n", prefix, (unsigned)d->tile_index);
    printf("%s_field=%u\n", prefix, (unsigned)d->field_offset);
    printf("%s_expected=%llu\n", prefix, (unsigned long long)d->expected);
    printf("%s_actual=%llu\n", prefix, (unsigned long long)d->actual);
    printf("%s_required_bytes=%llu\n", prefix, (unsigned long long)d->required_bytes);
    printf("%s_available_bytes=%llu\n", prefix, (unsigned long long)d->available_bytes);
    printf("%s_required_onchip=%u\n", prefix, (unsigned)d->required_onchip_bytes);
    printf("%s_available_onchip=%u\n", prefix, (unsigned)d->available_onchip_bytes);
}

int main(int argc, char **argv)
{
    uint8_t  hdr[PROBE_HEADER_BYTES];
    uint32_t pkg_len;
    uint32_t geom_present;
    uint32_t available_features;
    int      expect_load_rc;
    uint32_t admission_check;
    int      expect_admission_rc;
    uint32_t binding_count;
    uint32_t apply_check;
    int      expect_apply_rc;
    uint32_t expected_patch_present;
    uint32_t expected_patch_len;
    uint64_t mem_total;
    uint64_t mem_free;
    uint64_t onchip_cap;
    uint8_t *pkg = NULL;
    lp_hw_geometry_t geom;
    lp_hw_geometry_t *geom_ptr = NULL;
    uint8_t *bind_raw = NULL;
    lp_slot_binding_t *bindings = NULL;
    uint8_t *expected_patch = NULL;
    uint8_t *templates_copy = NULL;
    uint8_t *hexbuf = NULL;
    lp_loaded_package_t loaded;
    lp_load_diag_t diag;
    lp_load_diag_t admission_diag;
    lp_load_diag_t apply_diag;
    int      load_rc;
    int      admission_rc = 0;
    int      apply_rc = 0;
    int      failures = 0;
    uint32_t i;
    size_t   malloc_size;

    (void)argc;
    (void)argv;
    memset(&loaded, 0, sizeof(loaded));
    memset(&diag, 0, sizeof(diag));
    memset(&admission_diag, 0, sizeof(admission_diag));
    memset(&apply_diag, 0, sizeof(apply_diag));
    memset(&geom, 0, sizeof(geom));

    if (!probe_read_exact(hdr, sizeof(hdr))) {
        return 2;
    }
    pkg_len = probe_rd32(hdr + 0);
    geom_present = probe_rd32(hdr + 4);
    available_features = probe_rd32(hdr + 8);
    expect_load_rc = (int)(int32_t)probe_rd32(hdr + 12);
    admission_check = probe_rd32(hdr + 16);
    expect_admission_rc = (int)(int32_t)probe_rd32(hdr + 20);
    binding_count = probe_rd32(hdr + 24);
    apply_check = probe_rd32(hdr + 28);
    expect_apply_rc = (int)(int32_t)probe_rd32(hdr + 32);
    expected_patch_present = probe_rd32(hdr + 36);
    expected_patch_len = probe_rd32(hdr + 40);
    mem_total = probe_rd64(hdr + 48);
    mem_free = probe_rd64(hdr + 56);
    onchip_cap = probe_rd64(hdr + 64);

    if (pkg_len > PROBE_MAX_PKG_BYTES ||
        binding_count > LP_MAX_BUFFERS ||
        expected_patch_len > LP_MAX_TEMPLATES_BYTES ||
        geom_present > 1u ||
        admission_check > 1u ||
        apply_check > 1u ||
        expected_patch_present > 1u) {
        return 2;
    }
    malloc_size = (pkg_len > 0u) ? (size_t)pkg_len : 1u;
    pkg = (uint8_t *)malloc(malloc_size);
    if (pkg == NULL || !probe_read_exact(pkg, (size_t)pkg_len)) {
        goto io_error;
    }
    if (geom_present != 0u) {
        uint8_t gbuf[LP_HW_GEOMETRY_BYTES];
        if (!probe_read_exact(gbuf, sizeof(gbuf))) {
            goto io_error;
        }
        if (lp_load_unpack_geometry(gbuf, &geom) != LITENPU_OK) {
            goto io_error;
        }
        geom_ptr = &geom;
    }
    if (binding_count > 0u) {
        bind_raw = (uint8_t *)malloc((size_t)binding_count * PROBE_BINDING_BYTES);
        bindings = (lp_slot_binding_t *)calloc(binding_count, sizeof(*bindings));
        if (bind_raw == NULL || bindings == NULL) {
            goto io_error;
        }
        if (!probe_read_exact(bind_raw,
                              (size_t)binding_count * PROBE_BINDING_BYTES)) {
            goto io_error;
        }
        for (i = 0u; i < binding_count; ++i) {
            const uint8_t *bp = bind_raw + (size_t)i * PROBE_BINDING_BYTES;
            bindings[i].valid = bp[0];
            bindings[i].space_id = bp[1];
            bindings[i].reserved = (uint16_t)probe_rd16(bp + 2);
            bindings[i].base_addr64 = probe_rd64(bp + 8);
            bindings[i].window_offset = probe_rd64(bp + 16);
        }
    }
    if (expected_patch_present != 0u) {
        if (expected_patch_len == 0u) {
            goto io_error;
        }
        expected_patch = (uint8_t *)malloc((size_t)expected_patch_len);
        if (expected_patch == NULL ||
            !probe_read_exact(expected_patch, (size_t)expected_patch_len)) {
            goto io_error;
        }
    }

    memset(&loaded, 0, sizeof(loaded));
    {
        lp_plan_validation_context_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.available_features = available_features;
        if (geom_ptr != NULL) {
            ctx.hw_geometry = *geom_ptr;
        } else {
            ctx.flags = LP_PLAN_VALIDATION_FLAG_IGNORE_GEOMETRY_MATCH;
        }
        load_rc = lp_pkg_load_and_validate_ctx(
            pkg, pkg_len, &ctx, &loaded, &diag);
    }

    printf("load_rc=%d\n", load_rc);
    probe_print_diag("diag", &diag);
    if (load_rc != expect_load_rc) {
        failures += 1;
    }
    if (diag.code != load_rc) {
        failures += 1;
    }
    if (load_rc != LITENPU_OK) {
        if (loaded.pkg != NULL || loaded.pkg_bytes != 0u ||
            loaded.tensor_count != 0u || loaded.step_count != 0u ||
            loaded.buffer_count != 0u) {
            failures += 1;
        }
    } else {
        lp_hw_geometry_t rgeom;
        lp_step_t rstep;
        lp_buffer_slot_t rbuf;
        lp_tensor_desc_t rtensor;
        lp_reloc_t rreloc;
        lp_compute_payload_t rpayload;
        lp_access_t racc;
        lp_tile_stage_t rstg;
        uint32_t rwait = 0u;

        if (loaded.pkg != pkg || loaded.pkg_bytes != pkg_len ||
            loaded.header.magic != LP_PKG_V6_MAGIC ||
            loaded.header.abi_version != LP_PKG_V6_ABI_VERSION ||
            loaded.header.header_size != LP_PKG_V6_HEADER_BYTES ||
            loaded.header.total_size != pkg_len ||
            loaded.header.directory_offset != LP_PKG_V6_DIRECTORY_OFFSET ||
            loaded.header.directory_entry_size != LP_SECTION_ENTRY_BYTES ||
            loaded.plan.schema_version != LP_PLAN_SCHEMA_VERSION) {
            failures += 1;
        }
        if (loaded.tensor_count != loaded.plan.tensor_count ||
            loaded.step_count != loaded.plan.step_count ||
            loaded.buffer_count != loaded.plan.buffer_count ||
            loaded.waits_count != loaded.plan.waits_count ||
            loaded.access_count != loaded.plan.access_count ||
            loaded.stage_count != loaded.plan.stage_count ||
            loaded.reloc_count != loaded.plan.reloc_count ||
            loaded.templates_bytes != loaded.plan.template_count * LP_HW_TILE_DESC_BYTES ||
            loaded.constants_bytes != (uint32_t)loaded.plan.constant_bytes) {
            failures += 1;
        }
        if (!probe_ptr_in_blob(pkg, pkg_len, loaded.tensors_raw,
                               (size_t)loaded.tensor_count * LP_TENSOR_DESC_BYTES) ||
            !probe_ptr_in_blob(pkg, pkg_len, loaded.steps_raw,
                               (size_t)loaded.step_count * LP_STEP_BYTES +
                               (size_t)loaded.waits_count * 4u +
                               (size_t)loaded.access_count * LP_ACCESS_BYTES +
                               (size_t)loaded.stage_count * LP_TILE_STAGE_BYTES) ||
            !probe_ptr_in_blob(pkg, pkg_len, loaded.buffers_raw,
                               (size_t)loaded.buffer_count * LP_BUFFER_SLOT_BYTES) ||
            !probe_ptr_in_blob(pkg, pkg_len, loaded.templates_raw,
                               loaded.templates_bytes) ||
            !probe_ptr_in_blob(pkg, pkg_len, loaded.relocs_raw,
                               (size_t)loaded.reloc_count * LP_RELOC_BYTES) ||
            !probe_ptr_in_blob(pkg, pkg_len, loaded.constants_raw,
                               loaded.constants_bytes)) {
            failures += 1;
        }
        if (loaded.names_bytes > 0u &&
            !probe_ptr_in_blob(pkg, pkg_len, loaded.names_raw, loaded.names_bytes)) {
            failures += 1;
        }
        if (loaded.waits_raw != loaded.steps_raw +
                (size_t)loaded.step_count * LP_STEP_BYTES ||
            loaded.access_raw != loaded.waits_raw +
                (size_t)loaded.waits_count * 4u ||
            loaded.stage_raw != loaded.access_raw +
                (size_t)loaded.access_count * LP_ACCESS_BYTES) {
            failures += 1;
        }
        if (lp_load_read_geometry(&loaded, &rgeom) != LITENPU_OK ||
            rgeom.hash != loaded.header.hw_geometry.hash ||
            lp_load_read_tensor(&loaded, loaded.tensor_count, &rtensor) != LITENPU_ERR_BOUNDS ||
            lp_load_read_buffer(&loaded, loaded.buffer_count, &rbuf) != LITENPU_ERR_BOUNDS ||
            lp_load_read_step(&loaded, loaded.step_count, &rstep) != LITENPU_ERR_BOUNDS ||
            lp_load_read_reloc(&loaded, loaded.reloc_count, &rreloc) != LITENPU_ERR_BOUNDS) {
            failures += 1;
        }
        if (loaded.tensor_count > 0u &&
            lp_load_read_tensor(&loaded, 0u, &rtensor) != LITENPU_OK) {
            failures += 1;
        }
        if (loaded.buffer_count > 0u &&
            lp_load_read_buffer(&loaded, 0u, &rbuf) != LITENPU_OK) {
            failures += 1;
        }
        if (loaded.step_count > 0u &&
            lp_load_read_step(&loaded, 0u, &rstep) != LITENPU_OK) {
            failures += 1;
        }
        if (loaded.reloc_count > 0u &&
            lp_load_read_reloc(&loaded, 0u, &rreloc) != LITENPU_OK) {
            failures += 1;
        }
        if (loaded.waits_count > 0u &&
            lp_load_read_waits(&loaded, 0u, &rwait) != LITENPU_OK) {
            failures += 1;
        }
        if (loaded.access_count > 0u &&
            lp_load_read_access(&loaded, 0u, &racc) != LITENPU_OK) {
            failures += 1;
        }
        if (loaded.stage_count > 0u &&
            lp_load_read_stage(&loaded, 0u, &rstg) != LITENPU_OK) {
            failures += 1;
        }
        if (loaded.step_count > 0u &&
            loaded.plan.step_count > 0u) {
            lp_step_t s0;
            if (lp_load_read_step(&loaded, 0u, &s0) == LITENPU_OK &&
                s0.payload_kind == (uint8_t)LP_PAYLOAD_GEMM) {
                if (lp_load_read_compute_payload(&loaded, 0u, &rpayload) != LITENPU_OK) {
                    failures += 1;
                }
            }
        }
    }
    printf("views=%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%llu,%llu,%llu\n",
           (unsigned)loaded.pkg_bytes,
           (unsigned)loaded.header.abi_version,
           (unsigned)loaded.header.magic,
           (unsigned)loaded.tensor_count,
           (unsigned)loaded.step_count,
           (unsigned)loaded.buffer_count,
           (unsigned)loaded.waits_count,
           (unsigned)loaded.access_count,
           (unsigned)loaded.stage_count,
           (unsigned)loaded.templates_bytes,
           (unsigned)loaded.reloc_count,
           (unsigned)loaded.names_bytes,
           (unsigned)loaded.constants_bytes,
           (unsigned long long)loaded.model_resident_bytes,
           (unsigned long long)loaded.workspace_bytes,
           (unsigned long long)loaded.onchip_required_bytes);

    if (admission_check != 0u) {
        printf("admission_check_valid_load=%d\n", load_rc == LITENPU_OK ? 1 : 0);
        if (load_rc == LITENPU_OK) {
            admission_rc = lp_pkg_check_admission(
                &loaded, mem_total, mem_free, onchip_cap, &admission_diag);
        } else {
            admission_rc = LITENPU_ERR_BAD_PACKAGE;
            memset(&admission_diag, 0, sizeof(admission_diag));
            admission_diag.code = admission_rc;
        }
        printf("admission_rc=%d\n", admission_rc);
        probe_print_diag("admission_diag", &admission_diag);
        if (admission_rc != expect_admission_rc ||
            admission_diag.code != admission_rc) {
            failures += 1;
        }
        if (admission_rc == LITENPU_ERR_NO_MEM) {
            if (admission_diag.required_bytes != loaded.model_resident_bytes ||
                admission_diag.required_bytes <= admission_diag.available_bytes) {
                failures += 1;
            }
        } else if (admission_rc == LITENPU_ERR_ARENA_TOO_SMALL) {
            uint64_t req_onchip = loaded.onchip_required_bytes;
            uint32_t req32 = req_onchip > 0xFFFFFFFFULL ?
                0xFFFFFFFFu : (uint32_t)req_onchip;
            uint32_t avail32 = onchip_cap > 0xFFFFFFFFULL ?
                0xFFFFFFFFu : (uint32_t)onchip_cap;
            if (admission_diag.required_onchip_bytes != req32 ||
                admission_diag.available_onchip_bytes != avail32 ||
                req_onchip <= onchip_cap) {
                failures += 1;
            }
        }
    }

    if (apply_check != 0u) {
        if (load_rc != LITENPU_OK) {
            apply_rc = LITENPU_ERR_BAD_PACKAGE;
            memset(&apply_diag, 0, sizeof(apply_diag));
            apply_diag.code = apply_rc;
        } else {
            size_t copy_len = (loaded.templates_bytes > 0u) ?
                (size_t)loaded.templates_bytes : 1u;
            templates_copy = (uint8_t *)malloc(copy_len);
            if (templates_copy == NULL) {
                goto io_error;
            }
            memset(templates_copy, 0, copy_len);
            if (loaded.templates_bytes > 0u) {
                memcpy(templates_copy, loaded.templates_raw,
                       (size_t)loaded.templates_bytes);
            }
            apply_rc = lp_binding_apply_relocs(
                templates_copy, loaded.templates_bytes, &loaded,
                bindings, binding_count, &apply_diag);
            if (apply_rc != LITENPU_OK) {
                if (loaded.templates_bytes > 0u &&
                    memcmp(templates_copy, loaded.templates_raw,
                           (size_t)loaded.templates_bytes) != 0) {
                    failures += 1;
                }
            } else if (expected_patch_present != 0u) {
                if (expected_patch_len != loaded.templates_bytes ||
                    memcmp(templates_copy, expected_patch,
                           (size_t)expected_patch_len) != 0) {
                    failures += 1;
                }
            }
        }
        printf("apply_rc=%d\n", apply_rc);
        probe_print_diag("apply_diag", &apply_diag);
        if (apply_rc != expect_apply_rc || apply_diag.code != apply_rc) {
            failures += 1;
        }
        if (templates_copy != NULL && loaded.templates_bytes > 0u &&
            loaded.templates_bytes <= 8192u) {
            size_t hlen = (size_t)loaded.templates_bytes * 2u + 1u;
            hexbuf = (uint8_t *)malloc(hlen);
            if (hexbuf == NULL) {
                goto io_error;
            }
            for (i = 0u; i < loaded.templates_bytes; ++i) {
                static const char hex[] = "0123456789abcdef";
                hexbuf[i * 2u] = (uint8_t)hex[(templates_copy[i] >> 4) & 0x0Fu];
                hexbuf[i * 2u + 1u] = (uint8_t)hex[templates_copy[i] & 0x0Fu];
            }
            hexbuf[loaded.templates_bytes * 2u] = 0u;
            printf("patched=%s\n", (const char *)hexbuf);
        } else {
            printf("patched=\n");
        }
    }

    printf("result=%s\n", failures == 0 ? "PASS" : "FAIL");
    free(hexbuf);
    free(templates_copy);
    free(expected_patch);
    free(bindings);
    free(bind_raw);
    free(pkg);
    if (failures != 0) {
        return 1;
    }
    return 0;

io_error:
    free(hexbuf);
    free(templates_copy);
    free(expected_patch);
    free(bindings);
    free(bind_raw);
    free(pkg);
    return 2;
}
