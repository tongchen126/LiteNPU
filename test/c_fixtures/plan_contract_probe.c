/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Host-only Phase 3A contract probe used by the Python contract tests to verify
 * Python/C parity of `lp_reloc_validate`, `lp_reloc_apply`, and
 * `lp_hw_geometry_validate` / `lp_hw_geometry_compute_hash`.
 *
 * Modes (argv[1], binary request on stdin, machine-readable reply on stdout):
 *   reloc_validate: <u32 reloc_count, u32 buffer_slot_count, u32 step_count,
 *                    u32 templates_bytes, u32 templates_present> + reloc wire
 *                    records (16B each) + step wire records (56B each) +
 *                    template bytes (only when templates_present != 0)
 *                   -> "rc=<int>\n"
 *   reloc_apply:    <u32 template_size, u32 reloc_count, u32 bo_base_count> +
 *                    little-endian u64 bo bases + reloc wire records +
 *                    template bytes
 *                   -> little-endian i32 rc [+ patched template bytes when rc == 0]
 *   hw_geom:        actual 40B geometry + expected 40B geometry (wire format)
 *                   -> "rc=<int> hash=<16-hex-digit>\n"
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_hw_regs.h"
#include "litenpu_plan.h"
#include "litenpu_reloc.h"

LITENPU_STATIC_ASSERT(sizeof(lp_reloc_t) == LP_RELOC_BYTES, probe_reloc_bytes);
LITENPU_STATIC_ASSERT(sizeof(lp_step_t) == LP_STEP_BYTES, probe_step_bytes);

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

static void probe_wr32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static int probe_read_exact(void *buf, size_t len)
{
    if (len == 0u) {
        return 1;
    }
    return fread(buf, 1u, len, stdin) == len;
}

static void probe_decode_geometry(const uint8_t *raw, lp_hw_geometry_t *geom)
{
    memset(geom, 0, sizeof(*geom));
    geom->tile_m = probe_rd32(raw + LP_HW_GEOMETRY_OFFSET_TILE_M);
    geom->tile_n = probe_rd32(raw + LP_HW_GEOMETRY_OFFSET_TILE_N);
    geom->tile_k = probe_rd32(raw + LP_HW_GEOMETRY_OFFSET_TILE_K);
    geom->simd_k = probe_rd32(raw + LP_HW_GEOMETRY_OFFSET_SIMD_K);
    geom->lanes_n = probe_rd32(raw + LP_HW_GEOMETRY_OFFSET_LANES_N);
    geom->dma_bus_width = probe_rd32(raw + LP_HW_GEOMETRY_OFFSET_DMA_BUS_WIDTH);
    geom->onchip_arena_bytes = probe_rd32(raw + LP_HW_GEOMETRY_OFFSET_ONCHIP_ARENA_BYTES);
    geom->reserved = probe_rd32(raw + LP_HW_GEOMETRY_OFFSET_RESERVED);
    geom->hash = probe_rd64(raw + LP_HW_GEOMETRY_OFFSET_HASH);
}

static int probe_reloc_validate(void)
{
    uint8_t hdr[20];
    uint32_t reloc_count;
    uint32_t buffer_slot_count;
    uint32_t step_count;
    uint32_t templates_bytes;
    uint32_t templates_present;
    lp_reloc_t *relocs = NULL;
    lp_step_t *steps = NULL;
    uint8_t *templates = NULL;
    int rc;

    if (!probe_read_exact(hdr, sizeof(hdr))) {
        return 2;
    }
    reloc_count = probe_rd32(hdr + 0);
    buffer_slot_count = probe_rd32(hdr + 4);
    step_count = probe_rd32(hdr + 8);
    templates_bytes = probe_rd32(hdr + 12);
    templates_present = probe_rd32(hdr + 16);
    if (reloc_count > LP_MAX_RELOCS ||
        step_count > LP_MAX_STEPS ||
        templates_bytes > LP_MAX_TEMPLATES_BYTES) {
        return 2;
    }

    if (reloc_count > 0u) {
        size_t bytes = (size_t)reloc_count * sizeof(lp_reloc_t);
        relocs = (lp_reloc_t *)malloc(bytes);
        if (relocs == NULL || !probe_read_exact(relocs, bytes)) {
            free(relocs);
            return 2;
        }
    }
    if (step_count > 0u) {
        size_t bytes = (size_t)step_count * sizeof(lp_step_t);
        steps = (lp_step_t *)malloc(bytes);
        if (steps == NULL || !probe_read_exact(steps, bytes)) {
            free(relocs);
            free(steps);
            return 2;
        }
    }
    if (templates_present != 0u && templates_bytes > 0u) {
        templates = (uint8_t *)malloc((size_t)templates_bytes);
        if (templates == NULL || !probe_read_exact(templates, (size_t)templates_bytes)) {
            free(relocs);
            free(steps);
            free(templates);
            return 2;
        }
    }

    rc = lp_reloc_validate(
        relocs,
        reloc_count,
        buffer_slot_count,
        (step_count > 0u) ? steps : NULL,
        step_count,
        (templates_present != 0u) ? templates : NULL,
        templates_bytes
    );
    printf("rc=%d\n", rc);

    free(relocs);
    free(steps);
    free(templates);
    return 0;
}

static int probe_reloc_apply(void)
{
    uint8_t hdr[12];
    uint32_t template_size;
    uint32_t reloc_count;
    uint32_t bo_base_count;
    uint64_t *bo_bases = NULL;
    lp_reloc_t *relocs = NULL;
    uint8_t *template_buf = NULL;
    uint8_t *base_raw = NULL;
    uint8_t rc_le[4];
    uint32_t i;
    int rc;

    if (!probe_read_exact(hdr, sizeof(hdr))) {
        return 2;
    }
    template_size = probe_rd32(hdr + 0);
    reloc_count = probe_rd32(hdr + 4);
    bo_base_count = probe_rd32(hdr + 8);
    if (reloc_count > LP_MAX_RELOCS ||
        template_size > LP_MAX_TEMPLATES_BYTES ||
        bo_base_count > LP_MAX_BUFFERS) {
        return 2;
    }

    if (bo_base_count > 0u) {
        size_t raw_bytes = (size_t)bo_base_count * 8u;
        base_raw = (uint8_t *)malloc(raw_bytes);
        bo_bases = (uint64_t *)malloc((size_t)bo_base_count * sizeof(uint64_t));
        if (base_raw == NULL || bo_bases == NULL || !probe_read_exact(base_raw, raw_bytes)) {
            free(base_raw);
            free(bo_bases);
            return 2;
        }
        for (i = 0u; i < bo_base_count; ++i) {
            bo_bases[i] = probe_rd64(base_raw + (size_t)i * 8u);
        }
        free(base_raw);
    }
    if (reloc_count > 0u) {
        size_t bytes = (size_t)reloc_count * sizeof(lp_reloc_t);
        relocs = (lp_reloc_t *)malloc(bytes);
        if (relocs == NULL || !probe_read_exact(relocs, bytes)) {
            free(bo_bases);
            free(relocs);
            return 2;
        }
    }
    if (template_size > 0u) {
        template_buf = (uint8_t *)malloc((size_t)template_size);
        if (template_buf == NULL || !probe_read_exact(template_buf, (size_t)template_size)) {
            free(bo_bases);
            free(relocs);
            free(template_buf);
            return 2;
        }
    }

    rc = lp_reloc_apply(
        template_buf,
        template_size,
        relocs,
        reloc_count,
        bo_bases,
        bo_base_count
    );
    probe_wr32(rc_le, (uint32_t)rc);
    if (fwrite(rc_le, 1u, sizeof(rc_le), stdout) != sizeof(rc_le)) {
        rc = 2;
    } else if (rc == LITENPU_OK && template_size > 0u) {
        if (fwrite(template_buf, 1u, (size_t)template_size, stdout) != (size_t)template_size) {
            rc = 2;
        }
    }

    free(bo_bases);
    free(relocs);
    free(template_buf);
    return (rc == 2) ? 2 : 0;
}

static int probe_hw_geom(void)
{
    uint8_t raw[LP_HW_GEOMETRY_BYTES * 2u];
    lp_hw_geometry_t actual;
    lp_hw_geometry_t expected;
    uint64_t computed;
    int rc;

    if (!probe_read_exact(raw, sizeof(raw))) {
        return 2;
    }
    probe_decode_geometry(raw, &actual);
    probe_decode_geometry(raw + LP_HW_GEOMETRY_BYTES, &expected);
    rc = lp_hw_geometry_validate(&actual, &expected);
    computed = lp_hw_geometry_compute_hash(&actual);
    printf("rc=%d hash=%016llx\n", rc, (unsigned long long)computed);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        return 2;
    }
    if (strcmp(argv[1], "reloc_validate") == 0) {
        return probe_reloc_validate();
    }
    if (strcmp(argv[1], "reloc_apply") == 0) {
        return probe_reloc_apply();
    }
    if (strcmp(argv[1], "hw_geom") == 0) {
        return probe_hw_geom();
    }
    return 2;
}
