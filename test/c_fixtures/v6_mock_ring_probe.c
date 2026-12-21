/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Host-only Phase 4 test fixture: validated v6 package -> C loader/binding ->
 * mock backend default `CommandRing v2` (`CMDQ_WPTR` -> `mock_step_cmdq`) 0-ULP
 * probe used by `test/test_plan_executor_serial.py` and `test/test_reloc_contract.py`.
 *
 * This fixture is NOT a production executor: it reads the test-side LCP2 constants
 * header and plan tensor spans only to populate mock memory slabs, calls the
 * package loader/binder `lp_pkg_load_and_validate_ctx`/`lp_binding_apply_relocs`, copies
 * the patched 64-byte `HWTileDesc` templates into a mock CommandRing slab in declared
 * order, writes `CMDQ_RING_BASE_LO/HI/ORDER/WPTR` CSRs through the mock backend ops,
 * reads the output tensor span, and compares bytes against the expected file.
 *
 * Build: strict `-std=c99 -Wall -Wextra -Werror` for this probe; linked with
 * `litenpu_plan_loader.c`, the five `litenpu_plan_validator*.c` owner modules,
 * `backend_mock.c`, `mock_tile_exec.c` (`-pthread`).
 */

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "litenpu_plan.h"
#include "litenpu_reloc.h"
#include "litenpu_plan_loader.h"
#include "litenpu_hw_regs.h"
#include "litenpu_internal.h"

#define PROBE_SLOT_COUNT 6u
#define PROBE_LCP2_MAGIC 0x3250434CU /* b"LCP2" little-endian */
#define PROBE_LCP2_VERSION 2u
#define PROBE_FNV1A64_OFFSET 0xcbf29ce484222325ULL
#define PROBE_FNV1A64_PRIME 0x100000001b3ULL

typedef struct {
    const char *pkg_path;
    const char *input_path;
    const char *expected_path;
    const char *emit_path;
    int have_geom;
    lp_hw_geometry_t geom;
    uint32_t features;
    int expect_load_rc;
    int expect_bind_rc;
    int expect_ring_ok;
    uint32_t expect_ring_err_mask;
    int32_t expect_err_idx;
    uint32_t expect_completed_seq;
    char binding_mode[16];
    int base_map;
    int have_dev_base;
    uint64_t dev_base;
    int have_vram;
    uint64_t vram_bytes;
    int have_dma_offset;
    uint64_t dma_offset;
    int shared_window;
    int drop_binding[PROBE_SLOT_COUNT];
    uint32_t space_override[PROBE_SLOT_COUNT];
    int have_base_override[PROBE_SLOT_COUNT];
    uint64_t base_override[PROBE_SLOT_COUNT];
    int have_window_offset;
    uint64_t window_offset;
    int have_onchip_kb;
    uint32_t onchip_kb;
    uint32_t fault_mask;
    uint32_t fault_after;
    int32_t corrupt_opcode;
    int fence_last;
    int ring_order;
} probe_args_t;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t record_count;
    uint32_t weights_offset;
    uint32_t weights_size;
    uint32_t epilogue_offset;
    uint32_t epilogue_size;
    uint32_t params_offset;
    uint32_t params_size;
    uint32_t aux_offset;
    uint32_t aux_size;
    uint32_t op_records_offset;
    uint32_t op_records_size;
    uint32_t io_records_offset;
    uint32_t io_records_size;
    uint32_t total_size;
} probe_lcp2_t;

static uint32_t probe_rd32(const uint8_t *p)
{
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static void probe_wr32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint64_t probe_fnv1a64(const uint8_t *data, size_t len)
{
    uint64_t h = PROBE_FNV1A64_OFFSET;
    size_t i;

    for (i = 0u; i < len; ++i) {
        h ^= (uint64_t)data[i];
        h *= PROBE_FNV1A64_PRIME;
    }
    return h;
}

static int probe_parse_u64(const char *s, uint64_t *out)
{
    char *end = NULL;
    unsigned long long val;

    if (s == NULL || s[0] == '\0' || s[0] == '-') {
        return 0;
    }
    errno = 0;
    val = strtoull(s, &end, 0);
    if (errno != 0 || end == s || end == NULL || *end != '\0') {
        return 0;
    }
    *out = (uint64_t)val;
    return 1;
}

static int probe_parse_i32(const char *s, int32_t *out)
{
    char *end = NULL;
    long val;

    if (s == NULL || s[0] == '\0') {
        return 0;
    }
    errno = 0;
    val = strtol(s, &end, 0);
    if (errno != 0 || end == s || end == NULL || *end != '\0' ||
        val < (long)INT32_MIN || val > (long)INT32_MAX) {
        return 0;
    }
    *out = (int32_t)val;
    return 1;
}

static int probe_parse_slot_value(const char *s, uint32_t *slot, uint64_t *value)
{
    const char *colon = strchr(s, ':');
    char slot_buf[16];
    uint64_t slot_u = 0u;
    size_t len;

    if (colon == NULL) {
        return 0;
    }
    len = (size_t)(colon - s);
    if (len == 0u || len >= sizeof(slot_buf)) {
        return 0;
    }
    memcpy(slot_buf, s, len);
    slot_buf[len] = '\0';
    if (!probe_parse_u64(slot_buf, &slot_u) || slot_u >= PROBE_SLOT_COUNT) {
        return 0;
    }
    if (!probe_parse_u64(colon + 1, value)) {
        return 0;
    }
    *slot = (uint32_t)slot_u;
    return 1;
}

static int probe_parse_slot_u32(const char *s, uint32_t *slot, uint32_t *value)
{
    uint64_t v = 0u;
    uint32_t sl = 0u;

    if (!probe_parse_slot_value(s, &sl, &v) || v > 0xFFFFFFFFULL) {
        return 0;
    }
    *slot = sl;
    *value = (uint32_t)v;
    return 1;
}

static int probe_parse_geometry(const char *s, lp_hw_geometry_t *geom)
{
    char buf[256];
    char *p = buf;
    uint32_t vals[7];
    size_t len = strlen(s);
    uint32_t i;

    if (len == 0u || len >= sizeof(buf)) {
        return 0;
    }
    memcpy(buf, s, len + 1u);
    memset(geom, 0, sizeof(*geom));
    for (i = 0u; i < 7u; ++i) {
        char *comma = strchr(p, ',');
        uint64_t v = 0u;
        if (i < 6u) {
            if (comma == NULL) {
                return 0;
            }
            *comma = '\0';
        } else if (comma != NULL) {
            return 0;
        }
        if (!probe_parse_u64(p, &v) || v > 0xFFFFFFFFULL) {
            return 0;
        }
        vals[i] = (uint32_t)v;
        p = (comma != NULL) ? (comma + 1) : p;
    }
    geom->tile_m = vals[0];
    geom->tile_n = vals[1];
    geom->tile_k = vals[2];
    geom->simd_k = vals[3];
    geom->lanes_n = vals[4];
    geom->dma_bus_width = vals[5];
    geom->onchip_arena_bytes = vals[6];
    geom->reserved = 0u;
    geom->hash = lp_hw_geometry_compute_hash(geom);
    return 1;
}

static int probe_read_file(const char *path, uint8_t **data_out, size_t *len_out)
{
    FILE *f;
    long sz;
    uint8_t *buf;
    size_t n;

    *data_out = NULL;
    *len_out = 0u;
    if (path == NULL) {
        return 0;
    }
    f = fopen(path, "rb");
    if (f == NULL) {
        return 0;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        (void)fclose(f);
        return 0;
    }
    sz = ftell(f);
    if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) {
        (void)fclose(f);
        return 0;
    }
    n = (size_t)sz;
    buf = (uint8_t *)malloc((n > 0u) ? n : 1u);
    if (buf == NULL) {
        (void)fclose(f);
        return 0;
    }
    if (n > 0u && fread(buf, 1u, n, f) != n) {
        free(buf);
        (void)fclose(f);
        return 0;
    }
    (void)fclose(f);
    *data_out = buf;
    *len_out = n;
    return 1;
}

static int probe_write_file(const char *path, const uint8_t *data, size_t len)
{
    FILE *f = fopen(path, "wb");
    if (f == NULL) {
        return 0;
    }
    if (len > 0u && fwrite(data, 1u, len, f) != len) {
        (void)fclose(f);
        return 0;
    }
    return (fclose(f) == 0);
}

static int probe_parse_lcp2(const uint8_t *raw, uint32_t len, probe_lcp2_t *out)
{
    uint32_t w[16];
    uint32_t i;

    if (raw == NULL || len < 64u) {
        return 0;
    }
    for (i = 0u; i < 16u; ++i) {
        w[i] = probe_rd32(raw + (size_t)i * 4u);
    }
    out->magic = w[0];
    out->version = w[1];
    out->record_count = w[2];
    out->weights_offset = w[3];
    out->weights_size = w[4];
    out->epilogue_offset = w[5];
    out->epilogue_size = w[6];
    out->params_offset = w[7];
    out->params_size = w[8];
    out->aux_offset = w[9];
    out->aux_size = w[10];
    out->op_records_offset = w[11];
    out->op_records_size = w[12];
    out->io_records_offset = w[13];
    out->io_records_size = w[14];
    out->total_size = w[15];
    if (out->magic != PROBE_LCP2_MAGIC || out->version != PROBE_LCP2_VERSION ||
        out->total_size != len) {
        return 0;
    }
    if ((uint64_t)out->weights_offset + (uint64_t)out->weights_size > (uint64_t)len ||
        (uint64_t)out->epilogue_offset + (uint64_t)out->epilogue_size > (uint64_t)len ||
        (uint64_t)out->params_offset + (uint64_t)out->params_size > (uint64_t)len ||
        (uint64_t)out->aux_offset + (uint64_t)out->aux_size > (uint64_t)len ||
        (uint64_t)out->op_records_offset + (uint64_t)out->op_records_size > (uint64_t)len ||
        (uint64_t)out->io_records_offset + (uint64_t)out->io_records_size > (uint64_t)len) {
        return 0;
    }
    return 1;
}

static int probe_find_single_span(
    const lp_loaded_package_t *loaded,
    uint16_t                    slot,
    uint32_t                   *offset_out,
    uint32_t                   *len_out)
{
    uint32_t found = 0u;
    uint32_t ti;
    uint32_t si;

    for (ti = 0u; ti < loaded->tensor_count; ++ti) {
        lp_tensor_desc_t t;
        if (lp_load_read_tensor(loaded, ti, &t) != LITENPU_OK) {
            return 0;
        }
        for (si = 0u; si < (uint32_t)t.span_count; ++si) {
            if (t.spans[si].buffer_slot != slot) {
                continue;
            }
            if (found == 0u) {
                *offset_out = t.spans[si].byte_offset;
                *len_out = t.spans[si].byte_len;
            } else if (*offset_out != t.spans[si].byte_offset ||
                       *len_out != t.spans[si].byte_len) {
                return 0;
            }
            found += 1u;
        }
    }
    return (found == 1u) ? 1 : 0;
}

static uint64_t probe_align_up(uint64_t v, uint64_t a)
{
    return ((v + a - 1ULL) / a) * a;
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
}

static int probe_parse_args(int argc, char **argv, probe_args_t *a)
{
    int i;

    memset(a, 0, sizeof(*a));
    a->features = 0xFFFFFFFFu;
    a->expect_completed_seq = 0xFFFFFFFFu;
    a->expect_err_idx = -1;
    a->corrupt_opcode = -1;
    a->ring_order = -1;
    a->base_map = 0;
    a->expect_ring_ok = 1;
    a->expect_ring_err_mask = 0u;
    strcpy(a->binding_mode, "auto");
    for (i = 0; i < (int)PROBE_SLOT_COUNT; ++i) {
        a->space_override[i] = 0xFFFFFFFFu;
    }

    for (i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        const char *val = NULL;
        uint64_t u = 0u;
        uint32_t s = 0u;
        uint32_t v = 0u;

#define PROBE_NEED_VAL() do { \
            if (i + 1 >= argc) { \
                fprintf(stderr, "missing value for %s\n", arg); \
                return 0; \
            } \
            val = argv[++i]; \
        } while (0)

        if (strcmp(arg, "--pkg") == 0) {
            PROBE_NEED_VAL();
            a->pkg_path = val;
        } else if (strcmp(arg, "--input") == 0) {
            PROBE_NEED_VAL();
            a->input_path = val;
        } else if (strcmp(arg, "--expected") == 0) {
            PROBE_NEED_VAL();
            a->expected_path = val;
        } else if (strcmp(arg, "--emit-output") == 0) {
            PROBE_NEED_VAL();
            a->emit_path = val;
        } else if (strcmp(arg, "--geom") == 0) {
            PROBE_NEED_VAL();
            if (!probe_parse_geometry(val, &a->geom)) {
                return 0;
            }
            a->have_geom = 1;
        } else if (strcmp(arg, "--features") == 0) {
            PROBE_NEED_VAL();
            if (!probe_parse_u64(val, &u) || u > 0xFFFFFFFFULL) {
                return 0;
            }
            a->features = (uint32_t)u;
        } else if (strcmp(arg, "--expect-load-rc") == 0) {
            PROBE_NEED_VAL();
            if (!probe_parse_i32(val, &a->expect_load_rc)) {
                return 0;
            }
        } else if (strcmp(arg, "--expect-bind-rc") == 0) {
            PROBE_NEED_VAL();
            if (!probe_parse_i32(val, &a->expect_bind_rc)) {
                return 0;
            }
        } else if (strcmp(arg, "--expect-ring-ok") == 0) {
            PROBE_NEED_VAL();
            if (!probe_parse_u64(val, &u) || u > 1ULL) {
                return 0;
            }
            a->expect_ring_ok = (int)u;
        } else if (strcmp(arg, "--expect-ring-err-mask") == 0) {
            PROBE_NEED_VAL();
            if (!probe_parse_u64(val, &u) || u > 0xFFFFFFFFULL) {
                return 0;
            }
            a->expect_ring_err_mask = (uint32_t)u;
        } else if (strcmp(arg, "--expect-err-idx") == 0) {
            PROBE_NEED_VAL();
            if (!probe_parse_i32(val, &a->expect_err_idx)) {
                return 0;
            }
        } else if (strcmp(arg, "--expect-completed-seq") == 0) {
            PROBE_NEED_VAL();
            if (!probe_parse_u64(val, &u) || u > 0xFFFFFFFFULL) {
                return 0;
            }
            a->expect_completed_seq = (uint32_t)u;
        } else if (strcmp(arg, "--binding-mode") == 0) {
            PROBE_NEED_VAL();
            if (strlen(val) >= sizeof(a->binding_mode)) {
                return 0;
            }
            strcpy(a->binding_mode, val);
        } else if (strcmp(arg, "--base-map") == 0) {
            PROBE_NEED_VAL();
            if (!probe_parse_u64(val, &u) || u > 2ULL) {
                return 0;
            }
            a->base_map = (int)u;
        } else if (strcmp(arg, "--dev-base") == 0) {
            PROBE_NEED_VAL();
            if (!probe_parse_u64(val, &a->dev_base)) {
                return 0;
            }
            a->have_dev_base = 1;
        } else if (strcmp(arg, "--vram") == 0) {
            PROBE_NEED_VAL();
            if (!probe_parse_u64(val, &a->vram_bytes) || a->vram_bytes == 0u) {
                return 0;
            }
            a->have_vram = 1;
        } else if (strcmp(arg, "--dma-phys-offset") == 0) {
            PROBE_NEED_VAL();
            if (!probe_parse_u64(val, &a->dma_offset)) {
                return 0;
            }
            a->have_dma_offset = 1;
        } else if (strcmp(arg, "--shared-window") == 0) {
            a->shared_window = 1;
        } else if (strcmp(arg, "--drop-binding") == 0) {
            PROBE_NEED_VAL();
            if (!probe_parse_u64(val, &u) || u >= PROBE_SLOT_COUNT) {
                return 0;
            }
            a->drop_binding[u] = 1;
        } else if (strcmp(arg, "--space-override") == 0) {
            PROBE_NEED_VAL();
            if (!probe_parse_slot_u32(val, &s, &v)) {
                return 0;
            }
            a->space_override[s] = v;
        } else if (strcmp(arg, "--slot-base") == 0) {
            PROBE_NEED_VAL();
            if (!probe_parse_slot_value(val, &s, &u)) {
                return 0;
            }
            a->have_base_override[s] = 1;
            a->base_override[s] = u;
        } else if (strcmp(arg, "--window-offset") == 0) {
            PROBE_NEED_VAL();
            if (!probe_parse_u64(val, &a->window_offset)) {
                return 0;
            }
            a->have_window_offset = 1;
        } else if (strcmp(arg, "--onchip-kb") == 0) {
            PROBE_NEED_VAL();
            if (!probe_parse_u64(val, &u) || u > 0xFFFFFFFFULL) {
                return 0;
            }
            a->have_onchip_kb = 1;
            a->onchip_kb = (uint32_t)u;
        } else if (strcmp(arg, "--fault-inject") == 0) {
            PROBE_NEED_VAL();
            if (!probe_parse_u64(val, &u) || u > 0xFFFFFFFFULL) {
                return 0;
            }
            a->fault_mask = (uint32_t)u;
        } else if (strcmp(arg, "--fault-after") == 0) {
            PROBE_NEED_VAL();
            if (!probe_parse_u64(val, &u) || u > 0xFFFFFFFFULL) {
                return 0;
            }
            a->fault_after = (uint32_t)u;
        } else if (strcmp(arg, "--corrupt-opcode") == 0) {
            PROBE_NEED_VAL();
            if (!probe_parse_i32(val, &a->corrupt_opcode) || a->corrupt_opcode < 0) {
                return 0;
            }
        } else if (strcmp(arg, "--fence-last") == 0) {
            a->fence_last = 1;
        } else if (strcmp(arg, "--ring-order") == 0) {
            PROBE_NEED_VAL();
            if (!probe_parse_i32(val, &a->ring_order) || a->ring_order < 0 ||
                a->ring_order > (int)LITENPU_CMDQ_MAX_RING_ORDER) {
                return 0;
            }
        } else {
            fprintf(stderr, "unknown arg: %s\n", arg);
            return 0;
        }
#undef PROBE_NEED_VAL
    }
    if (a->pkg_path == NULL) {
        fprintf(stderr, "missing --pkg\n");
        return 0;
    }
    return 1;
}

static int probe_run(const probe_args_t *a)
{
    static const uint32_t k_slot_spaces[PROBE_SLOT_COUNT] = {
        (uint32_t)LITENPU_SPACE_INPUT,
        (uint32_t)LITENPU_SPACE_WEIGHTS,
        (uint32_t)LITENPU_SPACE_LUT,
        (uint32_t)LITENPU_SPACE_AUX_KV,
        (uint32_t)LITENPU_SPACE_ARENA,
        (uint32_t)LITENPU_SPACE_OUTPUT
    };
    static const uint64_t k_map_dev_base[3] = {
        0x0000000010000000ULL,
        0x0000000200000000ULL,
        0x0000000008000000ULL
    };
    static const uint64_t k_map_dma_offset[3] = {
        0x0000000000000000ULL,
        0x0000000000000000ULL,
        0x0000000010000000ULL
    };
    static const uint64_t k_slot_poison_base = 0x00000000DEADBEEFULL;

    uint8_t *pkg_bytes = NULL;
    size_t pkg_len_sz = 0u;
    uint32_t pkg_len = 0u;
    lp_loaded_package_t loaded;
    lp_load_diag_t diag;
    int load_rc;
    int failures = 0;
    int have_backend = 0;
    const litenpu_backend_ops_t *ops = NULL;
    void *bctx = NULL;
    int mock_rc;
    lp_hw_geometry_t pkg_geom;
    uint32_t space_override_rc = 0u;
    probe_lcp2_t lcp;
    uint32_t in_off = 0u, in_len = 0u, out_off = 0u, out_len = 0u;
    uint32_t template_count = 0u;
    uint32_t reloc_w32 = 0u, reloc_w64 = 0u;
    uint32_t op_set_base_count = 0u;
    uint32_t tile_count = 0u;
    uint32_t nop_fence_count = 0u;
    uint32_t expected_template_off = 0u;
    uint32_t hw_step_count = 0u;
    uint32_t i;
    uint64_t slot_logical[PROBE_SLOT_COUNT];
    uint64_t slot_region[PROBE_SLOT_COUNT];
    uint64_t slot_off[PROBE_SLOT_COUNT];
    uint8_t *slot_host[PROBE_SLOT_COUNT];
    litenpu_dev_addr_t slot_dev[PROBE_SLOT_COUNT];
    litenpu_dev_addr_t win_dev = 0u;
    uint8_t *win_host = NULL;
    lp_slot_binding_t bindings[PROBE_SLOT_COUNT];
    lp_load_diag_t bind_diag;
    int bind_rc = 0;
    int bind_unchanged = 0;
    uint8_t *templates_copy = NULL;
    uint8_t *input_data = NULL;
    size_t input_len = 0u;
    uint8_t *expected_data = NULL;
    size_t expected_len = 0u;
    uint8_t *actual_out = NULL;
    uint8_t *ring_host = NULL;
    litenpu_dev_addr_t ring_dev = 0u;
    uint32_t desc_count = 0u;
    uint32_t ring_order = 0u;
    uint64_t ring_size_bytes = 0u;
    uint32_t expected_completed_seq = 0u;
    uint32_t status = 0u, cmdq_status = 0u, rptr = 0u, wptr = 0u;
    uint32_t completed_seq = 0u, err_idx = 0u, irq_status = 0u, perf_cycles = 0u;
    int ring_ok = 0;
    int binding_mode_op_set_base = 0;
    const char *base_reg_prog = "none";

    memset(&loaded, 0, sizeof(loaded));
    memset(&diag, 0, sizeof(diag));
    memset(&bind_diag, 0, sizeof(bind_diag));
    memset(&lcp, 0, sizeof(lcp));
    memset(slot_host, 0, sizeof(slot_host));
    memset(slot_dev, 0, sizeof(slot_dev));
    memset(bindings, 0, sizeof(bindings));
    memset(slot_logical, 0, sizeof(slot_logical));
    memset(slot_region, 0, sizeof(slot_region));
    memset(slot_off, 0, sizeof(slot_off));

    if (!probe_read_file(a->pkg_path, &pkg_bytes, &pkg_len_sz)) {
        fprintf(stderr, "failed to read package\n");
        return 2;
    }
    if (pkg_len_sz > 0xFFFFFFFFu) {
        free(pkg_bytes);
        fprintf(stderr, "package too large\n");
        return 2;
    }
    pkg_len = (uint32_t)pkg_len_sz;
    printf("geom_present=%d\n", a->have_geom ? 1 : 0);
    printf("features=0x%x\n", (unsigned)a->features);

    {
        lp_plan_validation_context_t vctx;
        memset(&vctx, 0, sizeof(vctx));
        vctx.available_features = a->features;
        if (a->have_geom) {
            vctx.hw_geometry = a->geom;
        } else {
            vctx.flags = LP_PLAN_VALIDATION_FLAG_IGNORE_GEOMETRY_MATCH;
        }
        load_rc = lp_pkg_load_and_validate_ctx(
            pkg_bytes, pkg_len, &vctx, &loaded, &diag);
    }
    printf("load_rc=%d\n", load_rc);
    probe_print_diag("diag", &diag);
    if (load_rc != diag.code) {
        failures += 1;
    }
    if (load_rc != a->expect_load_rc) {
        failures += 1;
    }
    if (load_rc != LITENPU_OK) {
        if (loaded.pkg != NULL || loaded.pkg_bytes != 0u ||
            loaded.tensor_count != 0u || loaded.step_count != 0u) {
            failures += 1;
        }
        printf("result=%s\n", failures == 0 ? "PASS" : "FAIL");
        free(pkg_bytes);
        return (failures == 0) ? 0 : 1;
    }
    if (a->expect_load_rc != 0) {
        failures += 1;
        printf("result=%s\n", failures == 0 ? "PASS" : "FAIL");
        free(pkg_bytes);
        return 1;
    }

    if (loaded.buffer_count != PROBE_SLOT_COUNT ||
        loaded.templates_bytes % LP_HW_TILE_DESC_BYTES != 0u ||
        loaded.templates_bytes == 0u ||
        loaded.plan.template_count != loaded.templates_bytes / LP_HW_TILE_DESC_BYTES) {
        printf("error=unsupported_plan_shape\n");
        failures += 1;
        printf("result=%s\n", failures == 0 ? "PASS" : "FAIL");
        free(pkg_bytes);
        return 1;
    }
    template_count = loaded.templates_bytes / LP_HW_TILE_DESC_BYTES;
    desc_count = template_count;

    /* All active steps must be COMPUTE_HW with non-overlapping declared-order templates. */
    for (i = 0u; i < loaded.step_count; ++i) {
        lp_step_t step;
        if (lp_load_read_step(&loaded, i, &step) != LITENPU_OK) {
            failures += 1;
            break;
        }
        if (step.kind != (uint8_t)LP_STEP_COMPUTE_HW ||
            step.template_size == 0u ||
            (step.template_size % LP_HW_TILE_DESC_BYTES) != 0u ||
            step.template_offset != expected_template_off) {
            printf("error=unsupported_step:%u\n", (unsigned)i);
            failures += 1;
            break;
        }
        expected_template_off += step.template_size;
        hw_step_count += 1u;
    }
    if (expected_template_off != loaded.templates_bytes) {
        printf("error=template_coverage\n");
        failures += 1;
    }
    if (failures != 0) {
        printf("result=FAIL\n");
        free(pkg_bytes);
        return 1;
    }
    for (i = 0u; i < loaded.reloc_count; ++i) {
        lp_reloc_t rel;
        if (lp_load_read_reloc(&loaded, i, &rel) != LITENPU_OK) {
            failures += 1;
            break;
        }
        if (rel.width == (uint8_t)LP_RELOC_WIDTH_32) {
            reloc_w32 += 1u;
        } else if (rel.width == (uint8_t)LP_RELOC_WIDTH_64) {
            reloc_w64 += 1u;
        }
    }
    for (i = 0u; i < template_count; ++i) {
        const uint8_t *desc = loaded.templates_raw +
                              (size_t)i * LP_HW_TILE_DESC_BYTES;
        uint32_t w15 = probe_rd32(desc + LP_HW_TILE_DESC_W15_OFFSET);
        uint32_t opcode = (w15 >> LP_HW_TILE_DESC_OPCODE_SHIFT) &
                          LP_HW_TILE_DESC_OPCODE_MASK;
        if (opcode == (uint32_t)LP_HW_TILE_DESC_OP_TILE) {
            tile_count += 1u;
        } else if (opcode == (uint32_t)LP_HW_TILE_DESC_OP_SET_BASE) {
            op_set_base_count += 1u;
        } else if (opcode == (uint32_t)LP_HW_TILE_DESC_OP_NOP_FENCE) {
            nop_fence_count += 1u;
        }
    }
    printf("templates=%u\n", (unsigned)template_count);
    printf("templates_bytes=%u\n", (unsigned)loaded.templates_bytes);
    printf("relocs=%u\n", (unsigned)loaded.reloc_count);
    printf("relocs_w32=%u\n", (unsigned)reloc_w32);
    printf("relocs_w64=%u\n", (unsigned)reloc_w64);
    printf("steps=%u\n", (unsigned)hw_step_count);
    printf("op_set_base=%u\n", (unsigned)op_set_base_count);
    printf("nop_fence=%u\n", (unsigned)nop_fence_count);
    printf("tile_templates=%u\n", (unsigned)tile_count);
    printf("templates_fnv64=%016llx\n",
           (unsigned long long)probe_fnv1a64(loaded.templates_raw,
                                              (size_t)loaded.templates_bytes));

    /* Test-side LCP2 constants header parse and plan tensor span derivation. */
    if (!probe_parse_lcp2(loaded.constants_raw, loaded.constants_bytes, &lcp)) {
        printf("error=bad_lcp2\n");
        failures += 1;
    }
    if (!probe_find_single_span(&loaded, 0u, &in_off, &in_len) ||
        !probe_find_single_span(&loaded, 5u, &out_off, &out_len)) {
        printf("error=unsupported_io_spans\n");
        failures += 1;
    }
    for (i = 0u; i < PROBE_SLOT_COUNT; ++i) {
        lp_buffer_slot_t b;
        if (lp_load_read_buffer(&loaded, i, &b) != LITENPU_OK) {
            failures += 1;
            break;
        }
        slot_logical[i] = b.size;
        slot_region[i] = probe_align_up((b.size > 0ULL) ? b.size : 64ULL, 64ULL);
    }
    if (failures == 0) {
        if (lcp.weights_size > slot_logical[1] ||
            lcp.epilogue_size > slot_logical[2] ||
            lcp.total_size > slot_logical[3] ||
            (uint64_t)in_off + (uint64_t)in_len > slot_logical[0] ||
            (uint64_t)out_off + (uint64_t)out_len > slot_logical[5]) {
            printf("error=buffer_span_out_of_bounds\n");
            failures += 1;
        }
    }
    if (failures != 0) {
        printf("result=FAIL\n");
        free(pkg_bytes);
        return 1;
    }
    printf("slot_buffer_sizes=%llu,%llu,%llu,%llu,%llu,%llu\n",
           (unsigned long long)slot_logical[0],
           (unsigned long long)slot_logical[1],
           (unsigned long long)slot_logical[2],
           (unsigned long long)slot_logical[3],
           (unsigned long long)slot_logical[4],
           (unsigned long long)slot_logical[5]);
    printf("input_span_offset=%u\n", (unsigned)in_off);
    printf("input_span_bytes=%u\n", (unsigned)in_len);
    printf("output_span_offset=%u\n", (unsigned)out_off);
    printf("output_span_bytes=%u\n", (unsigned)out_len);

    /* Open mock backend configured to match package geometry/features. */
    pkg_geom = loaded.header.hw_geometry;
    if (strcmp(a->binding_mode, "auto") == 0) {
        binding_mode_op_set_base = (op_set_base_count > 0u) ? 1 : 0;
    } else if (strcmp(a->binding_mode, "op_set_base") == 0) {
        if (op_set_base_count == 0u) {
            printf("error=binding_mode_no_set_base_templates\n");
            failures += 1;
        }
        binding_mode_op_set_base = 1;
    } else if (strcmp(a->binding_mode, "base_reg") == 0) {
        if (op_set_base_count > 0u) {
            printf("error=binding_mode_has_set_base_templates\n");
            failures += 1;
        }
        binding_mode_op_set_base = 0;
    } else {
        printf("error=binding_mode_invalid\n");
        failures += 1;
    }
    if (failures != 0) {
        printf("result=FAIL\n");
        free(pkg_bytes);
        return 1;
    }
    printf("binding_mode=%s\n", binding_mode_op_set_base ? "op_set_base" : "base_reg");

    {
        litenpu_mock_cfg_t mcfg;
        uint32_t onchip_kb;
        int mock_caps_ok = 1;
        litenpu_core_caps_t caps;

        litenpu_mock_cfg_init_default(&mcfg);
        mcfg.num_cores = 1u;
        mcfg.has_dev_base_addr = true;
        mcfg.dev_base_addr = a->have_dev_base ? a->dev_base : k_map_dev_base[a->base_map];
        mcfg.dma_phys_offset = a->have_dma_offset ? a->dma_offset : k_map_dma_offset[a->base_map];
        if (a->have_vram) {
            mcfg.vram_bytes = a->vram_bytes;
        }
        mcfg.has_feature_mask = true;
        mcfg.feature_mask = a->features;
        if (a->have_onchip_kb) {
            onchip_kb = a->onchip_kb;
        } else {
            if ((pkg_geom.onchip_arena_bytes % 1024u) != 0u) {
                printf("error=onchip_geometry_not_kb_multiple\n");
                free(pkg_bytes);
                return 1;
            }
            onchip_kb = pkg_geom.onchip_arena_bytes / 1024u;
        }
        if (pkg_geom.tile_m == 0u || pkg_geom.tile_m > 255u ||
            pkg_geom.tile_n == 0u || pkg_geom.tile_n > 255u ||
            pkg_geom.tile_k == 0u || pkg_geom.tile_k > 255u ||
            pkg_geom.simd_k == 0u || pkg_geom.simd_k > 255u ||
            pkg_geom.lanes_n == 0u || pkg_geom.lanes_n > 255u ||
            (pkg_geom.dma_bus_width % 8u) != 0u ||
            pkg_geom.dma_bus_width == 0u ||
            (pkg_geom.dma_bus_width / 8u) > 255u ||
            onchip_kb > LITENPU_TOPOLOGY_ONCHIP_KB_MASK) {
            printf("error=mock_config_geometry_range\n");
            free(pkg_bytes);
            return 1;
        }
        mcfg.tile_m = (uint8_t)pkg_geom.tile_m;
        mcfg.tile_n = (uint8_t)pkg_geom.tile_n;
        mcfg.tile_k = (uint8_t)pkg_geom.tile_k;
        mcfg.simd_k = (uint8_t)pkg_geom.simd_k;
        mcfg.lanes_n = (uint8_t)pkg_geom.lanes_n;
        mcfg.dma_bytes = (uint8_t)(pkg_geom.dma_bus_width / 8u);
        if (onchip_kb == 0u) {
            mcfg.use_zero_onchip = true;
            mcfg.onchip_kb = 0u;
        } else {
            mcfg.use_zero_onchip = false;
            mcfg.onchip_kb = onchip_kb;
        }
        printf("base_map=%d\n", a->base_map);
        printf("dev_base=0x%llx\n", (unsigned long long)mcfg.dev_base_addr);
        printf("dma_phys_offset=0x%llx\n", (unsigned long long)mcfg.dma_phys_offset);
        printf("onchip_kb=%u\n", (unsigned)onchip_kb);
        printf("shared_window=%d\n", a->shared_window ? 1 : 0);

        ops = litenpu_backend_mock_ops();
        if (ops == NULL) {
            printf("error=no_mock_ops\n");
            free(pkg_bytes);
            return 1;
        }
        mock_rc = ops->open("mock://", &mcfg, &bctx);
        printf("mock_open_rc=%d\n", mock_rc);
        if (mock_rc != LITENPU_OK || bctx == NULL) {
            printf("result=FAIL\n");
            free(pkg_bytes);
            return 1;
        }
        have_backend = 1;

        mock_rc = ops->get_core_topology(bctx, 0u, &caps);
        if (mock_rc != LITENPU_OK) {
            mock_caps_ok = 0;
        } else if ((uint32_t)caps.tile_m != pkg_geom.tile_m ||
                   (uint32_t)caps.tile_n != pkg_geom.tile_n ||
                   (uint32_t)caps.tile_k != pkg_geom.tile_k ||
                   (uint32_t)caps.simd_k != pkg_geom.simd_k ||
                   (uint32_t)caps.lanes_n != pkg_geom.lanes_n ||
                   (uint32_t)caps.dma_bytes != (pkg_geom.dma_bus_width / 8u) ||
                   caps.onchip_bytes != (uint64_t)onchip_kb * 1024ULL ||
                   caps.feature_mask != a->features) {
            mock_caps_ok = 0;
        }
        printf("caps_match=%d\n", mock_caps_ok);
        if (!mock_caps_ok) {
            failures += 1;
        }
    }

    /* Allocate mock slabs for all six fixed buffer slots (or one shared window). */
    if (a->shared_window) {
        uint64_t total = 0u;
        uint64_t off = 0u;
        int alloc_err = 0;
        for (i = 0u; i < PROBE_SLOT_COUNT; ++i) {
            if (total > UINT64_MAX - slot_region[i]) {
                alloc_err = 1;
                break;
            }
            slot_off[i] = off;
            total += slot_region[i];
            off = total;
        }
        if (!alloc_err) {
            mock_rc = ops->mem_alloc64(bctx, total, 64ULL, &win_dev, (void **)&win_host);
            if (mock_rc != LITENPU_OK || win_host == NULL) {
                alloc_err = 1;
            }
        }
        if (alloc_err) {
            printf("error=shared_window_alloc\n");
            failures += 1;
        } else {
            for (i = 0u; i < PROBE_SLOT_COUNT; ++i) {
                slot_host[i] = win_host + (size_t)slot_off[i];
                slot_dev[i] = win_dev + slot_off[i];
            }
        }
    } else {
        for (i = 0u; i < PROBE_SLOT_COUNT; ++i) {
            void *hp = NULL;
            slot_off[i] = 0u;
            mock_rc = ops->mem_alloc64(bctx, slot_region[i], 64ULL, &slot_dev[i], &hp);
            if (mock_rc != LITENPU_OK || hp == NULL) {
                printf("error=slot_alloc:%u\n", (unsigned)i);
                failures += 1;
                break;
            }
            slot_host[i] = (uint8_t *)hp;
        }
    }
    if (failures == 0) {
        if (a->shared_window) {
            printf("window_base=0x%llx\n", (unsigned long long)win_dev);
        }
        printf("bo_dev_addrs=0x%llx,0x%llx,0x%llx,0x%llx,0x%llx,0x%llx\n",
               (unsigned long long)slot_dev[0],
               (unsigned long long)slot_dev[1],
               (unsigned long long)slot_dev[2],
               (unsigned long long)slot_dev[3],
               (unsigned long long)slot_dev[4],
               (unsigned long long)slot_dev[5]);
    }
    if (failures != 0) {
        if (have_backend) {
            ops->close(bctx);
        }
        printf("result=%s\n", failures == 0 ? "PASS" : "FAIL");
        free(pkg_bytes);
        return 1;
    }

    /* Build slot binding table {space_id, base_addr64, window_offset}. */
    for (i = 0u; i < PROBE_SLOT_COUNT; ++i) {
        uint32_t space = k_slot_spaces[i];
        if (a->space_override[i] != 0xFFFFFFFFu) {
            if (a->space_override[i] > 255u) {
                space_override_rc += 1u;
            } else {
                space = a->space_override[i];
            }
        }
        bindings[i].valid = a->drop_binding[i] ? 0u : 1u;
        bindings[i].space_id = (uint8_t)space;
        bindings[i].reserved = 0u;
        if (a->have_base_override[i]) {
            bindings[i].base_addr64 = a->base_override[i];
        } else {
            bindings[i].base_addr64 = a->shared_window ? win_dev : slot_dev[i];
        }
        if (a->have_window_offset) {
            bindings[i].window_offset = a->window_offset;
        } else {
            bindings[i].window_offset = a->shared_window ? slot_off[i] : 0ULL;
        }
    }
    if (space_override_rc != 0u) {
        printf("error=space_override_range\n");
        failures += 1;
    }
    printf("binding_spaces=%u,%u,%u,%u,%u,%u\n",
           (unsigned)bindings[0].space_id,
           (unsigned)bindings[1].space_id,
           (unsigned)bindings[2].space_id,
           (unsigned)bindings[3].space_id,
           (unsigned)bindings[4].space_id,
           (unsigned)bindings[5].space_id);
    printf("base64s=0x%llx,0x%llx,0x%llx,0x%llx,0x%llx,0x%llx\n",
           (unsigned long long)bindings[0].base_addr64,
           (unsigned long long)bindings[1].base_addr64,
           (unsigned long long)bindings[2].base_addr64,
           (unsigned long long)bindings[3].base_addr64,
           (unsigned long long)bindings[4].base_addr64,
           (unsigned long long)bindings[5].base_addr64);
    printf("window_offsets=0x%llx,0x%llx,0x%llx,0x%llx,0x%llx,0x%llx\n",
           (unsigned long long)bindings[0].window_offset,
           (unsigned long long)bindings[1].window_offset,
           (unsigned long long)bindings[2].window_offset,
           (unsigned long long)bindings[3].window_offset,
           (unsigned long long)bindings[4].window_offset,
           (unsigned long long)bindings[5].window_offset);

    templates_copy = (uint8_t *)malloc((size_t)loaded.templates_bytes);
    if (templates_copy == NULL) {
        if (have_backend) {
            ops->close(bctx);
        }
        free(pkg_bytes);
        return 2;
    }
    memcpy(templates_copy, loaded.templates_raw, (size_t)loaded.templates_bytes);
    bind_rc = lp_binding_apply_relocs(
        templates_copy, loaded.templates_bytes, &loaded,
        bindings, PROBE_SLOT_COUNT, &bind_diag);
    printf("bind_rc=%d\n", bind_rc);
    probe_print_diag("bind_diag", &bind_diag);
    if (bind_rc == LITENPU_OK) {
        bind_unchanged = (memcmp(templates_copy, loaded.templates_raw,
                                 (size_t)loaded.templates_bytes) == 0) ? 1 : 0;
    } else {
        bind_unchanged = (memcmp(templates_copy, loaded.templates_raw,
                                 (size_t)loaded.templates_bytes) == 0) ? 1 : 0;
    }
    printf("bind_templates_unchanged=%d\n", bind_unchanged);
    printf("patched_fnv64=%016llx\n",
           (unsigned long long)probe_fnv1a64(templates_copy,
                                             (size_t)loaded.templates_bytes));
    if (bind_rc != bind_diag.code || bind_rc != a->expect_bind_rc) {
        failures += 1;
    }
    if (bind_rc != LITENPU_OK) {
        if (!bind_unchanged) {
            failures += 1;
        }
        printf("result=%s\n", failures == 0 ? "PASS" : "FAIL");
        if (have_backend) {
            ops->close(bctx);
        }
        free(templates_copy);
        free(pkg_bytes);
        return (failures == 0) ? 0 : 1;
    }
    if (a->expect_bind_rc != 0 || space_override_rc != 0u) {
        failures += 1;
        printf("result=FAIL\n");
        if (have_backend) {
            ops->close(bctx);
        }
        free(templates_copy);
        free(pkg_bytes);
        return 1;
    }
    if (failures != 0) {
        printf("result=FAIL\n");
        if (have_backend) {
            ops->close(bctx);
        }
        free(templates_copy);
        free(pkg_bytes);
        return 1;
    }

    /* Load input bytes and populate mock memory slabs. */
    if (a->input_path == NULL ||
        !probe_read_file(a->input_path, &input_data, &input_len)) {
        fprintf(stderr, "failed to read input\n");
        ops->close(bctx);
        free(templates_copy);
        free(pkg_bytes);
        return 2;
    }
    if (input_len != (size_t)in_len) {
        printf("input_bytes=%llu\n", (unsigned long long)input_len);
        printf("expected_input_bytes=%u\n", (unsigned)in_len);
        printf("error=input_length_mismatch\n");
        failures += 1;
    }
    if (a->expect_ring_ok != 0 && a->expected_path == NULL && a->emit_path == NULL) {
        printf("error=missing_expected_or_emit_output\n");
        failures += 1;
    }
    if (failures == 0) {
        memcpy(slot_host[0] + in_off, input_data, input_len);
        if (lcp.weights_size > 0u) {
            memcpy(slot_host[1], loaded.constants_raw + lcp.weights_offset,
                   (size_t)lcp.weights_size);
        }
        if (lcp.epilogue_size > 0u) {
            memcpy(slot_host[2], loaded.constants_raw + lcp.epilogue_offset,
                   (size_t)lcp.epilogue_size);
        }
        memcpy(slot_host[3], loaded.constants_raw, (size_t)lcp.total_size);
        for (i = 0u; i < 4u; ++i) {
            int src_rc = ops->mem_sync64(
                bctx, slot_dev[i], slot_host[i], slot_region[i], LITENPU_SYNC_TO_DEV);
            if (src_rc != LITENPU_OK) {
                failures += 1;
            }
        }
    }
    printf("input_bytes=%llu\n", (unsigned long long)input_len);
    printf("output_bytes=%u\n", (unsigned)out_len);
    if (failures != 0) {
        printf("result=FAIL\n");
        ops->close(bctx);
        free(input_data);
        free(templates_copy);
        free(pkg_bytes);
        return 1;
    }

    /* Allocate mock CommandRing slab and copy patched templates in declared order. */
    if (a->ring_order >= 0) {
        ring_order = (uint32_t)a->ring_order;
    } else {
        ring_order = LITENPU_CMDQ_MIN_RING_ORDER;
        while ((1u << ring_order) < desc_count &&
               ring_order < (uint32_t)LITENPU_CMDQ_MAX_RING_ORDER) {
            ring_order += 1u;
        }
    }
    if (ring_order > (uint32_t)LITENPU_CMDQ_MAX_RING_ORDER ||
        desc_count > (1u << ring_order)) {
        printf("error=ring_order_capacity\n");
        failures += 1;
        printf("result=FAIL\n");
        ops->close(bctx);
        free(input_data);
        free(templates_copy);
        free(pkg_bytes);
        return 1;
    }
    ring_size_bytes = (uint64_t)LITENPU_HW_DESC_BYTES << ring_order;
    mock_rc = ops->mem_alloc64(bctx, ring_size_bytes, 64ULL, &ring_dev, (void **)&ring_host);
    if (mock_rc != LITENPU_OK || ring_host == NULL) {
        printf("error=ring_alloc\n");
        ops->close(bctx);
        free(input_data);
        free(templates_copy);
        free(pkg_bytes);
        return 2;
    }
    memcpy(ring_host, templates_copy, (size_t)desc_count * LP_HW_TILE_DESC_BYTES);
    /* Test-only ring-copy faults: mutate only the mock ring slab copy, never the
     * validated package/binder template copy, to inject native cfg_err/IRQ-fence. */
    if (a->corrupt_opcode >= 0) {
        uint32_t idx = (uint32_t)a->corrupt_opcode;
        uint32_t w15;
        if (idx >= desc_count) {
            printf("error=corrupt_opcode_oob\n");
            ops->close(bctx);
            free(input_data);
            free(templates_copy);
            free(pkg_bytes);
            return 1;
        }
        w15 = probe_rd32(ring_host + (size_t)idx * LP_HW_TILE_DESC_BYTES +
                         LP_HW_TILE_DESC_W15_OFFSET);
        w15 = (w15 & ~(LP_HW_TILE_DESC_OPCODE_MASK << LP_HW_TILE_DESC_OPCODE_SHIFT)) |
              (0xFu << LP_HW_TILE_DESC_OPCODE_SHIFT);
        probe_wr32(ring_host + (size_t)idx * LP_HW_TILE_DESC_BYTES +
                   LP_HW_TILE_DESC_W15_OFFSET, w15);
    }
    if (a->fence_last && desc_count > 0u) {
        size_t last_off = (size_t)(desc_count - 1u) * LP_HW_TILE_DESC_BYTES +
                          LP_HW_TILE_DESC_W15_OFFSET;
        uint32_t w15 = probe_rd32(ring_host + last_off);
        w15 |= LITENPU_W15_IRQ_FENCE;
        probe_wr32(ring_host + last_off, w15);
    }
    printf("ring_base=0x%llx\n", (unsigned long long)ring_dev);
    printf("ring_order=%u\n", (unsigned)ring_order);
    printf("desc_count=%u\n", (unsigned)desc_count);
    printf("fault_inject=0x%x\n", (unsigned)a->fault_mask);
    printf("fault_after=%u\n", (unsigned)a->fault_after);
    printf("corrupt_opcode=%d\n", (int)a->corrupt_opcode);
    printf("fence_last=%d\n", a->fence_last ? 1 : 0);

    if (a->fault_mask != 0u) {
        int frc = litenpu_mock_bctx_inject_error(
            bctx, 0u, a->fault_mask, a->fault_after);
        if (frc != LITENPU_OK) {
            failures += 1;
        }
    }

    /* Reset CommandRing, program BASE_REG (host or poisoned state), then submit via WPTR. */
    ops->reg_write32(bctx, 0u, LITENPU_REG_CMDQ_CTRL, 1u);
    if (binding_mode_op_set_base) {
        uint32_t sp;
        for (sp = 0u; sp < 8u; ++sp) {
            ops->reg_write32(bctx, 0u,
                             LITENPU_REG_BASE_REG0_LO + sp * 8u,
                             (uint32_t)(k_slot_poison_base & 0xFFFFFFFFULL));
            ops->reg_write32(bctx, 0u,
                             LITENPU_REG_BASE_REG0_HI + sp * 8u,
                             (uint32_t)(k_slot_poison_base >> 32));
        }
        base_reg_prog = "poisoned_op_set_base";
    } else {
        uint64_t desired[8];
        uint32_t sp;
        uint32_t si;
        for (sp = 0u; sp < 8u; ++sp) {
            desired[sp] = 0ULL;
        }
        for (si = 0u; si < PROBE_SLOT_COUNT; ++si) {
            if (bindings[si].valid != 0u && bindings[si].space_id < 8u) {
                desired[bindings[si].space_id] = bindings[si].base_addr64;
            }
        }
        for (sp = 0u; sp < 8u; ++sp) {
            ops->reg_write32(bctx, 0u,
                             LITENPU_REG_BASE_REG0_LO + sp * 8u,
                             (uint32_t)(desired[sp] & 0xFFFFFFFFULL));
            ops->reg_write32(bctx, 0u,
                             LITENPU_REG_BASE_REG0_HI + sp * 8u,
                             (uint32_t)(desired[sp] >> 32));
        }
        base_reg_prog = "host_base_reg";
    }
    printf("base_reg_prog=%s\n", base_reg_prog);

    ops->reg_write32(bctx, 0u, LITENPU_REG_CMDQ_RING_BASE_LO,
                     (uint32_t)(ring_dev & 0xFFFFFFFFULL));
    ops->reg_write32(bctx, 0u, LITENPU_REG_CMDQ_RING_BASE_HI,
                     (uint32_t)(ring_dev >> 32));
    ops->reg_write32(bctx, 0u, LITENPU_REG_CMDQ_RING_ORDER, ring_order);
    ops->reg_write32(bctx, 0u, LITENPU_REG_CMDQ_WPTR, desc_count);

    status = ops->reg_read32(bctx, 0u, LITENPU_REG_STATUS);
    cmdq_status = ops->reg_read32(bctx, 0u, LITENPU_REG_CMDQ_STATUS);
    rptr = ops->reg_read32(bctx, 0u, LITENPU_REG_CMDQ_RPTR);
    wptr = ops->reg_read32(bctx, 0u, LITENPU_REG_CMDQ_WPTR);
    completed_seq = ops->reg_read32(bctx, 0u, LITENPU_REG_CMDQ_COMPLETED_SEQ);
    err_idx = ops->reg_read32(bctx, 0u, LITENPU_REG_CMDQ_ERR_IDX);
    irq_status = ops->reg_read32(bctx, 0u, LITENPU_REG_IRQ_STATUS);
    perf_cycles = ops->reg_read32(bctx, 0u, LITENPU_REG_PERF_CYCLES);

    ring_ok = 1;
    if (rptr != desc_count || wptr != desc_count) {
        ring_ok = 0;
    }
    if ((status & LITENPU_STATUS_ERR_MASK) != 0u) {
        ring_ok = 0;
    }
    if ((cmdq_status & (LITENPU_CMDQ_STATUS_ERR |
                        LITENPU_CMDQ_STATUS_CFG_ERR |
                        LITENPU_CMDQ_STATUS_DMA_ERR |
                        LITENPU_CMDQ_STATUS_DMA_TIMEOUT)) != 0u) {
        ring_ok = 0;
    }
    if ((cmdq_status & LITENPU_CMDQ_STATUS_IDLE) == 0u) {
        ring_ok = 0;
    }
    if ((status & LITENPU_STATUS_DONE) == 0u) {
        ring_ok = 0;
    }
    if (err_idx != 0u) {
        ring_ok = 0;
    }

    if (a->expect_completed_seq != 0xFFFFFFFFu) {
        expected_completed_seq = a->expect_completed_seq;
    } else {
        expected_completed_seq = a->fence_last ? 1u : 0u;
    }
    if (completed_seq != expected_completed_seq) {
        failures += 1;
    }
    if (a->expect_ring_ok != 0) {
        if (!ring_ok) {
            failures += 1;
        }
        if (a->fence_last) {
            if ((irq_status & LITENPU_IRQ_FENCE_DONE) == 0u) {
                failures += 1;
            }
        } else if ((irq_status & LITENPU_IRQ_FENCE_DONE) != 0u) {
            failures += 1;
        }
    } else {
        uint32_t exp_mask = a->expect_ring_err_mask & LITENPU_STATUS_ERR_MASK;
        uint32_t exp_cmdq_bits = LITENPU_CMDQ_STATUS_ERR;
        if (exp_mask == 0u) {
            failures += 1;
        }
        if ((status & exp_mask) != exp_mask) {
            failures += 1;
        }
        if (exp_mask & LITENPU_STATUS_DMA_ERR) {
            exp_cmdq_bits |= LITENPU_CMDQ_STATUS_DMA_ERR;
        }
        if (exp_mask & LITENPU_STATUS_CFG_ERR) {
            exp_cmdq_bits |= LITENPU_CMDQ_STATUS_CFG_ERR;
        }
        if (exp_mask & LITENPU_STATUS_DMA_TIMEOUT) {
            exp_cmdq_bits |= LITENPU_CMDQ_STATUS_DMA_TIMEOUT;
        }
        if ((cmdq_status & exp_cmdq_bits) != exp_cmdq_bits) {
            failures += 1;
        }
        if ((cmdq_status & (LITENPU_CMDQ_STATUS_IDLE | LITENPU_CMDQ_STATUS_BUSY)) != 0u) {
            failures += 1;
        }
        if ((irq_status & LITENPU_IRQ_ERR_HALT) == 0u) {
            failures += 1;
        }
        if (rptr >= desc_count) {
            failures += 1;
        }
        if (a->expect_err_idx >= 0 && (int32_t)err_idx != a->expect_err_idx) {
            failures += 1;
        }
        if (ring_ok) {
            failures += 1;
        }
    }

    printf("ring_ok=%d\n", ring_ok);
    printf("cmdq_status=0x%x\n", (unsigned)cmdq_status);
    printf("cmdq_rptr=%u\n", (unsigned)rptr);
    printf("cmdq_wptr=%u\n", (unsigned)wptr);
    printf("cmdq_completed_seq=%u\n", (unsigned)completed_seq);
    printf("expected_completed_seq=%u\n", (unsigned)expected_completed_seq);
    printf("cmdq_err_idx=%u\n", (unsigned)err_idx);
    printf("status=0x%x\n", (unsigned)status);
    printf("irq_status=0x%x\n", (unsigned)irq_status);
    printf("perf_cycles=%u\n", (unsigned)perf_cycles);

    /* Read output tensor span, emit if requested, and compare expected bytes 0-ULP. */
    {
        int sync_rc = ops->mem_sync64(
            bctx, slot_dev[5], slot_host[5], slot_region[5], LITENPU_SYNC_FROM_DEV);
        uint64_t checked_bytes = 0u;
        uint64_t mismatch_count = 0u;
        uint64_t first_mismatch = 0xFFFFFFFFULL;
        int expected_match = -1;
        if (sync_rc != LITENPU_OK) {
            failures += 1;
        }
        actual_out = (uint8_t *)malloc((out_len > 0u) ? (size_t)out_len : 1u);
        if (actual_out == NULL) {
            ops->close(bctx);
            free(input_data);
            free(templates_copy);
            free(pkg_bytes);
            return 2;
        }
        if (out_len > 0u) {
            memcpy(actual_out, slot_host[5] + out_off, (size_t)out_len);
        }
        if (a->emit_path != NULL) {
            if (!probe_write_file(a->emit_path, actual_out, (size_t)out_len)) {
                printf("emit_output_error=1\n");
                failures += 1;
            } else {
                printf("emit_output=1\n");
            }
        } else {
            printf("emit_output=0\n");
        }
        if (a->expected_path != NULL) {
            if (!probe_read_file(a->expected_path, &expected_data, &expected_len)) {
                fprintf(stderr, "failed to read expected output\n");
                ops->close(bctx);
                free(actual_out);
                free(input_data);
                free(templates_copy);
                free(pkg_bytes);
                return 2;
            }
            printf("expected_bytes=%llu\n", (unsigned long long)expected_len);
            checked_bytes = (uint64_t)out_len;
            if (expected_len != (size_t)out_len) {
                mismatch_count = 1u;
                first_mismatch = 0u;
                expected_match = 0;
            } else {
                for (i = 0u; i < out_len; ++i) {
                    if (actual_out[i] != expected_data[i]) {
                        if (first_mismatch == 0xFFFFFFFFULL) {
                            first_mismatch = (uint64_t)i;
                        }
                        mismatch_count += 1u;
                    }
                }
                expected_match = (mismatch_count == 0u) ? 1 : 0;
            }
            if (a->expect_ring_ok != 0 && expected_match != 1) {
                failures += 1;
            }
        }
        printf("checked_bytes=%llu\n", (unsigned long long)checked_bytes);
        printf("expected_match=%d\n", expected_match);
        printf("mismatch_count=%llu\n", (unsigned long long)mismatch_count);
        printf("first_mismatch=%llu\n", (unsigned long long)first_mismatch);
        printf("output_hex=");
        if (out_len <= 128u) {
            for (i = 0u; i < out_len; ++i) {
                printf("%02x", (unsigned)actual_out[i]);
            }
        }
        printf("\n");
    }

    printf("result=%s\n", failures == 0 ? "PASS" : "FAIL");
    ops->close(bctx);
    free(actual_out);
    free(expected_data);
    free(input_data);
    free(templates_copy);
    free(pkg_bytes);
    return (failures == 0) ? 0 : 1;
}

int main(int argc, char **argv)
{
    probe_args_t args;
    if (!probe_parse_args(argc, argv, &args)) {
        return 2;
    }
    return probe_run(&args);
}
