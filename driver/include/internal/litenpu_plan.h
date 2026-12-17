/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 3A canonical tensor/layout/quant and ExecutionPlan contract (wire structs,
 * closed enums, limits, v6 package header/section directory, validator/dispatcher
 * skeletons). Generated numeric constants/offsets live in
 * `litenpu_plan_contract_gen.h` (sole source: `spec/plan_contract.json`).
 *
 * Wire format is little-endian; all structs are fixed-width naturally aligned with
 * zero implicit padding, and are asserted against the generated Python/C layout
 * snapshot below.
 *
 * Runtime discipline (ADR-0011 / A-20..A-24):
 *   - Runtime may ONLY load/validate frozen plan data, patch relocations, and fire
 *     descriptors/submissions.
 *   - Runtime MUST NOT derive tile counts/tails/strides/padding/geometry, MUST NOT
 *     build dynamic dependency graphs/schedules, MUST NOT reorder/merge/re-depth
 *     steps or rewrite stage waits, and MUST NOT insert implicit safety waits or
 *     serialization fallbacks.
 *   - `waits_on` entries may only reference prior step indices. `lp_step_t.flags`
 *     uses the closed `LP_STEP_FLAG_*` bit set (reserved bits must be zero):
 *       * `LP_STEP_FLAG_EXPLICIT_DEPS` set: `waits_on` is authoritative; an empty
 *         list means NO dependencies (the step may overlap later steps subject to
 *         access[] conflict closure).
 *       * flag clear: explicit non-empty `waits_on` entries are used; empty waits
 *         defaults to depending on the previous step (conservative serial).
 *     Compiler-emitted plans (R1/Phase 4) set `LP_STEP_FLAG_EXPLICIT_DEPS` on every
 *     step and emit waits derived from access[] hazards (including empty waits for
 *     true independence). Runtime only validates/executes frozen dependencies.
 *   - `lp_access_t.flags` is the workspace copy index for `tile_loop` stage accesses
 *     (`LP_ACCESS_FLAG_COPY_INDEX_SHIFT/MASK`; reserved bits must be zero). Normal
 *     (non-stage) step accesses must use `flags == 0`. Stage copy indices must be
 *     `< buffer.copies`.
 *   - `tile_loop.pipe_depth > 0` is well-formed schema but unsupported on frozen HW
 *     ABI v3 (no cross-tile double buffering): validator rejects it deterministically
 *     with `LITENPU_ERR_UNSUPPORTED_OP` after schema validation (schema violations stay
 *     `LITENPU_ERR_BAD_PLAN`). `pipe_depth == 0` serial loops remain valid.
 *   - `TEMPLATES` entries are real 64-byte `litenpu_hw_tile_desc_t` descriptors.
 *     `lp_plan_header_t.template_count` is the total number of 64-byte templates in the
 *     TEMPLATES section (`templates_size / 64`), not a step count. Template-bearing
 *     step ranges must be 64-byte aligned/multiples, and active `tile_loop` steps
 *     require `template_size == tile_count * 64`.
 */

#ifndef LITENPU_DRV_PLAN_H
#define LITENPU_DRV_PLAN_H

#include "litenpu_types.h"
#include "litenpu_capability_gen.h"
#include "litenpu_plan_contract_gen.h"

#ifdef __cplusplus
extern "C" {
#endif

/* C99 / C11 Freestanding Compile-Time Size & Layout Assertion Macro ---------------------------- */

#ifndef LITENPU_STATIC_ASSERT
#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#define LITENPU_STATIC_ASSERT(cond, ident) _Static_assert((cond), #ident)
#else
#define LITENPU_STATIC_ASSERT(cond, ident) typedef char litenpu_static_assert_##ident[(cond) ? 1 : -1]
#endif
#endif

/* Closed Contract Enums ------------------------------------------------------------------------- */

/* Closed canonical tensor layout kinds (`lp_layout_kind_t`; adding one is an ADR revision). */
#ifndef LP_LAYOUT_KIND_T_DEFINED
#define LP_LAYOUT_KIND_T_DEFINED
typedef enum {
    LP_LAYOUT_RAW           = LP_LAYOUT_KIND_RAW,
    LP_LAYOUT_PADDED_ROW    = LP_LAYOUT_KIND_PADDED_ROW,
    LP_LAYOUT_TILED_BLOCKED = LP_LAYOUT_KIND_TILED_BLOCKED,
    LP_LAYOUT_ONCHIP        = LP_LAYOUT_KIND_ONCHIP
} lp_layout_kind_t;
#endif

/* Closed ExecutionPlan step kinds (`lp_step_kind_t`; Phase 3A freeze). */
#ifndef LP_STEP_KIND_T_DEFINED
#define LP_STEP_KIND_T_DEFINED
typedef enum {
    LP_STEP_COMPUTE_HW    = LP_STEP_KIND_COMPUTE_HW,
    LP_STEP_COMPUTE_CPU   = LP_STEP_KIND_COMPUTE_CPU,
    LP_STEP_COPY_STRIDED  = LP_STEP_KIND_COPY_STRIDED,
    LP_STEP_PAD_TAIL      = LP_STEP_KIND_PAD_TAIL,
    LP_STEP_TRANSPOSE     = LP_STEP_KIND_TRANSPOSE,
    LP_STEP_COMPACT_ROWS  = LP_STEP_KIND_COMPACT_ROWS,
    LP_STEP_QUANTIZE      = LP_STEP_KIND_QUANTIZE,
    LP_STEP_DEQUANTIZE    = LP_STEP_KIND_DEQUANTIZE,
    LP_STEP_SYNC_RANGE    = LP_STEP_KIND_SYNC_RANGE
} lp_step_kind_t;
#endif

/* Closed step engine resource classes (`lp_engine_id_t`; exclusivity only, not overlap permission). */
#ifndef LP_ENGINE_ID_T_DEFINED
#define LP_ENGINE_ID_T_DEFINED
typedef enum {
    LP_ENGINE_TILE        = LP_ENGINE_ID_TILE,
    LP_ENGINE_DMA2D       = LP_ENGINE_ID_DMA2D,
    LP_ENGINE_NORM_REDUCE = LP_ENGINE_ID_NORM_REDUCE,
    LP_ENGINE_POINTWISE   = LP_ENGINE_ID_POINTWISE,
    LP_ENGINE_TRANSPOSE   = LP_ENGINE_ID_TRANSPOSE,
    LP_ENGINE_CPU         = LP_ENGINE_ID_CPU,
    LP_ENGINE_SYNC        = LP_ENGINE_ID_SYNC
} lp_engine_id_t;
#endif

#ifndef LP_ACCESS_MODE_T_DEFINED
#define LP_ACCESS_MODE_T_DEFINED
typedef enum {
    LP_ACCESS_READ  = LP_ACCESS_MODE_READ,
    LP_ACCESS_WRITE = LP_ACCESS_MODE_WRITE,
    LP_ACCESS_RW    = LP_ACCESS_MODE_RW
} lp_access_mode_t;
#endif

#ifndef LP_QUANT_MODE_T_DEFINED
#define LP_QUANT_MODE_T_DEFINED
typedef enum {
    LP_QUANT_NONE              = LP_QUANT_MODE_NONE,
    LP_QUANT_PER_TENSOR_AFFINE = LP_QUANT_MODE_PER_TENSOR_AFFINE,
    LP_QUANT_PER_TENSOR_SYM    = LP_QUANT_MODE_PER_TENSOR_SYM,
    LP_QUANT_PER_CHANNEL_SYM   = LP_QUANT_MODE_PER_CHANNEL_SYM,
    LP_QUANT_GROUP_SYM         = LP_QUANT_MODE_GROUP_SYM
} lp_quant_mode_t;
#endif

#ifndef LP_RELOC_KIND_T_DEFINED
#define LP_RELOC_KIND_T_DEFINED
typedef enum {
    LP_RELOC_ABS_BASE         = LP_RELOC_KIND_ABS_BASE,
    LP_RELOC_BASE_PLUS_OFFSET = LP_RELOC_KIND_BASE_PLUS_OFFSET
} lp_reloc_kind_t;
#endif

#ifndef LP_PAYLOAD_KIND_T_DEFINED
#define LP_PAYLOAD_KIND_T_DEFINED
typedef enum {
    LP_PAYLOAD_NONE = LP_PAYLOAD_KIND_NONE,
    LP_PAYLOAD_GEMM = LP_PAYLOAD_KIND_GEMM
} lp_payload_kind_t;
#endif

#ifndef LP_BUFFER_OWNER_T_DEFINED
#define LP_BUFFER_OWNER_T_DEFINED
typedef enum {
    LP_BUF_OWNER_UNSPECIFIED = LP_BUFFER_OWNER_UNSPECIFIED,
    LP_BUF_OWNER_WEIGHTS     = LP_BUFFER_OWNER_WEIGHTS,
    LP_BUF_OWNER_ARENA       = LP_BUFFER_OWNER_ARENA,
    LP_BUF_OWNER_INPUT       = LP_BUFFER_OWNER_INPUT,
    LP_BUF_OWNER_OUTPUT      = LP_BUFFER_OWNER_OUTPUT,
    LP_BUF_OWNER_CONSTANT    = LP_BUFFER_OWNER_CONSTANT,
    LP_BUF_OWNER_SCRATCH     = LP_BUFFER_OWNER_SCRATCH
} lp_buffer_owner_t;
#endif

/* Wire / In-Memory Structs ---------------------------------------------------------------------- */

/* 40-byte hardware geometry fingerprint whose `hash` is FNV-1a 64 over the 7 LE u32 fields. */
typedef struct {
    uint32_t tile_m;              /*  0 */
    uint32_t tile_n;              /*  4 */
    uint32_t tile_k;              /*  8 */
    uint32_t simd_k;              /* 12 */
    uint32_t lanes_n;             /* 16 */
    uint32_t dma_bus_width;       /* 20 */
    uint32_t onchip_arena_bytes;  /* 24 */
    uint32_t reserved;            /* 28 */
    uint64_t hash;                /* 32 */
} lp_hw_geometry_t;

/* 32-byte canonical tensor quantization descriptor (scale/zero-point/group refs into CONSTANTS). */
typedef struct {
    uint8_t  mode;             /*  0: lp_quant_mode_t */
    uint8_t  flags;            /*  1 */
    uint16_t reserved0;        /*  2 */
    int32_t  zero_point;       /*  4 */
    uint32_t scale_ref;        /*  8: offset in CONSTANTS */
    uint32_t scale_count;      /* 12 */
    uint32_t channel_offset;   /* 16 */
    uint32_t group_size;       /* 20 */
    uint32_t group_scale_ref;  /* 24: offset in CONSTANTS */
    uint32_t zp_ref;           /* 28: offset in CONSTANTS */
} lp_quant_desc_t;

/* 16-byte explicit memory span for aliasing/access analysis. */
typedef struct {
    uint16_t buffer_slot;      /*  0: shared BUFFERS/BO slot space */
    uint16_t flags;            /*  2 */
    uint32_t byte_offset;      /*  4 */
    uint32_t byte_len;         /*  8 */
    uint32_t reserved;         /* 12 */
} lp_memory_span_t;

/* 208-byte canonical tensor descriptor (replaces scattered runtime layout-flag interpretation). */
typedef struct {
    uint64_t         addr;              /*   0: bound address (relocated) / address offset */
    uint32_t         offset_bytes;      /*   8 */
    uint32_t         row_stride_bytes;  /*  12 */
    uint32_t         valid_m;           /*  16: valid M extent / tail */
    uint32_t         valid_n;           /*  20: valid N extent / tail */
    uint32_t         valid_k;           /*  24: valid K extent / tail */
    uint8_t          dtype;             /*  28: litenpu_dtype_t */
    uint8_t          layout_kind;       /*  29: lp_layout_kind_t */
    uint8_t          ndim;              /*  30: 0..LP_MAX_DIMS */
    uint8_t          span_count;        /*  31: 0..LP_MAX_SPANS */
    lp_quant_desc_t  quant;             /*  32 */
    uint32_t         flags;             /*  64 */
    uint16_t         source_op_index;   /*  68: original op index (65535 = none) */
    uint16_t         name_ref;          /*  70: NAMES index (65535 = none) */
    uint32_t         dims[LP_MAX_DIMS];         /*  72 */
    uint32_t         elem_strides[LP_MAX_DIMS]; /*  96 */
    uint32_t         byte_strides[LP_MAX_DIMS]; /* 120 */
    lp_memory_span_t spans[LP_MAX_SPANS];       /* 144 */
} lp_tensor_desc_t;

/* 16-byte step/stage memory access interval (buffer_slot shares reloc bo_slot numbering). */
typedef struct {
    uint16_t buffer_slot;      /*  0 */
    uint8_t  mode;             /*  2: lp_access_mode_t */
    uint8_t  flags;            /*  3: LP_ACCESS_FLAG_* (stage copy index; 0 for step accesses) */
    uint32_t byte_offset;      /*  4 */
    uint32_t byte_len;         /*  8 */
    uint32_t reserved;         /* 12 */
} lp_access_t;

/* 12-byte declarative tile loop header embedded in `lp_step_t` (stages live in STEPS pool). */
typedef struct {
    uint32_t tile_count;       /*  0 */
    uint8_t  pipe_depth;       /*  4: 0 = executable serial ABI v3; >0 -> UNSUPPORTED_OP on ABI v3 */
    uint8_t  reserved0;        /*  5 */
    uint16_t stage_offset;     /*  6: index into stage pool */
    uint16_t stage_count;      /*  8 */
    uint16_t reserved1;        /* 10 */
} lp_tile_loop_t;

/* 16-byte declarative tile stage (lag = tile i - lag; access[] ranges in STEPS access pool). */
typedef struct {
    uint8_t  engine_id;        /*  0: lp_engine_id_t */
    uint8_t  lag;              /*  1: 0 = current tile, 1 = previous tile */
    uint16_t reserved0;        /*  2 */
    uint32_t access_offset;    /*  4: index into access pool */
    uint32_t access_count;     /*  8 */
    uint32_t reserved1;        /* 12 */
} lp_tile_stage_t;

/* 56-byte ExecutionPlan step (ordered submission list; waits only reference prior steps). */
typedef struct {
    uint8_t        kind;             /*  0: lp_step_kind_t (closed) */
    uint8_t        engine_id;        /*  1: lp_engine_id_t (closed) */
    uint8_t        flags;            /*  2: LP_STEP_FLAG_* (reserved bits must be 0) */
    uint8_t        payload_kind;     /*  3: lp_payload_kind_t */
    uint16_t       source_op_index;  /*  4 */
    uint16_t       name_ref;         /*  6 */
    uint32_t       waits_offset;     /*  8: index into waits pool (u32 step indices) */
    uint32_t       waits_count;      /* 12 */
    uint32_t       access_offset;    /* 16: index into access pool */
    uint32_t       access_count;     /* 20 */
    uint32_t       payload_offset;   /* 24: offset in CONSTANTS section */
    uint32_t       payload_size;     /* 28 */
    uint32_t       template_offset;  /* 32: offset in TEMPLATES section */
    uint32_t       template_size;    /* 36 */
    lp_tile_loop_t tile_loop;        /* 40 */
    uint32_t       reserved;         /* 52 */
} lp_step_t;

/* 24-byte buffer/BO slot descriptor (`copies` = tile workspace copy count, >= 1). */
typedef struct {
    uint16_t slot;             /*  0: canonical sequential slot == index */
    uint16_t flags;            /*  2 */
    uint8_t  owner_class;      /*  4: lp_buffer_owner_t */
    uint8_t  copies;           /*  5: tile workspace copies (>= 1) */
    uint16_t reserved0;        /*  6 */
    uint64_t size;             /*  8 */
    uint32_t alignment;        /* 16 */
    uint32_t reserved1;        /* 20 */
} lp_buffer_slot_t;

/* 128-byte ExecutionPlan header (payload of the single EXEC_PLAN section). */
typedef struct {
    uint32_t schema_version;      /*   0: LP_PLAN_SCHEMA_VERSION */
    uint32_t flags;               /*   4 */
    uint32_t tensor_count;        /*   8 */
    uint32_t step_count;          /*  12 */
    uint32_t buffer_count;        /*  16 */
    uint32_t template_count;      /*  20: total 64B templates in TEMPLATES (templates_size / 64) */
    uint32_t reloc_count;         /*  24 */
    uint32_t name_count;          /*  28 */
    uint32_t waits_count;         /*  32 */
    uint32_t access_count;        /*  36 */
    uint32_t stage_count;         /*  40 */
    uint32_t num_io;              /*  44 */
    uint16_t tensor_section_id;   /*  48 */
    uint16_t step_section_id;     /*  50 */
    uint16_t buffer_section_id;   /*  52 */
    uint16_t template_section_id; /*  54 */
    uint16_t reloc_section_id;    /*  56 */
    uint16_t name_section_id;     /*  58 */
    uint16_t constant_section_id; /*  60 */
    uint16_t exec_plan_section_id;/*  62 */
    uint32_t num_inputs;          /*  64 */
    uint32_t num_outputs;         /*  68 */
    uint64_t total_arena_bytes;   /*  72 */
    uint64_t total_onchip_bytes;  /*  80 */
    uint64_t constant_bytes;      /*  88 */
    uint64_t workspace_bytes;     /*  96 */
    uint32_t max_pipe_depth;      /* 104 */
    uint32_t tile_count_total;    /* 108 */
    uint32_t diagnostics_flags;   /* 112 */
    uint32_t source_op_count;     /* 116 */
    uint64_t reserved;            /* 120 */
} lp_plan_header_t;

/* 32-byte v6 section directory entry (TLV; reserved PLAN_DIRECTORY id range rejected in v6). */
typedef struct {
    uint16_t section_id;       /*  0: LP_SECTION_ID_* */
    uint16_t flags;            /*  2 */
    uint32_t offset;           /*  4: package-relative byte offset */
    uint32_t size;             /*  8: payload bytes */
    uint32_t alignment;        /* 12: power of two, offset % alignment == 0 */
    uint32_t crc32;            /* 16: IEEE CRC32 over payload */
    uint32_t reserved;         /* 20 */
    uint64_t hash;             /* 24: FNV-1a 64 over payload */
} lp_section_entry_t;

/* 128-byte v6 package header (`magic == LP_PKG_V6_MAGIC`, `abi_version == 6`). */
typedef struct {
    uint32_t         magic;                /*   0 */
    uint32_t         abi_version;          /*   4: LP_PKG_V6_ABI_VERSION */
    uint32_t         header_size;          /*   8: LP_PKG_V6_HEADER_BYTES */
    uint32_t         total_size;           /*  12 */
    uint32_t         section_count;        /*  16 */
    uint32_t         flags;                /*  20 */
    uint32_t         required_features;    /*  24 */
    uint32_t         payload_crc32;        /*  28: CRC32 over [header_size, total_size) */
    lp_hw_geometry_t hw_geometry;          /*  32 */
    uint32_t         directory_offset;     /*  72: LP_PKG_V6_DIRECTORY_OFFSET */
    uint32_t         directory_entry_size; /*  76: LP_SECTION_ENTRY_BYTES */
    uint32_t         reserved[12];         /*  80..127, must be zero */
} lp_pkg_v6_header_t;

/* 32-byte generic COMPUTE_HW step payload stored in CONSTANTS (payload_kind = GEMM). */
typedef struct {
    uint16_t op_kind;          /*  0 */
    uint16_t flags;            /*  2 */
    uint16_t input_tensor;     /*  4: TENSORS index or LP_GEMM_TENSOR_REF_NONE */
    uint16_t input2_tensor;    /*  6 */
    uint16_t weight_tensor;    /*  8 */
    uint16_t output_tensor;    /* 10 */
    uint16_t epilogue_tensor;  /* 12 */
    uint16_t lut_tensor;       /* 14 */
    uint32_t params_offset;    /* 16: offset in CONSTANTS */
    uint32_t params_size;      /* 20 */
    uint32_t reserved0;        /* 24 */
    uint32_t reserved1;        /* 28 */
} lp_compute_payload_t;

/* Wire Layout Static Asserts (must match `compiler/plan_schema.py` pack/unpack) ----------------- */

LITENPU_STATIC_ASSERT(sizeof(lp_hw_geometry_t) == LP_HW_GEOMETRY_BYTES, lp_hw_geometry_bytes);
LITENPU_STATIC_ASSERT(offsetof(lp_hw_geometry_t, hash) == LP_HW_GEOMETRY_OFFSET_HASH, lp_hw_geometry_off_hash);

LITENPU_STATIC_ASSERT(sizeof(lp_quant_desc_t) == LP_QUANT_DESC_BYTES, lp_quant_desc_bytes);
LITENPU_STATIC_ASSERT(offsetof(lp_quant_desc_t, zero_point) == LP_QUANT_DESC_OFFSET_ZERO_POINT, lp_quant_desc_off_zp);
LITENPU_STATIC_ASSERT(offsetof(lp_quant_desc_t, scale_ref) == LP_QUANT_DESC_OFFSET_SCALE_REF, lp_quant_desc_off_scale_ref);

LITENPU_STATIC_ASSERT(sizeof(lp_memory_span_t) == LP_MEMORY_SPAN_BYTES, lp_memory_span_bytes);
LITENPU_STATIC_ASSERT(offsetof(lp_memory_span_t, byte_offset) == LP_MEMORY_SPAN_OFFSET_BYTE_OFFSET, lp_memory_span_off_offset);

LITENPU_STATIC_ASSERT(sizeof(lp_tensor_desc_t) == LP_TENSOR_DESC_BYTES, lp_tensor_desc_bytes);
LITENPU_STATIC_ASSERT(offsetof(lp_tensor_desc_t, offset_bytes) == LP_TENSOR_DESC_OFFSET_OFFSET_BYTES, lp_tensor_desc_off_offset);
LITENPU_STATIC_ASSERT(offsetof(lp_tensor_desc_t, quant) == LP_TENSOR_DESC_OFFSET_QUANT, lp_tensor_desc_off_quant);
LITENPU_STATIC_ASSERT(offsetof(lp_tensor_desc_t, dims) == LP_TENSOR_DESC_OFFSET_DIMS, lp_tensor_desc_off_dims);
LITENPU_STATIC_ASSERT(offsetof(lp_tensor_desc_t, spans) == LP_TENSOR_DESC_OFFSET_SPANS, lp_tensor_desc_off_spans);

LITENPU_STATIC_ASSERT(sizeof(lp_access_t) == LP_ACCESS_BYTES, lp_access_bytes);
LITENPU_STATIC_ASSERT(offsetof(lp_access_t, byte_offset) == LP_ACCESS_OFFSET_BYTE_OFFSET, lp_access_off_offset);

LITENPU_STATIC_ASSERT(sizeof(lp_tile_loop_t) == LP_TILE_LOOP_BYTES, lp_tile_loop_bytes);
LITENPU_STATIC_ASSERT(offsetof(lp_tile_loop_t, stage_offset) == LP_TILE_LOOP_OFFSET_STAGE_OFFSET, lp_tile_loop_off_stage_offset);

LITENPU_STATIC_ASSERT(sizeof(lp_tile_stage_t) == LP_TILE_STAGE_BYTES, lp_tile_stage_bytes);
LITENPU_STATIC_ASSERT(offsetof(lp_tile_stage_t, access_offset) == LP_TILE_STAGE_OFFSET_ACCESS_OFFSET, lp_tile_stage_off_access_offset);

LITENPU_STATIC_ASSERT(sizeof(lp_step_t) == LP_STEP_BYTES, lp_step_bytes);
LITENPU_STATIC_ASSERT(offsetof(lp_step_t, waits_offset) == LP_STEP_OFFSET_WAITS_OFFSET, lp_step_off_waits);
LITENPU_STATIC_ASSERT(offsetof(lp_step_t, tile_loop) == LP_STEP_OFFSET_TILE_LOOP, lp_step_off_tile_loop);
LITENPU_STATIC_ASSERT(offsetof(lp_step_t, reserved) == LP_STEP_OFFSET_RESERVED, lp_step_off_reserved);

LITENPU_STATIC_ASSERT(sizeof(lp_buffer_slot_t) == LP_BUFFER_SLOT_BYTES, lp_buffer_slot_bytes);
LITENPU_STATIC_ASSERT(offsetof(lp_buffer_slot_t, size) == LP_BUFFER_SLOT_OFFSET_SIZE, lp_buffer_slot_off_size);

LITENPU_STATIC_ASSERT(sizeof(lp_plan_header_t) == LP_PLAN_HEADER_BYTES, lp_plan_header_bytes);
LITENPU_STATIC_ASSERT(offsetof(lp_plan_header_t, waits_count) == LP_PLAN_HEADER_OFFSET_WAITS_COUNT, lp_plan_header_off_waits);
LITENPU_STATIC_ASSERT(offsetof(lp_plan_header_t, total_arena_bytes) == LP_PLAN_HEADER_OFFSET_TOTAL_ARENA_BYTES, lp_plan_header_off_arena);
LITENPU_STATIC_ASSERT(offsetof(lp_plan_header_t, reserved) == LP_PLAN_HEADER_OFFSET_RESERVED, lp_plan_header_off_reserved);

LITENPU_STATIC_ASSERT(sizeof(lp_section_entry_t) == LP_SECTION_ENTRY_BYTES, lp_section_entry_bytes);
LITENPU_STATIC_ASSERT(offsetof(lp_section_entry_t, crc32) == LP_SECTION_ENTRY_OFFSET_CRC32, lp_section_entry_off_crc);
LITENPU_STATIC_ASSERT(offsetof(lp_section_entry_t, hash) == LP_SECTION_ENTRY_OFFSET_HASH, lp_section_entry_off_hash);

LITENPU_STATIC_ASSERT(sizeof(lp_pkg_v6_header_t) == LP_PKG_V6_HEADER_BYTES, lp_pkg_v6_header_bytes);
LITENPU_STATIC_ASSERT(offsetof(lp_pkg_v6_header_t, hw_geometry) == LP_PKG_V6_HEADER_OFFSET_HW_GEOMETRY, lp_pkg_v6_header_off_geo);
LITENPU_STATIC_ASSERT(offsetof(lp_pkg_v6_header_t, directory_offset) == LP_PKG_V6_HEADER_OFFSET_DIRECTORY_OFFSET, lp_pkg_v6_header_off_dir);
LITENPU_STATIC_ASSERT(offsetof(lp_pkg_v6_header_t, reserved) == LP_PKG_V6_HEADER_OFFSET_RESERVED, lp_pkg_v6_header_off_reserved);

LITENPU_STATIC_ASSERT(sizeof(lp_compute_payload_t) == LP_COMPUTE_PAYLOAD_BYTES, lp_compute_payload_bytes);
LITENPU_STATIC_ASSERT(offsetof(lp_compute_payload_t, params_offset) == LP_COMPUTE_PAYLOAD_OFFSET_PARAMS_OFFSET, lp_compute_payload_off_params);

/* Pure Hardware Geometry Fingerprint Helper ---------------------------------------------------- */

/* FNV-1a 64 over canonical little-endian u32 fields (matches spec algorithm_id 1). */
static inline uint64_t lp_hw_geometry_compute_hash(const lp_hw_geometry_t *geom)
{
    const uint32_t words[7] = {
        geom->tile_m,
        geom->tile_n,
        geom->tile_k,
        geom->simd_k,
        geom->lanes_n,
        geom->dma_bus_width,
        geom->onchip_arena_bytes
    };
    uint64_t h = LP_HW_GEOMETRY_HASH_FNV1A64_OFFSET_BASIS;
    uint32_t i;
    for (i = 0u; i < 7u; ++i) {
        uint32_t w = words[i];
        uint32_t b;
        for (b = 0u; b < 4u; ++b) {
            h ^= (uint64_t)((w >> (b * 8u)) & 0xFFu);
            h *= LP_HW_GEOMETRY_HASH_FNV1A64_PRIME;
        }
    }
    return h;
}

/* Validator / Static Partial-Order Dispatch Skeleton APIs (Phase 3A prototypes only) ----------- */

/*
 * Explicit internal validation context for production runtime package loading.
 *
 * `hw_geometry` carries device-derived tile_m/tile_n/tile_k/simd_k/lanes_n and
 * `dma_bus_width` (evaluator `dma_bytes = dma_bus_width / 8`), and is matched
 * field-by-field against the package header geometry unless the low-level
 * compatibility flag `LP_PLAN_VALIDATION_FLAG_IGNORE_GEOMETRY_MATCH` is set.
 * `available_features` is the effective device feature mask (typically
 * `core_caps.feature_mask & device_info.feature_mask`), `dtype_mask` is the
 * device DTYPE_MASK, and `onchip_bytes` is the real per-core on-chip capacity.
 *
 * When `LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG` is set, every 64-byte
 * template descriptor (TILE and pseudo-descriptor ops) is evaluated with the
 * generated contract evaluator `lp_hwd_eval_desc_ex(..., LP_HWD_EVAL_FLAG_CHECK_CONFIG)`.
 * Deterministic error mapping from the generated evaluator:
 *   - `LP_HWD_RULE_ERR_EACCES` (on-chip capacity/overflow) -> `LITENPU_ERR_ARENA_TOO_SMALL`;
 *   - missing descriptor-required feature bit -> `LITENPU_ERR_HW_CAPS_MISMATCH`;
 *   - any other descriptor/config/span/dtype/raw-space failure (EINVAL) ->
 *     `LITENPU_ERR_BAD_PACKAGE`.
 */
#define LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG       (1u << 0)
/* Low-level legacy compatibility only (keeps null expected-geometry behavior). */
#define LP_PLAN_VALIDATION_FLAG_IGNORE_GEOMETRY_MATCH   (1u << 1)
#define LP_PLAN_VALIDATION_FLAGS_KNOWN                  \
    (LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG |        \
     LP_PLAN_VALIDATION_FLAG_IGNORE_GEOMETRY_MATCH)

typedef struct {
    lp_hw_geometry_t hw_geometry;
    uint32_t         available_features;
    uint32_t         dtype_mask;
    uint64_t         onchip_bytes;
    uint32_t         flags;
    uint32_t         reserved0;
} lp_plan_validation_context_t;

/*
 * Validate a complete v6 package with an explicit device validation context
 * (header, directory/TLV bounds/alignment/overlaps, section CRC/hash,
 * single-plan cardinality, plan payload counts/bounds, closed enums, waits,
 * access-conflict closure, tile_loop schema/copy/stage conflicts,
 * template_count total 64B-template semantics and per-step template consistency,
 * real HWTileDesc relocation template rules, geometry hash/fields, features,
 * and optional full-config generated descriptor validation per the context
 * flags above).
 * Returns deterministic `LITENPU_OK` or negative `LITENPU_ERR_*`. A schema-valid
 * package containing active `tile_loop.pipe_depth > 0` is rejected with
 * `LITENPU_ERR_UNSUPPORTED_OP` on frozen HW ABI v3 (schema errors remain
 * `LITENPU_ERR_BAD_PLAN`).
 */
int lp_plan_validate_v6_package_ctx(
    const void                        *pkg_data,
    uint32_t                           pkg_bytes,
    const lp_plan_validation_context_t *ctx);

/*
 * Low-level structural-only compatibility entry point (INTERNAL / NON-PRODUCTION).
 *
 * Keeps the frozen Phase 3A schema/relocation/template-opcode/geometry/features
 * validation and intentionally does NOT run the generated full-config
 * HWTileDesc rule evaluator over template descriptors (low-level fixtures rely
 * on this structural behavior). Production runtime model loading MUST use
 * `lp_plan_validate_v6_package_ctx()` (and `lp_pkg_load_and_validate_ctx()`)
 * with `LP_PLAN_VALIDATION_FLAG_CHECK_DESC_CONFIG` and real device caps.
 * Returns deterministic `LITENPU_OK` or negative `LITENPU_ERR_*`.
 */
int lp_plan_validate_v6_package(
    const void             *pkg_data,
    uint32_t                pkg_bytes,
    const lp_hw_geometry_t *expected_hw_geometry,
    uint32_t                available_features);

/* Validate exactly one EXEC_PLAN section (`count != 1` -> LITENPU_ERR_PLAN_COUNT). */
int lp_plan_validate_cardinality(uint32_t exec_plan_section_count);

/*
 * Validate waits_on entries: prior indices only, in range, acyclic, and step
 * flags reserved bits zero. If `flags & LP_STEP_FLAG_EXPLICIT_DEPS` is set, waits
 * are authoritative (empty => no dependencies); otherwise empty waits defaults to
 * dependency on the previous step (conservative serial).
 */
int lp_plan_validate_waits(
    const lp_step_t *steps,
    uint32_t         step_count,
    const uint32_t  *waits_pool,
    uint32_t         waits_count);

/*
 * Validate RAW/WAR/WAW access interval conflict closure (including RW overlaps and
 * flag-aware transitive waits dependency closure; explicit-flag empty waits grants
 * independence subject to this conflict check). Reports conflicting buffer_slot +
 * interval.
 */
int lp_plan_validate_access_conflicts(
    const lp_step_t        *steps,
    uint32_t                step_count,
    const uint32_t         *waits_pool,
    uint32_t                waits_count,
    const lp_access_t      *access_pool,
    uint32_t                access_count,
    const lp_buffer_slot_t *buffers,
    uint32_t                buffer_count);

/*
 * Validate declarative tile_loop schema first: COMPUTE_HW only, bounded
 * pipe_depth/stages, sorted lags (<= pipe_depth), stage reserved/access flags
 * (copy index < buffer.copies for stage accesses), stage access bounds, workspace
 * buffer `copies` compatibility (`copies >= pipe_depth` for written buffers when
 * pipe_depth > 0), duplicate-engine overlapping-lag resource conflicts, and
 * overlapping same-buffer/same-copy-index stage access hazards with overlapping lag
 * schedule windows. Schema/copy/conflict violations return `LITENPU_ERR_BAD_PLAN`.
 * After schema validation succeeds, an active `pipe_depth > 0` loop is rejected with
 * `LITENPU_ERR_UNSUPPORTED_OP` on frozen HW ABI v3 (no cross-tile pipelining).
 */
int lp_plan_validate_tile_loop(
    const lp_step_t        *step,
    const lp_tile_stage_t  *stage_pool,
    uint32_t                stage_count,
    const lp_access_t      *access_pool,
    uint32_t                access_count,
    const lp_buffer_slot_t *buffers,
    uint32_t                buffer_count);

/* Validate geometry hash and field-by-field match against expected device geometry. */
int lp_hw_geometry_validate(
    const lp_hw_geometry_t *actual,
    const lp_hw_geometry_t *expected);

/*
 * Pure static partial-order query skeleton: returns a deterministic dispatch order
 * derived from frozen flag-aware `waits_on` / engine exclusivity. Never schedules
 * dynamically, never derives deps, never reorders stages.
 */
int lp_plan_build_dispatch_order(
    const lp_step_t *steps,
    uint32_t         step_count,
    const uint32_t  *waits_pool,
    uint32_t         waits_count,
    uint32_t        *order_out,
    uint32_t         order_capacity,
    uint32_t        *order_count_out);

/*
 * Pure effective-dependency query for one step: with `LP_STEP_FLAG_EXPLICIT_DEPS`
 * set use `waits_on` as authoritative (empty => none); otherwise non-empty waits
 * are used and empty waits falls back to the previous step.
 */
int lp_plan_step_effective_deps(
    const lp_step_t *steps,
    uint32_t         step_count,
    const uint32_t  *waits_pool,
    uint32_t         waits_count,
    uint32_t         step_index,
    uint32_t        *deps_out,
    uint32_t         deps_capacity,
    uint32_t        *deps_count_out);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_DRV_PLAN_H */
