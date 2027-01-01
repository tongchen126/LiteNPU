/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Public user-space runtime C11 header for `liblitenpu.so` (NPU kernel driver).
 * Exposes opaque device/BO/model/session/delegate handles and high-level inference
 * APIs only (zero hardware register, descriptor, scheduling, or physical address exposure).
 */

#ifndef LITENPU_H
#define LITENPU_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "litenpu_hw_info.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Symbol Visibility & ABI Constants ------------------------------------------------------------ */

#ifndef LITENPU_API
#if defined(__GNUC__) || defined(__clang__)
#define LITENPU_API __attribute__((visibility("default")))
#else
#define LITENPU_API
#endif
#endif

#define LITENPU_DRV_VERSION           0x00050000u
#define LITENPU_MAX_CORES             8u
#define LITENPU_TENSOR_MAX_DIMS       6u
#define LITENPU_CONTEXT_DEFAULT_TIMEOUT_MS 5000u
#define LITENPU_CONTEXT_CFG_RESERVED_PTRS  4u
#define LITENPU_CONTEXT_CFG_RESERVED_U64S  4u

/* Capability Feature Bits & Presets ------------------------------------------------------------ */

#define LITENPU_FEAT_CORE_BASE        0x00u
#define LITENPU_FEAT_POINTWISE        (1u << 0)
#define LITENPU_FEAT_SPATIAL2D        (1u << 1)
#define LITENPU_FEAT_TRANSFORMER      (1u << 2)
#define LITENPU_FEAT_LOWBIT           (1u << 3)

#define LITENPU_FEAT_CNN              (LITENPU_FEAT_POINTWISE | LITENPU_FEAT_SPATIAL2D)
#define LITENPU_FEAT_SEQ_TF           (LITENPU_FEAT_POINTWISE | LITENPU_FEAT_TRANSFORMER)
#define LITENPU_FEAT_VIT              (LITENPU_FEAT_POINTWISE | LITENPU_FEAT_SPATIAL2D | LITENPU_FEAT_TRANSFORMER)
#define LITENPU_FEAT_FULL             (LITENPU_FEAT_POINTWISE | LITENPU_FEAT_SPATIAL2D | LITENPU_FEAT_TRANSFORMER | LITENPU_FEAT_LOWBIT)

/* Status & Error Codes ------------------------------------------------------------------------- */

#define LITENPU_OK                    0
#define LITENPU_ERR_NULL_PTR          (-1)
#define LITENPU_ERR_ALIGNMENT         (-2)
#define LITENPU_ERR_BAD_MAGIC         (-3)
#define LITENPU_ERR_BAD_ABI           (-4)
#define LITENPU_ERR_PKG_TRUNCATED     (-5)
#define LITENPU_ERR_CRC_MISMATCH      (-6)
#define LITENPU_ERR_ARENA_TOO_SMALL   (-7)
#define LITENPU_ERR_HW_CAPS_MISMATCH  (-8)
#define LITENPU_ERR_UNSUPPORTED_OP    (-9)
#define LITENPU_ERR_UNSUPPORTED_DTYPE (-10)
#define LITENPU_ERR_HAL_DMA           (-11)
#define LITENPU_ERR_HAL_CFG           (-12)
#define LITENPU_ERR_HAL_TIMEOUT       (-13)
#define LITENPU_ERR_BOUNDS            (-14)
#define LITENPU_ERR_IO                (-15)
#define LITENPU_ERR_JOB_TABLE_FULL    (-16)
#define LITENPU_ERR_JOB_NOT_FOUND     (-17)
#define LITENPU_ERR_JOB_BUSY          (-18)
#define LITENPU_ERR_INVALID_ARG       (-19)
#define LITENPU_ERR_NO_MEM            (-20)
#define LITENPU_ERR_POOL_EXHAUSTED    (-21)
#define LITENPU_ERR_NOT_FOUND         (-22)
#define LITENPU_ERR_BUSY              (-23)
#define LITENPU_ERR_BACKEND           (-24)
#define LITENPU_ERR_CORE_RESET        (-25)
#define LITENPU_ERR_BAD_PACKAGE       (-26)
#define LITENPU_ERR_BAD_PLAN          (-27)
#define LITENPU_ERR_PLAN_COUNT        (-28)

#define LITENPU_POLL_DONE             1
#define LITENPU_POLL_PENDING          0

#define LITENPU_CORE_ANY              0xFFFFFFFFu

/* Cache / Transfer Sync Directions & Batch Submission Flags ------------------------------------ */

#define LITENPU_SYNC_TO_DEV               (1u << 0)
#define LITENPU_SYNC_FROM_DEV             (1u << 1)

/*
 * `LITENPU_BATCH_FLAG_SPREAD` is a reserved/removed bit (UAPI v3 removed
 * NPU_BATCH_SPREAD): its macro value is retained for source/ABI compatibility
 * and requests setting it are rejected deterministically with
 * `LITENPU_ERR_UNSUPPORTED_OP` (never a silent no-op). GROUP_WAIT is accepted
 * and mapped deterministically to the kernel group-fence wait path on the
 * kernel backend and to serial group wait on direct/non-kernel paths.
 */
#define LITENPU_BATCH_FLAG_DMA_COHERENT_IO (1u << 0)
#define LITENPU_BATCH_FLAG_SPREAD          (1u << 1)
#define LITENPU_BATCH_FLAG_GROUP_WAIT      (1u << 2)

/* Public Buffer Object Flags & Capabilities (LITENPU_1.1 / ADR-0016) --------------------------- */

/*
 * Public BO allocation flags use an independent numeric namespace (bits 8..15)
 * separate from kernel UAPI flags. `litenpu_bo_alloc_ex()` accepts `flags == 0`
 * (host-visible) or `LITENPU_BO_FLAG_DEVICE_ONLY`; unknown or unsupported bits
 * return `LITENPU_ERR_INVALID_ARG`.
 */
#ifndef LITENPU_BO_FLAG_DEVICE_ONLY
#define LITENPU_BO_FLAG_DEVICE_ONLY          (1u << 8)
#endif

/*
 * Public BO import flags use a disjoint numeric namespace (bits 16..23) separate
 * from allocation flags and kernel UAPI flags. Passing `flags == 0` to
 * `litenpu_bo_import_userptr()` requests device read-only access; setting
 * `LITENPU_BO_IMPORT_FLAG_WRITE` explicitly requests device-writable pinning.
 */
#ifndef LITENPU_BO_IMPORT_FLAG_WRITE
#define LITENPU_BO_IMPORT_FLAG_WRITE         (1u << 16)
#endif

#ifndef LITENPU_BO_ALLOC_CAPS_ABI_VERSION
#define LITENPU_BO_ALLOC_CAPS_ABI_VERSION    1u
#endif

/* Capability bits reported in `litenpu_bo_alloc_caps_t.caps`. */
#ifndef LITENPU_BO_CAP_HOST_VISIBLE
#define LITENPU_BO_CAP_HOST_VISIBLE          (1u << 0)
#define LITENPU_BO_CAP_DEVICE_ONLY           (1u << 1)
#define LITENPU_BO_CAP_SUBVIEW               (1u << 2)
#define LITENPU_BO_CAP_BO_RW                 (1u << 3)
#define LITENPU_BO_CAP_IMPORT_USERPTR        (1u << 4)
#define LITENPU_BO_CAP_DEVICE_ONLY_DIRECT_IO (1u << 5)
#endif

/* Public Enumerations -------------------------------------------------------------------------- */

#ifndef LITENPU_DTYPE_DEFINED
#define LITENPU_DTYPE_DEFINED
typedef enum {
    LITENPU_DTYPE_INT8  = 0x01,
    LITENPU_DTYPE_UINT8 = 0x02,
    LITENPU_DTYPE_INT16 = 0x03,
    LITENPU_DTYPE_INT32 = 0x04,
    LITENPU_DTYPE_INT4  = 0x05,
    LITENPU_DTYPE_UINT4 = 0x06,
    LITENPU_DTYPE_FP16  = 0x07,
    LITENPU_DTYPE_BF16  = 0x08,
    LITENPU_DTYPE_FP32  = 0x09
} litenpu_dtype_t;
#endif

#ifndef LITENPU_IO_DIR_DEFINED
#define LITENPU_IO_DIR_DEFINED
#ifdef LITENPU_IO_DIR_INPUT
typedef unsigned int litenpu_io_dir_t;
#else
typedef enum {
    LITENPU_IO_DIR_INPUT       = 0,
    LITENPU_IO_DIR_OUTPUT      = 1,
    LITENPU_IO_DIR_STATE_INOUT = 2
} litenpu_io_dir_t;
#endif
#endif

/*
 * Tensor view memory layout hints (`litenpu_tensor_view_t.layout`):
 *   - `LITENPU_IO_LAYOUT_RAW`: native hardware NHWC / NLC / sequence buffer for quantized views;
 *     when paired with FP32 (`needs_quant`) and `view->shape == info->shape` on an `NCHW`/`NCL`
 *     model binding, the session auto-transposes for legacy FP32 caller compatibility.
 *   - Callers passing FP32 NHWC/NLC buffers (especially with symmetric shapes such as
 *     `[1, 4, 4, 4]`) MUST explicitly set `view->layout = LITENPU_IO_LAYOUT_NHWC` to bypass
 *     auto-transposition.
 *   - `LITENPU_IO_LAYOUT_LOGICAL`: always match the model's ONNX logical layout (`NCHW` / `NCL` / `RAW`).
 */
#ifndef LITENPU_IO_LAYOUT_RAW
#define LITENPU_IO_LAYOUT_RAW     (0u)
#endif
#ifndef LITENPU_IO_LAYOUT_NCHW
#define LITENPU_IO_LAYOUT_NCHW    (1u)
#endif
#ifndef LITENPU_IO_LAYOUT_NCL
#define LITENPU_IO_LAYOUT_NCL     (2u)
#endif
#ifndef LITENPU_IO_LAYOUT_NHWC
#define LITENPU_IO_LAYOUT_NHWC    (3u)
#endif
#ifndef LITENPU_IO_LAYOUT_LOGICAL
#define LITENPU_IO_LAYOUT_LOGICAL (4u)
#endif

/* v6 V6IoRecord input-prepack metadata values (`litenpu_io_info_t.prepack_kind`) */
#ifndef LITENPU_IO_PREPACK_NONE
#define LITENPU_IO_PREPACK_NONE        (0u)
#define LITENPU_IO_PREPACK_CH_PAD_NHWC (1u)
#endif

typedef enum {
    LITENPU_BO_RAW     = 0,
    LITENPU_BO_WEIGHTS = 1,
    LITENPU_BO_SCRATCH = 2,
    LITENPU_BO_INPUT   = 3,
    LITENPU_BO_OUTPUT  = 4
} litenpu_bo_usage_t;

typedef enum {
    LITENPU_FALLBACK_AUTO_CPU  = 0,
    LITENPU_FALLBACK_DISABLED  = 1,
    LITENPU_FALLBACK_FORCE_CPU = 2
} litenpu_fallback_policy_t;

/* Opaque Public Handles ------------------------------------------------------------------------ */

#ifndef LITENPU_DEVICE_T_DEFINED
#define LITENPU_DEVICE_T_DEFINED
typedef struct litenpu_device   litenpu_device_t;
#endif
#ifndef LITENPU_BO_T_DEFINED
#define LITENPU_BO_T_DEFINED
typedef struct litenpu_bo       litenpu_bo_t;
#endif
#ifndef LITENPU_MODEL_T_DEFINED
#define LITENPU_MODEL_T_DEFINED
typedef struct litenpu_model    litenpu_model_t;
#endif
#ifndef LITENPU_SESSION_T_DEFINED
#define LITENPU_SESSION_T_DEFINED
typedef struct litenpu_session  litenpu_session_t;
#endif
typedef struct litenpu_delegate litenpu_delegate_t;

/*
 * Public execution context handle (Phase 5 context API).
 * Created from an immutable `litenpu_model_t`; owns per-context workspace, BO references,
 * in-flight state, and error state. Contexts are the public concurrency unit: distinct
 * contexts on one model may run concurrently; operations within one context are in-order;
 * concurrent submission on the same context returns `LITENPU_ERR_BUSY`. `litenpu_session_t`
 * remains the stable single-context sugar API.
 */
#ifndef LITENPU_CONTEXT_T_DEFINED
#define LITENPU_CONTEXT_T_DEFINED
typedef struct litenpu_context  litenpu_context_t;
#endif

/* Device Configuration, Read-Only Capabilities & Telemetry ------------------------------------- */

/*
 * Internal/reserved ABI compatibility storage. Do not access or depend on these
 * fields from public callers; layouts are frozen for ABI compatibility and are
 * initialized through `litenpu_device_cfg_init_default()`.
 */
typedef struct {
    void    *_reserved_ptr0;              /* Internal reserved compat slot */
    size_t   _reserved_sz0;               /* Internal reserved compat slot */
    void    *_reserved_ptr1;              /* Internal reserved compat slot */
    uint32_t _reserved_u32_0;             /* Internal reserved compat slot */
    void    *_reserved_ptr2;              /* Internal reserved compat slot */
    uint32_t _reserved_u32_1;             /* Internal reserved compat slot */
    void    *_reserved_ptrs[LITENPU_MAX_CORES]; /* Internal reserved compat slots */
    uint64_t _reserved_u64s[LITENPU_MAX_CORES]; /* Internal reserved compat slots */
    uint8_t  _reserved_u8;                /* Internal reserved compat slot */
} litenpu_device_pool_reserved_t;

/*
 * Internal/reserved platform hook ABI compatibility storage. Public callers must
 * not populate or inspect these slots; hosted Linux builds inject platform hooks
 * internally during open.
 */
typedef struct {
    void  *_reserved_ctx;                 /* Internal reserved compat slot */
    void (*_reserved_fn0)(void);          /* Internal reserved compat slot */
    void (*_reserved_fn1)(void);          /* Internal reserved compat slot */
    void (*_reserved_fn2)(void);          /* Internal reserved compat slot */
    void (*_reserved_fn3)(void);          /* Internal reserved compat slot */
    void (*_reserved_fn4)(void);          /* Internal reserved compat slot */
    void (*_reserved_fn5)(void);          /* Internal reserved compat slot */
} litenpu_device_hooks_reserved_t;

typedef struct {
    uint8_t                         _reserved_ring_order;   /* Internal reserved compat slot */
    bool                            enable_irqs;
    bool                            _reserved_override_tmo; /* Internal reserved compat slot */
    uint32_t                        _reserved_tmo_cycles;   /* Internal reserved compat slot */
    uint32_t                        default_timeout_ms;
    uint32_t                        watchdog_stall_ms;
    uint32_t                        _reserved_max_dma_cores; /* Internal reserved compat slot */
    const void                     *backend_cfg;
    litenpu_device_pool_reserved_t  _reserved_pools;        /* Internal reserved compat slot */
    litenpu_device_hooks_reserved_t _reserved_hooks;        /* Internal reserved compat slot */
} litenpu_device_cfg_t;

typedef struct {
    uint32_t abi_version;
    uint32_t drv_version;
    uint32_t num_cores;
    uint32_t tile_m;
    uint32_t tile_n;
    uint32_t tile_k;
    uint32_t simd_k;
    uint32_t lanes_n;
    uint32_t dma_bytes;
    uint32_t feature_mask;
    uint32_t feature_mask_any;
    uint32_t dtype_mask;
    uint8_t  mem_is_device_local;
    uint8_t  address_bits;
    uint8_t  reserved[6];              /* Internal ABI-compat padding/reserved */
    uint64_t mem_total_bytes;
    uint64_t mem_free_bytes;
    uint64_t onchip_total_bytes;
    char     name[32];
} litenpu_device_info_t;

typedef struct {
    uint32_t num_cores;
    uint32_t watchdog_resets;
    uint64_t submitted_jobs;
    uint64_t completed_jobs;
    uint64_t failed_jobs;
    uint32_t active_jobs;
    uint32_t peak_qdepth;
    uint64_t total_hw_cycles;
    uint64_t total_stall_cycles;
    uint64_t per_core_completed[LITENPU_MAX_CORES];
} litenpu_device_stats_t;

/*
 * Public Buffer Object allocation & import capability record (`litenpu_bo_alloc_caps()`).
 * Fixed-size (64 bytes), 8-byte aligned, pointer-free layout identical on LP64 and RV32.
 * All `reserved[]` words are zero-initialized by `litenpu_bo_alloc_caps()`.
 */
#ifndef LITENPU_BO_ALLOC_CAPS_T_DEFINED
#define LITENPU_BO_ALLOC_CAPS_T_DEFINED
typedef struct {
    uint32_t abi_version;            /* `LITENPU_BO_ALLOC_CAPS_ABI_VERSION` (`1`) */
    uint32_t struct_size;            /* `sizeof(litenpu_bo_alloc_caps_t)` (`64`) */
    uint32_t caps;                   /* Bitmask of `LITENPU_BO_CAP_*` */
    uint32_t supported_alloc_flags;  /* Supported `LITENPU_BO_FLAG_*` for `litenpu_bo_alloc_ex` */
    uint32_t supported_import_flags; /* Supported `LITENPU_BO_IMPORT_FLAG_*` for `litenpu_bo_import_userptr` */
    uint32_t min_align_bytes;        /* Minimum BO/subview alignment in bytes (e.g. `64`) */
    uint32_t userptr_align_bytes;    /* Minimum alignment for `litenpu_bo_import_userptr` (`0` if unsupported) */
    uint32_t mem_is_device_local;    /* `1` = discrete VRAM, `0` = shared host/SoC DRAM */
    uint64_t max_alloc_bytes;        /* Max single-BO size in bytes (`0` = bounded by free memory) */
    uint64_t reserved[3];            /* Reserved for future additive fields (zero-initialized) */
} litenpu_bo_alloc_caps_t;
#endif /* !LITENPU_BO_ALLOC_CAPS_T_DEFINED */

#define LITENPU_BO_ALLOC_CAPS_STATIC_ASSERT_(cond, ident) \
    typedef char litenpu_bo_alloc_caps_static_assert_##ident[(cond) ? 1 : -1]
LITENPU_BO_ALLOC_CAPS_STATIC_ASSERT_(sizeof(litenpu_bo_alloc_caps_t) == 64u, size_64);
LITENPU_BO_ALLOC_CAPS_STATIC_ASSERT_(offsetof(litenpu_bo_alloc_caps_t, abi_version) == 0u, off_abi_version);
LITENPU_BO_ALLOC_CAPS_STATIC_ASSERT_(offsetof(litenpu_bo_alloc_caps_t, struct_size) == 4u, off_struct_size);
LITENPU_BO_ALLOC_CAPS_STATIC_ASSERT_(offsetof(litenpu_bo_alloc_caps_t, caps) == 8u, off_caps);
LITENPU_BO_ALLOC_CAPS_STATIC_ASSERT_(offsetof(litenpu_bo_alloc_caps_t, supported_alloc_flags) == 12u, off_alloc_flags);
LITENPU_BO_ALLOC_CAPS_STATIC_ASSERT_(offsetof(litenpu_bo_alloc_caps_t, supported_import_flags) == 16u, off_import_flags);
LITENPU_BO_ALLOC_CAPS_STATIC_ASSERT_(offsetof(litenpu_bo_alloc_caps_t, min_align_bytes) == 20u, off_min_align);
LITENPU_BO_ALLOC_CAPS_STATIC_ASSERT_(offsetof(litenpu_bo_alloc_caps_t, userptr_align_bytes) == 24u, off_userptr_align);
LITENPU_BO_ALLOC_CAPS_STATIC_ASSERT_(offsetof(litenpu_bo_alloc_caps_t, mem_is_device_local) == 28u, off_mem_local);
LITENPU_BO_ALLOC_CAPS_STATIC_ASSERT_(offsetof(litenpu_bo_alloc_caps_t, max_alloc_bytes) == 32u, off_max_alloc);
LITENPU_BO_ALLOC_CAPS_STATIC_ASSERT_(offsetof(litenpu_bo_alloc_caps_t, reserved) == 40u, off_reserved);
#undef LITENPU_BO_ALLOC_CAPS_STATIC_ASSERT_

/* Model & Session Configuration, Tensor Binding & Execution Stats ------------------------------ */

/*
 * Model load configuration. When loading a pure-HW v6 package with
 * `fallback_policy == LITENPU_FALLBACK_DISABLED`, the unused v6 buffer slot[3]
 * (CPU-fallback parameter device BO) is omitted from device VRAM allocation;
 * `litenpu_load_diag_t.required_bytes` reflects that reduced requirement and
 * subsequent `LITENPU_FALLBACK_FORCE_CPU` context overrides are rejected with
 * `LITENPU_ERR_INVALID_ARG`.
 */
typedef struct {
    litenpu_fallback_policy_t fallback_policy;
    uint32_t                  _reserved_core; /* Internal reserved compat slot (core affinity) */
    uint32_t                  timeout_ms;
    bool                      enable_hw_baking;
    bool                      copy_pkg_blob;
} litenpu_model_cfg_t;

typedef struct {
    uint8_t  direction;
    uint8_t  dtype;
    int8_t   zp;
    uint8_t  ndim;
    uint32_t arena_offset;
    uint32_t byte_size;
    uint32_t row_stride_bytes;
    float    scale;
    uint32_t shape[4];
    char     name[25];
    uint8_t  layout;
    uint8_t  prepack_kind;      /* LITENPU_IO_PREPACK_* (v6 V6IoRecord prepack metadata) */
    uint8_t  prepack_pad_value; /* Raw fill byte for trailing prepacked channels (input zp byte) */
} litenpu_io_info_t;

typedef struct {
    uint32_t num_layers;          /* v6 plan step_count (lowered layers/steps) */
    uint32_t required_features;   /* v6 package header required_features bitmask */
    uint64_t total_arena_bytes;   /* v6 plan header total_arena_bytes */
    uint64_t onchip_arena_bytes;  /* v6 plan header total_onchip_bytes requirement */
    uint32_t num_inputs;          /* v6 V6IoRecord input/state-inout count */
    uint32_t num_outputs;         /* v6 V6IoRecord output/state-inout count */
} litenpu_model_info_t;

/*
 * Public load/admission diagnostics (A-22 / ADR-0008 §4.1 / ADR-0013 §3.7).
 *
 * Caller-owned structured diagnostic populated by `litenpu_model_load_buffer_ex()`,
 * `litenpu_model_create_context_ex()`, and queryable for a loaded model through
 * `litenpu_model_get_load_diag()`. On failure `code` is the negative
 * `LITENPU_ERR_*` result, `cause` classifies the failure, and admission failures
 * carry `required_bytes`/`available_bytes` (and on-chip counterparts) with the
 * same values as the internal runtime diagnostic path. On success `code` is
 * `LITENPU_OK` and `cause` is `LITENPU_LOAD_DIAG_CAUSE_NONE`; `required_bytes`
 * and `available_bytes` then report the admitted requirement and the
 * pre-admission device free bytes where known. The structure is additive public
 * ABI (64 bytes, no existing public struct layout changed).
 */
#ifndef LITENPU_LOAD_DIAG_T_DEFINED
#define LITENPU_LOAD_DIAG_T_DEFINED
typedef enum {
    LITENPU_LOAD_DIAG_CAUSE_NONE = 0,
    LITENPU_LOAD_DIAG_CAUSE_INVALID_ARGUMENT = 1,
    LITENPU_LOAD_DIAG_CAUSE_PACKAGE = 2,
    LITENPU_LOAD_DIAG_CAUSE_HW_CAPS_MISMATCH = 3,
    LITENPU_LOAD_DIAG_CAUSE_DEVICE_OOM = 4,
    LITENPU_LOAD_DIAG_CAUSE_ONCHIP_OOM = 5,
    LITENPU_LOAD_DIAG_CAUSE_POOL_EXHAUSTED = 6,
    LITENPU_LOAD_DIAG_CAUSE_ARENA_TOO_SMALL = 7,
    LITENPU_LOAD_DIAG_CAUSE_HOST_ALLOC = 8,
    LITENPU_LOAD_DIAG_CAUSE_BACKEND = 9,
    LITENPU_LOAD_DIAG_CAUSE_OTHER = 10
} litenpu_load_diag_cause_t;

typedef struct {
    int32_t                   code;                   /* LITENPU_OK or negative LITENPU_ERR_* */
    litenpu_load_diag_cause_t cause;                  /* Closed failure cause classification */
    uint16_t                  section_id;             /* Offending package section id or 0 */
    uint16_t                  reserved0;              /* Internal ABI-compat padding (zero) */
    uint32_t                  step_index;             /* Offending step index when applicable */
    uint32_t                  tile_index;             /* Offending template/tile index when applicable */
    uint32_t                  field_offset;           /* Package-relative field offset when applicable */
    uint64_t                  expected;               /* Expected geometry/feature/count value */
    uint64_t                  actual;                 /* Actual measured geometry/feature/count value */
    uint64_t                  required_bytes;         /* Required device bytes (model/workspace) */
    uint64_t                  available_bytes;        /* Available device bytes at admission failure */
    uint32_t                  required_onchip_bytes;  /* Required per-core on-chip bytes */
    uint32_t                  available_onchip_bytes; /* Available per-core on-chip bytes */
} litenpu_load_diag_t;
#endif

/*
 * Session configuration. Fields prefixed `_reserved_` are internal ABI-compat
 * slots reserved for runtime state; public callers must initialize via
 * `litenpu_session_cfg_init_default()` and must not rely on their values.
 */
typedef struct {
    bool                      override_runner_cfg;
    litenpu_fallback_policy_t fallback_policy;
    uint32_t                  _reserved_core;          /* Internal reserved compat slot */
    uint32_t                  timeout_ms;
    bool                      enable_hw_baking;
    bool                      thread_safe;
    bool                      enable_shape_cache;
    void                     *_reserved_arena_buf;     /* Internal reserved compat slot */
    size_t                    _reserved_arena_bytes;   /* Internal reserved compat slot */
    void                     *_reserved_buf1;          /* Internal reserved compat slot */
    uint32_t                  _reserved_u32;           /* Internal reserved compat slot */
    void                     *_reserved_staging_buf;   /* Internal reserved compat slot */
    size_t                    _reserved_staging_bytes; /* Internal reserved compat slot */
} litenpu_session_cfg_t;

/*
 * Execution context configuration (Phase 5 context API). Callers must initialize
 * through `litenpu_context_cfg_init_default()` and leave `_reserved_*` fields
 * untouched; they are frozen ABI-compat storage for additive future options.
 */
#ifndef LITENPU_CONTEXT_CFG_T_DEFINED
#define LITENPU_CONTEXT_CFG_T_DEFINED
typedef struct {
    litenpu_fallback_policy_t fallback_policy;
    uint32_t                  preferred_core;
    uint32_t                  timeout_ms;
    bool                      enable_hw_baking;
    bool                      enable_shape_cache;
    void                     *static_arena_buf;
    size_t                    static_arena_bytes;
    void                     *static_staging_buf;
    size_t                    static_staging_bytes;
    void                     *static_desc_buf;
    uint32_t                  static_desc_cap;
    uint32_t                  _reserved_u32;
    void                     *_reserved_ptrs[LITENPU_CONTEXT_CFG_RESERVED_PTRS];
    uint64_t                  _reserved_u64s[LITENPU_CONTEXT_CFG_RESERVED_U64S];
} litenpu_context_cfg_t;
#endif

typedef struct {
    void         *data;
    uint64_t      _reserved_hw0; /* Internal reserved compat slot (device address metadata) */
    litenpu_bo_t *bo;
    uint64_t      bo_offset;
    uint8_t       dtype;
    uint8_t       layout;       /* LITENPU_IO_LAYOUT_* (RAW=0; set NHWC for FP32 symmetric NHWC buffers) */
    uint32_t      ndim;
    int64_t       shape[6];
    int64_t       byte_strides[6];
    float         scale;
    int32_t       zero_point;
} litenpu_tensor_view_t;

static inline void litenpu_tensor_view_init(litenpu_tensor_view_t *view)
{
    uint32_t i;
    if (view == NULL) {
        return;
    }
    view->data          = NULL;
    view->_reserved_hw0 = ~(uint64_t)0ULL;
    view->bo            = NULL;
    view->bo_offset     = 0ULL;
    view->dtype         = (uint8_t)LITENPU_DTYPE_INT8;
    view->layout        = (uint8_t)LITENPU_IO_LAYOUT_RAW;
    view->ndim          = 0u;
    view->scale         = 0.0f;
    view->zero_point    = 0;
    for (i = 0u; i < LITENPU_TENSOR_MAX_DIMS; ++i) {
        view->shape[i]        = 0;
        view->byte_strides[i] = 0;
    }
}

typedef struct {
    uint64_t handle_id;
    uint64_t reserved[3]; /* Internal ABI-compat reserved slots */
} litenpu_async_handle_t;

typedef struct {
    const litenpu_tensor_view_t *inputs;
    uint32_t                     num_in;
    litenpu_tensor_view_t       *outputs;
    uint32_t                     num_out;
} litenpu_batch_item_t;

#ifndef LITENPU_BATCH_ITEM_EXT_T_DEFINED
#define LITENPU_BATCH_ITEM_EXT_T_DEFINED
typedef enum {
    LITENPU_BATCH_EXT_FLAG_OVERRIDE_CONST = (1u << 0),
    LITENPU_BATCH_EXT_FLAG_OVERRIDE_EPI   = (1u << 1)
} litenpu_batch_item_ext_flag_t;

typedef struct {
    litenpu_batch_item_t  base;            /* Standard per-item IO bindings (in/out) */
    litenpu_bo_t         *const_bo;        /* Optional override WEIGHTS/CONST BO (NULL = model default) */
    uint64_t              const_bo_offset; /* Byte offset inside const_bo (must be 64B aligned) */
    litenpu_bo_t         *epi_bo;          /* Optional override EPILOGUE BO (NULL = model default) */
    uint64_t              epi_bo_offset;   /* Byte offset inside epi_bo (must be 64B aligned) */
    uint32_t              flags;           /* Bitmask of litenpu_batch_item_ext_flag_t */
    uint32_t              reserved0;
} litenpu_batch_item_ext_t;
#endif

#ifndef LITENPU_PARALLEL_ITEM_T_DEFINED
#define LITENPU_PARALLEL_ITEM_T_DEFINED
typedef struct {
    litenpu_context_t           *ctx;
    const litenpu_tensor_view_t *inputs;
    uint32_t                     num_in;
    litenpu_tensor_view_t       *outputs;
    uint32_t                     num_out;
} litenpu_parallel_item_t;
#endif

typedef struct {
    uint64_t elapsed_us;
    uint64_t hw_cycles;
    uint64_t stall_cycles;
    uint64_t logical_ops;
    uint64_t padded_ops;
    uint32_t total_layers;
    uint32_t hw_layers;
    uint32_t cpu_fallback_layers;
    uint32_t gops_x100;
} litenpu_run_stats_t;

/* Runtime & Device Public APIs ----------------------------------------------------------------- */

LITENPU_API const char *litenpu_strerror(int err_code);

LITENPU_API void        litenpu_device_cfg_init_default(litenpu_device_cfg_t *cfg);
LITENPU_API int         litenpu_open(
    const char                 *uri,
    const litenpu_device_cfg_t *cfg,
    litenpu_device_t          **dev_out);
LITENPU_API int         litenpu_open_uri(
    const char                 *uri,
    const litenpu_device_cfg_t *cfg,
    litenpu_device_t          **dev_out);
LITENPU_API void        litenpu_close(litenpu_device_t *dev);
LITENPU_API int         litenpu_get_device_info(litenpu_device_t *dev, litenpu_device_info_t *info_out);
LITENPU_API int         litenpu_get_hw_info(litenpu_device_t *dev, litenpu_hw_info_t *out);
LITENPU_API int         litenpu_get_device_stats(litenpu_device_t *dev, litenpu_device_stats_t *stats_out);
LITENPU_API uint32_t    litenpu_get_num_cores(const litenpu_device_t *dev);

/* Opaque Buffer Object Public APIs ------------------------------------------------------------- */

LITENPU_API int      litenpu_bo_alloc(
    litenpu_device_t   *dev,
    litenpu_bo_usage_t  usage,
    uint64_t            size_bytes,
    litenpu_bo_t      **bo_out);
LITENPU_API int      litenpu_bo_free(litenpu_device_t *dev, litenpu_bo_t *bo);
LITENPU_API void    *litenpu_bo_host_ptr(const litenpu_bo_t *bo);
LITENPU_API uint64_t litenpu_bo_size(const litenpu_bo_t *bo);
LITENPU_API int      litenpu_bo_sync(litenpu_device_t *dev, litenpu_bo_t *bo, uint32_t dir);
LITENPU_API int      litenpu_bo_sync_range(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          offset_bytes,
    uint64_t          size_bytes,
    uint32_t          dir);

/* Extended Buffer Object Public APIs (`LITENPU_1.1` / ADR-0016) */

/*
 * Allocate a BO with explicit alignment (`0` -> default 64B) and public flags
 * (`0` = host-visible, `LITENPU_BO_FLAG_DEVICE_ONLY` = device-resident with
 * `litenpu_bo_host_ptr(bo) == NULL`). Unknown or unsupported flags return
 * `LITENPU_ERR_INVALID_ARG`.
 */
LITENPU_API int      litenpu_bo_alloc_ex(
    litenpu_device_t   *dev,
    litenpu_bo_usage_t  usage,
    uint64_t            size_bytes,
    uint64_t            align_bytes,
    uint32_t            flags,
    litenpu_bo_t      **bo_out);

/*
 * Create a zero-copy 64-bit sub-buffer view `[offset_bytes, offset_bytes + size_bytes)`
 * inside `parent` (64B-aligned `offset_bytes`). Reuses root BO `ref_count`/`pin_count`
 * and existing `litenpu_bo_free()` `LITENPU_ERR_BUSY` lifecycle semantics.
 */
LITENPU_API int      litenpu_bo_subview(
    litenpu_device_t *dev,
    litenpu_bo_t     *parent,
    uint64_t          offset_bytes,
    uint64_t          size_bytes,
    litenpu_bo_t    **sub_bo_out);

/*
 * Copy `size_bytes` between caller host memory and `bo` at a 64-bit byte offset.
 * Enforces non-NULL pointers, non-zero size, alignment, overflow, and bounds checks.
 * On `DEVICE_ONLY` BOs, executes via kernel bounce/DMA (not zero-copy) and serializes
 * with in-flight DMA/fences (wait or `LITENPU_ERR_BUSY` per backend contract).
 */
LITENPU_API int      litenpu_bo_write(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          dst_offset,
    const void       *src_host,
    uint64_t          size_bytes);
LITENPU_API int      litenpu_bo_read(
    litenpu_device_t *dev,
    litenpu_bo_t     *bo,
    uint64_t          src_offset,
    void             *dst_host,
    uint64_t          size_bytes);

/*
 * Query device/backend BO allocation and import capabilities. Zeroes `*caps_out`,
 * sets `abi_version`/`struct_size`, and populates capability bits and flag masks.
 */
LITENPU_API int      litenpu_bo_alloc_caps(
    litenpu_device_t        *dev,
    litenpu_bo_alloc_caps_t *caps_out);

/*
 * Import caller-owned host memory `[host_ptr, host_ptr + size_bytes)` as a zero-copy
 * BO on shared-memory platforms (`mem_is_device_local == 0`). Rejects discrete VRAM
 * (`LITENPU_ERR_UNSUPPORTED_OP`). Pass `flags == 0` for device read-only access or
 * `LITENPU_BO_IMPORT_FLAG_WRITE` for device-writable access; unknown flags return
 * `LITENPU_ERR_INVALID_ARG`.
 */
LITENPU_API int      litenpu_bo_import_userptr(
    litenpu_device_t   *dev,
    litenpu_bo_usage_t  usage,
    void               *host_ptr,
    uint64_t            size_bytes,
    uint32_t            flags,
    litenpu_bo_t      **bo_out);

/* Immutable Model Public APIs ------------------------------------------------------------------ */

LITENPU_API void        litenpu_load_diag_init(litenpu_load_diag_t *diag);
LITENPU_API const char *litenpu_load_diag_cause_name(litenpu_load_diag_cause_t cause);
LITENPU_API void     litenpu_model_cfg_init_default(litenpu_model_cfg_t *cfg);
LITENPU_API int      litenpu_model_load_buffer(
    litenpu_device_t          *dev,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    const litenpu_model_cfg_t *cfg,
    litenpu_model_t          **model_out);
LITENPU_API int      litenpu_model_load_buffer_ex(
    litenpu_device_t          *dev,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    const litenpu_model_cfg_t *cfg,
    litenpu_model_t          **model_out,
    litenpu_load_diag_t       *diag_out);
/*
 * Load a sibling v6 package that shares identical read-only WEIGHTS/EPILOGUE
 * device BOs with `shared_weights_donor` (e.g., M=32 prefill model borrowing
 * M=1 decode model weights without duplicating VRAM). When `shared_weights_donor`
 * is non-NULL, it must belong to `dev`; borrowed BOs pin the donor via child
 * lifetime accounting so donor and borrower may be destroyed in any order.
 */
LITENPU_API int      litenpu_model_load_buffer_shared(
    litenpu_device_t          *dev,
    const void                *pkg_blob,
    size_t                     pkg_bytes,
    const litenpu_model_cfg_t *cfg,
    const litenpu_model_t     *shared_weights_donor,
    litenpu_model_t          **model_out,
    litenpu_load_diag_t       *diag_out);
LITENPU_API int      litenpu_model_load_file(
    litenpu_device_t          *dev,
    const char                *path,
    const litenpu_model_cfg_t *cfg,
    litenpu_model_t          **model_out);
LITENPU_API void     litenpu_model_destroy(litenpu_model_t *model);
LITENPU_API uint32_t litenpu_model_num_inputs(const litenpu_model_t *model);
LITENPU_API uint32_t litenpu_model_num_outputs(const litenpu_model_t *model);
LITENPU_API int      litenpu_model_get_input_info(
    const litenpu_model_t *model,
    uint32_t               idx,
    litenpu_io_info_t     *info_out);
LITENPU_API int      litenpu_model_get_output_info(
    const litenpu_model_t *model,
    uint32_t               idx,
    litenpu_io_info_t     *info_out);
LITENPU_API int      litenpu_model_get_info(
    const litenpu_model_t *model,
    litenpu_model_info_t  *info_out);
LITENPU_API int      litenpu_model_get_load_diag(
    const litenpu_model_t *model,
    litenpu_load_diag_t   *diag_out);

/* Execution Context Public APIs ---------------------------------------------------------------- */

LITENPU_API void        litenpu_context_cfg_init_default(litenpu_context_cfg_t *cfg);
LITENPU_API int         litenpu_model_create_context(
    const litenpu_model_t      *model,
    const litenpu_context_cfg_t *cfg,
    litenpu_context_t         **ctx_out);
LITENPU_API int         litenpu_model_create_context_ex(
    const litenpu_model_t      *model,
    const litenpu_context_cfg_t *cfg,
    litenpu_context_t         **ctx_out,
    litenpu_load_diag_t        *diag_out);
LITENPU_API void        litenpu_context_destroy(litenpu_context_t *ctx);
LITENPU_API int         litenpu_context_bind_io(
    litenpu_context_t           *ctx,
    const char                  *name,
    const litenpu_tensor_view_t *view);
LITENPU_API int         litenpu_context_run(
    litenpu_context_t           *ctx,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out);
LITENPU_API int         litenpu_context_run_async(
    litenpu_context_t           *ctx,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_async_handle_t      *handle_out);
LITENPU_API int         litenpu_context_poll(
    litenpu_context_t     *ctx,
    litenpu_async_handle_t handle);
LITENPU_API int         litenpu_context_wait(
    litenpu_context_t     *ctx,
    litenpu_async_handle_t handle,
    uint32_t               timeout_ms,
    litenpu_run_stats_t   *stats_out);
LITENPU_API int         litenpu_context_cancel(
    litenpu_context_t     *ctx,
    litenpu_async_handle_t handle);
LITENPU_API int         litenpu_context_run_batch(
    litenpu_context_t          *ctx,
    const litenpu_batch_item_t *items,
    uint32_t                    num_items,
    uint32_t                    flags,
    litenpu_run_stats_t        *stats_out);
LITENPU_API void        litenpu_batch_item_ext_init_default(
    litenpu_batch_item_ext_t   *item);
/*
 * Submit a batch of items referencing one template model with optional per-item
 * read-only WEIGHTS (`const_bo + const_bo_offset`) and EPILOGUE (`epi_bo +
 * epi_bo_offset`) overrides in a single CommandRing v2 batch + single trailing
 * hardware Fence. Overrides apply only to their item and never mutate the
 * model's default weight/epilogue BOs.
 */
LITENPU_API int         litenpu_context_run_batch_ext(
    litenpu_context_t              *ctx,
    const litenpu_batch_item_ext_t *items,
    uint32_t                        num_items,
    litenpu_run_stats_t            *stats_out);
/*
 * Submit a heterogeneous group of distinct execution contexts on the same
 * device as one parallel multi-core batch (one kernel SUBMIT_BATCH ioctl +
 * single group fence wait when backed by the kernel driver; concurrent async
 * submit-then-wait fallback otherwise). Each `items[i].ctx` must be non-NULL
 * and distinct within the call.
 */
LITENPU_API int         litenpu_run_parallel_group(
    const litenpu_parallel_item_t *items,
    uint32_t                       num_items,
    uint32_t                       flags,
    litenpu_run_stats_t           *stats_out);
LITENPU_API const char *litenpu_context_last_error(const litenpu_context_t *ctx);

/* Session Synchronous, Async & Batch Execution Public APIs ------------------------------------- */

LITENPU_API void        litenpu_session_cfg_init_default(litenpu_session_cfg_t *cfg);
LITENPU_API int         litenpu_session_create(
    const litenpu_model_t       *model,
    const litenpu_session_cfg_t *cfg,
    litenpu_session_t          **sess_out);
LITENPU_API void        litenpu_session_destroy(litenpu_session_t *sess);
LITENPU_API const char *litenpu_session_last_error(const litenpu_session_t *sess);
LITENPU_API int         litenpu_session_run(
    litenpu_session_t           *sess,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out);
LITENPU_API int         litenpu_session_run_async(
    litenpu_session_t           *sess,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_async_handle_t      *handle_out);
LITENPU_API int         litenpu_session_poll(
    litenpu_session_t     *sess,
    litenpu_async_handle_t handle);
LITENPU_API int         litenpu_session_wait(
    litenpu_session_t     *sess,
    litenpu_async_handle_t handle,
    uint32_t               timeout_ms,
    litenpu_run_stats_t   *stats_out);
LITENPU_API int         litenpu_session_run_batch(
    litenpu_session_t          *sess,
    const litenpu_batch_item_t *items,
    uint32_t                    num_items,
    uint32_t                    flags,
    litenpu_run_stats_t        *stats_out);

/* High-Level Framework Delegate Public APIs ---------------------------------------------------- */

LITENPU_API int         litenpu_delegate_init(
    const char                *device_uri,
    const void                *blob,
    size_t                     blob_bytes,
    const litenpu_model_cfg_t *cfg,
    litenpu_delegate_t       **out);
LITENPU_API int         litenpu_delegate_execute(
    litenpu_delegate_t          *dlg,
    const litenpu_tensor_view_t *inputs,
    uint32_t                     num_in,
    litenpu_tensor_view_t       *outputs,
    uint32_t                     num_out,
    litenpu_run_stats_t         *stats_out);
LITENPU_API void        litenpu_delegate_destroy(litenpu_delegate_t *dlg);
LITENPU_API const char *litenpu_delegate_last_error(const litenpu_delegate_t *dlg);
LITENPU_API uint32_t    litenpu_delegate_num_inputs(const litenpu_delegate_t *dlg);
LITENPU_API uint32_t    litenpu_delegate_num_outputs(const litenpu_delegate_t *dlg);

/* Freestanding Single-GEMM v6 Package Builder Public APIs -------------------------------------- */

typedef enum {
    LITENPU_GEMM_PKG_FLAG_NONE        = 0u,
    LITENPU_GEMM_PKG_FLAG_PER_CHANNEL = (1u << 0),
    LITENPU_GEMM_PKG_FLAG_REUSE_EPI   = (1u << 1)
} litenpu_gemm_pkg_flag_t;

typedef struct {
    uint32_t                 m;                    /* Logical rows (M >= 1) */
    uint32_t                 k;                    /* Logical inner dimension (K >= 1) */
    uint32_t                 n;                    /* Logical output columns (N >= 1) */
    uint8_t                  in_dtype;             /* LITENPU_DTYPE_INT8 or UINT8 */
    uint8_t                  w_dtype;              /* LITENPU_DTYPE_INT8, INT4, or UINT4 */
    uint8_t                  out_dtype;            /* LITENPU_DTYPE_INT8, UINT8, or INT32 */
    uint8_t                  use_onchip_in;        /* 0 = DDR input; 1 = stage input to ONCHIP if supported & fits */
    uint16_t                 group_size;           /* 0 (none) or 32/64/128 for 4-bit group quantization */
    uint8_t                  tile_blocked_out;     /* 0 = row-major (must be 0 for INT32 output) */
    uint8_t                  asym_w_zp;            /* 0/1 asymmetric weight zero-point flag */
    uint8_t                  has_external_weights; /* 1 = omit inline weight bytes from CONSTANTS (external/shared BO) */
    uint8_t                  flags;                /* Bitmask of `litenpu_gemm_pkg_flag_t` */
    uint8_t                  reserved0[2];         /* Reserved (must be zero) */
    int32_t                  out_zp;               /* Output zero-point (INT8/UINT8 output only) */
    int32_t                  clamp_min;            /* Output clamp min (INT8/UINT8 output only) */
    int32_t                  clamp_max;            /* Output clamp max (INT8/UINT8 output only) */
    uint32_t                 max_k_chunk;          /* Optional K-chunk cap in elements (0 = default 65536) */
    const void              *weights_data;         /* Optional inline packed hardware weights (NULL => zero/external) */
    size_t                   weights_bytes;        /* Weight buffer byte length (0 => derived when NULL/external) */
    const void              *epi_data;             /* Optional inline epilogue records (must be NULL for INT32 output) */
    size_t                   epi_bytes;            /* Epilogue byte length (must be 0 for INT32 output) */
    const litenpu_hw_info_t *hw_info;              /* Required target hardware geometry & capabilities */
} litenpu_gemm_pkg_spec_t;

LITENPU_API void        litenpu_gemm_pkg_spec_init_default(litenpu_gemm_pkg_spec_t *spec);
LITENPU_API int         litenpu_gemm_build_pkg(
    const litenpu_gemm_pkg_spec_t *spec,
    void                          *out_buf,
    size_t                         out_cap,
    size_t                        *out_size_required);

/* Monitoring Public APIs ----------------------------------------------------------------------- */

#include "litenpu_monitor.h"

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_H */
