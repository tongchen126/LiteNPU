/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Phase 2 public C API/ABI snapshot check for the standalone `litenpu.h` header.
 * Compiled with only the public include directory; must not require internal headers.
 */

#include <stddef.h>
#include <stdint.h>

#include "litenpu.h"

/* Portable static assertion: C11/C++17 native, C99 unique-typedef fallback. */
#if defined(__cplusplus)
#define LITENPU_P2_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#define LITENPU_P2_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#else
#define LITENPU_P2_CAT_(a, b) a##b
#define LITENPU_P2_CAT(a, b) LITENPU_P2_CAT_(a, b)
#define LITENPU_P2_STATIC_ASSERT(cond, msg) \
    typedef char LITENPU_P2_CAT(litenpu_p2_static_assert_, __LINE__)[(cond) ? 1 : -1]
#endif

/* Public macro constants */
LITENPU_P2_STATIC_ASSERT(LITENPU_DRV_VERSION == 0x00050000u, "driver version");
LITENPU_P2_STATIC_ASSERT(LITENPU_MAX_CORES == 8u, "max cores");
LITENPU_P2_STATIC_ASSERT(LITENPU_TENSOR_MAX_DIMS == 6u, "tensor max dims");

LITENPU_P2_STATIC_ASSERT(LITENPU_FEAT_CORE_BASE == 0x00u, "feature core_base");
LITENPU_P2_STATIC_ASSERT(LITENPU_FEAT_POINTWISE == (1u << 0), "feature pointwise");
LITENPU_P2_STATIC_ASSERT(LITENPU_FEAT_SPATIAL2D == (1u << 1), "feature spatial2d");
LITENPU_P2_STATIC_ASSERT(LITENPU_FEAT_TRANSFORMER == (1u << 2), "feature transformer");
LITENPU_P2_STATIC_ASSERT(LITENPU_FEAT_LOWBIT == (1u << 3), "feature lowbit");
LITENPU_P2_STATIC_ASSERT(LITENPU_FEAT_CNN == 0x03u, "feature CNN");
LITENPU_P2_STATIC_ASSERT(LITENPU_FEAT_SEQ_TF == 0x05u, "feature SEQ_TF");
LITENPU_P2_STATIC_ASSERT(LITENPU_FEAT_VIT == 0x07u, "feature VIT");
LITENPU_P2_STATIC_ASSERT(LITENPU_FEAT_FULL == 0x0Fu, "feature FULL");

LITENPU_P2_STATIC_ASSERT(LITENPU_OK == 0, "ok code");
LITENPU_P2_STATIC_ASSERT(LITENPU_ERR_NULL_PTR == -1, "err null ptr");
LITENPU_P2_STATIC_ASSERT(LITENPU_ERR_BAD_MAGIC == -3, "err bad magic");
LITENPU_P2_STATIC_ASSERT(LITENPU_ERR_BAD_ABI == -4, "err bad abi");
LITENPU_P2_STATIC_ASSERT(LITENPU_ERR_CRC_MISMATCH == -6, "err crc mismatch");
LITENPU_P2_STATIC_ASSERT(LITENPU_ERR_HW_CAPS_MISMATCH == -8, "err hw caps mismatch");
LITENPU_P2_STATIC_ASSERT(LITENPU_ERR_INVALID_ARG == -19, "err invalid arg");
LITENPU_P2_STATIC_ASSERT(LITENPU_ERR_CORE_RESET == -25, "err core reset");
LITENPU_P2_STATIC_ASSERT(LITENPU_POLL_PENDING == 0, "poll pending");
LITENPU_P2_STATIC_ASSERT(LITENPU_POLL_DONE == 1, "poll done");
LITENPU_P2_STATIC_ASSERT(LITENPU_CORE_ANY == 0xFFFFFFFFu, "core any");
LITENPU_P2_STATIC_ASSERT(LITENPU_SYNC_TO_DEV == (1u << 0), "sync to dev");
LITENPU_P2_STATIC_ASSERT(LITENPU_SYNC_FROM_DEV == (1u << 1), "sync from dev");
LITENPU_P2_STATIC_ASSERT(LITENPU_BATCH_FLAG_DMA_COHERENT_IO == (1u << 0), "batch coherent io");
LITENPU_P2_STATIC_ASSERT(LITENPU_BATCH_FLAG_SPREAD == (1u << 1), "batch spread");
LITENPU_P2_STATIC_ASSERT(LITENPU_BATCH_FLAG_GROUP_WAIT == (1u << 2), "batch group wait");

/* LITENPU_1.1 public BO flags & capability constants (ADR-0016) */
LITENPU_P2_STATIC_ASSERT(LITENPU_BO_FLAG_DEVICE_ONLY == (1u << 8), "bo flag device only");
LITENPU_P2_STATIC_ASSERT(LITENPU_BO_IMPORT_FLAG_WRITE == (1u << 16), "bo import flag write");
LITENPU_P2_STATIC_ASSERT(LITENPU_BO_ALLOC_CAPS_ABI_VERSION == 1u, "bo alloc caps abi version");
LITENPU_P2_STATIC_ASSERT(LITENPU_BO_CAP_HOST_VISIBLE == (1u << 0), "bo cap host visible");
LITENPU_P2_STATIC_ASSERT(LITENPU_BO_CAP_DEVICE_ONLY == (1u << 1), "bo cap device only");
LITENPU_P2_STATIC_ASSERT(LITENPU_BO_CAP_SUBVIEW == (1u << 2), "bo cap subview");
LITENPU_P2_STATIC_ASSERT(LITENPU_BO_CAP_BO_RW == (1u << 3), "bo cap bo rw");
LITENPU_P2_STATIC_ASSERT(LITENPU_BO_CAP_IMPORT_USERPTR == (1u << 4), "bo cap import userptr");
LITENPU_P2_STATIC_ASSERT(LITENPU_BO_CAP_DEVICE_ONLY_DIRECT_IO == (1u << 5), "bo cap device only direct io");

LITENPU_P2_STATIC_ASSERT((int)LITENPU_DTYPE_INT8 == 0x01, "dtype int8");
LITENPU_P2_STATIC_ASSERT((int)LITENPU_DTYPE_UINT8 == 0x02, "dtype uint8");
LITENPU_P2_STATIC_ASSERT((int)LITENPU_DTYPE_INT16 == 0x03, "dtype int16");
LITENPU_P2_STATIC_ASSERT((int)LITENPU_DTYPE_INT32 == 0x04, "dtype int32");
LITENPU_P2_STATIC_ASSERT((int)LITENPU_DTYPE_INT4 == 0x05, "dtype int4");
LITENPU_P2_STATIC_ASSERT((int)LITENPU_DTYPE_UINT4 == 0x06, "dtype uint4");
LITENPU_P2_STATIC_ASSERT((int)LITENPU_DTYPE_FP16 == 0x07, "dtype fp16");
LITENPU_P2_STATIC_ASSERT((int)LITENPU_DTYPE_BF16 == 0x08, "dtype bf16");
LITENPU_P2_STATIC_ASSERT((int)LITENPU_DTYPE_FP32 == 0x09, "dtype fp32");
LITENPU_P2_STATIC_ASSERT((int)LITENPU_IO_DIR_INPUT == 0, "io dir input");
LITENPU_P2_STATIC_ASSERT((int)LITENPU_IO_DIR_OUTPUT == 1, "io dir output");
LITENPU_P2_STATIC_ASSERT((int)LITENPU_IO_DIR_STATE_INOUT == 2, "io dir state inout");
LITENPU_P2_STATIC_ASSERT(LITENPU_IO_LAYOUT_RAW == 0u, "layout raw");
LITENPU_P2_STATIC_ASSERT(LITENPU_IO_LAYOUT_NCHW == 1u, "layout nchw");
LITENPU_P2_STATIC_ASSERT(LITENPU_IO_LAYOUT_NCL == 2u, "layout ncl");
LITENPU_P2_STATIC_ASSERT(LITENPU_IO_LAYOUT_NHWC == 3u, "layout nhwc");
LITENPU_P2_STATIC_ASSERT(LITENPU_IO_LAYOUT_LOGICAL == 4u, "layout logical");
LITENPU_P2_STATIC_ASSERT(LITENPU_IO_PREPACK_NONE == 0u, "prepack none");
LITENPU_P2_STATIC_ASSERT(LITENPU_IO_PREPACK_CH_PAD_NHWC == 1u, "prepack ch pad nhwc");
LITENPU_P2_STATIC_ASSERT((int)LITENPU_BO_RAW == 0, "bo raw");
LITENPU_P2_STATIC_ASSERT((int)LITENPU_BO_WEIGHTS == 1, "bo weights");
LITENPU_P2_STATIC_ASSERT((int)LITENPU_BO_SCRATCH == 2, "bo scratch");
LITENPU_P2_STATIC_ASSERT((int)LITENPU_BO_INPUT == 3, "bo input");
LITENPU_P2_STATIC_ASSERT((int)LITENPU_BO_OUTPUT == 4, "bo output");
LITENPU_P2_STATIC_ASSERT((int)LITENPU_FALLBACK_AUTO_CPU == 0, "fallback auto");
LITENPU_P2_STATIC_ASSERT((int)LITENPU_FALLBACK_DISABLED == 1, "fallback disabled");
LITENPU_P2_STATIC_ASSERT((int)LITENPU_FALLBACK_FORCE_CPU == 2, "fallback force cpu");

/* Public struct sizes and key offsets (LP64 host snapshot) */
LITENPU_P2_STATIC_ASSERT(sizeof(litenpu_device_pool_reserved_t) == 184u, "device pool reserved size");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_pool_reserved_t, _reserved_ptr0) == 0u, "pool ptr0");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_pool_reserved_t, _reserved_sz0) == 8u, "pool sz0");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_pool_reserved_t, _reserved_ptrs) == 48u, "pool ptrs");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_pool_reserved_t, _reserved_u64s) == 112u, "pool u64s");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_pool_reserved_t, _reserved_u8) == 176u, "pool u8");

LITENPU_P2_STATIC_ASSERT(sizeof(litenpu_device_hooks_reserved_t) == 56u, "device hooks reserved size");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_hooks_reserved_t, _reserved_ctx) == 0u, "hooks ctx");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_hooks_reserved_t, _reserved_fn5) == 48u, "hooks fn5");

LITENPU_P2_STATIC_ASSERT(sizeof(litenpu_device_cfg_t) == 272u, "device cfg size");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_cfg_t, _reserved_ring_order) == 0u, "dcfg ring order");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_cfg_t, enable_irqs) == 1u, "dcfg enable_irqs");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_cfg_t, default_timeout_ms) == 8u, "dcfg default_timeout_ms");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_cfg_t, watchdog_stall_ms) == 12u, "dcfg watchdog_stall_ms");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_cfg_t, backend_cfg) == 24u, "dcfg backend_cfg");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_cfg_t, _reserved_pools) == 32u, "dcfg reserved_pools");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_cfg_t, _reserved_hooks) == 216u, "dcfg reserved_hooks");

LITENPU_P2_STATIC_ASSERT(sizeof(litenpu_device_info_t) == 112u, "device info size");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_info_t, abi_version) == 0u, "dinfo abi_version");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_info_t, feature_mask) == 36u, "dinfo feature_mask");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_info_t, mem_is_device_local) == 48u, "dinfo mem_is_device_local");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_info_t, address_bits) == 49u, "dinfo address_bits");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_info_t, reserved) == 50u, "dinfo reserved");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_info_t, mem_total_bytes) == 56u, "dinfo mem_total_bytes");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_info_t, onchip_total_bytes) == 72u, "dinfo onchip_total_bytes");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_info_t, name) == 80u, "dinfo name");

LITENPU_P2_STATIC_ASSERT(sizeof(litenpu_device_stats_t) == 120u, "device stats size");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_stats_t, watchdog_resets) == 4u, "dstats watchdog_resets");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_stats_t, submitted_jobs) == 8u, "dstats submitted_jobs");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_stats_t, failed_jobs) == 24u, "dstats failed_jobs");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_stats_t, active_jobs) == 32u, "dstats active_jobs");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_stats_t, total_hw_cycles) == 40u, "dstats total_hw_cycles");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_device_stats_t, per_core_completed) == 56u, "dstats per_core_completed");

LITENPU_P2_STATIC_ASSERT(sizeof(litenpu_bo_alloc_caps_t) == 64u, "bo alloc caps size");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_bo_alloc_caps_t, abi_version) == 0u, "bcaps abi_version");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_bo_alloc_caps_t, struct_size) == 4u, "bcaps struct_size");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_bo_alloc_caps_t, caps) == 8u, "bcaps caps");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_bo_alloc_caps_t, supported_alloc_flags) == 12u, "bcaps alloc_flags");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_bo_alloc_caps_t, supported_import_flags) == 16u, "bcaps import_flags");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_bo_alloc_caps_t, min_align_bytes) == 20u, "bcaps min_align");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_bo_alloc_caps_t, userptr_align_bytes) == 24u, "bcaps userptr_align");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_bo_alloc_caps_t, mem_is_device_local) == 28u, "bcaps mem_local");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_bo_alloc_caps_t, max_alloc_bytes) == 32u, "bcaps max_alloc");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_bo_alloc_caps_t, reserved) == 40u, "bcaps reserved");

LITENPU_P2_STATIC_ASSERT(sizeof(litenpu_model_cfg_t) == 16u, "model cfg size");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_model_cfg_t, fallback_policy) == 0u, "mcfg fallback_policy");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_model_cfg_t, _reserved_core) == 4u, "mcfg reserved_core");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_model_cfg_t, timeout_ms) == 8u, "mcfg timeout_ms");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_model_cfg_t, enable_hw_baking) == 12u, "mcfg enable_hw_baking");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_model_cfg_t, copy_pkg_blob) == 13u, "mcfg copy_pkg_blob");

LITENPU_P2_STATIC_ASSERT(sizeof(litenpu_model_info_t) == 32u, "model info size");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_model_info_t, num_layers) == 0u, "minfo num_layers");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_model_info_t, required_features) == 4u, "minfo required_features");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_model_info_t, total_arena_bytes) == 8u, "minfo total_arena_bytes");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_model_info_t, onchip_arena_bytes) == 16u, "minfo onchip_arena_bytes");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_model_info_t, num_inputs) == 24u, "minfo num_inputs");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_model_info_t, num_outputs) == 28u, "minfo num_outputs");

LITENPU_P2_STATIC_ASSERT(sizeof(litenpu_io_info_t) == 64u, "io info size");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_io_info_t, direction) == 0u, "io direction");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_io_info_t, dtype) == 1u, "io dtype");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_io_info_t, zp) == 2u, "io zp");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_io_info_t, ndim) == 3u, "io ndim");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_io_info_t, arena_offset) == 4u, "io arena_offset");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_io_info_t, byte_size) == 8u, "io byte_size");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_io_info_t, row_stride_bytes) == 12u, "io row_stride_bytes");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_io_info_t, scale) == 16u, "io scale");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_io_info_t, shape) == 20u, "io shape");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_io_info_t, name) == 36u, "io name");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_io_info_t, layout) == 61u, "io layout");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_io_info_t, prepack_kind) == 62u, "io prepack_kind");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_io_info_t, prepack_pad_value) == 63u, "io prepack_pad_value");

LITENPU_P2_STATIC_ASSERT(sizeof(litenpu_session_cfg_t) == 72u, "session cfg size");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_session_cfg_t, override_runner_cfg) == 0u, "scfg override_runner_cfg");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_session_cfg_t, fallback_policy) == 4u, "scfg fallback_policy");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_session_cfg_t, _reserved_core) == 8u, "scfg reserved_core");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_session_cfg_t, timeout_ms) == 12u, "scfg timeout_ms");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_session_cfg_t, enable_hw_baking) == 16u, "scfg enable_hw_baking");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_session_cfg_t, thread_safe) == 17u, "scfg thread_safe");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_session_cfg_t, enable_shape_cache) == 18u, "scfg enable_shape_cache");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_session_cfg_t, _reserved_arena_buf) == 24u, "scfg reserved_arena_buf");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_session_cfg_t, _reserved_arena_bytes) == 32u, "scfg reserved_arena_bytes");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_session_cfg_t, _reserved_buf1) == 40u, "scfg reserved_buf1");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_session_cfg_t, _reserved_u32) == 48u, "scfg reserved_u32");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_session_cfg_t, _reserved_staging_buf) == 56u, "scfg reserved_staging_buf");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_session_cfg_t, _reserved_staging_bytes) == 64u, "scfg reserved_staging_bytes");

LITENPU_P2_STATIC_ASSERT(sizeof(litenpu_tensor_view_t) == 144u, "tensor view size");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_tensor_view_t, data) == 0u, "tview data");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_tensor_view_t, _reserved_hw0) == 8u, "tview reserved_hw0");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_tensor_view_t, bo) == 16u, "tview bo");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_tensor_view_t, bo_offset) == 24u, "tview bo_offset");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_tensor_view_t, dtype) == 32u, "tview dtype");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_tensor_view_t, layout) == 33u, "tview layout");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_tensor_view_t, ndim) == 36u, "tview ndim");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_tensor_view_t, shape) == 40u, "tview shape");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_tensor_view_t, byte_strides) == 88u, "tview byte_strides");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_tensor_view_t, scale) == 136u, "tview scale");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_tensor_view_t, zero_point) == 140u, "tview zero_point");

LITENPU_P2_STATIC_ASSERT(sizeof(litenpu_async_handle_t) == 32u, "async handle size");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_async_handle_t, handle_id) == 0u, "async handle_id");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_async_handle_t, reserved) == 8u, "async reserved");

LITENPU_P2_STATIC_ASSERT(sizeof(litenpu_batch_item_t) == 32u, "batch item size");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_batch_item_t, inputs) == 0u, "batch inputs");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_batch_item_t, num_in) == 8u, "batch num_in");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_batch_item_t, outputs) == 16u, "batch outputs");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_batch_item_t, num_out) == 24u, "batch num_out");

LITENPU_P2_STATIC_ASSERT(sizeof(litenpu_parallel_item_t) == 40u, "parallel item size");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_parallel_item_t, ctx) == 0u, "parallel ctx");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_parallel_item_t, inputs) == 8u, "parallel inputs");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_parallel_item_t, num_in) == 16u, "parallel num_in");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_parallel_item_t, outputs) == 24u, "parallel outputs");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_parallel_item_t, num_out) == 32u, "parallel num_out");

LITENPU_P2_STATIC_ASSERT(sizeof(litenpu_run_stats_t) == 56u, "run stats size");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_run_stats_t, elapsed_us) == 0u, "stats elapsed_us");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_run_stats_t, hw_cycles) == 8u, "stats hw_cycles");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_run_stats_t, stall_cycles) == 16u, "stats stall_cycles");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_run_stats_t, logical_ops) == 24u, "stats logical_ops");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_run_stats_t, padded_ops) == 32u, "stats padded_ops");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_run_stats_t, total_layers) == 40u, "stats total_layers");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_run_stats_t, hw_layers) == 44u, "stats hw_layers");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_run_stats_t, cpu_fallback_layers) == 48u, "stats cpu_fallback_layers");
LITENPU_P2_STATIC_ASSERT(offsetof(litenpu_run_stats_t, gops_x100) == 52u, "stats gops_x100");

int litenpu_phase2_public_abi_ok(void)
{
    /* Opaque public handles remain incomplete/opaque pointers and need no internal header. */
    litenpu_context_t *ctx = NULL;
    litenpu_device_t  *dev = NULL;
    litenpu_bo_t      *bo = NULL;
    litenpu_model_t   *model = NULL;
    litenpu_session_t *session = NULL;
    litenpu_delegate_t *delegate = NULL;

    (void)ctx;
    (void)dev;
    (void)bo;
    (void)model;
    (void)session;
    (void)delegate;
    return (int)LITENPU_DRV_VERSION;
}
