/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Standalone pure-C99 parser and validator for LiteNPU Stage 3A
 * `com.microsoft::EPContext` binary payload envelopes (L4.2 / A5.3).
 *
 * Strict boundary contract (ADR-0020):
 *   - Depends ONLY on adapter-local `_ep_context_gen.h`, standard C99 headers,
 *     and public `litenpu.h` (for `litenpu_hw_info_t`).
 *   - ZERO ONNX Runtime headers (`onnxruntime_c_api.h` / `onnxruntime_ep_c_api.h`).
 *   - ZERO `driver/include/internal/`, ZERO kernel/UAPI headers, ZERO JSON libs.
 *   - Zero heap allocation (all output lives in caller-provided structs with
 *     zero-copy slices referencing the caller's envelope buffer).
 *   - Freestanding pure-C99 IEEE 802.3 CRC32 and FIPS 180-4 SHA-256.
 *
 * Canonical v1 sub-TLV wire layout (byte-exact with `adapters/onnxruntime/ep_context.py`):
 *   - TLV_HW_FINGERPRINT (tag=1, v1, REQUIRED):
 *       hw_fingerprint_header (64B)
 *       hw_arch_str[hw_arch_str_bytes]
 *   - TLV_IO_DESC (tag=2, v1, REQUIRED):
 *       io_desc_header (8B)
 *       io_count x (io_desc_entry (64B) + name[name_bytes])
 *   - TLV_VARIANT_TABLE (tag=3, v1, REQUIRED):
 *       variant_table_header (24B)
 *       out_map_entry[out_map_count] (20B each)
 *       shard_in_offsets[shard_in_offset_count] (uint32_t LE)
 *       shard_in_indices[shard_in_index_count] (uint32_t LE)
 *       shard_out_offsets[shard_out_offset_count] (uint32_t LE)
 *       variant_count x (variant_entry (80B) + sidecar_path[sidecar_path_bytes])
 *   - TLV_V6_PKG_BLOB (tag=4, v1, REQUIRED when embedded; repeatable per blob_index):
 *       v6_pkg_blob_header (48B)
 *       v6_pkg_bytes[pkg_byte_length]
 *   - TLV_WRAPPER_FUSION (tag=5, v1; optional, G-04 contract):
 *       wrapper_fusion_header (40B)
 *       [if HAS_IN_BIAS]    in_bias_name[in_bias_name_bytes]
 *                           + in_bias_f32[in_bias_elem_count] (uint32_t LE)
 *       [if HAS_OUT_SCALES] out_scales[num_outputs] (uint32_t IEEE-754 f32 bits LE)
 *       [if HAS_OUT_CASTS]  out_casts[num_outputs] (int16_t LE)
 *       [if HAS_OUT_BIAS]   out_bias_order[num_outputs] (uint8_t)
 *                           + out_bias_count x (
 *                               wrapper_out_bias_header (16B)
 *                               + bias_name[name_bytes]
 *                               + bias_data[data_bytes])
 *   - TLV_PARTITION_META (tag=6, v1; optional):
 *       partition_meta_header (24B)
 *       partition_name[partition_name_bytes]
 *       onnx_model_filename[onnx_model_filename_bytes]
 *       ep_sdk_version[ep_sdk_version_bytes]
 *       notes[notes_bytes]
 */

#ifndef LITENPU_ADAPTERS_ORT_EP_CONTEXT_H
#define LITENPU_ADAPTERS_ORT_EP_CONTEXT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "_ep_context_gen.h"
#include "litenpu.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Parsed Envelope & TLV Structures (Caller-Allocated, Zero-Copy Slices) ------------------------ */

typedef struct {
    uint16_t format_version;
    uint16_t header_bytes;
    uint32_t flags;
    uint64_t total_bytes;
    uint64_t body_bytes;
    uint32_t payload_crc32;
    uint16_t tlv_count;
    uint16_t variant_count;
    uint16_t io_count;
    uint16_t blob_count;
    uint32_t hw_config_id;
    uint32_t required_features_lo;
    uint32_t required_features_hi;
    uint8_t  payload_sha256[LP_EPC_SHA256_BYTES];
    uint32_t header_crc32;
} litenpu_epc_envelope_header_t;

typedef struct {
    uint32_t    hw_config_id;
    uint32_t    hw_abi_version;
    uint32_t    pkg_abi_version;
    uint32_t    tile_m;
    uint32_t    tile_n;
    uint32_t    tile_k;
    uint32_t    simd_k;
    uint32_t    lanes_n;
    uint32_t    dma_bus_width;
    uint32_t    num_engines;
    uint64_t    onchip_arena_bytes;
    uint32_t    required_features_lo;
    uint32_t    required_features_hi;
    uint32_t    dtype_mask;
    const char *hw_arch_str;       /* Non-NUL-terminated slice into envelope (or NULL) */
    uint16_t    hw_arch_str_bytes;
} litenpu_epc_hw_fingerprint_t;

typedef struct {
    uint16_t    io_index;
    uint16_t    paired_io_index;
    uint8_t     direction;         /* LP_EPC_IO_DIR_* */
    uint8_t     litenpu_dtype;
    uint8_t     onnx_elem_type;
    uint8_t     rank;
    uint8_t     layout;            /* LP_EPC_IO_LAYOUT_* */
    uint8_t     flags;             /* LP_EPC_IO_FLAG_* */
    uint16_t    name_bytes;
    int64_t     dims[LP_EPC_MAX_TENSOR_DIMS];
    const char *name;              /* Non-NUL-terminated slice into envelope (or NULL) */
} litenpu_epc_io_desc_t;

typedef struct {
    uint32_t out_idx;
    uint32_t mode;                 /* LP_EPC_OUT_MAP_MODE_* */
    uint32_t axis;
    uint32_t slice_offset;
    uint32_t slice_length;
} litenpu_epc_out_map_entry_t;

typedef struct {
    uint16_t       variant_count;
    uint16_t       num_shards;
    uint16_t       num_m_tiers;
    uint16_t       out_map_count;
    uint8_t        parallel_mode;      /* LP_EPC_PARALLEL_MODE_* */
    uint8_t        fallback_policy;    /* LP_EPC_FALLBACK_POLICY_* */
    uint8_t        strip_batch_enable;
    uint32_t       batch_split_max_chunk;
    uint16_t       shard_in_offset_count;
    uint16_t       shard_in_index_count;
    uint16_t       shard_out_offset_count;
    const uint8_t *out_map_raw;
    const uint8_t *shard_in_offsets_raw;
    const uint8_t *shard_in_indices_raw;
    const uint8_t *shard_out_offsets_raw;
} litenpu_epc_variant_table_t;

typedef struct {
    uint16_t    variant_index;
    uint16_t    role;              /* LP_EPC_VARIANT_ROLE_* */
    uint16_t    shard_index;
    uint16_t    shard_count;
    uint32_t    m_val;
    uint32_t    flags;             /* LP_EPC_VARIANT_FLAG_* */
    uint16_t    blob_index;
    uint16_t    sidecar_path_bytes;
    uint32_t    pkg_crc32;
    uint64_t    pkg_byte_offset;
    uint64_t    pkg_byte_length;
    uint8_t     pkg_sha256[LP_EPC_SHA256_BYTES];
    uint32_t    required_features_lo;
    const char *sidecar_path;      /* Non-NUL-terminated slice into envelope (or NULL) */
    uint64_t    resolved_blob_offset; /* Envelope byte offset of raw v6 pkg when embedded */
} litenpu_epc_variant_t;

typedef struct {
    bool           present;
    uint16_t       blob_index;
    uint32_t       pkg_crc32;
    uint64_t       pkg_byte_length;
    uint8_t        pkg_sha256[LP_EPC_SHA256_BYTES];
    uint64_t       data_offset;    /* Envelope byte offset of raw v6 pkg bytes */
    const uint8_t *data_ptr;       /* Slice into caller envelope buffer */
} litenpu_epc_blob_t;

typedef struct {
    uint16_t       output_index;
    uint8_t        bias_order;     /* LP_EPC_WRAPPER_OUT_BIAS_ORDER_* */
    uint8_t        elem_dtype;     /* LP_EPC_ONNX_DTYPE_FLOAT / FLOAT16 */
    uint32_t       elem_count;
    uint32_t       data_bytes;
    uint16_t       name_bytes;
    const uint8_t *data_ptr;
    const char    *name;
} litenpu_epc_wrapper_out_bias_t;

typedef struct {
    uint16_t       fusion_version;
    uint16_t       num_outputs;
    int16_t        in_cast;
    int16_t        out_cast;
    uint8_t        in_norm_mode;
    uint8_t        out_denorm_mode;
    uint16_t       flags;          /* LP_EPC_WRAPPER_FLAG_* */
    uint32_t       in_norm_eps_bits;
    uint32_t       in_scale_bits;
    uint32_t       out_scale_bits;
    uint32_t       in_bias_elem_count;
    uint16_t       in_bias_name_bytes;
    uint16_t       out_bias_count;
    const char    *in_bias_name;
    const uint8_t *in_bias_data_raw;
    const uint8_t *out_scales_raw;
    const uint8_t *out_casts_raw;
    const uint8_t *out_bias_order_raw;
    const uint8_t *out_biases_raw;
    size_t         out_biases_bytes;
} litenpu_epc_wrapper_fusion_t;

typedef struct {
    uint64_t    max_size;
    uint32_t    flags;             /* LP_EPC_PART_META_FLAG_* */
    uint16_t    partition_name_bytes;
    uint16_t    onnx_model_filename_bytes;
    uint16_t    ep_sdk_version_bytes;
    uint16_t    notes_bytes;
    const char *partition_name;
    const char *onnx_model_filename;
    const char *ep_sdk_version;
    const char *notes;
} litenpu_epc_partition_meta_t;

typedef struct {
    bool                          valid;
    const uint8_t                *envelope_buf;
    size_t                        envelope_len;
    litenpu_epc_envelope_header_t header;
    litenpu_epc_hw_fingerprint_t  hw_fp;
    uint16_t                      io_count;
    litenpu_epc_io_desc_t         ios[LP_EPC_MAX_IOS];
    litenpu_epc_variant_table_t   variant_table;
    litenpu_epc_variant_t         variants[LP_EPC_MAX_VARIANTS];
    uint16_t                      blob_count;
    litenpu_epc_blob_t            blobs[LP_EPC_MAX_BLOBS];
    bool                          has_wrapper_fusion;
    litenpu_epc_wrapper_fusion_t  wrapper_fusion;
    bool                          has_partition_meta;
    litenpu_epc_partition_meta_t  partition_meta;
    uint16_t                      unknown_optional_tlv_count;
} litenpu_epc_parsed_t;

/* Public Standalone C99 API -------------------------------------------------------------------- */

/*
 * Parse and fully validate a binary LiteNPU EPContext payload envelope.
 *
 * Performs overflow-safe bounds, magic, version, header/payload CRC32,
 * payload SHA-256, TLV alignment/padding/duplicate/required checks, IO
 * descriptors, variant table, sidecar path security, embedded v6 package
 * magic/ABI/size/CRC32/SHA-256 checks, optional G-04 wrapper fusion and
 * partition metadata checks, and optional hardware fingerprint verification
 * when `expected_hw != NULL`.
 *
 * Returns `LP_EPC_OK` (0) on success or a negative `LP_EPC_ERR_*` code.
 * Slices inside `*out` point into `buf`, which must outlive `*out`.
 */
int litenpu_epc_parse_and_validate(
    const void                         *buf,
    size_t                              buf_len,
    const litenpu_epc_hw_fingerprint_t *expected_hw,
    litenpu_epc_parsed_t               *out);

/*
 * Validate a relative POSIX sidecar path (used for `embed_mode=0`
 * `ep_cache_context`, variant sidecar paths, and `onnx_model_filename`).
 *
 * Rejects NULL, empty, outer whitespace, length > `LP_EPC_MAX_REL_PATH_BYTES`,
 * leading `/` or `~`, trailing `/`, `//`, `\` backslashes, `:` drive/URI
 * colons, NUL or ASCII control bytes, and `.` or `..` path components.
 */
int litenpu_epc_validate_sidecar_relpath(const char *path, size_t path_len);

/*
 * Verify a parsed envelope's hardware fingerprint against available/expected
 * target hardware capabilities.
 *
 * Exact-matches non-zero `hw_config_id` (when both sides are non-zero),
 * `hw_abi_version`, `pkg_abi_version`, and geometry (`tile_m/n/k`, `simd_k`,
 * `lanes_n`, `dma_bus_width`); checks capability supersets
 * (`required_features_lo/hi`, `dtype_mask`, `num_engines`,
 * `onchip_arena_bytes`). Returns `LP_EPC_OK` or `LP_EPC_ERR_HW_MISMATCH`.
 */
int litenpu_epc_verify_hw_fingerprint(
    const litenpu_epc_parsed_t         *parsed,
    const litenpu_epc_hw_fingerprint_t *expected_hw);

/*
 * Verify a parsed envelope against a public runtime `litenpu_hw_info_t`
 * record returned by `litenpu_get_hw_info()` (zero internal driver headers).
 */
int litenpu_epc_verify_hw_info(
    const litenpu_epc_parsed_t *parsed,
    const litenpu_hw_info_t    *hw_info);

/*
 * Retrieve a zero-copy pointer and byte length to an embedded v6 `.pkg.bin`
 * blob for `variant_index`. Returns `LP_EPC_ERR_BAD_VARIANT` if the variant
 * is out of range or uses an external sidecar path.
 */
int litenpu_epc_get_variant_blob(
    const litenpu_epc_parsed_t *parsed,
    uint16_t                    variant_index,
    const uint8_t             **out_pkg_data,
    size_t                     *out_pkg_len);

/* Safe accessors for validated variable-length arrays inside `parsed` -------------------------- */

int litenpu_epc_get_out_map_entry(
    const litenpu_epc_parsed_t  *parsed,
    uint16_t                     index,
    litenpu_epc_out_map_entry_t *out_entry);

int litenpu_epc_get_shard_in_offset(
    const litenpu_epc_parsed_t *parsed,
    uint16_t                    index,
    uint32_t                   *out_val);

int litenpu_epc_get_shard_in_index(
    const litenpu_epc_parsed_t *parsed,
    uint16_t                    index,
    uint32_t                   *out_val);

int litenpu_epc_get_shard_out_offset(
    const litenpu_epc_parsed_t *parsed,
    uint16_t                    index,
    uint32_t                   *out_val);

int litenpu_epc_get_wrapper_out_scale_bits(
    const litenpu_epc_parsed_t *parsed,
    uint16_t                    output_index,
    uint32_t                   *out_bits);

int litenpu_epc_get_wrapper_out_cast(
    const litenpu_epc_parsed_t *parsed,
    uint16_t                    output_index,
    int16_t                    *out_cast);

int litenpu_epc_get_wrapper_out_bias_order(
    const litenpu_epc_parsed_t *parsed,
    uint16_t                    output_index,
    uint8_t                    *out_order);

int litenpu_epc_get_wrapper_out_bias(
    const litenpu_epc_parsed_t     *parsed,
    uint16_t                        bias_index,
    litenpu_epc_wrapper_out_bias_t *out_bias);

/* Freestanding Pure-C99 Integrity & Diagnostic Utilities --------------------------------------- */

/* IEEE 802.3 CRC32 (bit-exact with Python `zlib.crc32`). */
uint32_t litenpu_epc_crc32(const void *data, size_t len);

/* FIPS 180-4 SHA-256 (bit-exact with Python `hashlib.sha256`). */
void litenpu_epc_sha256(
    const void *data,
    size_t      len,
    uint8_t     out_digest[LP_EPC_SHA256_BYTES]);

/* Human-readable constant name for `LP_EPC_*` status codes. */
const char *litenpu_epc_status_str(int status);

#ifdef __cplusplus
}
#endif

#endif /* LITENPU_ADAPTERS_ORT_EP_CONTEXT_H */
