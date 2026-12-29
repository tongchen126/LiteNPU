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
 *   - Includes ONLY `litenpu_ort_ep_context.h` (which pulls `_ep_context_gen.h`,
 *     public `litenpu.h`, and standard C99 headers) plus `<string.h>`.
 *   - ZERO ORT headers, ZERO `driver/include/internal/`, ZERO JSON libs,
 *     ZERO heap allocation, ZERO mutable globals.
 *   - Byte-exact with `adapters/onnxruntime/ep_context.py`.
 */

#include "litenpu_ort_ep_context.h"

#include <string.h>

/* Overflow-Safe Arithmetic & Little-Endian Wire Readers ---------------------------------------- */

static bool epc_add_u64(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a > UINT64_MAX - b) {
        return false;
    }
    *out = a + b;
    return true;
}

static bool epc_add_size(size_t a, size_t b, size_t *out)
{
    if (a > ((size_t)-1) - b) {
        return false;
    }
    *out = a + b;
    return true;
}

static bool epc_mul_size(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > ((size_t)-1) / a) {
        return false;
    }
    *out = a * b;
    return true;
}

static uint16_t epc_rd_u16_le(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static int16_t epc_rd_i16_le(const uint8_t *p)
{
    uint16_t u = epc_rd_u16_le(p);
    if (u <= 0x7FFFu) {
        return (int16_t)u;
    }
    return (int16_t)((int32_t)u - 65536);
}

static uint32_t epc_rd_u32_le(const uint8_t *p)
{
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static int32_t epc_rd_i32_le(const uint8_t *p)
{
    int32_t out = 0;
    uint32_t u = epc_rd_u32_le(p);
    memcpy(&out, &u, sizeof(out));
    return out;
}

static uint64_t epc_rd_u64_le(const uint8_t *p)
{
    return ((uint64_t)epc_rd_u32_le(p)) |
           ((uint64_t)epc_rd_u32_le(p + 4u) << 32);
}

static int64_t epc_rd_i64_le(const uint8_t *p)
{
    int64_t out = 0;
    uint64_t u = epc_rd_u64_le(p);
    memcpy(&out, &u, sizeof(out));
    return out;
}

static bool epc_f32_is_finite(uint32_t bits)
{
    return ((bits >> 23) & 0xFFu) != 0xFFu;
}

static bool epc_f32_is_positive_finite(uint32_t bits)
{
    return ((bits >> 31) == 0u) && epc_f32_is_finite(bits) && ((bits & 0x7FFFFFFFu) != 0u);
}

static bool epc_f16_is_finite(uint16_t bits)
{
    return ((bits >> 10) & 0x1Fu) != 0x1Fu;
}

static bool epc_bytes_have_nul(const uint8_t *p, size_t len)
{
    size_t i;
    for (i = 0u; i < len; ++i) {
        if (p[i] == 0u) {
            return true;
        }
    }
    return false;
}

static bool epc_bytes_all_zero(const uint8_t *p, size_t len)
{
    size_t i;
    uint8_t acc = 0u;
    for (i = 0u; i < len; ++i) {
        acc |= p[i];
    }
    return acc == 0u;
}

static bool epc_ct_memeq(const uint8_t *a, const uint8_t *b, size_t len)
{
    size_t i;
    uint8_t diff = 0u;
    for (i = 0u; i < len; ++i) {
        diff |= (uint8_t)(a[i] ^ b[i]);
    }
    return diff == 0u;
}

/* Freestanding Pure-C99 IEEE 802.3 CRC32 ------------------------------------------------------- */

uint32_t litenpu_epc_crc32(const void *data, size_t len)
{
    static const uint32_t nibble_tbl[16] = {
        0x00000000u, 0x1DB71064u, 0x3B6E20C8u, 0x26D930ACu,
        0x76DC4190u, 0x6B6B51F4u, 0x4DB26158u, 0x5005713Cu,
        0xEDB88320u, 0xF00F9344u, 0xD6D6A3E8u, 0xCB61B38Cu,
        0x9B64C2B0u, 0x86D3D2D4u, 0xA00AE278u, 0xBDBDF21Cu
    };
    const uint8_t *bytes = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    size_t i;

    if (len == 0u || bytes == NULL) {
        return 0u;
    }
    for (i = 0u; i < len; ++i) {
        crc ^= (uint32_t)bytes[i];
        crc = (crc >> 4) ^ nibble_tbl[crc & 0x0Fu];
        crc = (crc >> 4) ^ nibble_tbl[crc & 0x0Fu];
    }
    return crc ^ 0xFFFFFFFFu;
}

/* Freestanding Pure-C99 FIPS 180-4 SHA-256 ----------------------------------------------------- */

static uint32_t epc_rotr32(uint32_t x, unsigned int n)
{
    return (x >> n) | (x << (32u - n));
}

static void epc_sha256_compress(uint32_t state[8], const uint8_t block[64])
{
    static const uint32_t k_tbl[64] = {
        0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u,
        0x3956C25Bu, 0x59F111F1u, 0x923F82A4u, 0xAB1C5ED5u,
        0xD807AA98u, 0x12835B01u, 0x243185BEu, 0x550C7DC3u,
        0x72BE5D74u, 0x80DEB1FEu, 0x9BDC06A7u, 0xC19BF174u,
        0xE49B69C1u, 0xEFBE4786u, 0x0FC19DC6u, 0x240CA1CCu,
        0x2DE92C6Fu, 0x4A7484AAu, 0x5CB0A9DCu, 0x76F988DAu,
        0x983E5152u, 0xA831C66Du, 0xB00327C8u, 0xBF597FC7u,
        0xC6E00BF3u, 0xD5A79147u, 0x06CA6351u, 0x14292967u,
        0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu, 0x53380D13u,
        0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u,
        0xA2BFE8A1u, 0xA81A664Bu, 0xC24B8B70u, 0xC76C51A3u,
        0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u,
        0x19A4C116u, 0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u,
        0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
        0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u,
        0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u, 0xC67178F2u
    };
    uint32_t sched[64];
    uint32_t ha, hb, hc, hd, he, hf, hg, hh;
    size_t i;

    for (i = 0u; i < 16u; ++i) {
        size_t off = i * 4u;
        sched[i] = ((uint32_t)block[off] << 24) |
                   ((uint32_t)block[off + 1u] << 16) |
                   ((uint32_t)block[off + 2u] << 8) |
                   ((uint32_t)block[off + 3u]);
    }
    for (i = 16u; i < 64u; ++i) {
        uint32_t s0 = epc_rotr32(sched[i - 15u], 7u) ^
                      epc_rotr32(sched[i - 15u], 18u) ^
                      (sched[i - 15u] >> 3);
        uint32_t s1 = epc_rotr32(sched[i - 2u], 17u) ^
                      epc_rotr32(sched[i - 2u], 19u) ^
                      (sched[i - 2u] >> 10);
        sched[i] = sched[i - 16u] + s0 + sched[i - 7u] + s1;
    }

    ha = state[0];
    hb = state[1];
    hc = state[2];
    hd = state[3];
    he = state[4];
    hf = state[5];
    hg = state[6];
    hh = state[7];

    for (i = 0u; i < 64u; ++i) {
        uint32_t bsig1 = epc_rotr32(he, 6u) ^ epc_rotr32(he, 11u) ^ epc_rotr32(he, 25u);
        uint32_t ch    = (he & hf) ^ ((~he) & hg);
        uint32_t tmp1  = hh + bsig1 + ch + k_tbl[i] + sched[i];
        uint32_t bsig0 = epc_rotr32(ha, 2u) ^ epc_rotr32(ha, 13u) ^ epc_rotr32(ha, 22u);
        uint32_t maj   = (ha & hb) ^ (ha & hc) ^ (hb & hc);
        uint32_t tmp2  = bsig0 + maj;

        hh = hg;
        hg = hf;
        hf = he;
        he = hd + tmp1;
        hd = hc;
        hc = hb;
        hb = ha;
        ha = tmp1 + tmp2;
    }

    state[0] += ha;
    state[1] += hb;
    state[2] += hc;
    state[3] += hd;
    state[4] += he;
    state[5] += hf;
    state[6] += hg;
    state[7] += hh;
}

void litenpu_epc_sha256(
    const void *data,
    size_t      len,
    uint8_t     out_digest[LP_EPC_SHA256_BYTES])
{
    uint32_t state[8] = {
        0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
        0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
    };
    const uint8_t *bytes = (const uint8_t *)data;
    uint8_t tail[64];
    size_t off = 0u;
    size_t rem;
    uint64_t total_bits;
    size_t i;

    if (out_digest == NULL) {
        return;
    }
    if (bytes == NULL) {
        len = 0u;
    }

    while (len - off >= 64u) {
        epc_sha256_compress(state, bytes + off);
        off += 64u;
    }

    rem = len - off;
    memset(tail, 0, sizeof(tail));
    if (rem > 0u) {
        memcpy(tail, bytes + off, rem);
    }
    tail[rem] = 0x80u;
    if (rem >= 56u) {
        epc_sha256_compress(state, tail);
        memset(tail, 0, sizeof(tail));
    }

    total_bits = ((uint64_t)len) << 3;
    for (i = 0u; i < 8u; ++i) {
        tail[56u + i] = (uint8_t)((total_bits >> (56u - (i * 8u))) & 0xFFu);
    }
    epc_sha256_compress(state, tail);

    for (i = 0u; i < 8u; ++i) {
        out_digest[i * 4u]      = (uint8_t)((state[i] >> 24) & 0xFFu);
        out_digest[i * 4u + 1u] = (uint8_t)((state[i] >> 16) & 0xFFu);
        out_digest[i * 4u + 2u] = (uint8_t)((state[i] >> 8) & 0xFFu);
        out_digest[i * 4u + 3u] = (uint8_t)(state[i] & 0xFFu);
    }
}

/* Status String Formatter ---------------------------------------------------------------------- */

const char *litenpu_epc_status_str(int status)
{
    switch (status) {
    case LP_EPC_OK:                        return "OK";
    case LP_EPC_ERR_NULL_PTR:              return "ERR_NULL_PTR";
    case LP_EPC_ERR_TRUNCATED:             return "ERR_TRUNCATED";
    case LP_EPC_ERR_BAD_MAGIC:             return "ERR_BAD_MAGIC";
    case LP_EPC_ERR_BAD_VERSION:           return "ERR_BAD_VERSION";
    case LP_EPC_ERR_BAD_HEADER:            return "ERR_BAD_HEADER";
    case LP_EPC_ERR_HEADER_CRC:            return "ERR_HEADER_CRC";
    case LP_EPC_ERR_PAYLOAD_CRC:           return "ERR_PAYLOAD_CRC";
    case LP_EPC_ERR_PAYLOAD_SHA256:        return "ERR_PAYLOAD_SHA256";
    case LP_EPC_ERR_BAD_FLAGS:             return "ERR_BAD_FLAGS";
    case LP_EPC_ERR_RESERVED_NONZERO:      return "ERR_RESERVED_NONZERO";
    case LP_EPC_ERR_TLV_BOUNDS:            return "ERR_TLV_BOUNDS";
    case LP_EPC_ERR_TLV_UNKNOWN_REQUIRED:  return "ERR_TLV_UNKNOWN_REQUIRED";
    case LP_EPC_ERR_TLV_DUPLICATE:         return "ERR_TLV_DUPLICATE";
    case LP_EPC_ERR_TLV_MISSING_REQUIRED:  return "ERR_TLV_MISSING_REQUIRED";
    case LP_EPC_ERR_TLV_PADDING_NONZERO:   return "ERR_TLV_PADDING_NONZERO";
    case LP_EPC_ERR_LIMIT_EXCEEDED:        return "ERR_LIMIT_EXCEEDED";
    case LP_EPC_ERR_OVERFLOW:              return "ERR_OVERFLOW";
    case LP_EPC_ERR_INVALID_PATH:          return "ERR_INVALID_PATH";
    case LP_EPC_ERR_BAD_IO_DESC:           return "ERR_BAD_IO_DESC";
    case LP_EPC_ERR_BAD_VARIANT:           return "ERR_BAD_VARIANT";
    case LP_EPC_ERR_BAD_BLOB:              return "ERR_BAD_BLOB";
    case LP_EPC_ERR_BAD_HW_FINGERPRINT:    return "ERR_BAD_HW_FINGERPRINT";
    case LP_EPC_ERR_BAD_WRAPPER_FUSION:    return "ERR_BAD_WRAPPER_FUSION";
    case LP_EPC_ERR_BAD_ATTR:              return "ERR_BAD_ATTR";
    case LP_EPC_ERR_HW_MISMATCH:           return "ERR_HW_MISMATCH";
    default:                               return "UNKNOWN";
    }
}

/* Sidecar Relative Path Security Validation ---------------------------------------------------- */

int litenpu_epc_validate_sidecar_relpath(const char *path, size_t path_len)
{
    size_t i = 0u;
    size_t comp_start = 0u;

    if (path == NULL) {
        return LP_EPC_ERR_NULL_PTR;
    }
    if (path_len == 0u || path_len > (size_t)LP_EPC_MAX_REL_PATH_BYTES) {
        return LP_EPC_ERR_INVALID_PATH;
    }
    if (path[0] == '/' || path[0] == '~' || path[0] == ' ' ||
        path[path_len - 1u] == '/' || path[path_len - 1u] == ' ') {
        return LP_EPC_ERR_INVALID_PATH;
    }

    for (i = 0u; i <= path_len; ++i) {
        if (i < path_len) {
            unsigned char ch = (unsigned char)path[i];
            if (ch == 0u || ch < 0x20u || ch == 0x7Fu) {
                return LP_EPC_ERR_INVALID_PATH;
            }
            if (ch == '\\' || ch == ':') {
                return LP_EPC_ERR_INVALID_PATH;
            }
        }
        if (i == path_len || path[i] == '/') {
            size_t comp_len = i - comp_start;
            if (comp_len == 0u) {
                return LP_EPC_ERR_INVALID_PATH;
            }
            if (comp_len == 1u && path[comp_start] == '.') {
                return LP_EPC_ERR_INVALID_PATH;
            }
            if (comp_len == 2u && path[comp_start] == '.' && path[comp_start + 1u] == '.') {
                return LP_EPC_ERR_INVALID_PATH;
            }
            comp_start = i + 1u;
        }
    }

    return LP_EPC_OK;
}

/* Individual TLV Parsers ----------------------------------------------------------------------- */

static int epc_parse_tlv_hw_fingerprint(
    const uint8_t        *val,
    size_t                val_len,
    litenpu_epc_parsed_t *out)
{
    uint16_t arch_len;
    uint16_t reserved0;
    litenpu_epc_hw_fingerprint_t *fp = &out->hw_fp;

    if (val_len < (size_t)LP_EPC_HW_FINGERPRINT_HEADER_BYTES) {
        return LP_EPC_ERR_BAD_HW_FINGERPRINT;
    }

    fp->hw_config_id         = epc_rd_u32_le(val + LP_EPC_HW_FINGERPRINT_HEADER_OFF_HW_CONFIG_ID);
    fp->hw_abi_version       = epc_rd_u32_le(val + LP_EPC_HW_FINGERPRINT_HEADER_OFF_HW_ABI_VERSION);
    fp->pkg_abi_version      = epc_rd_u32_le(val + LP_EPC_HW_FINGERPRINT_HEADER_OFF_PKG_ABI_VERSION);
    fp->tile_m               = epc_rd_u32_le(val + LP_EPC_HW_FINGERPRINT_HEADER_OFF_TILE_M);
    fp->tile_n               = epc_rd_u32_le(val + LP_EPC_HW_FINGERPRINT_HEADER_OFF_TILE_N);
    fp->tile_k               = epc_rd_u32_le(val + LP_EPC_HW_FINGERPRINT_HEADER_OFF_TILE_K);
    fp->simd_k               = epc_rd_u32_le(val + LP_EPC_HW_FINGERPRINT_HEADER_OFF_SIMD_K);
    fp->lanes_n              = epc_rd_u32_le(val + LP_EPC_HW_FINGERPRINT_HEADER_OFF_LANES_N);
    fp->dma_bus_width        = epc_rd_u32_le(val + LP_EPC_HW_FINGERPRINT_HEADER_OFF_DMA_BUS_WIDTH);
    fp->num_engines          = epc_rd_u32_le(val + LP_EPC_HW_FINGERPRINT_HEADER_OFF_NUM_ENGINES);
    fp->onchip_arena_bytes   = epc_rd_u64_le(val + LP_EPC_HW_FINGERPRINT_HEADER_OFF_ONCHIP_ARENA_BYTES);
    fp->required_features_lo = epc_rd_u32_le(val + LP_EPC_HW_FINGERPRINT_HEADER_OFF_REQUIRED_FEATURES_LO);
    fp->required_features_hi = epc_rd_u32_le(val + LP_EPC_HW_FINGERPRINT_HEADER_OFF_REQUIRED_FEATURES_HI);
    fp->dtype_mask           = epc_rd_u32_le(val + LP_EPC_HW_FINGERPRINT_HEADER_OFF_DTYPE_MASK);
    arch_len                 = epc_rd_u16_le(val + LP_EPC_HW_FINGERPRINT_HEADER_OFF_HW_ARCH_STR_BYTES);
    reserved0                = epc_rd_u16_le(val + LP_EPC_HW_FINGERPRINT_HEADER_OFF_RESERVED0);

    if (reserved0 != 0u) {
        return LP_EPC_ERR_RESERVED_NONZERO;
    }
    if ((uint32_t)arch_len > LP_EPC_MAX_STRING_BYTES) {
        return LP_EPC_ERR_LIMIT_EXCEEDED;
    }
    if (val_len != (size_t)LP_EPC_HW_FINGERPRINT_HEADER_BYTES + (size_t)arch_len) {
        return LP_EPC_ERR_BAD_HW_FINGERPRINT;
    }
    if (fp->hw_abi_version == 0u || fp->pkg_abi_version != LP_EPC_V6_PKG_ABI_VERSION) {
        return LP_EPC_ERR_BAD_HW_FINGERPRINT;
    }
    if (fp->tile_m == 0u || fp->tile_n == 0u || fp->tile_k == 0u ||
        fp->simd_k == 0u || fp->lanes_n == 0u || fp->num_engines == 0u) {
        return LP_EPC_ERR_BAD_HW_FINGERPRINT;
    }
    if ((fp->tile_k % fp->simd_k) != 0u || (fp->tile_n % fp->lanes_n) != 0u) {
        return LP_EPC_ERR_BAD_HW_FINGERPRINT;
    }
    if ((fp->dma_bus_width != 32u && fp->dma_bus_width != 64u &&
         fp->dma_bus_width != 128u && fp->dma_bus_width != 256u) ||
        fp->simd_k > (fp->dma_bus_width / 8u)) {
        return LP_EPC_ERR_BAD_HW_FINGERPRINT;
    }
    if (fp->hw_config_id != out->header.hw_config_id ||
        fp->required_features_lo != out->header.required_features_lo ||
        fp->required_features_hi != out->header.required_features_hi) {
        return LP_EPC_ERR_BAD_HW_FINGERPRINT;
    }
    if (arch_len > 0u) {
        const uint8_t *str_ptr = val + LP_EPC_HW_FINGERPRINT_HEADER_BYTES;
        if (epc_bytes_have_nul(str_ptr, (size_t)arch_len)) {
            return LP_EPC_ERR_BAD_HW_FINGERPRINT;
        }
        fp->hw_arch_str = (const char *)str_ptr;
    } else {
        fp->hw_arch_str = NULL;
    }
    fp->hw_arch_str_bytes = arch_len;

    return LP_EPC_OK;
}

static int epc_parse_tlv_io_desc(
    const uint8_t        *val,
    size_t                val_len,
    litenpu_epc_parsed_t *out)
{
    uint16_t io_count;
    uint16_t reserved0;
    uint32_t reserved1;
    size_t cursor;
    size_t next_cursor;
    uint16_t i;

    if (val_len < (size_t)LP_EPC_IO_DESC_HEADER_BYTES) {
        return LP_EPC_ERR_BAD_IO_DESC;
    }

    io_count  = epc_rd_u16_le(val + LP_EPC_IO_DESC_HEADER_OFF_IO_COUNT);
    reserved0 = epc_rd_u16_le(val + LP_EPC_IO_DESC_HEADER_OFF_RESERVED0);
    reserved1 = epc_rd_u32_le(val + LP_EPC_IO_DESC_HEADER_OFF_RESERVED1);

    if (reserved0 != 0u || reserved1 != 0u) {
        return LP_EPC_ERR_RESERVED_NONZERO;
    }
    if ((uint32_t)io_count > LP_EPC_MAX_IOS) {
        return LP_EPC_ERR_LIMIT_EXCEEDED;
    }
    if (io_count == 0u || io_count != out->header.io_count) {
        return LP_EPC_ERR_BAD_IO_DESC;
    }

    cursor = (size_t)LP_EPC_IO_DESC_HEADER_BYTES;
    for (i = 0u; i < io_count; ++i) {
        const uint8_t *ep;
        litenpu_epc_io_desc_t *io = &out->ios[i];
        uint32_t entry_res0;
        uint8_t dim_i;

        if (!epc_add_size(cursor, (size_t)LP_EPC_IO_DESC_ENTRY_BYTES, &next_cursor) ||
            next_cursor > val_len) {
            return LP_EPC_ERR_BAD_IO_DESC;
        }
        ep = val + cursor;
        cursor = next_cursor;

        io->io_index        = epc_rd_u16_le(ep + LP_EPC_IO_DESC_ENTRY_OFF_IO_INDEX);
        io->paired_io_index = epc_rd_u16_le(ep + LP_EPC_IO_DESC_ENTRY_OFF_PAIRED_IO_INDEX);
        io->direction       = ep[LP_EPC_IO_DESC_ENTRY_OFF_DIRECTION];
        io->litenpu_dtype   = ep[LP_EPC_IO_DESC_ENTRY_OFF_LITENPU_DTYPE];
        io->onnx_elem_type  = ep[LP_EPC_IO_DESC_ENTRY_OFF_ONNX_ELEM_TYPE];
        io->rank            = ep[LP_EPC_IO_DESC_ENTRY_OFF_RANK];
        io->layout          = ep[LP_EPC_IO_DESC_ENTRY_OFF_LAYOUT];
        io->flags           = ep[LP_EPC_IO_DESC_ENTRY_OFF_FLAGS];
        io->name_bytes      = epc_rd_u16_le(ep + LP_EPC_IO_DESC_ENTRY_OFF_NAME_BYTES);
        entry_res0          = epc_rd_u32_le(ep + LP_EPC_IO_DESC_ENTRY_OFF_RESERVED0);

        if (entry_res0 != 0u) {
            return LP_EPC_ERR_RESERVED_NONZERO;
        }
        if (io->io_index != i) {
            return LP_EPC_ERR_BAD_IO_DESC;
        }
        if (io->direction > LP_EPC_IO_DIR_STATE_INOUT) {
            return LP_EPC_ERR_BAD_IO_DESC;
        }
        if (io->litenpu_dtype < (uint8_t)LITENPU_DTYPE_INT8 ||
            io->litenpu_dtype > (uint8_t)LITENPU_DTYPE_FP32) {
            return LP_EPC_ERR_BAD_IO_DESC;
        }
        if ((uint32_t)io->rank > LP_EPC_MAX_TENSOR_DIMS) {
            return LP_EPC_ERR_BAD_IO_DESC;
        }
        if (io->layout > LP_EPC_IO_LAYOUT_LOGICAL) {
            return LP_EPC_ERR_BAD_IO_DESC;
        }
        if ((io->flags & (uint8_t)(~LP_EPC_IO_FLAG_ALL_MASK)) != 0u) {
            return LP_EPC_ERR_BAD_FLAGS;
        }
        if ((io->flags & LP_EPC_IO_FLAG_STATE_INPUT) != 0u &&
            (io->flags & LP_EPC_IO_FLAG_STATE_OUTPUT) != 0u) {
            return LP_EPC_ERR_BAD_IO_DESC;
        }
        if (io->direction != LP_EPC_IO_DIR_STATE_INOUT) {
            if (io->paired_io_index != LP_EPC_INDEX_NONE_U16) {
                return LP_EPC_ERR_BAD_IO_DESC;
            }
            if ((io->flags & (LP_EPC_IO_FLAG_STATE_INPUT | LP_EPC_IO_FLAG_STATE_OUTPUT)) != 0u) {
                return LP_EPC_ERR_BAD_IO_DESC;
            }
        } else if (io->paired_io_index != LP_EPC_INDEX_NONE_U16) {
            if (io->paired_io_index >= io_count || io->paired_io_index == i) {
                return LP_EPC_ERR_BAD_IO_DESC;
            }
        }
        if ((uint32_t)io->name_bytes > LP_EPC_MAX_NAME_BYTES) {
            return LP_EPC_ERR_LIMIT_EXCEEDED;
        }

        for (dim_i = 0u; dim_i < LP_EPC_MAX_TENSOR_DIMS; ++dim_i) {
            int64_t dim_val = epc_rd_i64_le(ep + LP_EPC_IO_DESC_ENTRY_OFF_DIMS + ((size_t)dim_i * 8u));
            io->dims[dim_i] = dim_val;
            if (dim_i < io->rank) {
                if (dim_val < -1) {
                    return LP_EPC_ERR_BAD_IO_DESC;
                }
            } else {
                if (dim_val != 0) {
                    return LP_EPC_ERR_BAD_IO_DESC;
                }
            }
        }

        if (!epc_add_size(cursor, (size_t)io->name_bytes, &next_cursor) ||
            next_cursor > val_len) {
            return LP_EPC_ERR_BAD_IO_DESC;
        }
        if (io->name_bytes > 0u) {
            if (epc_bytes_have_nul(val + cursor, (size_t)io->name_bytes)) {
                return LP_EPC_ERR_BAD_IO_DESC;
            }
            io->name = (const char *)(val + cursor);
        } else {
            io->name = NULL;
        }
        cursor = next_cursor;
    }

    if (cursor != val_len) {
        return LP_EPC_ERR_BAD_IO_DESC;
    }

    /* Validate symmetric STATE_INOUT pairing consistency. */
    for (i = 0u; i < io_count; ++i) {
        uint16_t partner = out->ios[i].paired_io_index;
        if (partner != LP_EPC_INDEX_NONE_U16) {
            uint8_t st_self  = out->ios[i].flags & (LP_EPC_IO_FLAG_STATE_INPUT | LP_EPC_IO_FLAG_STATE_OUTPUT);
            uint8_t st_other = out->ios[partner].flags & (LP_EPC_IO_FLAG_STATE_INPUT | LP_EPC_IO_FLAG_STATE_OUTPUT);
            if (out->ios[i].direction != LP_EPC_IO_DIR_STATE_INOUT ||
                out->ios[partner].direction != LP_EPC_IO_DIR_STATE_INOUT ||
                out->ios[partner].paired_io_index != i) {
                return LP_EPC_ERR_BAD_IO_DESC;
            }
            if (!((st_self == LP_EPC_IO_FLAG_STATE_INPUT && st_other == LP_EPC_IO_FLAG_STATE_OUTPUT) ||
                  (st_self == LP_EPC_IO_FLAG_STATE_OUTPUT && st_other == LP_EPC_IO_FLAG_STATE_INPUT))) {
                return LP_EPC_ERR_BAD_IO_DESC;
            }
        }
    }

    out->io_count = io_count;
    return LP_EPC_OK;
}

static int epc_parse_tlv_variant_table(
    const uint8_t        *val,
    size_t                val_len,
    litenpu_epc_parsed_t *out)
{
    litenpu_epc_variant_table_t *vt = &out->variant_table;
    uint8_t  reserved0;
    uint16_t reserved1;
    size_t   cursor;
    size_t   section_bytes;
    size_t   next_cursor;
    uint16_t i;
    bool     shard_seen[LP_EPC_MAX_SHARDS];
    uint16_t tier_count_by_shard[LP_EPC_MAX_SHARDS];
    uint32_t prev_tier_m[LP_EPC_MAX_SHARDS];
    bool     has_tier_role = false;

    if (val_len < (size_t)LP_EPC_VARIANT_TABLE_HEADER_BYTES) {
        return LP_EPC_ERR_BAD_VARIANT;
    }

    vt->variant_count          = epc_rd_u16_le(val + LP_EPC_VARIANT_TABLE_HEADER_OFF_VARIANT_COUNT);
    vt->num_shards             = epc_rd_u16_le(val + LP_EPC_VARIANT_TABLE_HEADER_OFF_NUM_SHARDS);
    vt->num_m_tiers            = epc_rd_u16_le(val + LP_EPC_VARIANT_TABLE_HEADER_OFF_NUM_M_TIERS);
    vt->out_map_count          = epc_rd_u16_le(val + LP_EPC_VARIANT_TABLE_HEADER_OFF_OUT_MAP_COUNT);
    vt->parallel_mode          = val[LP_EPC_VARIANT_TABLE_HEADER_OFF_PARALLEL_MODE];
    vt->fallback_policy        = val[LP_EPC_VARIANT_TABLE_HEADER_OFF_FALLBACK_POLICY];
    vt->strip_batch_enable     = val[LP_EPC_VARIANT_TABLE_HEADER_OFF_STRIP_BATCH_ENABLE];
    reserved0                  = val[LP_EPC_VARIANT_TABLE_HEADER_OFF_RESERVED0];
    vt->batch_split_max_chunk  = epc_rd_u32_le(val + LP_EPC_VARIANT_TABLE_HEADER_OFF_BATCH_SPLIT_MAX_CHUNK);
    vt->shard_in_offset_count  = epc_rd_u16_le(val + LP_EPC_VARIANT_TABLE_HEADER_OFF_SHARD_IN_OFFSET_COUNT);
    vt->shard_in_index_count   = epc_rd_u16_le(val + LP_EPC_VARIANT_TABLE_HEADER_OFF_SHARD_IN_INDEX_COUNT);
    vt->shard_out_offset_count = epc_rd_u16_le(val + LP_EPC_VARIANT_TABLE_HEADER_OFF_SHARD_OUT_OFFSET_COUNT);
    reserved1                  = epc_rd_u16_le(val + LP_EPC_VARIANT_TABLE_HEADER_OFF_RESERVED1);

    if (reserved0 != 0u || reserved1 != 0u) {
        return LP_EPC_ERR_RESERVED_NONZERO;
    }
    if (vt->variant_count == 0u || vt->variant_count != out->header.variant_count) {
        return LP_EPC_ERR_BAD_VARIANT;
    }
    if ((uint32_t)vt->variant_count > LP_EPC_MAX_VARIANTS) {
        return LP_EPC_ERR_LIMIT_EXCEEDED;
    }
    if (vt->num_shards == 0u) {
        return LP_EPC_ERR_BAD_VARIANT;
    }
    if ((uint32_t)vt->num_shards > LP_EPC_MAX_SHARDS) {
        return LP_EPC_ERR_LIMIT_EXCEEDED;
    }
    if ((uint32_t)vt->num_m_tiers > LP_EPC_MAX_M_TIERS) {
        return LP_EPC_ERR_LIMIT_EXCEEDED;
    }
    if ((uint32_t)vt->out_map_count > LP_EPC_MAX_OUT_MAP_ENTRIES) {
        return LP_EPC_ERR_LIMIT_EXCEEDED;
    }
    if (vt->parallel_mode > LP_EPC_PARALLEL_MODE_TENSOR_SHARD ||
        vt->fallback_policy > LP_EPC_FALLBACK_POLICY_FORCE_CPU ||
        vt->strip_batch_enable > 1u) {
        return LP_EPC_ERR_BAD_VARIANT;
    }

    cursor = (size_t)LP_EPC_VARIANT_TABLE_HEADER_BYTES;

    /* 1. out_map_entry[out_map_count]. */
    if (!epc_mul_size((size_t)vt->out_map_count, (size_t)LP_EPC_OUT_MAP_ENTRY_BYTES, &section_bytes) ||
        !epc_add_size(cursor, section_bytes, &next_cursor) ||
        next_cursor > val_len) {
        return LP_EPC_ERR_BAD_VARIANT;
    }
    vt->out_map_raw = (vt->out_map_count > 0u) ? (val + cursor) : NULL;
    for (i = 0u; i < vt->out_map_count; ++i) {
        const uint8_t *mp = val + cursor + ((size_t)i * (size_t)LP_EPC_OUT_MAP_ENTRY_BYTES);
        uint32_t mode = epc_rd_u32_le(mp + LP_EPC_OUT_MAP_ENTRY_OFF_MODE);
        int32_t  axis = epc_rd_i32_le(mp + LP_EPC_OUT_MAP_ENTRY_OFF_AXIS);
        uint32_t slice_len = epc_rd_u32_le(mp + LP_EPC_OUT_MAP_ENTRY_OFF_SLICE_LENGTH);
        if (mode > LP_EPC_OUT_MAP_MODE_SLICE_AXIS) {
            return LP_EPC_ERR_BAD_VARIANT;
        }
        if (mode == LP_EPC_OUT_MAP_MODE_SLICE_AXIS) {
            if (axis < -(int32_t)LP_EPC_MAX_TENSOR_DIMS || axis >= (int32_t)LP_EPC_MAX_TENSOR_DIMS) {
                return LP_EPC_ERR_BAD_VARIANT;
            }
            if (slice_len == 0u) {
                return LP_EPC_ERR_BAD_VARIANT;
            }
        }
    }
    cursor = next_cursor;

    /* 2. shard_in_offsets[shard_in_offset_count] (uint32_t LE). */
    if (!epc_mul_size((size_t)vt->shard_in_offset_count, sizeof(uint32_t), &section_bytes) ||
        !epc_add_size(cursor, section_bytes, &next_cursor) ||
        next_cursor > val_len) {
        return LP_EPC_ERR_BAD_VARIANT;
    }
    vt->shard_in_offsets_raw = (vt->shard_in_offset_count > 0u) ? (val + cursor) : NULL;
    cursor = next_cursor;

    /* 3. shard_in_indices[shard_in_index_count] (uint32_t LE). */
    if (!epc_mul_size((size_t)vt->shard_in_index_count, sizeof(uint32_t), &section_bytes) ||
        !epc_add_size(cursor, section_bytes, &next_cursor) ||
        next_cursor > val_len) {
        return LP_EPC_ERR_BAD_VARIANT;
    }
    vt->shard_in_indices_raw = (vt->shard_in_index_count > 0u) ? (val + cursor) : NULL;
    cursor = next_cursor;

    /* 4. shard_out_offsets[shard_out_offset_count] (uint32_t LE). */
    if (!epc_mul_size((size_t)vt->shard_out_offset_count, sizeof(uint32_t), &section_bytes) ||
        !epc_add_size(cursor, section_bytes, &next_cursor) ||
        next_cursor > val_len) {
        return LP_EPC_ERR_BAD_VARIANT;
    }
    vt->shard_out_offsets_raw = (vt->shard_out_offset_count > 0u) ? (val + cursor) : NULL;
    cursor = next_cursor;

    /* Sharded vs non-sharded map consistency checks. */
    if (vt->num_shards > 1u) {
        uint32_t prev_v;
        if (vt->shard_in_offset_count != (uint16_t)(vt->num_shards + 1u) ||
            vt->shard_out_offset_count != (uint16_t)(vt->num_shards + 1u)) {
            return LP_EPC_ERR_BAD_VARIANT;
        }
        prev_v = epc_rd_u32_le(vt->shard_in_offsets_raw);
        if (prev_v != 0u) {
            return LP_EPC_ERR_BAD_VARIANT;
        }
        for (i = 1u; i < vt->shard_in_offset_count; ++i) {
            uint32_t cur_v = epc_rd_u32_le(vt->shard_in_offsets_raw + ((size_t)i * sizeof(uint32_t)));
            if (cur_v < prev_v) {
                return LP_EPC_ERR_BAD_VARIANT;
            }
            prev_v = cur_v;
        }
        if (prev_v != (uint32_t)vt->shard_in_index_count) {
            return LP_EPC_ERR_BAD_VARIANT;
        }

        prev_v = epc_rd_u32_le(vt->shard_out_offsets_raw);
        if (prev_v != 0u) {
            return LP_EPC_ERR_BAD_VARIANT;
        }
        for (i = 1u; i < vt->shard_out_offset_count; ++i) {
            uint32_t cur_v = epc_rd_u32_le(vt->shard_out_offsets_raw + ((size_t)i * sizeof(uint32_t)));
            if (cur_v < prev_v) {
                return LP_EPC_ERR_BAD_VARIANT;
            }
            prev_v = cur_v;
        }
        if (prev_v != (uint32_t)vt->out_map_count) {
            return LP_EPC_ERR_BAD_VARIANT;
        }
    } else {
        if (vt->out_map_count != 0u || vt->shard_in_offset_count != 0u ||
            vt->shard_in_index_count != 0u || vt->shard_out_offset_count != 0u) {
            return LP_EPC_ERR_BAD_VARIANT;
        }
    }

    /* 5. Interleaved variant_entry[i] (80B) + sidecar_path[i]. */
    memset(shard_seen, 0, sizeof(shard_seen));
    memset(tier_count_by_shard, 0, sizeof(tier_count_by_shard));
    memset(prev_tier_m, 0, sizeof(prev_tier_m));

    for (i = 0u; i < vt->variant_count; ++i) {
        const uint8_t *vp;
        litenpu_epc_variant_t *var = &out->variants[i];
        uint32_t v_res0;
        uint64_t end_off;
        bool is_emb;
        bool is_ext;

        if (!epc_add_size(cursor, (size_t)LP_EPC_VARIANT_ENTRY_BYTES, &next_cursor) ||
            next_cursor > val_len) {
            return LP_EPC_ERR_BAD_VARIANT;
        }
        vp = val + cursor;
        cursor = next_cursor;

        var->variant_index        = epc_rd_u16_le(vp + LP_EPC_VARIANT_ENTRY_OFF_VARIANT_INDEX);
        var->role                 = epc_rd_u16_le(vp + LP_EPC_VARIANT_ENTRY_OFF_ROLE);
        var->shard_index          = epc_rd_u16_le(vp + LP_EPC_VARIANT_ENTRY_OFF_SHARD_INDEX);
        var->shard_count          = epc_rd_u16_le(vp + LP_EPC_VARIANT_ENTRY_OFF_SHARD_COUNT);
        var->m_val                = epc_rd_u32_le(vp + LP_EPC_VARIANT_ENTRY_OFF_M_VAL);
        var->flags                = epc_rd_u32_le(vp + LP_EPC_VARIANT_ENTRY_OFF_FLAGS);
        var->blob_index           = epc_rd_u16_le(vp + LP_EPC_VARIANT_ENTRY_OFF_BLOB_INDEX);
        var->sidecar_path_bytes   = epc_rd_u16_le(vp + LP_EPC_VARIANT_ENTRY_OFF_SIDECAR_PATH_BYTES);
        var->pkg_crc32            = epc_rd_u32_le(vp + LP_EPC_VARIANT_ENTRY_OFF_PKG_CRC32);
        var->pkg_byte_offset      = epc_rd_u64_le(vp + LP_EPC_VARIANT_ENTRY_OFF_PKG_BYTE_OFFSET);
        var->pkg_byte_length      = epc_rd_u64_le(vp + LP_EPC_VARIANT_ENTRY_OFF_PKG_BYTE_LENGTH);
        memcpy(var->pkg_sha256, vp + LP_EPC_VARIANT_ENTRY_OFF_PKG_SHA256, LP_EPC_SHA256_BYTES);
        var->required_features_lo = epc_rd_u32_le(vp + LP_EPC_VARIANT_ENTRY_OFF_REQUIRED_FEATURES_LO);
        v_res0                    = epc_rd_u32_le(vp + LP_EPC_VARIANT_ENTRY_OFF_RESERVED0);

        if (v_res0 != 0u) {
            return LP_EPC_ERR_RESERVED_NONZERO;
        }
        if (var->variant_index != i) {
            return LP_EPC_ERR_BAD_VARIANT;
        }
        if (var->role > LP_EPC_VARIANT_ROLE_PREFILL_TIER) {
            return LP_EPC_ERR_BAD_VARIANT;
        }
        if (var->shard_count != vt->num_shards || var->shard_index >= var->shard_count) {
            return LP_EPC_ERR_BAD_VARIANT;
        }
        shard_seen[var->shard_index] = true;

        if ((var->flags & ~LP_EPC_VARIANT_FLAG_ALL_MASK) != 0u) {
            return LP_EPC_ERR_BAD_FLAGS;
        }
        is_emb = (var->flags & LP_EPC_VARIANT_FLAG_EMBEDDED) != 0u;
        is_ext = (var->flags & LP_EPC_VARIANT_FLAG_EXTERNAL) != 0u;
        if (is_emb == is_ext) {
            return LP_EPC_ERR_BAD_FLAGS;
        }
        if (!epc_add_u64(var->pkg_byte_offset, var->pkg_byte_length, &end_off)) {
            return LP_EPC_ERR_OVERFLOW;
        }
        if (var->pkg_byte_length < (uint64_t)LP_EPC_MIN_V6_PKG_BYTES ||
            var->pkg_byte_length > (uint64_t)LP_EPC_MAX_TOTAL_BYTES) {
            return LP_EPC_ERR_BAD_VARIANT;
        }
        if ((uint32_t)var->sidecar_path_bytes > LP_EPC_MAX_REL_PATH_BYTES) {
            return LP_EPC_ERR_LIMIT_EXCEEDED;
        }

        if (!epc_add_size(cursor, (size_t)var->sidecar_path_bytes, &next_cursor) ||
            next_cursor > val_len) {
            return LP_EPC_ERR_BAD_VARIANT;
        }

        if (is_emb) {
            if (var->sidecar_path_bytes != 0u) {
                return LP_EPC_ERR_BAD_VARIANT;
            }
            if ((uint32_t)var->blob_index >= LP_EPC_MAX_BLOBS) {
                return LP_EPC_ERR_LIMIT_EXCEEDED;
            }
            var->sidecar_path = NULL;
        } else {
            int path_rc;
            if (var->blob_index != LP_EPC_INDEX_NONE_U16 || var->pkg_byte_offset != 0u) {
                return LP_EPC_ERR_BAD_VARIANT;
            }
            if (var->sidecar_path_bytes == 0u) {
                return LP_EPC_ERR_INVALID_PATH;
            }
            var->sidecar_path = (const char *)(val + cursor);
            path_rc = litenpu_epc_validate_sidecar_relpath(
                var->sidecar_path, (size_t)var->sidecar_path_bytes);
            if (path_rc != LP_EPC_OK) {
                return path_rc;
            }
        }
        cursor = next_cursor;

        if (var->role == LP_EPC_VARIANT_ROLE_PREFILL_TIER) {
            has_tier_role = true;
            if (var->m_val < 2u) {
                return LP_EPC_ERR_BAD_VARIANT;
            }
            if (tier_count_by_shard[var->shard_index] > 0u &&
                var->m_val <= prev_tier_m[var->shard_index]) {
                return LP_EPC_ERR_BAD_VARIANT;
            }
            prev_tier_m[var->shard_index] = var->m_val;
            tier_count_by_shard[var->shard_index]++;
        }
    }

    if (cursor != val_len) {
        return LP_EPC_ERR_BAD_VARIANT;
    }

    for (i = 0u; i < vt->num_shards; ++i) {
        if (!shard_seen[i]) {
            return LP_EPC_ERR_BAD_VARIANT;
        }
    }

    if (vt->num_m_tiers > 0u || has_tier_role) {
        uint16_t expected_tiers;
        if (vt->num_m_tiers < 2u || (uint32_t)vt->num_m_tiers > LP_EPC_MAX_M_TIERS) {
            return LP_EPC_ERR_BAD_VARIANT;
        }
        expected_tiers = (uint16_t)(vt->num_m_tiers - 1u);
        for (i = 0u; i < vt->num_shards; ++i) {
            if (tier_count_by_shard[i] != expected_tiers) {
                return LP_EPC_ERR_BAD_VARIANT;
            }
        }
    }

    return LP_EPC_OK;
}

static int epc_parse_tlv_v6_pkg_blob(
    const uint8_t        *val,
    size_t                val_len,
    uint64_t              val_env_offset,
    uint16_t             *seen_blob_count,
    litenpu_epc_parsed_t *out)
{
    uint16_t blob_index;
    uint16_t reserved0;
    uint32_t pkg_crc32;
    uint64_t pkg_len;
    uint64_t expected_val_len;
    const uint8_t *pkg_data;
    uint32_t pkg_magic;
    uint32_t pkg_abi;
    uint32_t pkg_hdr_sz;
    uint32_t pkg_total_sz;
    uint32_t calc_crc;
    uint8_t  calc_sha[LP_EPC_SHA256_BYTES];
    litenpu_epc_blob_t *slot;

    if (val_len < (size_t)LP_EPC_V6_PKG_BLOB_HEADER_BYTES) {
        return LP_EPC_ERR_BAD_BLOB;
    }

    blob_index = epc_rd_u16_le(val + LP_EPC_V6_PKG_BLOB_HEADER_OFF_BLOB_INDEX);
    reserved0  = epc_rd_u16_le(val + LP_EPC_V6_PKG_BLOB_HEADER_OFF_RESERVED0);
    pkg_crc32  = epc_rd_u32_le(val + LP_EPC_V6_PKG_BLOB_HEADER_OFF_PKG_CRC32);
    pkg_len    = epc_rd_u64_le(val + LP_EPC_V6_PKG_BLOB_HEADER_OFF_PKG_BYTE_LENGTH);

    if (reserved0 != 0u) {
        return LP_EPC_ERR_RESERVED_NONZERO;
    }
    if ((uint32_t)blob_index >= LP_EPC_MAX_BLOBS) {
        return LP_EPC_ERR_LIMIT_EXCEEDED;
    }
    if (*seen_blob_count >= out->header.blob_count) {
        return LP_EPC_ERR_BAD_BLOB;
    }
    slot = &out->blobs[blob_index];
    if (slot->present) {
        return LP_EPC_ERR_TLV_DUPLICATE;
    }
    if (!epc_add_u64((uint64_t)LP_EPC_V6_PKG_BLOB_HEADER_BYTES, pkg_len, &expected_val_len)) {
        return LP_EPC_ERR_OVERFLOW;
    }
    if (pkg_len < (uint64_t)LP_EPC_MIN_V6_PKG_BYTES ||
        pkg_len > (uint64_t)LP_EPC_MAX_TOTAL_BYTES) {
        return LP_EPC_ERR_BAD_BLOB;
    }
    if (expected_val_len != (uint64_t)val_len) {
        return LP_EPC_ERR_BAD_BLOB;
    }

    pkg_data = val + LP_EPC_V6_PKG_BLOB_HEADER_BYTES;

    /* Embedded v6 package prefix check (magic, ABI v6, 128B header, total_size). */
    pkg_magic    = epc_rd_u32_le(pkg_data + 0u);
    pkg_abi      = epc_rd_u32_le(pkg_data + 4u);
    pkg_hdr_sz   = epc_rd_u32_le(pkg_data + 8u);
    pkg_total_sz = epc_rd_u32_le(pkg_data + 12u);
    if (pkg_magic != LP_EPC_V6_PKG_MAGIC ||
        pkg_abi != LP_EPC_V6_PKG_ABI_VERSION ||
        pkg_hdr_sz != LP_EPC_MIN_V6_PKG_BYTES ||
        (uint64_t)pkg_total_sz != pkg_len) {
        return LP_EPC_ERR_BAD_BLOB;
    }

    calc_crc = litenpu_epc_crc32(pkg_data, (size_t)pkg_len);
    if (calc_crc != pkg_crc32) {
        return LP_EPC_ERR_BAD_BLOB;
    }

    litenpu_epc_sha256(pkg_data, (size_t)pkg_len, calc_sha);
    if (!epc_ct_memeq(calc_sha, val + LP_EPC_V6_PKG_BLOB_HEADER_OFF_PKG_SHA256, LP_EPC_SHA256_BYTES)) {
        return LP_EPC_ERR_BAD_BLOB;
    }

    slot->present         = true;
    slot->blob_index      = blob_index;
    slot->pkg_crc32       = pkg_crc32;
    slot->pkg_byte_length = pkg_len;
    memcpy(slot->pkg_sha256, val + LP_EPC_V6_PKG_BLOB_HEADER_OFF_PKG_SHA256, LP_EPC_SHA256_BYTES);
    slot->data_offset     = val_env_offset + (uint64_t)LP_EPC_V6_PKG_BLOB_HEADER_BYTES;
    slot->data_ptr        = pkg_data;

    (*seen_blob_count)++;
    return LP_EPC_OK;
}

static int epc_parse_tlv_wrapper_fusion(
    const uint8_t        *val,
    size_t                val_len,
    litenpu_epc_parsed_t *out)
{
    litenpu_epc_wrapper_fusion_t *wf = &out->wrapper_fusion;
    uint32_t reserved0;
    uint32_t reserved1;
    size_t   cursor;
    size_t   section_bytes;
    size_t   next_cursor;
    uint16_t i;

    if (val_len < (size_t)LP_EPC_WRAPPER_FUSION_HEADER_BYTES) {
        return LP_EPC_ERR_BAD_WRAPPER_FUSION;
    }

    wf->fusion_version     = epc_rd_u16_le(val + LP_EPC_WRAPPER_FUSION_HEADER_OFF_FUSION_VERSION);
    wf->num_outputs        = epc_rd_u16_le(val + LP_EPC_WRAPPER_FUSION_HEADER_OFF_NUM_OUTPUTS);
    wf->in_cast            = epc_rd_i16_le(val + LP_EPC_WRAPPER_FUSION_HEADER_OFF_IN_CAST);
    wf->out_cast           = epc_rd_i16_le(val + LP_EPC_WRAPPER_FUSION_HEADER_OFF_OUT_CAST);
    wf->in_norm_mode       = val[LP_EPC_WRAPPER_FUSION_HEADER_OFF_IN_NORM_MODE];
    wf->out_denorm_mode    = val[LP_EPC_WRAPPER_FUSION_HEADER_OFF_OUT_DENORM_MODE];
    wf->flags              = epc_rd_u16_le(val + LP_EPC_WRAPPER_FUSION_HEADER_OFF_FLAGS);
    wf->in_norm_eps_bits   = epc_rd_u32_le(val + LP_EPC_WRAPPER_FUSION_HEADER_OFF_IN_NORM_EPS_BITS);
    wf->in_scale_bits      = epc_rd_u32_le(val + LP_EPC_WRAPPER_FUSION_HEADER_OFF_IN_SCALE_BITS);
    wf->out_scale_bits     = epc_rd_u32_le(val + LP_EPC_WRAPPER_FUSION_HEADER_OFF_OUT_SCALE_BITS);
    wf->in_bias_elem_count = epc_rd_u32_le(val + LP_EPC_WRAPPER_FUSION_HEADER_OFF_IN_BIAS_ELEM_COUNT);
    wf->in_bias_name_bytes = epc_rd_u16_le(val + LP_EPC_WRAPPER_FUSION_HEADER_OFF_IN_BIAS_NAME_BYTES);
    wf->out_bias_count     = epc_rd_u16_le(val + LP_EPC_WRAPPER_FUSION_HEADER_OFF_OUT_BIAS_COUNT);
    reserved0              = epc_rd_u32_le(val + LP_EPC_WRAPPER_FUSION_HEADER_OFF_RESERVED0);
    reserved1              = epc_rd_u32_le(val + LP_EPC_WRAPPER_FUSION_HEADER_OFF_RESERVED1);

    if (reserved0 != 0u || reserved1 != 0u) {
        return LP_EPC_ERR_RESERVED_NONZERO;
    }
    if (wf->fusion_version != LP_EPC_WRAPPER_FUSION_VERSION) {
        return LP_EPC_ERR_BAD_WRAPPER_FUSION;
    }
    if (wf->num_outputs == 0u || (uint32_t)wf->num_outputs > LP_EPC_MAX_IOS) {
        return LP_EPC_ERR_BAD_WRAPPER_FUSION;
    }
    if (wf->in_cast != LP_EPC_WRAPPER_CAST_NONE &&
        wf->in_cast != LP_EPC_WRAPPER_CAST_FLOAT16) {
        return LP_EPC_ERR_BAD_WRAPPER_FUSION;
    }
    if (wf->out_cast != LP_EPC_WRAPPER_CAST_MIXED &&
        wf->out_cast != LP_EPC_WRAPPER_CAST_NONE &&
        wf->out_cast != LP_EPC_WRAPPER_CAST_FLOAT16) {
        return LP_EPC_ERR_BAD_WRAPPER_FUSION;
    }
    if (wf->in_norm_mode > LP_EPC_WRAPPER_IN_NORM_PER_TOKEN_ABSMAX_UNIT ||
        wf->out_denorm_mode != wf->in_norm_mode) {
        return LP_EPC_ERR_BAD_WRAPPER_FUSION;
    }
    if ((wf->flags & (uint16_t)(~LP_EPC_WRAPPER_FLAG_ALL_MASK)) != 0u) {
        return LP_EPC_ERR_BAD_FLAGS;
    }
    if (wf->in_norm_mode == LP_EPC_WRAPPER_IN_NORM_PER_TOKEN_ABSMAX_UNIT) {
        if (!epc_f32_is_positive_finite(wf->in_norm_eps_bits)) {
            return LP_EPC_ERR_BAD_WRAPPER_FUSION;
        }
    } else if (wf->in_norm_eps_bits != 0u) {
        return LP_EPC_ERR_BAD_WRAPPER_FUSION;
    }

    if ((wf->flags & LP_EPC_WRAPPER_FLAG_HAS_IN_SCALE) != 0u) {
        if (!epc_f32_is_finite(wf->in_scale_bits)) {
            return LP_EPC_ERR_BAD_WRAPPER_FUSION;
        }
    } else if (wf->in_scale_bits != 0u) {
        return LP_EPC_ERR_BAD_WRAPPER_FUSION;
    }

    if ((wf->flags & LP_EPC_WRAPPER_FLAG_HAS_OUT_SCALES) != 0u) {
        if (!epc_f32_is_finite(wf->out_scale_bits)) {
            return LP_EPC_ERR_BAD_WRAPPER_FUSION;
        }
    } else if (wf->out_scale_bits != 0u) {
        return LP_EPC_ERR_BAD_WRAPPER_FUSION;
    }

    if (wf->out_cast == LP_EPC_WRAPPER_CAST_MIXED &&
        (wf->flags & LP_EPC_WRAPPER_FLAG_HAS_OUT_CASTS) == 0u) {
        return LP_EPC_ERR_BAD_WRAPPER_FUSION;
    }
    if (wf->in_bias_elem_count > LP_EPC_MAX_WRAPPER_BIAS_ELEMS) {
        return LP_EPC_ERR_LIMIT_EXCEEDED;
    }
    if ((uint32_t)wf->in_bias_name_bytes > LP_EPC_MAX_NAME_BYTES) {
        return LP_EPC_ERR_LIMIT_EXCEEDED;
    }
    if ((wf->flags & LP_EPC_WRAPPER_FLAG_HAS_IN_BIAS) != 0u) {
        if (wf->in_bias_elem_count == 0u) {
            return LP_EPC_ERR_BAD_WRAPPER_FUSION;
        }
    } else {
        if (wf->in_bias_elem_count != 0u || wf->in_bias_name_bytes != 0u) {
            return LP_EPC_ERR_BAD_WRAPPER_FUSION;
        }
    }
    if ((wf->flags & LP_EPC_WRAPPER_FLAG_HAS_OUT_BIAS) != 0u) {
        if (wf->out_bias_count == 0u || wf->out_bias_count > wf->num_outputs) {
            return LP_EPC_ERR_BAD_WRAPPER_FUSION;
        }
    } else {
        if (wf->out_bias_count != 0u) {
            return LP_EPC_ERR_BAD_WRAPPER_FUSION;
        }
    }

    cursor = (size_t)LP_EPC_WRAPPER_FUSION_HEADER_BYTES;

    /* 1. Optional input bias: name[in_bias_name_bytes] + f32[in_bias_elem_count]. */
    if ((wf->flags & LP_EPC_WRAPPER_FLAG_HAS_IN_BIAS) != 0u) {
        uint32_t elem_i;
        if (!epc_add_size(cursor, (size_t)wf->in_bias_name_bytes, &next_cursor) ||
            next_cursor > val_len) {
            return LP_EPC_ERR_BAD_WRAPPER_FUSION;
        }
        if (wf->in_bias_name_bytes > 0u) {
            if (epc_bytes_have_nul(val + cursor, (size_t)wf->in_bias_name_bytes)) {
                return LP_EPC_ERR_BAD_WRAPPER_FUSION;
            }
            wf->in_bias_name = (const char *)(val + cursor);
        }
        cursor = next_cursor;

        if (!epc_mul_size((size_t)wf->in_bias_elem_count, sizeof(uint32_t), &section_bytes) ||
            !epc_add_size(cursor, section_bytes, &next_cursor) ||
            next_cursor > val_len) {
            return LP_EPC_ERR_BAD_WRAPPER_FUSION;
        }
        wf->in_bias_data_raw = val + cursor;
        for (elem_i = 0u; elem_i < wf->in_bias_elem_count; ++elem_i) {
            uint32_t b_bits = epc_rd_u32_le(wf->in_bias_data_raw + ((size_t)elem_i * sizeof(uint32_t)));
            if (!epc_f32_is_finite(b_bits)) {
                return LP_EPC_ERR_BAD_WRAPPER_FUSION;
            }
        }
        cursor = next_cursor;
    }

    /* 2. Optional per-output float32 scale bits array. */
    if ((wf->flags & LP_EPC_WRAPPER_FLAG_HAS_OUT_SCALES) != 0u) {
        if (!epc_mul_size((size_t)wf->num_outputs, sizeof(uint32_t), &section_bytes) ||
            !epc_add_size(cursor, section_bytes, &next_cursor) ||
            next_cursor > val_len) {
            return LP_EPC_ERR_BAD_WRAPPER_FUSION;
        }
        wf->out_scales_raw = val + cursor;
        for (i = 0u; i < wf->num_outputs; ++i) {
            uint32_t sc_bits = epc_rd_u32_le(wf->out_scales_raw + ((size_t)i * sizeof(uint32_t)));
            if (!epc_f32_is_finite(sc_bits)) {
                return LP_EPC_ERR_BAD_WRAPPER_FUSION;
            }
        }
        cursor = next_cursor;
    }

    /* 3. Optional per-output int16 cast array. */
    if ((wf->flags & LP_EPC_WRAPPER_FLAG_HAS_OUT_CASTS) != 0u) {
        bool has_none_cast = false;
        bool has_fp16_cast = false;
        if (!epc_mul_size((size_t)wf->num_outputs, sizeof(int16_t), &section_bytes) ||
            !epc_add_size(cursor, section_bytes, &next_cursor) ||
            next_cursor > val_len) {
            return LP_EPC_ERR_BAD_WRAPPER_FUSION;
        }
        wf->out_casts_raw = val + cursor;
        for (i = 0u; i < wf->num_outputs; ++i) {
            int16_t cval = epc_rd_i16_le(wf->out_casts_raw + ((size_t)i * sizeof(int16_t)));
            if (cval == LP_EPC_WRAPPER_CAST_NONE) {
                has_none_cast = true;
            } else if (cval == LP_EPC_WRAPPER_CAST_FLOAT16) {
                has_fp16_cast = true;
            } else {
                return LP_EPC_ERR_BAD_WRAPPER_FUSION;
            }
            if (wf->out_cast != LP_EPC_WRAPPER_CAST_MIXED && cval != wf->out_cast) {
                return LP_EPC_ERR_BAD_WRAPPER_FUSION;
            }
        }
        if (wf->out_cast == LP_EPC_WRAPPER_CAST_MIXED && !(has_none_cast && has_fp16_cast)) {
            return LP_EPC_ERR_BAD_WRAPPER_FUSION;
        }
        cursor = next_cursor;
    }

    /* 4. Optional output bias orders + records (header + name + data). */
    if ((wf->flags & LP_EPC_WRAPPER_FLAG_HAS_OUT_BIAS) != 0u) {
        uint16_t expected_indices[LP_EPC_MAX_IOS];
        uint16_t expected_count = 0u;
        size_t   out_biases_start;

        if (!epc_add_size(cursor, (size_t)wf->num_outputs, &next_cursor) ||
            next_cursor > val_len) {
            return LP_EPC_ERR_BAD_WRAPPER_FUSION;
        }
        wf->out_bias_order_raw = val + cursor;
        cursor = next_cursor;

        for (i = 0u; i < wf->num_outputs; ++i) {
            uint8_t bo = wf->out_bias_order_raw[i];
            int16_t eff_cast = (wf->out_casts_raw != NULL)
                ? epc_rd_i16_le(wf->out_casts_raw + ((size_t)i * sizeof(int16_t)))
                : wf->out_cast;
            if (bo > LP_EPC_WRAPPER_OUT_BIAS_ORDER_AFTER_CAST_NATIVE) {
                return LP_EPC_ERR_BAD_WRAPPER_FUSION;
            }
            if (bo == LP_EPC_WRAPPER_OUT_BIAS_ORDER_AFTER_CAST_NATIVE &&
                eff_cast == LP_EPC_WRAPPER_CAST_NONE) {
                return LP_EPC_ERR_BAD_WRAPPER_FUSION;
            }
            if (bo != LP_EPC_WRAPPER_OUT_BIAS_ORDER_NONE) {
                expected_indices[expected_count++] = i;
            }
        }
        if (expected_count == 0u || expected_count != wf->out_bias_count) {
            return LP_EPC_ERR_BAD_WRAPPER_FUSION;
        }

        out_biases_start = cursor;
        for (i = 0u; i < wf->out_bias_count; ++i) {
            const uint8_t *bp;
            uint16_t output_index;
            uint8_t  bias_order;
            uint8_t  elem_dtype;
            uint32_t elem_count;
            uint32_t data_bytes;
            uint16_t name_bytes;
            uint16_t b_res0;
            size_t   expected_data_bytes;
            uint32_t elem_i;

            if (!epc_add_size(cursor, (size_t)LP_EPC_WRAPPER_OUT_BIAS_HEADER_BYTES, &next_cursor) ||
                next_cursor > val_len) {
                return LP_EPC_ERR_BAD_WRAPPER_FUSION;
            }
            bp = val + cursor;
            output_index = epc_rd_u16_le(bp + LP_EPC_WRAPPER_OUT_BIAS_HEADER_OFF_OUTPUT_INDEX);
            bias_order   = bp[LP_EPC_WRAPPER_OUT_BIAS_HEADER_OFF_BIAS_ORDER];
            elem_dtype   = bp[LP_EPC_WRAPPER_OUT_BIAS_HEADER_OFF_ELEM_DTYPE];
            elem_count   = epc_rd_u32_le(bp + LP_EPC_WRAPPER_OUT_BIAS_HEADER_OFF_ELEM_COUNT);
            data_bytes   = epc_rd_u32_le(bp + LP_EPC_WRAPPER_OUT_BIAS_HEADER_OFF_DATA_BYTES);
            name_bytes   = epc_rd_u16_le(bp + LP_EPC_WRAPPER_OUT_BIAS_HEADER_OFF_NAME_BYTES);
            b_res0       = epc_rd_u16_le(bp + LP_EPC_WRAPPER_OUT_BIAS_HEADER_OFF_RESERVED0);

            if (b_res0 != 0u) {
                return LP_EPC_ERR_RESERVED_NONZERO;
            }
            if (output_index != expected_indices[i] ||
                bias_order != wf->out_bias_order_raw[output_index]) {
                return LP_EPC_ERR_BAD_WRAPPER_FUSION;
            }
            if (elem_count == 0u) {
                return LP_EPC_ERR_BAD_WRAPPER_FUSION;
            }
            if (elem_count > LP_EPC_MAX_WRAPPER_BIAS_ELEMS) {
                return LP_EPC_ERR_LIMIT_EXCEEDED;
            }
            if ((uint32_t)name_bytes > LP_EPC_MAX_NAME_BYTES) {
                return LP_EPC_ERR_LIMIT_EXCEEDED;
            }

            if (bias_order == LP_EPC_WRAPPER_OUT_BIAS_ORDER_BEFORE_CAST_F32) {
                if (elem_dtype != LP_EPC_ONNX_DTYPE_FLOAT) {
                    return LP_EPC_ERR_BAD_WRAPPER_FUSION;
                }
                if (!epc_mul_size((size_t)elem_count, 4u, &expected_data_bytes)) {
                    return LP_EPC_ERR_OVERFLOW;
                }
            } else {
                if (elem_dtype != LP_EPC_ONNX_DTYPE_FLOAT16) {
                    return LP_EPC_ERR_BAD_WRAPPER_FUSION;
                }
                if (!epc_mul_size((size_t)elem_count, 2u, &expected_data_bytes)) {
                    return LP_EPC_ERR_OVERFLOW;
                }
            }
            if ((size_t)data_bytes != expected_data_bytes) {
                return LP_EPC_ERR_BAD_WRAPPER_FUSION;
            }

            cursor = next_cursor;
            if (!epc_add_size(cursor, (size_t)name_bytes, &next_cursor) ||
                next_cursor > val_len) {
                return LP_EPC_ERR_BAD_WRAPPER_FUSION;
            }
            if (name_bytes > 0u && epc_bytes_have_nul(val + cursor, (size_t)name_bytes)) {
                return LP_EPC_ERR_BAD_WRAPPER_FUSION;
            }
            cursor = next_cursor;

            if (!epc_add_size(cursor, (size_t)data_bytes, &next_cursor) ||
                next_cursor > val_len) {
                return LP_EPC_ERR_BAD_WRAPPER_FUSION;
            }
            if (bias_order == LP_EPC_WRAPPER_OUT_BIAS_ORDER_BEFORE_CAST_F32) {
                for (elem_i = 0u; elem_i < elem_count; ++elem_i) {
                    uint32_t fb = epc_rd_u32_le(val + cursor + ((size_t)elem_i * 4u));
                    if (!epc_f32_is_finite(fb)) {
                        return LP_EPC_ERR_BAD_WRAPPER_FUSION;
                    }
                }
            } else {
                for (elem_i = 0u; elem_i < elem_count; ++elem_i) {
                    uint16_t hb = epc_rd_u16_le(val + cursor + ((size_t)elem_i * 2u));
                    if (!epc_f16_is_finite(hb)) {
                        return LP_EPC_ERR_BAD_WRAPPER_FUSION;
                    }
                }
            }
            cursor = next_cursor;
        }
        wf->out_biases_raw   = val + out_biases_start;
        wf->out_biases_bytes = cursor - out_biases_start;
    }

    if (cursor != val_len) {
        return LP_EPC_ERR_BAD_WRAPPER_FUSION;
    }

    out->has_wrapper_fusion = true;
    return LP_EPC_OK;
}

static int epc_parse_tlv_partition_meta(
    const uint8_t        *val,
    size_t                val_len,
    litenpu_epc_parsed_t *out)
{
    litenpu_epc_partition_meta_t *pm = &out->partition_meta;
    uint32_t reserved0;
    size_t   cursor;
    size_t   next_cursor;

    if (val_len < (size_t)LP_EPC_PARTITION_META_HEADER_BYTES) {
        return LP_EPC_ERR_BAD_ATTR;
    }

    pm->max_size                  = epc_rd_u64_le(val + LP_EPC_PARTITION_META_HEADER_OFF_MAX_SIZE);
    pm->partition_name_bytes      = epc_rd_u16_le(val + LP_EPC_PARTITION_META_HEADER_OFF_PARTITION_NAME_BYTES);
    pm->onnx_model_filename_bytes = epc_rd_u16_le(val + LP_EPC_PARTITION_META_HEADER_OFF_ONNX_MODEL_FILENAME_BYTES);
    pm->ep_sdk_version_bytes      = epc_rd_u16_le(val + LP_EPC_PARTITION_META_HEADER_OFF_EP_SDK_VERSION_BYTES);
    pm->notes_bytes               = epc_rd_u16_le(val + LP_EPC_PARTITION_META_HEADER_OFF_NOTES_BYTES);
    pm->flags                     = epc_rd_u32_le(val + LP_EPC_PARTITION_META_HEADER_OFF_FLAGS);
    reserved0                     = epc_rd_u32_le(val + LP_EPC_PARTITION_META_HEADER_OFF_RESERVED0);

    if (reserved0 != 0u) {
        return LP_EPC_ERR_RESERVED_NONZERO;
    }
    if ((pm->flags & ~LP_EPC_PART_META_FLAG_ALL_MASK) != 0u) {
        return LP_EPC_ERR_BAD_FLAGS;
    }
    if ((pm->flags & LP_EPC_PART_META_FLAG_HAS_MAX_SIZE) == 0u && pm->max_size != 0u) {
        return LP_EPC_ERR_BAD_ATTR;
    }
    if ((uint32_t)pm->partition_name_bytes > LP_EPC_MAX_STRING_BYTES ||
        (uint32_t)pm->onnx_model_filename_bytes > LP_EPC_MAX_REL_PATH_BYTES ||
        (uint32_t)pm->ep_sdk_version_bytes > LP_EPC_MAX_STRING_BYTES ||
        (uint32_t)pm->notes_bytes > LP_EPC_MAX_NOTES_BYTES) {
        return LP_EPC_ERR_LIMIT_EXCEEDED;
    }

    cursor = (size_t)LP_EPC_PARTITION_META_HEADER_BYTES;

    if (!epc_add_size(cursor, (size_t)pm->partition_name_bytes, &next_cursor) || next_cursor > val_len) {
        return LP_EPC_ERR_BAD_ATTR;
    }
    if (pm->partition_name_bytes > 0u) {
        if (epc_bytes_have_nul(val + cursor, (size_t)pm->partition_name_bytes)) {
            return LP_EPC_ERR_BAD_ATTR;
        }
        pm->partition_name = (const char *)(val + cursor);
    }
    cursor = next_cursor;

    if (!epc_add_size(cursor, (size_t)pm->onnx_model_filename_bytes, &next_cursor) || next_cursor > val_len) {
        return LP_EPC_ERR_BAD_ATTR;
    }
    if (pm->onnx_model_filename_bytes > 0u) {
        int path_rc;
        pm->onnx_model_filename = (const char *)(val + cursor);
        path_rc = litenpu_epc_validate_sidecar_relpath(
            pm->onnx_model_filename, (size_t)pm->onnx_model_filename_bytes);
        if (path_rc != LP_EPC_OK) {
            return path_rc;
        }
    }
    cursor = next_cursor;

    if (!epc_add_size(cursor, (size_t)pm->ep_sdk_version_bytes, &next_cursor) || next_cursor > val_len) {
        return LP_EPC_ERR_BAD_ATTR;
    }
    if (pm->ep_sdk_version_bytes > 0u) {
        if (epc_bytes_have_nul(val + cursor, (size_t)pm->ep_sdk_version_bytes)) {
            return LP_EPC_ERR_BAD_ATTR;
        }
        pm->ep_sdk_version = (const char *)(val + cursor);
    }
    cursor = next_cursor;

    if (!epc_add_size(cursor, (size_t)pm->notes_bytes, &next_cursor) || next_cursor > val_len) {
        return LP_EPC_ERR_BAD_ATTR;
    }
    if (pm->notes_bytes > 0u) {
        if (epc_bytes_have_nul(val + cursor, (size_t)pm->notes_bytes)) {
            return LP_EPC_ERR_BAD_ATTR;
        }
        pm->notes = (const char *)(val + cursor);
    }
    cursor = next_cursor;

    if (cursor != val_len) {
        return LP_EPC_ERR_BAD_ATTR;
    }

    out->has_partition_meta = true;
    return LP_EPC_OK;
}

/* Hardware Fingerprint Verification ------------------------------------------------------------ */

int litenpu_epc_verify_hw_fingerprint(
    const litenpu_epc_parsed_t         *parsed,
    const litenpu_epc_hw_fingerprint_t *expected_hw)
{
    const litenpu_epc_hw_fingerprint_t *req;

    if (parsed == NULL || expected_hw == NULL) {
        return LP_EPC_ERR_NULL_PTR;
    }
    if (!parsed->valid) {
        return LP_EPC_ERR_BAD_HW_FINGERPRINT;
    }
    req = &parsed->hw_fp;

    if (req->hw_config_id != 0u && expected_hw->hw_config_id != 0u &&
        req->hw_config_id != expected_hw->hw_config_id) {
        return LP_EPC_ERR_HW_MISMATCH;
    }
    if (expected_hw->hw_abi_version != 0u && req->hw_abi_version != expected_hw->hw_abi_version) {
        return LP_EPC_ERR_HW_MISMATCH;
    }
    if (expected_hw->pkg_abi_version != 0u && req->pkg_abi_version != expected_hw->pkg_abi_version) {
        return LP_EPC_ERR_HW_MISMATCH;
    }
    if (expected_hw->tile_m != 0u && req->tile_m != expected_hw->tile_m) {
        return LP_EPC_ERR_HW_MISMATCH;
    }
    if (expected_hw->tile_n != 0u && req->tile_n != expected_hw->tile_n) {
        return LP_EPC_ERR_HW_MISMATCH;
    }
    if (expected_hw->tile_k != 0u && req->tile_k != expected_hw->tile_k) {
        return LP_EPC_ERR_HW_MISMATCH;
    }
    if (expected_hw->simd_k != 0u && req->simd_k != expected_hw->simd_k) {
        return LP_EPC_ERR_HW_MISMATCH;
    }
    if (expected_hw->lanes_n != 0u && req->lanes_n != expected_hw->lanes_n) {
        return LP_EPC_ERR_HW_MISMATCH;
    }
    if (expected_hw->dma_bus_width != 0u && req->dma_bus_width != expected_hw->dma_bus_width) {
        return LP_EPC_ERR_HW_MISMATCH;
    }
    if (expected_hw->num_engines != 0u && expected_hw->num_engines < req->num_engines) {
        return LP_EPC_ERR_HW_MISMATCH;
    }
    if (req->onchip_arena_bytes > 0u && expected_hw->onchip_arena_bytes < req->onchip_arena_bytes) {
        return LP_EPC_ERR_HW_MISMATCH;
    }
    if ((req->required_features_lo & ~expected_hw->required_features_lo) != 0u ||
        (req->required_features_hi & ~expected_hw->required_features_hi) != 0u) {
        return LP_EPC_ERR_HW_MISMATCH;
    }
    if (req->dtype_mask != 0u && expected_hw->dtype_mask != 0u &&
        (req->dtype_mask & ~expected_hw->dtype_mask) != 0u) {
        return LP_EPC_ERR_HW_MISMATCH;
    }

    return LP_EPC_OK;
}

int litenpu_epc_verify_hw_info(
    const litenpu_epc_parsed_t *parsed,
    const litenpu_hw_info_t    *hw_info)
{
    litenpu_epc_hw_fingerprint_t expected;

    if (parsed == NULL || hw_info == NULL) {
        return LP_EPC_ERR_NULL_PTR;
    }

    memset(&expected, 0, sizeof(expected));
    if ((hw_info->info_flags & LITENPU_HW_INFO_FLAG_CONFIG_ID_VALID) != 0u) {
        expected.hw_config_id = hw_info->hw_config_id;
    }
    expected.hw_abi_version       = hw_info->hw_abi_version;
    expected.pkg_abi_version      = LP_EPC_V6_PKG_ABI_VERSION;
    expected.tile_m               = hw_info->tile_m;
    expected.tile_n               = hw_info->tile_n;
    expected.tile_k               = hw_info->tile_k;
    expected.simd_k               = hw_info->simd_k;
    expected.lanes_n              = hw_info->lanes_n;
    expected.dma_bus_width        = hw_info->dma_bytes * 8u;
    expected.num_engines          = hw_info->num_cores;
    expected.onchip_arena_bytes   = hw_info->onchip_per_core_bytes;
    expected.required_features_lo = hw_info->feature_mask;
    expected.required_features_hi = 0u;
    expected.dtype_mask           = hw_info->dtype_mask;

    return litenpu_epc_verify_hw_fingerprint(parsed, &expected);
}

/* Main Envelope Parse & Validation Entrypoint -------------------------------------------------- */

int litenpu_epc_parse_and_validate(
    const void                         *buf,
    size_t                              buf_len,
    const litenpu_epc_hw_fingerprint_t *expected_hw,
    litenpu_epc_parsed_t               *out)
{
    const uint8_t *raw;
    const uint8_t *body;
    size_t         body_len;
    uint32_t       magic_lo;
    uint32_t       magic_hi;
    uint32_t       reserved0;
    uint32_t       calc_hdr_crc;
    uint32_t       calc_body_crc;
    uint8_t        calc_body_sha[LP_EPC_SHA256_BYTES];
    uint64_t       sum_total;
    size_t         body_off;
    uint16_t       tlv_i;
    bool           is_emb_mode;
    bool           is_ext_mode;
    bool           seen_hw_fp = false;
    bool           seen_io_desc = false;
    bool           seen_variant_table = false;
    bool           seen_wrapper_fusion = false;
    bool           seen_partition_meta = false;
    uint16_t       seen_blob_count = 0u;
    bool           any_state_inout = false;
    bool           any_prefill_tier = false;
    bool           has_mtier;
    uint16_t       i;
    int            rc;

    if (buf == NULL || out == NULL) {
        return LP_EPC_ERR_NULL_PTR;
    }

    memset(out, 0, sizeof(*out));
    raw = (const uint8_t *)buf;

    if (buf_len < (size_t)LP_EPC_HEADER_BYTES) {
        return LP_EPC_ERR_TRUNCATED;
    }

    /* 1. Envelope magic, version, header size, header CRC32. */
    magic_lo = epc_rd_u32_le(raw + LP_EPC_ENVELOPE_HEADER_OFF_MAGIC);
    magic_hi = epc_rd_u32_le(raw + LP_EPC_ENVELOPE_HEADER_OFF_MAGIC + 4u);
    if (magic_lo != LP_EPC_MAGIC_U32_LO || magic_hi != LP_EPC_MAGIC_U32_HI) {
        return LP_EPC_ERR_BAD_MAGIC;
    }

    out->header.format_version = epc_rd_u16_le(raw + LP_EPC_ENVELOPE_HEADER_OFF_FORMAT_VERSION);
    if (out->header.format_version != LP_EPC_FORMAT_VERSION) {
        return LP_EPC_ERR_BAD_VERSION;
    }

    out->header.header_bytes = epc_rd_u16_le(raw + LP_EPC_ENVELOPE_HEADER_OFF_HEADER_BYTES);
    if (out->header.header_bytes != LP_EPC_HEADER_BYTES) {
        return LP_EPC_ERR_BAD_HEADER;
    }

    out->header.header_crc32 = epc_rd_u32_le(raw + LP_EPC_ENVELOPE_HEADER_OFF_HEADER_CRC32);
    calc_hdr_crc = litenpu_epc_crc32(raw, (size_t)LP_EPC_HEADER_CRC_COVERED_BYTES);
    if (calc_hdr_crc != out->header.header_crc32) {
        return LP_EPC_ERR_HEADER_CRC;
    }

    /* 2. Decode remaining header fields and enforce limits/overflow/bounds. */
    out->header.flags                = epc_rd_u32_le(raw + LP_EPC_ENVELOPE_HEADER_OFF_FLAGS);
    out->header.total_bytes          = epc_rd_u64_le(raw + LP_EPC_ENVELOPE_HEADER_OFF_TOTAL_BYTES);
    out->header.body_bytes           = epc_rd_u64_le(raw + LP_EPC_ENVELOPE_HEADER_OFF_BODY_BYTES);
    out->header.payload_crc32        = epc_rd_u32_le(raw + LP_EPC_ENVELOPE_HEADER_OFF_PAYLOAD_CRC32);
    out->header.tlv_count            = epc_rd_u16_le(raw + LP_EPC_ENVELOPE_HEADER_OFF_TLV_COUNT);
    out->header.variant_count        = epc_rd_u16_le(raw + LP_EPC_ENVELOPE_HEADER_OFF_VARIANT_COUNT);
    out->header.io_count             = epc_rd_u16_le(raw + LP_EPC_ENVELOPE_HEADER_OFF_IO_COUNT);
    out->header.blob_count           = epc_rd_u16_le(raw + LP_EPC_ENVELOPE_HEADER_OFF_BLOB_COUNT);
    out->header.hw_config_id         = epc_rd_u32_le(raw + LP_EPC_ENVELOPE_HEADER_OFF_HW_CONFIG_ID);
    out->header.required_features_lo = epc_rd_u32_le(raw + LP_EPC_ENVELOPE_HEADER_OFF_REQUIRED_FEATURES_LO);
    out->header.required_features_hi = epc_rd_u32_le(raw + LP_EPC_ENVELOPE_HEADER_OFF_REQUIRED_FEATURES_HI);
    memcpy(out->header.payload_sha256, raw + LP_EPC_ENVELOPE_HEADER_OFF_PAYLOAD_SHA256, LP_EPC_SHA256_BYTES);
    reserved0 = epc_rd_u32_le(raw + LP_EPC_ENVELOPE_HEADER_OFF_RESERVED0);

    if (reserved0 != 0u) {
        return LP_EPC_ERR_RESERVED_NONZERO;
    }
    if ((out->header.flags & ~LP_EPC_FLAG_ALL_MASK) != 0u) {
        return LP_EPC_ERR_BAD_FLAGS;
    }
    if (!epc_add_u64((uint64_t)LP_EPC_HEADER_BYTES, out->header.body_bytes, &sum_total)) {
        return LP_EPC_ERR_OVERFLOW;
    }
    if (out->header.total_bytes > (uint64_t)LP_EPC_MAX_TOTAL_BYTES ||
        out->header.body_bytes > (uint64_t)(LP_EPC_MAX_TOTAL_BYTES - LP_EPC_HEADER_BYTES)) {
        return LP_EPC_ERR_OVERFLOW;
    }
    if (sum_total != out->header.total_bytes) {
        return LP_EPC_ERR_BAD_HEADER;
    }
    if (out->header.total_bytes > (uint64_t)buf_len) {
        return LP_EPC_ERR_TRUNCATED;
    }
    if (out->header.total_bytes != (uint64_t)buf_len) {
        return LP_EPC_ERR_BAD_HEADER;
    }
    if ((out->header.body_bytes % (uint64_t)LP_EPC_TLV_ALIGN_BYTES) != 0u) {
        return LP_EPC_ERR_TLV_BOUNDS;
    }
    if ((uint32_t)out->header.tlv_count > LP_EPC_MAX_TLV_COUNT ||
        (uint32_t)out->header.variant_count > LP_EPC_MAX_VARIANTS ||
        (uint32_t)out->header.io_count > LP_EPC_MAX_IOS ||
        (uint32_t)out->header.blob_count > LP_EPC_MAX_BLOBS) {
        return LP_EPC_ERR_LIMIT_EXCEEDED;
    }
    if (out->header.variant_count == 0u) {
        return LP_EPC_ERR_BAD_VARIANT;
    }
    if (out->header.io_count == 0u) {
        return LP_EPC_ERR_BAD_IO_DESC;
    }

    is_emb_mode = (out->header.flags & LP_EPC_FLAG_EMBEDDED_BLOBS) != 0u;
    is_ext_mode = (out->header.flags & LP_EPC_FLAG_EXTERNAL_SIDECARS) != 0u;
    if (is_emb_mode == is_ext_mode) {
        return LP_EPC_ERR_BAD_FLAGS;
    }
    if ((out->header.flags & LP_EPC_FLAG_HAS_SHA256) == 0u) {
        return LP_EPC_ERR_BAD_FLAGS;
    }

    body     = raw + LP_EPC_HEADER_BYTES;
    body_len = (size_t)out->header.body_bytes;

    /* 3. Verify body CRC32 and SHA-256 before inspecting TLV contents. */
    calc_body_crc = litenpu_epc_crc32(body, body_len);
    if (calc_body_crc != out->header.payload_crc32) {
        return LP_EPC_ERR_PAYLOAD_CRC;
    }

    litenpu_epc_sha256(body, body_len, calc_body_sha);
    if (!epc_ct_memeq(calc_body_sha, out->header.payload_sha256, LP_EPC_SHA256_BYTES)) {
        return LP_EPC_ERR_PAYLOAD_SHA256;
    }

    /* 4. Walk 8-byte aligned TLV records with overflow-safe bounds checks. */
    body_off = 0u;
    for (tlv_i = 0u; tlv_i < out->header.tlv_count; ++tlv_i) {
        const uint8_t *th;
        uint16_t tag;
        uint16_t tlv_flags;
        uint32_t tlv_ver;
        uint64_t val_bytes_u64;
        size_t   rem;
        size_t   val_len;
        size_t   pad_len;
        const uint8_t *val_ptr;
        uint64_t val_env_off;

        if (body_len - body_off < (size_t)LP_EPC_TLV_HEADER_BYTES) {
            return LP_EPC_ERR_TLV_BOUNDS;
        }

        th            = body + body_off;
        tag           = epc_rd_u16_le(th + LP_EPC_TLV_HEADER_OFF_TAG);
        tlv_flags     = epc_rd_u16_le(th + LP_EPC_TLV_HEADER_OFF_FLAGS);
        tlv_ver       = epc_rd_u32_le(th + LP_EPC_TLV_HEADER_OFF_VERSION);
        val_bytes_u64 = epc_rd_u64_le(th + LP_EPC_TLV_HEADER_OFF_VALUE_BYTES);

        if ((tlv_flags & (uint16_t)(~LP_EPC_TLV_FLAG_ALL_MASK)) != 0u) {
            return LP_EPC_ERR_BAD_FLAGS;
        }
        if (val_bytes_u64 > UINT64_MAX - (uint64_t)LP_EPC_TLV_HEADER_BYTES - (uint64_t)LP_EPC_TLV_ALIGN_BYTES) {
            return LP_EPC_ERR_OVERFLOW;
        }

        rem = body_len - body_off - (size_t)LP_EPC_TLV_HEADER_BYTES;
        if (val_bytes_u64 > (uint64_t)rem) {
            return LP_EPC_ERR_TLV_BOUNDS;
        }
        val_len = (size_t)val_bytes_u64;
        pad_len = ((size_t)LP_EPC_TLV_ALIGN_BYTES - (val_len % (size_t)LP_EPC_TLV_ALIGN_BYTES)) %
                  (size_t)LP_EPC_TLV_ALIGN_BYTES;
        if (pad_len > rem - val_len) {
            return LP_EPC_ERR_TLV_BOUNDS;
        }

        val_ptr     = th + LP_EPC_TLV_HEADER_BYTES;
        val_env_off = (uint64_t)LP_EPC_HEADER_BYTES + (uint64_t)body_off + (uint64_t)LP_EPC_TLV_HEADER_BYTES;

        if (pad_len > 0u && !epc_bytes_all_zero(val_ptr + val_len, pad_len)) {
            return LP_EPC_ERR_TLV_PADDING_NONZERO;
        }

        switch (tag) {
        case LP_EPC_TLV_TAG_HW_FINGERPRINT:
            if (seen_hw_fp) {
                return LP_EPC_ERR_TLV_DUPLICATE;
            }
            if (tlv_ver != LP_EPC_TLV_VERSION_HW_FINGERPRINT) {
                return LP_EPC_ERR_BAD_VERSION;
            }
            rc = epc_parse_tlv_hw_fingerprint(val_ptr, val_len, out);
            if (rc != LP_EPC_OK) {
                return rc;
            }
            seen_hw_fp = true;
            break;

        case LP_EPC_TLV_TAG_IO_DESC:
            if (seen_io_desc) {
                return LP_EPC_ERR_TLV_DUPLICATE;
            }
            if (tlv_ver != LP_EPC_TLV_VERSION_IO_DESC) {
                return LP_EPC_ERR_BAD_VERSION;
            }
            rc = epc_parse_tlv_io_desc(val_ptr, val_len, out);
            if (rc != LP_EPC_OK) {
                return rc;
            }
            seen_io_desc = true;
            break;

        case LP_EPC_TLV_TAG_VARIANT_TABLE:
            if (seen_variant_table) {
                return LP_EPC_ERR_TLV_DUPLICATE;
            }
            if (tlv_ver != LP_EPC_TLV_VERSION_VARIANT_TABLE) {
                return LP_EPC_ERR_BAD_VERSION;
            }
            rc = epc_parse_tlv_variant_table(val_ptr, val_len, out);
            if (rc != LP_EPC_OK) {
                return rc;
            }
            seen_variant_table = true;
            break;

        case LP_EPC_TLV_TAG_V6_PKG_BLOB:
            if (tlv_ver != LP_EPC_TLV_VERSION_V6_PKG_BLOB) {
                return LP_EPC_ERR_BAD_VERSION;
            }
            rc = epc_parse_tlv_v6_pkg_blob(val_ptr, val_len, val_env_off, &seen_blob_count, out);
            if (rc != LP_EPC_OK) {
                return rc;
            }
            break;

        case LP_EPC_TLV_TAG_WRAPPER_FUSION:
            if (seen_wrapper_fusion) {
                return LP_EPC_ERR_TLV_DUPLICATE;
            }
            if (tlv_ver != LP_EPC_TLV_VERSION_WRAPPER_FUSION) {
                return LP_EPC_ERR_BAD_VERSION;
            }
            rc = epc_parse_tlv_wrapper_fusion(val_ptr, val_len, out);
            if (rc != LP_EPC_OK) {
                return rc;
            }
            seen_wrapper_fusion = true;
            break;

        case LP_EPC_TLV_TAG_PARTITION_META:
            if (seen_partition_meta) {
                return LP_EPC_ERR_TLV_DUPLICATE;
            }
            if (tlv_ver != LP_EPC_TLV_VERSION_PARTITION_META) {
                return LP_EPC_ERR_BAD_VERSION;
            }
            rc = epc_parse_tlv_partition_meta(val_ptr, val_len, out);
            if (rc != LP_EPC_OK) {
                return rc;
            }
            seen_partition_meta = true;
            break;

        default:
            if ((tlv_flags & LP_EPC_TLV_FLAG_REQUIRED) != 0u) {
                return LP_EPC_ERR_TLV_UNKNOWN_REQUIRED;
            }
            out->unknown_optional_tlv_count++;
            break;
        }

        body_off += (size_t)LP_EPC_TLV_HEADER_BYTES + val_len + pad_len;
    }

    if (body_off != body_len) {
        return LP_EPC_ERR_TLV_BOUNDS;
    }
    if (!seen_hw_fp || !seen_io_desc || !seen_variant_table) {
        return LP_EPC_ERR_TLV_MISSING_REQUIRED;
    }
    if (seen_blob_count != out->header.blob_count) {
        return LP_EPC_ERR_BAD_BLOB;
    }
    if (is_emb_mode && out->header.blob_count == 0u) {
        return LP_EPC_ERR_TLV_MISSING_REQUIRED;
    }
    if (is_ext_mode && out->header.blob_count != 0u) {
        return LP_EPC_ERR_BAD_BLOB;
    }
    /* Require contiguous blob indices [0..blob_count-1]. */
    for (i = 0u; i < seen_blob_count; ++i) {
        if (!out->blobs[i].present) {
            return LP_EPC_ERR_BAD_BLOB;
        }
    }
    out->blob_count = seen_blob_count;

    /* 5. Cross-TLV semantic & integrity validation. */
    for (i = 0u; i < out->io_count; ++i) {
        if (out->ios[i].direction == LP_EPC_IO_DIR_STATE_INOUT) {
            any_state_inout = true;
        }
    }

    for (i = 0u; i < out->variant_table.variant_count; ++i) {
        litenpu_epc_variant_t *var = &out->variants[i];
        bool var_is_emb = (var->flags & LP_EPC_VARIANT_FLAG_EMBEDDED) != 0u;
        if (var_is_emb != is_emb_mode) {
            return LP_EPC_ERR_BAD_FLAGS;
        }
        if (var->role == LP_EPC_VARIANT_ROLE_PREFILL_TIER) {
            any_prefill_tier = true;
        }
        if (var_is_emb) {
            const litenpu_epc_blob_t *blob;
            uint64_t end_off;

            if (var->blob_index >= out->blob_count) {
                return LP_EPC_ERR_BAD_VARIANT;
            }
            blob = &out->blobs[var->blob_index];
            if (!blob->present) {
                return LP_EPC_ERR_BAD_BLOB;
            }
            if (var->pkg_byte_length != blob->pkg_byte_length ||
                var->pkg_crc32 != blob->pkg_crc32 ||
                !epc_ct_memeq(var->pkg_sha256, blob->pkg_sha256, LP_EPC_SHA256_BYTES)) {
                return LP_EPC_ERR_BAD_BLOB;
            }
            if (var->pkg_byte_offset != 0u) {
                if (!epc_add_u64(var->pkg_byte_offset, var->pkg_byte_length, &end_off) ||
                    end_off > out->header.total_bytes ||
                    var->pkg_byte_offset != blob->data_offset) {
                    return LP_EPC_ERR_BAD_VARIANT;
                }
            }
            var->resolved_blob_offset = blob->data_offset;
        } else {
            var->resolved_blob_offset = 0u;
        }
    }

    has_mtier = (out->variant_table.num_m_tiers > 0u) || any_prefill_tier;

    /* Validate envelope flags against parsed TLV contents. */
    if (((out->header.flags & LP_EPC_FLAG_HAS_WRAPPER_FUSION) != 0u) != seen_wrapper_fusion) {
        return LP_EPC_ERR_BAD_FLAGS;
    }
    if (((out->header.flags & LP_EPC_FLAG_HAS_STATE_INOUT) != 0u) != any_state_inout) {
        return LP_EPC_ERR_BAD_FLAGS;
    }
    if (((out->header.flags & LP_EPC_FLAG_SHARDED) != 0u) != (out->variant_table.num_shards > 1u)) {
        return LP_EPC_ERR_BAD_FLAGS;
    }
    if (((out->header.flags & LP_EPC_FLAG_HAS_MTIER) != 0u) != has_mtier) {
        return LP_EPC_ERR_BAD_FLAGS;
    }

    out->envelope_buf = raw;
    out->envelope_len = buf_len;
    out->valid        = true;

    /* 6. Optional target hardware fingerprint verification. */
    if (expected_hw != NULL) {
        rc = litenpu_epc_verify_hw_fingerprint(out, expected_hw);
        if (rc != LP_EPC_OK) {
            out->valid = false;
            return rc;
        }
    }

    return LP_EPC_OK;
}

/* Validated Slice & Blob Accessors ------------------------------------------------------------- */

int litenpu_epc_get_variant_blob(
    const litenpu_epc_parsed_t *parsed,
    uint16_t                    variant_index,
    const uint8_t             **out_pkg_data,
    size_t                     *out_pkg_len)
{
    const litenpu_epc_variant_t *var;
    const litenpu_epc_blob_t *blob;
    uint64_t end_off;

    if (parsed == NULL || out_pkg_data == NULL || out_pkg_len == NULL) {
        return LP_EPC_ERR_NULL_PTR;
    }
    if (!parsed->valid || parsed->envelope_buf == NULL) {
        return LP_EPC_ERR_BAD_HEADER;
    }
    if (variant_index >= parsed->variant_table.variant_count) {
        return LP_EPC_ERR_BAD_VARIANT;
    }

    var = &parsed->variants[variant_index];
    if ((var->flags & LP_EPC_VARIANT_FLAG_EMBEDDED) == 0u) {
        return LP_EPC_ERR_BAD_VARIANT;
    }
    if ((uint32_t)var->blob_index >= LP_EPC_MAX_BLOBS) {
        return LP_EPC_ERR_BAD_BLOB;
    }
    blob = &parsed->blobs[var->blob_index];
    if (!blob->present || blob->data_ptr == NULL) {
        return LP_EPC_ERR_BAD_BLOB;
    }
    if (!epc_add_u64(blob->data_offset, blob->pkg_byte_length, &end_off) ||
        end_off > (uint64_t)parsed->envelope_len) {
        return LP_EPC_ERR_OVERFLOW;
    }

    *out_pkg_data = blob->data_ptr;
    *out_pkg_len  = (size_t)blob->pkg_byte_length;
    return LP_EPC_OK;
}

int litenpu_epc_get_out_map_entry(
    const litenpu_epc_parsed_t  *parsed,
    uint16_t                     index,
    litenpu_epc_out_map_entry_t *out_entry)
{
    const uint8_t *mp;

    if (parsed == NULL || out_entry == NULL) {
        return LP_EPC_ERR_NULL_PTR;
    }
    if (!parsed->valid || index >= parsed->variant_table.out_map_count ||
        parsed->variant_table.out_map_raw == NULL) {
        return LP_EPC_ERR_BAD_VARIANT;
    }

    mp = parsed->variant_table.out_map_raw + ((size_t)index * (size_t)LP_EPC_OUT_MAP_ENTRY_BYTES);
    out_entry->out_idx      = epc_rd_u32_le(mp + LP_EPC_OUT_MAP_ENTRY_OFF_OUT_IDX);
    out_entry->mode         = epc_rd_u32_le(mp + LP_EPC_OUT_MAP_ENTRY_OFF_MODE);
    out_entry->axis         = epc_rd_u32_le(mp + LP_EPC_OUT_MAP_ENTRY_OFF_AXIS);
    out_entry->slice_offset = epc_rd_u32_le(mp + LP_EPC_OUT_MAP_ENTRY_OFF_SLICE_OFFSET);
    out_entry->slice_length = epc_rd_u32_le(mp + LP_EPC_OUT_MAP_ENTRY_OFF_SLICE_LENGTH);
    return LP_EPC_OK;
}

int litenpu_epc_get_shard_in_offset(
    const litenpu_epc_parsed_t *parsed,
    uint16_t                    index,
    uint32_t                   *out_val)
{
    if (parsed == NULL || out_val == NULL) {
        return LP_EPC_ERR_NULL_PTR;
    }
    if (!parsed->valid || index >= parsed->variant_table.shard_in_offset_count ||
        parsed->variant_table.shard_in_offsets_raw == NULL) {
        return LP_EPC_ERR_BAD_VARIANT;
    }
    *out_val = epc_rd_u32_le(parsed->variant_table.shard_in_offsets_raw + ((size_t)index * sizeof(uint32_t)));
    return LP_EPC_OK;
}

int litenpu_epc_get_shard_in_index(
    const litenpu_epc_parsed_t *parsed,
    uint16_t                    index,
    uint32_t                   *out_val)
{
    if (parsed == NULL || out_val == NULL) {
        return LP_EPC_ERR_NULL_PTR;
    }
    if (!parsed->valid || index >= parsed->variant_table.shard_in_index_count ||
        parsed->variant_table.shard_in_indices_raw == NULL) {
        return LP_EPC_ERR_BAD_VARIANT;
    }
    *out_val = epc_rd_u32_le(parsed->variant_table.shard_in_indices_raw + ((size_t)index * sizeof(uint32_t)));
    return LP_EPC_OK;
}

int litenpu_epc_get_shard_out_offset(
    const litenpu_epc_parsed_t *parsed,
    uint16_t                    index,
    uint32_t                   *out_val)
{
    if (parsed == NULL || out_val == NULL) {
        return LP_EPC_ERR_NULL_PTR;
    }
    if (!parsed->valid || index >= parsed->variant_table.shard_out_offset_count ||
        parsed->variant_table.shard_out_offsets_raw == NULL) {
        return LP_EPC_ERR_BAD_VARIANT;
    }
    *out_val = epc_rd_u32_le(parsed->variant_table.shard_out_offsets_raw + ((size_t)index * sizeof(uint32_t)));
    return LP_EPC_OK;
}

int litenpu_epc_get_wrapper_out_scale_bits(
    const litenpu_epc_parsed_t *parsed,
    uint16_t                    output_index,
    uint32_t                   *out_bits)
{
    if (parsed == NULL || out_bits == NULL) {
        return LP_EPC_ERR_NULL_PTR;
    }
    if (!parsed->valid || !parsed->has_wrapper_fusion ||
        output_index >= parsed->wrapper_fusion.num_outputs ||
        parsed->wrapper_fusion.out_scales_raw == NULL) {
        return LP_EPC_ERR_BAD_WRAPPER_FUSION;
    }
    *out_bits = epc_rd_u32_le(
        parsed->wrapper_fusion.out_scales_raw + ((size_t)output_index * sizeof(uint32_t)));
    return LP_EPC_OK;
}

int litenpu_epc_get_wrapper_out_cast(
    const litenpu_epc_parsed_t *parsed,
    uint16_t                    output_index,
    int16_t                    *out_cast)
{
    if (parsed == NULL || out_cast == NULL) {
        return LP_EPC_ERR_NULL_PTR;
    }
    if (!parsed->valid || !parsed->has_wrapper_fusion ||
        output_index >= parsed->wrapper_fusion.num_outputs) {
        return LP_EPC_ERR_BAD_WRAPPER_FUSION;
    }
    if (parsed->wrapper_fusion.out_casts_raw != NULL) {
        *out_cast = epc_rd_i16_le(
            parsed->wrapper_fusion.out_casts_raw + ((size_t)output_index * sizeof(int16_t)));
    } else {
        *out_cast = parsed->wrapper_fusion.out_cast;
    }
    return LP_EPC_OK;
}

int litenpu_epc_get_wrapper_out_bias_order(
    const litenpu_epc_parsed_t *parsed,
    uint16_t                    output_index,
    uint8_t                    *out_order)
{
    if (parsed == NULL || out_order == NULL) {
        return LP_EPC_ERR_NULL_PTR;
    }
    if (!parsed->valid || !parsed->has_wrapper_fusion ||
        output_index >= parsed->wrapper_fusion.num_outputs) {
        return LP_EPC_ERR_BAD_WRAPPER_FUSION;
    }
    if (parsed->wrapper_fusion.out_bias_order_raw != NULL) {
        *out_order = parsed->wrapper_fusion.out_bias_order_raw[output_index];
    } else {
        *out_order = LP_EPC_WRAPPER_OUT_BIAS_ORDER_NONE;
    }
    return LP_EPC_OK;
}

int litenpu_epc_get_wrapper_out_bias(
    const litenpu_epc_parsed_t     *parsed,
    uint16_t                        bias_index,
    litenpu_epc_wrapper_out_bias_t *out_bias)
{
    const uint8_t *base;
    size_t         total_bytes;
    size_t         cursor = 0u;
    uint16_t       i;

    if (parsed == NULL || out_bias == NULL) {
        return LP_EPC_ERR_NULL_PTR;
    }
    if (!parsed->valid || !parsed->has_wrapper_fusion ||
        bias_index >= parsed->wrapper_fusion.out_bias_count ||
        parsed->wrapper_fusion.out_biases_raw == NULL) {
        return LP_EPC_ERR_BAD_WRAPPER_FUSION;
    }

    base        = parsed->wrapper_fusion.out_biases_raw;
    total_bytes = parsed->wrapper_fusion.out_biases_bytes;

    for (i = 0u; i <= bias_index; ++i) {
        const uint8_t *bp;
        uint32_t data_bytes;
        uint16_t name_bytes;
        size_t   next_cursor;

        if (!epc_add_size(cursor, (size_t)LP_EPC_WRAPPER_OUT_BIAS_HEADER_BYTES, &next_cursor) ||
            next_cursor > total_bytes) {
            return LP_EPC_ERR_BAD_WRAPPER_FUSION;
        }
        bp         = base + cursor;
        data_bytes = epc_rd_u32_le(bp + LP_EPC_WRAPPER_OUT_BIAS_HEADER_OFF_DATA_BYTES);
        name_bytes = epc_rd_u16_le(bp + LP_EPC_WRAPPER_OUT_BIAS_HEADER_OFF_NAME_BYTES);

        cursor = next_cursor;
        if (!epc_add_size(cursor, (size_t)name_bytes, &next_cursor) || next_cursor > total_bytes) {
            return LP_EPC_ERR_BAD_WRAPPER_FUSION;
        }
        if (i == bias_index) {
            out_bias->output_index = epc_rd_u16_le(bp + LP_EPC_WRAPPER_OUT_BIAS_HEADER_OFF_OUTPUT_INDEX);
            out_bias->bias_order   = bp[LP_EPC_WRAPPER_OUT_BIAS_HEADER_OFF_BIAS_ORDER];
            out_bias->elem_dtype   = bp[LP_EPC_WRAPPER_OUT_BIAS_HEADER_OFF_ELEM_DTYPE];
            out_bias->elem_count   = epc_rd_u32_le(bp + LP_EPC_WRAPPER_OUT_BIAS_HEADER_OFF_ELEM_COUNT);
            out_bias->data_bytes   = data_bytes;
            out_bias->name_bytes   = name_bytes;
            out_bias->name         = (name_bytes > 0u) ? (const char *)(base + cursor) : NULL;
        }
        cursor = next_cursor;
        if (!epc_add_size(cursor, (size_t)data_bytes, &next_cursor) || next_cursor > total_bytes) {
            return LP_EPC_ERR_BAD_WRAPPER_FUSION;
        }
        if (i == bias_index) {
            out_bias->data_ptr = base + cursor;
            return LP_EPC_OK;
        }
        cursor = next_cursor;
    }

    return LP_EPC_ERR_BAD_WRAPPER_FUSION;
}
