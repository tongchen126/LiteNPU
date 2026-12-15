/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Model package loaders: Memory / Embedded C Array / SPI Flash MMAP / Host Upload
 * and Framed "LXSL" Runtime Serial Loader with CRC32 + ACK/NAK flow control (Unit U6).
 */

#include <stdbool.h>
#include <stddef.h>

#include "litenpu_runtime.h"

#if defined(__has_include)
#  if __has_include(<generated/csr.h>)
#    include <generated/csr.h>
#  endif
#endif

static int read_exact_bytes(
    litenpu_uart_getc_fn getc_fn,
    uint32_t             timeout_loops,
    uint8_t             *buf,
    size_t               len)
{
    for (size_t i = 0; i < len; ++i) {
        int rc = getc_fn(&buf[i], timeout_loops);
        if (rc != LITENPU_OK) {
            return LITENPU_ERR_IO;
        }
    }
    return LITENPU_OK;
}

static int drain_bytes(
    litenpu_uart_getc_fn getc_fn,
    uint32_t             timeout_loops,
    size_t               len)
{
    uint8_t dummy = 0u;
    for (size_t i = 0; i < len; ++i) {
        if (getc_fn(&dummy, timeout_loops) != LITENPU_OK) {
            return LITENPU_ERR_IO;
        }
    }
    return LITENPU_OK;
}

static inline uint16_t decode_le16(const uint8_t b[2])
{
    return (uint16_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8));
}

static inline uint32_t decode_le32(const uint8_t b[4])
{
    return ((uint32_t)b[0]) |
           (((uint32_t)b[1]) << 8) |
           (((uint32_t)b[2]) << 16) |
           (((uint32_t)b[3]) << 24);
}

int litenpu_load_from_memory(
    const void *src_addr,
    size_t      src_max_bytes,
    void       *dst_addr,
    size_t      dst_capacity,
    size_t     *loaded_bytes_out)
{
    if (src_addr == NULL || dst_addr == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (((uintptr_t)dst_addr & (LITENPU_ALIGN_BYTES - 1u)) != 0u) {
        return LITENPU_ERR_ALIGNMENT;
    }
    if (src_max_bytes < sizeof(litenpu_pkg_header_t)) { /* includes 0: unbounded length is not allowed */
        return LITENPU_ERR_PKG_TRUNCATED;
    }

    litenpu_pkg_header_t hdr;
    litenpu_memcpy(&hdr, src_addr, sizeof(hdr));
    if (hdr.magic != LITENPU_PKG_MAGIC) {
        return LITENPU_ERR_BAD_MAGIC;
    }
    if (!litenpu_pkg_abi_supported(hdr.abi_version)) {
        return LITENPU_ERR_BAD_ABI;
    }

    uint32_t pkg_total = 0u;
    int layout_rc = litenpu_pkg_layout(&hdr, NULL, NULL, &pkg_total);
    if (layout_rc != LITENPU_OK) {
        return layout_rc;
    }
    size_t pkg_bytes = (size_t)pkg_total;
    if (pkg_bytes < sizeof(litenpu_pkg_header_t)) {
        return LITENPU_ERR_PKG_TRUNCATED;
    }
    if (pkg_bytes > src_max_bytes) {
        return LITENPU_ERR_PKG_TRUNCATED;
    }
    if (pkg_bytes > dst_capacity) {
        return LITENPU_ERR_BOUNDS;
    }

    if (dst_addr != src_addr) {
        litenpu_memmove(dst_addr, src_addr, pkg_bytes);
    }

    const uint8_t *dst_u8 = (const uint8_t *)dst_addr;
    uint32_t calc_crc = litenpu_crc32(
        dst_u8 + sizeof(litenpu_pkg_header_t),
        pkg_bytes - sizeof(litenpu_pkg_header_t)
    );
    if (calc_crc != hdr.payload_crc32) {
        return LITENPU_ERR_CRC_MISMATCH;
    }

    litenpu_hal_sync_for_device(dst_addr, (uint32_t)pkg_bytes);
    if (loaded_bytes_out != NULL) {
        *loaded_bytes_out = pkg_bytes;
    }
    return LITENPU_OK;
}

int litenpu_serial_recv_frame(
    litenpu_uart_getc_fn getc_fn,
    uint32_t             timeout_loops,
    uint8_t             *cmd_out,
    uint16_t            *seq_out,
    uint32_t            *chunk_len_out,
    uint32_t            *total_bytes_out,
    uint8_t             *payload_dst,
    size_t               payload_capacity,
    uint32_t            *rx_crc_out)
{
    if (getc_fn == NULL || cmd_out == NULL || seq_out == NULL ||
        chunk_len_out == NULL || total_bytes_out == NULL || rx_crc_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    /* Hunt for 4-byte little-endian sync word "LXSL" (0x4C58534C) */
    uint32_t window = 0u;
    uint32_t bytes_scanned = 0u;
    for (;;) {
        uint8_t ch = 0u;
        if (getc_fn(&ch, timeout_loops) != LITENPU_OK) {
            return LITENPU_ERR_IO;
        }
        window = (window >> 8) | (((uint32_t)ch) << 24);
        bytes_scanned++;
        if (bytes_scanned >= 4u && window == LITENPU_SERIAL_SYNC) {
            break;
        }
        if (bytes_scanned > 65536u) {
            return LITENPU_ERR_BAD_MAGIC;
        }
    }

    uint8_t meta[11];
    if (read_exact_bytes(getc_fn, timeout_loops, meta, sizeof(meta)) != LITENPU_OK) {
        return LITENPU_ERR_IO;
    }

    uint8_t  cmd         = meta[0];
    uint16_t seq         = decode_le16(&meta[1]);
    uint32_t chunk_len   = decode_le32(&meta[3]);
    uint32_t total_bytes = decode_le32(&meta[7]);

    *cmd_out         = cmd;
    *seq_out         = seq;
    *chunk_len_out   = chunk_len;
    *total_bytes_out = total_bytes;

    if ((size_t)chunk_len > payload_capacity || (chunk_len > 0u && payload_dst == NULL)) {
        /* Drain trailing payload + CRC so stream stays aligned for retry */
        if (chunk_len <= (1024u * 1024u)) {
            (void)drain_bytes(getc_fn, timeout_loops, (size_t)chunk_len + 4u);
        }
        return LITENPU_ERR_BOUNDS;
    }

    if (chunk_len > 0u) {
        if (read_exact_bytes(getc_fn, timeout_loops, payload_dst, (size_t)chunk_len) != LITENPU_OK) {
            return LITENPU_ERR_IO;
        }
    }

    uint8_t crc_raw[4];
    if (read_exact_bytes(getc_fn, timeout_loops, crc_raw, sizeof(crc_raw)) != LITENPU_OK) {
        return LITENPU_ERR_IO;
    }
    *rx_crc_out = decode_le32(crc_raw);

    uint32_t calc_crc = litenpu_crc32(payload_dst, (size_t)chunk_len);
    if (calc_crc != *rx_crc_out) {
        return LITENPU_ERR_CRC_MISMATCH;
    }
    return LITENPU_OK;
}

int litenpu_serial_load_buffer(
    litenpu_uart_getc_fn getc_fn,
    litenpu_uart_putc_fn putc_fn,
    uint32_t             timeout_loops,
    uint32_t             max_retries,
    void                *dst_buf,
    size_t               dst_capacity,
    uint8_t             *cmd_out,
    size_t              *received_bytes_out)
{
    if (getc_fn == NULL || putc_fn == NULL || (dst_capacity > 0u && dst_buf == NULL)) {
        return LITENPU_ERR_NULL_PTR;
    }

    uint8_t *dst_u8       = (uint8_t *)dst_buf;
    size_t   offset       = 0u;
    size_t   expected_tot = 0u;
    uint16_t expected_seq = 0u;
    uint8_t  locked_cmd   = 0u;
    uint32_t retries      = 0u;
    bool     started      = false;

    for (;;) {
        uint8_t  cmd         = 0u;
        uint16_t seq         = 0u;
        uint32_t chunk_len   = 0u;
        uint32_t total_bytes = 0u;
        uint32_t rx_crc      = 0u;

        size_t rem_cap = (offset <= dst_capacity) ? (dst_capacity - offset) : 0u;
        int rc = litenpu_serial_recv_frame(
            getc_fn,
            timeout_loops,
            &cmd,
            &seq,
            &chunk_len,
            &total_bytes,
            (dst_u8 != NULL) ? (dst_u8 + offset) : NULL,
            rem_cap,
            &rx_crc
        );

        if (rc == LITENPU_ERR_IO || rc == LITENPU_ERR_BAD_MAGIC) {
            return rc;
        }

        if (rc != LITENPU_OK) {
            putc_fn((uint8_t)LITENPU_SERIAL_NAK);
            if (++retries > max_retries) {
                return rc;
            }
            continue;
        }

        /* Validate sequence continuity and total_bytes consistency across chunks */
        if (!started) {
            if (seq != 0u || (size_t)total_bytes > dst_capacity ||
                (size_t)chunk_len > (size_t)total_bytes ||
                (total_bytes > 0u && chunk_len == 0u)) {
                putc_fn((uint8_t)LITENPU_SERIAL_NAK);
                if (++retries > max_retries) {
                    return LITENPU_ERR_BOUNDS;
                }
                continue;
            }
            locked_cmd   = cmd;
            expected_tot = (size_t)total_bytes;
            started      = true;
        } else {
            if (cmd != locked_cmd || seq != expected_seq ||
                (size_t)total_bytes != expected_tot ||
                chunk_len == 0u ||
                (offset + (size_t)chunk_len) > expected_tot) {
                putc_fn((uint8_t)LITENPU_SERIAL_NAK);
                if (++retries > max_retries) {
                    return LITENPU_ERR_BOUNDS;
                }
                continue;
            }
        }

        /* Valid chunk received: ACK and advance stream cursor */
        putc_fn((uint8_t)LITENPU_SERIAL_ACK);
        retries = 0u;
        offset += (size_t)chunk_len;
        expected_seq++;

        if (offset >= expected_tot) {
            break;
        }
    }

    if (expected_tot > 0u) {
        litenpu_hal_sync_for_device(dst_buf, (uint32_t)expected_tot);
    }
    if (cmd_out != NULL) {
        *cmd_out = locked_cmd;
    }
    if (received_bytes_out != NULL) {
        *received_bytes_out = expected_tot;
    }
    return LITENPU_OK;
}

#ifdef CSR_UART_BASE
static int litex_hw_uart_getc(uint8_t *ch, uint32_t timeout_loops)
{
    uint32_t loops = 0u;
    while (uart_rxempty_read()) {
        if (timeout_loops != 0u && ++loops >= timeout_loops) {
            return LITENPU_ERR_IO;
        }
    }
    *ch = (uint8_t)uart_rxtx_read();
    uart_ev_pending_write(2u); /* UART_EV_RX = bit 1 */
    return LITENPU_OK;
}

static void litex_hw_uart_putc(uint8_t ch)
{
    while (uart_txfull_read()) {
    }
    uart_rxtx_write((uint32_t)ch);
}
#endif

int litenpu_serial_load_litex_uart(
    uint32_t timeout_loops,
    uint32_t max_retries,
    void    *dst_buf,
    size_t   dst_capacity,
    uint8_t *cmd_out,
    size_t  *received_bytes_out)
{
#ifdef CSR_UART_BASE
    return litenpu_serial_load_buffer(
        litex_hw_uart_getc,
        litex_hw_uart_putc,
        timeout_loops,
        max_retries,
        dst_buf,
        dst_capacity,
        cmd_out,
        received_bytes_out
    );
#else
    (void)timeout_loops;
    (void)max_retries;
    (void)dst_buf;
    (void)dst_capacity;
    (void)cmd_out;
    (void)received_bytes_out;
    return LITENPU_ERR_IO;
#endif
}
