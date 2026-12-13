/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Shared PCIe BDF validation and normalization helpers (`1f:00.0` -> `0000:1f:00.0`)
 * for Linux userspace backends (`backend_npu_dev.c`, `backend_pcie.c`).
 */

#ifndef LITENPU_LINUX_BDF_H
#define LITENPU_LINUX_BDF_H

#include <ctype.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

/*
 * Validate and normalize a PCIe BDF string (`dddd:bb:dd.f` or short `bb:dd.f`)
 * to lowercase canonical `dddd:bb:dd.f` form (domain `0000` when omitted).
 */
static inline bool litenpu_linux_normalize_bdf(
    const char *raw,
    size_t      raw_len,
    char       *out,
    size_t      cap)
{
    size_t colon_pos[2] = { 0u, 0u };
    size_t colon_cnt = 0u;
    size_t dot_pos = 0u;
    size_t dot_cnt = 0u;
    size_t dom_start = 0u;
    size_t dom_len = 0u;
    size_t bus_start = 0u;
    size_t bus_len = 0u;
    size_t dev_start = 0u;
    size_t dev_len = 0u;
    char dom_buf[12];
    char bus_buf[3];
    char dev_buf[3];
    char fn_ch;
    size_t i;
    int n;

    if (raw == NULL || raw_len == 0u || out == NULL || cap < 13u) {
        return false;
    }

    for (i = 0u; i < raw_len; ++i) {
        char ch = raw[i];
        if (ch == ':') {
            if (colon_cnt >= 2u) {
                return false;
            }
            colon_pos[colon_cnt++] = i;
        } else if (ch == '.') {
            if (dot_cnt >= 1u) {
                return false;
            }
            dot_pos = i;
            dot_cnt = 1u;
        } else if (!isxdigit((unsigned char)ch)) {
            return false;
        }
    }

    if (dot_cnt != 1u || (colon_cnt != 1u && colon_cnt != 2u)) {
        return false;
    }

    if (colon_cnt == 2u) {
        if (!(colon_pos[0] < colon_pos[1] && colon_pos[1] < dot_pos)) {
            return false;
        }
        dom_start = 0u;
        dom_len   = colon_pos[0];
        bus_start = colon_pos[0] + 1u;
        bus_len   = colon_pos[1] - bus_start;
        dev_start = colon_pos[1] + 1u;
        dev_len   = dot_pos - dev_start;
        if (dom_len == 0u || dom_len > 8u) {
            return false;
        }
    } else {
        if (!(colon_pos[0] < dot_pos)) {
            return false;
        }
        bus_start = 0u;
        bus_len   = colon_pos[0];
        dev_start = colon_pos[0] + 1u;
        dev_len   = dot_pos - dev_start;
    }

    if (bus_len == 0u || bus_len > 2u || dev_len == 0u || dev_len > 2u) {
        return false;
    }
    if ((raw_len - (dot_pos + 1u)) != 1u) {
        return false;
    }
    fn_ch = raw[dot_pos + 1u];
    if (fn_ch < '0' || fn_ch > '7') {
        return false;
    }

    if (colon_cnt == 1u) {
        dom_buf[0] = '0'; dom_buf[1] = '0'; dom_buf[2] = '0'; dom_buf[3] = '0';
        dom_buf[4] = '\0';
    } else if (dom_len <= 4u) {
        size_t pad = 4u - dom_len;
        for (i = 0u; i < pad; ++i) {
            dom_buf[i] = '0';
        }
        for (i = 0u; i < dom_len; ++i) {
            dom_buf[pad + i] = (char)tolower((unsigned char)raw[dom_start + i]);
        }
        dom_buf[4] = '\0';
    } else {
        for (i = 0u; i < dom_len; ++i) {
            dom_buf[i] = (char)tolower((unsigned char)raw[dom_start + i]);
        }
        dom_buf[dom_len] = '\0';
    }

    if (bus_len == 1u) {
        bus_buf[0] = '0';
        bus_buf[1] = (char)tolower((unsigned char)raw[bus_start]);
    } else {
        bus_buf[0] = (char)tolower((unsigned char)raw[bus_start]);
        bus_buf[1] = (char)tolower((unsigned char)raw[bus_start + 1u]);
    }
    bus_buf[2] = '\0';

    if (dev_len == 1u) {
        dev_buf[0] = '0';
        dev_buf[1] = (char)tolower((unsigned char)raw[dev_start]);
    } else {
        dev_buf[0] = (char)tolower((unsigned char)raw[dev_start]);
        dev_buf[1] = (char)tolower((unsigned char)raw[dev_start + 1u]);
    }
    dev_buf[2] = '\0';

    n = snprintf(out, cap, "%s:%s:%s.%c", dom_buf, bus_buf, dev_buf, fn_ch);
    return (n > 0 && (size_t)n < cap);
}

#endif /* LITENPU_LINUX_BDF_H */
