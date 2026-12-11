/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Linux POSIX file-system `.pkg.bin` model loader (`litenpu_model_load_file`).
 * Compiled exclusively on hosted/Linux targets (omitted from baremetal builds).
 */

#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "litenpu_session.h"

int litenpu_model_load_file(
    litenpu_device_t          *dev,
    const char                *path,
    const litenpu_model_cfg_t *cfg,
    litenpu_model_t          **model_out)
{
    FILE *fp;
    long file_len;
    size_t nread;
    void *buf;
    litenpu_model_cfg_t eff_cfg;
    int rc;

    if (dev == NULL || path == NULL || model_out == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    *model_out = NULL;

    fp = fopen(path, "rb");
    if (fp == NULL) {
        return LITENPU_ERR_IO;
    }

    if (fseek(fp, 0L, SEEK_END) != 0) {
        (void)fclose(fp);
        return LITENPU_ERR_IO;
    }
    file_len = ftell(fp);
    if (file_len < 0L) {
        (void)fclose(fp);
        return LITENPU_ERR_IO;
    }
    if (file_len == 0L) {
        (void)fclose(fp);
        return LITENPU_ERR_PKG_TRUNCATED;
    }
    if ((unsigned long)file_len > (unsigned long)SIZE_MAX) {
        (void)fclose(fp);
        return LITENPU_ERR_BOUNDS;
    }
    if (fseek(fp, 0L, SEEK_SET) != 0) {
        (void)fclose(fp);
        return LITENPU_ERR_IO;
    }

    buf = malloc((size_t)file_len);
    if (buf == NULL) {
        (void)fclose(fp);
        return LITENPU_ERR_NO_MEM;
    }

    nread = fread(buf, 1u, (size_t)file_len, fp);
    (void)fclose(fp);
    if (nread != (size_t)file_len) {
        free(buf);
        return LITENPU_ERR_IO;
    }

    if (cfg != NULL) {
        eff_cfg = *cfg;
    } else {
        litenpu_model_cfg_init_default(&eff_cfg);
    }
    /* Temporary `fread` buffer is freed below, so the model must own a copy. */
    eff_cfg.copy_pkg_blob = true;

    rc = litenpu_model_load_buffer(dev, buf, (size_t)file_len, &eff_cfg, model_out);
    free(buf);
    return rc;
}
