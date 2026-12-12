/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 / Linux kernel portability primitive types header.
 */

#ifndef LITENPU_DRV_TYPES_H
#define LITENPU_DRV_TYPES_H

#ifdef __KERNEL__
#include <linux/types.h>
#include <linux/stddef.h>
#include <linux/limits.h>
#else
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#endif

#ifndef LITENPU_API
#if (defined(__GNUC__) || defined(__clang__)) && !defined(__KERNEL__)
#define LITENPU_API __attribute__((visibility("default")))
#else
#define LITENPU_API
#endif
#endif

#endif /* LITENPU_DRV_TYPES_H */
