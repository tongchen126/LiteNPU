/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Explicit runtime pool/allocator policy module. Owns the built-in default
 * fallback backing storage used when no caller policy/host allocator is bound,
 * and implements deterministic claim/release/usage over explicit regions or
 * caller-provided `litenpu_pool_ops_t` callbacks.
 */

#include "litenpu_pool_impl.h"
