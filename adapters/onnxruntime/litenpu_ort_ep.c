/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * ONNX Runtime Plugin Execution Provider (`LiteNPUExecutionProvider`) runtime
 * implementation (Stage 3B — A6.2a / L4.3c-1).
 *
 * Architecture & boundary contract:
 *   - Offline-compiled `com.microsoft::EPContext` execution ONLY (matches
 *     `source == "LiteNPUExecutionProvider"` and requires `main_context == 1`;
 *     never silently drops malformed or unsupported EPContext nodes to CPU).
 *   - Leaves non-EPContext nodes (including legacy `com.litenpu::LiteNPUSubgraph`)
 *     unclaimed so CustomOp and Plugin EP coexist cleanly in `liblitenpu_ort_ep.so`
 *     sharing one process-wide `g_ort_dev_list` singleton.
 *   - Direct zero-staging `DEVICE_ONLY` BO execution via `OrtAllocator`,
 *     `OrtDataTransferImpl`, and `litenpu_ort_core_compute_ext()` for native
 *     quantized single-shard models, plus full parity for FP32 QDQ, Multi-M
 *     tiers, TP2 sharding, `STATE_INOUT`, and G-04 wrapper fusion.
 *   - Includes ONLY public `litenpu.h`, `<onnxruntime_c_api.h>`, adapter-local
 *     headers, and standard C99/POSIX headers. ZERO `driver/include/internal/`,
 *     ZERO `-lonnxruntime` linkage, and ZERO leaked non-canonical DSO symbols.
 */

#include "litenpu_ort_ep.h"

#include "_ep_context_gen.h"
#include "litenpu_ort_ep_alloc.h"
#include "litenpu_ort_ep_context.h"
#include "litenpu_ort_ep_transfer.h"
#include "litenpu_ort_shared_core.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* Constants & Compile-Time Contract Checks ----------------------------------------------------- */

#define LITENPU_ORT_EP_NAME            LP_EPC_SOURCE_CANONICAL
#define LITENPU_ORT_EP_VENDOR          "LiteNPU"
#define LITENPU_ORT_EP_VERSION         "1.0.0"
#define LITENPU_ORT_EP_DEFAULT_URI     "npu://0"
#define LITENPU_ORT_EP_ALLOC_ALIGN     ((size_t)64u)
#define LITENPU_ORT_EP_STACK_IO        16u
#define LITENPU_ORT_EP_STACK_NODES     64u
#define LITENPU_ORT_EP_MAX_URI_BUF     256u
#define LITENPU_ORT_EP_MAX_PATH_BUF    4096u
#define LITENPU_ORT_EP_ERR_CAP         512u
#define LITENPU_ORT_EP_MAX_SIDECAR_SZ  ((size_t)LP_EPC_MAX_TOTAL_BYTES)

#define LITENPU_ORT_EP_FACTORY_MAGIC   UINT64_C(0x4C4E505545504643) /* "LNPUEPFC" */
#define LITENPU_ORT_EP_INST_MAGIC      UINT64_C(0x4C4E50554550494E) /* "LNPUEPIN" */
#define LITENPU_ORT_EP_COMP_MAGIC      UINT64_C(0x4C4E5055434D5049) /* "LNPUCMPI" */
#define LITENPU_ORT_EP_KERN_MAGIC      UINT64_C(0x4C4E50554B524E4C) /* "LNPUKRNL" */

/* Verify exact ABI signature match with ORT 1.32.0 entrypoint typedefs. */
static const CreateEpApiFactoriesFn g_litenpu_create_ep_factories_sig_check = CreateEpFactories;
static const ReleaseEpApiFactoryFn  g_litenpu_release_ep_factory_sig_check  = ReleaseEpFactory;

/* Internal Plugin EP Structures ---------------------------------------------------------------- */

typedef struct litenpu_ort_ep_factory {
    OrtEpFactory       base; /* MUST remain first member */
    uint64_t           magic;
    const OrtApi      *ort_api;
    const OrtEpApi    *ep_api;
    const OrtLogger   *default_logger;
    char               registered_name[128];
    pthread_mutex_t    mu;
    int                mu_init;
    OrtHardwareDevice *hw_device;
    OrtMemoryInfo     *default_mem_info;
    char               env_device_uri[LITENPU_ORT_EP_MAX_URI_BUF];
    uint32_t           env_engine_mask;
    int                has_env_engine_mask;
    char               last_session_device_uri[LITENPU_ORT_EP_MAX_URI_BUF];
    uint32_t           last_session_engine_mask;
    int                has_last_session_engine_mask;
} litenpu_ort_ep_factory_t;

typedef struct litenpu_ort_ep_instance {
    OrtEp                    base; /* MUST remain first member */
    uint64_t                 magic;
    litenpu_ort_ep_factory_t *factory;
    const OrtApi             *ort_api;
    const OrtEpApi           *ep_api;
    const OrtLogger          *logger;
    OrtMemoryInfo            *mem_info;
    pthread_mutex_t           mu;
    int                       mu_init;
    OrtKernelRegistry        *kernel_registry;
    char                      device_uri[LITENPU_ORT_EP_MAX_URI_BUF];
    char                      base_dir[LITENPU_ORT_EP_MAX_PATH_BUF];
    char                      graph_base_dir[LITENPU_ORT_EP_MAX_PATH_BUF];
    char                      cached_real_base_key[LITENPU_ORT_EP_MAX_PATH_BUF];
    char                      cached_real_base_dir[PATH_MAX];
    int                       has_cached_real_base;
    uint32_t                  engine_mask;
    int                       has_engine_mask;
    int                       fallback_policy;
    int                       context_enable;
} litenpu_ort_ep_instance_t;

typedef struct litenpu_ort_ep_compute_info {
    OrtNodeComputeInfo       base; /* MUST remain first member */
    uint64_t                 magic;
    const OrtApi            *ort_api;
    const OrtEpApi          *ep_api;
    uint32_t                 vendor_id;
    litenpu_ort_custom_op_t *kernel;
    size_t                   num_inputs;
    size_t                   num_outputs;
    litenpu_io_info_t       *in_infos;
    litenpu_io_info_t       *out_infos;
    uint32_t                 tier_m_vals[LP_EPC_MAX_M_TIERS];
    uint32_t                 num_tier_m_vals;
    uint16_t                 num_shards;
    bool                     has_wrapper_fusion;
    bool                     has_state_inout;
} litenpu_ort_ep_compute_info_t;

typedef struct litenpu_ort_ep_kernel_impl {
    OrtKernelImpl            base; /* MUST remain first member */
    uint64_t                 magic;
    const OrtApi            *ort_api;
    const OrtEpApi          *ep_api;
    uint32_t                 vendor_id;
    litenpu_ort_custom_op_t *kernel;
    size_t                   num_inputs;
    size_t                   num_outputs;
    litenpu_io_info_t       *in_infos;
    litenpu_io_info_t       *out_infos;
} litenpu_ort_ep_kernel_impl_t;

typedef char ep_factory_base_at_zero_assert[
    (offsetof(litenpu_ort_ep_factory_t, base) == 0u) ? 1 : -1];
typedef char ep_inst_base_at_zero_assert[
    (offsetof(litenpu_ort_ep_instance_t, base) == 0u) ? 1 : -1];
typedef char ep_comp_base_at_zero_assert[
    (offsetof(litenpu_ort_ep_compute_info_t, base) == 0u) ? 1 : -1];
typedef char ep_kern_base_at_zero_assert[
    (offsetof(litenpu_ort_ep_kernel_impl_t, base) == 0u) ? 1 : -1];

/* Status, Formatting & Dtype Mapping Helpers --------------------------------------------------- */

#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 3, 4)))
#endif
static OrtStatus *ep_make_status(
    const OrtApi *ort_api,
    OrtErrorCode  code,
    const char   *fmt,
    ...)
{
    char buf[LITENPU_ORT_EP_ERR_CAP];
    va_list ap;

    if (ort_api == NULL || ort_api->CreateStatus == NULL) {
        return NULL;
    }
    va_start(ap, fmt);
    (void)vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    buf[sizeof(buf) - 1u] = '\0';
    return ort_api->CreateStatus(code, buf);
}

static bool ep_onnx_dtype_to_litenpu(
    enum ONNXTensorElementDataType onnx_dtype,
    uint8_t                       *out_litenpu_dtype)
{
    if (out_litenpu_dtype == NULL) {
        return false;
    }
    switch (onnx_dtype) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
        *out_litenpu_dtype = (uint8_t)LITENPU_DTYPE_FP32;
        return true;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
        *out_litenpu_dtype = (uint8_t)LITENPU_DTYPE_FP16;
        return true;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
        *out_litenpu_dtype = (uint8_t)LITENPU_DTYPE_BF16;
        return true;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
        *out_litenpu_dtype = (uint8_t)LITENPU_DTYPE_INT8;
        return true;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
        *out_litenpu_dtype = (uint8_t)LITENPU_DTYPE_UINT8;
        return true;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
        *out_litenpu_dtype = (uint8_t)LITENPU_DTYPE_INT16;
        return true;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
        *out_litenpu_dtype = (uint8_t)LITENPU_DTYPE_INT32;
        return true;
    default:
        return false;
    }
}

static uint32_t ep_litenpu_dtype_elem_bytes(uint8_t dtype)
{
    switch ((litenpu_dtype_t)dtype) {
    case LITENPU_DTYPE_INT8:
    case LITENPU_DTYPE_UINT8:
        return 1u;
    case LITENPU_DTYPE_INT16:
    case LITENPU_DTYPE_FP16:
    case LITENPU_DTYPE_BF16:
        return 2u;
    case LITENPU_DTYPE_INT32:
    case LITENPU_DTYPE_FP32:
        return 4u;
    default:
        return 0u;
    }
}

static void ep_str_to_lower(const char *src, char *dst, size_t dst_cap)
{
    size_t i = 0u;
    if (dst == NULL || dst_cap == 0u) {
        return;
    }
    if (src != NULL) {
        while (src[i] != '\0' && (i + 1u) < dst_cap) {
            dst[i] = (char)tolower((unsigned char)src[i]);
            ++i;
        }
    }
    dst[i] = '\0';
}

static bool ep_parse_u32_strict(const char *s, uint32_t *out)
{
    char *end = NULL;
    unsigned long long val;

    if (s == NULL || s[0] == '\0' || out == NULL) {
        return false;
    }
    while (*s == ' ' || *s == '\t') {
        ++s;
    }
    if (*s == '\0' || *s == '-') {
        return false;
    }
    errno = 0;
    val = strtoull(s, &end, 0);
    if (errno != 0 || end == s || val > (unsigned long long)UINT32_MAX) {
        return false;
    }
    while (*end == ' ' || *end == '\t') {
        ++end;
    }
    if (*end != '\0') {
        return false;
    }
    *out = (uint32_t)val;
    return true;
}

static bool ep_parse_fallback_policy(const char *s, int *out_policy)
{
    char low[32];
    if (s == NULL || s[0] == '\0' || out_policy == NULL) {
        return false;
    }
    ep_str_to_lower(s, low, sizeof(low));
    if (strcmp(low, "disabled") == 0 || strcmp(low, "1") == 0) {
        *out_policy = (int)LITENPU_FALLBACK_DISABLED;
        return true;
    }
    if (strcmp(low, "auto_cpu") == 0 || strcmp(low, "0") == 0) {
        *out_policy = (int)LITENPU_FALLBACK_AUTO_CPU;
        return true;
    }
    if (strcmp(low, "force_cpu") == 0 || strcmp(low, "2") == 0) {
        *out_policy = (int)LITENPU_FALLBACK_FORCE_CPU;
        return true;
    }
    if (strcmp(low, "inherit") == 0) {
        *out_policy = -1;
        return true;
    }
    return false;
}

/* Session & KeyValuePairs Option Lookup Helpers ------------------------------------------------ */

static OrtStatus *ep_read_session_config_exact(
    const OrtApi            *ort_api,
    const OrtSessionOptions *session_options,
    const char              *key,
    char                    *out_buf,
    size_t                   out_cap,
    bool                    *found_out)
{
    int has_entry = 0;
    size_t needed = 0u;
    OrtStatus *st;

    *found_out = false;
    if (out_buf != NULL && out_cap > 0u) {
        out_buf[0] = '\0';
    }
    if (session_options == NULL || key == NULL || key[0] == '\0' ||
        ort_api->HasSessionConfigEntry == NULL ||
        ort_api->GetSessionConfigEntry == NULL) {
        return NULL;
    }

    st = ort_api->HasSessionConfigEntry(session_options, key, &has_entry);
    if (st != NULL) {
        return st;
    }
    if (has_entry == 0) {
        return NULL;
    }

    st = ort_api->GetSessionConfigEntry(session_options, key, NULL, &needed);
    if (st != NULL) {
        return st;
    }
    if (needed == 0u) {
        *found_out = true;
        return NULL;
    }
    if (needed > out_cap) {
        return ep_make_status(
            ort_api, ORT_INVALID_ARGUMENT,
            "LiteNPUExecutionProvider option '%s' value length (%zu) exceeds buffer (%zu)",
            key, needed, out_cap);
    }
    st = ort_api->GetSessionConfigEntry(session_options, key, out_buf, &needed);
    if (st != NULL) {
        return st;
    }
    out_buf[out_cap - 1u] = '\0';
    *found_out = true;
    return NULL;
}

static OrtStatus *ep_read_provider_option(
    const OrtApi            *ort_api,
    const OrtSessionOptions *session_options,
    const char              *registered_name,
    const char              *key,
    char                    *out_buf,
    size_t                   out_cap,
    bool                    *found_out)
{
    char cand[256];
    char reg_low[128];
    OrtStatus *st;

    *found_out = false;
    if (out_buf != NULL && out_cap > 0u) {
        out_buf[0] = '\0';
    }
    if (session_options == NULL || key == NULL) {
        return NULL;
    }

    /* 1. Canonical lowercase prefix: ep.litenpuexecutionprovider.<key> */
    (void)snprintf(cand, sizeof(cand), "ep.litenpuexecutionprovider.%s", key);
    st = ep_read_session_config_exact(ort_api, session_options, cand, out_buf, out_cap, found_out);
    if (st != NULL || *found_out) {
        return st;
    }

    /* 2. Canonical exact-case prefix: ep.LiteNPUExecutionProvider.<key> */
    (void)snprintf(cand, sizeof(cand), "ep.%s.%s", LITENPU_ORT_EP_NAME, key);
    st = ep_read_session_config_exact(ort_api, session_options, cand, out_buf, out_cap, found_out);
    if (st != NULL || *found_out) {
        return st;
    }

    /* 3. Registered name prefixes (when registered under a custom alias) */
    if (registered_name != NULL && registered_name[0] != '\0' &&
        strcmp(registered_name, LITENPU_ORT_EP_NAME) != 0) {
        ep_str_to_lower(registered_name, reg_low, sizeof(reg_low));
        (void)snprintf(cand, sizeof(cand), "ep.%s.%s", reg_low, key);
        st = ep_read_session_config_exact(ort_api, session_options, cand, out_buf, out_cap, found_out);
        if (st != NULL || *found_out) {
            return st;
        }
        (void)snprintf(cand, sizeof(cand), "ep.%s.%s", registered_name, key);
        st = ep_read_session_config_exact(ort_api, session_options, cand, out_buf, out_cap, found_out);
        if (st != NULL || *found_out) {
            return st;
        }
    }

    /* 4. Short unprefixed key */
    return ep_read_session_config_exact(ort_api, session_options, key, out_buf, out_cap, found_out);
}

static const char *ep_kvp_lookup_option(
    const OrtApi           *ort_api,
    const OrtKeyValuePairs *kvps,
    const char             *registered_name,
    const char             *key)
{
    char cand[256];
    char reg_low[128];
    const char *v;

    if (ort_api == NULL || ort_api->GetKeyValue == NULL || kvps == NULL || key == NULL) {
        return NULL;
    }

    v = ort_api->GetKeyValue(kvps, key);
    if (v != NULL && v[0] != '\0') {
        return v;
    }

    (void)snprintf(cand, sizeof(cand), "ep.litenpuexecutionprovider.%s", key);
    v = ort_api->GetKeyValue(kvps, cand);
    if (v != NULL && v[0] != '\0') {
        return v;
    }

    (void)snprintf(cand, sizeof(cand), "ep.%s.%s", LITENPU_ORT_EP_NAME, key);
    v = ort_api->GetKeyValue(kvps, cand);
    if (v != NULL && v[0] != '\0') {
        return v;
    }

    (void)snprintf(cand, sizeof(cand), "ep_factory.litenpuexecutionprovider.%s", key);
    v = ort_api->GetKeyValue(kvps, cand);
    if (v != NULL && v[0] != '\0') {
        return v;
    }

    if (registered_name != NULL && registered_name[0] != '\0' &&
        strcmp(registered_name, LITENPU_ORT_EP_NAME) != 0) {
        ep_str_to_lower(registered_name, reg_low, sizeof(reg_low));
        (void)snprintf(cand, sizeof(cand), "ep.%s.%s", reg_low, key);
        v = ort_api->GetKeyValue(kvps, cand);
        if (v != NULL && v[0] != '\0') {
            return v;
        }
        (void)snprintf(cand, sizeof(cand), "ep_factory.%s.%s", reg_low, key);
        v = ort_api->GetKeyValue(kvps, cand);
        if (v != NULL && v[0] != '\0') {
            return v;
        }
    }
    return NULL;
}

/* Node Attribute Readers (Binary-Safe for Embedded 0x00 / Non-UTF-8 Payloads) ------------------ */

static OrtStatus *ep_find_node_attr(
    const OrtApi     *ort_api,
    const OrtNode    *node,
    const char       *attr_name,
    const OrtOpAttr **out_attr)
{
    OrtStatus *st;

    *out_attr = NULL;
    st = ort_api->Node_GetAttributeByName(node, attr_name, out_attr);
    if (st != NULL) {
        OrtErrorCode code = ort_api->GetErrorCode(st);
        if (code == ORT_NOT_FOUND || code == ORT_NO_SUCHFILE) {
            ort_api->ReleaseStatus(st);
            *out_attr = NULL;
            return NULL;
        }
        return st;
    }
    return NULL;
}

static OrtStatus *ep_read_attr_int64(
    const OrtApi  *ort_api,
    const OrtNode *node,
    const char    *attr_name,
    bool          *present_out,
    int64_t       *val_out)
{
    const OrtOpAttr *attr = NULL;
    OrtOpAttrType attr_type = ORT_OP_ATTR_UNDEFINED;
    size_t got = 0u;
    int64_t val = 0;
    OrtStatus *st;

    *present_out = false;
    *val_out = 0;

    st = ep_find_node_attr(ort_api, node, attr_name, &attr);
    if (st != NULL) {
        return st;
    }
    if (attr == NULL) {
        return NULL;
    }

    st = ort_api->OpAttr_GetType(attr, &attr_type);
    if (st != NULL) {
        return st;
    }
    if (attr_type != ORT_OP_ATTR_INT) {
        return ep_make_status(
            ort_api, ORT_INVALID_GRAPH,
            "EPContext attribute '%s' must have INT type (got %d)",
            attr_name, (int)attr_type);
    }

    st = ort_api->ReadOpAttr(attr, ORT_OP_ATTR_INT, &val, sizeof(val), &got);
    if (st != NULL) {
        return st;
    }
    if (got != sizeof(val)) {
        return ep_make_status(
            ort_api, ORT_INVALID_GRAPH,
            "EPContext INT attribute '%s' read unexpected byte size (%zu)",
            attr_name, got);
    }

    *present_out = true;
    *val_out = val;
    return NULL;
}

static OrtStatus *ep_read_attr_string_bytes(
    const OrtApi  *ort_api,
    const OrtNode *node,
    const char    *attr_name,
    bool          *present_out,
    uint8_t      **bytes_out,
    size_t        *len_out)
{
    const OrtOpAttr *attr = NULL;
    OrtOpAttrType attr_type = ORT_OP_ATTR_UNDEFINED;
    size_t needed = 0u;
    uint8_t *buf = NULL;
    OrtStatus *st;

    *present_out = false;
    *bytes_out = NULL;
    *len_out = 0u;

    st = ep_find_node_attr(ort_api, node, attr_name, &attr);
    if (st != NULL) {
        return st;
    }
    if (attr == NULL) {
        return NULL;
    }

    st = ort_api->OpAttr_GetType(attr, &attr_type);
    if (st != NULL) {
        return st;
    }
    if (attr_type != ORT_OP_ATTR_STRING) {
        return ep_make_status(
            ort_api, ORT_INVALID_GRAPH,
            "EPContext attribute '%s' must have STRING type (got %d)",
            attr_name, (int)attr_type);
    }

    /* Size query: ReadOpAttr returns non-NULL status with required byte count in `needed`. */
    st = ort_api->ReadOpAttr(attr, ORT_OP_ATTR_STRING, NULL, 0u, &needed);
    if (st != NULL) {
        ort_api->ReleaseStatus(st);
    }

    if (needed > LITENPU_ORT_EP_MAX_SIDECAR_SZ) {
        return ep_make_status(
            ort_api, ORT_INVALID_GRAPH,
            "EPContext attribute '%s' byte length (%zu) exceeds hard limit (%zu)",
            attr_name, needed, LITENPU_ORT_EP_MAX_SIDECAR_SZ);
    }

    buf = (uint8_t *)malloc(needed + 1u);
    if (buf == NULL) {
        return ep_make_status(
            ort_api, ORT_FAIL,
            "Out of memory allocating %zu bytes for EPContext attribute '%s'",
            needed, attr_name);
    }

    if (needed > 0u) {
        size_t got = 0u;
        st = ort_api->ReadOpAttr(attr, ORT_OP_ATTR_STRING, buf, needed, &got);
        if (st != NULL) {
            free(buf);
            return st;
        }
        needed = got;
    }
    buf[needed] = 0u;

    *present_out = true;
    *bytes_out = buf;
    *len_out = needed;
    return NULL;
}

/* Sidecar Directory & File Loading Helpers ----------------------------------------------------- */

static void ep_extract_dirname(const char *file_path, char *dir_out, size_t dir_cap)
{
    const char *slash;
    size_t len;

    if (dir_out == NULL || dir_cap == 0u) {
        return;
    }
    dir_out[0] = '\0';
    if (file_path == NULL || file_path[0] == '\0') {
        return;
    }
    slash = strrchr(file_path, '/');
    if (slash == NULL) {
        (void)snprintf(dir_out, dir_cap, ".");
        return;
    }
    if (slash == file_path) {
        (void)snprintf(dir_out, dir_cap, "/");
        return;
    }
    len = (size_t)(slash - file_path);
    if (len >= dir_cap) {
        len = dir_cap - 1u;
    }
    memcpy(dir_out, file_path, len);
    dir_out[len] = '\0';
}

static bool ep_resolve_real_base_dir(
    litenpu_ort_ep_instance_t *ep,
    const char                *base_dir,
    char                      *real_base_out,
    size_t                     real_base_cap)
{
    char resolved[PATH_MAX];
    size_t rlen;

    if (base_dir == NULL || base_dir[0] == '\0' || real_base_out == NULL || real_base_cap == 0u) {
        return false;
    }

    if (ep != NULL && ep->mu_init != 0) {
        pthread_mutex_lock(&ep->mu);
        if (ep->has_cached_real_base != 0 &&
            strcmp(ep->cached_real_base_key, base_dir) == 0) {
            rlen = strlen(ep->cached_real_base_dir);
            if (rlen < real_base_cap) {
                memcpy(real_base_out, ep->cached_real_base_dir, rlen + 1u);
                pthread_mutex_unlock(&ep->mu);
                return true;
            }
        }
        pthread_mutex_unlock(&ep->mu);
    }

    if (realpath(base_dir, resolved) == NULL) {
        return false;
    }
    rlen = strlen(resolved);
    if (rlen >= real_base_cap) {
        return false;
    }
    memcpy(real_base_out, resolved, rlen + 1u);

    if (ep != NULL && ep->mu_init != 0) {
        size_t blen = strlen(base_dir);
        if (blen < sizeof(ep->cached_real_base_key) && rlen < sizeof(ep->cached_real_base_dir)) {
            pthread_mutex_lock(&ep->mu);
            memcpy(ep->cached_real_base_key, base_dir, blen + 1u);
            memcpy(ep->cached_real_base_dir, resolved, rlen + 1u);
            ep->has_cached_real_base = 1;
            pthread_mutex_unlock(&ep->mu);
        }
    }
    return true;
}

static OrtStatus *ep_read_sidecar_file_checked(
    litenpu_ort_ep_instance_t *ep,
    const OrtApi              *ort_api,
    const char                *base_dir,
    const char                *rel_path,
    size_t                     rel_len,
    uint8_t                  **buf_out,
    size_t                    *len_out)
{
    char rel_cstr[LP_EPC_MAX_REL_PATH_BYTES + 1u];
    char joined[LITENPU_ORT_EP_MAX_PATH_BUF];
    char real_base[PATH_MAX];
    char real_target[PATH_MAX];
    size_t base_len;
    size_t real_base_len;
    int erc;
    int fd;
    struct stat st_buf;
    size_t fsz;
    size_t off = 0u;
    uint8_t *buf = NULL;
    int flags = O_RDONLY;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif

    *buf_out = NULL;
    *len_out = 0u;

    if (rel_path == NULL || rel_len == 0u ||
        memchr(rel_path, '\0', rel_len) != NULL) {
        return ep_make_status(
            ort_api, ORT_INVALID_ARGUMENT,
            "EPContext embed_mode=0 ep_cache_context must be a non-empty relative path without NUL bytes");
    }
    erc = litenpu_epc_validate_sidecar_relpath(rel_path, rel_len);
    if (erc != LP_EPC_OK) {
        return ep_make_status(
            ort_api, ORT_INVALID_ARGUMENT,
            "EPContext embed_mode=0 rejected invalid relative sidecar path (%s)",
            litenpu_epc_status_str(erc));
    }
    if (rel_len > LP_EPC_MAX_REL_PATH_BYTES) {
        return ep_make_status(
            ort_api, ORT_INVALID_ARGUMENT,
            "EPContext sidecar path length (%zu) exceeds limit (%u)",
            rel_len, (unsigned)LP_EPC_MAX_REL_PATH_BYTES);
    }
    memcpy(rel_cstr, rel_path, rel_len);
    rel_cstr[rel_len] = '\0';

    if (base_dir == NULL || base_dir[0] == '\0') {
        return ep_make_status(
            ort_api, ORT_INVALID_ARGUMENT,
            "EPContext embed_mode=0 requires a model file path or explicit 'base_dir' provider option to resolve '%s'",
            rel_cstr);
    }

    base_len = strlen(base_dir);
    while (base_len > 1u && base_dir[base_len - 1u] == '/') {
        base_len -= 1u;
    }
    if (base_len + 1u + rel_len + 1u > sizeof(joined)) {
        return ep_make_status(
            ort_api, ORT_INVALID_ARGUMENT,
            "EPContext resolved sidecar path exceeds maximum path length");
    }
    memcpy(joined, base_dir, base_len);
    if (base_len == 1u && joined[0] == '/') {
        memcpy(joined + 1u, rel_cstr, rel_len + 1u);
    } else {
        joined[base_len] = '/';
        memcpy(joined + base_len + 1u, rel_cstr, rel_len + 1u);
    }

    if (!ep_resolve_real_base_dir(ep, base_dir, real_base, sizeof(real_base))) {
        return ep_make_status(
            ort_api, ORT_NO_SUCHFILE,
            "EPContext base directory '%.200s' does not exist or is inaccessible",
            base_dir);
    }
    if (realpath(joined, real_target) == NULL) {
        return ep_make_status(
            ort_api, ORT_NO_SUCHFILE,
            "EPContext sidecar file '%.200s' not found under base directory",
            rel_cstr);
    }
    real_base_len = strlen(real_base);
    if (real_base_len == 1u && real_base[0] == '/') {
        if (real_target[0] != '/' || real_target[1] == '\0') {
            return ep_make_status(
                ort_api, ORT_INVALID_ARGUMENT,
                "EPContext sidecar path '%.200s' resolved outside base directory",
                rel_cstr);
        }
    } else {
        if (strncmp(real_target, real_base, real_base_len) != 0 ||
            real_target[real_base_len] != '/') {
            return ep_make_status(
                ort_api, ORT_INVALID_ARGUMENT,
                "EPContext sidecar path '%.200s' escapes base directory via symlink",
                rel_cstr);
        }
    }

    fd = open(real_target, flags);
    if (fd < 0) {
        return ep_make_status(
            ort_api, ORT_NO_SUCHFILE,
            "EPContext failed to open sidecar file '%.200s' (errno=%d)",
            rel_cstr, errno);
    }
    if (fstat(fd, &st_buf) != 0) {
        close(fd);
        return ep_make_status(
            ort_api, ORT_FAIL,
            "EPContext failed to stat sidecar file '%.200s' (errno=%d)",
            rel_cstr, errno);
    }
    if (!S_ISREG(st_buf.st_mode)) {
        close(fd);
        return ep_make_status(
            ort_api, ORT_INVALID_ARGUMENT,
            "EPContext sidecar path '%.200s' is not a regular file",
            rel_cstr);
    }
    if (st_buf.st_size <= 0 ||
        (uint64_t)st_buf.st_size > (uint64_t)LITENPU_ORT_EP_MAX_SIDECAR_SZ) {
        close(fd);
        return ep_make_status(
            ort_api, ORT_INVALID_GRAPH,
            "EPContext sidecar file '%.200s' has invalid byte size (%lld)",
            rel_cstr, (long long)st_buf.st_size);
    }

    fsz = (size_t)st_buf.st_size;
    buf = (uint8_t *)malloc(fsz);
    if (buf == NULL) {
        close(fd);
        return ep_make_status(
            ort_api, ORT_FAIL,
            "Out of memory reading EPContext sidecar file (%zu bytes)",
            fsz);
    }
    while (off < fsz) {
        ssize_t n = read(fd, buf + off, fsz - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            free(buf);
            close(fd);
            return ep_make_status(
                ort_api, ORT_FAIL,
                "Read error on EPContext sidecar file '%.200s' (errno=%d)",
                rel_cstr, errno);
        }
        if (n == 0) {
            free(buf);
            close(fd);
            return ep_make_status(
                ort_api, ORT_INVALID_GRAPH,
                "Unexpected EOF reading EPContext sidecar file '%.200s'",
                rel_cstr);
        }
        off += (size_t)n;
    }
    close(fd);

    *buf_out = buf;
    *len_out = fsz;
    return NULL;
}

/* Direct-BO Eligibility & BO Token Validation Helpers ------------------------------------------ */

static OrtStatus *ep_validate_device_bo_token(
    const OrtApi                  *ort_api,
    const litenpu_ort_bo_token_t  *tok,
    const litenpu_device_t        *expected_dev,
    size_t                         tensor_bytes,
    const char                    *role_label,
    size_t                         io_idx)
{
    uint64_t bo_bytes;

    if (!litenpu_ort_bo_token_is_valid(tok)) {
        return ep_make_status(
            ort_api, ORT_INVALID_ARGUMENT,
            "LiteNPUExecutionProvider %s[%zu]: invalid or corrupt LiteNPU BO token",
            role_label, io_idx);
    }
    if (expected_dev != NULL && tok->device != expected_dev) {
        return ep_make_status(
            ort_api, ORT_INVALID_ARGUMENT,
            "LiteNPUExecutionProvider %s[%zu]: BO token belongs to a different LiteNPU device handle",
            role_label, io_idx);
    }
    if (tok->byte_offset > tok->size_bytes ||
        (uint64_t)tensor_bytes > (tok->size_bytes - tok->byte_offset)) {
        return ep_make_status(
            ort_api, ORT_INVALID_ARGUMENT,
            "LiteNPUExecutionProvider %s[%zu]: tensor size (%zu) exceeds BO token bounds "
            "(offset=%" PRIu64 ", token_size=%" PRIu64 ")",
            role_label, io_idx, tensor_bytes, tok->byte_offset, tok->size_bytes);
    }
    bo_bytes = litenpu_bo_size(tok->bo);
    if (bo_bytes == 0u ||
        tok->byte_offset > bo_bytes ||
        (uint64_t)tensor_bytes > (bo_bytes - tok->byte_offset)) {
        return ep_make_status(
            ort_api, ORT_INVALID_ARGUMENT,
            "LiteNPUExecutionProvider %s[%zu]: tensor size (%zu) exceeds underlying BO allocation "
            "(offset=%" PRIu64 ", bo_size=%" PRIu64 ")",
            role_label, io_idx, tensor_bytes, tok->byte_offset, bo_bytes);
    }
    return NULL;
}

static bool ep_io_has_unpadded_rows(const litenpu_io_info_t *info)
{
    uint32_t eb;
    uint32_t cols;

    if (info == NULL || info->ndim == 0u || info->ndim > 4u) {
        return false;
    }
    if (info->row_stride_bytes == 0u) {
        return true;
    }
    eb = ep_litenpu_dtype_elem_bytes(info->dtype);
    if (eb == 0u) {
        return false;
    }
    cols = info->shape[info->ndim - 1u];
    return ((uint64_t)cols * (uint64_t)eb) == (uint64_t)info->row_stride_bytes;
}

static bool ep_view_matches_static_or_tier_shape_at(
    const litenpu_ort_ep_compute_info_t *info,
    size_t                               in_idx,
    const litenpu_ort_core_io_view_t    *in_view,
    bool                                *matched_tier_out,
    uint64_t                            *tier_rows_out)
{
    const litenpu_io_info_t *in_info;
    uint32_t d;

    if (matched_tier_out != NULL) {
        *matched_tier_out = false;
    }
    if (tier_rows_out != NULL) {
        *tier_rows_out = 0ULL;
    }
    if (info == NULL || info->in_infos == NULL || in_view == NULL ||
        in_idx >= info->num_inputs) {
        return false;
    }
    in_info = &info->in_infos[in_idx];

    /* 1. Exact static shape match */
    if (in_view->ndim == (uint32_t)in_info->ndim) {
        bool exact = true;
        for (d = 0u; d < in_view->ndim; ++d) {
            if (in_view->dims[d] != (int64_t)in_info->shape[d]) {
                exact = false;
                break;
            }
        }
        if (exact) {
            return true;
        }
    }

    /* 2. Exact M-tier match on 2D/3D row-independent kernels */
    if (info->num_tier_m_vals > 0u &&
        in_info->ndim >= 2u && in_info->ndim <= 3u &&
        in_view->ndim >= 2u && in_view->ndim <= 3u) {
        uint64_t base_rows = 1ULL;
        uint64_t run_rows = 1ULL;
        uint32_t base_cols = in_info->shape[in_info->ndim - 1u];
        int64_t run_cols = in_view->dims[in_view->ndim - 1u];
        uint32_t t;

        if (run_cols != (int64_t)base_cols) {
            return false;
        }
        for (d = 0u; d + 1u < (uint32_t)in_info->ndim; ++d) {
            base_rows *= (uint64_t)in_info->shape[d];
        }
        if (base_rows != 1ULL) {
            return false;
        }
        for (d = 0u; d + 1u < in_view->ndim; ++d) {
            if (in_view->dims[d] <= 0) {
                return false;
            }
            run_rows *= (uint64_t)in_view->dims[d];
        }
        for (t = 0u; t < info->num_tier_m_vals; ++t) {
            if ((uint64_t)info->tier_m_vals[t] == run_rows) {
                if (matched_tier_out != NULL) {
                    *matched_tier_out = true;
                }
                if (tier_rows_out != NULL) {
                    *tier_rows_out = run_rows;
                }
                return true;
            }
        }
    }

    return false;
}

typedef struct ep_io_slot_meta {
    litenpu_ort_bo_token_t tok;
    void                  *host_ptr;
    size_t                 bytes;
    uint8_t                is_dev;
    uint8_t                is_state;
    uint8_t               *stage_buf;
    litenpu_bo_t          *state_bo;
} ep_io_slot_meta_t;

static bool ep_can_try_direct_device_bo(
    const litenpu_ort_ep_compute_info_t *info,
    const litenpu_ort_core_io_view_t    *in_views,
    const ep_io_slot_meta_t             *in_meta,
    size_t                               n_in,
    const litenpu_ort_core_io_view_t    *out_views,
    const ep_io_slot_meta_t             *out_meta,
    size_t                               n_out)
{
    if (info == NULL ||
        info->has_wrapper_fusion ||
        info->num_shards > 1u ||
        info->has_state_inout ||
        info->in_infos == NULL ||
        info->out_infos == NULL ||
        n_in != 1u || n_out != 1u ||
        n_in != info->num_inputs || n_out != info->num_outputs) {
        return false;
    }

    if (in_meta[0].is_dev == 0u && out_meta[0].is_dev == 0u) {
        return false;
    }

    if (!ep_view_matches_static_or_tier_shape_at(
            info, 0u, &in_views[0], NULL, NULL)) {
        return false;
    }

    if (in_meta[0].is_dev != 0u) {
        if ((in_views[0].bo_offset & 63ULL) != 0ULL ||
            in_views[0].dtype != info->in_infos[0].dtype ||
            info->in_infos[0].layout != (uint8_t)LITENPU_IO_LAYOUT_RAW ||
            info->in_infos[0].prepack_kind != (uint8_t)LITENPU_IO_PREPACK_NONE ||
            !ep_io_has_unpadded_rows(&info->in_infos[0])) {
            return false;
        }
    } else {
        if ((in_views[0].data == NULL && in_meta[0].bytes > 0u) ||
            (in_views[0].dtype != info->in_infos[0].dtype &&
             in_views[0].dtype != (uint8_t)LITENPU_DTYPE_FP32)) {
            return false;
        }
    }

    if (out_meta[0].is_dev != 0u) {
        if ((out_views[0].bo_offset & 63ULL) != 0ULL ||
            out_views[0].dtype != info->out_infos[0].dtype ||
            info->out_infos[0].layout != (uint8_t)LITENPU_IO_LAYOUT_RAW ||
            !ep_io_has_unpadded_rows(&info->out_infos[0])) {
            return false;
        }
    } else {
        if ((out_views[0].data == NULL && out_meta[0].bytes > 0u) ||
            (out_views[0].dtype != info->out_infos[0].dtype &&
             out_views[0].dtype != (uint8_t)LITENPU_DTYPE_FP32)) {
            return false;
        }
    }

    return true;
}

/* OrtNodeComputeInfo Callbacks (Thread-Safe Execution) ----------------------------------------- */

static OrtStatus *ORT_API_CALL ep_node_create_state(
    OrtNodeComputeInfo    *this_ptr,
    OrtNodeComputeContext *compute_context,
    void                 **compute_state)
{
    (void)compute_context;
    if (compute_state != NULL) {
        *compute_state = (void *)this_ptr;
    }
    return NULL;
}

static void ORT_API_CALL ep_node_release_state(
    OrtNodeComputeInfo *this_ptr,
    void               *compute_state)
{
    (void)this_ptr;
    (void)compute_state;
}

static OrtStatus *ep_execute_kernel_common(
    const OrtApi                        *ort_api,
    const OrtEpApi                      *ep_api,
    uint32_t                             vendor_id,
    litenpu_ort_custom_op_t             *kernel,
    const litenpu_io_info_t             *in_infos,
    size_t                               num_in_infos,
    const litenpu_io_info_t             *out_infos,
    size_t                               num_out_infos,
    const litenpu_ort_ep_compute_info_t *direct_bo_info,
    OrtKernelContext                    *kernel_context)
{
    litenpu_device_t *k_dev;
    size_t n_in = 0u, n_out = 0u;
    size_t exp_in = 0u, exp_out = 0u;
    litenpu_ort_core_io_view_t stack_in[LITENPU_ORT_EP_STACK_IO];
    litenpu_ort_core_io_view_t stack_out[LITENPU_ORT_EP_STACK_IO];
    litenpu_ort_core_shape_info_t stack_shapes[LITENPU_ORT_EP_STACK_IO];
    ep_io_slot_meta_t stack_in_meta[LITENPU_ORT_EP_STACK_IO];
    ep_io_slot_meta_t stack_out_meta[LITENPU_ORT_EP_STACK_IO];
    litenpu_ort_core_io_view_t *in_views = stack_in;
    litenpu_ort_core_io_view_t *out_views = stack_out;
    litenpu_ort_core_shape_info_t *out_shapes = stack_shapes;
    ep_io_slot_meta_t *in_meta = stack_in_meta;
    ep_io_slot_meta_t *out_meta = stack_out_meta;
    litenpu_ort_core_io_view_t *heap_in = NULL;
    litenpu_ort_core_io_view_t *heap_out = NULL;
    litenpu_ort_core_shape_info_t *heap_shapes = NULL;
    ep_io_slot_meta_t *heap_in_meta = NULL;
    ep_io_slot_meta_t *heap_out_meta = NULL;
    bool any_device_bo = false;
    bool try_direct_device_bo = false;
    OrtStatus *st = NULL;
    char err_buf[LITENPU_ORT_EP_ERR_CAP];
    size_t i;
    int rc;

    if (ort_api == NULL || ep_api == NULL || kernel == NULL) {
        return NULL;
    }

    k_dev = litenpu_ort_core_kernel_device(kernel);

    if (kernel_context == NULL) {
        return ep_make_status(ort_api, ORT_INVALID_ARGUMENT,
                              "LiteNPUExecutionProvider Compute: kernel_context is NULL");
    }

    st = ort_api->KernelContext_GetInputCount(kernel_context, &n_in);
    if (st != NULL) {
        return st;
    }
    st = ort_api->KernelContext_GetOutputCount(kernel_context, &n_out);
    if (st != NULL) {
        return st;
    }

    rc = litenpu_ort_core_get_io_counts(kernel, &exp_in, &exp_out);
    if (rc != LITENPU_OK) {
        return ep_make_status(
            ort_api, ORT_RUNTIME_EXCEPTION,
            "LiteNPUExecutionProvider Compute: failed to query kernel IO counts (rc=%d)",
            rc);
    }
    if (n_in != exp_in || n_out != exp_out) {
        return ep_make_status(
            ort_api, ORT_INVALID_ARGUMENT,
            "LiteNPUExecutionProvider Compute: IO count mismatch (got %zu in, %zu out; expected %zu in, %zu out)",
            n_in, n_out, exp_in, exp_out);
    }

    if (n_in > LITENPU_ORT_EP_STACK_IO) {
        heap_in = (litenpu_ort_core_io_view_t *)calloc(n_in, sizeof(*heap_in));
        heap_in_meta = (ep_io_slot_meta_t *)calloc(n_in, sizeof(*heap_in_meta));
        if (heap_in == NULL || heap_in_meta == NULL) {
            st = ep_make_status(ort_api, ORT_FAIL,
                                "LiteNPUExecutionProvider Compute: OOM allocating input views");
            goto cleanup;
        }
        in_views = heap_in;
        in_meta  = heap_in_meta;
    } else {
        memset(stack_in_meta, 0, n_in * sizeof(stack_in_meta[0]));
    }

    if (n_out > LITENPU_ORT_EP_STACK_IO) {
        heap_out = (litenpu_ort_core_io_view_t *)calloc(n_out, sizeof(*heap_out));
        heap_shapes = (litenpu_ort_core_shape_info_t *)calloc(n_out, sizeof(*heap_shapes));
        heap_out_meta = (ep_io_slot_meta_t *)calloc(n_out, sizeof(*heap_out_meta));
        if (heap_out == NULL || heap_shapes == NULL || heap_out_meta == NULL) {
            st = ep_make_status(ort_api, ORT_FAIL,
                                "LiteNPUExecutionProvider Compute: OOM allocating output views");
            goto cleanup;
        }
        out_views  = heap_out;
        out_shapes = heap_shapes;
        out_meta   = heap_out_meta;
    } else {
        memset(stack_out_meta, 0, n_out * sizeof(stack_out_meta[0]));
    }

    /* 1. Inspect and validate all input tensors */
    for (i = 0u; i < n_in; ++i) {
        const OrtValue *in_val = NULL;
        OrtTensorTypeAndShapeInfo *tinfo = NULL;
        enum ONNXTensorElementDataType onnx_dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        size_t ndim = 0u;
        size_t val_bytes = 0u;
        uint8_t mapped_dtype = 0u;
        const OrtMemoryDevice *mem_dev = NULL;
        const void *raw_ptr = NULL;

        litenpu_ort_core_io_view_init(&in_views[i]);
        if (in_infos != NULL && i < num_in_infos &&
            in_infos[i].direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
            in_meta[i].is_state = 1u;
        }

        st = ort_api->KernelContext_GetInput(kernel_context, i, &in_val);
        if (st != NULL) {
            goto cleanup;
        }
        if (in_val == NULL) {
            st = ep_make_status(ort_api, ORT_INVALID_ARGUMENT,
                                "LiteNPUExecutionProvider Compute: input[%zu] OrtValue is NULL", i);
            goto cleanup;
        }

        st = ort_api->GetTensorTypeAndShape(in_val, &tinfo);
        if (st != NULL) {
            goto cleanup;
        }
        st = ort_api->GetTensorElementType(tinfo, &onnx_dtype);
        if (st == NULL) {
            st = ort_api->GetDimensionsCount(tinfo, &ndim);
        }
        if (st == NULL && (ndim == 0u || ndim > LITENPU_TENSOR_MAX_DIMS)) {
            ort_api->ReleaseTensorTypeAndShapeInfo(tinfo);
            st = ep_make_status(
                ort_api, ORT_INVALID_ARGUMENT,
                "LiteNPUExecutionProvider Compute: input[%zu] rank %zu out of range [1, %u]",
                i, ndim, (unsigned)LITENPU_TENSOR_MAX_DIMS);
            goto cleanup;
        }
        if (st == NULL) {
            st = ort_api->GetDimensions(tinfo, in_views[i].dims, ndim);
        }
        ort_api->ReleaseTensorTypeAndShapeInfo(tinfo);
        if (st != NULL) {
            goto cleanup;
        }

        if (!ep_onnx_dtype_to_litenpu(onnx_dtype, &mapped_dtype)) {
            st = ep_make_status(
                ort_api, ORT_NOT_IMPLEMENTED,
                "LiteNPUExecutionProvider Compute: input[%zu] unsupported ONNX dtype (%d)",
                i, (int)onnx_dtype);
            goto cleanup;
        }

        st = ort_api->GetTensorSizeInBytes(in_val, &val_bytes);
        if (st != NULL) {
            goto cleanup;
        }
        st = ort_api->GetTensorData(in_val, &raw_ptr);
        if (st != NULL) {
            goto cleanup;
        }

        in_views[i].ndim  = (uint32_t)ndim;
        in_views[i].dtype = mapped_dtype;
        in_meta[i].bytes  = val_bytes;

        mem_dev = ep_api->Value_GetMemoryDevice(in_val);
        if (litenpu_ort_ep_mem_device_is_litenpu(ep_api, mem_dev, vendor_id) != 0) {
            if (!litenpu_ort_ep_bo_resolve(raw_ptr, &in_meta[i].tok)) {
                st = ep_make_status(
                    ort_api, ORT_INVALID_ARGUMENT,
                    "LiteNPUExecutionProvider input[%zu]: unregistered or invalid LiteNPU BO handle",
                    i);
                goto cleanup;
            }
            st = ep_validate_device_bo_token(ort_api, &in_meta[i].tok, k_dev, val_bytes, "input", i);
            if (st != NULL) {
                goto cleanup;
            }
            in_meta[i].is_dev         = 1u;
            in_views[i].is_device_bo  = 1u;
            in_views[i].data          = NULL;
            in_views[i].bo            = in_meta[i].tok.bo;
            in_views[i].bo_offset     = in_meta[i].tok.byte_offset;
            in_views[i].bo_size_bytes = in_meta[i].tok.size_bytes - in_meta[i].tok.byte_offset;
            in_views[i].layout        = (uint8_t)LITENPU_IO_LAYOUT_RAW;
            any_device_bo = true;
        } else {
            if (raw_ptr == NULL && val_bytes > 0u) {
                st = ep_make_status(ort_api, ORT_INVALID_ARGUMENT,
                                    "LiteNPUExecutionProvider Compute: input[%zu] CPU data pointer is NULL", i);
                goto cleanup;
            }
            in_meta[i].is_dev        = 0u;
            in_meta[i].host_ptr      = (void *)(uintptr_t)raw_ptr;
            in_views[i].is_device_bo = 0u;
            in_views[i].data         = (void *)(uintptr_t)raw_ptr;
            in_views[i].layout       = (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
        }
    }

    /* 2. Infer all output shapes in a single batched call, then obtain output OrtValues */
    if (n_out > 0u) {
        rc = litenpu_ort_core_infer_output_shapes(
            kernel, in_views, n_in, out_shapes, n_out);
        if (rc != LITENPU_OK) {
            st = ep_make_status(
                ort_api, ORT_RUNTIME_EXCEPTION,
                "LiteNPUExecutionProvider Compute: failed to infer output shapes (rc=%d)",
                rc);
            goto cleanup;
        }
    }

    for (i = 0u; i < n_out; ++i) {
        OrtValue *out_val = NULL;
        OrtTensorTypeAndShapeInfo *tinfo = NULL;
        enum ONNXTensorElementDataType onnx_dtype = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        size_t ndim = 0u;
        size_t val_bytes = 0u;
        uint8_t mapped_dtype = 0u;
        const OrtMemoryDevice *mem_dev = NULL;
        void *raw_ptr = NULL;

        litenpu_ort_core_io_view_init(&out_views[i]);
        if (out_infos != NULL && i < num_out_infos &&
            out_infos[i].direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
            out_meta[i].is_state = 1u;
        }

        if (out_shapes[i].ndim == 0u || out_shapes[i].ndim > LITENPU_TENSOR_MAX_DIMS) {
            st = ep_make_status(
                ort_api, ORT_RUNTIME_EXCEPTION,
                "LiteNPUExecutionProvider Compute: inferred output[%zu] rank %u out of range",
                i, (unsigned)out_shapes[i].ndim);
            goto cleanup;
        }

        st = ort_api->KernelContext_GetOutput(
            kernel_context, i, out_shapes[i].dims, (size_t)out_shapes[i].ndim, &out_val);
        if (st != NULL) {
            goto cleanup;
        }
        if (out_val == NULL) {
            st = ep_make_status(ort_api, ORT_RUNTIME_EXCEPTION,
                                "LiteNPUExecutionProvider Compute: output[%zu] OrtValue is NULL", i);
            goto cleanup;
        }

        st = ort_api->GetTensorTypeAndShape(out_val, &tinfo);
        if (st != NULL) {
            goto cleanup;
        }
        st = ort_api->GetTensorElementType(tinfo, &onnx_dtype);
        if (st == NULL) {
            st = ort_api->GetDimensionsCount(tinfo, &ndim);
        }
        if (st == NULL && (ndim == 0u || ndim > LITENPU_TENSOR_MAX_DIMS)) {
            ort_api->ReleaseTensorTypeAndShapeInfo(tinfo);
            st = ep_make_status(
                ort_api, ORT_INVALID_ARGUMENT,
                "LiteNPUExecutionProvider Compute: output[%zu] rank %zu out of range [1, %u]",
                i, ndim, (unsigned)LITENPU_TENSOR_MAX_DIMS);
            goto cleanup;
        }
        if (st == NULL) {
            st = ort_api->GetDimensions(tinfo, out_views[i].dims, ndim);
        }
        ort_api->ReleaseTensorTypeAndShapeInfo(tinfo);
        if (st != NULL) {
            goto cleanup;
        }

        if (!ep_onnx_dtype_to_litenpu(onnx_dtype, &mapped_dtype)) {
            st = ep_make_status(
                ort_api, ORT_NOT_IMPLEMENTED,
                "LiteNPUExecutionProvider Compute: output[%zu] unsupported ONNX dtype (%d)",
                i, (int)onnx_dtype);
            goto cleanup;
        }

        st = ort_api->GetTensorSizeInBytes(out_val, &val_bytes);
        if (st != NULL) {
            goto cleanup;
        }
        st = ort_api->GetTensorMutableData(out_val, &raw_ptr);
        if (st != NULL) {
            goto cleanup;
        }

        out_views[i].ndim  = (uint32_t)ndim;
        out_views[i].dtype = mapped_dtype;
        out_meta[i].bytes  = val_bytes;

        mem_dev = ep_api->Value_GetMemoryDevice(out_val);
        if (litenpu_ort_ep_mem_device_is_litenpu(ep_api, mem_dev, vendor_id) != 0) {
            if (!litenpu_ort_ep_bo_resolve(raw_ptr, &out_meta[i].tok)) {
                st = ep_make_status(
                    ort_api, ORT_INVALID_ARGUMENT,
                    "LiteNPUExecutionProvider output[%zu]: unregistered or invalid LiteNPU BO handle",
                    i);
                goto cleanup;
            }
            st = ep_validate_device_bo_token(ort_api, &out_meta[i].tok, k_dev, val_bytes, "output", i);
            if (st != NULL) {
                goto cleanup;
            }
            out_meta[i].is_dev         = 1u;
            out_views[i].is_device_bo  = 1u;
            out_views[i].data          = NULL;
            out_views[i].bo            = out_meta[i].tok.bo;
            out_views[i].bo_offset     = out_meta[i].tok.byte_offset;
            out_views[i].bo_size_bytes = out_meta[i].tok.size_bytes - out_meta[i].tok.byte_offset;
            out_views[i].layout        = (uint8_t)LITENPU_IO_LAYOUT_RAW;
            any_device_bo = true;
        } else {
            if (raw_ptr == NULL && val_bytes > 0u) {
                st = ep_make_status(ort_api, ORT_INVALID_ARGUMENT,
                                    "LiteNPUExecutionProvider Compute: output[%zu] CPU data pointer is NULL", i);
                goto cleanup;
            }
            out_meta[i].is_dev        = 0u;
            out_meta[i].host_ptr      = raw_ptr;
            out_views[i].is_device_bo = 0u;
            out_views[i].data         = raw_ptr;
            out_views[i].layout       = (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
        }
    }

    /*
     * 3. Fast path: pure zero-staging DEVICE_ONLY BO direct execution.
     * Supports single-IO (1-in / 1-out, static or exact tier_m shape) native
     * quantized LiteNPU BOs without host wrapper fusion, TP2 sharding,
     * STATE_INOUT, or layout/row-pad host transforms (0 H2C, 0 C2H), matching
     * core driver `runner_validate_device_resident_bo_admission`.
     */
    if (any_device_bo && direct_bo_info != NULL &&
        ep_can_try_direct_device_bo(
            direct_bo_info, in_views, in_meta, n_in, out_views, out_meta, n_out)) {
        try_direct_device_bo = true;
    }

    if (try_direct_device_bo) {
        err_buf[0] = '\0';
        rc = litenpu_ort_core_compute_ext(
            kernel, in_views, n_in, out_views, n_out, err_buf, sizeof(err_buf));
        if (rc == LITENPU_OK) {
            goto cleanup;
        }
        /*
         * If the driver's static liveness rejects direct-BO binding for a pure-HW
         * graph (e.g., residual skip input consumed by multiple layers), bridge
         * boundary tensors cleanly while still running 100% on LiteNPU hardware.
         * All other runtime errors propagate immediately without retry.
         */
        if (rc != LITENPU_ERR_UNSUPPORTED_OP) {
            st = ep_make_status(
                ort_api, ORT_RUNTIME_EXCEPTION,
                "LiteNPUExecutionProvider Compute failed (rc=%d): %s",
                rc, (err_buf[0] != '\0') ? err_buf : litenpu_strerror(rc));
            goto cleanup;
        }
    }

    /*
     * 4. Direct CPU-pointer / host-boundary execution path.
     * For OrtKernelImpl (OrtMemTypeCPUInput/OrtMemTypeCPUOutput), all normal
     * inputs and outputs have `is_dev == 0`, so this executes
     * `litenpu_ort_core_compute_ext` directly on ORT's CPU buffers with ZERO
     * `litenpu_bo_read`/`litenpu_bo_write` ping-pong and ZERO extra staging copies.
     */
    for (i = 0u; i < n_in; ++i) {
        if (in_meta[i].is_state != 0u) {
            void *bo_ptr;
            size_t alloc_sz = in_meta[i].bytes;
            if (alloc_sz == 0u) {
                st = ep_make_status(ort_api, ORT_INVALID_ARGUMENT,
                                    "LiteNPUExecutionProvider Compute: STATE_INOUT input[%zu] has 0 bytes", i);
                goto cleanup;
            }
            rc = litenpu_bo_alloc(k_dev, LITENPU_BO_INPUT, (uint64_t)alloc_sz, &in_meta[i].state_bo);
            if (rc != LITENPU_OK || in_meta[i].state_bo == NULL) {
                st = ep_make_status(
                    ort_api, ORT_RUNTIME_EXCEPTION,
                    "LiteNPUExecutionProvider Compute: failed to allocate HOST_VISIBLE BO for STATE_INOUT input[%zu] (rc=%d)",
                    i, rc);
                goto cleanup;
            }
            bo_ptr = litenpu_bo_host_ptr(in_meta[i].state_bo);
            if (bo_ptr == NULL) {
                st = ep_make_status(
                    ort_api, ORT_RUNTIME_EXCEPTION,
                    "LiteNPUExecutionProvider Compute: STATE_INOUT input[%zu] BO has NULL host_ptr", i);
                goto cleanup;
            }
            if (in_meta[i].is_dev != 0u) {
                rc = litenpu_bo_read(
                    k_dev, in_meta[i].tok.bo, in_meta[i].tok.byte_offset, bo_ptr, (uint64_t)alloc_sz);
                if (rc != LITENPU_OK) {
                    st = ep_make_status(
                        ort_api, ORT_RUNTIME_EXCEPTION,
                        "LiteNPUExecutionProvider Compute: failed reading STATE_INOUT input[%zu] BO (rc=%d)",
                        i, rc);
                    goto cleanup;
                }
            } else {
                memcpy(bo_ptr, in_meta[i].host_ptr, alloc_sz);
            }
            in_views[i].is_device_bo  = 0u;
            in_views[i].bo            = in_meta[i].state_bo;
            in_views[i].bo_offset     = 0u;
            in_views[i].bo_size_bytes = (uint64_t)alloc_sz;
            in_views[i].data          = bo_ptr;
            in_views[i].layout        = (uint8_t)LITENPU_IO_LAYOUT_RAW;
        } else if (in_meta[i].is_dev != 0u) {
            size_t sz = in_meta[i].bytes;
            if (sz > 0u) {
                in_meta[i].stage_buf = (uint8_t *)malloc(sz);
                if (in_meta[i].stage_buf == NULL) {
                    st = ep_make_status(ort_api, ORT_FAIL,
                                        "LiteNPUExecutionProvider Compute: OOM staging input[%zu]", i);
                    goto cleanup;
                }
                rc = litenpu_bo_read(
                    k_dev, in_meta[i].tok.bo, in_meta[i].tok.byte_offset,
                    in_meta[i].stage_buf, (uint64_t)sz);
                if (rc != LITENPU_OK) {
                    st = ep_make_status(
                        ort_api, ORT_RUNTIME_EXCEPTION,
                        "LiteNPUExecutionProvider Compute: failed reading input[%zu] BO (rc=%d)",
                        i, rc);
                    goto cleanup;
                }
            }
            in_views[i].is_device_bo  = 0u;
            in_views[i].bo            = NULL;
            in_views[i].bo_offset     = 0u;
            in_views[i].bo_size_bytes = 0u;
            in_views[i].data          = in_meta[i].stage_buf;
            in_views[i].layout        = (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
        }
    }

    for (i = 0u; i < n_out; ++i) {
        if (out_meta[i].is_state != 0u) {
            void *bo_ptr;
            size_t alloc_sz = out_meta[i].bytes;
            if (alloc_sz == 0u) {
                st = ep_make_status(ort_api, ORT_INVALID_ARGUMENT,
                                    "LiteNPUExecutionProvider Compute: STATE_INOUT output[%zu] has 0 bytes", i);
                goto cleanup;
            }
            rc = litenpu_bo_alloc(k_dev, LITENPU_BO_OUTPUT, (uint64_t)alloc_sz, &out_meta[i].state_bo);
            if (rc != LITENPU_OK || out_meta[i].state_bo == NULL) {
                st = ep_make_status(
                    ort_api, ORT_RUNTIME_EXCEPTION,
                    "LiteNPUExecutionProvider Compute: failed to allocate HOST_VISIBLE BO for STATE_INOUT output[%zu] (rc=%d)",
                    i, rc);
                goto cleanup;
            }
            bo_ptr = litenpu_bo_host_ptr(out_meta[i].state_bo);
            if (bo_ptr == NULL) {
                st = ep_make_status(
                    ort_api, ORT_RUNTIME_EXCEPTION,
                    "LiteNPUExecutionProvider Compute: STATE_INOUT output[%zu] BO has NULL host_ptr", i);
                goto cleanup;
            }
            out_views[i].is_device_bo  = 0u;
            out_views[i].bo            = out_meta[i].state_bo;
            out_views[i].bo_offset     = 0u;
            out_views[i].bo_size_bytes = (uint64_t)alloc_sz;
            out_views[i].data          = bo_ptr;
            out_views[i].layout        = (uint8_t)LITENPU_IO_LAYOUT_RAW;
        } else if (out_meta[i].is_dev != 0u) {
            size_t sz = out_meta[i].bytes;
            if (sz > 0u) {
                out_meta[i].stage_buf = (uint8_t *)malloc(sz);
                if (out_meta[i].stage_buf == NULL) {
                    st = ep_make_status(ort_api, ORT_FAIL,
                                        "LiteNPUExecutionProvider Compute: OOM staging output[%zu]", i);
                    goto cleanup;
                }
            }
            out_views[i].is_device_bo  = 0u;
            out_views[i].bo            = NULL;
            out_views[i].bo_offset     = 0u;
            out_views[i].bo_size_bytes = 0u;
            out_views[i].data          = out_meta[i].stage_buf;
            out_views[i].layout        = (uint8_t)LITENPU_IO_LAYOUT_LOGICAL;
        }
    }

    err_buf[0] = '\0';
    rc = litenpu_ort_core_compute_ext(
        kernel, in_views, n_in, out_views, n_out, err_buf, sizeof(err_buf));
    if (rc != LITENPU_OK) {
        st = ep_make_status(
            ort_api, ORT_RUNTIME_EXCEPTION,
            "LiteNPUExecutionProvider Compute failed (rc=%d): %s",
            rc, (err_buf[0] != '\0') ? err_buf : litenpu_strerror(rc));
        goto cleanup;
    }

    /* Copy staged/state outputs back to ORT output buffers */
    for (i = 0u; i < n_out; ++i) {
        size_t sz = out_meta[i].bytes;
        if (sz == 0u) {
            continue;
        }
        if (out_meta[i].is_state != 0u) {
            const void *bo_ptr = litenpu_bo_host_ptr(out_meta[i].state_bo);
            if (out_meta[i].is_dev != 0u) {
                rc = litenpu_bo_write(
                    k_dev, out_meta[i].tok.bo, out_meta[i].tok.byte_offset, bo_ptr, (uint64_t)sz);
                if (rc != LITENPU_OK) {
                    st = ep_make_status(
                        ort_api, ORT_RUNTIME_EXCEPTION,
                        "LiteNPUExecutionProvider Compute: failed writing STATE_INOUT output[%zu] BO (rc=%d)",
                        i, rc);
                    goto cleanup;
                }
            } else {
                memcpy(out_meta[i].host_ptr, bo_ptr, sz);
            }
        } else if (out_meta[i].is_dev != 0u) {
            rc = litenpu_bo_write(
                k_dev, out_meta[i].tok.bo, out_meta[i].tok.byte_offset,
                out_meta[i].stage_buf, (uint64_t)sz);
            if (rc != LITENPU_OK) {
                st = ep_make_status(
                    ort_api, ORT_RUNTIME_EXCEPTION,
                    "LiteNPUExecutionProvider Compute: failed writing output[%zu] BO (rc=%d)",
                    i, rc);
                goto cleanup;
            }
        }
    }

cleanup:
    for (i = 0u; i < n_in; ++i) {
        if (in_meta[i].state_bo != NULL) {
            (void)litenpu_bo_free(k_dev, in_meta[i].state_bo);
            in_meta[i].state_bo = NULL;
        }
        free(in_meta[i].stage_buf);
        in_meta[i].stage_buf = NULL;
    }
    for (i = 0u; i < n_out; ++i) {
        if (out_meta[i].state_bo != NULL) {
            (void)litenpu_bo_free(k_dev, out_meta[i].state_bo);
            out_meta[i].state_bo = NULL;
        }
        free(out_meta[i].stage_buf);
        out_meta[i].stage_buf = NULL;
    }
    free(heap_in);
    free(heap_out);
    free(heap_shapes);
    free(heap_in_meta);
    free(heap_out_meta);
    return st;
}

static OrtStatus *ORT_API_CALL ep_node_compute(
    OrtNodeComputeInfo *this_ptr,
    void               *compute_state,
    OrtKernelContext   *kernel_context)
{
    litenpu_ort_ep_compute_info_t *info;

    (void)compute_state;
    if (this_ptr == NULL) {
        return NULL;
    }
    info = (litenpu_ort_ep_compute_info_t *)this_ptr;
    if (info->magic != LITENPU_ORT_EP_COMP_MAGIC ||
        info->ort_api == NULL ||
        info->ep_api == NULL ||
        info->kernel == NULL) {
        return NULL;
    }

    return ep_execute_kernel_common(
        info->ort_api,
        info->ep_api,
        info->vendor_id,
        info->kernel,
        info->in_infos,
        info->num_inputs,
        info->out_infos,
        info->num_outputs,
        info,
        kernel_context);
}

static void ep_destroy_compute_info(litenpu_ort_ep_compute_info_t *info)
{
    if (info == NULL) {
        return;
    }
    info->magic = 0u;
    if (info->kernel != NULL) {
        litenpu_ort_core_destroy(info->kernel);
        info->kernel = NULL;
    }
    free(info->in_infos);
    info->in_infos = NULL;
    free(info->out_infos);
    info->out_infos = NULL;
    free(info);
}

/* CPU-MemType OrtKernelImpl & KernelRegistry Support (Zero-Ping-Pong Host-Bridge Path) --------- */

static bool ep_has_kernel_reg_api(const OrtApi *ort_api, const OrtEpApi *ep_api)
{
    if (ort_api == NULL || ep_api == NULL) {
        return false;
    }
    return ep_api->CreateKernelRegistry != NULL &&
           ep_api->ReleaseKernelRegistry != NULL &&
           ep_api->KernelRegistry_AddKernel != NULL &&
           ep_api->CreateKernelDefBuilder != NULL &&
           ep_api->ReleaseKernelDefBuilder != NULL &&
           ep_api->KernelDefBuilder_SetOperatorType != NULL &&
           ep_api->KernelDefBuilder_SetDomain != NULL &&
           ep_api->KernelDefBuilder_SetSinceVersion != NULL &&
           ep_api->KernelDefBuilder_SetExecutionProvider != NULL &&
           ep_api->KernelDefBuilder_SetInputMemType != NULL &&
           ep_api->KernelDefBuilder_SetOutputMemType != NULL &&
           ep_api->KernelDefBuilder_AddTypeConstraint != NULL &&
           ep_api->KernelDefBuilder_Build != NULL &&
           ep_api->ReleaseKernelDef != NULL &&
           ep_api->GetTensorDataType != NULL &&
           ep_api->EpGraphSupportInfo_AddSingleNode != NULL &&
           ep_api->KernelInfo_GetEp != NULL &&
           ort_api->KernelInfoGetAttribute_int64 != NULL &&
           ort_api->KernelInfoGetAttribute_string != NULL &&
           ort_api->KernelInfo_GetInputCount != NULL &&
           ort_api->KernelInfo_GetOutputCount != NULL &&
           ort_api->Node_GetNumInputs != NULL &&
           ort_api->Node_GetInputs != NULL &&
           ort_api->Node_GetNumOutputs != NULL &&
           ort_api->Node_GetOutputs != NULL &&
           ort_api->GetValueInfoTypeInfo != NULL &&
           ort_api->CastTypeInfoToTensorInfo != NULL &&
           ort_api->GetTensorElementType != NULL;
}

static bool ep_status_is_attr_missing(const OrtApi *ort_api, const OrtStatus *st)
{
    OrtErrorCode code;
    if (st == NULL) {
        return false;
    }
    code = (ort_api != NULL && ort_api->GetErrorCode != NULL)
               ? ort_api->GetErrorCode(st)
               : ORT_FAIL;
    return code == ORT_NOT_FOUND || code == ORT_FAIL;
}

static OrtStatus *ep_read_kinfo_attr_int64(
    const OrtApi        *ort_api,
    const OrtKernelInfo *info,
    const char          *attr_name,
    bool                *present_out,
    int64_t             *val_out)
{
    int64_t val = 0;
    OrtStatus *st;

    *present_out = false;
    *val_out = 0;
    st = ort_api->KernelInfoGetAttribute_int64(info, attr_name, &val);
    if (st != NULL) {
        if (ep_status_is_attr_missing(ort_api, st)) {
            if (ort_api->ReleaseStatus != NULL) {
                ort_api->ReleaseStatus(st);
            }
            return NULL;
        }
        return st;
    }
    *present_out = true;
    *val_out = val;
    return NULL;
}

static OrtStatus *ep_read_kinfo_attr_string_bytes(
    const OrtApi        *ort_api,
    const OrtKernelInfo *info,
    const char          *attr_name,
    bool                *present_out,
    uint8_t            **bytes_out,
    size_t              *len_out)
{
    size_t sz = 0u;
    size_t raw_len = 0u;
    uint8_t *buf = NULL;
    OrtStatus *st;

    *present_out = false;
    *bytes_out = NULL;
    *len_out = 0u;

    /*
     * ORT KernelInfoGetAttribute_string sets `sz = raw_len + 1` (including a
     * trailing NUL terminator) while preserving embedded 0x00 and 0x80..0xFF
     * bytes in `buf[0 .. sz - 2]`, and returns ORT_FAIL or ORT_NOT_FOUND when
     * an optional attribute is absent.
     */
    st = ort_api->KernelInfoGetAttribute_string(info, attr_name, NULL, &sz);
    if (st != NULL) {
        if (ep_status_is_attr_missing(ort_api, st)) {
            if (ort_api->ReleaseStatus != NULL) {
                ort_api->ReleaseStatus(st);
            }
            return NULL;
        }
        return st;
    }

    raw_len = (sz > 0u) ? (sz - 1u) : 0u;
    if (raw_len > LITENPU_ORT_EP_MAX_SIDECAR_SZ) {
        return ep_make_status(
            ort_api, ORT_INVALID_GRAPH,
            "EPContext attribute '%s' byte length (%zu) exceeds hard limit (%zu)",
            attr_name, raw_len, LITENPU_ORT_EP_MAX_SIDECAR_SZ);
    }

    buf = (uint8_t *)malloc(raw_len + 1u);
    if (buf == NULL) {
        return ep_make_status(
            ort_api, ORT_FAIL,
            "Out of memory allocating %zu bytes for EPContext attribute '%s'",
            raw_len + 1u, attr_name);
    }
    if (sz > 0u) {
        size_t got_sz = raw_len + 1u;
        st = ort_api->KernelInfoGetAttribute_string(info, attr_name, (char *)buf, &got_sz);
        if (st != NULL) {
            free(buf);
            return st;
        }
        raw_len = (got_sz > 0u) ? (got_sz - 1u) : 0u;
    }
    buf[raw_len] = 0u;

    *present_out = true;
    *bytes_out = buf;
    *len_out = raw_len;
    return NULL;
}

static OrtStatus *ORT_API_CALL ep_kernel_compute(
    OrtKernelImpl    *this_ptr,
    OrtKernelContext *context)
{
    litenpu_ort_ep_kernel_impl_t *kimpl;

    if (this_ptr == NULL) {
        return NULL;
    }
    kimpl = (litenpu_ort_ep_kernel_impl_t *)this_ptr;
    if (kimpl->magic != LITENPU_ORT_EP_KERN_MAGIC ||
        kimpl->ort_api == NULL ||
        kimpl->ep_api == NULL ||
        kimpl->kernel == NULL) {
        return NULL;
    }

    return ep_execute_kernel_common(
        kimpl->ort_api,
        kimpl->ep_api,
        kimpl->vendor_id,
        kimpl->kernel,
        kimpl->in_infos,
        kimpl->num_inputs,
        kimpl->out_infos,
        kimpl->num_outputs,
        NULL,
        context);
}

static void ORT_API_CALL ep_kernel_release(OrtKernelImpl *this_ptr)
{
    litenpu_ort_ep_kernel_impl_t *kimpl = (litenpu_ort_ep_kernel_impl_t *)this_ptr;
    if (kimpl == NULL || kimpl->magic != LITENPU_ORT_EP_KERN_MAGIC) {
        return;
    }
    kimpl->magic = 0u;
    if (kimpl->kernel != NULL) {
        litenpu_ort_core_destroy(kimpl->kernel);
        kimpl->kernel = NULL;
    }
    free(kimpl->in_infos);
    kimpl->in_infos = NULL;
    free(kimpl->out_infos);
    kimpl->out_infos = NULL;
    free(kimpl);
}

static OrtStatus *ORT_API_CALL ep_kernel_create(
    void                *kernel_create_func_state,
    const OrtKernelInfo *info,
    OrtKernelImpl      **kernel_out)
{
    const OrtEp *ep_base = NULL;
    litenpu_ort_ep_instance_t *ep = (litenpu_ort_ep_instance_t *)kernel_create_func_state;
    const OrtApi *ort_api;
    const OrtEpApi *ep_api;
    bool has_forbid_str = false;
    uint8_t *forbid_bytes = NULL;
    size_t forbid_len = 0u;
    bool has_forbid_int = false;
    int64_t forbid_int = 0;
    bool has_source = false;
    uint8_t *source_bytes = NULL;
    size_t source_len = 0u;
    bool has_main_ctx = false;
    int64_t main_ctx = 0;
    bool has_embed_mode = false;
    int64_t embed_mode = 0;
    bool has_cache_ctx = false;
    uint8_t *cache_bytes = NULL;
    size_t cache_len = 0u;
    bool has_hw_arch = false;
    uint8_t *hw_arch_bytes = NULL;
    size_t hw_arch_len = 0u;
    bool has_max_size = false;
    int64_t max_size_attr = 0;
    char base_dir_buf[LITENPU_ORT_EP_MAX_PATH_BUF];
    const char *eff_base_dir = NULL;
    uint8_t *env_buf = NULL;
    size_t env_len = 0u;
    bool env_buf_owned = false;
    litenpu_epc_parsed_t *parsed = NULL;
    litenpu_ort_custom_op_t *kernel = NULL;
    litenpu_ort_ep_kernel_impl_t *kimpl = NULL;
    size_t k_in = 0u, k_out = 0u;
    size_t info_in = 0u, info_out = 0u;
    char err_buf[LITENPU_ORT_EP_ERR_CAP];
    OrtStatus *st = NULL;
    int erc;
    int rc;
    size_t j;

    if (kernel_out != NULL) {
        *kernel_out = NULL;
    }
    if (ep == NULL || ep->magic != LITENPU_ORT_EP_INST_MAGIC ||
        ep->ort_api == NULL || ep->ep_api == NULL) {
        return NULL;
    }
    ort_api = ep->ort_api;
    ep_api  = ep->ep_api;

    if (info == NULL || kernel_out == NULL) {
        return ep_make_status(ort_api, ORT_INVALID_ARGUMENT,
                              "LiteNPUExecutionProvider KernelCreate: NULL info or kernel_out");
    }

    /* Recover OrtEp instance via KernelInfo_GetEp (Guardrail A1-2) */
    if (ep_api->KernelInfo_GetEp != NULL) {
        st = ep_api->KernelInfo_GetEp(info, &ep_base);
        if (st != NULL) {
            return st;
        }
        if (ep_base != NULL) {
            litenpu_ort_ep_instance_t *from_info = (litenpu_ort_ep_instance_t *)(uintptr_t)ep_base;
            if (from_info->magic == LITENPU_ORT_EP_INST_MAGIC) {
                ep = from_info;
            }
        }
    }

    if (ep->context_enable != 0) {
        return ep_make_status(
            ort_api, ORT_NOT_IMPLEMENTED,
            "LiteNPUExecutionProvider is offline-compiled only and does not support online EPContext generation");
    }

    /* Reject forbidden non-standard attribute */
    st = ep_read_kinfo_attr_string_bytes(
        ort_api, info, LP_EPC_FORBIDDEN_ATTR_EP_CACHE_CONTEXT_CONTENT,
        &has_forbid_str, &forbid_bytes, &forbid_len);
    free(forbid_bytes);
    forbid_bytes = NULL;
    if (st != NULL) {
        goto fail;
    }
    if (has_forbid_str) {
        st = ep_make_status(
            ort_api, ORT_INVALID_GRAPH,
            "LiteNPUExecutionProvider KernelCreate: forbidden attribute '%s' is not allowed",
            LP_EPC_FORBIDDEN_ATTR_EP_CACHE_CONTEXT_CONTENT);
        goto fail;
    }
    st = ep_read_kinfo_attr_int64(
        ort_api, info, LP_EPC_FORBIDDEN_ATTR_EP_CACHE_CONTEXT_CONTENT,
        &has_forbid_int, &forbid_int);
    if (st != NULL) {
        goto fail;
    }
    if (has_forbid_int) {
        st = ep_make_status(
            ort_api, ORT_INVALID_GRAPH,
            "LiteNPUExecutionProvider KernelCreate: forbidden attribute '%s' is not allowed",
            LP_EPC_FORBIDDEN_ATTR_EP_CACHE_CONTEXT_CONTENT);
        goto fail;
    }

    st = ep_read_kinfo_attr_string_bytes(
        ort_api, info, LP_EPC_ATTR_SOURCE, &has_source, &source_bytes, &source_len);
    if (st != NULL) {
        goto fail;
    }
    if (!has_source || source_bytes == NULL ||
        source_len != strlen(LP_EPC_SOURCE_CANONICAL) ||
        memcmp(source_bytes, LP_EPC_SOURCE_CANONICAL, source_len) != 0) {
        st = ep_make_status(
            ort_api, ORT_INVALID_GRAPH,
            "LiteNPUExecutionProvider KernelCreate: EPContext 'source' must equal '%s'",
            LP_EPC_SOURCE_CANONICAL);
        goto fail;
    }

    st = ep_read_kinfo_attr_int64(
        ort_api, info, LP_EPC_ATTR_MAIN_CONTEXT, &has_main_ctx, &main_ctx);
    if (st != NULL) {
        goto fail;
    }
    if (!has_main_ctx || main_ctx != (int64_t)LP_EPC_MAIN_CONTEXT_MAIN) {
        st = ep_make_status(
            ort_api, ORT_NOT_IMPLEMENTED,
            "LiteNPUExecutionProvider KernelCreate requires main_context=1 on EPContext nodes (got %" PRId64 ")",
            main_ctx);
        goto fail;
    }

    st = ep_read_kinfo_attr_int64(
        ort_api, info, LP_EPC_ATTR_EMBED_MODE, &has_embed_mode, &embed_mode);
    if (st != NULL) {
        goto fail;
    }
    if (!has_embed_mode ||
        (embed_mode != (int64_t)LP_EPC_EMBED_MODE_EXTERNAL &&
         embed_mode != (int64_t)LP_EPC_EMBED_MODE_EMBEDDED)) {
        st = ep_make_status(
            ort_api, ORT_INVALID_GRAPH,
            "LiteNPUExecutionProvider KernelCreate: EPContext 'embed_mode' must be 0 or 1 (present=%d, value=%" PRId64 ")",
            has_embed_mode ? 1 : 0, embed_mode);
        goto fail;
    }

    st = ep_read_kinfo_attr_string_bytes(
        ort_api, info, LP_EPC_ATTR_EP_CACHE_CONTEXT, &has_cache_ctx, &cache_bytes, &cache_len);
    if (st != NULL) {
        goto fail;
    }
    if (!has_cache_ctx || cache_bytes == NULL || cache_len == 0u) {
        st = ep_make_status(
            ort_api, ORT_INVALID_GRAPH,
            "LiteNPUExecutionProvider KernelCreate: missing or empty EPContext 'ep_cache_context' attribute");
        goto fail;
    }

    base_dir_buf[0] = '\0';
    if (ep->base_dir[0] != '\0') {
        eff_base_dir = ep->base_dir;
    } else if (ep->mu_init != 0) {
        pthread_mutex_lock(&ep->mu);
        if (ep->graph_base_dir[0] != '\0') {
            (void)snprintf(base_dir_buf, sizeof(base_dir_buf), "%s", ep->graph_base_dir);
            eff_base_dir = base_dir_buf;
        }
        pthread_mutex_unlock(&ep->mu);
    }

    if (embed_mode == (int64_t)LP_EPC_EMBED_MODE_EMBEDDED) {
        env_buf = cache_bytes;
        env_len = cache_len;
        env_buf_owned = false;
    } else {
        st = ep_read_sidecar_file_checked(
            ep, ort_api, eff_base_dir, (const char *)cache_bytes, cache_len, &env_buf, &env_len);
        if (st != NULL) {
            goto fail;
        }
        env_buf_owned = true;
    }

    parsed = (litenpu_epc_parsed_t *)calloc(1u, sizeof(*parsed));
    if (parsed == NULL) {
        st = ep_make_status(ort_api, ORT_FAIL,
                            "LiteNPUExecutionProvider KernelCreate: OOM allocating EPContext parser state");
        goto fail;
    }

    erc = litenpu_epc_parse_and_validate(env_buf, env_len, NULL, parsed);
    if (erc != LP_EPC_OK) {
        st = ep_make_status(
            ort_api, ORT_INVALID_GRAPH,
            "LiteNPUExecutionProvider KernelCreate: invalid EPContext binary envelope (%s, code=%d)",
            litenpu_epc_status_str(erc), erc);
        goto fail;
    }

    st = ep_read_kinfo_attr_string_bytes(
        ort_api, info, LP_EPC_ATTR_HARDWARE_ARCHITECTURE,
        &has_hw_arch, &hw_arch_bytes, &hw_arch_len);
    if (st != NULL) {
        goto fail;
    }
    if (has_hw_arch && hw_arch_len > 0u &&
        parsed->hw_fp.hw_arch_str != NULL && parsed->hw_fp.hw_arch_str_bytes > 0u) {
        if (hw_arch_len != (size_t)parsed->hw_fp.hw_arch_str_bytes ||
            memcmp(hw_arch_bytes, parsed->hw_fp.hw_arch_str, hw_arch_len) != 0) {
            st = ep_make_status(
                ort_api, ORT_INVALID_GRAPH,
                "LiteNPUExecutionProvider KernelCreate: node 'hardware_architecture' disagrees with TLV_HW_FINGERPRINT");
            goto fail;
        }
    }

    st = ep_read_kinfo_attr_int64(
        ort_api, info, LP_EPC_ATTR_MAX_SIZE, &has_max_size, &max_size_attr);
    if (st != NULL) {
        goto fail;
    }
    if (has_max_size && (max_size_attr < 0 ||
        (max_size_attr > 0 && (uint64_t)max_size_attr < parsed->header.total_bytes))) {
        st = ep_make_status(
            ort_api, ORT_INVALID_GRAPH,
            "LiteNPUExecutionProvider KernelCreate: node 'max_size' (%" PRId64 ") < payload total_bytes (%" PRIu64 ")",
            max_size_attr, parsed->header.total_bytes);
        goto fail;
    }

    err_buf[0] = '\0';
    rc = litenpu_ort_core_create_from_epc(
        parsed,
        eff_base_dir,
        ep->device_uri,
        ep->engine_mask,
        ep->has_engine_mask,
        ep->fallback_policy,
        &kernel,
        err_buf,
        sizeof(err_buf));
    if (rc != LITENPU_OK || kernel == NULL) {
        st = ep_make_status(
            ort_api, ORT_EP_FAIL,
            "LiteNPUExecutionProvider KernelCreate: failed to instantiate kernel from EPContext (rc=%d): %s",
            rc, (err_buf[0] != '\0') ? err_buf : litenpu_strerror(rc));
        goto fail;
    }

    rc = litenpu_ort_core_get_io_counts(kernel, &k_in, &k_out);
    if (rc != LITENPU_OK) {
        st = ep_make_status(
            ort_api, ORT_EP_FAIL,
            "LiteNPUExecutionProvider KernelCreate: failed to read kernel IO counts (rc=%d)",
            rc);
        goto fail;
    }

    st = ort_api->KernelInfo_GetInputCount(info, &info_in);
    if (st == NULL) {
        st = ort_api->KernelInfo_GetOutputCount(info, &info_out);
    }
    if (st != NULL) {
        goto fail;
    }
    if (info_in != k_in || info_out != k_out) {
        st = ep_make_status(
            ort_api, ORT_INVALID_GRAPH,
            "LiteNPUExecutionProvider KernelCreate: node IO count (%zu in, %zu out) "
            "mismatches compiled package (%zu in, %zu out)",
            info_in, info_out, k_in, k_out);
        goto fail;
    }

    kimpl = (litenpu_ort_ep_kernel_impl_t *)calloc(1u, sizeof(*kimpl));
    if (kimpl == NULL) {
        st = ep_make_status(ort_api, ORT_FAIL,
                            "LiteNPUExecutionProvider KernelCreate: OOM allocating OrtKernelImpl");
        goto fail;
    }

    kimpl->base.ort_version_supported    = ORT_API_VERSION;
    kimpl->base.flags                    = 0u;
    kimpl->base.Compute                  = ep_kernel_compute;
    kimpl->base.Release                  = ep_kernel_release;
    kimpl->base.PrePackWeight            = NULL;
    kimpl->base.SetSharedPrePackedWeight = NULL;

    kimpl->magic       = LITENPU_ORT_EP_KERN_MAGIC;
    kimpl->ort_api     = ort_api;
    kimpl->ep_api      = ep_api;
    kimpl->vendor_id   = (uint32_t)LITENPU_ORT_EP_VENDOR_ID;
    kimpl->kernel      = kernel;
    kimpl->num_inputs  = k_in;
    kimpl->num_outputs = k_out;

    if (k_in > 0u) {
        kimpl->in_infos = (litenpu_io_info_t *)calloc(k_in, sizeof(*kimpl->in_infos));
        if (kimpl->in_infos == NULL) {
            st = ep_make_status(ort_api, ORT_FAIL,
                                "LiteNPUExecutionProvider KernelCreate: OOM allocating input IO metadata");
            goto fail;
        }
        for (j = 0u; j < k_in; ++j) {
            rc = litenpu_ort_core_get_io_info(kernel, false, j, &kimpl->in_infos[j]);
            if (rc != LITENPU_OK) {
                st = ep_make_status(ort_api, ORT_EP_FAIL,
                                    "LiteNPUExecutionProvider KernelCreate: failed reading input[%zu] info (rc=%d)",
                                    j, rc);
                goto fail;
            }
        }
    }
    if (k_out > 0u) {
        kimpl->out_infos = (litenpu_io_info_t *)calloc(k_out, sizeof(*kimpl->out_infos));
        if (kimpl->out_infos == NULL) {
            st = ep_make_status(ort_api, ORT_FAIL,
                                "LiteNPUExecutionProvider KernelCreate: OOM allocating output IO metadata");
            goto fail;
        }
        for (j = 0u; j < k_out; ++j) {
            rc = litenpu_ort_core_get_io_info(kernel, true, j, &kimpl->out_infos[j]);
            if (rc != LITENPU_OK) {
                st = ep_make_status(ort_api, ORT_EP_FAIL,
                                    "LiteNPUExecutionProvider KernelCreate: failed reading output[%zu] info (rc=%d)",
                                    j, rc);
                goto fail;
            }
        }
    }

    kernel = NULL;
    *kernel_out = &kimpl->base;
    kimpl = NULL;

fail:
    if (kimpl != NULL) {
        ep_kernel_release(&kimpl->base);
    }
    if (kernel != NULL) {
        litenpu_ort_core_destroy(kernel);
    }
    free(parsed);
    if (env_buf_owned) {
        free(env_buf);
    }
    free(hw_arch_bytes);
    free(cache_bytes);
    free(source_bytes);
    return st;
}

static const char *ORT_API_CALL ep_get_name(const OrtEp *this_ptr);

static OrtStatus *ORT_API_CALL ep_get_kernel_registry(
    OrtEp                    *this_ptr,
    const OrtKernelRegistry **kernel_registry)
{
    static const enum ONNXTensorElementDataType k_epc_tensor_dtypes[13] = {
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64,
        ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16
    };
    litenpu_ort_ep_instance_t *ep = (litenpu_ort_ep_instance_t *)this_ptr;
    const OrtApi *ort_api;
    const OrtEpApi *ep_api;
    OrtKernelRegistry *reg = NULL;
    OrtKernelDefBuilder *builder = NULL;
    OrtKernelDef *kdef = NULL;
    const OrtDataType *ort_dtypes[13];
    OrtStatus *st = NULL;
    size_t idx;

    if (kernel_registry != NULL) {
        *kernel_registry = NULL;
    }
    if (ep == NULL || ep->magic != LITENPU_ORT_EP_INST_MAGIC ||
        ep->ort_api == NULL || ep->ep_api == NULL || kernel_registry == NULL) {
        return NULL;
    }
    ort_api = ep->ort_api;
    ep_api  = ep->ep_api;

    if (!ep_has_kernel_reg_api(ort_api, ep_api)) {
        *kernel_registry = NULL;
        return NULL;
    }

    if (ep->mu_init != 0) {
        pthread_mutex_lock(&ep->mu);
    }
    if (ep->kernel_registry != NULL) {
        *kernel_registry = ep->kernel_registry;
        if (ep->mu_init != 0) {
            pthread_mutex_unlock(&ep->mu);
        }
        return NULL;
    }

    st = ep_api->CreateKernelRegistry(&reg);
    if (st != NULL) {
        goto fail;
    }
    st = ep_api->CreateKernelDefBuilder(&builder);
    if (st != NULL) {
        goto fail;
    }
    st = ep_api->KernelDefBuilder_SetDomain(builder, LP_EPC_ONNX_DOMAIN);
    if (st == NULL) {
        st = ep_api->KernelDefBuilder_SetOperatorType(builder, LP_EPC_ONNX_OP_TYPE);
    }
    if (st == NULL) {
        st = ep_api->KernelDefBuilder_SetSinceVersion(builder, 1, INT_MAX);
    }
    if (st == NULL) {
        st = ep_api->KernelDefBuilder_SetExecutionProvider(builder, ep_get_name(&ep->base));
    }
    if (st != NULL) {
        goto fail;
    }

    for (idx = 0u; idx < 13u; ++idx) {
        ort_dtypes[idx] = NULL;
        st = ep_api->GetTensorDataType(k_epc_tensor_dtypes[idx], &ort_dtypes[idx]);
        if (st != NULL) {
            goto fail;
        }
    }
    st = ep_api->KernelDefBuilder_AddTypeConstraint(builder, "T", ort_dtypes, 13u);
    if (st != NULL) {
        goto fail;
    }

    /*
     * Guardrail A1-1: ORT KernelDef keys OrtMemType by actual runtime port
     * index (0, 1, 2, ...), not formal variadic parameter 0. Bind every port
     * index up to LP_EPC_MAX_IOS - 1 to CPU memory so 2-3+ output islands
     * (QKV, Gate/Up) execute with ZERO MemcpyFromHost / MemcpyToHost nodes.
     */
    for (idx = 0u; idx < (size_t)LP_EPC_MAX_IOS; ++idx) {
        st = ep_api->KernelDefBuilder_SetInputMemType(builder, idx, OrtMemTypeCPUInput);
        if (st != NULL) {
            goto fail;
        }
        st = ep_api->KernelDefBuilder_SetOutputMemType(builder, idx, OrtMemTypeCPUOutput);
        if (st != NULL) {
            goto fail;
        }
    }

    st = ep_api->KernelDefBuilder_Build(builder, &kdef);
    if (st != NULL) {
        goto fail;
    }
    st = ep_api->KernelRegistry_AddKernel(reg, kdef, ep_kernel_create, (void *)ep);
    if (st != NULL) {
        goto fail;
    }

    ep_api->ReleaseKernelDef(kdef);
    kdef = NULL;
    ep_api->ReleaseKernelDefBuilder(builder);
    builder = NULL;

    ep->kernel_registry = reg;
    *kernel_registry = ep->kernel_registry;
    if (ep->mu_init != 0) {
        pthread_mutex_unlock(&ep->mu);
    }
    return NULL;

fail:
    if (kdef != NULL) {
        ep_api->ReleaseKernelDef(kdef);
    }
    if (builder != NULL) {
        ep_api->ReleaseKernelDefBuilder(builder);
    }
    if (reg != NULL) {
        ep_api->ReleaseKernelRegistry(reg);
    }
    if (ep->mu_init != 0) {
        pthread_mutex_unlock(&ep->mu);
    }
    return st;
}

static bool ep_value_info_is_native_int8_tensor(
    const OrtApi       *ort_api,
    const OrtValueInfo *vi)
{
    const OrtTypeInfo *ti = NULL;
    const OrtTensorTypeAndShapeInfo *tsi = NULL;
    enum ONNXTensorElementDataType elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    OrtStatus *st;

    if (ort_api == NULL || vi == NULL) {
        return false;
    }
    st = ort_api->GetValueInfoTypeInfo(vi, &ti);
    if (st != NULL) {
        if (ort_api->ReleaseStatus != NULL) {
            ort_api->ReleaseStatus(st);
        }
        return false;
    }
    if (ti == NULL) {
        return false;
    }
    st = ort_api->CastTypeInfoToTensorInfo(ti, &tsi);
    if (st != NULL) {
        if (ort_api->ReleaseStatus != NULL) {
            ort_api->ReleaseStatus(st);
        }
        return false;
    }
    if (tsi == NULL) {
        return false;
    }
    st = ort_api->GetTensorElementType(tsi, &elem_type);
    if (st != NULL) {
        if (ort_api->ReleaseStatus != NULL) {
            ort_api->ReleaseStatus(st);
        }
        return false;
    }
    return elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 ||
           elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
}

static bool ep_node_is_direct_bo_eligible(
    const OrtApi               *ort_api,
    const OrtNode              *node,
    const litenpu_epc_parsed_t *parsed)
{
    size_t n_in = 0u, n_out = 0u;
    const OrtValueInfo *in_vi = NULL;
    const OrtValueInfo *out_vi = NULL;
    OrtStatus *st;
    uint16_t k;

    if (ort_api == NULL || node == NULL || parsed == NULL) {
        return false;
    }
    if (parsed->variant_table.num_shards > 1u || parsed->has_wrapper_fusion) {
        return false;
    }

    for (k = 0u; k < parsed->io_count; ++k) {
        const litenpu_epc_io_desc_t *io = &parsed->ios[k];
        if (io->direction == (uint8_t)LP_EPC_IO_DIR_STATE_INOUT ||
            io->layout != (uint8_t)LP_EPC_IO_LAYOUT_RAW ||
            (io->litenpu_dtype != (uint8_t)LITENPU_DTYPE_INT8 &&
             io->litenpu_dtype != (uint8_t)LITENPU_DTYPE_UINT8)) {
            return false;
        }
    }

    st = ort_api->Node_GetNumInputs(node, &n_in);
    if (st != NULL) {
        if (ort_api->ReleaseStatus != NULL) {
            ort_api->ReleaseStatus(st);
        }
        return false;
    }
    st = ort_api->Node_GetNumOutputs(node, &n_out);
    if (st != NULL) {
        if (ort_api->ReleaseStatus != NULL) {
            ort_api->ReleaseStatus(st);
        }
        return false;
    }
    /* Match core driver runner_validate_device_resident_bo_admission (1-in / 1-out). */
    if (n_in != 1u || n_out != 1u) {
        return false;
    }

    st = ort_api->Node_GetInputs(node, &in_vi, 1u);
    if (st != NULL) {
        if (ort_api->ReleaseStatus != NULL) {
            ort_api->ReleaseStatus(st);
        }
        return false;
    }
    st = ort_api->Node_GetOutputs(node, &out_vi, 1u);
    if (st != NULL) {
        if (ort_api->ReleaseStatus != NULL) {
            ort_api->ReleaseStatus(st);
        }
        return false;
    }

    return ep_value_info_is_native_int8_tensor(ort_api, in_vi) &&
           ep_value_info_is_native_int8_tensor(ort_api, out_vi);
}

/* OrtEp Callbacks ------------------------------------------------------------------------------ */

static const char *ORT_API_CALL ep_get_name(const OrtEp *this_ptr)
{
    (void)this_ptr;
    return LITENPU_ORT_EP_NAME;
}

static OrtStatus *ORT_API_CALL ep_get_capability(
    OrtEp                 *this_ptr,
    const OrtGraph        *graph,
    OrtEpGraphSupportInfo *graph_support_info)
{
    litenpu_ort_ep_instance_t *ep = (litenpu_ort_ep_instance_t *)this_ptr;
    const OrtApi *ort_api;
    const OrtEpApi *ep_api;
    size_t num_nodes = 0u;
    const OrtNode *stack_nodes[LITENPU_ORT_EP_STACK_NODES];
    const OrtNode **nodes = stack_nodes;
    const OrtNode **heap_nodes = NULL;
    char graph_dir_buf[LITENPU_ORT_EP_MAX_PATH_BUF];
    const char *eff_base_dir = NULL;
    bool use_kernel_reg = false;
    litenpu_epc_parsed_t *parsed = NULL;
    OrtStatus *st = NULL;
    size_t i;

    if (ep == NULL || ep->magic != LITENPU_ORT_EP_INST_MAGIC ||
        ep->ort_api == NULL || ep->ep_api == NULL) {
        return NULL;
    }
    ort_api = ep->ort_api;
    ep_api  = ep->ep_api;

    if (graph == NULL || graph_support_info == NULL) {
        return ep_make_status(ort_api, ORT_INVALID_ARGUMENT,
                              "LiteNPUExecutionProvider GetCapability: NULL graph or support info");
    }

    /* Cache graph base_dir + realpath(base_dir) once on `ep` for OrtKernelInfo::Create */
    graph_dir_buf[0] = '\0';
    if (ep->base_dir[0] != '\0') {
        eff_base_dir = ep->base_dir;
    } else if (ort_api->Graph_GetModelPath != NULL) {
        const ORTCHAR_T *model_path = NULL;
        st = ort_api->Graph_GetModelPath(graph, &model_path);
        if (st != NULL) {
            return st;
        }
        if (model_path != NULL && model_path[0] != '\0') {
            ep_extract_dirname((const char *)model_path, graph_dir_buf, sizeof(graph_dir_buf));
            if (graph_dir_buf[0] != '\0') {
                eff_base_dir = graph_dir_buf;
                if (ep->mu_init != 0) {
                    pthread_mutex_lock(&ep->mu);
                    (void)snprintf(ep->graph_base_dir, sizeof(ep->graph_base_dir),
                                   "%s", graph_dir_buf);
                    pthread_mutex_unlock(&ep->mu);
                }
            }
        }
    }
    if (eff_base_dir != NULL && eff_base_dir[0] != '\0') {
        char real_base_tmp[PATH_MAX];
        (void)ep_resolve_real_base_dir(ep, eff_base_dir, real_base_tmp, sizeof(real_base_tmp));
    }

    st = ort_api->Graph_GetNumNodes(graph, &num_nodes);
    if (st != NULL || num_nodes == 0u) {
        return st;
    }

    if (num_nodes > LITENPU_ORT_EP_STACK_NODES) {
        heap_nodes = (const OrtNode **)calloc(num_nodes, sizeof(*heap_nodes));
        if (heap_nodes == NULL) {
            return ep_make_status(ort_api, ORT_FAIL,
                                  "LiteNPUExecutionProvider GetCapability: OOM allocating node array");
        }
        nodes = heap_nodes;
    }

    st = ort_api->Graph_GetNodes(graph, nodes, num_nodes);
    if (st != NULL) {
        free(heap_nodes);
        return st;
    }

    use_kernel_reg = ep_has_kernel_reg_api(ort_api, ep_api);

    for (i = 0u; i < num_nodes; ++i) {
        const OrtNode *node = nodes[i];
        const char *domain = NULL;
        const char *op_type = NULL;
        bool has_source = false;
        uint8_t *source_bytes = NULL;
        size_t source_len = 0u;
        bool has_main_ctx = false;
        int64_t main_ctx = 0;
        bool route_fuse = true;

        if (node == NULL) {
            continue;
        }
        st = ort_api->Node_GetDomain(node, &domain);
        if (st != NULL) {
            goto cleanup;
        }
        st = ort_api->Node_GetOperatorType(node, &op_type);
        if (st != NULL) {
            goto cleanup;
        }

        /* Claim ONLY com.microsoft::EPContext nodes (never com.litenpu::LiteNPUSubgraph). */
        if (domain == NULL || op_type == NULL ||
            strcmp(domain, LP_EPC_ONNX_DOMAIN) != 0 ||
            strcmp(op_type, LP_EPC_ONNX_OP_TYPE) != 0) {
            continue;
        }

        st = ep_read_attr_string_bytes(
            ort_api, node, LP_EPC_ATTR_SOURCE, &has_source, &source_bytes, &source_len);
        if (st != NULL) {
            goto cleanup;
        }
        if (!has_source || source_bytes == NULL ||
            source_len != strlen(LP_EPC_SOURCE_CANONICAL) ||
            memcmp(source_bytes, LP_EPC_SOURCE_CANONICAL, source_len) != 0) {
            free(source_bytes);
            continue;
        }
        free(source_bytes);
        source_bytes = NULL;

        if (ep->context_enable != 0) {
            st = ep_make_status(
                ort_api, ORT_NOT_IMPLEMENTED,
                "LiteNPUExecutionProvider is offline-compiled only and does not support online EPContext generation");
            goto cleanup;
        }

        /* Matched LiteNPUExecutionProvider EPContext: enforce main_context == 1 (no silent CPU drop). */
        st = ep_read_attr_int64(
            ort_api, node, LP_EPC_ATTR_MAIN_CONTEXT, &has_main_ctx, &main_ctx);
        if (st != NULL) {
            goto cleanup;
        }
        if (!has_main_ctx || main_ctx != (int64_t)LP_EPC_MAIN_CONTEXT_MAIN) {
            const char *node_name = NULL;
            OrtStatus *name_st = ort_api->Node_GetName(node, &node_name);
            if (name_st != NULL) {
                ort_api->ReleaseStatus(name_st);
                node_name = NULL;
            }
            st = ep_make_status(
                ort_api, ORT_NOT_IMPLEMENTED,
                "LiteNPUExecutionProvider requires main_context=1 on EPContext node '%s' "
                "(got present=%d, value=%" PRId64 "); secondary contexts are unsupported",
                (node_name != NULL && node_name[0] != '\0') ? node_name : "<unnamed>",
                has_main_ctx ? 1 : 0,
                main_ctx);
            goto cleanup;
        }

        if (use_kernel_reg) {
            /*
             * Probe attributes & binary envelope ONLY to decide between
             * AddSingleNode (host-bridge / FP16 / FP32 / wrapper-fusion / TP2)
             * and AddNodesToFuse (pure native-INT8/UINT8 direct-BO eligible).
             *
             * If any probe fails (forbidden attr, bad embed_mode, missing
             * base_dir, bad sidecar, corrupt envelope, mismatched hw_arch, or
             * bad max_size), do NOT return an error from GetCapability leaving
             * the node unclaimed (ORT 1.32.0 aborts in TransformerMemcpyImpl
             * instead of propagating the status message). Instead, release the
             * probe status and claim the node via AddNodesToFuse (route_fuse =
             * true) so ep_compile_single_graph runs immediately and returns the
             * exact descriptive OrtStatus verbatim.
             */
            const OrtOpAttr *forbid_attr = NULL;
            bool has_embed_mode = false;
            int64_t embed_mode = 0;
            bool has_cache_ctx = false;
            uint8_t *cache_bytes = NULL;
            size_t cache_len = 0u;
            bool has_hw_arch = false;
            uint8_t *hw_arch_bytes = NULL;
            size_t hw_arch_len = 0u;
            bool has_max_size = false;
            int64_t max_size_attr = 0;
            uint8_t *env_buf = NULL;
            size_t env_len = 0u;
            bool env_buf_owned = false;
            OrtStatus *probe_st = NULL;
            int erc;

            do {
                probe_st = ep_find_node_attr(
                    ort_api, node, LP_EPC_FORBIDDEN_ATTR_EP_CACHE_CONTEXT_CONTENT, &forbid_attr);
                if (probe_st != NULL || forbid_attr != NULL) {
                    break;
                }

                probe_st = ep_read_attr_int64(
                    ort_api, node, LP_EPC_ATTR_EMBED_MODE, &has_embed_mode, &embed_mode);
                if (probe_st != NULL || !has_embed_mode ||
                    (embed_mode != (int64_t)LP_EPC_EMBED_MODE_EXTERNAL &&
                     embed_mode != (int64_t)LP_EPC_EMBED_MODE_EMBEDDED)) {
                    break;
                }

                probe_st = ep_read_attr_string_bytes(
                    ort_api, node, LP_EPC_ATTR_EP_CACHE_CONTEXT,
                    &has_cache_ctx, &cache_bytes, &cache_len);
                if (probe_st != NULL || !has_cache_ctx ||
                    cache_bytes == NULL || cache_len == 0u) {
                    break;
                }

                if (embed_mode == (int64_t)LP_EPC_EMBED_MODE_EMBEDDED) {
                    env_buf = cache_bytes;
                    env_len = cache_len;
                    env_buf_owned = false;
                } else {
                    probe_st = ep_read_sidecar_file_checked(
                        ep, ort_api, eff_base_dir,
                        (const char *)cache_bytes, cache_len, &env_buf, &env_len);
                    if (probe_st != NULL) {
                        break;
                    }
                    env_buf_owned = true;
                }

                if (parsed == NULL) {
                    parsed = (litenpu_epc_parsed_t *)calloc(1u, sizeof(*parsed));
                    if (parsed == NULL) {
                        break;
                    }
                } else {
                    memset(parsed, 0, sizeof(*parsed));
                }

                erc = litenpu_epc_parse_and_validate(env_buf, env_len, NULL, parsed);
                if (erc != LP_EPC_OK) {
                    break;
                }

                probe_st = ep_read_attr_string_bytes(
                    ort_api, node, LP_EPC_ATTR_HARDWARE_ARCHITECTURE,
                    &has_hw_arch, &hw_arch_bytes, &hw_arch_len);
                if (probe_st != NULL) {
                    break;
                }
                if (has_hw_arch && hw_arch_len > 0u &&
                    parsed->hw_fp.hw_arch_str != NULL && parsed->hw_fp.hw_arch_str_bytes > 0u) {
                    if (hw_arch_len != (size_t)parsed->hw_fp.hw_arch_str_bytes ||
                        memcmp(hw_arch_bytes, parsed->hw_fp.hw_arch_str, hw_arch_len) != 0) {
                        break;
                    }
                }

                probe_st = ep_read_attr_int64(
                    ort_api, node, LP_EPC_ATTR_MAX_SIZE, &has_max_size, &max_size_attr);
                if (probe_st != NULL) {
                    break;
                }
                if (has_max_size && (max_size_attr < 0 ||
                    (max_size_attr > 0 && (uint64_t)max_size_attr < parsed->header.total_bytes))) {
                    break;
                }

                route_fuse = ep_node_is_direct_bo_eligible(ort_api, node, parsed);
            } while (0);

            if (probe_st != NULL && ort_api->ReleaseStatus != NULL) {
                ort_api->ReleaseStatus(probe_st);
            }
            free(hw_arch_bytes);
            if (env_buf_owned) {
                free(env_buf);
            }
            free(cache_bytes);
        }

        if (route_fuse) {
            OrtNodeFusionOptions fusion_opts;
            memset(&fusion_opts, 0, sizeof(fusion_opts));
            fusion_opts.ort_version_supported = ORT_API_VERSION;
            fusion_opts.drop_constant_initializers = false;

            st = ep_api->EpGraphSupportInfo_AddNodesToFuse(
                graph_support_info, &node, 1u, &fusion_opts);
        } else {
            st = ep_api->EpGraphSupportInfo_AddSingleNode(graph_support_info, node);
        }
        if (st != NULL) {
            goto cleanup;
        }
    }

cleanup:
    free(parsed);
    free(heap_nodes);
    return st;
}

static OrtStatus *ep_compile_single_graph(
    litenpu_ort_ep_instance_t      *ep,
    const OrtGraph                 *graph,
    const OrtNode                  *fused_node,
    litenpu_ort_ep_compute_info_t **out_info)
{
    const OrtApi *ort_api = ep->ort_api;
    const OrtEpApi *ep_api = ep->ep_api;
    size_t num_nodes = 0u;
    const OrtNode *ep_node = NULL;
    const char *domain = NULL;
    const char *op_type = NULL;
    const OrtOpAttr *forbid_attr = NULL;
    bool has_source = false;
    uint8_t *source_bytes = NULL;
    size_t source_len = 0u;
    bool has_main_ctx = false;
    int64_t main_ctx = 0;
    bool has_embed_mode = false;
    int64_t embed_mode = 0;
    bool has_cache_ctx = false;
    uint8_t *cache_bytes = NULL;
    size_t cache_len = 0u;
    bool has_hw_arch = false;
    uint8_t *hw_arch_bytes = NULL;
    size_t hw_arch_len = 0u;
    bool has_max_size = false;
    int64_t max_size_attr = 0;
    char base_dir_buf[LITENPU_ORT_EP_MAX_PATH_BUF];
    const char *eff_base_dir = NULL;
    uint8_t *env_buf = NULL;
    size_t env_len = 0u;
    bool env_buf_owned = false;
    litenpu_epc_parsed_t *parsed = NULL;
    litenpu_ort_custom_op_t *kernel = NULL;
    litenpu_ort_ep_compute_info_t *cinfo = NULL;
    size_t k_in = 0u, k_out = 0u;
    size_t fused_in = 0u, fused_out = 0u;
    char err_buf[LITENPU_ORT_EP_ERR_CAP];
    OrtStatus *st = NULL;
    int erc;
    int rc;
    size_t j;
    uint16_t vi;

    *out_info = NULL;
    base_dir_buf[0] = '\0';

    if (graph == NULL) {
        return ep_make_status(ort_api, ORT_INVALID_ARGUMENT,
                              "LiteNPUExecutionProvider Compile: NULL OrtGraph");
    }

    if (ep->context_enable != 0) {
        return ep_make_status(
            ort_api, ORT_NOT_IMPLEMENTED,
            "LiteNPUExecutionProvider is offline-compiled only and does not support online EPContext generation");
    }

    st = ort_api->Graph_GetNumNodes(graph, &num_nodes);
    if (st != NULL) {
        return st;
    }
    if (num_nodes != 1u) {
        return ep_make_status(
            ort_api, ORT_INVALID_GRAPH,
            "LiteNPUExecutionProvider Compile expects 1 EPContext node per fused subgraph (got %zu)",
            num_nodes);
    }
    st = ort_api->Graph_GetNodes(graph, &ep_node, 1u);
    if (st != NULL) {
        return st;
    }
    if (ep_node == NULL) {
        return ep_make_status(ort_api, ORT_INVALID_GRAPH,
                              "LiteNPUExecutionProvider Compile: graph node[0] is NULL");
    }

    st = ort_api->Node_GetDomain(ep_node, &domain);
    if (st == NULL) {
        st = ort_api->Node_GetOperatorType(ep_node, &op_type);
    }
    if (st != NULL) {
        return st;
    }
    if (domain == NULL || op_type == NULL ||
        strcmp(domain, LP_EPC_ONNX_DOMAIN) != 0 ||
        strcmp(op_type, LP_EPC_ONNX_OP_TYPE) != 0) {
        return ep_make_status(
            ort_api, ORT_INVALID_GRAPH,
            "LiteNPUExecutionProvider Compile only supports precompiled com.microsoft::EPContext "
            "(got %s::%s)",
            (domain != NULL) ? domain : "", (op_type != NULL) ? op_type : "");
    }

    /* Reject forbidden non-standard attribute */
    st = ep_find_node_attr(ort_api, ep_node, LP_EPC_FORBIDDEN_ATTR_EP_CACHE_CONTEXT_CONTENT, &forbid_attr);
    if (st != NULL) {
        goto fail;
    }
    if (forbid_attr != NULL) {
        st = ep_make_status(
            ort_api, ORT_INVALID_GRAPH,
            "LiteNPUExecutionProvider Compile: forbidden attribute '%s' is not allowed",
            LP_EPC_FORBIDDEN_ATTR_EP_CACHE_CONTEXT_CONTENT);
        goto fail;
    }

    /* Validate source == "LiteNPUExecutionProvider" */
    st = ep_read_attr_string_bytes(
        ort_api, ep_node, LP_EPC_ATTR_SOURCE, &has_source, &source_bytes, &source_len);
    if (st != NULL) {
        goto fail;
    }
    if (!has_source || source_bytes == NULL ||
        source_len != strlen(LP_EPC_SOURCE_CANONICAL) ||
        memcmp(source_bytes, LP_EPC_SOURCE_CANONICAL, source_len) != 0) {
        st = ep_make_status(
            ort_api, ORT_INVALID_GRAPH,
            "LiteNPUExecutionProvider Compile: EPContext 'source' must equal '%s'",
            LP_EPC_SOURCE_CANONICAL);
        goto fail;
    }

    /* Validate main_context == 1 */
    st = ep_read_attr_int64(ort_api, ep_node, LP_EPC_ATTR_MAIN_CONTEXT, &has_main_ctx, &main_ctx);
    if (st != NULL) {
        goto fail;
    }
    if (!has_main_ctx || main_ctx != (int64_t)LP_EPC_MAIN_CONTEXT_MAIN) {
        st = ep_make_status(
            ort_api, ORT_NOT_IMPLEMENTED,
            "LiteNPUExecutionProvider Compile requires main_context=1 on EPContext nodes (got %" PRId64 ")",
            main_ctx);
        goto fail;
    }

    /* Validate embed_mode in {0, 1} */
    st = ep_read_attr_int64(ort_api, ep_node, LP_EPC_ATTR_EMBED_MODE, &has_embed_mode, &embed_mode);
    if (st != NULL) {
        goto fail;
    }
    if (!has_embed_mode ||
        (embed_mode != (int64_t)LP_EPC_EMBED_MODE_EXTERNAL &&
         embed_mode != (int64_t)LP_EPC_EMBED_MODE_EMBEDDED)) {
        st = ep_make_status(
            ort_api, ORT_INVALID_GRAPH,
            "LiteNPUExecutionProvider Compile: EPContext 'embed_mode' must be 0 or 1 (present=%d, value=%" PRId64 ")",
            has_embed_mode ? 1 : 0, embed_mode);
        goto fail;
    }

    /* Read raw ep_cache_context bytes (binary-safe: embedded 0x00 and non-UTF-8 preserved) */
    st = ep_read_attr_string_bytes(
        ort_api, ep_node, LP_EPC_ATTR_EP_CACHE_CONTEXT, &has_cache_ctx, &cache_bytes, &cache_len);
    if (st != NULL) {
        goto fail;
    }
    if (!has_cache_ctx || cache_bytes == NULL || cache_len == 0u) {
        st = ep_make_status(
            ort_api, ORT_INVALID_GRAPH,
            "LiteNPUExecutionProvider Compile: missing or empty EPContext 'ep_cache_context' attribute");
        goto fail;
    }

    /* Resolve base_dir: explicit provider option > dirname(Graph_GetModelPath) */
    if (ep->base_dir[0] != '\0') {
        eff_base_dir = ep->base_dir;
    } else if (ort_api->Graph_GetModelPath != NULL) {
        const ORTCHAR_T *model_path = NULL;
        st = ort_api->Graph_GetModelPath(graph, &model_path);
        if (st != NULL) {
            goto fail;
        }
        if (model_path != NULL && model_path[0] != '\0') {
            ep_extract_dirname((const char *)model_path, base_dir_buf, sizeof(base_dir_buf));
            if (base_dir_buf[0] != '\0') {
                eff_base_dir = base_dir_buf;
            }
        }
    }

    if (embed_mode == (int64_t)LP_EPC_EMBED_MODE_EMBEDDED) {
        env_buf = cache_bytes;
        env_len = cache_len;
        env_buf_owned = false;
    } else {
        st = ep_read_sidecar_file_checked(
            ep, ort_api, eff_base_dir, (const char *)cache_bytes, cache_len, &env_buf, &env_len);
        if (st != NULL) {
            goto fail;
        }
        env_buf_owned = true;
    }

    parsed = (litenpu_epc_parsed_t *)calloc(1u, sizeof(*parsed));
    if (parsed == NULL) {
        st = ep_make_status(ort_api, ORT_FAIL,
                            "LiteNPUExecutionProvider Compile: OOM allocating EPContext parser state");
        goto fail;
    }

    erc = litenpu_epc_parse_and_validate(env_buf, env_len, NULL, parsed);
    if (erc != LP_EPC_OK) {
        st = ep_make_status(
            ort_api, ORT_INVALID_GRAPH,
            "LiteNPUExecutionProvider Compile: invalid EPContext binary envelope (%s, code=%d)",
            litenpu_epc_status_str(erc), erc);
        goto fail;
    }

    /* Verify optional standard attributes against envelope metadata when explicitly populated */
    st = ep_read_attr_string_bytes(
        ort_api, ep_node, LP_EPC_ATTR_HARDWARE_ARCHITECTURE, &has_hw_arch, &hw_arch_bytes, &hw_arch_len);
    if (st != NULL) {
        goto fail;
    }
    if (has_hw_arch && hw_arch_len > 0u &&
        parsed->hw_fp.hw_arch_str != NULL && parsed->hw_fp.hw_arch_str_bytes > 0u) {
        if (hw_arch_len != (size_t)parsed->hw_fp.hw_arch_str_bytes ||
            memcmp(hw_arch_bytes, parsed->hw_fp.hw_arch_str, hw_arch_len) != 0) {
            st = ep_make_status(
                ort_api, ORT_INVALID_GRAPH,
                "LiteNPUExecutionProvider Compile: node 'hardware_architecture' disagrees with TLV_HW_FINGERPRINT");
            goto fail;
        }
    }

    st = ep_read_attr_int64(ort_api, ep_node, LP_EPC_ATTR_MAX_SIZE, &has_max_size, &max_size_attr);
    if (st != NULL) {
        goto fail;
    }
    if (has_max_size && (max_size_attr < 0 ||
        (max_size_attr > 0 && (uint64_t)max_size_attr < parsed->header.total_bytes))) {
        st = ep_make_status(
            ort_api, ORT_INVALID_GRAPH,
            "LiteNPUExecutionProvider Compile: node 'max_size' (%" PRId64 ") < payload total_bytes (%" PRIu64 ")",
            max_size_attr, parsed->header.total_bytes);
        goto fail;
    }

    err_buf[0] = '\0';
    rc = litenpu_ort_core_create_from_epc(
        parsed,
        eff_base_dir,
        ep->device_uri,
        ep->engine_mask,
        ep->has_engine_mask,
        ep->fallback_policy,
        &kernel,
        err_buf,
        sizeof(err_buf));
    if (rc != LITENPU_OK || kernel == NULL) {
        st = ep_make_status(
            ort_api, ORT_EP_FAIL,
            "LiteNPUExecutionProvider Compile: failed to instantiate kernel from EPContext (rc=%d): %s",
            rc, (err_buf[0] != '\0') ? err_buf : litenpu_strerror(rc));
        goto fail;
    }

    rc = litenpu_ort_core_get_io_counts(kernel, &k_in, &k_out);
    if (rc != LITENPU_OK) {
        st = ep_make_status(
            ort_api, ORT_EP_FAIL,
            "LiteNPUExecutionProvider Compile: failed to read kernel IO counts (rc=%d)",
            rc);
        goto fail;
    }

    if (fused_node != NULL) {
        st = ort_api->Node_GetNumInputs(fused_node, &fused_in);
        if (st == NULL) {
            st = ort_api->Node_GetNumOutputs(fused_node, &fused_out);
        }
        if (st != NULL) {
            goto fail;
        }
        if (fused_in != k_in || fused_out != k_out) {
            st = ep_make_status(
                ort_api, ORT_INVALID_GRAPH,
                "LiteNPUExecutionProvider Compile: fused node IO count (%zu in, %zu out) "
                "mismatches compiled package (%zu in, %zu out)",
                fused_in, fused_out, k_in, k_out);
            goto fail;
        }
    }

    cinfo = (litenpu_ort_ep_compute_info_t *)calloc(1u, sizeof(*cinfo));
    if (cinfo == NULL) {
        st = ep_make_status(ort_api, ORT_FAIL,
                            "LiteNPUExecutionProvider Compile: OOM allocating OrtNodeComputeInfo");
        goto fail;
    }

    cinfo->base.ort_version_supported = ORT_API_VERSION;
    cinfo->base.CreateState           = ep_node_create_state;
    cinfo->base.Compute               = ep_node_compute;
    cinfo->base.ReleaseState          = ep_node_release_state;

    cinfo->magic              = LITENPU_ORT_EP_COMP_MAGIC;
    cinfo->ort_api            = ort_api;
    cinfo->ep_api             = ep_api;
    cinfo->vendor_id          = (uint32_t)LITENPU_ORT_EP_VENDOR_ID;
    cinfo->kernel             = kernel;
    cinfo->num_inputs         = k_in;
    cinfo->num_outputs        = k_out;
    cinfo->num_shards         = parsed->variant_table.num_shards;
    cinfo->has_wrapper_fusion = parsed->has_wrapper_fusion;
    cinfo->has_state_inout    = false;

    if (k_in > 0u) {
        cinfo->in_infos = (litenpu_io_info_t *)calloc(k_in, sizeof(*cinfo->in_infos));
        if (cinfo->in_infos == NULL) {
            st = ep_make_status(ort_api, ORT_FAIL,
                                "LiteNPUExecutionProvider Compile: OOM allocating input IO metadata");
            goto fail;
        }
        for (j = 0u; j < k_in; ++j) {
            rc = litenpu_ort_core_get_io_info(kernel, false, j, &cinfo->in_infos[j]);
            if (rc != LITENPU_OK) {
                st = ep_make_status(ort_api, ORT_EP_FAIL,
                                    "LiteNPUExecutionProvider Compile: failed reading input[%zu] info (rc=%d)",
                                    j, rc);
                goto fail;
            }
            if (cinfo->in_infos[j].direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
                cinfo->has_state_inout = true;
            }
        }
    }
    if (k_out > 0u) {
        cinfo->out_infos = (litenpu_io_info_t *)calloc(k_out, sizeof(*cinfo->out_infos));
        if (cinfo->out_infos == NULL) {
            st = ep_make_status(ort_api, ORT_FAIL,
                                "LiteNPUExecutionProvider Compile: OOM allocating output IO metadata");
            goto fail;
        }
        for (j = 0u; j < k_out; ++j) {
            rc = litenpu_ort_core_get_io_info(kernel, true, j, &cinfo->out_infos[j]);
            if (rc != LITENPU_OK) {
                st = ep_make_status(ort_api, ORT_EP_FAIL,
                                    "LiteNPUExecutionProvider Compile: failed reading output[%zu] info (rc=%d)",
                                    j, rc);
                goto fail;
            }
            if (cinfo->out_infos[j].direction == (uint8_t)LITENPU_IO_DIR_STATE_INOUT) {
                cinfo->has_state_inout = true;
            }
        }
    }

    /* Record single-shard prefill/tier M values for direct-BO exact-tier dispatch checks */
    if (parsed->variant_table.num_shards <= 1u) {
        for (vi = 0u; vi < parsed->variant_table.variant_count; ++vi) {
            const litenpu_epc_variant_t *v = &parsed->variants[vi];
            if ((v->role == LP_EPC_VARIANT_ROLE_PREFILL ||
                 v->role == LP_EPC_VARIANT_ROLE_PREFILL_TIER) &&
                v->m_val >= 2u &&
                cinfo->num_tier_m_vals < LP_EPC_MAX_M_TIERS) {
                cinfo->tier_m_vals[cinfo->num_tier_m_vals++] = v->m_val;
            }
        }
    }

    /* Kernel now owned by cinfo */
    kernel = NULL;
    *out_info = cinfo;
    cinfo = NULL;

fail:
    if (cinfo != NULL) {
        ep_destroy_compute_info(cinfo);
    }
    if (kernel != NULL) {
        litenpu_ort_core_destroy(kernel);
    }
    free(parsed);
    if (env_buf_owned) {
        free(env_buf);
    }
    free(hw_arch_bytes);
    free(cache_bytes);
    free(source_bytes);
    return st;
}

static OrtStatus *ORT_API_CALL ep_compile(
    OrtEp               *this_ptr,
    const OrtGraph     **graphs,
    const OrtNode      **fused_nodes,
    size_t               count,
    OrtNodeComputeInfo **node_compute_infos,
    OrtNode            **ep_context_nodes)
{
    litenpu_ort_ep_instance_t *ep = (litenpu_ort_ep_instance_t *)this_ptr;
    size_t i;

    if (ep == NULL || ep->magic != LITENPU_ORT_EP_INST_MAGIC || ep->ort_api == NULL) {
        return NULL;
    }
    if (count == 0u) {
        return NULL;
    }
    if (graphs == NULL || node_compute_infos == NULL) {
        return ep_make_status(ep->ort_api, ORT_INVALID_ARGUMENT,
                              "LiteNPUExecutionProvider Compile: NULL graphs or node_compute_infos");
    }

    if (ep->context_enable != 0 && ep_context_nodes != NULL) {
        return ep_make_status(
            ep->ort_api, ORT_NOT_IMPLEMENTED,
            "LiteNPUExecutionProvider is offline-compiled only and does not support online EPContext generation");
    }

    for (i = 0u; i < count; ++i) {
        node_compute_infos[i] = NULL;
        if (ep_context_nodes != NULL) {
            ep_context_nodes[i] = NULL;
        }
    }

    for (i = 0u; i < count; ++i) {
        litenpu_ort_ep_compute_info_t *cinfo = NULL;
        const OrtNode *fused_node = (fused_nodes != NULL) ? fused_nodes[i] : NULL;
        OrtStatus *st = ep_compile_single_graph(ep, graphs[i], fused_node, &cinfo);
        if (st != NULL) {
            size_t k;
            for (k = 0u; k < i; ++k) {
                ep_destroy_compute_info((litenpu_ort_ep_compute_info_t *)node_compute_infos[k]);
                node_compute_infos[k] = NULL;
            }
            return st;
        }
        node_compute_infos[i] = &cinfo->base;
    }

    return NULL;
}

static void ORT_API_CALL ep_release_node_compute_infos(
    OrtEp               *this_ptr,
    OrtNodeComputeInfo **node_compute_infos,
    size_t               num_node_compute_infos)
{
    size_t i;

    (void)this_ptr;
    if (node_compute_infos == NULL) {
        return;
    }
    for (i = 0u; i < num_node_compute_infos; ++i) {
        if (node_compute_infos[i] != NULL) {
            ep_destroy_compute_info((litenpu_ort_ep_compute_info_t *)node_compute_infos[i]);
            node_compute_infos[i] = NULL;
        }
    }
}

static OrtStatus *ORT_API_CALL ep_create_allocator(
    OrtEp               *this_ptr,
    const OrtMemoryInfo *memory_info,
    OrtAllocator       **allocator)
{
    litenpu_ort_ep_instance_t *ep = (litenpu_ort_ep_instance_t *)this_ptr;

    if (allocator != NULL) {
        *allocator = NULL;
    }
    if (ep == NULL || ep->magic != LITENPU_ORT_EP_INST_MAGIC || ep->ort_api == NULL) {
        return NULL;
    }
    if (allocator == NULL) {
        return ep_make_status(ep->ort_api, ORT_INVALID_ARGUMENT,
                              "OrtEp::CreateAllocator: allocator out pointer is NULL");
    }

    if (memory_info != NULL &&
        litenpu_ort_ep_mem_info_is_litenpu_device(
            ep->ort_api, memory_info, (uint32_t)LITENPU_ORT_EP_VENDOR_ID) == 0) {
        *allocator = NULL;
        return NULL;
    }

    return litenpu_ort_ep_allocator_create(
        ep->ort_api,
        ep->ep_api,
        (memory_info != NULL) ? memory_info : ep->mem_info,
        ep->device_uri,
        (ep->has_engine_mask != 0) ? ep->engine_mask : 0u,
        allocator);
}

static OrtStatus *ORT_API_CALL ep_is_concurrent_run_supported(
    OrtEp *this_ptr,
    bool  *is_supported)
{
    (void)this_ptr;
    if (is_supported != NULL) {
        *is_supported = true;
    }
    return NULL;
}

static OrtStatus *ORT_API_CALL ep_sync(OrtEp *this_ptr)
{
    (void)this_ptr;
    return NULL;
}

static OrtStatus *ORT_API_CALL ep_get_default_memory_device(
    const OrtEp            *this_ptr,
    const OrtMemoryDevice **device)
{
    const litenpu_ort_ep_instance_t *ep = (const litenpu_ort_ep_instance_t *)this_ptr;

    if (device != NULL) {
        *device = NULL;
    }
    if (ep == NULL || ep->magic != LITENPU_ORT_EP_INST_MAGIC ||
        ep->ep_api == NULL || ep->mem_info == NULL || device == NULL) {
        return NULL;
    }
    *device = ep->ep_api->MemoryInfo_GetMemoryDevice(ep->mem_info);
    return NULL;
}

/* OrtEpFactory Callbacks ----------------------------------------------------------------------- */

static const char *ORT_API_CALL ep_factory_get_name(const OrtEpFactory *this_ptr)
{
    (void)this_ptr;
    return LITENPU_ORT_EP_NAME;
}

static const char *ORT_API_CALL ep_factory_get_vendor(const OrtEpFactory *this_ptr)
{
    (void)this_ptr;
    return LITENPU_ORT_EP_VENDOR;
}

static uint32_t ORT_API_CALL ep_factory_get_vendor_id(const OrtEpFactory *this_ptr)
{
    (void)this_ptr;
    return (uint32_t)LITENPU_ORT_EP_VENDOR_ID;
}

static const char *ORT_API_CALL ep_factory_get_version(const OrtEpFactory *this_ptr)
{
    (void)this_ptr;
    return LITENPU_ORT_EP_VERSION;
}

static OrtStatus *ep_factory_ensure_hw_and_mem_info(litenpu_ort_ep_factory_t *factory)
{
    OrtStatus *st = NULL;

    pthread_mutex_lock(&factory->mu);

    if (factory->hw_device == NULL) {
        st = factory->ep_api->CreateHardwareDevice(
            OrtHardwareDeviceType_NPU,
            (uint32_t)LITENPU_ORT_EP_VENDOR_ID,
            0u,
            LITENPU_ORT_EP_VENDOR,
            NULL,
            &factory->hw_device);
        if (st != NULL) {
            pthread_mutex_unlock(&factory->mu);
            return st;
        }
    }

    if (factory->default_mem_info == NULL) {
        st = factory->ort_api->CreateMemoryInfo_V2(
            LITENPU_ORT_EP_MEM_NAME,
            OrtMemoryInfoDeviceType_NPU,
            (uint32_t)LITENPU_ORT_EP_VENDOR_ID,
            0,
            OrtDeviceMemoryType_DEFAULT,
            LITENPU_ORT_EP_ALLOC_ALIGN,
            OrtDeviceAllocator,
            &factory->default_mem_info);
        if (st != NULL) {
            pthread_mutex_unlock(&factory->mu);
            return st;
        }
    }

    pthread_mutex_unlock(&factory->mu);
    return NULL;
}

static OrtStatus *ORT_API_CALL ep_factory_get_supported_devices(
    OrtEpFactory                   *this_ptr,
    const OrtHardwareDevice *const *devices,
    size_t                          num_devices,
    OrtEpDevice                   **ep_devices,
    size_t                          max_ep_devices,
    size_t                         *num_ep_devices)
{
    litenpu_ort_ep_factory_t *factory = (litenpu_ort_ep_factory_t *)this_ptr;
    OrtEpDevice *ep_dev = NULL;
    OrtStatus *st = NULL;

    (void)devices;
    (void)num_devices;

    if (num_ep_devices != NULL) {
        *num_ep_devices = 0u;
    }
    if (factory == NULL || factory->magic != LITENPU_ORT_EP_FACTORY_MAGIC ||
        factory->ort_api == NULL || factory->ep_api == NULL) {
        return NULL;
    }
    if (ep_devices == NULL || num_ep_devices == NULL) {
        return ep_make_status(factory->ort_api, ORT_INVALID_ARGUMENT,
                              "GetSupportedDevices: ep_devices or num_ep_devices is NULL");
    }
    if (max_ep_devices < 1u) {
        return ep_make_status(factory->ort_api, ORT_INVALID_ARGUMENT,
                              "GetSupportedDevices: max_ep_devices must be >= 1");
    }

    /* Optional env config defaults (ep_factory.litenpuexecutionprovider.*) */
    if (factory->ep_api->GetEnvConfigEntries != NULL) {
        OrtKeyValuePairs *env_cfg = NULL;
        OrtStatus *env_st = factory->ep_api->GetEnvConfigEntries(&env_cfg);
        if (env_st == NULL && env_cfg != NULL) {
            const char *env_uri = ep_kvp_lookup_option(
                factory->ort_api, env_cfg, factory->registered_name, "device_uri");
            const char *env_mask = ep_kvp_lookup_option(
                factory->ort_api, env_cfg, factory->registered_name, "engine_mask");
            pthread_mutex_lock(&factory->mu);
            if (env_uri != NULL && env_uri[0] != '\0' && factory->env_device_uri[0] == '\0') {
                (void)snprintf(factory->env_device_uri,
                               sizeof(factory->env_device_uri), "%s", env_uri);
            }
            if (env_mask != NULL && env_mask[0] != '\0' && factory->has_env_engine_mask == 0) {
                uint32_t parsed_mask = 0u;
                if (ep_parse_u32_strict(env_mask, &parsed_mask)) {
                    factory->env_engine_mask = parsed_mask;
                    factory->has_env_engine_mask = 1;
                }
            }
            pthread_mutex_unlock(&factory->mu);
            factory->ort_api->ReleaseKeyValuePairs(env_cfg);
        } else if (env_st != NULL) {
            factory->ort_api->ReleaseStatus(env_st);
        }
    }

    st = ep_factory_ensure_hw_and_mem_info(factory);
    if (st != NULL) {
        return st;
    }

    st = factory->ep_api->CreateEpDevice(
        &factory->base,
        factory->hw_device,
        NULL,
        NULL,
        &ep_dev);
    if (st != NULL) {
        return st;
    }

    st = factory->ep_api->EpDevice_AddAllocatorInfo(ep_dev, factory->default_mem_info);
    if (st != NULL) {
        factory->ep_api->ReleaseEpDevice(ep_dev);
        return st;
    }

    ep_devices[0] = ep_dev;
    *num_ep_devices = 1u;
    return NULL;
}

static OrtStatus *ORT_API_CALL ep_factory_create_ep(
    OrtEpFactory                   *this_ptr,
    const OrtHardwareDevice *const *devices,
    const OrtKeyValuePairs *const  *ep_metadata_pairs,
    size_t                          num_devices,
    const OrtSessionOptions        *session_options,
    const OrtLogger                *logger,
    OrtEp                         **ep_out)
{
    litenpu_ort_ep_factory_t *factory = (litenpu_ort_ep_factory_t *)this_ptr;
    litenpu_ort_ep_instance_t *ep = NULL;
    char opt_buf[LITENPU_ORT_EP_MAX_PATH_BUF];
    bool found = false;
    OrtStatus *st = NULL;

    (void)devices;
    (void)ep_metadata_pairs;
    (void)num_devices;

    if (ep_out != NULL) {
        *ep_out = NULL;
    }
    if (factory == NULL || factory->magic != LITENPU_ORT_EP_FACTORY_MAGIC ||
        factory->ort_api == NULL || factory->ep_api == NULL) {
        return NULL;
    }
    if (ep_out == NULL) {
        return ep_make_status(factory->ort_api, ORT_INVALID_ARGUMENT,
                              "CreateEp: ep output pointer is NULL");
    }

    ep = (litenpu_ort_ep_instance_t *)calloc(1u, sizeof(*ep));
    if (ep == NULL) {
        return ep_make_status(factory->ort_api, ORT_FAIL,
                              "CreateEp: out of memory allocating LiteNPUExecutionProvider");
    }

    if (pthread_mutex_init(&ep->mu, NULL) != 0) {
        free(ep);
        return ep_make_status(factory->ort_api, ORT_FAIL,
                              "CreateEp: pthread_mutex_init failed");
    }
    ep->mu_init         = 1;
    ep->magic           = LITENPU_ORT_EP_INST_MAGIC;
    ep->factory         = factory;
    ep->ort_api         = factory->ort_api;
    ep->ep_api          = factory->ep_api;
    ep->logger          = logger;
    ep->fallback_policy = (int)LITENPU_FALLBACK_DISABLED;

    /* 1. device_uri: provider option > factory env config > LITENPU_DEVICE_URI > "npu://0" */
    st = ep_read_provider_option(
        factory->ort_api, session_options, factory->registered_name,
        "device_uri", opt_buf, sizeof(opt_buf), &found);
    if (st != NULL) {
        goto fail;
    }
    if (found && opt_buf[0] != '\0') {
        size_t ulen = strlen(opt_buf);
        if (ulen >= sizeof(ep->device_uri)) {
            st = ep_make_status(factory->ort_api, ORT_INVALID_ARGUMENT,
                                "CreateEp: device_uri exceeds maximum length (%zu)",
                                sizeof(ep->device_uri) - 1u);
            goto fail;
        }
        memcpy(ep->device_uri, opt_buf, ulen + 1u);
    } else {
        const char *env_uri = getenv("LITENPU_DEVICE_URI");
        pthread_mutex_lock(&factory->mu);
        if (factory->env_device_uri[0] != '\0') {
            (void)snprintf(ep->device_uri, sizeof(ep->device_uri), "%s",
                           factory->env_device_uri);
        }
        pthread_mutex_unlock(&factory->mu);

        if (ep->device_uri[0] == '\0') {
            if (env_uri != NULL && env_uri[0] != '\0') {
                size_t elen = strlen(env_uri);
                if (elen >= sizeof(ep->device_uri)) {
                    st = ep_make_status(factory->ort_api, ORT_INVALID_ARGUMENT,
                                        "CreateEp: LITENPU_DEVICE_URI exceeds maximum length");
                    goto fail;
                }
                memcpy(ep->device_uri, env_uri, elen + 1u);
            } else {
                /* Never silently default to mock:// */
                (void)snprintf(ep->device_uri, sizeof(ep->device_uri), "%s",
                               LITENPU_ORT_EP_DEFAULT_URI);
            }
        }
    }

    /* 2. engine_mask (optional) */
    st = ep_read_provider_option(
        factory->ort_api, session_options, factory->registered_name,
        "engine_mask", opt_buf, sizeof(opt_buf), &found);
    if (st != NULL) {
        goto fail;
    }
    if (found && opt_buf[0] != '\0') {
        uint32_t parsed_mask = 0u;
        if (!ep_parse_u32_strict(opt_buf, &parsed_mask)) {
            st = ep_make_status(factory->ort_api, ORT_INVALID_ARGUMENT,
                                "CreateEp: invalid engine_mask value '%.64s'", opt_buf);
            goto fail;
        }
        ep->engine_mask = parsed_mask;
        ep->has_engine_mask = 1;
    } else {
        pthread_mutex_lock(&factory->mu);
        if (factory->has_env_engine_mask != 0) {
            ep->engine_mask = factory->env_engine_mask;
            ep->has_engine_mask = 1;
        }
        pthread_mutex_unlock(&factory->mu);
    }

    /* 3. fallback_policy (default LITENPU_FALLBACK_DISABLED) */
    st = ep_read_provider_option(
        factory->ort_api, session_options, factory->registered_name,
        "fallback_policy", opt_buf, sizeof(opt_buf), &found);
    if (st != NULL) {
        goto fail;
    }
    if (found && opt_buf[0] != '\0') {
        int parsed_pol = (int)LITENPU_FALLBACK_DISABLED;
        if (!ep_parse_fallback_policy(opt_buf, &parsed_pol)) {
            st = ep_make_status(
                factory->ort_api, ORT_INVALID_ARGUMENT,
                "CreateEp: invalid fallback_policy '%.64s' (expected disabled|auto_cpu|force_cpu|inherit)",
                opt_buf);
            goto fail;
        }
        ep->fallback_policy = parsed_pol;
    }

    /* 4. base_dir (optional override for embed_mode=0 sidecar resolution) */
    st = ep_read_provider_option(
        factory->ort_api, session_options, factory->registered_name,
        "base_dir", opt_buf, sizeof(opt_buf), &found);
    if (st != NULL) {
        goto fail;
    }
    if (found && opt_buf[0] != '\0') {
        (void)snprintf(ep->base_dir, sizeof(ep->base_dir), "%s", opt_buf);
    }

    /* 5. Check ep.context_enable to explicitly reject online EPContext generation */
    st = ep_read_session_config_exact(
        factory->ort_api, session_options, "ep.context_enable", opt_buf, sizeof(opt_buf), &found);
    if (st != NULL) {
        goto fail;
    }
    if (found && strcmp(opt_buf, "1") == 0) {
        ep->context_enable = 1;
    }

    /* Create EP-owned canonical OrtMemoryInfo for GetDefaultMemoryDevice */
    st = factory->ort_api->CreateMemoryInfo_V2(
        LITENPU_ORT_EP_MEM_NAME,
        OrtMemoryInfoDeviceType_NPU,
        (uint32_t)LITENPU_ORT_EP_VENDOR_ID,
        0,
        OrtDeviceMemoryType_DEFAULT,
        LITENPU_ORT_EP_ALLOC_ALIGN,
        OrtDeviceAllocator,
        &ep->mem_info);
    if (st != NULL) {
        goto fail;
    }

    /* Record latest session defaults on factory ONLY for deferred shared allocator lookup */
    pthread_mutex_lock(&factory->mu);
    (void)snprintf(factory->last_session_device_uri, sizeof(factory->last_session_device_uri),
                   "%s", ep->device_uri);
    factory->last_session_engine_mask = ep->engine_mask;
    factory->has_last_session_engine_mask = ep->has_engine_mask;
    pthread_mutex_unlock(&factory->mu);

    /* Populate OrtEp vtable (struct was calloc zero-initialized for optional NULL slots) */
    ep->base.ort_version_supported    = ORT_API_VERSION;
    ep->base.GetName                  = ep_get_name;
    ep->base.GetCapability            = ep_get_capability;
    ep->base.Compile                  = ep_compile;
    ep->base.ReleaseNodeComputeInfos  = ep_release_node_compute_infos;
    ep->base.CreateAllocator          = ep_create_allocator;
    ep->base.GetKernelRegistry        = ep_get_kernel_registry;
    ep->base.IsConcurrentRunSupported = ep_is_concurrent_run_supported;
    ep->base.Sync                     = ep_sync;
    ep->base.GetDefaultMemoryDevice   = ep_get_default_memory_device;

    *ep_out = &ep->base;
    return NULL;

fail:
    if (ep != NULL) {
        if (ep->kernel_registry != NULL && ep->ep_api != NULL &&
            ep->ep_api->ReleaseKernelRegistry != NULL) {
            ep->ep_api->ReleaseKernelRegistry(ep->kernel_registry);
            ep->kernel_registry = NULL;
        }
        if (ep->mem_info != NULL) {
            factory->ort_api->ReleaseMemoryInfo(ep->mem_info);
        }
        if (ep->mu_init != 0) {
            pthread_mutex_destroy(&ep->mu);
            ep->mu_init = 0;
        }
        ep->magic = 0u;
        free(ep);
    }
    return st;
}

static void ORT_API_CALL ep_factory_release_ep(OrtEpFactory *this_ptr, struct OrtEp *ep_base)
{
    litenpu_ort_ep_instance_t *ep = (litenpu_ort_ep_instance_t *)ep_base;

    (void)this_ptr;
    if (ep == NULL || ep->magic != LITENPU_ORT_EP_INST_MAGIC) {
        return;
    }
    ep->magic = 0u;
    if (ep->kernel_registry != NULL && ep->ep_api != NULL &&
        ep->ep_api->ReleaseKernelRegistry != NULL) {
        ep->ep_api->ReleaseKernelRegistry(ep->kernel_registry);
        ep->kernel_registry = NULL;
    }
    if (ep->mem_info != NULL && ep->ort_api != NULL && ep->ort_api->ReleaseMemoryInfo != NULL) {
        ep->ort_api->ReleaseMemoryInfo(ep->mem_info);
        ep->mem_info = NULL;
    }
    if (ep->mu_init != 0) {
        pthread_mutex_destroy(&ep->mu);
        ep->mu_init = 0;
    }
    free(ep);
}

static void ep_factory_resolve_deferred_device(
    void     *ctx,
    char     *uri_out,
    size_t    uri_cap,
    uint32_t *engine_mask_out)
{
    litenpu_ort_ep_factory_t *factory = (litenpu_ort_ep_factory_t *)ctx;
    const char *env_uri;

    if (uri_out != NULL && uri_cap > 0u) {
        uri_out[0] = '\0';
    }
    if (engine_mask_out != NULL) {
        *engine_mask_out = 0u;
    }
    if (factory == NULL || factory->magic != LITENPU_ORT_EP_FACTORY_MAGIC) {
        if (uri_out != NULL && uri_cap > 0u) {
            (void)snprintf(uri_out, uri_cap, "%s", LITENPU_ORT_EP_DEFAULT_URI);
        }
        return;
    }

    pthread_mutex_lock(&factory->mu);
    if (uri_out != NULL && uri_cap > 0u) {
        if (factory->last_session_device_uri[0] != '\0') {
            (void)snprintf(uri_out, uri_cap, "%s", factory->last_session_device_uri);
        } else if (factory->env_device_uri[0] != '\0') {
            (void)snprintf(uri_out, uri_cap, "%s", factory->env_device_uri);
        }
    }
    if (engine_mask_out != NULL) {
        if (factory->has_last_session_engine_mask != 0) {
            *engine_mask_out = factory->last_session_engine_mask;
        } else if (factory->has_env_engine_mask != 0) {
            *engine_mask_out = factory->env_engine_mask;
        }
    }
    pthread_mutex_unlock(&factory->mu);

    if (uri_out != NULL && uri_cap > 0u && uri_out[0] == '\0') {
        env_uri = getenv("LITENPU_DEVICE_URI");
        if (env_uri != NULL && env_uri[0] != '\0') {
            (void)snprintf(uri_out, uri_cap, "%s", env_uri);
        } else {
            (void)snprintf(uri_out, uri_cap, "%s", LITENPU_ORT_EP_DEFAULT_URI);
        }
    }
}

static OrtStatus *ORT_API_CALL ep_factory_create_allocator(
    OrtEpFactory           *this_ptr,
    const OrtMemoryInfo    *memory_info,
    const OrtKeyValuePairs *allocator_options,
    OrtAllocator          **allocator)
{
    litenpu_ort_ep_factory_t *factory = (litenpu_ort_ep_factory_t *)this_ptr;
    const char *opt_uri = NULL;
    const char *opt_mask = NULL;
    uint32_t eff_mask = 0u;

    if (allocator != NULL) {
        *allocator = NULL;
    }
    if (factory == NULL || factory->magic != LITENPU_ORT_EP_FACTORY_MAGIC ||
        factory->ort_api == NULL) {
        return NULL;
    }
    if (allocator == NULL) {
        return ep_make_status(factory->ort_api, ORT_INVALID_ARGUMENT,
                              "OrtEpFactory::CreateAllocator: allocator out pointer is NULL");
    }

    if (memory_info != NULL &&
        litenpu_ort_ep_mem_info_is_litenpu_device(
            factory->ort_api, memory_info, (uint32_t)LITENPU_ORT_EP_VENDOR_ID) == 0) {
        *allocator = NULL;
        return NULL;
    }

    opt_uri = ep_kvp_lookup_option(
        factory->ort_api, allocator_options, factory->registered_name, "device_uri");
    opt_mask = ep_kvp_lookup_option(
        factory->ort_api, allocator_options, factory->registered_name, "engine_mask");

    if (opt_uri != NULL && opt_uri[0] != '\0') {
        if (strlen(opt_uri) >= LITENPU_ORT_EP_MAX_URI_BUF) {
            return ep_make_status(factory->ort_api, ORT_INVALID_ARGUMENT,
                                  "OrtEpFactory::CreateAllocator: device_uri option too long");
        }
        if (opt_mask != NULL && opt_mask[0] != '\0' && !ep_parse_u32_strict(opt_mask, &eff_mask)) {
            return ep_make_status(factory->ort_api, ORT_INVALID_ARGUMENT,
                                  "OrtEpFactory::CreateAllocator: invalid engine_mask '%.64s'",
                                  opt_mask);
        }
        return litenpu_ort_ep_allocator_create(
            factory->ort_api,
            factory->ep_api,
            (memory_info != NULL) ? memory_info : factory->default_mem_info,
            opt_uri,
            eff_mask,
            allocator);
    }

    /*
     * ORT 1.32.0 calls OrtEpFactory::CreateAllocator eagerly during
     * register_execution_provider_library() before any session specifies
     * `device_uri`. Bind lazily on first Alloc() so registration never fails on
     * hosts without a physical NPU device and always shares the session's exact device.
     */
    return litenpu_ort_ep_allocator_create_deferred(
        factory->ort_api,
        factory->ep_api,
        (memory_info != NULL) ? memory_info : factory->default_mem_info,
        ep_factory_resolve_deferred_device,
        factory,
        allocator);
}

static void ORT_API_CALL ep_factory_release_allocator(
    OrtEpFactory *this_ptr,
    OrtAllocator *allocator)
{
    (void)this_ptr;
    litenpu_ort_ep_allocator_destroy(allocator);
}

static OrtStatus *ORT_API_CALL ep_factory_create_data_transfer(
    OrtEpFactory         *this_ptr,
    OrtDataTransferImpl **data_transfer)
{
    litenpu_ort_ep_factory_t *factory = (litenpu_ort_ep_factory_t *)this_ptr;

    if (data_transfer != NULL) {
        *data_transfer = NULL;
    }
    if (factory == NULL || factory->magic != LITENPU_ORT_EP_FACTORY_MAGIC ||
        factory->ort_api == NULL || factory->ep_api == NULL) {
        return NULL;
    }
    return litenpu_ort_ep_data_transfer_create(
        factory->ort_api,
        factory->ep_api,
        (uint32_t)LITENPU_ORT_EP_VENDOR_ID,
        data_transfer);
}

static bool ORT_API_CALL ep_factory_is_stream_aware(const OrtEpFactory *this_ptr)
{
    (void)this_ptr;
    return false;
}

/* Exported Canonical ORT Plugin EP Entrypoints ------------------------------------------------- */

LITENPU_API OrtStatus *CreateEpFactories(
    const char       *registered_name,
    const OrtApiBase *ort_api_base,
    const OrtLogger  *default_logger,
    OrtEpFactory    **factories,
    size_t            max_factories,
    size_t           *num_factories)
{
    const OrtApi *ort_api;
    const OrtEpApi *ep_api;
    litenpu_ort_ep_factory_t *factory;

    (void)g_litenpu_create_ep_factories_sig_check;
    (void)g_litenpu_release_ep_factory_sig_check;

    if (num_factories != NULL) {
        *num_factories = 0u;
    }
    if (ort_api_base == NULL || ort_api_base->GetApi == NULL) {
        return NULL;
    }
    ort_api = ort_api_base->GetApi(ORT_API_VERSION);
    if (ort_api == NULL) {
        return NULL;
    }
    if (factories == NULL || num_factories == NULL || max_factories < 1u) {
        return ep_make_status(ort_api, ORT_INVALID_ARGUMENT,
                              "CreateEpFactories: invalid factories/num_factories or max_factories < 1");
    }
    if (ort_api->GetEpApi == NULL) {
        return ep_make_status(ort_api, ORT_NOT_IMPLEMENTED,
                              "CreateEpFactories: OrtApi::GetEpApi is unavailable");
    }
    ep_api = ort_api->GetEpApi();
    if (ep_api == NULL) {
        return ep_make_status(ort_api, ORT_NOT_IMPLEMENTED,
                              "CreateEpFactories: OrtApi::GetEpApi() returned NULL");
    }

    factory = (litenpu_ort_ep_factory_t *)calloc(1u, sizeof(*factory));
    if (factory == NULL) {
        return ep_make_status(ort_api, ORT_FAIL,
                              "CreateEpFactories: out of memory allocating OrtEpFactory");
    }

    if (pthread_mutex_init(&factory->mu, NULL) != 0) {
        free(factory);
        return ep_make_status(ort_api, ORT_FAIL,
                              "CreateEpFactories: pthread_mutex_init failed");
    }
    factory->mu_init        = 1;
    factory->magic          = LITENPU_ORT_EP_FACTORY_MAGIC;
    factory->ort_api        = ort_api;
    factory->ep_api         = ep_api;
    factory->default_logger = default_logger;

    if (registered_name != NULL && registered_name[0] != '\0') {
        (void)snprintf(factory->registered_name, sizeof(factory->registered_name),
                       "%s", registered_name);
    } else {
        (void)snprintf(factory->registered_name, sizeof(factory->registered_name),
                       "%s", LITENPU_ORT_EP_NAME);
    }

    /* Populate OrtEpFactory vtable (calloc zero-initialized all 22 ORT 1.32.0 slots) */
    factory->base.ort_version_supported = ORT_API_VERSION;
    factory->base.GetName               = ep_factory_get_name;
    factory->base.GetVendor             = ep_factory_get_vendor;
    factory->base.GetSupportedDevices   = ep_factory_get_supported_devices;
    factory->base.CreateEp              = ep_factory_create_ep;
    factory->base.ReleaseEp             = ep_factory_release_ep;
    factory->base.GetVendorId           = ep_factory_get_vendor_id;
    factory->base.GetVersion            = ep_factory_get_version;
    factory->base.CreateAllocator       = ep_factory_create_allocator;
    factory->base.ReleaseAllocator      = ep_factory_release_allocator;
    factory->base.CreateDataTransfer    = ep_factory_create_data_transfer;
    factory->base.IsStreamAware         = ep_factory_is_stream_aware;

    factories[0] = &factory->base;
    *num_factories = 1u;
    return NULL;
}

LITENPU_API OrtStatus *ReleaseEpFactory(OrtEpFactory *factory_base)
{
    litenpu_ort_ep_factory_t *factory = (litenpu_ort_ep_factory_t *)factory_base;

    if (factory == NULL) {
        return NULL;
    }
    if (factory->magic != LITENPU_ORT_EP_FACTORY_MAGIC) {
        return NULL;
    }

    factory->magic = 0u;

    if (factory->default_mem_info != NULL &&
        factory->ort_api != NULL &&
        factory->ort_api->ReleaseMemoryInfo != NULL) {
        factory->ort_api->ReleaseMemoryInfo(factory->default_mem_info);
        factory->default_mem_info = NULL;
    }
    if (factory->hw_device != NULL &&
        factory->ep_api != NULL &&
        factory->ep_api->ReleaseHardwareDevice != NULL) {
        factory->ep_api->ReleaseHardwareDevice(factory->hw_device);
        factory->hw_device = NULL;
    }
    if (factory->mu_init != 0) {
        pthread_mutex_destroy(&factory->mu);
        factory->mu_init = 0;
    }
    free(factory);
    return NULL;
}
