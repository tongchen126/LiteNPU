/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 * SPDX-License-Identifier: BSD-2-Clause
 *
 * Freestanding C99 runtime static command-graph container lifecycle and
 * relocation-fixup metadata helpers (`litenpu_cmd_graph_t`). The sole
 * op -> 64-byte `HWTileDesc` emitter is `compiler/plan_emitter.py`; runtime
 * only applies relocations / `OP_SET_BASE` / `BASE_REG` address bindings.
 */

#include "litenpu_types.h"

#include "litenpu_cmd_builder.h"

/* Static Command Graph Lifecycle APIs ---------------------------------------------------------- */

int litenpu_cmd_graph_init(
    litenpu_cmd_graph_t    *graph,
    litenpu_hw_tile_desc_t *desc_buf,
    uint32_t                max_descs,
    litenpu_graph_reloc_t  *reloc_buf,
    uint32_t                max_relocs)
{
    if (graph == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    /* Never silently drop a live kernel graph handle. */
    if (graph->kernel_graph_handle != 0u) {
        return LITENPU_ERR_BUSY;
    }
    if (max_descs > 0u && desc_buf == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (max_relocs > 0u && reloc_buf == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    graph->descs               = desc_buf;
    graph->desc_bo             = NULL;
    graph->num_descs           = 0u;
    graph->max_descs           = max_descs;
    graph->relocs              = reloc_buf;
    graph->num_relocs          = 0u;
    graph->max_relocs          = max_relocs;
    graph->uapi_relocs         = NULL;
    graph->num_uapi_relocs     = 0u;
    graph->required_features   = 0u;
    graph->used_space_mask     = 0u;
    graph->finalized           = false;
    graph->kernel_graph_handle = 0u;
    return LITENPU_OK;
}

int litenpu_cmd_graph_init_bo(
    litenpu_cmd_graph_t   *graph,
    litenpu_bo_t          *desc_bo,
    litenpu_graph_reloc_t *reloc_buf,
    uint32_t               max_relocs)
{
    uint64_t cap64;
    uint32_t max_descs;

    if (graph == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    /* Never silently drop a live kernel graph handle. */
    if (graph->kernel_graph_handle != 0u) {
        return LITENPU_ERR_BUSY;
    }
    if (desc_bo == NULL || desc_bo->host_ptr == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (max_relocs > 0u && reloc_buf == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }

    cap64     = desc_bo->size_bytes >> 6u; /* sizeof(litenpu_hw_tile_desc_t) == 64 */
    max_descs = (cap64 > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)cap64;
    if (max_descs == 0u) {
        return LITENPU_ERR_BOUNDS;
    }

    graph->descs               = (litenpu_hw_tile_desc_t *)desc_bo->host_ptr;
    graph->desc_bo             = desc_bo;
    graph->num_descs           = 0u;
    graph->max_descs           = max_descs;
    graph->relocs              = reloc_buf;
    graph->num_relocs          = 0u;
    graph->max_relocs          = max_relocs;
    graph->uapi_relocs         = NULL;
    graph->num_uapi_relocs     = 0u;
    graph->required_features   = 0u;
    graph->used_space_mask     = 0u;
    graph->finalized           = false;
    graph->kernel_graph_handle = 0u;
    return LITENPU_OK;
}

void litenpu_cmd_graph_reset(litenpu_cmd_graph_t *graph)
{
    if (graph == NULL) {
        return;
    }
    graph->num_descs           = 0u;
    graph->num_relocs          = 0u;
    graph->uapi_relocs         = NULL;
    graph->num_uapi_relocs     = 0u;
    graph->required_features   = 0u;
    graph->used_space_mask     = 0u;
    graph->finalized           = false;
    /* Preserve `kernel_graph_handle`; never silently orphan a live kernel graph. */
}

int litenpu_cmd_graph_finalize(litenpu_cmd_graph_t *graph, bool append_irq_fence)
{
    if (graph == NULL) {
        return LITENPU_ERR_NULL_PTR;
    }
    if (graph->descs == NULL && (graph->num_descs > 0u || append_irq_fence)) {
        return LITENPU_ERR_NULL_PTR;
    }

    if (append_irq_fence) {
        if (graph->num_descs == 0u) {
            if (graph->max_descs == 0u) {
                return LITENPU_ERR_NO_MEM;
            }
            lp_hwd_desc_make_nop_fence((uint32_t *)(void *)&graph->descs[0], 1u);
            graph->num_descs = 1u;
        } else {
            litenpu_hw_tile_desc_t *last = &graph->descs[graph->num_descs - 1u];
            uint8_t opcode = (uint8_t)lp_hwd_get_addr_space_cfg_opcode(last->addr_space_cfg);
            if (opcode == (uint8_t)LITENPU_DESC_OP_SET_BASE) {
                if (graph->num_descs >= graph->max_descs) {
                    return LITENPU_ERR_NO_MEM;
                }
                lp_hwd_desc_make_nop_fence((uint32_t *)(void *)&graph->descs[graph->num_descs], 1u);
                graph->num_descs += 1u;
            } else {
                last->addr_space_cfg = lp_hwd_set_addr_space_cfg_irq_fence(last->addr_space_cfg, 1u);
            }
        }
    }

    graph->finalized = true;
    return LITENPU_OK;
}
