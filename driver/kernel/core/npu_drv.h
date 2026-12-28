/* SPDX-License-Identifier: BSD-2-Clause OR GPL-2.0 */
/*
 * This file is part of LiteNPU.
 *
 * Copyright (c) 2026 LiteNPU Contributors
 *
 * Internal header for the LiteNPU resident Linux NPU character-device driver.
 */

#ifndef _NPU_DRV_H
#define _NPU_DRV_H

#include <linux/atomic.h>
#include <linux/cdev.h>
#include <linux/device.h>
#include <linux/dma-mapping.h>
#include <linux/fs.h>
#include <linux/idr.h>
#include <linux/kref.h>
#include <linux/list.h>
#include <linux/mutex.h>
#include <linux/scatterlist.h>
#include <linux/spinlock.h>
#include <linux/srcu.h>
#include <linux/types.h>
#include <linux/wait.h>

#include "uapi/litenpu.h"
#include "litenpu_driver.h"
#include "litenpu_hw_regs.h"
#include "litenpu_reloc_binding.h"
#include "litenpu_scheduler.h"

#ifdef CONFIG_DEBUG_FS
#include <linux/debugfs.h>
#endif

#define NPU_MAX_DEVICES 16

/*
 * One full VexRiscv D-Cache flush covers every BO, so per-BO loops may stop after the first
 * flush. Other architectures (incl. other RISC-V with Zicbom/T-Head DMA ops) sync each BO.
 */
#if defined(__riscv) && !defined(CONFIG_RISCV_DMA_NONCOHERENT)
#define NPU_USE_VEXRISCV_FLUSH 1
#endif

struct npu_dev;
struct npu_file;
struct npu_bo;
struct page;

/*
 * Shared user-page pinning, SG mapping, and partial-beat helpers (npu_mem.c).
 * Reused by host-visible BO R/W (D1.4b-1), platform bounce R/W (D1.4b-2),
 * PCIe DMA R/W (D1.4c), and shared-memory USERPTR import (D1.9).
 */
#define NPU_USER_PIN_MAX_PAGES  262144u /* 1 GiB at 4 KiB PAGE_SIZE */
#define NPU_DMA_BEAT_BYTES      16u
#define NPU_DMA_4K_BOUNDARY     4096u

struct npu_pinned_user_buf {
	struct device           *dev;
	struct page            **pages;
	unsigned int             nr_pages;
	unsigned int             page_off;
	u64                      size;
	unsigned long            user_addr;
	bool                     write_to_user;
	bool                     sg_allocated;
	bool                     dma_mapped;
	enum dma_data_direction  dma_dir;
	struct sg_table          sgt;
};

struct npu_dma_beat_split {
	u64 head_off;
	u32 head_len; /* 0..15 (non-zero only when bo_offset is not 16B-aligned) */
	u64 mid_off;  /* 16B-aligned whenever mid_len > 0 */
	u64 mid_len;  /* 16B-multiple */
	u64 tail_off; /* 16B-aligned whenever tail_len > 0 */
	u32 tail_len; /* 0..15 */
};

static inline u64 npu_dma_4k_chunk_len(u64 dma_addr, u64 avail_len)
{
	u64 to_4k = (u64)NPU_DMA_4K_BOUNDARY -
		    (dma_addr & ((u64)NPU_DMA_4K_BOUNDARY - 1ULL));

	return (avail_len < to_4k) ? avail_len : to_4k;
}

struct npu_bus_telemetry {
	u64 h2c_bytes;
	u64 c2h_bytes;
};

struct npu_transport_ops {
	const char *name;

	u32  (*reg_read32)(struct npu_dev *nd, u32 core_id, u32 offset);
	void (*reg_write32)(struct npu_dev *nd, u32 core_id, u32 offset, u32 val);

	int  (*bo_alloc)(struct npu_dev *nd, struct npu_bo *bo);
	void (*bo_free)(struct npu_dev *nd, struct npu_bo *bo);
	int  (*bo_mmap)(struct npu_dev *nd, struct npu_bo *bo, struct vm_area_struct *vma);

	int  (*prep_for_device)(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir);
	int  (*finish_for_cpu)(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir);

	int  (*async_h2c)(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, void **token);
	int  (*async_c2h)(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, void **token);
	int  (*wait_dma)(struct npu_dev *nd, void *token, u32 timeout_ms);

	u64  (*get_dma_phys_offset)(struct npu_dev *nd, u32 core_id);
	void (*dev_release)(struct npu_dev *nd);

	u32  bus_type;
	void (*get_bus_telemetry)(struct npu_dev *nd, struct npu_bus_telemetry *out);

	/* UAPI v4 optional BO transfer & USERPTR import hooks (NULL -> -EOPNOTSUPP) */
	int  (*bo_write_from_user)(struct npu_dev *nd, struct npu_bo *bo,
				   u64 bo_offset, const void __user *user_ptr, u64 size);
	int  (*bo_read_to_user)(struct npu_dev *nd, struct npu_bo *bo,
				u64 bo_offset, void __user *user_ptr, u64 size);
	int  (*bo_import_userptr)(struct npu_dev *nd, struct npu_file *nf,
				  const struct npu_ioc_bo_import_userptr *req,
				  u32 *handle_out);
};

struct npu_core_hw {
	void __iomem   *csr_base;
	int             irq;
	bool            irq_requested;
	struct npu_dev *nd;
	u32             core_id;
	u32             last_perf_cyc;
	u32             last_stall_cyc;
	u64             total_hw_cycles;
	u64             total_stall_cycles;
	bool            monotonic_telemetry;
	u64             last_total_hw_cycles;
	u64             last_total_stall_cycles;
};

struct npu_mem_block {
	struct list_head list;
	u64              offset;
	u64              size;
	bool             used;
};

struct npu_dev {
	/*
	 * Lifetime: one reference for the platform binding plus one per open `npu_file`
	 * (VMAs / fences / graphs / BOs pin the owning `npu_file`). `unregistered` is set
	 * on unbind; ioctl/mmap/poll entry points run inside `unplug_srcu` read sections
	 * and fail with -ENODEV once it is set, so no HW access happens after `remove()`.
	 */
	struct kref                     refcount;
	struct srcu_struct              unplug_srcu;
	bool                            unregistered;
	bool                            core_inited;

	struct device                  *dev;
	struct device                  *chrdev;
	/* Dynamically allocated so the cdev kobject may outlive `nd` (inode keeps a ref). */
	struct cdev                    *cdev;
	dev_t                           devt;
	int                             dev_index;
	bool                            cdev_added;
	bool                            chrdev_created;

	const struct npu_transport_ops *transport;
	void                           *bus_priv;

	u32                             num_cores;
	u32                             num_irqs;
	struct npu_core_hw              cores[LITENPU_MAX_CORES];

	u64                             dma_phys_offset;
	bool                            dma_coherent;
	u8                              mem_is_device_local;
	u8                              phys_addr_bits;

	u64                             pool_phys_base;
	u64                             pool_size;
	void                           *pool_vaddr;
	bool                            has_reserved_pool;
	struct mutex                    pool_lock;
	struct list_head                pool_blocks;
	struct list_head                kmem_allocs;
	u64                             mem_total_bytes;
	u64                             mem_free_bytes;
	u64                             per_fd_quota_bytes;

	u32                             hw_abi_version;
	u32                             tile_m;
	u32                             tile_n;
	u32                             tile_k;
	u32                             simd_k;
	u32                             lanes_n;
	u32                             dma_bytes;
	u32                             feature_mask;
	u32                             feature_mask_any;
	u32                             dtype_mask;
	u64                             onchip_per_core_bytes;
	u64                             onchip_total_bytes;

	litenpu_device_t               *ldev;
	litenpu_backend_ops_t           backend_ops;

	struct mutex                    obj_lock;
	struct idr                      bo_idr;
	struct idr                      graph_idr;
	struct idr                      fence_idr;

	spinlock_t                      irq_lock;
	wait_queue_head_t               irq_wq;
	atomic_t                        irq_seq;
	atomic_t                        wait_seq;
	atomic_t                        irq_pending_mask;

	struct list_head                file_list;
	/* Per-core hot-path attribution cursor; advanced only by fence wait/poll/drain/release. */
	u64                             telemetry_attr_hw_cycles[LITENPU_MAX_CORES];
	/* Legacy/unused baseline flag; retained for the private-struct layout manifest. */
	bool                            telemetry_attr_valid;

#ifdef CONFIG_DEBUG_FS
	struct dentry                  *debugfs_dir;
#endif
};

struct npu_file {
	struct kref      refcount;
	struct npu_dev  *nd;
	struct list_head file_node;
	struct list_head bo_list;
	struct list_head graph_list;
	struct list_head fence_list;
	u32              tgid;
	u32              pid;
	char             comm[16];
	u64              bo_count;
	u64              mem_bytes;
	bool             closing;
	atomic64_t       submitted_jobs;
	atomic64_t       completed_jobs;
	atomic64_t       failed_jobs;
	atomic64_t       per_core_busy_cycles[LITENPU_MAX_CORES];
};

struct npu_bo {
	struct kref      refcount;
	struct npu_dev  *nd;
	struct npu_file *owner;
	struct list_head file_node;
	u32              handle;
	u32              flags;
	u32              space_hint;
	u64              size;
	u64              alloc_size;
	u64              phys_addr;
	u64              dev_addr;
	void            *kvaddr;
	u64              pool_off;
	dma_addr_t       dma_handle;
	bool             is_dma_alloc;
	u64                        align;
	u32                        mem_kind;
	u32                        dma_pin_count; /* protected by nd->obj_lock */
	bool                       is_userptr;    /* protected by nd->obj_lock during teardown */
	u32                        userptr_flags;
	struct npu_pinned_user_buf userptr_pin;
};

struct npu_kmem_alloc {
	struct list_head list;
	struct npu_bo    bo;
};

struct npu_graph {
	struct kref             refcount;
	struct npu_dev         *nd;
	struct npu_file        *owner;
	struct list_head        file_node;
	u32                     handle;
	u32                     num_descs;
	u32                     num_relocs;
	u32                     required_features;
	u32                     used_space_mask;
	u8                      space_access_flags[LITENPU_NUM_BINDABLE_SPACES];
	u8                      space_access_valid;
	u64                     min_space_bytes[LITENPU_NUM_BINDABLE_SPACES];
	u64                     max_reloc_delta[LITENPU_NUM_BINDABLE_SPACES];
	litenpu_hw_tile_desc_t *descs;
	litenpu_graph_reloc_t  *relocs;
	litenpu_cmd_graph_t     cmd_graph;
};

struct npu_fence_bo_ref {
	struct npu_bo *bo;
	u64            offset;
	u64            len;
	u32            bind_flags;
};

struct npu_hw_fence_item {
	litenpu_fence_t fence;
	u64             start_hw_cycles;
	u64             start_stall_cycles;
	u64             end_hw_cycles;
	u64             end_stall_cycles;
	u64             hw_cycles;
	u64             stall_cycles;
	int             status;
	bool            done;
};

/*
 * Inline per-fence storage for the common case: a single SUBMIT carries at most
 * `NPU_UAPI_MAX_BINDINGS` (8) BO bindings, and common repeats fit in 8 HW fence items.
 * Larger batch group fences fall back to heap storage (`kvcalloc`) in `npu_queue.c`.
 */
#define NPU_FENCE_INLINE_BO_REFS    NPU_UAPI_MAX_BINDINGS
#define NPU_FENCE_INLINE_HW_FENCES  8u

struct npu_fence_entry {
	struct kref               refcount;   /* 1 = idr/file registration, +1 per in-flight waiter */
	struct mutex              lock;       /* serializes HW-fence polling / CPU sync among waiters */
	bool                      cpu_synced; /* protected by `lock` */
	int                       cpu_sync_err; /* protected by `lock` */
	struct npu_dev           *nd;
	struct npu_file          *owner;
	struct list_head          file_node;
	u32                       fence_id;
	u32                       num_hw_fences;
	struct npu_hw_fence_item *hw_fences;
	struct npu_hw_fence_item  inline_hw_fences[NPU_FENCE_INLINE_HW_FENCES];
	u32                       num_bo_refs;
	struct npu_fence_bo_ref  *bo_refs;
	struct npu_fence_bo_ref   inline_bo_refs[NPU_FENCE_INLINE_BO_REFS];
};

/* Core lifecycle & shared entry points --------------------------------------------------------- */

struct npu_dev *npu_dev_alloc(struct device *dev);
void npu_dev_put(struct npu_dev *nd);
int  npu_core_register(struct npu_dev *nd);
void npu_core_unregister(struct npu_dev *nd);
void npu_file_put(struct npu_file *nf);

/* Unplug gate: wrap every user-facing entry point that may touch HW or device state. */
static inline int npu_dev_enter(struct npu_dev *nd, int *idx)
{
	*idx = srcu_read_lock(&nd->unplug_srcu);
	if (READ_ONCE(nd->unregistered)) {
		srcu_read_unlock(&nd->unplug_srcu, *idx);
		return -ENODEV;
	}
	return 0;
}

static inline void npu_dev_exit(struct npu_dev *nd, int idx)
{
	srcu_read_unlock(&nd->unplug_srcu, idx);
}

/* Memory pool & BO management (npu_mem.c) ------------------------------------------------------ */

int  npu_pool_init(struct npu_dev *nd);
void npu_pool_destroy(struct npu_dev *nd);
int  npu_pool_alloc_region(struct npu_dev *nd, u64 size, u64 align,
			   u64 *off_out, u64 *phys_out, u64 *dev_out, void **kvaddr_out);
void npu_pool_free_region(struct npu_dev *nd, u64 off);

int  npu_kmem_alloc(struct npu_dev *nd, u64 size, u64 align,
		    litenpu_dev_addr_t *dev_addr_out, void **host_ptr_out);
void npu_kmem_free(struct npu_dev *nd, litenpu_dev_addr_t dev_addr,
		   void *host_ptr, u64 size);

void npu_bo_get(struct npu_bo *bo);
void npu_bo_put(struct npu_bo *bo);
struct npu_bo *npu_bo_lookup_get(struct npu_file *nf, u32 handle, int *err_out);

bool npu_bo_has_inflight_fence_locked(struct npu_file *nf, const struct npu_bo *bo);
int  npu_bo_dma_pin_try(struct npu_file *nf, struct npu_bo *bo);
void npu_bo_dma_unpin(struct npu_bo *bo);

int  npu_sgtable_check_dma_mask(const struct sg_table *sgt, u8 addr_bits);
int  npu_user_pages_pin(struct device *dev, unsigned long user_addr, u64 size,
			bool write_to_user, bool check_32bit_dma_mask,
			struct npu_pinned_user_buf *out);
void npu_user_pages_unpin(struct npu_pinned_user_buf *buf, bool mark_dirty);

int  npu_dma_split_partial_beats(u64 bo_offset, u64 size,
				 struct npu_dma_beat_split *out);
int  npu_user_pages_copy_from_pinned(const struct npu_pinned_user_buf *buf,
				     u64 buf_off, void *dst, size_t len);
int  npu_user_pages_copy_to_pinned(struct npu_pinned_user_buf *buf,
				   u64 buf_off, const void *src, size_t len);
int  npu_user_pages_copy_partial_beat(struct npu_pinned_user_buf *buf,
				      u64 buf_off, void *beat_buf, u32 beat_off,
				      u32 len, bool to_user);

int  npu_bo_host_write_from_user(struct npu_dev *nd, struct npu_bo *bo,
				 u64 bo_offset, const void __user *user_ptr,
				 u64 size);
int  npu_bo_host_read_to_user(struct npu_dev *nd, struct npu_bo *bo,
			      u64 bo_offset, void __user *user_ptr,
			      u64 size);

int  npu_bo_import_userptr_shared(struct npu_dev *nd, struct npu_file *nf,
				  const struct npu_ioc_bo_import_userptr *req,
				  u32 *handle_out);
void npu_bo_unpin_userptr_safe(struct npu_dev *nd, struct npu_bo *bo);
void npu_mem_unpin_all_userptr(struct npu_dev *nd);

long npu_ioctl_bo_create(struct npu_file *nf, unsigned long arg);
long npu_ioctl_bo_destroy(struct npu_file *nf, unsigned long arg);
long npu_ioctl_bo_map(struct npu_file *nf, unsigned long arg);
long npu_ioctl_bo_sync(struct npu_file *nf, unsigned long arg);
int  npu_bo_mmap(struct file *filp, struct vm_area_struct *vma);
void npu_mem_release_file(struct npu_file *nf);

/* UAPI v4 BO validation, metadata query, transfer & USERPTR dispatch (npu_ops.c) --------------- */

long npu_ioctl_bo_create_v4(struct npu_file *nf, unsigned long arg);
long npu_ioctl_bo_sync_v4(struct npu_file *nf, unsigned long arg);
long npu_ioctl_bo_query(struct npu_file *nf, unsigned long arg);
long npu_ioctl_bo_write(struct npu_file *nf, unsigned long arg);
long npu_ioctl_bo_read(struct npu_file *nf, unsigned long arg);
long npu_ioctl_bo_import_userptr(struct npu_file *nf, unsigned long arg);

/* Graph creation & validation (npu_graph.c) ---------------------------------------------------- */

void npu_graph_put(struct npu_graph *g);
struct npu_graph *npu_graph_lookup_get(struct npu_file *nf, u32 handle, int *err_out);

long npu_ioctl_graph_create(struct npu_file *nf, unsigned long arg);
long npu_ioctl_graph_create_v2(struct npu_file *nf, unsigned long arg);
long npu_ioctl_graph_destroy(struct npu_file *nf, unsigned long arg);
void npu_graph_release_file(struct npu_file *nf);

/* Queue, scheduler glue, IRQ & wait (npu_queue.c / npu_ops.c) ---------------------------------- */

void npu_init_backend_ops(struct npu_dev *nd);
void npu_init_platform_hooks(litenpu_platform_hooks_t *hooks);

int  npu_queue_init(struct npu_dev *nd);
void npu_queue_shutdown(struct npu_dev *nd);
void npu_core_handle_irq(struct npu_dev *nd, u32 core_id);
bool npu_core_cycles_guarded_reg_write(struct npu_dev *nd, u32 core_id,
				       u32 offset, u32 val);
void npu_kernel_sample_core_cycles(struct npu_dev *nd, u32 core_id,
				   u64 *hw_out, u64 *stall_out);
void npu_telemetry_sync_core(struct npu_dev *nd, u32 core_id, u64 cur_total_hw,
			     bool allow_credit);

long npu_ioctl_query_device(struct npu_file *nf, unsigned long arg);
long npu_ioctl_query_hw_info(struct npu_file *nf, unsigned long arg);
long npu_ioctl_query_stats(struct npu_file *nf, unsigned long arg);
long npu_ioctl_query_telemetry(struct npu_file *nf, unsigned long arg);
long npu_ioctl_query_clients(struct npu_file *nf, unsigned long arg);
long npu_ioctl_submit(struct npu_file *nf, unsigned long arg);
long npu_ioctl_submit_batch(struct npu_file *nf, unsigned long arg);
long npu_ioctl_wait(struct npu_file *nf, unsigned long arg);
__poll_t npu_queue_poll(struct file *filp, struct poll_table_struct *wait);
void npu_queue_release_file(struct npu_file *nf);

int  npu_errno_from_litenpu(int rc);

/* Bus drivers exported to module init (npu_platform.c / npu_pci.c) ----------------------------- */

#ifdef CONFIG_OF
extern struct platform_driver npu_platform_driver;
#endif
#if defined(CONFIG_PCI) && defined(LITENPU_ENABLE_PCI_BUS)
extern struct pci_driver npu_pci_driver;
#endif

#endif /* _NPU_DRV_H */
