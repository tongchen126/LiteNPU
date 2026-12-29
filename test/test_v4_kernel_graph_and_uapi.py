#
# This file is part of LiteNPU.
#
# Copyright (c) 2026 LiteNPU Contributors
# SPDX-License-Identifier: BSD-2-Clause
#

"""Linux kernel driver (`driver/kernel/`) host-side regression tests.

The kernel module cannot be built here (no kernel build tree), so these tests compile the *real*
driver sources against a tiny generated host shim of the kernel API (`linux/*.h`, written into a
temp dir under `get_build_dir()`):

  * UAPI header (`include/uapi/litenpu.h`): struct sizes / ioctl number stability, user mode and
    `__KERNEL__` mode (with generated `<linux/types.h>` / `<linux/ioctl.h>` shims).
  * `npu_graph.c` descriptor validator: ASAN+UBSAN host harness (`#include "npu_graph.c"`) that
    checks im2col stride, RTL-aligned epilogue / gather / norm spans and `k_len` overflow.
  * `npu_queue.c` fence lifetime (concurrent-waiter refcounting) and batch-submit error unwinding.
  * `bus/npu_pci.c` PCIe transport: ASAN+UBSAN harness with simulated BAR0 / VRAM / IOMMU / SWIOTLB
    (RMW beats, sub-range syncs, stuck-engine fencing, remove()/probe-error teardown order, per-BO
    sync serialization with a second thread, and the PCI ID table vs. the LitePCIe PHY device IDs).
  * `-fsyntax-only` of every kernel source (incl. `npu_platform.c`) against the shim.

Approach taken: shim `npu_graph.c` / `npu_queue.c` directly (no `npu_graph_checks.h` extraction).
Skips cleanly when no C compiler (or no ASAN/UBSAN runtime) is available.
"""

from __future__ import annotations

import errno
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest

from litenpu.common import get_build_dir
from litenpu.compiler import _contract_gen as cap_gen
from litenpu.compiler import _hw_desc_contract_gen as hwd

REPO_ROOT = Path(__file__).resolve().parents[1]
KDIR = REPO_ROOT / "driver" / "kernel"

# Linux generic ioctl encoding (x86 / arm / riscv): dir[31:30] size[29:16] type[15:8] nr[7:0].
_IOC_WRITE, _IOC_READ = 1, 2
_NPU_IOC_MAGIC = ord("N")

# struct name -> expected sizeof
UAPI_SIZES = {
    "npu_ioc_device_info": 120,
    "npu_ioc_hw_info": 176,
    "npu_ioc_device_stats": 120,
    "npu_ioc_core_telemetry": 56,
    "npu_ioc_telemetry": 552,
    "npu_ioc_client_telemetry": 168,
    "npu_ioc_clients_query": 24,
    "npu_ioc_bo_create": 32,
    "npu_ioc_bo_destroy": 8,
    "npu_ioc_bo_map": 24,
    "npu_ioc_bo_sync": 24,
    "npu_ioc_bo_dmabuf": 16,
    "npu_ioc_bo_rw": 48,
    "npu_ioc_bo_query": 64,
    "npu_ioc_bo_import_userptr": 40,
    "npu_graph_reloc": 16,
    "npu_ioc_graph_create": 40,
    "npu_graph_reloc_v2": 24,
    "npu_ioc_graph_create_v2": 56,
    "npu_ioc_graph_destroy": 8,
    "npu_space_binding": 24,
    "npu_ioc_submit": 32,
    "npu_ioc_submit_batch": 32,
    "npu_ioc_wait": 32,
}

# ioctl macro -> (dir, nr, struct)
UAPI_IOCTLS = {
    "NPU_IOC_QUERY_DEVICE": (_IOC_READ, 0x00, "npu_ioc_device_info"),
    "NPU_IOC_QUERY_STATS": (_IOC_READ, 0x01, "npu_ioc_device_stats"),
    "NPU_IOC_QUERY_TELEMETRY": (_IOC_READ | _IOC_WRITE, 0x02, "npu_ioc_telemetry"),
    "NPU_IOC_QUERY_CLIENTS": (_IOC_READ | _IOC_WRITE, 0x03, "npu_ioc_clients_query"),
    "NPU_IOC_QUERY_HW_INFO": (_IOC_READ | _IOC_WRITE, 0x04, "npu_ioc_hw_info"),
    "NPU_IOC_BO_CREATE": (_IOC_READ | _IOC_WRITE, 0x10, "npu_ioc_bo_create"),
    "NPU_IOC_BO_DESTROY": (_IOC_WRITE, 0x11, "npu_ioc_bo_destroy"),
    "NPU_IOC_BO_MAP": (_IOC_READ | _IOC_WRITE, 0x12, "npu_ioc_bo_map"),
    "NPU_IOC_BO_SYNC": (_IOC_WRITE, 0x13, "npu_ioc_bo_sync"),
    "NPU_IOC_BO_IMPORT_DMABUF": (_IOC_READ | _IOC_WRITE, 0x14, "npu_ioc_bo_dmabuf"),
    "NPU_IOC_BO_EXPORT_DMABUF": (_IOC_READ | _IOC_WRITE, 0x15, "npu_ioc_bo_dmabuf"),
    "NPU_IOC_BO_WRITE": (_IOC_WRITE, 0x16, "npu_ioc_bo_rw"),
    "NPU_IOC_BO_READ": (_IOC_WRITE, 0x17, "npu_ioc_bo_rw"),
    "NPU_IOC_BO_QUERY": (_IOC_READ | _IOC_WRITE, 0x18, "npu_ioc_bo_query"),
    "NPU_IOC_BO_IMPORT_USERPTR": (_IOC_READ | _IOC_WRITE, 0x19, "npu_ioc_bo_import_userptr"),
    "NPU_IOC_GRAPH_CREATE": (_IOC_READ | _IOC_WRITE, 0x20, "npu_ioc_graph_create"),
    "NPU_IOC_GRAPH_DESTROY": (_IOC_WRITE, 0x21, "npu_ioc_graph_destroy"),
    "NPU_IOC_GRAPH_CREATE_V2": (_IOC_READ | _IOC_WRITE, 0x22, "npu_ioc_graph_create_v2"),
    "NPU_IOC_SUBMIT": (_IOC_READ | _IOC_WRITE, 0x30, "npu_ioc_submit"),
    "NPU_IOC_SUBMIT_BATCH": (_IOC_READ | _IOC_WRITE, 0x31, "npu_ioc_submit_batch"),
    "NPU_IOC_WAIT": (_IOC_READ | _IOC_WRITE, 0x32, "npu_ioc_wait"),
}

# Shim-visible `linux/<name>.h` headers (all alias the single `kshim.h`).
SHIM_HEADERS = (
    "slab sched mm uaccess mutex version poll platform_device pci overflow module ktime idr fs "
    "dma-mapping debugfs atomic wait srcu spinlock smp seq_file of_reserved_mem of_irq of "
    "of_address list kref jiffies io interrupt device cdev bitops "
    "completion delay highmem kernel scatterlist vmalloc xarray string"
).split()

KSHIM_H = r'''/* Host-side shim of the tiny subset of the Linux kernel API used by driver/kernel/. */
#ifndef KSHIM_H
#define KSHIM_H

#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/types.h>
#include <string.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int8_t s8;
typedef int16_t s16;
typedef int32_t s32;
typedef int64_t s64;
typedef uint64_t dma_addr_t;
typedef uint64_t phys_addr_t;
typedef uint64_t resource_size_t;
typedef unsigned int gfp_t;
typedef unsigned int __poll_t;
typedef uint32_t __be32;

#define __user
#define __iomem
#define __init
#define __exit
#define __force
#define __must_check
#define likely(x) (x)
#define unlikely(x) (x)
#define U32_MAX UINT32_MAX
#define INT_MAX_K INT_MAX
#define GFP_KERNEL 0u
#define __GFP_ZERO 1u
#define IS_ENABLED(x) 0
#define BUILD_BUG_ON(x) ((void)sizeof(char[1 - 2 * !!(x)]))
#define WARN_ON_ONCE(x) (!!(x))
#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
#define container_of(ptr, type, member) ((type *)((char *)(ptr) - offsetof(type, member)))
#define READ_ONCE(x) (*(const volatile __typeof__(x) *)&(x))
#define WRITE_ONCE(x, v) (*(volatile __typeof__(x) *)&(x) = (v))
#define min_t(t, a, b) ((t)(a) < (t)(b) ? (t)(a) : (t)(b))
#define max_t(t, a, b) ((t)(a) > (t)(b) ? (t)(a) : (t)(b))
#define ALIGN(x, a) (((x) + ((__typeof__(x))(a) - 1)) & ~((__typeof__(x))(a) - 1))
#define PAGE_SHIFT 12
#define PAGE_SIZE (1UL << PAGE_SHIFT)
#define PAGE_ALIGN(x) ALIGN(x, PAGE_SIZE)
#define lower_32_bits(n) ((u32)(n))
#define upper_32_bits(n) ((u32)(((n) >> 16) >> 16))
#define is_power_of_2(n) ((n) != 0 && (((n) & ((n) - 1)) == 0))
#define check_add_overflow(a, b, d) __builtin_add_overflow(a, b, d)
#define check_mul_overflow(a, b, d) __builtin_mul_overflow(a, b, d)
#define IS_ERR_VALUE(x) ((unsigned long)(void *)(x) >= (unsigned long)-4095)
static inline bool IS_ERR(const void *p) { return IS_ERR_VALUE(p); }
static inline bool IS_ERR_OR_NULL(const void *p) { return !p || IS_ERR_VALUE(p); }
static inline long PTR_ERR(const void *p) { return (long)p; }
static inline void *ERR_PTR(long e) { return (void *)e; }
#define ERESTARTSYS 512
#define EPOLLIN 1u
#define EPOLLRDNORM 2u
#define EPOLLERR 4u
#define EPOLLHUP 8u
#define BIT(n) (1UL << (n))
#define THIS_MODULE ((void *)0)
#define KERNEL_VERSION(a, b, c) (((a) << 16) + ((b) << 8) + (c))
#ifndef LINUX_VERSION_CODE
#define LINUX_VERSION_CODE KERNEL_VERSION(6, 6, 0)
#endif

#define cond_resched() do { } while (0)

/* mem ----------------------------------------------------------------------------------------- */
#ifdef KSHIM_ALLOC_COUNTERS
/* Opt-in (`-DKSHIM_ALLOC_COUNTERS`) allocation instrumentation for W5a-I host probes. */
static unsigned long kshim_alloc_calls __attribute__((unused));
static unsigned long kshim_free_calls __attribute__((unused));
static unsigned long kshim_alloc_bytes __attribute__((unused));
static unsigned long kshim_alloc_attempts __attribute__((unused));
static int kshim_alloc_fail_at __attribute__((unused));
static inline void kshim_alloc_reset(void)
{
	kshim_alloc_calls = 0u;
	kshim_free_calls = 0u;
	kshim_alloc_bytes = 0u;
	kshim_alloc_attempts = 0u;
	kshim_alloc_fail_at = 0;
}
static inline void *kshim_alloc_note(void *p, size_t n)
{
	kshim_alloc_attempts++;
	if (kshim_alloc_fail_at > 0 &&
	    kshim_alloc_attempts == (unsigned long)kshim_alloc_fail_at) {
		if (p)
			free(p);
		return NULL;
	}
	if (p) {
		kshim_alloc_calls++;
		kshim_alloc_bytes += (unsigned long)n;
	}
	return p;
}
static inline void kshim_free_note(const void *p)
{
	if (p)
		kshim_free_calls++;
}
#else
#define kshim_alloc_reset() do { } while (0)
#define kshim_alloc_note(p, n) (p)
#define kshim_free_note(p) do { (void)(p); } while (0)
#endif
static inline void *kzalloc(size_t n, gfp_t f)
{
	(void)f;
	return kshim_alloc_note(calloc(1, n ? n : 1), n ? n : 1);
}
static inline void *kmalloc(size_t n, gfp_t f)
{
	(void)f;
	return kshim_alloc_note(malloc(n ? n : 1), n ? n : 1);
}
static inline void *kcalloc(size_t n, size_t s, gfp_t f)
{
	(void)f;
	return kshim_alloc_note(calloc(n ? n : 1, s ? s : 1),
				(n ? n : 1) * (s ? s : 1));
}
static inline void *kvzalloc(size_t n, gfp_t f)
{
	(void)f;
	return kshim_alloc_note(calloc(1, n ? n : 1), n ? n : 1);
}
static inline void *kvcalloc(size_t n, size_t s, gfp_t f)
{
	(void)f;
	return kshim_alloc_note(calloc(n ? n : 1, s ? s : 1),
				(n ? n : 1) * (s ? s : 1));
}
static inline void *kvmalloc_array(size_t n, size_t s, gfp_t f)
{
	(void)f;
	return kshim_alloc_note(calloc(n ? n : 1, s ? s : 1),
				(n ? n : 1) * (s ? s : 1));
}
static inline void kfree(const void *p) { kshim_free_note(p); free((void *)p); }
static inline void kvfree(const void *p) { kshim_free_note(p); free((void *)p); }
static inline size_t strscpy(char *d, const char *s, size_t n) { snprintf(d, n, "%s", s); return strlen(d); }
static inline unsigned long copy_from_user(void *to, const void *from, unsigned long n) { memcpy(to, from, n); return 0; }
static inline unsigned long copy_to_user(void *to, const void *from, unsigned long n) { memcpy(to, from, n); return 0; }

/* list ---------------------------------------------------------------------------------------- */
struct list_head { struct list_head *next, *prev; };
static inline void INIT_LIST_HEAD(struct list_head *l) { l->next = l; l->prev = l; }
static inline void __list_add(struct list_head *n, struct list_head *p, struct list_head *x)
{ x->prev = n; n->next = x; n->prev = p; p->next = n; }
static inline void list_add(struct list_head *n, struct list_head *h) { __list_add(n, h, h->next); }
static inline void list_add_tail(struct list_head *n, struct list_head *h) { __list_add(n, h->prev, h); }
static inline void list_del(struct list_head *e) { e->prev->next = e->next; e->next->prev = e->prev; e->next = e->prev = NULL; }
static inline void list_del_init(struct list_head *e) { e->prev->next = e->next; e->next->prev = e->prev; INIT_LIST_HEAD(e); }
static inline int list_empty(const struct list_head *h) { return h->next == h; }
static inline int list_is_last(const struct list_head *l, const struct list_head *h) { return l->next == h; }
static inline int list_is_first(const struct list_head *l, const struct list_head *h) { return l->prev == h; }
#define list_entry(p, t, m) container_of(p, t, m)
#define list_first_entry_or_null(h, t, m) (list_empty(h) ? NULL : list_entry((h)->next, t, m))
#define list_next_entry(p, m) list_entry((p)->m.next, __typeof__(*(p)), m)
#define list_prev_entry(p, m) list_entry((p)->m.prev, __typeof__(*(p)), m)
#define list_for_each_entry(p, h, m) \
	for (p = list_entry((h)->next, __typeof__(*p), m); &p->m != (h); p = list_entry(p->m.next, __typeof__(*p), m))
#define list_for_each_entry_safe(p, n, h, m) \
	for (p = list_entry((h)->next, __typeof__(*p), m), n = list_entry(p->m.next, __typeof__(*p), m); \
	     &p->m != (h); p = n, n = list_entry(n->m.next, __typeof__(*n), m))

/* sync ---------------------------------------------------------------------------------------- */
struct kref { int refcount; };
static inline void kref_init(struct kref *k) { k->refcount = 1; }
static inline void kref_get(struct kref *k) { k->refcount++; }
static inline int kref_put(struct kref *k, void (*rel)(struct kref *))
{ if (--k->refcount == 0) { rel(k); return 1; } return 0; }
#ifdef KSHIM_REAL_MUTEX
/* Opt-in (`-DKSHIM_REAL_MUTEX` before including a driver .c): real blocking mutex for threaded harnesses. */
#include <pthread.h>
struct mutex { pthread_mutex_t m; };
static volatile int kshim_mutex_contended; /* # of mutex_lock() calls that had to block */
static inline void mutex_init(struct mutex *m) { pthread_mutex_init(&m->m, NULL); }
static inline void mutex_lock(struct mutex *m)
{
	if (pthread_mutex_trylock(&m->m) != 0) {
		__atomic_add_fetch(&kshim_mutex_contended, 1, __ATOMIC_SEQ_CST);
		pthread_mutex_lock(&m->m);
	}
}
static inline void mutex_unlock(struct mutex *m) { pthread_mutex_unlock(&m->m); }
static inline void mutex_destroy(struct mutex *m) { pthread_mutex_destroy(&m->m); }
#else
struct mutex { int locked; };
static inline void mutex_init(struct mutex *m) { m->locked = 0; }
static inline void mutex_lock(struct mutex *m) { m->locked++; }
static inline void mutex_unlock(struct mutex *m) { m->locked--; }
static inline void mutex_destroy(struct mutex *m) { (void)m; }
#endif
#define DEFINE_MUTEX(n) struct mutex n
#define lockdep_assert_held(l) do { (void)(l); } while (0)
typedef struct { int dummy; } spinlock_t;
static inline void spin_lock_init(spinlock_t *l) { (void)l; }
#define spin_lock_irqsave(l, f) do { (void)(l); (f) = 0; } while (0)
#define spin_unlock_irqrestore(l, f) do { (void)(l); (void)(f); } while (0)
typedef struct { int counter; } atomic_t;
static inline int atomic_read(const atomic_t *a) { return a->counter; }
static inline void atomic_set(atomic_t *a, int v) { a->counter = v; }
static inline void atomic_inc(atomic_t *a) { a->counter++; }
static inline void atomic_or(int v, atomic_t *a) { a->counter |= v; }
static inline void atomic_andnot(int v, atomic_t *a) { a->counter &= ~v; }
typedef struct { s64 counter; } atomic64_t;
static inline s64 atomic64_read(const atomic64_t *a) { return a->counter; }
static inline void atomic64_set(atomic64_t *a, s64 v) { a->counter = v; }
static inline void atomic64_add(s64 v, atomic64_t *a) { a->counter += v; }
static inline void atomic64_inc(atomic64_t *a) { a->counter++; }
struct srcu_struct { int dummy; };
static inline int init_srcu_struct(struct srcu_struct *s) { (void)s; return 0; }
static inline void cleanup_srcu_struct(struct srcu_struct *s) { (void)s; }
static inline int srcu_read_lock(struct srcu_struct *s) { (void)s; return 0; }
static inline void srcu_read_unlock(struct srcu_struct *s, int i) { (void)s; (void)i; }
static inline void synchronize_srcu(struct srcu_struct *s) { (void)s; }
typedef struct { int dummy; } wait_queue_head_t;
static inline void init_waitqueue_head(wait_queue_head_t *w) { (void)w; }
#define wake_up_interruptible_all(w) ((void)(w))
#define wait_event_interruptible_timeout(wq, cond, to) ({ (void)&(wq); (void)(to); (long)((cond) ? 1 : 0); })
struct poll_table_struct { int dummy; };
#define poll_wait(f, w, p) do { (void)(f); (void)(w); (void)(p); } while (0)
extern unsigned long jiffies;
#define time_after_eq(a, b) ((long)((a) - (b)) >= 0)
static inline unsigned long msecs_to_jiffies(unsigned int ms) { return ms; }
typedef long long ktime_t;
static inline ktime_t ktime_get(void) { return 0; }
static inline long long ktime_to_us(ktime_t t) { return t; }
static unsigned long long kshim_time_ns __attribute__((unused));
static inline unsigned long long ktime_get_ns(void) { return kshim_time_ns; }

/* task identity ------------------------------------------------------------------------------- */
struct task_struct { int tgid; int pid; char comm[16]; };
static struct task_struct kshim_current_task __attribute__((unused));
#define current (&kshim_current_task)
static inline void get_task_comm(char *buf, struct task_struct *tsk)
{
	if (!buf)
		return;
	strscpy(buf, (tsk && tsk->comm[0]) ? tsk->comm : "kshim", 16);
}

/* idr (no-op stubs: lifecycle tests drive their own tables) ----------------------------------- */
struct idr { void *slots[64]; };
static inline void idr_init(struct idr *i) { memset(i, 0, sizeof(*i)); }
static inline void idr_destroy(struct idr *i) { (void)i; }
static inline int idr_alloc(struct idr *i, void *p, int s, int e, gfp_t f)
{ (void)e; (void)f; for (int k = s; k < 64; ++k) if (!i->slots[k]) { i->slots[k] = p; return k; } return -ENOMEM; }
static inline int idr_alloc_cyclic(struct idr *i, void *p, int s, int e, gfp_t f) { return idr_alloc(i, p, s, e, f); }
static inline void *idr_find(struct idr *i, unsigned long id) { return id < 64 ? i->slots[id] : NULL; }
static inline void *idr_remove(struct idr *i, unsigned long id) { void *p = i->slots[id]; i->slots[id] = NULL; return p; }

/* bitops -------------------------------------------------------------------------------------- */
#define DECLARE_BITMAP(n, bits) unsigned long n[((bits) + 63) / 64]
static inline int find_first_zero_bit(const unsigned long *a, unsigned long sz)
{ for (unsigned long i = 0; i < sz; ++i) if (!(a[i / 64] & (1UL << (i % 64)))) return (int)i; return (int)sz; }
static inline void set_bit(long n, unsigned long *a) { a[n / 64] |= 1UL << (n % 64); }
static inline void clear_bit(long n, unsigned long *a) { a[n / 64] &= ~(1UL << (n % 64)); }

/* mm / device / platform ---------------------------------------------------------------------- */
struct vm_operations_struct;
struct vm_area_struct {
	unsigned long vm_start, vm_end, vm_pgoff;
	unsigned long vm_page_prot;
	void *vm_private_data;
	const struct vm_operations_struct *vm_ops;
};
struct vm_operations_struct {
	void (*open)(struct vm_area_struct *);
	void (*close)(struct vm_area_struct *);
};
extern int remap_pfn_range(struct vm_area_struct *, unsigned long, unsigned long, unsigned long, unsigned long);
struct kobject { int dummy; };
struct device { struct kobject kobj; void *drvdata; const char *name; struct device_node *of_node; const struct attribute_group **groups_dummy; };
struct device_node { int dummy; };
struct attribute { const char *name; unsigned short mode; };
struct device_attribute {
	struct attribute attr;
	ssize_t (*show)(struct device *, struct device_attribute *, char *);
	ssize_t (*store)(struct device *, struct device_attribute *, const char *, size_t);
};
struct attribute_group { struct attribute **attrs; };
#define __ATTR_RO(n) { .attr = { .name = #n, .mode = 0444 }, .show = n##_show }
#define __ATTR_RW(n) { .attr = { .name = #n, .mode = 0644 }, .show = n##_show, .store = n##_store }
#define DEVICE_ATTR_RO(n) struct device_attribute dev_attr_##n = __ATTR_RO(n)
#define DEVICE_ATTR_RW(n) struct device_attribute dev_attr_##n = __ATTR_RW(n)
#define ATTRIBUTE_GROUPS(n) \
	static const struct attribute_group n##_group = { .attrs = n##_attrs }; \
	static const struct attribute_group *n##_groups[] = { &n##_group, NULL }
struct class { const struct attribute_group **dev_groups; };
extern struct class *class_create(const char *);
extern void class_destroy(struct class *);
extern struct device *device_create(struct class *, struct device *, dev_t, void *, const char *, ...);
extern void device_destroy(struct class *, dev_t);
extern struct device *get_device(struct device *);
extern void put_device(struct device *);
static inline void *dev_get_drvdata(const struct device *d) { return d->drvdata; }
extern int dev_info_k(struct device *, const char *, ...);
#define dev_info(d, ...) dev_info_k(d, __VA_ARGS__)
#define dev_warn(d, ...) dev_info_k(d, __VA_ARGS__)
#define dev_err(d, ...) dev_info_k(d, __VA_ARGS__)
#define dev_name(d) ((d)->name)
#define sysfs_emit(buf, ...) snprintf(buf, 4096, __VA_ARGS__)
extern int kstrtou64(const char *, unsigned int, u64 *);
#define MAJOR(d) ((d) >> 20)
#define MINOR(d) ((d) & 0xfffff)
#define MKDEV(ma, mi) (((ma) << 20) | (mi))
struct inode;
struct file;
struct file_operations {
	void *owner;
	int (*open)(struct inode *, struct file *);
	int (*release)(struct inode *, struct file *);
	long (*unlocked_ioctl)(struct file *, unsigned int, unsigned long);
	long (*compat_ioctl)(struct file *, unsigned int, unsigned long);
	int (*mmap)(struct file *, struct vm_area_struct *);
	__poll_t (*poll)(struct file *, struct poll_table_struct *);
	loff_t (*llseek)(struct file *, loff_t, int);
};
struct cdev { struct kobject kobj; const struct file_operations *ops; void *owner; };
struct inode { struct cdev *i_cdev; unsigned int minor; };
struct file { void *private_data; };
static inline unsigned int iminor(const struct inode *i) { return i->minor; }
extern struct cdev *cdev_alloc(void);
extern int cdev_add(struct cdev *, dev_t, unsigned);
extern void cdev_del(struct cdev *);
extern void kobject_put(struct kobject *);
extern int alloc_chrdev_region(dev_t *, unsigned, unsigned, const char *);
extern void unregister_chrdev_region(dev_t, unsigned);
extern loff_t noop_llseek(struct file *, loff_t, int);
extern long compat_ptr_ioctl(struct file *, unsigned int, unsigned long);
#define module_param(n, t, p)
#define MODULE_PARM_DESC(n, d)
#define MODULE_LICENSE(x)
#define MODULE_AUTHOR(x)
#define MODULE_DESCRIPTION(x)
#define MODULE_DEVICE_TABLE(a, b)
#define module_init(f) int (*init_##f##_k)(void) = f
#define module_exit(f) void (*exit_##f##_k)(void) = f
typedef unsigned long ulong;

/* seq_file / debugfs -------------------------------------------------------------------------- */
struct seq_file { void *private; };
struct dentry { int dummy; };
extern int seq_printf(struct seq_file *, const char *, ...);
extern struct dentry *debugfs_create_dir(const char *, struct dentry *);
extern void debugfs_remove_recursive(struct dentry *);
extern struct dentry *debugfs_create_file(const char *, unsigned short, struct dentry *, void *, const struct file_operations *);
#define DEFINE_SHOW_ATTRIBUTE(n) static const struct file_operations n##_fops = { 0 }

/* dma / io / OF / platform / pci / scatterlist / xarray / pages -------------------------------- */
#define VM_MAP 0u
#define PAGE_KERNEL 0u
struct page { u8 data[PAGE_SIZE]; };
extern struct page *alloc_page(gfp_t);
extern void __free_page(struct page *);
extern void *kmap_local_page(struct page *);
extern void kunmap_local(const void *);
extern void flush_dcache_page(struct page *);
extern void *vmap(struct page **, unsigned int, unsigned long, unsigned long);
extern void vunmap(const void *);
extern int vm_map_pages(struct vm_area_struct *, struct page **, unsigned long);

struct scatterlist {
	struct page  *page_link;
	unsigned int  offset;
	unsigned int  length;
	dma_addr_t    dma_address;
	unsigned int  dma_length;
	int           end;
};
struct sg_table {
	struct scatterlist *sgl;
	unsigned int        nents;
	unsigned int        orig_nents;
};
#define sg_dma_address(sg) ((sg)->dma_address)
#define sg_dma_len(sg)     ((sg)->dma_length)
static inline struct scatterlist *sg_next(struct scatterlist *sg)
{
	return (!sg || sg->end) ? NULL : (sg + 1);
}
#define for_each_sg(sglist, sg, nr, __i) \
	for (__i = 0, sg = (sglist); __i < (nr) && sg; __i++, sg = sg_next(sg))
#define for_each_sgtable_dma_sg(sgt, sg, i) \
	for_each_sg((sgt)->sgl, sg, (sgt)->nents, i)
extern int sg_alloc_table_from_pages(struct sg_table *, struct page **, unsigned int,
				     unsigned int, unsigned long, gfp_t);
extern void sg_free_table(struct sg_table *);

struct xarray { void *slots[4096]; };
static inline void xa_init(struct xarray *xa) { memset(xa, 0, sizeof(*xa)); }
static inline void xa_destroy(struct xarray *xa) { (void)xa; }
static inline void *xa_store(struct xarray *xa, unsigned long idx, void *entry, gfp_t gfp)
{
	(void)gfp;
	if (idx >= 4096)
		return ERR_PTR(-ENOMEM);
	void *old = xa->slots[idx];
	xa->slots[idx] = entry;
	return old;
}
static inline void *xa_load(struct xarray *xa, unsigned long idx)
{
	return (idx < 4096) ? xa->slots[idx] : NULL;
}
static inline void *xa_erase(struct xarray *xa, unsigned long idx)
{
	if (idx >= 4096)
		return NULL;
	void *old = xa->slots[idx];
	xa->slots[idx] = NULL;
	return old;
}
static inline bool xa_is_err(const void *p) { return IS_ERR(p); }
static inline int xa_err(const void *p) { return IS_ERR(p) ? (int)PTR_ERR(p) : 0; }
#define xa_for_each(xa, idx, entry) \
	for ((idx) = 0; (idx) < 4096; ++(idx)) \
		if (((entry) = (xa)->slots[idx]) != NULL)

struct completion { unsigned int done; };
static inline void init_completion(struct completion *c) { c->done = 0; }
static inline void reinit_completion(struct completion *c) { c->done = 0; }
static inline void complete(struct completion *c) { c->done++; }
extern unsigned long wait_for_completion_timeout(struct completion *, unsigned long);

#define wmb() do { __asm__ __volatile__("" ::: "memory"); } while (0)
#define dma_rmb() do { __asm__ __volatile__("" ::: "memory"); } while (0)
#define dma_wmb() do { __asm__ __volatile__("" ::: "memory"); } while (0)
static inline void udelay(unsigned long us) { (void)us; }
static inline void msleep(unsigned int ms) { (void)ms; }
static inline void usleep_range(unsigned long min, unsigned long max) { (void)min; (void)max; }

enum dma_data_direction { DMA_BIDIRECTIONAL, DMA_TO_DEVICE, DMA_FROM_DEVICE };
#define DMA_ATTR_SKIP_CPU_SYNC (1UL << 5)
#define DMA_BIT_MASK(n) (((n) == 64) ? ~0ULL : ((1ULL << (n)) - 1))
extern void *dma_alloc_coherent(struct device *, size_t, dma_addr_t *, gfp_t);
extern void dma_free_coherent(struct device *, size_t, void *, dma_addr_t);
extern int dma_mmap_coherent(struct device *, struct vm_area_struct *, void *, dma_addr_t, size_t);
extern void dma_sync_single_for_device(struct device *, dma_addr_t, size_t, enum dma_data_direction);
extern void dma_sync_single_for_cpu(struct device *, dma_addr_t, size_t, enum dma_data_direction);
extern void dma_sync_sg_for_device(struct device *, struct scatterlist *, int, enum dma_data_direction);
extern void dma_sync_sg_for_cpu(struct device *, struct scatterlist *, int, enum dma_data_direction);
extern int dma_map_sgtable(struct device *, struct sg_table *, enum dma_data_direction, unsigned long);
extern void dma_unmap_sgtable(struct device *, struct sg_table *, enum dma_data_direction, unsigned long);
static inline void dma_sync_sgtable_for_cpu(struct device *dev, struct sg_table *sgt, enum dma_data_direction dir)
{ dma_sync_sg_for_cpu(dev, sgt->sgl, (int)sgt->orig_nents, dir); }
static inline void dma_sync_sgtable_for_device(struct device *dev, struct sg_table *sgt, enum dma_data_direction dir)
{ dma_sync_sg_for_device(dev, sgt->sgl, (int)sgt->orig_nents, dir); }
extern int dma_set_mask_and_coherent(struct device *, u64);
extern u32 readl(const void __iomem *);
extern void writel(u32, void __iomem *);
extern u32 ioread32(const void __iomem *);
extern void iowrite32(u32, void __iomem *);
extern void *memremap(phys_addr_t, size_t, unsigned long);
extern void memunmap(void *);
#define MEMREMAP_WB 1
typedef int irqreturn_t;
#define IRQ_NONE 0
#define IRQ_HANDLED 1
extern int request_irq(unsigned int, irqreturn_t (*)(int, void *), unsigned long, const char *, void *);
extern void free_irq(unsigned int, void *);
extern int smp_call_k(void (*)(void *), void *);
#define on_each_cpu(f, i, w) (f(i))
struct resource { int dummy; };
struct reserved_mem { phys_addr_t base; phys_addr_t size; };
#define IORESOURCE_MEM 0x200
struct platform_device { struct device dev; };
struct of_device_id { char compatible[128]; };
struct platform_driver {
	int (*probe)(struct platform_device *);
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 11, 0)
	void (*remove)(struct platform_device *);
#else
	int (*remove)(struct platform_device *);
#endif
	struct { const char *name; const struct of_device_id *of_match_table; } driver;
};
extern int platform_driver_register(struct platform_driver *);
extern void platform_driver_unregister(struct platform_driver *);
#define PCI_VENDOR_ID_XILINX 0x10eeu
#define PCI_IRQ_MSI 2u
#define PCI_COMMAND 0x04
#define PCI_DEVICE(v, d) .vendor = (v), .device = (d)
struct pci_device_id { u32 vendor, device, subvendor, subdevice, class, class_mask; unsigned long driver_data; };
struct pci_dev { struct device dev; u16 vendor, device; };
struct pci_driver {
	const char *name;
	const struct pci_device_id *id_table;
	int (*probe)(struct pci_dev *, const struct pci_device_id *);
	void (*remove)(struct pci_dev *);
	void (*shutdown)(struct pci_dev *);
};
extern int pci_enable_device(struct pci_dev *);
extern void pci_disable_device(struct pci_dev *);
extern unsigned long pci_resource_flags(struct pci_dev *, int);
extern resource_size_t pci_resource_len(struct pci_dev *, int);
extern int pci_request_region(struct pci_dev *, int, const char *);
extern void pci_release_region(struct pci_dev *, int);
extern void pci_set_master(struct pci_dev *);
extern void pci_clear_master(struct pci_dev *);
extern int pci_read_config_word(const struct pci_dev *, int, u16 *);
extern void __iomem *pci_iomap(struct pci_dev *, int, unsigned long);
extern void pci_iounmap(struct pci_dev *, void __iomem *);
extern void pci_set_drvdata(struct pci_dev *, void *);
extern void *pci_get_drvdata(struct pci_dev *);
extern const char *pci_name(const struct pci_dev *);
extern int pci_device_is_present(struct pci_dev *);
extern int pci_alloc_irq_vectors(struct pci_dev *, unsigned int, unsigned int, unsigned int);
extern void pci_free_irq_vectors(struct pci_dev *);
extern int pci_irq_vector(struct pci_dev *, unsigned int);
extern int pci_register_driver(struct pci_driver *);
extern void pci_unregister_driver(struct pci_driver *);
extern void *platform_get_drvdata(const struct platform_device *);
extern void platform_set_drvdata(struct platform_device *, void *);
extern struct resource *platform_get_resource(struct platform_device *, unsigned, unsigned);
extern void *devm_ioremap_resource(struct device *, struct resource *);
extern int platform_get_irq_optional(struct platform_device *, unsigned);
extern struct device_node *of_parse_phandle(const struct device_node *, const char *, int);
extern struct reserved_mem *of_reserved_mem_lookup(struct device_node *);
extern void of_node_put(struct device_node *);
extern int of_device_is_compatible(const struct device_node *, const char *);
extern bool of_dma_is_coherent(struct device_node *);
extern int of_property_read_u64(const struct device_node *, const char *, u64 *);
extern struct device_node *of_get_parent(const struct device_node *);
extern const void *of_get_property(const struct device_node *, const char *, int *);
extern int of_n_addr_cells(struct device_node *);
extern int of_n_size_cells(struct device_node *);
#define be32_to_cpu(x) (x)

#endif /* KSHIM_H */
'''

GRAPH_HARNESS_C = r'''/* Host harness: exercises npu_graph.c's descriptor validator against the kernel shim. */
#include "npu_graph.c"

unsigned long jiffies;
void npu_file_put(struct npu_file *nf) { (void)nf; }

static int g_fail;
#define CHECK(name, cond) do { \
	if (cond) printf("PASS %s\n", name); \
	else { printf("FAIL %s\n", name); g_fail++; } } while (0)

#define ND_DTYPE_MASK ((1u << LITENPU_DTYPE_INT8) | (1u << LITENPU_DTYPE_UINT8) | \
		       (1u << LITENPU_DTYPE_INT4) | (1u << LITENPU_DTYPE_UINT4))

static struct npu_dev *mk_nd(u32 dma_b)
{
	struct npu_dev *nd = calloc(1, sizeof(*nd));
	nd->tile_m = 16u; nd->tile_n = 16u; nd->tile_k = 16u;
	nd->simd_k = 8u; nd->lanes_n = 8u;
	nd->dma_bytes = dma_b;
	nd->feature_mask_any = 0xFu;
	nd->dtype_mask = ND_DTYPE_MASK;
	nd->onchip_per_core_bytes = 0x10000ULL;
	return nd;
}

static u64 al(u64 v, u64 a) { return ((v + a - 1ULL) / a) * a; }

static u32 win_cfg(u32 kh, u32 kw, u32 sh, u32 sw, u32 dh, u32 dw, u32 aux)
{
	return litenpu_pack_window_cfg_word((u8)kh, (u8)kw, (u8)sh, (u8)sw,
					    (u8)dh, (u8)dw, (u8)aux);
}

static u32 w15_full(u32 in, u32 w, u32 epi, u32 out, u32 in2, u32 lut,
		    u32 irq_fence, u32 op_space, u32 opcode)
{
	return litenpu_pack_addr_space_cfg((u8)in, (u8)w, (u8)epi, (u8)out,
					   (u8)in2, (u8)lut, (u8)irq_fence,
					   (u8)op_space, (u8)opcode);
}

static u32 w15(u32 in, u32 w, u32 epi, u32 out, u32 in2, u32 lut)
{
	return w15_full(in, w, epi, out, in2, lut, 0u, 0u, 0u);
}

/* Distinct spaces per role so each span is observable in g->min_space_bytes[]. */
#define SP_RAW 0u
#define SP_W 1u
#define SP_ARENA 2u
#define SP_IN 3u
#define SP_OUT 4u
#define SP_EPI 5u
#define SP_IN2 6u
#define SP_ONCHIP 7u

static void base_desc(litenpu_hw_tile_desc_t *d, u32 op, u32 extra_flags)
{
	memset(d, 0, sizeof(*d));
	d->flags = litenpu_pack_flags_word(false, false, false, (u8)op,
					   LITENPU_DTYPE_INT8, LITENPU_DTYPE_INT8,
					   0u, LITENPU_DTYPE_INT8,
					   false, false, false, false) | extra_flags;
	d->addr_space_cfg = w15(SP_IN, SP_W, SP_EPI, SP_OUT, SP_IN2, SP_IN2);
	d->in_row_stride = 64u;
	d->out_row_stride = 64u;
	d->k_len = 16u;
}

static void parity_print(const char *name, const struct npu_dev *nd,
			 const litenpu_hw_tile_desc_t *d, int rc,
			 const struct npu_graph *g, u32 feats)
{
	u32 w[16];
	int i;

	memcpy(w, d, sizeof(w));
	printf("PARITY %s rc=%d feats=%u mask=%u min=%llu,%llu,%llu,%llu,%llu,%llu words=",
	       name, rc, feats, g->used_space_mask,
	       (unsigned long long)g->min_space_bytes[1],
	       (unsigned long long)g->min_space_bytes[2],
	       (unsigned long long)g->min_space_bytes[3],
	       (unsigned long long)g->min_space_bytes[4],
	       (unsigned long long)g->min_space_bytes[5],
	       (unsigned long long)g->min_space_bytes[6]);
	for (i = 0; i < 16; ++i)
		printf("%08x%s", w[i], i == 15 ? "" : ",");
	printf(" geom=%u,%u,%u,%u,%u,%u featmask=%u dtmask=%u onchip=%llu\n",
	       nd->tile_m, nd->tile_n, nd->tile_k, nd->simd_k, nd->lanes_n,
	       nd->dma_bytes, nd->feature_mask_any, nd->dtype_mask,
	       (unsigned long long)nd->onchip_per_core_bytes);
}

static int run_case(const char *name, struct npu_dev *nd,
		    const litenpu_hw_tile_desc_t *d, struct npu_graph *g)
{
	u32 feats = 0u;
	int rc;

	memset(g, 0, sizeof(*g));
	rc = npu_validate_and_account_desc(nd, g, d, &feats);
	parity_print(name, nd, d, rc, g, feats);
	return rc;
}

int main(int argc, char **argv)
{
	u32 dma_b = argc > 1 ? (u32)strtoul(argv[1], NULL, 0) : 16u;
	struct npu_dev *nd = mk_nd(dma_b);
	struct npu_graph *g = calloc(1, sizeof(*g));
	litenpu_hw_tile_desc_t d;
	u32 row_bytes = dma_b;
	u32 stream_stride = 4u * dma_b;
	u32 spatial_stride = (u32)al(16u, dma_b);
	u32 im2col_stride = (u32)al(48u, dma_b);
	u32 rc;
	char nm[128];

	/* --- generated evaluator policy: pseudo descriptors validated structurally -------- */
	base_desc(&d, LITENPU_HW_OP_GEMM, LITENPU_FLAG_ACCUM_OUT);
	litenpu_hw_desc_make_set_base(&d, (u8)LITENPU_SPACE_ARENA, 0x1000ULL, false);
	rc = run_case("op_set_base_desc_ok", nd, &d, g);
	CHECK("op_set_base_desc_ok", rc == 0);

	litenpu_hw_desc_make_nop_fence(&d, false);
	rc = run_case("op_nop_fence_desc_ok", nd, &d, g);
	CHECK("op_nop_fence_desc_ok", rc == 0);

	base_desc(&d, LITENPU_HW_OP_GEMM, LITENPU_FLAG_ACCUM_OUT);
	d.addr_space_cfg = w15_full(SP_IN, SP_W, SP_EPI, SP_OUT, SP_IN2, SP_IN2,
				    0u, 0u, 7u);
	rc = run_case("unknown_opcode_rejected", nd, &d, g);
	CHECK("unknown_opcode_rejected", rc == -EINVAL);

	/* --- spatial_im2col: c_blks * tk must fit in in_row_stride and full config -------- */
	nd->feature_mask_any = 0xFu;
	base_desc(&d, LITENPU_HW_OP_GEMM, LITENPU_FLAG_SPATIAL_IM2COL | LITENPU_FLAG_ACCUM_OUT);
	d.spatial_cfg = (4u << 16) | 4u;   /* in_h=4 in_w=4 */
	d.in2_base = 3u;                    /* c_blks=3 -> 48 B of tiles per pixel */
	d.in_row_stride = 32u;              /* < 48: RTL would DMA far past in_span */
	d.k_len = 48u;                      /* kh=kw=1, c_blks=3, tk=16 */
	d.window_cfg = win_cfg(1u, 1u, 1u, 1u, 1u, 1u, 0u);
	d.tile_coord = (2u << 16);          /* out_w=2, oh_start=0 */
	rc = run_case("im2col_cblks_x_tk_gt_stride", nd, &d, g);
	CHECK("im2col_c_blks_x_tk_gt_stride_rejected", rc == -EINVAL);
	d.in_row_stride = im2col_stride;
	rc = run_case("im2col_cblks_x_tk_eq_stride", nd, &d, g);
	CHECK("im2col_c_blks_x_tk_eq_stride_accepted",
	      rc == 0 && g->min_space_bytes[SP_IN] == 4ull * 4 * im2col_stride);
	d.in_row_stride = im2col_stride - 1u;
	rc = run_case("im2col_stride_just_below", nd, &d, g);
	CHECK("im2col_stride_just_below_rejected", rc == -EINVAL);
	d.in2_base = 0x10000u | 3u;         /* high half is ow_start, must not widen c_blks */
	d.in_row_stride = im2col_stride;
	rc = run_case("im2col_ow_start_ignored", nd, &d, g);
	CHECK("im2col_ow_start_ignored", rc == 0);

	/* Full-config spatial negatives. */
	d.in2_base = 3u;
	d.in_row_stride = im2col_stride + 1u;
	rc = run_case("spatial_stride_unaligned", nd, &d, g);
	CHECK("spatial_stride_dma_unaligned_rejected", rc == -EINVAL);
	d.in_row_stride = im2col_stride;
	d.k_len = 64u;
	rc = run_case("spatial_k_len_mismatch", nd, &d, g);
	CHECK("spatial_k_len_mismatch_rejected", rc == -EINVAL);
	d.k_len = 48u;
	d.tile_coord = 0u;
	rc = run_case("spatial_out_w_zero", nd, &d, g);
	CHECK("spatial_out_w_zero_rejected", rc == -EINVAL);
	d.tile_coord = (2u << 16);
	d.in2_base = (2u << 16) | 3u;       /* ow_start=2 >= out_w=2 */
	rc = run_case("spatial_ow_start_oob", nd, &d, g);
	CHECK("spatial_ow_start_oob_rejected", rc == -EINVAL);
	d.in2_base = 3u;
	d.window_cfg = win_cfg(1u, 1u, 1u, 1u, 1u, 1u, 1u);
	rc = run_case("spatial_aux_bit0", nd, &d, g);
	CHECK("spatial_aux_bit0_rejected", rc == -EINVAL);
	d.window_cfg = win_cfg(0u, 1u, 1u, 1u, 1u, 1u, 0u);
	rc = run_case("spatial_window_kh_zero", nd, &d, g);
	CHECK("spatial_window_kh_zero_rejected", rc == -EINVAL);

	/* --- GEMM epilogue is ALIGN(12*tn, dma_b) regardless of per_channel ------------------- */
	for (int pc = 0; pc < 2; ++pc) {
		base_desc(&d, LITENPU_HW_OP_GEMM,
			  LITENPU_FLAG_ACCUM_OUT | (pc ? LITENPU_FLAG_PER_CHANNEL : 0u));
		snprintf(nm, sizeof nm, "gemm_epi_pc%d", pc);
		rc = run_case(nm, nd, &d, g);
		snprintf(nm, sizeof nm, "gemm_epi_span_pc%d", pc);
		CHECK(nm, rc == 0 && g->min_space_bytes[SP_EPI] == al(12ull * nd->tile_n, dma_b));
	}

	/* --- DW_CONV / MAXPOOL / AVGPOOL ------------------------------------------------------ */
	{
		u32 ops[3] = { LITENPU_HW_OP_DW_CONV, LITENPU_HW_OP_MAXPOOL, LITENPU_HW_OP_AVGPOOL };
		for (int i = 0; i < 3; ++i) {
			base_desc(&d, ops[i], LITENPU_FLAG_ACCUM_OUT);
			d.spatial_cfg = (4u << 16) | 4u;
			d.window_cfg = win_cfg(3u, 3u, 1u, 1u, 1u, 1u, 0u);
			d.in_row_stride = spatial_stride;
			d.tile_coord = (2u << 16);
			snprintf(nm, sizeof nm, "spatial_op%u", ops[i]);
			rc = run_case(nm, nd, &d, g);
			snprintf(nm, sizeof nm, "spatial_op%u_epi_span", ops[i]);
			CHECK(nm, rc == 0 && g->min_space_bytes[SP_EPI] == al(12ull * nd->tile_n, dma_b));
		}
		/* MAXPOOL bypass skips the epilogue operand entirely. */
		base_desc(&d, LITENPU_HW_OP_MAXPOOL, LITENPU_FLAG_ACCUM_OUT);
		d.spatial_cfg = (4u << 16) | 4u;
		d.window_cfg = win_cfg(3u, 3u, 1u, 1u, 1u, 1u, LITENPU_SPATIAL_AUX_POOL_BYPASS);
		d.in_row_stride = spatial_stride;
		d.tile_coord = (2u << 16);
		rc = run_case("maxpool_bypass", nd, &d, g);
		CHECK("maxpool_bypass_skips_epi",
		      rc == 0 && g->min_space_bytes[SP_EPI] == 0 &&
		      (g->used_space_mask & (1u << SP_EPI)) == 0u);

		/* DW_CONV spatial config / DMA stride negatives. */
		base_desc(&d, LITENPU_HW_OP_DW_CONV, LITENPU_FLAG_ACCUM_OUT);
		d.spatial_cfg = (4u << 16) | 4u;
		d.window_cfg = win_cfg(3u, 3u, 1u, 1u, 1u, 1u, 2u);
		d.in_row_stride = spatial_stride;
		d.tile_coord = (2u << 16);
		rc = run_case("dw_aux_spatial_config", nd, &d, g);
		CHECK("dw_aux_spatial_config_rejected", rc == -EINVAL);
		d.window_cfg = win_cfg(3u, 3u, 1u, 1u, 1u, 1u, 0u);
		d.in_row_stride = spatial_stride + 1u;
		rc = run_case("dw_stride_unaligned", nd, &d, g);
		CHECK("dw_stride_dma_unaligned_rejected", rc == -EINVAL);
	}

	/* --- ELEMWISE ADD/MUL: ALIGN(24, dma_b), optional fused LUT extension ----------------- */
	{
		u32 ops[2] = { LITENPU_HW_OP_ELEMWISE_ADD, LITENPU_HW_OP_ELEMWISE_MUL };
		for (int i = 0; i < 2; ++i) {
			base_desc(&d, ops[i], 0u);
			d.spatial_cfg = 2u;
			d.k_len = row_bytes;
			d.in_row_stride = stream_stride;
			d.out_row_stride = stream_stride;
			d.in2_stride = stream_stride;
			snprintf(nm, sizeof nm, "elemwise_op%u", ops[i]);
			rc = run_case(nm, nd, &d, g);
			snprintf(nm, sizeof nm, "elemwise_op%u_epi_span", ops[i]);
			CHECK(nm, rc == 0 && g->min_space_bytes[SP_EPI] == al(24, dma_b));
		}
		base_desc(&d, LITENPU_HW_OP_ELEMWISE_ADD, LITENPU_FLAG_FUSED_LUT);
		d.spatial_cfg = 2u;
		d.k_len = row_bytes;
		d.in_row_stride = stream_stride;
		d.out_row_stride = stream_stride;
		d.in2_stride = stream_stride;
		rc = run_case("elemwise_fused_lut", nd, &d, g);
		CHECK("elemwise_fused_lut_epi_span",
		      rc == 0 && g->min_space_bytes[SP_EPI] == 320ull);
	}

	/* --- LUT_ACT and non-DMA-aligned row_bytes negative ----------------------------------- */
	base_desc(&d, LITENPU_HW_OP_LUT_ACT, 0u);
	d.spatial_cfg = 2u;
	d.k_len = row_bytes;
	d.in_row_stride = stream_stride;
	d.out_row_stride = stream_stride;
	d.in2_stride = 64u;
	rc = run_case("lut_act", nd, &d, g);
	CHECK("lut_act_ok", rc == 0 && g->min_space_bytes[SP_IN2] == 64ull + 256ull);
	d.k_len = row_bytes + 1u;
	rc = run_case("lut_act_unaligned", nd, &d, g);
	CHECK("lut_act_row_bytes_unaligned_rejected", rc == -EINVAL);

	/* --- BMM_DYN: per_channel==0 -> ALIGN(16), per_channel==1 -> ALIGN(12*tn) ------------ */
	for (int pc = 0; pc < 2; ++pc) {
		base_desc(&d, LITENPU_HW_OP_BMM_DYN,
			  LITENPU_FLAG_ACCUM_OUT | (pc ? LITENPU_FLAG_PER_CHANNEL : 0u));
		d.in2_stride = stream_stride;
		d.k_len = 16u;
		d.spatial_cfg = 0u;
		d.tile_coord = 5u;
		snprintf(nm, sizeof nm, "bmm_pc%d", pc);
		rc = run_case(nm, nd, &d, g);
		snprintf(nm, sizeof nm, "bmm_epi_span_pc%d", pc);
		CHECK(nm, rc == 0 && g->min_space_bytes[SP_EPI] ==
				     (pc ? al(12ull * nd->tile_n, dma_b) : al(16, dma_b)));
	}
	base_desc(&d, LITENPU_HW_OP_BMM_DYN,
		  LITENPU_FLAG_ACCUM_OUT | LITENPU_FLAG_MODIFIER);
	d.in2_stride = stream_stride;
	d.k_len = 16u;
	d.spatial_cfg = 0u;
	d.tile_coord = 5u;
	rc = run_case("bmm_modifier", nd, &d, g);
	CHECK("bmm_modifier_epi_span",
	      rc == 0 && g->min_space_bytes[SP_EPI] == al(16, dma_b));

	/* --- GATHER_ROWS: index words fetched in whole beats; DMA-aligned config -------------- */
	nd->feature_mask_any = 0xFu;
	base_desc(&d, LITENPU_HW_OP_DMA_2D_OP, 0u);
	d.window_cfg = win_cfg(0u, 0u, 1u, 1u, 1u, 1u, LITENPU_DMA_OP_GATHER_ROWS);
	d.spatial_cfg = 5u;     /* r_chunk = 5 -> 20 B of indices */
	d.tile_coord = 8u;      /* vocab_rows */
	d.k_len = row_bytes;
	d.in2_base = 0u;
	d.in_row_stride = stream_stride;
	d.out_row_stride = stream_stride;
	d.addr_space_cfg = w15(SP_IN, SP_W, SP_EPI, SP_OUT, SP_IN2, SP_IN2);
	rc = run_case("gather_rows", nd, &d, g);
	CHECK("gather_rows_index_span", rc == 0 && g->min_space_bytes[SP_IN2] == al(20, dma_b));
	d.in_row_stride = stream_stride + 1u;
	rc = run_case("gather_in_stride_unaligned", nd, &d, g);
	CHECK("gather_in_stride_unaligned_rejected", rc == -EINVAL);
	d.in_row_stride = stream_stride;
	d.out_row_stride = stream_stride + 1u;
	rc = run_case("gather_out_stride_unaligned", nd, &d, g);
	CHECK("gather_out_stride_unaligned_rejected", rc == -EINVAL);

	/* --- LAYERNORM / RMSNORM / ROW_SOFTMAX ------------------------------------------------ */
	{
		u32 ops[3] = { LITENPU_HW_OP_LAYERNORM, LITENPU_HW_OP_RMSNORM, LITENPU_HW_OP_ROW_SOFTMAX };
		for (int i = 0; i < 3; ++i) {
			for (int pc = 0; pc < 2; ++pc) {
				u64 recs = (ops[i] == LITENPU_HW_OP_ROW_SOFTMAX) ? 1 : (1 + (pc ? 3 : 1));
				base_desc(&d, ops[i], pc ? LITENPU_FLAG_PER_CHANNEL : 0u);
				d.spatial_cfg = (3u << 16) | 2u;   /* c_valid=3, r_chunk=2 */
				d.k_len = row_bytes;
				d.in_row_stride = stream_stride;
				d.out_row_stride = stream_stride;
				snprintf(nm, sizeof nm, "norm_op%u_pc%d", ops[i], pc);
				rc = run_case(nm, nd, &d, g);
				snprintf(nm, sizeof nm, "norm_op%u_pc%d_epi_span", ops[i], pc);
				CHECK(nm, rc == 0 && g->min_space_bytes[SP_EPI] == al(recs * 12, dma_b));
			}
		}
		/* Causal softmax positive and config negatives. */
		base_desc(&d, LITENPU_HW_OP_ROW_SOFTMAX, 0u);
		d.spatial_cfg = (3u << 16) | 2u;
		d.k_len = row_bytes;
		d.in_row_stride = stream_stride;
		d.out_row_stride = stream_stride;
		d.window_cfg = win_cfg(0u, 0u, 1u, 1u, 1u, 1u, 1u);
		d.tile_coord = 8u;
		rc = run_case("softmax_causal", nd, &d, g);
		CHECK("softmax_causal_ok",
		      rc == 0 && g->min_space_bytes[SP_EPI] == al(12, dma_b));

		base_desc(&d, LITENPU_HW_OP_LAYERNORM, 0u);
		d.spatial_cfg = (3u << 16) | 2u;
		d.k_len = row_bytes;
		d.in_row_stride = stream_stride;
		d.out_row_stride = stream_stride;
		d.window_cfg = win_cfg(0u, 1u, 1u, 1u, 1u, 1u, 1u);
		rc = run_case("layernorm_aux_nonzero", nd, &d, g);
		CHECK("layernorm_aux_nonzero_rejected", rc == -EINVAL);
		d.window_cfg = 0u;
		d.spatial_cfg = ((row_bytes + 1u) << 16) | 2u;
		rc = run_case("layernorm_c_valid_oob", nd, &d, g);
		CHECK("layernorm_c_valid_oob_rejected", rc == -EINVAL);
		d.spatial_cfg = (3u << 16) | 2u;
		d.k_len = row_bytes + 1u;
		rc = run_case("layernorm_row_unaligned", nd, &d, g);
		CHECK("layernorm_row_bytes_unaligned_rejected", rc == -EINVAL);
		d.k_len = row_bytes;
		d.in_row_stride = stream_stride + 1u;
		rc = run_case("layernorm_stride_unaligned", nd, &d, g);
		CHECK("layernorm_stride_unaligned_rejected", rc == -EINVAL);

		base_desc(&d, LITENPU_HW_OP_ROW_SOFTMAX, 0u);
		d.spatial_cfg = (3u << 16) | 2u;
		d.k_len = row_bytes;
		d.in_row_stride = stream_stride;
		d.out_row_stride = stream_stride;
		d.window_cfg = win_cfg(0u, 0u, 1u, 1u, 1u, 1u, 1u);
		d.tile_coord = 2u;   /* max_c_valid=2 < c_valid=3 */
		rc = run_case("softmax_causal_bad_geometry", nd, &d, g);
		CHECK("row_softmax_causal_geometry_rejected", rc == -EINVAL);

		base_desc(&d, LITENPU_HW_OP_ROW_SOFTMAX, 0u);
		d.spatial_cfg = ((row_bytes + 1u) << 16) | 2u;
		d.k_len = row_bytes;
		d.in_row_stride = stream_stride;
		d.out_row_stride = stream_stride;
		d.tile_coord = 0u;
		rc = run_case("softmax_noncausal_c_valid_oob", nd, &d, g);
		CHECK("row_softmax_noncausal_c_valid_rejected", rc == -EINVAL);
	}

	/* --- DMA_2D_OP COPY/FILL/RESIZE + resize pixel-bound negative -------------------------- */
	base_desc(&d, LITENPU_HW_OP_DMA_2D_OP, 0u);
	d.spatial_cfg = 2u;
	d.k_len = row_bytes;
	d.in_row_stride = stream_stride;
	d.out_row_stride = stream_stride;
	d.window_cfg = win_cfg(0u, 0u, 1u, 1u, 1u, 1u, LITENPU_DMA_OP_COPY_2D);
	rc = run_case("dma_copy_2d", nd, &d, g);
	CHECK("dma_copy_2d_ok",
	      rc == 0 && g->min_space_bytes[SP_IN] == 5ull * dma_b &&
	      g->min_space_bytes[SP_OUT] == 5ull * dma_b &&
	      g->used_space_mask == ((1u << SP_IN) | (1u << SP_OUT)));

	base_desc(&d, LITENPU_HW_OP_DMA_2D_OP, 0u);
	d.spatial_cfg = 2u;
	d.k_len = row_bytes;
	d.in_row_stride = stream_stride;
	d.out_row_stride = stream_stride;
	d.window_cfg = win_cfg(0u, 0u, 1u, 1u, 1u, 1u, LITENPU_DMA_OP_FILL_CONST);
	rc = run_case("dma_fill_const", nd, &d, g);
	CHECK("dma_fill_const_ok",
	      rc == 0 && g->min_space_bytes[SP_OUT] == 5ull * dma_b &&
	      g->used_space_mask == (1u << SP_OUT));

	base_desc(&d, LITENPU_HW_OP_DMA_2D_OP, 0u);
	d.spatial_cfg = (2u << 16) | 2u;
	d.k_len = row_bytes;
	d.in_row_stride = stream_stride;
	d.out_row_stride = stream_stride;
	d.window_cfg = win_cfg(0u, 0u, 2u, 2u, 1u, 1u, LITENPU_DMA_OP_RESIZE_NN);
	rc = run_case("dma_resize_nn", nd, &d, g);
	CHECK("dma_resize_nn_ok",
	      rc == 0 && g->min_space_bytes[SP_IN] == 6ull * dma_b &&
	      g->min_space_bytes[SP_OUT] == 16ull * dma_b);
	d.k_len = 1152u;   /* > max(tm*tk, RESIZE_MAX_PIXEL_BYTES=1024), divisible by 16/64/12 */
	rc = run_case("dma_resize_pixel_bound", nd, &d, g);
	CHECK("resize_pixel_bytes_bound_rejected", rc == -EINVAL);
	d.k_len = row_bytes;
	d.window_cfg = win_cfg(0u, 0u, 0u, 2u, 1u, 1u, LITENPU_DMA_OP_RESIZE_NN);
	rc = run_case("dma_resize_zero_scale", nd, &d, g);
	CHECK("resize_zero_scale_rejected", rc == -EINVAL);

	/* --- TRANSPOSE_2D with DMA-divisible geometry ----------------------------------------- */
	{
		u32 save_tm = nd->tile_m, save_tn = nd->tile_n, save_lanes = nd->lanes_n;
		nd->tile_m = dma_b;
		nd->tile_n = dma_b;
		nd->lanes_n = dma_b;
		base_desc(&d, LITENPU_HW_OP_TRANSPOSE_2D, 0u);
		d.in_row_stride = dma_b;
		d.out_row_stride = dma_b;
		d.k_len = 16u;
		d.tile_coord = 5u;
		rc = run_case("transpose_2d", nd, &d, g);
		CHECK("transpose_2d_ok",
		      rc == 0 && g->min_space_bytes[SP_IN] == (u64)dma_b * dma_b &&
		      g->min_space_bytes[SP_OUT] == 5ull * dma_b);
		d.tile_coord = 255u;
		rc = run_case("transpose_req_n_oob", nd, &d, g);
		CHECK("transpose_req_n_oob_rejected", rc == -EINVAL);
		nd->tile_m = save_tm;
		nd->tile_n = save_tn;
		nd->lanes_n = save_lanes;
	}

	/* --- W4A8 group-quant: k_len near UINT32_MAX must not wrap num_grps ------------------ */
	{
		u32 k_len = 0xFFFFFFF0u;                 /* multiple of tk=16 */
		u32 grp_sh = 4u;                         /* group_size = 16 << 4 = 256 */
		u64 tn = nd->tile_n, tk = nd->tile_k;
		u64 num_grps = ((u64)k_len + 255ull) / 256ull;
		u64 hdr_b = al(2 * tn, dma_b);
		u64 ktile_b = (tn * tk) >> 1;
		u64 expect = num_grps * hdr_b + (u64)(k_len / 16u) * ktile_b;

		base_desc(&d, LITENPU_HW_OP_GEMM, LITENPU_FLAG_MODIFIER);
		d.flags = lp_hwd_set_flags_w_dtype(d.flags, LITENPU_DTYPE_INT4);
		d.k_len = k_len;
		d.window_cfg = grp_sh << LITENPU_WIN_GRP_KT_SHIFT_OFF;
		rc = run_case("w4_group_huge_k", nd, &d, g);
		CHECK("w4_group_num_grps_no_u32_wrap", rc == 0 &&
		      g->min_space_bytes[SP_W] == expect && expect > 0xFFFFFFFFull);
	}

	/* --- W4A8 group-quant: k_len <= group_size => 1 group, and u64 align fallback -------- */
	{
		u64 big_aligned = lp_hwd_align_span(0x100000005ULL, 12u);

		CHECK("lp_hwd_align_span_u64_non_pow2", big_aligned == 0x100000008ULL);

		base_desc(&d, LITENPU_HW_OP_GEMM, LITENPU_FLAG_MODIFIER);
		d.flags = lp_hwd_set_flags_w_dtype(d.flags, LITENPU_DTYPE_INT4);
		d.k_len = 32u;
		d.window_cfg = 4u << LITENPU_WIN_GRP_KT_SHIFT_OFF; /* group_size=256 >= k_len=32 */
		rc = run_case("w4_group_small_k", nd, &d, g);
		CHECK("w4_group_k_le_groupsize", rc == 0 &&
		      g->min_space_bytes[SP_W] == al(2 * nd->tile_n, dma_b) +
		      (u64)(32u / 16u) * (((u64)nd->tile_n * nd->tile_k) >> 1));

		base_desc(&d, LITENPU_HW_OP_GEMM, 0u);
		d.flags = lp_hwd_set_flags_w_dtype(d.flags, LITENPU_DTYPE_INT4);
		d.k_len = 32u;
		rc = run_case("w4_no_group", nd, &d, g);
		CHECK("w4_no_group_weight_span", rc == 0 &&
		      g->min_space_bytes[SP_W] ==
		      (u64)(32u / 16u) * (((u64)nd->tile_n * nd->tile_k) >> 1));
	}

	/* --- Full-config geometry/dtype/feature negatives ------------------------------------- */
	base_desc(&d, LITENPU_HW_OP_GEMM, LITENPU_FLAG_ACCUM_OUT);
	nd->simd_k = 5u;
	rc = run_case("bad_geometry_simd", nd, &d, g);
	CHECK("bad_geometry_simd_rejected", rc == -EINVAL);
	nd->simd_k = 8u;
	nd->lanes_n = 3u;
	rc = run_case("bad_geometry_lanes", nd, &d, g);
	CHECK("bad_geometry_lanes_rejected", rc == -EINVAL);
	nd->lanes_n = 8u;
	nd->dtype_mask = (1u << LITENPU_DTYPE_UINT8);
	rc = run_case("bad_dtype_mask", nd, &d, g);
	CHECK("bad_dtype_mask_rejected", rc == -EINVAL);
	nd->dtype_mask = ND_DTYPE_MASK;

	/* Feature requirement failures (LOWBIT for W4, TRANSFORMER for transformer ops). */
	base_desc(&d, LITENPU_HW_OP_GEMM, LITENPU_FLAG_MODIFIER);
	d.flags = lp_hwd_set_flags_w_dtype(d.flags, LITENPU_DTYPE_INT4);
	d.k_len = 32u;
	nd->feature_mask_any = 0x7u;
	rc = run_case("bad_feature_lowbit", nd, &d, g);
	CHECK("bad_feature_lowbit_rejected", rc == -EINVAL);
	nd->feature_mask_any = 0xFu;
	base_desc(&d, LITENPU_HW_OP_BMM_DYN, LITENPU_FLAG_ACCUM_OUT);
	d.in2_stride = stream_stride;
	d.k_len = 16u;
	d.spatial_cfg = 0u;
	d.tile_coord = 5u;
	nd->feature_mask_any = 0x3u;
	rc = run_case("bad_feature_transformer", nd, &d, g);
	CHECK("bad_feature_transformer_rejected", rc == -EINVAL);
	nd->feature_mask_any = 0xFu;

	/* Structural negatives: m_valid > tm and reserved addr_space bits. */
	base_desc(&d, LITENPU_HW_OP_GEMM, LITENPU_FLAG_ACCUM_OUT);
	d.flags = lp_hwd_set_flags_m_valid(d.flags, 17u);
	rc = run_case("m_valid_gt_tm", nd, &d, g);
	CHECK("m_valid_gt_tm_rejected", rc == -EINVAL);
	base_desc(&d, LITENPU_HW_OP_GEMM, LITENPU_FLAG_ACCUM_OUT);
	d.addr_space_cfg |= (1u << 18);
	rc = run_case("reserved_space_bits", nd, &d, g);
	CHECK("tile_reserved_bits_rejected", rc == -EINVAL);

	/* --- ONCHIP accounting: success, offset overflow / zero capacity -> -EACCES ----------- */
	base_desc(&d, LITENPU_HW_OP_DMA_2D_OP, 0u);
	d.spatial_cfg = 2u;
	d.k_len = row_bytes;
	d.in_row_stride = stream_stride;
	d.out_row_stride = stream_stride;
	d.window_cfg = win_cfg(0u, 0u, 1u, 1u, 1u, 1u, LITENPU_DMA_OP_COPY_2D);
	d.addr_space_cfg = w15(SP_ONCHIP, SP_W, SP_EPI, SP_ONCHIP, SP_IN2, SP_IN2);
	rc = run_case("onchip_valid", nd, &d, g);
	CHECK("onchip_valid_ok", rc == 0 && g->used_space_mask == 0u);
	d.out_base = 0x10000u;
	rc = run_case("onchip_overflow", nd, &d, g);
	CHECK("onchip_overflow_eacces", rc == -EACCES);
	d.out_base = 0u;
	nd->onchip_per_core_bytes = 0ULL;
	rc = run_case("onchip_zero_capacity", nd, &d, g);
	CHECK("onchip_zero_capacity_eacces", rc == -EACCES);
	nd->onchip_per_core_bytes = 0x10000ULL;

	/* --- RAW space rejection -------------------------------------------------------------- */
	base_desc(&d, LITENPU_HW_OP_LAYERNORM, 0u);
	d.spatial_cfg = (3u << 16) | 2u;
	d.k_len = row_bytes;
	d.in_row_stride = stream_stride;
	d.out_row_stride = stream_stride;
	d.addr_space_cfg = w15(SP_RAW, SP_W, SP_EPI, SP_OUT, SP_IN2, SP_IN2);
	rc = run_case("raw_space", nd, &d, g);
	CHECK("raw_space_rejected", rc == -EINVAL);

	/* --- offset + span u64 overflow rejection --------------------------------------------- */
	{
		struct { u32 dma, tn, klen; } ov_tbl[] = {
			{ 16u, 0xaaaaaab0u, 0xfffffff8u },
			{ 64u, 0xaaaaaac0u, 0xffffffe0u },
			{ 12u, 0xaaaaaab4u, 0xfffffff2u },
		};
		u32 save_tm = nd->tile_m, save_tn = nd->tile_n, save_tk = nd->tile_k;
		u32 save_simd = nd->simd_k, save_lanes = nd->lanes_n;
		int found = 0;

		for (size_t i = 0; i < sizeof(ov_tbl) / sizeof(ov_tbl[0]); ++i) {
			if (ov_tbl[i].dma != dma_b)
				continue;
			found = 1;
			nd->tile_m = 16u;
			nd->tile_n = ov_tbl[i].tn;
			nd->tile_k = 2u;
			nd->simd_k = 1u;
			nd->lanes_n = dma_b;
			base_desc(&d, LITENPU_HW_OP_GEMM, LITENPU_FLAG_MODIFIER);
			d.flags = lp_hwd_set_flags_w_dtype(d.flags, LITENPU_DTYPE_INT4);
			d.k_len = ov_tbl[i].klen;
			d.window_cfg = 0u;
			d.weight_base = 0u;
			rc = run_case("offset_span_precondition", nd, &d, g);
			{
				u64 hdr = al(2ull * nd->tile_n, dma_b);
				u64 num_grps = 1ull + ((u64)ov_tbl[i].klen - 1ull) / 2ull;
				u64 ktile_b = ((u64)nd->tile_n * 2ull) >> 1;
				u64 exp_span = num_grps * hdr +
					       (u64)(ov_tbl[i].klen / 2u) * ktile_b;
				CHECK("offset_span_overflow_precondition_ok",
				      rc == 0 && g->min_space_bytes[SP_W] == exp_span &&
				      exp_span > 0xFFFFFFFF00000000ULL);
			}
			d.weight_base = 0xFFFFFFFFu;
			rc = run_case("offset_span_overflow", nd, &d, g);
			CHECK("offset_span_overflow_rejected", rc == -EINVAL);
			break;
		}
		CHECK("offset_span_overflow_geometry_known", found);
		nd->tile_m = save_tm;
		nd->tile_n = save_tn;
		nd->tile_k = save_tk;
		nd->simd_k = save_simd;
		nd->lanes_n = save_lanes;
	}

	/* --- Zero geometry fields fall back to generated defaults ----------------------------- */
	{
		struct npu_dev *nd0 = calloc(1, sizeof(*nd0));
		nd0->feature_mask_any = 0xFu;
		nd0->dtype_mask = ND_DTYPE_MASK;
		nd0->onchip_per_core_bytes = 0x10000ULL;
		base_desc(&d, LITENPU_HW_OP_GEMM, LITENPU_FLAG_ACCUM_OUT);
		rc = run_case("zero_geometry_defaults", nd0, &d, g);
		CHECK("zero_geometry_defaults_ok",
		      rc == 0 && g->min_space_bytes[SP_EPI] == al(12ull * 16u, 16u));
		free(nd0);
	}

	/* --- Generic wrapper accumulates features/mask/min across descriptors ---------------- */
	{
		u32 f2 = 0u;
		memset(g, 0, sizeof(*g));
		base_desc(&d, LITENPU_HW_OP_LUT_ACT, 0u);
		d.spatial_cfg = 2u;
		d.k_len = row_bytes;
		d.in_row_stride = stream_stride;
		d.out_row_stride = stream_stride;
		d.in2_stride = 64u;
		rc = npu_validate_and_account_desc(nd, g, &d, &f2);
		if (rc == 0) {
			base_desc(&d, LITENPU_HW_OP_LAYERNORM, 0u);
			d.spatial_cfg = (3u << 16) | 2u;
			d.k_len = row_bytes;
			d.in_row_stride = stream_stride;
			d.out_row_stride = stream_stride;
			rc = npu_validate_and_account_desc(nd, g, &d, &f2);
		}
		CHECK("multi_desc_feature_merge",
		      rc == 0 && f2 == (LITENPU_FEAT_POINTWISE | LITENPU_FEAT_TRANSFORMER) &&
		      (g->used_space_mask & (1u << SP_IN)) != 0u &&
		      (g->used_space_mask & (1u << SP_EPI)) != 0u);
	}

	free(g);
	free(nd);
	printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
	return g_fail ? 1 : 0;
}
'''

QUEUE_HARNESS_C = r'''/* Host harness: fence lifetime + batch-submit error unwinding in npu_queue.c (kernel shim). */
#include "npu_queue.c"
#include "litenpu_internal.h"

unsigned long jiffies;

/* ---- event log: ordering of HW waits vs BO reference drops --------------------------------- */
enum { EV_WAIT = 1, EV_BO_PUT = 2, EV_SUBMIT = 3 };
static int g_ev[4096];
static int g_nev;
static void ev(int e) { if (g_nev < 4096) g_ev[g_nev++] = e; }

static int g_fail;
#define CHECK(name, cond) do { \
	if (cond) printf("PASS %s\n", name); \
	else { printf("FAIL %s\n", name); g_fail++; } } while (0)

/* ---- stubs for everything npu_queue.c links against ---------------------------------------- */
static int g_files_released;
static void file_release(struct kref *r) { (void)r; g_files_released++; }
void npu_file_put(struct npu_file *nf) { if (nf) kref_put(&nf->refcount, file_release); }

static int g_bo_live;
void npu_bo_get(struct npu_bo *bo) { if (bo) { kref_get(&bo->refcount); g_bo_live++; } }
static void bo_rel(struct kref *r) { (void)r; }
void npu_bo_put(struct npu_bo *bo) { if (bo) { ev(EV_BO_PUT); g_bo_live--; kref_put(&bo->refcount, bo_rel); } }
static struct npu_bo g_bo;
struct npu_bo *npu_bo_lookup_get(struct npu_file *nf, u32 handle, int *err_out)
{
	(void)nf; (void)handle;
	g_bo.size = 4096; g_bo.dev_addr = 0x1000;
	kref_get(&g_bo.refcount); g_bo_live++;
	*err_out = 0;
	return &g_bo;
}
static struct npu_graph g_graph;
void npu_graph_put(struct npu_graph *g) { (void)g; }
struct npu_graph *npu_graph_lookup_get(struct npu_file *nf, u32 h, int *e) { (void)nf; (void)h; *e = 0; return &g_graph; }

static int g_submit_budget;          /* number of litenpu_submit_graph calls that succeed */
static u64 g_next_job = 1;
static int g_waits;
int litenpu_submit_graph(litenpu_device_t *d, const litenpu_cmd_graph_t *g, const litenpu_binding_table_t *bt,
			 const litenpu_submit_opts_t *o, litenpu_fence_t *out)
{
	(void)d; (void)g; (void)bt; (void)o;
	if (g_submit_budget-- <= 0)
		return LITENPU_ERR_BUSY;
	memset(out, 0, sizeof(*out));
	out->job_id = g_next_job++;
	ev(EV_SUBMIT);
	return LITENPU_OK;
}
static int g_poll_rc = LITENPU_POLL_DONE;
int litenpu_wait(litenpu_device_t *d, litenpu_fence_t f, uint32_t t) { (void)d; (void)f; (void)t; g_waits++; ev(EV_WAIT); return LITENPU_OK; }
int litenpu_poll(litenpu_device_t *d, litenpu_fence_t f) { (void)d; (void)f; return g_poll_rc; }

/* Any other external symbol npu_queue.c references is satisfied below if the linker asks. */
void npu_init_backend_ops(struct npu_dev *nd) { (void)nd; }
void npu_init_platform_hooks(litenpu_platform_hooks_t *h) { (void)h; }
void litenpu_device_cfg_init_default(litenpu_device_cfg_t *c) { memset(c, 0, sizeof(*c)); }
int litenpu_open_with_backend(const litenpu_backend_ops_t *o, void *b, bool t, const litenpu_device_cfg_t *c, litenpu_device_t **d)
{ (void)o; (void)b; (void)t; (void)c; (void)d; return LITENPU_ERR_BACKEND; }
void litenpu_close(litenpu_device_t *d) { (void)d; }
int litenpu_get_device_info(litenpu_device_t *d, litenpu_device_info_t *i) { (void)d; (void)i; return LITENPU_ERR_BACKEND; }
int litenpu_get_hw_info(litenpu_device_t *d, litenpu_hw_info_t *o) { (void)d; (void)o; return LITENPU_ERR_BACKEND; }
int litenpu_get_device_stats(litenpu_device_t *d, litenpu_device_stats_t *s) { (void)d; (void)s; return LITENPU_ERR_BACKEND; }
int litenpu_sched_reset_core_locked(litenpu_device_t *d, uint32_t c, bool w, int32_t e, uint32_t f, bool h)
{ (void)d; (void)c; (void)w; (void)e; (void)f; (void)h; return 0; }

/* P7.S2 narrow scheduler lifecycle API stubs (harness has no scheduler job slots/backend ops). */
uint32_t litenpu_get_num_cores(const litenpu_device_t *d) { return d ? d->num_cores : 0u; }
int litenpu_get_core_caps(const litenpu_device_t *d, uint32_t c, litenpu_core_caps_t *o)
{
	if (!d || !o || c >= d->num_cores)
		return LITENPU_ERR_INVALID_ARG;
	*o = d->cores[c].caps;
	return LITENPU_OK;
}
uint32_t litenpu_sched_default_timeout_ms(const litenpu_device_t *d)
{
	return d ? d->default_timeout_ms : 0u;
}
int litenpu_sched_watchdog_poll(litenpu_device_t *d, uint32_t cid, bool *reset_out)
{
	litenpu_core_state_t *core;
	u64 now_us;
	u64 stall_thresh_us;
	u32 cur_rptr;
	u32 cur_perf;

	if (!d || !reset_out)
		return LITENPU_ERR_NULL_PTR;
	*reset_out = false;
	if (cid >= d->num_cores)
		return LITENPU_ERR_INVALID_ARG;
	if (!d->ops || !d->ops->reg_read32 || !d->ops->now_us)
		return LITENPU_ERR_BACKEND;
	litenpu_dev_lock(d);
	core = &d->cores[cid];
	if (core->active_jobs == 0u) {
		litenpu_dev_unlock(d);
		return LITENPU_OK;
	}
	cur_rptr = d->ops->reg_read32(d->bctx, cid, LITENPU_REG_CMDQ_RPTR);
	cur_perf = d->ops->reg_read32(d->bctx, cid, LITENPU_REG_PERF_CYCLES);
	now_us = d->ops->now_us(d->bctx);
	if (cur_rptr != core->wd_last_rptr || cur_perf != core->wd_last_perf_cyc) {
		core->wd_last_rptr = cur_rptr;
		core->wd_last_perf_cyc = cur_perf;
		core->wd_last_progress_us = now_us;
		litenpu_dev_unlock(d);
		return LITENPU_OK;
	}
	stall_thresh_us = (d->watchdog_stall_ms > 0u) ?
		((u64)d->watchdog_stall_ms * 1000ULL) :
		((u64)d->default_timeout_ms * 1000ULL);
	if (stall_thresh_us == 0ULL)
		stall_thresh_us = 5000000ULL;
	if (now_us > core->wd_last_progress_us &&
	    (now_us - core->wd_last_progress_us) >= stall_thresh_us) {
		core->stats.dma_timeout_count += 1u;
		core->stats.last_err_idx = cur_rptr;
		core->stats.last_cmdq_status = d->ops->reg_read32(
			d->bctx, cid, LITENPU_REG_CMDQ_STATUS);
		(void)litenpu_sched_reset_core_locked(
			d, cid, true, LITENPU_ERR_HAL_TIMEOUT, cur_rptr, true);
		*reset_out = true;
	}
	litenpu_dev_unlock(d);
	return LITENPU_OK;
}
int litenpu_sched_release_begin(litenpu_device_t *d)
{
	if (!d)
		return LITENPU_ERR_NULL_PTR;
	litenpu_dev_lock(d);
	return LITENPU_OK;
}
void litenpu_sched_release_fence_locked(litenpu_device_t *d, const litenpu_fence_t *f,
					uint32_t *dirty_mask)
{
	(void)d; (void)f; (void)dirty_mask;
	/* No scheduler job slots exist in this harness: unknown pending fences are ignored. */
}
void litenpu_sched_release_finish(litenpu_device_t *d, uint32_t dirty_mask)
{
	u32 c;

	if (!d)
		return;
	for (c = 0u; c < d->num_cores; ++c) {
		if (dirty_mask & (1u << c))
			(void)litenpu_sched_reset_core_locked(
				d, c, false, LITENPU_ERR_CORE_RESET, 0u, false);
	}
	litenpu_dev_unlock(d);
}

static int g_irq_surprise_ff;
static int g_irq_always_pending;
static int g_irq_reg_reads;
static int g_irq_reg_writes;
static int g_finish_cpu_calls;
static int g_finish_cpu_err;

static u32 reg_read(struct npu_dev *nd, u32 c, u32 o)
{
	(void)nd; (void)c;
	if (o == LITENPU_REG_IRQ_STATUS) {
		g_irq_reg_reads++;
		if (g_irq_surprise_ff)
			return 0xFFFFFFFFu;
		if (g_irq_always_pending)
			return LITENPU_IRQ_FENCE_DONE;
	}
	return 0;
}
static void reg_write(struct npu_dev *nd, u32 c, u32 o, u32 v)
{
	(void)nd; (void)c; (void)v;
	if (o == LITENPU_REG_IRQ_STATUS)
		g_irq_reg_writes++;
}
static int mock_finish_for_cpu(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{
	(void)nd; (void)bo; (void)off; (void)len; (void)dir;
	g_finish_cpu_calls++;
	return g_finish_cpu_err;
}
static const struct npu_transport_ops g_tr = {
	.name           = "t",
	.reg_read32     = reg_read,
	.reg_write32    = reg_write,
	.finish_for_cpu = mock_finish_for_cpu,
};

static struct npu_dev *mk_nd(struct npu_file **nf_out)
{
	struct npu_dev *nd = calloc(1, sizeof(*nd));
	struct npu_file *nf = calloc(1, sizeof(*nf));
	litenpu_device_t *ldev = calloc(1, sizeof(*ldev));

	nd->transport = &g_tr;
	nd->num_cores = 1;
	nd->ldev = ldev;
	mutex_init(&nd->obj_lock);
	idr_init(&nd->fence_idr);
	kref_init(&nf->refcount);
	nf->nd = nd;
	INIT_LIST_HEAD(&nf->bo_list);
	INIT_LIST_HEAD(&nf->graph_list);
	INIT_LIST_HEAD(&nf->fence_list);
	*nf_out = nf;
	return nd;
}

static int idr_count(struct npu_dev *nd)
{
	int n = 0;
	for (int i = 0; i < 64; ++i) if (nd->fence_idr.slots[i]) n++;
	return n;
}

static void mk_batch(struct npu_ioc_submit *subs, int n)
{
	static struct npu_space_binding bind;
	bind.space_id = 1; bind.bo_handle = 1; bind.offset = 0; bind.flags = NPU_BIND_READ | NPU_BIND_WRITE;
	for (int i = 0; i < n; ++i) {
		memset(&subs[i], 0, sizeof(subs[i]));
		subs[i].graph_handle = 1;
		subs[i].num_bindings = 1;
		subs[i].bindings_ptr = (uintptr_t)&bind;
		subs[i].repeat = 2;       /* 2 HW fences per submit */
	}
}

static long do_batch(struct npu_file *nf, int n, int budget, u32 flags, int with_out, u32 *outs, u32 *group)
{
	struct npu_ioc_submit subs[8];
	struct npu_ioc_submit_batch ioc;
	long rc;

	mk_batch(subs, n);
	memset(&ioc, 0, sizeof(ioc));
	ioc.submits_ptr = (uintptr_t)subs;
	ioc.num_submits = n;
	ioc.flags = flags;
	ioc.fences_out_ptr = with_out ? (uintptr_t)outs : 0;
	g_submit_budget = budget; g_nev = 0; g_waits = 0;
	rc = npu_ioctl_submit_batch(nf, (unsigned long)&ioc);
	if (group) *group = ioc.group_fence;
	return rc;
}

/* BO reference drops that happen before the first HW wait (i.e. while submitted jobs are live). */
static int bo_puts_before_first_wait(void)
{
	int n = 0;
	for (int i = 0; i < g_nev; ++i) {
		if (g_ev[i] == EV_WAIT) break;
		if (g_ev[i] == EV_BO_PUT) n++;
	}
	return n;
}

int main(void)
{
	struct npu_file *nf;
	struct npu_dev *nd = mk_nd(&nf);
	u32 outs[8], group = 0;
	long rc;

	/* Stub graph declares one used bindable space so queue syncs have an exact minimal span. */
	g_graph.used_space_mask = 1u << 1;
	g_graph.min_space_bytes[1] = 64ULL;

	/* 1. Concurrent-waiter fence lifetime: exactly one unregister wins, one free. */
	{
		struct npu_fence_entry *fe = npu_fence_entry_alloc(nd);
		struct npu_fence_entry *a, *b;
		int err = 0;
		u32 id;

		CHECK("fence_alloc_items", npu_fence_alloc_items(fe, 3) == 0 && fe->num_hw_fences == 3);
		CHECK("fence_register", npu_register_fence_entry(nf, fe) == 0 && fe->fence_id != 0);
		id = fe->fence_id;
		npu_fence_put(fe);                         /* creator ref */
		a = npu_fence_lookup_get(nf, id, &err);    /* waiter A */
		b = npu_fence_lookup_get(nf, id, &err);    /* waiter B */
		CHECK("two_waiters_same_entry", a && a == b);
		CHECK("waiter_A_wins_unregister", npu_fence_unregister(nf, a) == true);
		CHECK("waiter_B_unregister_returns_false", npu_fence_unregister(nf, b) == false);
		CHECK("lookup_after_unregister_enoent", npu_fence_lookup_get(nf, id, &err) == NULL && err == -ENOENT);
		npu_fence_put(a);                          /* registration ref (winner) */
		npu_fence_put(a);                          /* waiter A */
		npu_fence_put(b);                          /* waiter B -> frees */
		CHECK("fence_owner_file_ref_balanced", nf->refcount.refcount == 1);
	}

	/* 2. Batch: submit #3 fails after 2 submits -> all earlier HW fences drained before BO puts. */
	rc = do_batch(nf, 3, 4 /* 2 submits x repeat 2 */, 0, 0, outs, &group);
	CHECK("batch_midloop_failure_returns_error", rc == -EBUSY);
	CHECK("batch_midloop_all_submitted_waited", g_waits == 4);
	/* only the not-yet-submitted 3rd submit may drop its (single) BO ref before the drain */
	CHECK("batch_midloop_wait_before_bo_put", bo_puts_before_first_wait() <= 1);
	CHECK("batch_midloop_no_registered_fences", idr_count(nd) == 0 && list_empty(&nf->fence_list));
	CHECK("batch_midloop_no_bo_leak", g_bo_live == 0);

	/* 3. Group-fence registration failure after all submits succeeded. */
	nf->closing = true;                                   /* register_fence_entry -> -EBADF */
	rc = do_batch(nf, 2, 100, 0, 0, outs, &group);
	CHECK("batch_group_reg_failure_returns_ebadf", rc == -EBADF);
	CHECK("batch_group_reg_failure_all_waited", g_waits == 4);
	CHECK("batch_group_reg_failure_wait_before_bo_put", bo_puts_before_first_wait() == 0);
	CHECK("batch_group_reg_failure_no_leak", g_bo_live == 0 && idr_count(nd) == 0);
	nf->closing = false;

	/* 4. Success, per-submit fences only: no group fence allocated/registered. */
	rc = do_batch(nf, 2, 100, 0, 1, outs, &group);
	CHECK("batch_sub_only_ok", rc == 0 && group == 0);
	CHECK("batch_sub_only_two_entries", idr_count(nd) == 2 && outs[0] && outs[1] && outs[0] != outs[1]);
	npu_queue_release_file(nf);
	CHECK("release_file_frees_all", idr_count(nd) == 0 && list_empty(&nf->fence_list) && g_bo_live == 0);
	CHECK("release_file_file_ref_balanced", nf->refcount.refcount == 1);

	/* 5. Per-submit + explicit group fence. */
	rc = do_batch(nf, 2, 100, NPU_BATCH_GROUP_FENCE, 1, outs, &group);
	CHECK("batch_sub_and_group_ok", rc == 0 && group != 0 && idr_count(nd) == 3);
	npu_queue_release_file(nf);
	CHECK("batch_sub_and_group_cleanup", idr_count(nd) == 0 && g_bo_live == 0);

	/* 5b. UAPI v3 batch flags: removed SPREAD/unknown reject before any BO/submit side effects. */
	rc = do_batch(nf, 2, 100, NPU_BATCH_SPREAD_REMOVED, 1, outs, &group);
	CHECK("batch_spread_removed_eopnotsupp", rc == -EOPNOTSUPP);
	CHECK("batch_spread_removed_no_side_effects",
	      g_nev == 0 && g_waits == 0 && g_bo_live == 0 && idr_count(nd) == 0 &&
	      list_empty(&nf->fence_list));
	rc = do_batch(nf, 2, 100, NPU_BATCH_GROUP_FENCE | NPU_BATCH_SPREAD_REMOVED, 1, outs, &group);
	CHECK("batch_group_fence_with_spread_eopnotsupp",
	      rc == -EOPNOTSUPP && g_nev == 0 && g_bo_live == 0 && idr_count(nd) == 0);
	rc = do_batch(nf, 2, 100, (1u << 5), 1, outs, &group);
	CHECK("batch_unknown_flag_einval",
	      rc == -EINVAL && g_nev == 0 && g_bo_live == 0 && idr_count(nd) == 0);
	rc = do_batch(nf, 2, 100, (1u << 5) | NPU_BATCH_SPREAD_REMOVED, 1, outs, &group);
	CHECK("batch_unknown_precedence_einval",
	      rc == -EINVAL && g_nev == 0 && g_bo_live == 0 && idr_count(nd) == 0);

	/* 6. Group fence only (no fences_out): single registered entry, no BO leak after release. */
	rc = do_batch(nf, 2, 100, 0, 0, outs, &group);
	CHECK("batch_group_only_ok", rc == 0 && group != 0 && idr_count(nd) == 1);
	npu_queue_release_file(nf);
	CHECK("batch_group_only_cleanup", idr_count(nd) == 0 && g_bo_live == 0);

	/* 6b. Explicit GROUP_FENCE without fences_out: same sole group fence handle. */
	rc = do_batch(nf, 2, 100, NPU_BATCH_GROUP_FENCE, 0, outs, &group);
	CHECK("batch_group_fence_no_out_ok", rc == 0 && group != 0 && idr_count(nd) == 1);
	npu_queue_release_file(nf);
	CHECK("batch_group_fence_no_out_cleanup", idr_count(nd) == 0 && g_bo_live == 0);

	/* 7. Wait ioctl twice on the same fence (sequential stand-in for racing waiters). */
	{
		struct npu_ioc_wait w;
		struct npu_ioc_submit sub[1];
		struct npu_ioc_submit_batch ioc;
		u32 fid;

		mk_batch(sub, 1);
		sub[0].repeat = 1;
		memset(&ioc, 0, sizeof(ioc));
		ioc.submits_ptr = (uintptr_t)sub; ioc.num_submits = 1;
		g_submit_budget = 10;
		rc = npu_ioctl_submit_batch(nf, (unsigned long)&ioc);
		fid = ioc.group_fence;
		CHECK("wait_setup", rc == 0 && fid != 0);
		memset(&w, 0, sizeof(w)); w.fence_id = fid; w.timeout_ms = 10;
		nd->ldev->default_timeout_ms = 100;
		rc = npu_ioctl_wait(nf, (unsigned long)&w);
		CHECK("wait_first_ok", rc == 0 && idr_count(nd) == 0);
		rc = npu_ioctl_wait(nf, (unsigned long)&w);
		CHECK("wait_second_enoent", rc == -ENOENT);
	}
	/* 8. Surprise-removal guard in npu_core_handle_irq() (0xFFFFFFFF + 16-iter bound). */
	{
		int seq_before = atomic_read(&nd->irq_seq);

		atomic_set(&nd->irq_pending_mask, 0);
		g_irq_surprise_ff = 1;
		g_irq_always_pending = 0;
		g_irq_reg_reads = 0;
		g_irq_reg_writes = 0;
		npu_core_handle_irq(nd, 0u);
		CHECK("irq_surprise_ff_immediate_bailout",
		      g_irq_reg_reads == 1 && g_irq_reg_writes == 0 &&
		      atomic_read(&nd->irq_pending_mask) == 0 &&
		      atomic_read(&nd->irq_seq) == seq_before);

		g_irq_surprise_ff = 0;
		g_irq_always_pending = 1;
		g_irq_reg_reads = 0;
		g_irq_reg_writes = 0;
		npu_core_handle_irq(nd, 0u);
		CHECK("irq_bounded_16_iters",
		      g_irq_reg_reads == 16 && g_irq_reg_writes == 16 &&
		      atomic_read(&nd->irq_pending_mask) == 1 &&
		      atomic_read(&nd->irq_seq) == seq_before + 1);
		g_irq_always_pending = 0;
	}

	/* 9. C2H finish_for_cpu error propagation and skip-on-HW-error in npu_ioctl_wait(). */
	{
		struct npu_ioc_wait w;
		struct npu_ioc_submit sub[1];
		struct npu_ioc_submit_batch ioc;
		struct npu_fence_entry *fe_a;
		struct npu_fence_entry *fe_b;
		int err = 0;
		u32 fid;

		mk_batch(sub, 1);
		sub[0].repeat = 1;
		memset(&ioc, 0, sizeof(ioc));
		ioc.submits_ptr = (uintptr_t)sub; ioc.num_submits = 1;
		g_submit_budget = 10;
		g_poll_rc = LITENPU_POLL_DONE;
		rc = npu_ioctl_submit_batch(nf, (unsigned long)&ioc);
		fid = ioc.group_fence;
		CHECK("c2h_err_setup", rc == 0 && fid != 0);

		/* Hold extra waiter ref so second waiter still finds fe before unregister. */
		fe_a = npu_fence_lookup_get(nf, fid, &err);
		fe_b = npu_fence_lookup_get(nf, fid, &err);
		CHECK("c2h_err_two_waiters_lookup", fe_a && fe_a == fe_b);

		g_finish_cpu_calls = 0;
		g_finish_cpu_err = -EIO;
		memset(&w, 0, sizeof(w)); w.fence_id = fid; w.timeout_ms = 10;
		rc = npu_ioctl_wait(nf, (unsigned long)&w);
		CHECK("c2h_err_propagated_waiter_a",
		      rc == -EIO && w.status == -EIO && g_finish_cpu_calls == 1);

		/* Re-insert fe_b into idr/file_list (without double-taking nf->ref) to test second waiter. */
		{
			int rid;
			mutex_lock(&nd->obj_lock);
			rid = idr_alloc_cyclic(&nd->fence_idr, fe_b, 1, INT_MAX, GFP_KERNEL);
			if (rid > 0) {
				fe_b->fence_id = (u32)rid;
				list_add_tail(&fe_b->file_node, &nf->fence_list);
				kref_get(&fe_b->refcount);
			}
			mutex_unlock(&nd->obj_lock);
			CHECK("c2h_err_reregister_waiter_b", rid > 0);
		}
		g_finish_cpu_err = 0;
		memset(&w, 0, sizeof(w)); w.fence_id = fe_b->fence_id; w.timeout_ms = 10;
		rc = npu_ioctl_wait(nf, (unsigned long)&w);
		CHECK("c2h_err_second_waiter_sees_cached_err",
		      rc == -EIO && w.status == -EIO && g_finish_cpu_calls == 1);
		npu_fence_put(fe_a);
		npu_fence_put(fe_b);

		/* HW poll failure must skip finish_for_cpu and report HW error. */
		g_submit_budget = 10;
		rc = npu_ioctl_submit_batch(nf, (unsigned long)&ioc);
		fid = ioc.group_fence;
		g_poll_rc = LITENPU_ERR_HAL_TIMEOUT;
		g_finish_cpu_calls = 0;
		g_finish_cpu_err = -EIO;
		memset(&w, 0, sizeof(w)); w.fence_id = fid; w.timeout_ms = 10;
		rc = npu_ioctl_wait(nf, (unsigned long)&w);
		CHECK("c2h_skipped_on_hw_error",
		      rc == -ETIMEDOUT && w.status == -ETIMEDOUT && g_finish_cpu_calls == 0);
		g_poll_rc = LITENPU_POLL_DONE;
		g_finish_cpu_err = 0;
	}

	CHECK("final_bo_balance", g_bo_live == 0);
	CHECK("final_file_ref_balance", nf->refcount.refcount == 1);

	free(nd->ldev); free(nd); free(nf);
	printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
	return g_fail ? 1 : 0;
}
'''

KMEM_OPS_HARNESS_C = r'''/* Host harness: npu_kmem_alloc/free + npu_bops_mem_sync64 + dev_release under ASAN+UBSAN. */
#include "npu_mem.c"
#include "npu_ops.c"

unsigned long jiffies;
void npu_file_put(struct npu_file *nf) { (void)nf; }
int remap_pfn_range(struct vm_area_struct *v, unsigned long a, unsigned long p, unsigned long s, unsigned long prot)
{ (void)v; (void)a; (void)p; (void)s; (void)prot; return -EOPNOTSUPP; }

/* Stubs required by npu_ops.c (common scheduler/bo symbols not exercised here). */
void litenpu_device_cfg_init_default(litenpu_device_cfg_t *c) { memset(c, 0, sizeof(*c)); }
int litenpu_open_with_backend(const litenpu_backend_ops_t *o, void *b, bool t, const litenpu_device_cfg_t *c, litenpu_device_t **d)
{ (void)o; (void)b; (void)t; (void)c; (void)d; return LITENPU_ERR_BACKEND; }
void litenpu_close(litenpu_device_t *d) { (void)d; }
int litenpu_get_device_info(litenpu_device_t *d, litenpu_device_info_t *i) { (void)d; (void)i; return LITENPU_ERR_BACKEND; }
int litenpu_get_hw_info(litenpu_device_t *d, litenpu_hw_info_t *o) { (void)d; (void)o; return LITENPU_ERR_BACKEND; }
int litenpu_get_device_stats(litenpu_device_t *d, litenpu_device_stats_t *s) { (void)d; (void)s; return LITENPU_ERR_BACKEND; }
bool npu_core_cycles_guarded_reg_write(struct npu_dev *nd, u32 core_id,
				       u32 offset, u32 val)
{ (void)nd; (void)core_id; (void)offset; (void)val; return false; }

static int g_fail;
#define CHECK(name, cond) do { \
	if (cond) printf("PASS %s\n", name); \
	else { printf("FAIL %s\n", name); g_fail++; } } while (0)

static u8 g_ring_staging[8192];
static int g_bo_alloc_calls;
static int g_bo_free_calls;
static int g_prep_calls;
static int g_finish_calls;
static u32 g_last_alloc_flags;
static u64 g_last_alloc_pool_off;
static struct npu_bo g_last_sync_bo;
static u64 g_last_sync_off;
static u64 g_last_sync_len;
static u32 g_last_sync_dir;
static struct npu_bo g_last_free_bo;

static int mock_pcie_bo_alloc(struct npu_dev *nd, struct npu_bo *bo)
{
	(void)nd;
	g_bo_alloc_calls++;
	g_last_alloc_flags = bo->flags;
	g_last_alloc_pool_off = bo->pool_off;
	bo->dev_addr     = 0xDEAD0000ULL;
	bo->phys_addr    = 0xDEAD0000ULL;
	bo->kvaddr       = g_ring_staging;
	bo->dma_handle   = (dma_addr_t)0xABCD1234ULL;
	bo->is_dma_alloc = true;
	return 0;
}

static void mock_pcie_bo_free(struct npu_dev *nd, struct npu_bo *bo)
{
	(void)nd;
	g_bo_free_calls++;
	g_last_free_bo = *bo;
}

static int mock_pcie_prep(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{
	(void)nd;
	g_prep_calls++;
	g_last_sync_bo  = *bo;
	g_last_sync_off = off;
	g_last_sync_len = len;
	g_last_sync_dir = dir;
	return 0;
}

static int mock_pcie_finish(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{
	(void)nd;
	g_finish_calls++;
	g_last_sync_bo  = *bo;
	g_last_sync_off = off;
	g_last_sync_len = len;
	g_last_sync_dir = dir;
	return 0;
}

static const struct npu_transport_ops g_pcie_tr = {
	.name            = "mock-pcie",
	.bo_alloc        = mock_pcie_bo_alloc,
	.bo_free         = mock_pcie_bo_free,
	.prep_for_device = mock_pcie_prep,
	.finish_for_cpu  = mock_pcie_finish,
};

int main(void)
{
	struct npu_dev *nd = calloc(1, sizeof(*nd));
	litenpu_dev_addr_t daddr = LITENPU_DEV_ADDR_INVALID;
	void *hptr = NULL;
	u8 fallback_buf[64];
	int rc;

	/* Simulate discrete PCIe VRAM: NPU_MEM_KIND_VRAM, pool_vaddr=NULL, device_local=true */
	nd->pool_phys_base      = 0x10000000ULL;
	nd->pool_size           = 0x00100000ULL;
	nd->pool_vaddr          = NULL;
	npu_mem_backend_init_kind(nd, NPU_MEM_KIND_VRAM, false, true, NULL);
	nd->transport           = &g_pcie_tr;

	CHECK("pool_init_ok", npu_pool_init(nd) == 0);
	npu_init_backend_ops(nd);

	/* 1. mem_alloc64 -> npu_kmem_alloc must call transport->bo_alloc with NPU_BO_FLAG_RING_HINT */
	rc = nd->backend_ops.mem_alloc64(nd, 4096ULL, 64ULL, &daddr, &hptr);
	CHECK("kmem_alloc_calls_bo_alloc",
	      rc == LITENPU_OK && g_bo_alloc_calls == 1 &&
	      g_last_alloc_flags == (NPU_BO_FLAG_HOST_RW | NPU_BO_FLAG_RING_HINT) &&
	      g_last_alloc_pool_off == 64ULL &&
	      daddr == 0xDEAD0000ULL && hptr == g_ring_staging);

	/* 2. Sub-range TO_DEV sync must pass the real enclosing BO snapshot + offset */
	rc = nd->backend_ops.mem_sync64(nd, daddr + 256ULL, g_ring_staging + 256,
					512ULL, LITENPU_SYNC_TO_DEV);
	CHECK("kmem_subrange_sync_to_dev_passes_real_bo_and_off",
	      rc == LITENPU_OK && g_prep_calls == 1 &&
	      g_last_sync_bo.dev_addr == 0xDEAD0000ULL &&
	      g_last_sync_bo.kvaddr == g_ring_staging &&
	      g_last_sync_bo.dma_handle == (dma_addr_t)0xABCD1234ULL &&
	      g_last_sync_bo.flags == (NPU_BO_FLAG_HOST_RW | NPU_BO_FLAG_RING_HINT) &&
	      g_last_sync_off == 256ULL && g_last_sync_len == 512ULL);

	/* 3. Sub-range FROM_DEV sync must also pass the real enclosing BO + offset */
	rc = nd->backend_ops.mem_sync64(nd, daddr + 512ULL, g_ring_staging + 512,
					128ULL, LITENPU_SYNC_FROM_DEV);
	CHECK("kmem_subrange_sync_from_dev_passes_real_bo_and_off",
	      rc == LITENPU_OK && g_finish_calls == 1 &&
	      g_last_sync_bo.dev_addr == 0xDEAD0000ULL &&
	      g_last_sync_bo.dma_handle == (dma_addr_t)0xABCD1234ULL &&
	      g_last_sync_off == 512ULL && g_last_sync_len == 128ULL);

	/* 4. Untracked address falls back cleanly to tmp_bo with off = 0 */
	rc = nd->backend_ops.mem_sync64(nd, 0xCAFE0000ULL, fallback_buf,
					64ULL, LITENPU_SYNC_TO_DEV);
	CHECK("kmem_untracked_fallback_off0",
	      rc == LITENPU_OK && g_prep_calls == 2 &&
	      g_last_sync_bo.dev_addr == 0xCAFE0000ULL &&
	      g_last_sync_bo.kvaddr == fallback_buf &&
	      g_last_sync_off == 0ULL && g_last_sync_len == 64ULL);

	/* 5. mem_free64 -> npu_kmem_free must call transport->bo_free with real BO */
	nd->backend_ops.mem_free64(nd, daddr, hptr, 4096ULL);
	CHECK("kmem_free_calls_bo_free",
	      g_bo_free_calls == 1 &&
	      g_last_free_bo.dev_addr == 0xDEAD0000ULL &&
	      g_last_free_bo.dma_handle == (dma_addr_t)0xABCD1234ULL &&
	      g_last_free_bo.flags == (NPU_BO_FLAG_HOST_RW | NPU_BO_FLAG_RING_HINT));

	npu_pool_destroy(nd);
	free(nd);
	printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
	return g_fail ? 1 : 0;
}
'''

MAIN_RELEASE_HARNESS_C = r'''/* Host harness: npu_dev_release invokes transport->dev_release on final npu_dev_put. */
#include "npu_main.c"

unsigned long jiffies;
static int g_fail;
#define CHECK(name, cond) do { \
	if (cond) printf("PASS %s\n", name); \
	else { printf("FAIL %s\n", name); g_fail++; } } while (0)

/* Kernel API & sibling-unit stubs needed by npu_main.c */
struct class *class_create(const char *n) { (void)n; return NULL; }
void class_destroy(struct class *c) { (void)c; }
struct device *device_create(struct class *c, struct device *p, dev_t d, void *drv, const char *fmt, ...)
{ (void)c; (void)p; (void)d; (void)drv; (void)fmt; return NULL; }
void device_destroy(struct class *c, dev_t d) { (void)c; (void)d; }
static int g_put_device_calls;
struct device *get_device(struct device *d) { return d; }
void put_device(struct device *d) { (void)d; g_put_device_calls++; }
int dev_info_k(struct device *d, const char *f, ...) { (void)d; (void)f; return 0; }
int kstrtou64(const char *s, unsigned int b, u64 *r) { (void)s; (void)b; *r = 0; return 0; }
struct cdev *cdev_alloc(void) { return NULL; }
int cdev_add(struct cdev *c, dev_t d, unsigned n) { (void)c; (void)d; (void)n; return 0; }
void cdev_del(struct cdev *c) { (void)c; }
void kobject_put(struct kobject *k) { (void)k; }
int alloc_chrdev_region(dev_t *d, unsigned f, unsigned c, const char *n) { (void)d; (void)f; (void)c; (void)n; return 0; }
void unregister_chrdev_region(dev_t d, unsigned c) { (void)d; (void)c; }
loff_t noop_llseek(struct file *f, loff_t o, int w) { (void)f; (void)o; (void)w; return 0; }
long compat_ptr_ioctl(struct file *f, unsigned int c, unsigned long a) { (void)f; (void)c; (void)a; return 0; }
int seq_printf(struct seq_file *m, const char *f, ...) { (void)m; (void)f; return 0; }
struct dentry *debugfs_create_dir(const char *n, struct dentry *p) { (void)n; (void)p; return NULL; }
void debugfs_remove_recursive(struct dentry *d) { (void)d; }
struct dentry *debugfs_create_file(const char *n, unsigned short m, struct dentry *p, void *d, const struct file_operations *f)
{ (void)n; (void)m; (void)p; (void)d; (void)f; return NULL; }

int npu_pool_init(struct npu_dev *nd) { (void)nd; return 0; }
static int g_pool_destroy_calls;
void npu_pool_destroy(struct npu_dev *nd) { (void)nd; g_pool_destroy_calls++; }
long npu_ioctl_bo_create(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_bo_create_v4(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0x410; }
long npu_ioctl_bo_destroy(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_bo_map(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_bo_sync(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_bo_sync_v4(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0x413; }
long npu_ioctl_bo_import_dmabuf(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0x414; }
long npu_ioctl_bo_export_dmabuf(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0x415; }
long npu_ioctl_bo_write(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0x416; }
long npu_ioctl_bo_read(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0x417; }
long npu_ioctl_bo_query(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0x418; }
long npu_ioctl_bo_import_userptr(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0x419; }
int npu_bo_mmap(struct file *f, struct vm_area_struct *v) { (void)f; (void)v; return 0; }
void npu_mem_release_file(struct npu_file *nf) { (void)nf; }
long npu_ioctl_graph_create(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_graph_create_v2(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_graph_destroy(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
void npu_graph_release_file(struct npu_file *nf) { (void)nf; }
int npu_queue_init(struct npu_dev *nd) { (void)nd; return 0; }
void npu_queue_shutdown(struct npu_dev *nd) { (void)nd; }
long npu_ioctl_query_device(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_query_hw_info(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_query_stats(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_query_telemetry(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_query_clients(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_submit(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_submit_batch(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_wait(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
__poll_t npu_queue_poll(struct file *f, struct poll_table_struct *w) { (void)f; (void)w; return 0; }
void npu_queue_release_file(struct npu_file *nf) { (void)nf; }
int litenpu_get_device_stats(litenpu_device_t *d, litenpu_device_stats_t *s) { (void)d; (void)s; return LITENPU_ERR_BACKEND; }

static int g_dev_release_calls;
static void *g_released_bus_priv;
static void mock_dev_release(struct npu_dev *nd)
{
	g_dev_release_calls++;
	g_released_bus_priv = nd->bus_priv;
	/* Must run BEFORE put_device() and AFTER npu_pool_destroy() when core_inited was true. */
	CHECK("dev_release_ordering", g_pool_destroy_calls == 1 && g_put_device_calls == 0);
	free(nd->bus_priv);
	nd->bus_priv = NULL;
}

static const struct npu_transport_ops g_rel_tr = {
	.name        = "mock-rel",
	.dev_release = mock_dev_release,
};

int main(void)
{
	struct device parent_dev;
	struct npu_dev *nd;
	void *priv;

	memset(&parent_dev, 0, sizeof(parent_dev));
	nd = npu_dev_alloc(&parent_dev);
	CHECK("dev_alloc_ok", nd != NULL);

	priv = malloc(64);
	nd->transport   = &g_rel_tr;
	nd->bus_priv    = priv;
	nd->core_inited = true;
	mutex_init(&nd->obj_lock);
	idr_init(&nd->bo_idr);
	idr_init(&nd->graph_idr);
	idr_init(&nd->fence_idr);

	{
		struct npu_file fake_nf;
		memset(&fake_nf, 0, sizeof(fake_nf));
		fake_nf.nd = nd;
		CHECK("dispatch_bo_create_v4", npu_ioctl_dispatch(&fake_nf, NPU_IOC_BO_CREATE, 0UL) == 0x410);
		CHECK("dispatch_bo_sync_v4", npu_ioctl_dispatch(&fake_nf, NPU_IOC_BO_SYNC, 0UL) == 0x413);
		CHECK("dispatch_bo_import_dmabuf",
		      npu_ioctl_dispatch(&fake_nf, NPU_IOC_BO_IMPORT_DMABUF, 0UL) == 0x414);
		CHECK("dispatch_bo_export_dmabuf",
		      npu_ioctl_dispatch(&fake_nf, NPU_IOC_BO_EXPORT_DMABUF, 0UL) == 0x415);
		CHECK("dispatch_bo_write", npu_ioctl_dispatch(&fake_nf, NPU_IOC_BO_WRITE, 0UL) == 0x416);
		CHECK("dispatch_bo_read", npu_ioctl_dispatch(&fake_nf, NPU_IOC_BO_READ, 0UL) == 0x417);
		CHECK("dispatch_bo_query", npu_ioctl_dispatch(&fake_nf, NPU_IOC_BO_QUERY, 0UL) == 0x418);
		CHECK("dispatch_bo_import_userptr",
		      npu_ioctl_dispatch(&fake_nf, NPU_IOC_BO_IMPORT_USERPTR, 0UL) == 0x419);
		CHECK("dispatch_unknown_enotty",
		      npu_ioctl_dispatch(&fake_nf, _IO(NPU_IOC_MAGIC, 0x7F), 0UL) == -ENOTTY);
	}

	npu_dev_put(nd);
	CHECK("dev_release_invoked_once",
	      g_dev_release_calls == 1 && g_released_bus_priv == priv && g_put_device_calls == 1);

	printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
	return g_fail ? 1 : 0;
}
'''

UAPI_V4_BO_HARNESS_C = r'''/* Host harness: real npu_mem.c + npu_ops.c + npu_main.c UAPI v4 BO semantics under ASAN+UBSAN. */
#include "npu_mem.c"
#include "npu_ops.c"
#include "npu_main.c"

unsigned long jiffies;
static int g_fail;
#define CHECK(name, cond) do { \
	if (cond) printf("PASS %s\n", name); \
	else { printf("FAIL %s line %d\n", name, __LINE__); g_fail++; } } while (0)

/* Kernel API & sibling-unit stubs needed by npu_mem.c / npu_ops.c / npu_main.c */
struct class *class_create(const char *n) { (void)n; return NULL; }
void class_destroy(struct class *c) { (void)c; }
struct device *device_create(struct class *c, struct device *p, dev_t d, void *drv, const char *fmt, ...)
{ (void)c; (void)p; (void)d; (void)drv; (void)fmt; return NULL; }
void device_destroy(struct class *c, dev_t d) { (void)c; (void)d; }
struct device *get_device(struct device *d) { return d; }
void put_device(struct device *d) { (void)d; }
int dev_info_k(struct device *d, const char *f, ...) { (void)d; (void)f; return 0; }
int kstrtou64(const char *s, unsigned int b, u64 *r) { (void)s; (void)b; *r = 0; return 0; }
struct cdev *cdev_alloc(void) { return NULL; }
int cdev_add(struct cdev *c, dev_t d, unsigned n) { (void)c; (void)d; (void)n; return 0; }
void cdev_del(struct cdev *c) { (void)c; }
void kobject_put(struct kobject *k) { (void)k; }
int alloc_chrdev_region(dev_t *d, unsigned f, unsigned c, const char *n) { (void)d; (void)f; (void)c; (void)n; return 0; }
void unregister_chrdev_region(dev_t d, unsigned c) { (void)d; (void)c; }
loff_t noop_llseek(struct file *f, loff_t o, int w) { (void)f; (void)o; (void)w; return 0; }
long compat_ptr_ioctl(struct file *f, unsigned int c, unsigned long a) { (void)f; (void)c; (void)a; return 0; }
int seq_printf(struct seq_file *m, const char *f, ...) { (void)m; (void)f; return 0; }
struct dentry *debugfs_create_dir(const char *n, struct dentry *p) { (void)n; (void)p; return NULL; }
void debugfs_remove_recursive(struct dentry *d) { (void)d; }
struct dentry *debugfs_create_file(const char *n, unsigned short m, struct dentry *p, void *d, const struct file_operations *f)
{ (void)n; (void)m; (void)p; (void)d; (void)f; return NULL; }
int remap_pfn_range(struct vm_area_struct *v, unsigned long a, unsigned long p, unsigned long s, unsigned long prot)
{ (void)v; (void)a; (void)p; (void)s; (void)prot; return 0; }

long npu_ioctl_graph_create(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_graph_create_v2(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_graph_destroy(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
void npu_graph_release_file(struct npu_file *nf) { (void)nf; }
int npu_queue_init(struct npu_dev *nd) { (void)nd; return 0; }
void npu_queue_shutdown(struct npu_dev *nd) { (void)nd; }
long npu_ioctl_query_device(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_query_hw_info(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_query_stats(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_query_telemetry(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_query_clients(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_submit(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_submit_batch(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
long npu_ioctl_wait(struct npu_file *nf, unsigned long a) { (void)nf; (void)a; return 0; }
__poll_t npu_queue_poll(struct file *f, struct poll_table_struct *w) { (void)f; (void)w; return 0; }
void npu_queue_release_file(struct npu_file *nf) { (void)nf; }
int litenpu_get_device_stats(litenpu_device_t *d, litenpu_device_stats_t *s) { (void)d; (void)s; return LITENPU_ERR_BACKEND; }
bool npu_core_cycles_guarded_reg_write(struct npu_dev *nd, u32 core_id, u32 offset, u32 val)
{ (void)nd; (void)core_id; (void)offset; (void)val; return false; }

static int g_prep_calls;
static int g_finish_calls;
static int g_write_hook_calls;
static int g_read_hook_calls;
static int g_userptr_hook_calls;
static u64 g_last_rw_off;
static u64 g_last_rw_size;
static const void *g_last_rw_uptr;
static u32 g_last_userptr_flags;
static u32 g_last_userptr_usage;

/* Canary values placed on internal BO fields to prove BO_QUERY never leaks them. */
#define CANARY_PHYS 0xDEADCAFE11223344ULL
#define CANARY_DEV  0xBEEFFEED55667788ULL
#define CANARY_DMA  0xCAFEBABE99AABBCCULL

static int v4_bo_alloc(struct npu_dev *nd, struct npu_bo *bo)
{
	(void)nd;
	bo->phys_addr  = CANARY_PHYS;
	bo->dev_addr   = CANARY_DEV;
	bo->dma_handle = (dma_addr_t)CANARY_DMA;
	bo->kvaddr     = (bo->flags & NPU_BO_FLAG_DEVICE_ONLY) ? NULL : calloc(1, (size_t)bo->alloc_size);
	bo->pool_off   = 0x12340000ULL;
	return 0;
}

static void v4_bo_free(struct npu_dev *nd, struct npu_bo *bo)
{
	(void)nd;
	free(bo->kvaddr);
	bo->kvaddr = NULL;
}

static int v4_prep(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{
	(void)nd; (void)bo; (void)off; (void)len; (void)dir;
	g_prep_calls++;
	return 0;
}

static int v4_finish(struct npu_dev *nd, struct npu_bo *bo, u64 off, u64 len, u32 dir)
{
	(void)nd; (void)bo; (void)off; (void)len; (void)dir;
	g_finish_calls++;
	return 0;
}

static int v4_write_from_user(struct npu_dev *nd, struct npu_bo *bo,
			      u64 bo_offset, const void __user *user_ptr, u64 size)
{
	(void)nd; (void)bo;
	g_write_hook_calls++;
	g_last_rw_off = bo_offset;
	g_last_rw_size = size;
	g_last_rw_uptr = user_ptr;
	return 0;
}

static int v4_read_to_user(struct npu_dev *nd, struct npu_bo *bo,
			   u64 bo_offset, void __user *user_ptr, u64 size)
{
	(void)nd; (void)bo;
	g_read_hook_calls++;
	g_last_rw_off = bo_offset;
	g_last_rw_size = size;
	g_last_rw_uptr = user_ptr;
	return 0;
}

static int v4_import_userptr(struct npu_dev *nd, struct npu_file *nf,
			     const struct npu_ioc_bo_import_userptr *req, u32 *handle_out)
{
	(void)nd; (void)nf;
	g_userptr_hook_calls++;
	g_last_userptr_flags = req->flags;
	g_last_userptr_usage = req->usage;
	*handle_out = 77u;
	return 0;
}

static const struct npu_transport_ops g_tr_null_hooks = {
	.name            = "mock-v4-null",
	.bo_alloc        = v4_bo_alloc,
	.bo_free         = v4_bo_free,
	.prep_for_device = v4_prep,
	.finish_for_cpu  = v4_finish,
};

static const struct npu_transport_ops g_tr_wired_hooks = {
	.name               = "mock-v4-wired",
	.bo_alloc           = v4_bo_alloc,
	.bo_free            = v4_bo_free,
	.prep_for_device    = v4_prep,
	.finish_for_cpu     = v4_finish,
	.bo_write_from_user = v4_write_from_user,
	.bo_read_to_user    = v4_read_to_user,
	.bo_import_userptr  = v4_import_userptr,
};

static struct npu_file *mk_file(struct npu_dev *nd)
{
	struct npu_file *nf = calloc(1, sizeof(*nf));
	kref_init(&nf->refcount);
	kref_get(&nd->refcount);
	nf->nd = nd;
	INIT_LIST_HEAD(&nf->file_node);
	INIT_LIST_HEAD(&nf->bo_list);
	INIT_LIST_HEAD(&nf->graph_list);
	INIT_LIST_HEAD(&nf->fence_list);
	return nf;
}

static bool query_contains_u64(const struct npu_ioc_bo_query *q, u64 needle)
{
	const u8 *raw = (const u8 *)q;
	size_t i;
	for (i = 0; i + sizeof(u64) <= sizeof(*q); i += 4) {
		u64 v = 0;
		memcpy(&v, raw + i, sizeof(v));
		if (v == needle)
			return true;
	}
	return false;
}

int main(void)
{
	struct device parent_dev;
	struct npu_dev *nd;
	struct npu_file *nf1, *nf2;
	struct npu_ioc_bo_create c;
	struct npu_ioc_bo_sync s;
	struct npu_ioc_bo_map m;
	struct npu_ioc_bo_query q;
	struct npu_ioc_bo_rw rw;
	struct npu_ioc_bo_import_userptr up;
	struct npu_ioc_bo_dmabuf dmabuf;
	u8 user_buf[256] __attribute__((aligned(64)));
	u32 h_host = 0, h_host_align = 0, h_dev = 0, h_dev_align = 0, h_foreign = 0;

	memset(&parent_dev, 0, sizeof(parent_dev));
	memset(user_buf, 0x5A, sizeof(user_buf));
	nd = npu_dev_alloc(&parent_dev);
	mutex_init(&nd->obj_lock);
	idr_init(&nd->bo_idr);
	idr_init(&nd->graph_idr);
	idr_init(&nd->fence_idr);
	npu_pool_init(nd);
	nd->core_inited = true;
	nd->transport = &g_tr_null_hooks;
	nd->mem_is_device_local = 0u;

	nf1 = mk_file(nd);
	nf2 = mk_file(nd);

	/* --- BO_CREATE: strict HOST_RW XOR DEVICE_ONLY & unknown/reserved rejection --- */
	memset(&c, 0, sizeof(c));
	c.size = 1000u; c.flags = NPU_BO_FLAG_HOST_RW; c.space_hint = NPU_SPACE_INPUT;
	CHECK("bo_create_host_rw_ok",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_CREATE, (unsigned long)&c) == 0 && c.handle != 0u);
	h_host = c.handle;

	memset(&c, 0, sizeof(c));
	c.size = 1000u; c.align = 65536u; c.flags = NPU_BO_FLAG_HOST_RW | NPU_BO_FLAG_RING_HINT;
	c.space_hint = NPU_SPACE_ARENA;
	CHECK("bo_create_host_rw_ring_align_ok",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_CREATE, (unsigned long)&c) == 0 && c.handle != 0u);
	h_host_align = c.handle;

	memset(&c, 0, sizeof(c));
	c.size = 128u; c.flags = NPU_BO_FLAG_DEVICE_ONLY; c.space_hint = NPU_SPACE_WEIGHTS;
	CHECK("bo_create_device_only_ok",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_CREATE, (unsigned long)&c) == 0 && c.handle != 0u);
	h_dev = c.handle;

	memset(&c, 0, sizeof(c));
	c.size = 128u; c.align = 256u; c.flags = NPU_BO_FLAG_DEVICE_ONLY; c.space_hint = NPU_SPACE_OUTPUT;
	CHECK("bo_create_device_only_align_ok",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_CREATE, (unsigned long)&c) == 0 && c.handle != 0u);
	h_dev_align = c.handle;

	memset(&c, 0, sizeof(c));
	c.size = 4096u; c.flags = NPU_BO_FLAG_HOST_RW; c.space_hint = NPU_SPACE_INPUT;
	CHECK("bo_create_foreign_ok",
	      npu_ioctl_dispatch(nf2, NPU_IOC_BO_CREATE, (unsigned long)&c) == 0 && c.handle != 0u);
	h_foreign = c.handle;

	memset(&c, 0, sizeof(c));
	c.size = 4096u; c.flags = NPU_BO_FLAG_HOST_RW | NPU_BO_FLAG_DEVICE_ONLY;
	CHECK("bo_create_reject_both_flags_einval",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_CREATE, (unsigned long)&c) == -EINVAL);

	memset(&c, 0, sizeof(c));
	c.size = 4096u; c.flags = NPU_BO_FLAG_HOST_RW | NPU_BO_FLAG_DEVICE_ONLY | NPU_BO_FLAG_RING_HINT;
	CHECK("bo_create_reject_both_with_ring_einval",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_CREATE, (unsigned long)&c) == -EINVAL);

	memset(&c, 0, sizeof(c));
	c.size = 4096u; c.flags = 0u;
	CHECK("bo_create_reject_zero_flags_einval",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_CREATE, (unsigned long)&c) == -EINVAL);

	memset(&c, 0, sizeof(c));
	c.size = 4096u; c.flags = NPU_BO_FLAG_RING_HINT;
	CHECK("bo_create_reject_ring_without_access_einval",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_CREATE, (unsigned long)&c) == -EINVAL);

	memset(&c, 0, sizeof(c));
	c.size = 4096u; c.flags = NPU_BO_FLAG_HOST_RW | (1u << 3);
	CHECK("bo_create_reject_unknown_flag_einval",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_CREATE, (unsigned long)&c) == -EINVAL);

	memset(&c, 0, sizeof(c));
	c.size = 4096u; c.flags = NPU_BO_FLAG_HOST_RW; c.reserved = 1u;
	CHECK("bo_create_reject_reserved_nonzero_einval",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_CREATE, (unsigned long)&c) == -EINVAL);

	/* --- BO_MAP: HOST_RW allowed, DEVICE_ONLY rejected --- */
	memset(&m, 0, sizeof(m));
	m.handle = h_host;
	CHECK("bo_map_host_rw_ok", npu_ioctl_dispatch(nf1, NPU_IOC_BO_MAP, (unsigned long)&m) == 0);
	memset(&m, 0, sizeof(m));
	m.handle = h_dev;
	CHECK("bo_map_device_only_einval",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_MAP, (unsigned long)&m) == -EINVAL);

	/* --- BO_SYNC: HOST_RW works; DEVICE_ONLY returns explicit -EOPNOTSUPP --- */
	memset(&s, 0, sizeof(s));
	s.handle = h_host; s.dir = NPU_BO_SYNC_TO_DEVICE | NPU_BO_SYNC_FROM_DEVICE;
	CHECK("bo_sync_host_rw_ok",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_SYNC, (unsigned long)&s) == 0 &&
	      g_prep_calls == 1 && g_finish_calls == 1);

	memset(&s, 0, sizeof(s));
	s.handle = h_dev; s.dir = NPU_BO_SYNC_TO_DEVICE;
	CHECK("bo_sync_device_only_to_dev_eopnotsupp",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_SYNC, (unsigned long)&s) == -EOPNOTSUPP &&
	      g_prep_calls == 1 && g_finish_calls == 1);

	memset(&s, 0, sizeof(s));
	s.handle = h_dev; s.dir = NPU_BO_SYNC_FROM_DEVICE; s.offset = 0; s.size = 64;
	CHECK("bo_sync_device_only_from_dev_eopnotsupp",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_SYNC, (unsigned long)&s) == -EOPNOTSUPP &&
	      g_prep_calls == 1 && g_finish_calls == 1);

	memset(&s, 0, sizeof(s));
	s.handle = h_host; s.dir = 0u;
	CHECK("bo_sync_bad_dir_einval",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_SYNC, (unsigned long)&s) == -EINVAL);

	memset(&s, 0, sizeof(s));
	s.handle = 999u; s.dir = NPU_BO_SYNC_TO_DEVICE;
	CHECK("bo_sync_unknown_handle_enoent",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_SYNC, (unsigned long)&s) == -ENOENT);

	memset(&s, 0, sizeof(s));
	s.handle = h_foreign; s.dir = NPU_BO_SYNC_TO_DEVICE;
	CHECK("bo_sync_foreign_handle_eperm",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_SYNC, (unsigned long)&s) == -EPERM);

	/* --- BO_QUERY (0x18): metadata, validation & zero kernel-internal leakage --- */
	memset(&q, 0, sizeof(q));
	q.abi_version = NPU_UAPI_ABI_VERSION; q.struct_size = sizeof(q); q.bo_handle = h_host;
	CHECK("bo_query_host_rw_ok",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_QUERY, (unsigned long)&q) == 0 &&
	      q.abi_version == 4u && q.struct_size == 64u && q.bo_handle == h_host &&
	      q.flags == NPU_BO_FLAG_HOST_RW && q.size == 1000u && q.alloc_size == PAGE_SIZE &&
	      q.align == PAGE_SIZE && q.memory_kind == NPU_BO_MEM_KIND_HOST_VISIBLE &&
	      q.usage == NPU_SPACE_INPUT && q.can_mmap == 1u && q.can_sync == 1u &&
	      q.reserved[0] == 0u && q.reserved[1] == 0u);
	CHECK("bo_query_no_internal_leak",
	      !query_contains_u64(&q, CANARY_PHYS) &&
	      !query_contains_u64(&q, CANARY_DEV) &&
	      !query_contains_u64(&q, CANARY_DMA));

	memset(&q, 0, sizeof(q));
	q.abi_version = NPU_UAPI_ABI_VERSION; q.struct_size = sizeof(q); q.bo_handle = h_host_align;
	CHECK("bo_query_host_custom_align_ok",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_QUERY, (unsigned long)&q) == 0 &&
	      q.align == 65536u && q.flags == (NPU_BO_FLAG_HOST_RW | NPU_BO_FLAG_RING_HINT) &&
	      q.memory_kind == NPU_BO_MEM_KIND_HOST_VISIBLE && q.can_mmap == 1u && q.can_sync == 1u);

	memset(&q, 0, sizeof(q));
	q.abi_version = NPU_UAPI_ABI_VERSION; q.struct_size = sizeof(q); q.bo_handle = h_dev;
	CHECK("bo_query_device_only_ok",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_QUERY, (unsigned long)&q) == 0 &&
	      q.flags == NPU_BO_FLAG_DEVICE_ONLY && q.size == 128u && q.alloc_size == 128u &&
	      q.align == 64u && q.memory_kind == NPU_BO_MEM_KIND_DEVICE_ONLY &&
	      q.usage == NPU_SPACE_WEIGHTS && q.can_mmap == 0u && q.can_sync == 0u &&
	      q.reserved[0] == 0u && q.reserved[1] == 0u);

	memset(&q, 0, sizeof(q));
	q.abi_version = NPU_UAPI_ABI_VERSION; q.struct_size = sizeof(q); q.bo_handle = h_dev_align;
	CHECK("bo_query_device_only_custom_align_ok",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_QUERY, (unsigned long)&q) == 0 &&
	      q.align == 256u && q.memory_kind == NPU_BO_MEM_KIND_DEVICE_ONLY &&
	      q.can_mmap == 0u && q.can_sync == 0u);

	memset(&q, 0, sizeof(q));
	q.abi_version = 3u; q.struct_size = sizeof(q); q.bo_handle = h_host;
	CHECK("bo_query_reject_abi_v3",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_QUERY, (unsigned long)&q) == -EINVAL);

	memset(&q, 0, sizeof(q));
	q.abi_version = NPU_UAPI_ABI_VERSION; q.struct_size = sizeof(q) - 1u; q.bo_handle = h_host;
	CHECK("bo_query_reject_bad_size",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_QUERY, (unsigned long)&q) == -EINVAL);

	memset(&q, 0, sizeof(q));
	q.abi_version = NPU_UAPI_ABI_VERSION; q.struct_size = sizeof(q); q.bo_handle = h_host; q.flags = 1u;
	CHECK("bo_query_reject_nonzero_flags",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_QUERY, (unsigned long)&q) == -EINVAL);

	memset(&q, 0, sizeof(q));
	q.abi_version = NPU_UAPI_ABI_VERSION; q.struct_size = sizeof(q); q.bo_handle = h_host; q.reserved[0] = 1u;
	CHECK("bo_query_reject_reserved0",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_QUERY, (unsigned long)&q) == -EINVAL);

	memset(&q, 0, sizeof(q));
	q.abi_version = NPU_UAPI_ABI_VERSION; q.struct_size = sizeof(q); q.bo_handle = h_host; q.reserved[1] = 1u;
	CHECK("bo_query_reject_reserved1",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_QUERY, (unsigned long)&q) == -EINVAL);

	memset(&q, 0, sizeof(q));
	q.abi_version = NPU_UAPI_ABI_VERSION; q.struct_size = sizeof(q); q.bo_handle = 0u;
	CHECK("bo_query_reject_zero_handle",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_QUERY, (unsigned long)&q) == -EINVAL);

	memset(&q, 0, sizeof(q));
	q.abi_version = NPU_UAPI_ABI_VERSION; q.struct_size = sizeof(q); q.bo_handle = 555u;
	CHECK("bo_query_unknown_handle_enoent",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_QUERY, (unsigned long)&q) == -ENOENT);

	memset(&q, 0, sizeof(q));
	q.abi_version = NPU_UAPI_ABI_VERSION; q.struct_size = sizeof(q); q.bo_handle = h_foreign;
	CHECK("bo_query_foreign_handle_eperm",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_QUERY, (unsigned long)&q) == -EPERM);

	/* --- BO_WRITE (0x16) / BO_READ (0x17): validation & hook delegation --- */
	memset(&rw, 0, sizeof(rw));
	rw.abi_version = NPU_UAPI_ABI_VERSION; rw.struct_size = sizeof(rw);
	rw.bo_handle = h_dev; rw.bo_offset = 16u; rw.user_ptr = (u64)(uintptr_t)user_buf; rw.size = 64u;
	CHECK("bo_write_null_hook_eopnotsupp",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_WRITE, (unsigned long)&rw) == -EOPNOTSUPP);
	CHECK("bo_read_null_hook_eopnotsupp",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_READ, (unsigned long)&rw) == -EOPNOTSUPP);

	nd->transport = &g_tr_wired_hooks;
	CHECK("bo_write_wired_hook_ok",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_WRITE, (unsigned long)&rw) == 0 &&
	      g_write_hook_calls == 1 && g_last_rw_off == 16u &&
	      g_last_rw_size == 64u && g_last_rw_uptr == user_buf);
	rw.bo_offset = 32u; rw.size = 32u;
	CHECK("bo_read_wired_hook_ok",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_READ, (unsigned long)&rw) == 0 &&
	      g_read_hook_calls == 1 && g_last_rw_off == 32u &&
	      g_last_rw_size == 32u && g_last_rw_uptr == user_buf);

	/* BO_WRITE / BO_READ negative matrix */
	rw.abi_version = 3u;
	CHECK("bo_rw_reject_abi_v3",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_WRITE, (unsigned long)&rw) == -EINVAL);
	rw.abi_version = NPU_UAPI_ABI_VERSION; rw.struct_size = sizeof(rw) + 4u;
	CHECK("bo_rw_reject_bad_size",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_READ, (unsigned long)&rw) == -EINVAL);
	rw.struct_size = sizeof(rw); rw.flags = 1u;
	CHECK("bo_rw_reject_nonzero_flags",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_WRITE, (unsigned long)&rw) == -EINVAL);
	rw.flags = 0u; rw.reserved[0] = 1u;
	CHECK("bo_rw_reject_reserved0",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_WRITE, (unsigned long)&rw) == -EINVAL);
	rw.reserved[0] = 0u; rw.reserved[1] = 1u;
	CHECK("bo_rw_reject_reserved1",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_READ, (unsigned long)&rw) == -EINVAL);
	rw.reserved[1] = 0u; rw.user_ptr = 0ULL;
	CHECK("bo_rw_reject_null_user_ptr",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_WRITE, (unsigned long)&rw) == -EINVAL);
	rw.user_ptr = (u64)(uintptr_t)user_buf; rw.size = 0ULL;
	CHECK("bo_rw_reject_zero_size",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_READ, (unsigned long)&rw) == -EINVAL);
	rw.bo_offset = ~0ULL - 8ULL; rw.size = 64ULL;
	CHECK("bo_rw_reject_bo_offset_overflow",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_WRITE, (unsigned long)&rw) == -EINVAL);
	rw.bo_offset = 0ULL; rw.user_ptr = ~0ULL - 8ULL; rw.size = 64ULL;
	CHECK("bo_rw_reject_user_ptr_overflow",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_READ, (unsigned long)&rw) == -EINVAL);
	rw.user_ptr = (u64)(uintptr_t)user_buf; rw.bo_offset = 100ULL; rw.size = 64ULL;
	CHECK("bo_rw_reject_oob_range",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_WRITE, (unsigned long)&rw) == -EINVAL);
	rw.bo_offset = 0ULL; rw.size = 64ULL; rw.bo_handle = 888u;
	CHECK("bo_rw_reject_unknown_handle_enoent",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_WRITE, (unsigned long)&rw) == -ENOENT);
	rw.bo_handle = h_foreign;
	CHECK("bo_rw_reject_foreign_handle_eperm",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_READ, (unsigned long)&rw) == -EPERM);

	/* --- BO_IMPORT_USERPTR (0x19): validation, device_local reject & hook delegation --- */
	nd->transport = &g_tr_null_hooks;
	memset(&up, 0, sizeof(up));
	up.abi_version = NPU_UAPI_ABI_VERSION; up.struct_size = sizeof(up);
	up.user_ptr = (u64)(uintptr_t)user_buf; up.size = 128u; up.usage = NPU_SPACE_INPUT; up.flags = 0u;
	CHECK("bo_userptr_null_hook_eopnotsupp",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&up) == -EOPNOTSUPP);

	nd->transport = &g_tr_wired_hooks;
	nd->mem_is_device_local = 1u;
	CHECK("bo_userptr_device_local_eopnotsupp",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&up) == -EOPNOTSUPP &&
	      g_userptr_hook_calls == 0);

	nd->mem_is_device_local = 0u;
	up.flags = NPU_BO_USERPTR_FLAG_WRITE; up.usage = NPU_SPACE_OUTPUT;
	CHECK("bo_userptr_wired_hook_ok",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&up) == 0 &&
	      g_userptr_hook_calls == 1 && up.bo_handle == 77u && up.reserved == 0u &&
	      g_last_userptr_flags == NPU_BO_USERPTR_FLAG_WRITE &&
	      g_last_userptr_usage == NPU_SPACE_OUTPUT);

	up.abi_version = 3u;
	CHECK("bo_userptr_reject_abi_v3",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&up) == -EINVAL);
	up.abi_version = NPU_UAPI_ABI_VERSION; up.struct_size = sizeof(up) - 4u;
	CHECK("bo_userptr_reject_bad_size",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&up) == -EINVAL);
	up.struct_size = sizeof(up); up.reserved = 1u;
	CHECK("bo_userptr_reject_reserved",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&up) == -EINVAL);
	up.reserved = 0u; up.flags = (1u << 1);
	CHECK("bo_userptr_reject_unknown_flags",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&up) == -EINVAL);
	up.flags = 0u; up.usage = LITENPU_NUM_BINDABLE_SPACES;
	CHECK("bo_userptr_reject_bad_usage",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&up) == -EINVAL);
	up.usage = NPU_SPACE_INPUT; up.user_ptr = 0ULL;
	CHECK("bo_userptr_reject_null_ptr",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&up) == -EINVAL);
	up.user_ptr = (u64)(uintptr_t)(user_buf + 32);
	CHECK("bo_userptr_reject_unaligned_ptr",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&up) == -EINVAL);
	up.user_ptr = (u64)(uintptr_t)user_buf; up.size = 0ULL;
	CHECK("bo_userptr_reject_zero_size",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&up) == -EINVAL);
	up.user_ptr = (~0ULL & ~63ULL); up.size = 128ULL;
	CHECK("bo_userptr_reject_addr_overflow",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_IMPORT_USERPTR, (unsigned long)&up) == -EINVAL);

	/* --- 0x14 / 0x15 dmabuf retained as -EOPNOTSUPP until Stage 2B --- */
	memset(&dmabuf, 0, sizeof(dmabuf));
	CHECK("dmabuf_import_eopnotsupp",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_IMPORT_DMABUF, (unsigned long)&dmabuf) == -EOPNOTSUPP);
	CHECK("dmabuf_export_eopnotsupp",
	      npu_ioctl_dispatch(nf1, NPU_IOC_BO_EXPORT_DMABUF, (unsigned long)&dmabuf) == -EOPNOTSUPP);
	CHECK("unknown_ioctl_enotty",
	      npu_ioctl_dispatch(nf1, _IO(NPU_IOC_MAGIC, 0x7E), 0UL) == -ENOTTY);

	npu_mem_release_file(nf1);
	npu_mem_release_file(nf2);
	npu_file_put(nf1);
	npu_file_put(nf2);
	npu_dev_put(nd);

	printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
	return g_fail ? 1 : 0;
}
'''

UAPI_C = r'''
#include <stddef.h>
#include <stdio.h>
#include "uapi/litenpu.h"

#define SZ(s) printf("sizeof %s %zu\n", #s, sizeof(struct s))
#define IO(m) printf("ioctl %s 0x%08lx\n", #m, (unsigned long)(m))

int main(void)
{
	SZ(npu_ioc_device_info); SZ(npu_ioc_device_stats); SZ(npu_ioc_bo_create);
	SZ(npu_ioc_hw_info);
	SZ(npu_ioc_core_telemetry); SZ(npu_ioc_telemetry);
	SZ(npu_ioc_client_telemetry); SZ(npu_ioc_clients_query);
	SZ(npu_ioc_bo_destroy); SZ(npu_ioc_bo_map); SZ(npu_ioc_bo_sync); SZ(npu_ioc_bo_dmabuf);
	SZ(npu_ioc_bo_rw); SZ(npu_ioc_bo_query); SZ(npu_ioc_bo_import_userptr);
	SZ(npu_graph_reloc); SZ(npu_ioc_graph_create);
	SZ(npu_graph_reloc_v2); SZ(npu_ioc_graph_create_v2); SZ(npu_ioc_graph_destroy);
	SZ(npu_space_binding); SZ(npu_ioc_submit); SZ(npu_ioc_submit_batch); SZ(npu_ioc_wait);
	IO(NPU_IOC_QUERY_DEVICE); IO(NPU_IOC_QUERY_STATS); IO(NPU_IOC_BO_CREATE);
	IO(NPU_IOC_QUERY_TELEMETRY); IO(NPU_IOC_QUERY_CLIENTS);
	IO(NPU_IOC_QUERY_HW_INFO);
	IO(NPU_IOC_BO_DESTROY); IO(NPU_IOC_BO_MAP); IO(NPU_IOC_BO_SYNC);
	IO(NPU_IOC_BO_IMPORT_DMABUF); IO(NPU_IOC_BO_EXPORT_DMABUF);
	IO(NPU_IOC_BO_WRITE); IO(NPU_IOC_BO_READ); IO(NPU_IOC_BO_QUERY);
	IO(NPU_IOC_BO_IMPORT_USERPTR);
	IO(NPU_IOC_GRAPH_CREATE);
	IO(NPU_IOC_GRAPH_DESTROY); IO(NPU_IOC_GRAPH_CREATE_V2); IO(NPU_IOC_SUBMIT);
	IO(NPU_IOC_SUBMIT_BATCH); IO(NPU_IOC_WAIT);
	printf("offsetof bo_rw.abi_version %zu\n", offsetof(struct npu_ioc_bo_rw, abi_version));
	printf("offsetof bo_rw.struct_size %zu\n", offsetof(struct npu_ioc_bo_rw, struct_size));
	printf("offsetof bo_rw.bo_handle %zu\n", offsetof(struct npu_ioc_bo_rw, bo_handle));
	printf("offsetof bo_rw.flags %zu\n", offsetof(struct npu_ioc_bo_rw, flags));
	printf("offsetof bo_rw.bo_offset %zu\n", offsetof(struct npu_ioc_bo_rw, bo_offset));
	printf("offsetof bo_rw.user_ptr %zu\n", offsetof(struct npu_ioc_bo_rw, user_ptr));
	printf("offsetof bo_rw.size %zu\n", offsetof(struct npu_ioc_bo_rw, size));
	printf("offsetof bo_rw.reserved %zu\n", offsetof(struct npu_ioc_bo_rw, reserved));
	printf("offsetof bo_query.abi_version %zu\n", offsetof(struct npu_ioc_bo_query, abi_version));
	printf("offsetof bo_query.struct_size %zu\n", offsetof(struct npu_ioc_bo_query, struct_size));
	printf("offsetof bo_query.bo_handle %zu\n", offsetof(struct npu_ioc_bo_query, bo_handle));
	printf("offsetof bo_query.flags %zu\n", offsetof(struct npu_ioc_bo_query, flags));
	printf("offsetof bo_query.size %zu\n", offsetof(struct npu_ioc_bo_query, size));
	printf("offsetof bo_query.alloc_size %zu\n", offsetof(struct npu_ioc_bo_query, alloc_size));
	printf("offsetof bo_query.align %zu\n", offsetof(struct npu_ioc_bo_query, align));
	printf("offsetof bo_query.memory_kind %zu\n", offsetof(struct npu_ioc_bo_query, memory_kind));
	printf("offsetof bo_query.usage %zu\n", offsetof(struct npu_ioc_bo_query, usage));
	printf("offsetof bo_query.can_mmap %zu\n", offsetof(struct npu_ioc_bo_query, can_mmap));
	printf("offsetof bo_query.can_sync %zu\n", offsetof(struct npu_ioc_bo_query, can_sync));
	printf("offsetof bo_query.reserved %zu\n", offsetof(struct npu_ioc_bo_query, reserved));
	printf("offsetof bo_userptr.abi_version %zu\n", offsetof(struct npu_ioc_bo_import_userptr, abi_version));
	printf("offsetof bo_userptr.struct_size %zu\n", offsetof(struct npu_ioc_bo_import_userptr, struct_size));
	printf("offsetof bo_userptr.user_ptr %zu\n", offsetof(struct npu_ioc_bo_import_userptr, user_ptr));
	printf("offsetof bo_userptr.size %zu\n", offsetof(struct npu_ioc_bo_import_userptr, size));
	printf("offsetof bo_userptr.usage %zu\n", offsetof(struct npu_ioc_bo_import_userptr, usage));
	printf("offsetof bo_userptr.flags %zu\n", offsetof(struct npu_ioc_bo_import_userptr, flags));
	printf("offsetof bo_userptr.bo_handle %zu\n", offsetof(struct npu_ioc_bo_import_userptr, bo_handle));
	printf("offsetof bo_userptr.reserved %zu\n", offsetof(struct npu_ioc_bo_import_userptr, reserved));
	printf("bo_v4 consts ACCESS_MASK %u MEM_UNK %u MEM_HOST %u MEM_DEV %u MEM_UPTR %u MEM_DMA %u UP_W %u UP_MASK %u\n",
	       NPU_BO_FLAG_ACCESS_MASK, NPU_BO_MEM_KIND_UNKNOWN, NPU_BO_MEM_KIND_HOST_VISIBLE,
	       NPU_BO_MEM_KIND_DEVICE_ONLY, NPU_BO_MEM_KIND_IMPORTED_USERPTR,
	       NPU_BO_MEM_KIND_IMPORTED_DMABUF, NPU_BO_USERPTR_FLAG_WRITE, NPU_BO_USERPTR_FLAG_MASK);
	printf("offsetof telemetry.cores %zu\n", offsetof(struct npu_ioc_telemetry, cores));
	printf("offsetof telemetry.bus_type %zu\n", offsetof(struct npu_ioc_telemetry, bus_type));
	printf("offsetof telemetry.h2c_bytes %zu\n", offsetof(struct npu_ioc_telemetry, h2c_bytes));
	printf("offsetof core.stall_cycles %zu\n", offsetof(struct npu_ioc_core_telemetry, stall_cycles));
	printf("offsetof core.watchdog_resets %zu\n", offsetof(struct npu_ioc_core_telemetry, watchdog_resets));
	printf("offsetof client.comm %zu\n", offsetof(struct npu_ioc_client_telemetry, comm));
	printf("offsetof client.memory_bytes %zu\n", offsetof(struct npu_ioc_client_telemetry, memory_bytes));
	printf("offsetof client.per_core_busy_cycles %zu\n", offsetof(struct npu_ioc_client_telemetry, per_core_busy_cycles));
	printf("offsetof client.per_core_active_jobs %zu\n", offsetof(struct npu_ioc_client_telemetry, per_core_active_jobs));
	printf("offsetof clients_query.clients_ptr %zu\n", offsetof(struct npu_ioc_clients_query, clients_ptr));
	printf("offsetof clients_query.num_clients %zu\n", offsetof(struct npu_ioc_clients_query, num_clients));
	printf("offsetof hw_info.info_flags %zu\n", offsetof(struct npu_ioc_hw_info, info_flags));
	printf("offsetof hw_info.hw_config_id %zu\n", offsetof(struct npu_ioc_hw_info, hw_config_id));
	printf("offsetof hw_info.sys_clk_hz %zu\n", offsetof(struct npu_ioc_hw_info, sys_clk_hz));
	printf("offsetof hw_info.npu_clk_hz %zu\n", offsetof(struct npu_ioc_hw_info, npu_clk_hz));
	printf("offsetof hw_info.vram_bytes %zu\n", offsetof(struct npu_ioc_hw_info, vram_bytes));
	printf("offsetof hw_info.onchip_per_core_bytes %zu\n", offsetof(struct npu_ioc_hw_info, onchip_per_core_bytes));
	printf("offsetof hw_info.onchip_total_bytes %zu\n", offsetof(struct npu_ioc_hw_info, onchip_total_bytes));
	printf("offsetof hw_info.mem_total_bytes %zu\n", offsetof(struct npu_ioc_hw_info, mem_total_bytes));
	printf("offsetof hw_info.reserved %zu\n", offsetof(struct npu_ioc_hw_info, reserved));
	printf("hw_info flags CLOCKS_VALID %u MONOTONIC %u ASYNC %u CONFIG_ID %u MASK %u\n",
	       NPU_HW_INFO_FLAG_CLOCKS_VALID, NPU_HW_INFO_FLAG_MONOTONIC_TELEMETRY,
	       NPU_HW_INFO_FLAG_CLOCK_DOMAIN_ASYNC, NPU_HW_INFO_FLAG_CONFIG_ID_VALID,
	       NPU_HW_INFO_FLAG_MASK);
	printf("offsetof submit.fence_id %zu\n", offsetof(struct npu_ioc_submit, fence_id));
	printf("offsetof batch.group_fence %zu\n", offsetof(struct npu_ioc_submit_batch, group_fence));
	printf("offsetof wait.hw_cycles %zu\n", offsetof(struct npu_ioc_wait, hw_cycles));
	printf("offsetof reloc_v2.template_index %zu\n", offsetof(struct npu_graph_reloc_v2, template_index));
	printf("offsetof reloc_v2.field_offset %zu\n", offsetof(struct npu_graph_reloc_v2, field_offset));
	printf("offsetof reloc_v2.offset %zu\n", offsetof(struct npu_graph_reloc_v2, offset));
	printf("offsetof reloc_v2.width %zu\n", offsetof(struct npu_graph_reloc_v2, width));
	printf("offsetof reloc_v2.kind %zu\n", offsetof(struct npu_graph_reloc_v2, kind));
	printf("offsetof reloc_v2.space_id %zu\n", offsetof(struct npu_graph_reloc_v2, space_id));
	printf("offsetof reloc_v2.flags %zu\n", offsetof(struct npu_graph_reloc_v2, flags));
	printf("offsetof reloc_v2.reserved %zu\n", offsetof(struct npu_graph_reloc_v2, reserved));
	printf("offsetof graph_v2.descs_ptr %zu\n", offsetof(struct npu_ioc_graph_create_v2, descs_ptr));
	printf("offsetof graph_v2.relocs_ptr %zu\n", offsetof(struct npu_ioc_graph_create_v2, relocs_ptr));
	printf("offsetof graph_v2.num_descs %zu\n", offsetof(struct npu_ioc_graph_create_v2, num_descs));
	printf("offsetof graph_v2.num_relocs %zu\n", offsetof(struct npu_ioc_graph_create_v2, num_relocs));
	printf("offsetof graph_v2.required_features %zu\n", offsetof(struct npu_ioc_graph_create_v2, required_features));
	printf("offsetof graph_v2.flags %zu\n", offsetof(struct npu_ioc_graph_create_v2, flags));
	printf("offsetof graph_v2.graph_handle %zu\n", offsetof(struct npu_ioc_graph_create_v2, graph_handle));
	printf("offsetof graph_v2.used_space_mask %zu\n", offsetof(struct npu_ioc_graph_create_v2, used_space_mask));
	printf("offsetof graph_v2.abi_version %zu\n", offsetof(struct npu_ioc_graph_create_v2, abi_version));
	printf("offsetof graph_v2.struct_size %zu\n", offsetof(struct npu_ioc_graph_create_v2, struct_size));
	printf("offsetof graph_v2.reserved0 %zu\n", offsetof(struct npu_ioc_graph_create_v2, reserved0));
	printf("offsetof graph_v2.reserved1 %zu\n", offsetof(struct npu_ioc_graph_create_v2, reserved1));
	printf("const ABI %u MAXBATCH %u MAXREPEAT %u MAXDESCS %u RELOCS %u GROUP_FENCE %u\n",
	       NPU_UAPI_ABI_VERSION, NPU_UAPI_MAX_BATCH, NPU_UAPI_MAX_REPEAT, NPU_UAPI_MAX_DESCS,
	       NPU_UAPI_MAX_RELOCS, NPU_BATCH_GROUP_FENCE);
	printf("telemetry consts MAX_CLIENTS %u BUS_UNKNOWN %u BUS_PCI %u BUS_PLATFORM %u\n",
	       NPU_UAPI_MAX_CLIENTS, NPU_BUS_TYPE_UNKNOWN, NPU_BUS_TYPE_PCI, NPU_BUS_TYPE_PLATFORM);
	printf("batch flags MASK %u GROUP_FENCE %u SPREAD_REMOVED %u\n",
	       NPU_BATCH_FLAG_MASK, NPU_BATCH_GROUP_FENCE, NPU_BATCH_SPREAD_REMOVED);
	printf("reloc consts W32 %u W64 %u ABS %u BASE_PLUS %u\n",
	       NPU_GRAPH_RELOC_WIDTH_32, NPU_GRAPH_RELOC_WIDTH_64,
	       NPU_GRAPH_RELOC_KIND_ABS_BASE, NPU_GRAPH_RELOC_KIND_BASE_PLUS_OFFSET);
	return 0;
}
'''

PCI_HARNESS_C = r'''/* Host harness: exercises bus/npu_pci.c under ASAN+UBSAN with simulated BAR0/VRAM/IOMMU/SWIOTLB. */
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#define KSHIM_REAL_MUTEX 1 /* real blocking mutexes: the SWIOTLB race test runs a second thread */
#include "bus/npu_pci.c"

bool npu_core_cycles_guarded_reg_write(struct npu_dev *nd, u32 core_id,
				       u32 offset, u32 val)
{ (void)nd; (void)core_id; (void)offset; (void)val; return false; }

unsigned long jiffies;
static int g_fail;
#define CHECK(name, cond) do { \
	if (cond) printf("PASS %s\n", name); \
	else { printf("FAIL %s\n", name); g_fail++; } } while (0)

/* ---- Simulated PCIe BAR0, VRAM (256 KiB), DMA/IOMMU, and page memory ------------------------- */
#define SIM_VRAM_BYTES (256u * 1024u)
static u8  g_vram[SIM_VRAM_BYTES];
static u32 g_bar0_words[NPU_PCI_BAR0_MAP_SIZE / 4u];

static u64 g_pool_next_off;
static u64 g_last_mask_set[4];
static int g_mask_calls;
static int g_fail_mask64;
static int g_iommu_detached;
static int g_unmap_calls;
static int g_unmap_after_detach;
static int g_vmap_calls;
static int g_pci_clear_master_calls;
static int g_pci_present = 1;
static int g_swiotlb_sim;          /* dma_map_sgtable() bounces every SG entry through a private copy */
static unsigned long g_last_unmap_attrs;
static int g_fail_core_register;

/* Monotonic event sequence: lets tests assert "A happened before B" across driver teardown paths. */
static int g_seq;
static int g_seq_clear_master_first;
static int g_seq_cfg_read_first;     /* first config read AFTER pci_clear_master() */
static int g_seq_unmap_first;
static int g_seq_free_coherent_first;
static void seq_mark(int *slot) { if (!*slot) *slot = ++g_seq; }
static void seq_reset(void)
{
	g_seq = 0;
	g_seq_clear_master_first = g_seq_cfg_read_first = 0;
	g_seq_unmap_first = g_seq_free_coherent_first = 0;
}

static u64 g_force_coherent_dma_hi;
static u64 g_force_sg_dma_hi;
static int g_simulate_iommu_coalesce;
static int g_fail_h2c_tmo;
static int g_fail_c2h_tmo;
static int g_idle_delay_polls;
static void (*g_c2h_done_hook)(void); /* one-shot: runs after C2H data landed, before completion IRQ */

/* Sync event tracking */
struct sync_log_ent {
	bool               is_dev;
	struct scatterlist *sg;
	int                nents;
	enum dma_data_direction dir;
};
static struct sync_log_ent g_sync_log[64];
static int g_nsync_log;
static pthread_mutex_t g_log_mu = PTHREAD_MUTEX_INITIALIZER;
static void sync_log_add(bool is_dev, struct scatterlist *sg, int nents, enum dma_data_direction dir)
{
	pthread_mutex_lock(&g_log_mu);
	if (g_nsync_log < 64)
		g_sync_log[g_nsync_log++] = (struct sync_log_ent){ is_dev, sg, nents, dir };
	pthread_mutex_unlock(&g_log_mu);
}

/* Coherent + SG address translation table (avoids needing >=4GiB real RAM for >4GiB DMA tests) */
struct dma_region_map {
	u64   dma_base;
	u8   *cpu;
	u64   len;
	bool  used;
	bool  bounce;   /* SWIOTLB-style private copy of one SG page (not the page itself) */
};
static struct dma_region_map g_dma_maps[64];
static u64 g_next_dma_va = 0x20000000ULL;

static void dma_map_register_ex(u64 dma_base, void *cpu, u64 len, bool bounce)
{
	for (int i = 0; i < 64; ++i) {
		if (!g_dma_maps[i].used) {
			g_dma_maps[i].dma_base = dma_base;
			g_dma_maps[i].cpu      = (u8 *)cpu;
			g_dma_maps[i].len      = len;
			g_dma_maps[i].bounce   = bounce;
			g_dma_maps[i].used     = true;
			return;
		}
	}
}

static void dma_map_register(u64 dma_base, void *cpu, u64 len)
{
	dma_map_register_ex(dma_base, cpu, len, false);
}

static struct dma_region_map *dma_map_lookup(u64 dma_base)
{
	for (int i = 0; i < 64; ++i) {
		if (g_dma_maps[i].used && g_dma_maps[i].dma_base == dma_base)
			return &g_dma_maps[i];
	}
	return NULL;
}

static void dma_map_unregister(u64 dma_base)
{
	for (int i = 0; i < 64; ++i) {
		if (g_dma_maps[i].used && g_dma_maps[i].dma_base == dma_base) {
			g_dma_maps[i].used = false;
			return;
		}
	}
}

static u8 *dma_to_cpu(u64 daddr, u64 len)
{
	for (int i = 0; i < 64; ++i) {
		if (!g_dma_maps[i].used) continue;
		if (daddr >= g_dma_maps[i].dma_base &&
		    (daddr - g_dma_maps[i].dma_base) + len <= g_dma_maps[i].len)
			return g_dma_maps[i].cpu + (daddr - g_dma_maps[i].dma_base);
	}
	return NULL;
}

/* Descriptor tables for simulated LitePCIe reader/writer */
struct sim_desc { u64 addr; u32 len; };
static struct sim_desc g_rd_tbl[NPU_PCI_DMA_MAX_CHUNKS];
static u32 g_rd_tbl_n;
static struct sim_desc g_wr_tbl[NPU_PCI_DMA_MAX_CHUNKS];
static u32 g_wr_tbl_n;
static u64 g_h2c_vram_addr, g_c2h_vram_addr;
static u32 g_h2c_len, g_c2h_len;
static irqreturn_t (*g_isr)(int, void *);
static void *g_isr_dev;
static struct npu_dev *g_probe_nd;

static void sim_run_h2c(void)
{
	u64 vpos = g_h2c_vram_addr;
	u32 rem  = g_h2c_len;
	for (u32 i = 0; i < g_rd_tbl_n && rem > 0; ++i) {
		u32 n = min_t(u32, rem, g_rd_tbl[i].len);
		u8 *src = dma_to_cpu(g_rd_tbl[i].addr, n);
		if (src && vpos + n <= SIM_VRAM_BYTES)
			memcpy(g_vram + vpos, src, n);
		vpos += n;
		rem  -= n;
	}
	g_bar0_words[NPU_PCI_VDMA_H2C_STATUS / 4u] = NPU_PCI_VDMA_ST_DONE;
	g_bar0_words[NPU_PCI_MSI_VECTOR / 4u] |= (1u << 1);
	if (g_isr) g_isr(1, g_isr_dev);
}

static void sim_run_c2h(void)
{
	u64 vpos = g_c2h_vram_addr;
	u32 rem  = g_c2h_len;
	for (u32 i = 0; i < g_wr_tbl_n && rem > 0; ++i) {
		u32 n = min_t(u32, rem, g_wr_tbl[i].len);
		u8 *dst = dma_to_cpu(g_wr_tbl[i].addr, n);
		if (dst && vpos + n <= SIM_VRAM_BYTES)
			memcpy(dst, g_vram + vpos, n);
		vpos += n;
		rem  -= n;
	}
	if (g_c2h_done_hook) {
		void (*hook)(void) = g_c2h_done_hook;

		g_c2h_done_hook = NULL;
		hook();
	}
	g_bar0_words[NPU_PCI_VDMA_C2H_STATUS / 4u] = NPU_PCI_VDMA_ST_DONE;
	g_bar0_words[NPU_PCI_MSI_VECTOR / 4u] |= (1u << 2);
	if (g_isr) g_isr(1, g_isr_dev);
}

/* Kernel / PCI / DMA shim functions */
int dev_info_k(struct device *d, const char *f, ...) { (void)d; (void)f; return 0; }
u32 readl(const void __iomem *a) { return *(const volatile u32 *)a; }
void writel(u32 v, void __iomem *a) { *(volatile u32 *)a = v; }

u32 ioread32(const void __iomem *a)
{
	u32 off = (u32)((const u8 *)a - (const u8 *)g_bar0_words);
	if (off == NPU_PCI_DMA0_READER_ENABLE || off == NPU_PCI_DMA0_WRITER_ENABLE) {
		u32 v = g_bar0_words[off / 4u];
		if ((v & NPU_PCI_DMA0_ENABLE_EN) == 0u) {
			if (g_idle_delay_polls > 0) {
				g_idle_delay_polls--;
				return 0u;
			}
			return NPU_PCI_DMA0_ENABLE_IDLE;
		}
		return v;
	}
	return g_bar0_words[off / 4u];
}

void iowrite32(u32 v, void __iomem *a)
{
	u32 off = (u32)((const u8 *)a - (const u8 *)g_bar0_words);
	g_bar0_words[off / 4u] = v;

	if (off == NPU_PCI_MSI_CLEAR)
		g_bar0_words[NPU_PCI_MSI_VECTOR / 4u] &= ~v;
	else if (off == (NPU_PCI_DMA0_READER_BASE + NPU_PCI_DMA0_OFF_TABLE_RESET) && (v & 1u))
		g_rd_tbl_n = 0;
	else if (off == (NPU_PCI_DMA0_WRITER_BASE + NPU_PCI_DMA0_OFF_TABLE_RESET) && (v & 1u))
		g_wr_tbl_n = 0;
	else if (off == (NPU_PCI_DMA0_READER_BASE + NPU_PCI_DMA0_OFF_TABLE_WE)) {
		if (g_rd_tbl_n < NPU_PCI_DMA_MAX_CHUNKS) {
			u32 lo = g_bar0_words[(NPU_PCI_DMA0_READER_BASE + NPU_PCI_DMA0_OFF_VALUE_LO) / 4u];
			u32 hi = g_bar0_words[(NPU_PCI_DMA0_READER_BASE + NPU_PCI_DMA0_OFF_VALUE_HI) / 4u];
			g_rd_tbl[g_rd_tbl_n].addr = ((u64)v << 32) | (u64)lo;
			g_rd_tbl[g_rd_tbl_n].len  = hi & 0x00FFFFFFu;
			g_rd_tbl_n++;
		}
	} else if (off == (NPU_PCI_DMA0_WRITER_BASE + NPU_PCI_DMA0_OFF_TABLE_WE)) {
		if (g_wr_tbl_n < NPU_PCI_DMA_MAX_CHUNKS) {
			u32 lo = g_bar0_words[(NPU_PCI_DMA0_WRITER_BASE + NPU_PCI_DMA0_OFF_VALUE_LO) / 4u];
			u32 hi = g_bar0_words[(NPU_PCI_DMA0_WRITER_BASE + NPU_PCI_DMA0_OFF_VALUE_HI) / 4u];
			g_wr_tbl[g_wr_tbl_n].addr = ((u64)v << 32) | (u64)lo;
			g_wr_tbl[g_wr_tbl_n].len  = hi & 0x00FFFFFFu;
			g_wr_tbl_n++;
		}
	} else if (off == NPU_PCI_VDMA_H2C_CTRL && (v & NPU_PCI_VDMA_CTRL_START)) {
		g_h2c_vram_addr = ((u64)g_bar0_words[NPU_PCI_VDMA_H2C_BASE_HI / 4u] << 32) |
				  (u64)g_bar0_words[NPU_PCI_VDMA_H2C_BASE_LO / 4u];
		g_h2c_len = g_bar0_words[NPU_PCI_VDMA_H2C_LEN / 4u];
		g_bar0_words[NPU_PCI_VDMA_H2C_STATUS / 4u] = NPU_PCI_VDMA_ST_BUSY;
	} else if (off == NPU_PCI_VDMA_H2C_CTRL && (v & NPU_PCI_VDMA_CTRL_ABORT)) {
		g_bar0_words[NPU_PCI_VDMA_H2C_STATUS / 4u] = 0u;
	} else if (off == NPU_PCI_DMA0_READER_ENABLE && (v & NPU_PCI_DMA0_ENABLE_EN)) {
		if (!g_fail_h2c_tmo) sim_run_h2c();
	} else if (off == NPU_PCI_VDMA_C2H_CTRL && (v & NPU_PCI_VDMA_CTRL_START)) {
		g_c2h_vram_addr = ((u64)g_bar0_words[NPU_PCI_VDMA_C2H_BASE_HI / 4u] << 32) |
				  (u64)g_bar0_words[NPU_PCI_VDMA_C2H_BASE_LO / 4u];
		g_c2h_len = g_bar0_words[NPU_PCI_VDMA_C2H_LEN / 4u];
		g_bar0_words[NPU_PCI_VDMA_C2H_STATUS / 4u] = NPU_PCI_VDMA_ST_BUSY;
		if (!g_fail_c2h_tmo) sim_run_c2h();
	} else if (off == NPU_PCI_VDMA_C2H_CTRL && (v & NPU_PCI_VDMA_CTRL_ABORT)) {
		g_bar0_words[NPU_PCI_VDMA_C2H_STATUS / 4u] = 0u;
	}
}

unsigned long wait_for_completion_timeout(struct completion *c, unsigned long t)
{
	(void)t;
	return c->done ? 1UL : 0UL;
}

struct page *alloc_page(gfp_t gfp)
{
	(void)gfp;
	return (struct page *)calloc(1, sizeof(struct page));
}
void __free_page(struct page *p) { free(p); }
void *kmap_local_page(struct page *p) { return p->data; }
void kunmap_local(const void *a) { (void)a; }
void flush_dcache_page(struct page *p) { (void)p; }

void *vmap(struct page **pages, unsigned int n, unsigned long f, unsigned long prot)
{
	void *buf;
	(void)f; (void)prot;
	g_vmap_calls++;
	buf = malloc((size_t)n * PAGE_SIZE);
	if (buf) {
		for (unsigned int i = 0; i < n; ++i)
			memcpy((u8 *)buf + (size_t)i * PAGE_SIZE, pages[i]->data, PAGE_SIZE);
	}
	return buf;
}
void vunmap(const void *a) { free((void *)a); }
int vm_map_pages(struct vm_area_struct *v, struct page **p, unsigned long n)
{ (void)v; (void)p; (void)n; return 0; }

int sg_alloc_table_from_pages(struct sg_table *sgt, struct page **pages, unsigned int n,
			      unsigned int off, unsigned long size, gfp_t gfp)
{
	struct scatterlist *sgl;
	(void)off; (void)size; (void)gfp;
	sgl = (struct scatterlist *)calloc(n, sizeof(*sgl));
	if (!sgl) return -ENOMEM;
	for (unsigned int i = 0; i < n; ++i) {
		sgl[i].page_link = pages[i];
		sgl[i].offset    = 0;
		sgl[i].length    = PAGE_SIZE;
		sgl[i].end       = (i + 1u == n) ? 1 : 0;
	}
	sgt->sgl        = sgl;
	sgt->orig_nents = n;
	sgt->nents      = n;
	return 0;
}
void sg_free_table(struct sg_table *sgt) { free(sgt->sgl); sgt->sgl = NULL; }

int dma_map_sgtable(struct device *d, struct sg_table *sgt, enum dma_data_direction dir, unsigned long a)
{
	(void)d; (void)dir; (void)a;
	if (g_swiotlb_sim) {
		/* SWIOTLB: every SG entry is DMA'd through a private bounce copy of its page. */
		for (unsigned int i = 0; i < sgt->orig_nents; ++i) {
			u64 base = g_next_dma_va;
			u8 *bounce = (u8 *)calloc(1, PAGE_SIZE);

			g_next_dma_va += PAGE_SIZE;
			memcpy(bounce, sgt->sgl[i].page_link->data, PAGE_SIZE);
			dma_map_register_ex(base, bounce, PAGE_SIZE, true);
			sgt->sgl[i].dma_address = (dma_addr_t)base;
			sgt->sgl[i].dma_length  = PAGE_SIZE;
		}
		sgt->nents = sgt->orig_nents;
		return 0;
	}
	if (g_simulate_iommu_coalesce && sgt->orig_nents > 1u) {
		u64 base = g_force_sg_dma_hi ? g_force_sg_dma_hi : g_next_dma_va;
		u32 total = sgt->orig_nents * (u32)PAGE_SIZE;
		g_next_dma_va += total;
		for (unsigned int i = 0; i < sgt->orig_nents; ++i) {
			dma_map_register(base + (u64)i * PAGE_SIZE, sgt->sgl[i].page_link->data, PAGE_SIZE);
			sgt->sgl[i].dma_address = (i == 0u) ? (dma_addr_t)base : 0;
			sgt->sgl[i].dma_length  = (i == 0u) ? total : 0u;
		}
		sgt->nents = 1u;
		return 0;
	}
	for (unsigned int i = 0; i < sgt->orig_nents; ++i) {
		u64 base = g_force_sg_dma_hi ? (g_force_sg_dma_hi + (u64)i * PAGE_SIZE) : g_next_dma_va;
		if (!g_force_sg_dma_hi) g_next_dma_va += PAGE_SIZE;
		dma_map_register(base, sgt->sgl[i].page_link->data, PAGE_SIZE);
		sgt->sgl[i].dma_address = (dma_addr_t)base;
		sgt->sgl[i].dma_length  = PAGE_SIZE;
	}
	sgt->nents = sgt->orig_nents;
	return 0;
}

void dma_unmap_sgtable(struct device *d, struct sg_table *sgt, enum dma_data_direction dir, unsigned long a)
{
	(void)d;
	g_unmap_calls++;
	g_last_unmap_attrs = a;
	seq_mark(&g_seq_unmap_first);
	if (g_iommu_detached)
		g_unmap_after_detach++;
	for (unsigned int i = 0; i < sgt->orig_nents; ++i) {
		struct dma_region_map *m = sgt->sgl[i].dma_address ?
					   dma_map_lookup((u64)sgt->sgl[i].dma_address) : NULL;

		if (m && m->bounce) {
			/* Real SWIOTLB unmap copies bounce -> page unless DMA_ATTR_SKIP_CPU_SYNC. */
			if (!(a & DMA_ATTR_SKIP_CPU_SYNC) && dir != DMA_TO_DEVICE)
				memcpy(sgt->sgl[i].page_link->data, m->cpu, PAGE_SIZE);
			free(m->cpu);
		}
		if (sgt->sgl[i].dma_address)
			dma_map_unregister((u64)sgt->sgl[i].dma_address);
	}
}

/* SWIOTLB sync: whole SG entries are copied (never just the touched sub-range). */
static void swiotlb_sync_entries(struct scatterlist *sg, int nents, bool to_bounce)
{
	for (int i = 0; i < nents && sg; ++i, sg = sg_next(sg)) {
		struct dma_region_map *m = sg->dma_address ? dma_map_lookup((u64)sg->dma_address) : NULL;

		if (!m || !m->bounce)
			continue;
		if (to_bounce)
			memcpy(m->cpu, sg->page_link->data, PAGE_SIZE);
		else
			memcpy(sg->page_link->data, m->cpu, PAGE_SIZE);
	}
}

void dma_sync_sg_for_device(struct device *d, struct scatterlist *sg, int nents, enum dma_data_direction dir)
{
	(void)d;
	sync_log_add(true, sg, nents, dir);
	if (dir == DMA_TO_DEVICE || dir == DMA_BIDIRECTIONAL)
		swiotlb_sync_entries(sg, nents, true);
}

void dma_sync_sg_for_cpu(struct device *d, struct scatterlist *sg, int nents, enum dma_data_direction dir)
{
	(void)d;
	sync_log_add(false, sg, nents, dir);
	if (dir == DMA_FROM_DEVICE || dir == DMA_BIDIRECTIONAL)
		swiotlb_sync_entries(sg, nents, false);
}

void *dma_alloc_coherent(struct device *d, size_t sz, dma_addr_t *da, gfp_t g)
{
	void *p;
	u64 daddr;
	(void)d; (void)g;
	p = calloc(1, sz ? sz : 1);
	if (!p) return NULL;
	if (g_force_coherent_dma_hi) {
		daddr = g_force_coherent_dma_hi;
	} else {
		daddr = g_next_dma_va;
		g_next_dma_va += PAGE_ALIGN(sz);
	}
	dma_map_register(daddr, p, sz);
	*da = (dma_addr_t)daddr;
	return p;
}

void dma_free_coherent(struct device *d, size_t sz, void *p, dma_addr_t da)
{
	(void)d; (void)sz;
	seq_mark(&g_seq_free_coherent_first);
	dma_map_unregister((u64)da);
	free(p);
}

int dma_mmap_coherent(struct device *d, struct vm_area_struct *v, void *c, dma_addr_t da, size_t s)
{ (void)d; (void)v; (void)c; (void)da; (void)s; return 0; }
void dma_sync_single_for_device(struct device *d, dma_addr_t a, size_t s, enum dma_data_direction dir)
{ (void)d; (void)a; (void)s; (void)dir; }
void dma_sync_single_for_cpu(struct device *d, dma_addr_t a, size_t s, enum dma_data_direction dir)
{ (void)d; (void)a; (void)s; (void)dir; }

int dma_set_mask_and_coherent(struct device *d, u64 m)
{
	(void)d;
	if (g_mask_calls < 4) g_last_mask_set[g_mask_calls] = m;
	g_mask_calls++;
	if (g_fail_mask64 && m == DMA_BIT_MASK(64))
		return -EIO;
	return 0;
}

int pci_enable_device(struct pci_dev *p) { (void)p; return 0; }
void pci_disable_device(struct pci_dev *p) { (void)p; g_iommu_detached = 1; }
unsigned long pci_resource_flags(struct pci_dev *p, int b) { (void)p; (void)b; return IORESOURCE_MEM; }
resource_size_t pci_resource_len(struct pci_dev *p, int b) { (void)p; (void)b; return NPU_PCI_BAR0_MAP_SIZE; }
int pci_request_region(struct pci_dev *p, int b, const char *n) { (void)p; (void)b; (void)n; return 0; }
void pci_release_region(struct pci_dev *p, int b) { (void)p; (void)b; }
void pci_set_master(struct pci_dev *p) { (void)p; }
void pci_clear_master(struct pci_dev *p)
{
	(void)p;
	g_pci_clear_master_calls++;
	seq_mark(&g_seq_clear_master_first);
}
int pci_read_config_word(const struct pci_dev *p, int where, u16 *val)
{
	(void)p; (void)where;
	*val = 0x0006u;
	if (g_seq_clear_master_first)
		seq_mark(&g_seq_cfg_read_first);
	return 0;
}
void __iomem *pci_iomap(struct pci_dev *p, int b, unsigned long m) { (void)p; (void)b; (void)m; return (void __iomem *)g_bar0_words; }
void pci_iounmap(struct pci_dev *p, void __iomem *a) { (void)p; (void)a; }
void pci_set_drvdata(struct pci_dev *p, void *d) { p->dev.drvdata = d; }
void *pci_get_drvdata(struct pci_dev *p) { return p->dev.drvdata; }
const char *pci_name(const struct pci_dev *p) { (void)p; return "0000:1f:00.0"; }
int pci_device_is_present(struct pci_dev *p) { (void)p; return g_pci_present; }
int pci_alloc_irq_vectors(struct pci_dev *p, unsigned int a, unsigned int b, unsigned int f) { (void)p; (void)a; (void)b; (void)f; return 1; }
void pci_free_irq_vectors(struct pci_dev *p) { (void)p; }
int pci_irq_vector(struct pci_dev *p, unsigned int n) { (void)p; (void)n; return 42; }
int request_irq(unsigned int irq, irqreturn_t (*h)(int, void *), unsigned long f, const char *n, void *d)
{ (void)irq; (void)f; (void)n; g_isr = h; g_isr_dev = d; return 0; }
void free_irq(unsigned int irq, void *d) { (void)irq; (void)d; g_isr = NULL; }

struct npu_dev *npu_dev_alloc(struct device *dev)
{
	struct npu_dev *nd = calloc(1, sizeof(*nd));
	nd->dev = dev;
	kref_init(&nd->refcount);
	return nd;
}
void npu_dev_put(struct npu_dev *nd)
{
	if (!nd) return;
	if (--nd->refcount.refcount == 0) {
		if (nd->transport && nd->transport->dev_release)
			nd->transport->dev_release(nd);
		free(nd);
	}
}
int npu_core_register(struct npu_dev *nd)
{
	if (g_fail_core_register)
		return -EIO;
	nd->core_inited = true;
	g_probe_nd = nd;
	return 0;
}
void npu_core_unregister(struct npu_dev *nd)
{
	WRITE_ONCE(nd->unregistered, true);
}
void npu_core_handle_irq(struct npu_dev *nd, u32 c) { (void)nd; (void)c; }

int npu_pool_alloc_region(struct npu_dev *nd, u64 size, u64 align,
			  u64 *off_out, u64 *phys_out, u64 *dev_out, void **kvaddr_out)
{
	u64 eff_align = max_t(u64, align, LITENPU_ALIGN_BYTES);
	u64 eff_size  = ALIGN(size, LITENPU_ALIGN_BYTES);
	u64 off       = ALIGN(g_pool_next_off, eff_align);
	if (off + eff_size > nd->pool_size) return -ENOMEM;
	g_pool_next_off = off + eff_size;
	*off_out  = off;
	*phys_out = off;
	*dev_out  = off;
	*kvaddr_out = NULL;
	return 0;
}
void npu_pool_free_region(struct npu_dev *nd, u64 off) { (void)nd; (void)off; }

static void reset_sim_bar0(void)
{
	memset(g_bar0_words, 0, sizeof(g_bar0_words));
	g_bar0_words[NPU_PCI_CTRL_SCRATCH / 4u] = NPU_PCI_BOOT_MAGIC_READY;
	g_bar0_words[(NPU_PCI_CORE0_BASE + LITENPU_REG_CAPS0) / 4u] =
		(LITENPU_ABI_VERSION << LITENPU_CAPS0_ABI_VERSION_SHIFT) |
		(8u << LITENPU_CAPS0_SIMD_K_SHIFT) |
		(8u << LITENPU_CAPS0_LANES_N_SHIFT) |
		(16u << LITENPU_CAPS0_DMA_BYTES_SHIFT);
	g_bar0_words[(NPU_PCI_CORE0_BASE + LITENPU_REG_CAPS1) / 4u] =
		(16u << LITENPU_CAPS1_TILE_M_SHIFT) |
		(16u << LITENPU_CAPS1_TILE_N_SHIFT) |
		(16u << LITENPU_CAPS1_TILE_K_SHIFT);
	g_bar0_words[(NPU_PCI_CORE0_BASE + LITENPU_REG_TOPOLOGY_INFO) / 4u] =
		LITENPU_TOPOLOGY_MEM_LOCAL_BIT | (48u << LITENPU_TOPOLOGY_PHYS_ADDR_BITS_SHIFT);
	g_bar0_words[(NPU_PCI_CORE0_BASE + LITENPU_REG_VRAM_BYTES_LO) / 4u] = SIM_VRAM_BYTES;
	g_bar0_words[(NPU_PCI_CORE0_BASE + LITENPU_REG_CMDQ_STATUS) / 4u]   = LITENPU_CMDQ_STATUS_IDLE;

	g_pool_next_off = 0ULL;
	g_mask_calls = 0;
	g_fail_mask64 = 0;
	g_iommu_detached = 0;
	g_unmap_calls = 0;
	g_unmap_after_detach = 0;
	g_vmap_calls = 0;
	g_pci_clear_master_calls = 0;
	g_pci_present = 1;
	g_force_coherent_dma_hi = 0ULL;
	g_force_sg_dma_hi = 0ULL;
	g_simulate_iommu_coalesce = 0;
	g_fail_h2c_tmo = 0;
	g_fail_c2h_tmo = 0;
	g_idle_delay_polls = 0;
	g_nsync_log = 0;
	g_rd_tbl_n = 0;
	g_wr_tbl_n = 0;
	g_probe_nd = NULL;
	g_swiotlb_sim = 0;
	g_last_unmap_attrs = 0;
	g_fail_core_register = 0;
	g_c2h_done_hook = NULL;
	seq_reset();
	memset(g_dma_maps, 0, sizeof(g_dma_maps));
}

/* ---- SWIOTLB race harness: a second op is launched from op1's C2H completion hook ------------- */
struct race_ctx {
	struct npu_dev *nd;
	struct npu_bo  *bo;
	u64             off, len;
	bool            is_h2c;
	int             rc;
	int             done;
	int             done_at_hook_exit;
	int             started;
	pthread_t       thr;
};
static struct race_ctx g_race;

static void *race_thread(void *arg)
{
	(void)arg;
	g_race.rc = npu_pci_run_dma(g_race.nd, g_race.bo, g_race.off, g_race.len, g_race.is_h2c);
	__atomic_store_n(&g_race.done, 1, __ATOMIC_SEQ_CST);
	return NULL;
}

/* Starts op2, then waits until it either finished or blocked on a driver mutex (never longer than ~5 s). */
static void race_hook(void)
{
	int base = __atomic_load_n(&kshim_mutex_contended, __ATOMIC_SEQ_CST);

	g_race.started = (pthread_create(&g_race.thr, NULL, race_thread, NULL) == 0);
	for (int i = 0; g_race.started && i < 100000; ++i) {
		if (__atomic_load_n(&g_race.done, __ATOMIC_SEQ_CST))
			break;
		if (__atomic_load_n(&kshim_mutex_contended, __ATOMIC_SEQ_CST) != base)
			break;
		usleep(50);
	}
	g_race.done_at_hook_exit = __atomic_load_n(&g_race.done, __ATOMIC_SEQ_CST);
}

/*
 * One 4 KiB SWIOTLB-bounced BO (a single SG entry). op1 = C2H of the low half; from its completion
 * hook op2 (C2H or H2C) runs on the disjoint high half of the SAME entry. SWIOTLB syncs copy the whole
 * entry, so unless op1's pre-sync -> transfer -> post-sync is atomic w.r.t. op2's syncs, op2's
 * `for_device` overwrites op1's freshly DMA'd bounce data and op1's `for_cpu` publishes stale bytes.
 */
static void run_swiotlb_race(struct npu_dev *nd, bool op2_h2c, const char *tag)
{
	struct npu_bo rbo;
	struct npu_pci_priv *priv = (struct npu_pci_priv *)nd->bus_priv;
	struct npu_pci_bo_ext *ext;
	char nm[96];
	int rc1;
	int bad_lo = 0;
	int bad_hi = 0;
	const u32 half = PAGE_SIZE / 2u;

	memset(&rbo, 0, sizeof(rbo));
	rbo.nd = nd; rbo.size = PAGE_SIZE; rbo.alloc_size = PAGE_SIZE; rbo.flags = NPU_BO_FLAG_HOST_RW;
	g_swiotlb_sim = 1;
	snprintf(nm, sizeof(nm), "race_%s_bo_alloc_ok", tag);
	CHECK(nm, npu_pci_bo_alloc(nd, &rbo) == 0);
	g_swiotlb_sim = 0;
	ext = (struct npu_pci_bo_ext *)xa_load(&priv->bo_xa, npu_pci_bo_key(&rbo));
	if (!ext) { g_fail++; return; }

	/* Host: stale 0x11 in the low half, upload payload 0x5C^i in the high half (H2C case). */
	memset(ext->pages[0]->data, 0x11, half);
	for (u32 i = 0; i < half; ++i)
		ext->pages[0]->data[half + i] = (u8)(0x5Cu ^ i);
	/* VRAM: C2H payload for both halves. */
	for (u32 i = 0; i < PAGE_SIZE; ++i)
		g_vram[rbo.dev_addr + i] = (u8)((i < half ? 0xA0u : 0xB0u) + (i & 0x3Fu));

	memset(&g_race, 0, sizeof(g_race));
	g_race.nd = nd; g_race.bo = &rbo; g_race.off = half; g_race.len = half; g_race.is_h2c = op2_h2c;
	g_nsync_log = 0;
	g_c2h_done_hook = race_hook;
	rc1 = npu_pci_run_dma(nd, &rbo, 0, half, false);
	g_c2h_done_hook = NULL;
	if (g_race.started)
		pthread_join(g_race.thr, NULL);

	snprintf(nm, sizeof(nm), "race_%s_both_ops_ok", tag);
	CHECK(nm, rc1 == 0 && g_race.rc == 0 && g_race.done == 1);
	snprintf(nm, sizeof(nm), "race_%s_op2_blocked_until_op1_done", tag);
	CHECK(nm, g_race.done_at_hook_exit == 0);
	snprintf(nm, sizeof(nm), "race_%s_sync_order_dev_cpu_dev_cpu", tag);
	CHECK(nm, g_nsync_log == 4 && g_sync_log[0].is_dev && !g_sync_log[1].is_dev &&
		  g_sync_log[2].is_dev && !g_sync_log[3].is_dev);

	for (u32 i = 0; i < half; ++i)
		if (ext->pages[0]->data[i] != (u8)(0xA0u + (i & 0x3Fu))) bad_lo++;
	if (op2_h2c) {
		for (u32 i = 0; i < half; ++i) {
			if (ext->pages[0]->data[half + i] != (u8)(0x5Cu ^ i)) bad_hi++;
			if (g_vram[rbo.dev_addr + half + i] != (u8)(0x5Cu ^ i)) bad_hi++;
		}
	} else {
		for (u32 i = 0; i < half; ++i)
			if (ext->pages[0]->data[half + i] != (u8)(0xB0u + ((half + i) & 0x3Fu))) bad_hi++;
	}
	snprintf(nm, sizeof(nm), "race_%s_op1_data_not_clobbered", tag);
	CHECK(nm, bad_lo == 0);
	snprintf(nm, sizeof(nm), "race_%s_op2_data_intact", tag);
	CHECK(nm, bad_hi == 0);

	npu_pci_bo_free(nd, &rbo);
}

int main(void)
{
	struct pci_dev pdev;
	const struct pci_device_id id = { PCI_DEVICE(PCI_VENDOR_ID_XILINX, NPU_PCI_DEV_S7_GEN2_X4) };
	struct npu_dev *nd;
	struct npu_pci_priv *priv;
	int rc;

	memset(&pdev, 0, sizeof(pdev));

	/* 1. Invalid dma_addr_bits rejected (-EINVAL) */
	reset_sim_bar0();
	dma_addr_bits = 48u;
	CHECK("dma_addr_bits_48_rejected", npu_pci_probe(&pdev, &id) == -EINVAL);

	/* 2. dma_addr_bits=32 coherent >4GiB rejected cleanly (-EOVERFLOW) */
	reset_sim_bar0();
	dma_addr_bits = 32u;
	g_force_coherent_dma_hi = 0x100000000ULL;
	rc = npu_pci_probe(&pdev, &id);
	CHECK("dma_addr_bits_32_mask_only", g_mask_calls == 1 && g_last_mask_set[0] == DMA_BIT_MASK(32));
	CHECK("dma_addr_bits_32_coherent_overflow", rc == -EOVERFLOW);

	/* 3. dma_addr_bits=32 valid probe + SG >4GiB rejected (-EOVERFLOW) */
	reset_sim_bar0();
	dma_addr_bits = 32u;
	rc = npu_pci_probe(&pdev, &id);
	nd = g_probe_nd;
	CHECK("dma_addr_bits_32_probe_ok", rc == 0 && nd != NULL);
	{
		struct npu_bo bo;
		memset(&bo, 0, sizeof(bo));
		bo.nd = nd; bo.size = 4096; bo.alloc_size = 4096; bo.flags = NPU_BO_FLAG_HOST_RW;
		g_force_sg_dma_hi = 0x100000000ULL;
		CHECK("bo_alloc_32_ok", npu_pci_bo_alloc(nd, &bo) == 0);
		g_force_sg_dma_hi = 0ULL;
		rc = npu_pci_run_dma(nd, &bo, 0, 4096, true);
		CHECK("sg_above_4g_rejected_eoverflow", rc == -EOVERFLOW);
		npu_pci_bo_free(nd, &bo);
	}
	npu_pci_remove(&pdev);

	/* 4. Normal 64-bit probe + VRAM scrub + RING_HINT-only vmap + subrange sync + interior RMW */
	reset_sim_bar0();
	dma_addr_bits = 64u;
	g_fail_mask64 = 1; /* also exercises 64->32 fallback */
	memset(g_vram, 0xA5, sizeof(g_vram));
	rc = npu_pci_probe(&pdev, &id);
	nd = g_probe_nd;
	priv = nd ? (struct npu_pci_priv *)nd->bus_priv : NULL;
	CHECK("probe_64_fallback_32_ok", rc == 0 && nd != NULL && g_mask_calls == 2);

	/* 4a. DEVICE_ONLY BO VRAM scrubbing */
	{
		struct npu_bo dev_bo;
		int nonzero = 0;
		memset(&dev_bo, 0, sizeof(dev_bo));
		dev_bo.nd = nd; dev_bo.size = 4096; dev_bo.alloc_size = 4096;
		dev_bo.flags = NPU_BO_FLAG_DEVICE_ONLY;
		CHECK("dev_only_bo_alloc_ok", npu_pci_bo_alloc(nd, &dev_bo) == 0 && dev_bo.kvaddr == NULL);
		for (u32 i = 0; i < 4096; ++i) if (g_vram[dev_bo.dev_addr + i] != 0u) nonzero++;
		CHECK("dev_only_vram_scrubbed", nonzero == 0);
		npu_pci_bo_free(nd, &dev_bo);
	}

	/* 4b. User BO: no vmap, scrubbed VRAM, post-map for_cpu, subrange SG sync, C2H for_device & err sync */
	{
		struct npu_bo ubo;
		struct npu_pci_bo_ext *ext;
		struct vm_area_struct vma;
		int nonzero = 0;
		memset(&ubo, 0, sizeof(ubo));
		memset(&vma, 0, sizeof(vma));
		ubo.nd = nd; ubo.size = 3u * PAGE_SIZE; ubo.alloc_size = 3u * PAGE_SIZE;
		ubo.flags = NPU_BO_FLAG_HOST_RW;
		g_nsync_log = 0;
		CHECK("user_bo_alloc_ok", npu_pci_bo_alloc(nd, &ubo) == 0 && ubo.kvaddr == NULL && g_vmap_calls == 0);
		CHECK("user_bo_mmap_ok", npu_pci_bo_mmap(nd, &ubo, &vma) == 0);
		for (u32 i = 0; i < 3u * PAGE_SIZE; ++i) if (g_vram[ubo.dev_addr + i] != 0u) nonzero++;
		CHECK("user_bo_vram_scrubbed", nonzero == 0);
		CHECK("bo_alloc_sync_for_cpu", g_nsync_log == 1 && !g_sync_log[0].is_dev && g_sync_log[0].dir == DMA_BIDIRECTIONAL);

		ext = (struct npu_pci_bo_ext *)xa_load(&priv->bo_xa, npu_pci_bo_key(&ubo));
		CHECK("ext_present_in_xa", ext != NULL);
		if (!ext) return 1;

		/* Subrange [4096, 8192) -> only sg[1] synced (nents=1), not entire table */
		g_nsync_log = 0;
		CHECK("subrange_c2h_ok", npu_pci_run_dma(nd, &ubo, 4096, 4096, false) == 0);
		CHECK("subrange_c2h_syncs_only_sg1_bidir_then_from",
		      g_nsync_log == 2 &&
		      g_sync_log[0].is_dev && g_sync_log[0].sg == &ext->sgt.sgl[1] &&
		      g_sync_log[0].nents == 1 && g_sync_log[0].dir == DMA_BIDIRECTIONAL &&
		      !g_sync_log[1].is_dev && g_sync_log[1].sg == &ext->sgt.sgl[1] &&
		      g_sync_log[1].nents == 1 && g_sync_log[1].dir == DMA_FROM_DEVICE);

		/* Failed C2H still returns ownership via for_cpu + drains idle */
		g_nsync_log = 0;
		g_fail_c2h_tmo = 1;
		g_idle_delay_polls = 3;
		CHECK("c2h_timeout_returns_etimedout", npu_pci_run_dma(nd, &ubo, 4096, 4096, false) == -ETIMEDOUT);
		CHECK("c2h_timeout_drained_and_synced_for_cpu",
		      g_idle_delay_polls == 0 && g_nsync_log == 2 &&
		      !g_sync_log[1].is_dev && g_sync_log[1].dir == DMA_FROM_DEVICE);
		g_fail_c2h_tmo = 0;

		/* Failed H2C drains reader idle + returns ownership via for_cpu */
		g_nsync_log = 0;
		g_fail_h2c_tmo = 1;
		g_idle_delay_polls = 3;
		CHECK("h2c_timeout_returns_etimedout", npu_pci_run_dma(nd, &ubo, 0, 4096, true) == -ETIMEDOUT);
		CHECK("h2c_timeout_drained_and_synced_for_cpu",
		      g_idle_delay_polls == 0 && g_nsync_log == 2 &&
		      !g_sync_log[1].is_dev && g_sync_log[1].dir == DMA_TO_DEVICE);
		g_fail_h2c_tmo = 0;

		/* Interior unaligned RMW preservation: [5, 35) out of 4096B */
		for (u32 i = 0; i < 64u; ++i) {
			g_vram[ubo.dev_addr + i] = (u8)(0x80u + i);
			ext->pages[0]->data[i]   = (u8)(0x10u + i);
		}
		CHECK("interior_unaligned_h2c_ok", npu_pci_run_dma(nd, &ubo, 5, 30, true) == 0);
		{
			int bad = 0;
			for (u32 i = 0; i < 64u; ++i) {
				u8 exp = (i >= 5u && i < 35u) ? (u8)(0x10u + i) : (u8)(0x80u + i);
				if (g_vram[ubo.dev_addr + i] != exp) bad++;
			}
			CHECK("interior_unaligned_h2c_preserves_neighbors", bad == 0);
		}
		/* Poison host [5, 35) then C2H [5, 35) and check host [0..5) and [35..64) untouched */
		for (u32 i = 5u; i < 35u; ++i) ext->pages[0]->data[i] = 0x5Au;
		for (u32 i = 5u; i < 35u; ++i) g_vram[ubo.dev_addr + i] = (u8)(0xC0u + i);
		CHECK("interior_unaligned_c2h_ok", npu_pci_run_dma(nd, &ubo, 5, 30, false) == 0);
		{
			int bad = 0;
			for (u32 i = 0; i < 64u; ++i) {
				u8 exp = (i >= 5u && i < 35u) ? (u8)(0xC0u + i) : (u8)(0x10u + i);
				if (ext->pages[0]->data[i] != exp) bad++;
			}
			CHECK("interior_unaligned_c2h_preserves_neighbors", bad == 0);
		}

		npu_pci_bo_free(nd, &ubo);
	}

	/* 4c. Tail rounding (bo->size=10, alloc_size=4096) uses fast SG path + single-beat edge */
	{
		struct npu_bo tbo;
		struct npu_pci_bo_ext *ext;
		memset(&tbo, 0, sizeof(tbo));
		tbo.nd = nd; tbo.size = 10; tbo.alloc_size = PAGE_SIZE; tbo.flags = NPU_BO_FLAG_HOST_RW;
		CHECK("tail_bo_alloc_ok", npu_pci_bo_alloc(nd, &tbo) == 0);
		ext = (struct npu_pci_bo_ext *)xa_load(&priv->bo_xa, npu_pci_bo_key(&tbo));
		if (!ext) return 1;
		for (u32 i = 0; i < 10u; ++i) ext->pages[0]->data[i] = (u8)(0x30u + i);
		g_nsync_log = 0;
		CHECK("tail_rounding_fast_sg_h2c_ok", npu_pci_run_dma(nd, &tbo, 0, 10, true) == 0);
		CHECK("tail_rounding_used_sg_not_bounce", g_nsync_log == 2);
		for (u32 i = 0; i < 10u; ++i) CHECK("tail_rounding_vram_exact", g_vram[tbo.dev_addr + i] == (u8)(0x30u + i));
		npu_pci_bo_free(nd, &tbo);
	}

	/* 4c2. Single-beat interior edge at end of small BO (size=20, off=18, len=2) preserves [16..18) */
	{
		struct npu_bo sbo;
		struct npu_pci_bo_ext *ext;
		memset(&sbo, 0, sizeof(sbo));
		sbo.nd = nd; sbo.size = 20; sbo.alloc_size = PAGE_SIZE; sbo.flags = NPU_BO_FLAG_HOST_RW;
		CHECK("single_beat_bo_alloc_ok", npu_pci_bo_alloc(nd, &sbo) == 0);
		ext = (struct npu_pci_bo_ext *)xa_load(&priv->bo_xa, npu_pci_bo_key(&sbo));
		if (!ext) return 1;
		g_vram[sbo.dev_addr + 16u] = 0xAAu;
		g_vram[sbo.dev_addr + 17u] = 0xBBu;
		ext->pages[0]->data[16] = 0x11u;
		ext->pages[0]->data[17] = 0x22u;
		ext->pages[0]->data[18] = 0x77u;
		ext->pages[0]->data[19] = 0x88u;
		CHECK("single_beat_edge_h2c_ok", npu_pci_run_dma(nd, &sbo, 18, 2, true) == 0);
		CHECK("single_beat_edge_h2c_preserves_16_17",
		      g_vram[sbo.dev_addr + 16u] == 0xAAu && g_vram[sbo.dev_addr + 17u] == 0xBBu &&
		      g_vram[sbo.dev_addr + 18u] == 0x77u && g_vram[sbo.dev_addr + 19u] == 0x88u);
		ext->pages[0]->data[18] = 0x00u;
		ext->pages[0]->data[19] = 0x00u;
		CHECK("single_beat_edge_c2h_ok", npu_pci_run_dma(nd, &sbo, 18, 2, false) == 0);
		CHECK("single_beat_edge_c2h_preserves_16_17",
		      ext->pages[0]->data[16] == 0x11u && ext->pages[0]->data[17] == 0x22u &&
		      ext->pages[0]->data[18] == 0x77u && ext->pages[0]->data[19] == 0x88u);
		npu_pci_bo_free(nd, &sbo);
	}

	/* 4d. IOMMU coalesced SG table (nents=1 < orig_nents=3) falls back to orig_nents sync */
	{
		struct npu_bo ibo;
		struct npu_pci_bo_ext *ext;
		memset(&ibo, 0, sizeof(ibo));
		ibo.nd = nd; ibo.size = 3u * PAGE_SIZE; ibo.alloc_size = 3u * PAGE_SIZE;
		ibo.flags = NPU_BO_FLAG_HOST_RW;
		g_simulate_iommu_coalesce = 1;
		CHECK("iommu_coalesced_bo_alloc_ok", npu_pci_bo_alloc(nd, &ibo) == 0);
		g_simulate_iommu_coalesce = 0;
		ext = (struct npu_pci_bo_ext *)xa_load(&priv->bo_xa, npu_pci_bo_key(&ibo));
		if (!ext) return 1;
		g_nsync_log = 0;
		CHECK("iommu_coalesced_subrange_ok", npu_pci_run_dma(nd, &ibo, 4096, 4096, false) == 0);
		CHECK("iommu_coalesced_syncs_orig_nents",
		      g_nsync_log == 2 && g_sync_log[0].sg == ext->sgt.sgl && g_sync_log[0].nents == 3);
		npu_pci_bo_free(nd, &ibo);
	}

	/* 4e. RING_HINT BO gets vmap() */
	{
		struct npu_bo rbo;
		memset(&rbo, 0, sizeof(rbo));
		rbo.nd = nd; rbo.size = 4096; rbo.alloc_size = 4096;
		rbo.flags = NPU_BO_FLAG_HOST_RW | NPU_BO_FLAG_RING_HINT;
		g_vmap_calls = 0;
		CHECK("ring_hint_bo_alloc_vmaps", npu_pci_bo_alloc(nd, &rbo) == 0 && g_vmap_calls == 1 && rbo.kvaddr != NULL);
		npu_pci_bo_free(nd, &rbo);
	}

	/* 4f. Live user BO unmapped in npu_pci_remove() BEFORE IOMMU detach; late bo_free safe */
	{
		struct npu_bo live_bo;
		memset(&live_bo, 0, sizeof(live_bo));
		live_bo.nd = nd; live_bo.size = 4096; live_bo.alloc_size = 4096;
		live_bo.flags = NPU_BO_FLAG_HOST_RW;
		CHECK("live_bo_alloc_ok", npu_pci_bo_alloc(nd, &live_bo) == 0);
		g_unmap_calls = 0;
		g_unmap_after_detach = 0;
		kref_get(&nd->refcount); /* simulate open npu_file holding nd */
		npu_pci_remove(&pdev);
		CHECK("remove_unmapped_before_iommu_detach", g_unmap_calls == 1 && g_unmap_after_detach == 0 && g_iommu_detached == 1);
		npu_pci_bo_free(nd, &live_bo);
		CHECK("late_bo_free_no_unmap_after_detach", g_unmap_after_detach == 0);
		npu_dev_put(nd);
	}

	/* 5. shutdown() resets HW, disables MSI, clears bus master */
	reset_sim_bar0();
	dma_addr_bits = 64u;
	CHECK("probe_for_shutdown_ok", npu_pci_probe(&pdev, &id) == 0);
	nd = g_probe_nd;
	npu_pci_driver.shutdown(&pdev);
	CHECK("shutdown_clears_msi_and_master",
	      g_bar0_words[NPU_PCI_MSI_ENABLE / 4u] == 0u &&
	      g_pci_clear_master_calls == 1 &&
	      READ_ONCE(nd->unregistered) == true);
	npu_pci_remove(&pdev);

	/* 6. Probe-time reset: an engine that never drains fails probe (and fences the device). */
	reset_sim_bar0();
	dma_addr_bits = 64u;
	g_idle_delay_polls = 0x7fffffff;
	rc = npu_pci_probe(&pdev, &id);
	CHECK("probe_fails_when_engine_never_idles", rc == -ETIMEDOUT && g_probe_nd == NULL);
	CHECK("probe_never_idle_clears_master_before_free",
	      g_pci_clear_master_calls >= 1 && g_seq_clear_master_first != 0 &&
	      g_seq_clear_master_first < g_seq_free_coherent_first);

	/* 7. A DMA engine that never reaches idle fails run_dma, fences bus mastering, wedges the device. */
	reset_sim_bar0();
	dma_addr_bits = 64u;
	CHECK("wedge_probe_ok", npu_pci_probe(&pdev, &id) == 0);
	nd = g_probe_nd;
	priv = (struct npu_pci_priv *)nd->bus_priv;
	{
		struct npu_bo wbo, nbo;
		int cm0;

		memset(&wbo, 0, sizeof(wbo));
		wbo.nd = nd; wbo.size = 2u * PAGE_SIZE; wbo.alloc_size = 2u * PAGE_SIZE;
		wbo.flags = NPU_BO_FLAG_HOST_RW;
		CHECK("wedge_bo_alloc_ok", npu_pci_bo_alloc(nd, &wbo) == 0);

		g_nsync_log = 0;
		g_idle_delay_polls = 0x7fffffff;
		cm0 = g_pci_clear_master_calls;
		rc = npu_pci_run_dma(nd, &wbo, 0, PAGE_SIZE, false);
		CHECK("c2h_never_idle_fails", rc == -ETIMEDOUT);
		CHECK("c2h_never_idle_clears_master", g_pci_clear_master_calls == cm0 + 1 && priv->hw_wedged);
		CHECK("c2h_never_idle_still_returns_cpu_ownership",
		      g_nsync_log == 2 && !g_sync_log[1].is_dev && g_sync_log[1].dir == DMA_FROM_DEVICE);

		g_idle_delay_polls = 0;
		cm0 = g_pci_clear_master_calls;
		CHECK("run_dma_c2h_after_wedge_eio", npu_pci_run_dma(nd, &wbo, 0, PAGE_SIZE, false) == -EIO);
		CHECK("run_dma_h2c_after_wedge_eio", npu_pci_run_dma(nd, &wbo, 0, PAGE_SIZE, true) == -EIO);
		CHECK("run_dma_partial_after_wedge_eio", npu_pci_run_dma(nd, &wbo, 5, 7, true) == -EIO);
		memset(&nbo, 0, sizeof(nbo));
		nbo.nd = nd; nbo.size = PAGE_SIZE; nbo.alloc_size = PAGE_SIZE; nbo.flags = NPU_BO_FLAG_HOST_RW;
		CHECK("bo_alloc_after_wedge_eio", npu_pci_bo_alloc(nd, &nbo) == -EIO);
		nbo.flags = NPU_BO_FLAG_DEVICE_ONLY;
		CHECK("bo_alloc_device_only_after_wedge_eio", npu_pci_bo_alloc(nd, &nbo) == -EIO);

		/* H2C path (aligned span) with a never-idle reader. */
		priv->hw_wedged = false;
		g_nsync_log = 0;
		g_idle_delay_polls = 0x7fffffff;
		cm0 = g_pci_clear_master_calls;
		rc = npu_pci_run_dma(nd, &wbo, 0, PAGE_SIZE, true);
		CHECK("h2c_never_idle_fails", rc == -ETIMEDOUT);
		CHECK("h2c_never_idle_clears_master", g_pci_clear_master_calls == cm0 + 1 && priv->hw_wedged);
		CHECK("h2c_never_idle_still_returns_cpu_ownership",
		      g_nsync_log == 2 && !g_sync_log[1].is_dev && g_sync_log[1].dir == DMA_TO_DEVICE);

		/* Unaligned (partial-beat) path fails the same way instead of reporting success. */
		priv->hw_wedged = false;
		g_idle_delay_polls = 0x7fffffff;
		cm0 = g_pci_clear_master_calls;
		rc = npu_pci_run_dma(nd, &wbo, 5, 7, false);
		CHECK("partial_beat_never_idle_fails", rc == -ETIMEDOUT && g_pci_clear_master_calls == cm0 + 1);

		g_idle_delay_polls = 0;
		priv->hw_wedged = false;
		CHECK("healthy_after_manual_unwedge_ok", npu_pci_run_dma(nd, &wbo, 0, PAGE_SIZE, false) == 0);
		npu_pci_bo_free(nd, &wbo);
	}
	npu_pci_remove(&pdev);

	/* 8. remove(): bus mastering stops (and the write is flushed) BEFORE any unmap / free; SKIP_CPU_SYNC. */
	reset_sim_bar0();
	dma_addr_bits = 64u;
	CHECK("remove_order_probe_ok", npu_pci_probe(&pdev, &id) == 0);
	nd = g_probe_nd;
	priv = (struct npu_pci_priv *)nd->bus_priv;
	{
		struct npu_bo lbo;
		struct npu_pci_bo_ext *ext;
		int stale = 0;

		memset(&lbo, 0, sizeof(lbo));
		lbo.nd = nd; lbo.size = PAGE_SIZE; lbo.alloc_size = PAGE_SIZE; lbo.flags = NPU_BO_FLAG_HOST_RW;
		g_swiotlb_sim = 1;
		CHECK("remove_order_bo_alloc_ok", npu_pci_bo_alloc(nd, &lbo) == 0);
		g_swiotlb_sim = 0;
		ext = (struct npu_pci_bo_ext *)xa_load(&priv->bo_xa, npu_pci_bo_key(&lbo));
		if (!ext) return 1;
		/* User-visible (mmap) CPU writes the stale zeroed bounce copy must NOT overwrite on unmap. */
		memset(ext->pages[0]->data, 0x77, 64);

		seq_reset();
		g_unmap_calls = 0;
		kref_get(&nd->refcount); /* simulate an open npu_file keeping nd alive past remove() */
		npu_pci_remove(&pdev);
		CHECK("remove_clear_master_before_first_unmap",
		      g_seq_clear_master_first != 0 && g_seq_unmap_first != 0 &&
		      g_seq_clear_master_first < g_seq_unmap_first);
		CHECK("remove_config_read_flushes_before_unmap",
		      g_seq_cfg_read_first > g_seq_clear_master_first &&
		      g_seq_cfg_read_first < g_seq_unmap_first);
		CHECK("remove_clear_master_before_free_coherent",
		      g_seq_cfg_read_first != 0 && g_seq_free_coherent_first != 0 &&
		      g_seq_cfg_read_first < g_seq_free_coherent_first);
		CHECK("remove_unmap_uses_skip_cpu_sync",
		      g_unmap_calls == 1 && (g_last_unmap_attrs & DMA_ATTR_SKIP_CPU_SYNC) != 0);
		for (u32 i = 0; i < 64u; ++i) if (ext->pages[0]->data[i] != 0x77u) stale++;
		CHECK("remove_unmap_keeps_user_visible_pages", stale == 0);
		npu_pci_bo_free(nd, &lbo);
		npu_dev_put(nd);
	}

	/* 9. Probe error path (core registration fails) also fences the device before freeing DMA buffers. */
	reset_sim_bar0();
	dma_addr_bits = 64u;
	g_fail_core_register = 1;
	rc = npu_pci_probe(&pdev, &id);
	CHECK("probe_error_returns_core_register_rc", rc == -EIO);
	CHECK("probe_error_clear_master_before_free_coherent",
	      g_seq_clear_master_first != 0 && g_seq_cfg_read_first > g_seq_clear_master_first &&
	      g_seq_free_coherent_first != 0 && g_seq_cfg_read_first < g_seq_free_coherent_first);

	/* 10. SWIOTLB: concurrent ops on disjoint ranges of one SG entry are serialized per BO. */
	reset_sim_bar0();
	dma_addr_bits = 64u;
	CHECK("race_probe_ok", npu_pci_probe(&pdev, &id) == 0);
	nd = g_probe_nd;
	run_swiotlb_race(nd, false, "c2h_c2h");
	run_swiotlb_race(nd, true, "c2h_h2c");
	npu_pci_remove(&pdev);

	/* 11. PCI ID table: dump every ID for the Python side to compare against the LitePCIe PHY set. */
	{
		int bad = 0;
		int n = 0;

		for (const struct pci_device_id *e = npu_pci_ids; e->vendor != 0u || e->device != 0u; ++e) {
			printf("PCIID 0x%04x\n", e->device);
			if (e->vendor != PCI_VENDOR_ID_XILINX) bad++;
			n++;
		}
		CHECK("pci_id_table_all_xilinx_vendor", bad == 0 && n > 0);
		CHECK("pci_id_table_registered_with_driver", npu_pci_driver.id_table == npu_pci_ids);
	}

	printf(g_fail ? "RESULT FAIL %d\n" : "RESULT OK\n", g_fail);
	return g_fail ? 1 : 0;
}
'''

def _cc_argv() -> list[str]:
    """`$CC` (may carry flags) else `gcc` from PATH; empty list when unavailable."""
    cc = os.environ.get("CC", "").strip()
    argv = shlex.split(cc) if cc else []
    if not argv:
        gcc = shutil.which("gcc")
        argv = [gcc] if gcc else []
    if argv and shutil.which(argv[0]) is None:
        return []
    return argv


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=600, **kw)


class KernelHostTestBase(unittest.TestCase):
    """Generates the kernel-API shim once per class under `get_build_dir()`."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cc = _cc_argv()
        if not cls.cc:
            raise unittest.SkipTest("no C compiler ($CC / gcc) available")
        base = get_build_dir("kernel_graph_uapi_test")
        base.mkdir(parents=True, exist_ok=True)
        cls.work = Path(tempfile.mkdtemp(dir=base))
        cls.addClassCleanup(shutil.rmtree, cls.work, ignore_errors=True)

        cls.shim = cls.work / "shim"
        (cls.shim / "linux").mkdir(parents=True)
        (cls.shim / "kshim.h").write_text(KSHIM_H)
        for name in SHIM_HEADERS:
            (cls.shim / "linux" / f"{name}.h").write_text('#include "../kshim.h"\n')
        # glibc's <errno.h>/<limits.h> pull in <linux/errno.h>/<linux/limits.h>: chain to the system copy.
        for name in ("errno", "limits"):
            (cls.shim / "linux" / f"{name}.h").write_text(
                f'#include_next <linux/{name}.h>\n#include "../kshim.h"\n')

        cls.kflags = [
            "-D__KERNEL__", "-DLITENPU_FREESTANDING=1", "-DLITENPU_DEFAULT_MAX_DEVICES=1",
            f"-I{cls.shim}", f"-I{KDIR}", f"-I{KDIR / 'include'}", f"-I{KDIR / 'core'}",
            f"-I{REPO_ROOT / 'driver' / 'include' / 'internal'}",
            f"-I{REPO_ROOT / 'driver' / 'common'}",
        ]

    @classmethod
    def _sanitizer_flags(cls) -> list[str]:
        probe = cls.work / "san_probe.c"
        probe.write_text("int main(void){return 0;}\n")
        flags = ["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined"]
        r = _run(cls.cc + flags + [str(probe), "-o", str(cls.work / "san_probe")])
        if r.returncode != 0:
            raise unittest.SkipTest("compiler lacks -fsanitize=address,undefined: " + r.stderr[-200:])
        return flags

    def _build_run(self, name: str, source: str, args: list[str] | None = None,
                   sanitize: bool = True, extra_flags: list[str] | None = None) -> str:
        src = self.work / f"{name}.c"
        src.write_text(source)
        exe = self.work / name
        san = self._sanitizer_flags() if sanitize else []
        cmd = (self.cc + ["-g", "-O1", "-Wall", "-Wextra", "-Wno-unused-function",
                          "-Wno-unused-parameter", "-Wno-format"] + san + (extra_flags or []) +
               self.kflags + [str(src), "-o", str(exe)])
        r = _run(cmd)
        self.assertEqual(r.returncode, 0, f"compile {name} failed:\n{r.stderr}")
        r = _run([str(exe)] + (args or []))
        self.assertEqual(r.returncode, 0, f"{name} {args} failed:\n{r.stdout}\n{r.stderr}")
        self.assertIn("RESULT OK", r.stdout)
        self.assertNotIn("FAIL", r.stdout)
        return r.stdout


class TestUapiAbi(KernelHostTestBase):
    def _expected_ioctl(self, dir_: int, nr: int, struct: str) -> int:
        return (dir_ << 30) | (UAPI_SIZES[struct] << 16) | (_NPU_IOC_MAGIC << 8) | nr

    def _check(self, out: str) -> None:
        sizes = {}
        ioctls = {}
        for line in out.splitlines():
            parts = line.split()
            if parts[:1] == ["sizeof"]:
                sizes[parts[1]] = int(parts[2])
            elif parts[:1] == ["ioctl"]:
                ioctls[parts[1]] = int(parts[2], 16)
        self.assertEqual(sizes, UAPI_SIZES)
        for macro, (d, nr, struct) in UAPI_IOCTLS.items():
            self.assertEqual(ioctls[macro], self._expected_ioctl(d, nr, struct), macro)
        self.assertIn("offsetof submit.fence_id 28", out)
        self.assertIn("offsetof batch.group_fence 24", out)
        self.assertIn("offsetof wait.hw_cycles 16", out)
        for line in (
            "offsetof telemetry.cores 104",
            "offsetof telemetry.bus_type 20",
            "offsetof telemetry.h2c_bytes 40",
            "offsetof core.stall_cycles 8",
            "offsetof core.watchdog_resets 36",
            "offsetof client.comm 8",
            "offsetof client.memory_bytes 24",
            "offsetof client.per_core_busy_cycles 72",
            "offsetof client.per_core_active_jobs 136",
            "offsetof clients_query.clients_ptr 0",
            "offsetof clients_query.num_clients 12",
            "offsetof hw_info.info_flags 8",
            "offsetof hw_info.hw_config_id 76",
            "offsetof hw_info.sys_clk_hz 88",
            "offsetof hw_info.npu_clk_hz 96",
            "offsetof hw_info.vram_bytes 104",
            "offsetof hw_info.onchip_per_core_bytes 112",
            "offsetof hw_info.onchip_total_bytes 120",
            "offsetof hw_info.mem_total_bytes 128",
            "offsetof hw_info.reserved 136",
            "hw_info flags CLOCKS_VALID 1 MONOTONIC 2 ASYNC 4 CONFIG_ID 8 MASK 15",
            "telemetry consts MAX_CLIENTS 1024 BUS_UNKNOWN 0 BUS_PCI 1 BUS_PLATFORM 2",
        ):
            self.assertIn(line, out)
        for line in (
            "offsetof reloc_v2.template_index 0",
            "offsetof reloc_v2.field_offset 4",
            "offsetof reloc_v2.offset 8",
            "offsetof reloc_v2.width 16",
            "offsetof reloc_v2.kind 17",
            "offsetof reloc_v2.space_id 18",
            "offsetof reloc_v2.flags 19",
            "offsetof reloc_v2.reserved 20",
            "offsetof graph_v2.descs_ptr 0",
            "offsetof graph_v2.relocs_ptr 8",
            "offsetof graph_v2.num_descs 16",
            "offsetof graph_v2.num_relocs 20",
            "offsetof graph_v2.required_features 24",
            "offsetof graph_v2.flags 28",
            "offsetof graph_v2.graph_handle 32",
            "offsetof graph_v2.used_space_mask 36",
            "offsetof graph_v2.abi_version 40",
            "offsetof graph_v2.struct_size 44",
            "offsetof graph_v2.reserved0 48",
            "offsetof graph_v2.reserved1 52",
        ):
            self.assertIn(line, out)
        for line in (
            "offsetof bo_rw.abi_version 0",
            "offsetof bo_rw.struct_size 4",
            "offsetof bo_rw.bo_handle 8",
            "offsetof bo_rw.flags 12",
            "offsetof bo_rw.bo_offset 16",
            "offsetof bo_rw.user_ptr 24",
            "offsetof bo_rw.size 32",
            "offsetof bo_rw.reserved 40",
            "offsetof bo_query.abi_version 0",
            "offsetof bo_query.struct_size 4",
            "offsetof bo_query.bo_handle 8",
            "offsetof bo_query.flags 12",
            "offsetof bo_query.size 16",
            "offsetof bo_query.alloc_size 24",
            "offsetof bo_query.align 32",
            "offsetof bo_query.memory_kind 40",
            "offsetof bo_query.usage 44",
            "offsetof bo_query.can_mmap 48",
            "offsetof bo_query.can_sync 52",
            "offsetof bo_query.reserved 56",
            "offsetof bo_userptr.abi_version 0",
            "offsetof bo_userptr.struct_size 4",
            "offsetof bo_userptr.user_ptr 8",
            "offsetof bo_userptr.size 16",
            "offsetof bo_userptr.usage 24",
            "offsetof bo_userptr.flags 28",
            "offsetof bo_userptr.bo_handle 32",
            "offsetof bo_userptr.reserved 36",
            "bo_v4 consts ACCESS_MASK 3 MEM_UNK 0 MEM_HOST 1 MEM_DEV 2 MEM_UPTR 3 MEM_DMA 4 UP_W 1 UP_MASK 1",
        ):
            self.assertIn(line, out)
        self.assertIn("const ABI 4 MAXBATCH 1024 MAXREPEAT 4096 MAXDESCS 65536 RELOCS 4096 GROUP_FENCE 2", out)
        self.assertIn("batch flags MASK 2 GROUP_FENCE 2 SPREAD_REMOVED 1", out)
        self.assertIn("reloc consts W32 32 W64 64 ABS 0 BASE_PLUS 1", out)
        for s in sizes.values():
            self.assertEqual(s % 8, 0)

    def _compile_run(self, name: str, extra: list[str]) -> str:
        src = self.work / f"{name}.c"
        src.write_text(UAPI_C)
        exe = self.work / name
        r = _run(self.cc + ["-Wall", "-Wextra", "-Werror", f"-I{KDIR / 'include'}"] + extra +
                 [str(src), "-o", str(exe)])
        self.assertEqual(r.returncode, 0, r.stderr)
        r = _run([str(exe)])
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout

    def test_uapi_user_mode(self) -> None:
        self._check(self._compile_run("uapi_user", []))

    def test_uapi_kernel_mode_with_linux_shims(self) -> None:
        """`__KERNEL__` branch: provide `<linux/types.h>` / `<linux/ioctl.h>` shims."""
        shim = self.work / "uapi_shim" / "linux"
        shim.mkdir(parents=True)
        (shim / "types.h").write_text("#include <stdint.h>\n")
        # `<asm/ioctl.h>` provides _IOR/_IOW/_IOWR (+ the size check macro) without recursing into this shim.
        (shim / "ioctl.h").write_text(
            "#include <asm/ioctl.h>\n#ifndef _IOC_TYPECHECK\n#define _IOC_TYPECHECK(t) (sizeof(t))\n#endif\n")
        self._check(self._compile_run(
            "uapi_kernel", ["-D__KERNEL__", f"-I{self.work / 'uapi_shim'}"]))

    def test_uapi_layout_static_asserts_native_and_rv32(self) -> None:
        """Fixed-width/8B-aligned UAPI v4 (all v1..v4 cmds) snapshots compile on LP64 and RV32."""
        asserts = [
            "NPU_UAPI_ABI_VERSION == 4u",
            "NPU_UAPI_MAX_CLIENTS == 1024u",
            "NPU_BUS_TYPE_UNKNOWN == 0u",
            "NPU_BUS_TYPE_PCI == 1u",
            "NPU_BUS_TYPE_PLATFORM == 2u",
            "NPU_BATCH_FLAG_MASK == NPU_BATCH_GROUP_FENCE",
            "(NPU_BATCH_FLAG_MASK & NPU_BATCH_SPREAD_REMOVED) == 0u",
            "NPU_HW_INFO_FLAG_CLOCKS_VALID == (1u << 0)",
            "NPU_HW_INFO_FLAG_MONOTONIC_TELEMETRY == (1u << 1)",
            "NPU_HW_INFO_FLAG_CLOCK_DOMAIN_ASYNC == (1u << 2)",
            "NPU_HW_INFO_FLAG_CONFIG_ID_VALID == (1u << 3)",
            "NPU_HW_INFO_FLAG_MASK == 0xFu",
            "NPU_BO_FLAG_ACCESS_MASK == (NPU_BO_FLAG_HOST_RW | NPU_BO_FLAG_DEVICE_ONLY)",
            "NPU_BO_MEM_KIND_UNKNOWN == 0u",
            "NPU_BO_MEM_KIND_HOST_VISIBLE == 1u",
            "NPU_BO_MEM_KIND_DEVICE_ONLY == 2u",
            "NPU_BO_MEM_KIND_IMPORTED_USERPTR == 3u",
            "NPU_BO_MEM_KIND_IMPORTED_DMABUF == 4u",
            "NPU_BO_RW_FLAG_MASK == 0u",
            "NPU_BO_QUERY_FLAG_MASK == 0u",
            "NPU_BO_USERPTR_FLAG_WRITE == (1u << 0)",
            "NPU_BO_USERPTR_FLAG_MASK == NPU_BO_USERPTR_FLAG_WRITE",
        ]
        for name, size in sorted(UAPI_SIZES.items()):
            asserts.append(f"sizeof(struct {name}) == {size}u")
        for macro, (d, nr, struct) in sorted(UAPI_IOCTLS.items()):
            exp = self._expected_ioctl(d, nr, struct)
            asserts.append(f"(unsigned long)({macro}) == 0x{exp:08x}UL")
        bo_rw_offsets = {
            "abi_version": 0, "struct_size": 4, "bo_handle": 8, "flags": 12,
            "bo_offset": 16, "user_ptr": 24, "size": 32, "reserved": 40,
        }
        for field, off in bo_rw_offsets.items():
            asserts.append(f"offsetof(struct npu_ioc_bo_rw, {field}) == {off}u")
        bo_query_offsets = {
            "abi_version": 0, "struct_size": 4, "bo_handle": 8, "flags": 12,
            "size": 16, "alloc_size": 24, "align": 32, "memory_kind": 40,
            "usage": 44, "can_mmap": 48, "can_sync": 52, "reserved": 56,
        }
        for field, off in bo_query_offsets.items():
            asserts.append(f"offsetof(struct npu_ioc_bo_query, {field}) == {off}u")
        bo_userptr_offsets = {
            "abi_version": 0, "struct_size": 4, "user_ptr": 8, "size": 16,
            "usage": 24, "flags": 28, "bo_handle": 32, "reserved": 36,
        }
        for field, off in bo_userptr_offsets.items():
            asserts.append(f"offsetof(struct npu_ioc_bo_import_userptr, {field}) == {off}u")
        hw_info_offsets = {
            "abi_version": 0, "struct_size": 4, "info_flags": 8,
            "num_cores": 12, "hw_abi_version": 16, "drv_version": 20,
            "tile_m": 24, "tile_n": 28, "tile_k": 32, "simd_k": 36,
            "lanes_n": 40, "dma_bytes": 44, "feature_mask": 48,
            "feature_mask_any": 52, "dtype_mask": 56, "cmdq_fifo_depth": 60,
            "max_ring_order": 64, "mem_is_device_local": 68,
            "phys_addr_bits": 72, "hw_config_id": 76, "reserved0": 80,
            "sys_clk_hz": 88, "npu_clk_hz": 96, "vram_bytes": 104,
            "onchip_per_core_bytes": 112, "onchip_total_bytes": 120,
            "mem_total_bytes": 128, "reserved": 136,
        }
        for field, off in hw_info_offsets.items():
            asserts.append(f"offsetof(struct npu_ioc_hw_info, {field}) == {off}u")
        telemetry_offsets = {
            "abi_version": 0, "struct_size": 4, "timestamp_ns": 8,
            "num_cores": 16, "bus_type": 20, "mem_total_bytes": 24,
            "mem_free_bytes": 32, "h2c_bytes": 40, "c2h_bytes": 48,
            "submitted_jobs": 56, "completed_jobs": 64, "failed_jobs": 72,
            "active_jobs": 80, "peak_qdepth": 84, "watchdog_resets": 88,
            "reserved0": 92, "reserved1": 96, "cores": 104,
        }
        for field, off in telemetry_offsets.items():
            asserts.append(f"offsetof(struct npu_ioc_telemetry, {field}) == {off}u")
        core_offsets = {
            "busy_cycles": 0, "stall_cycles": 8, "completed_jobs": 16,
            "active_jobs": 24, "in_flight_descs": 28, "queued_descs": 32,
            "watchdog_resets": 36, "reset_epoch": 40, "reserved0": 44,
            "reserved1": 48, "reserved2": 52,
        }
        for field, off in core_offsets.items():
            asserts.append(f"offsetof(struct npu_ioc_core_telemetry, {field}) == {off}u")
        client_offsets = {
            "tgid": 0, "pid": 4, "comm": 8, "memory_bytes": 24,
            "bo_count": 32, "submitted_jobs": 40, "completed_jobs": 48,
            "failed_jobs": 56, "active_jobs": 64, "reserved0": 68,
            "per_core_busy_cycles": 72, "per_core_active_jobs": 136,
        }
        for field, off in client_offsets.items():
            asserts.append(f"offsetof(struct npu_ioc_client_telemetry, {field}) == {off}u")
        query_offsets = {
            "clients_ptr": 0, "max_clients": 8, "num_clients": 12,
            "abi_version": 16, "struct_size": 20,
        }
        for field, off in query_offsets.items():
            asserts.append(f"offsetof(struct npu_ioc_clients_query, {field}) == {off}u")
        v2_reloc_offsets = {
            "template_index": 0, "field_offset": 4, "offset": 8, "width": 16,
            "kind": 17, "space_id": 18, "flags": 19, "reserved": 20,
        }
        for field, off in v2_reloc_offsets.items():
            asserts.append(f"offsetof(struct npu_graph_reloc_v2, {field}) == {off}u")
        v2_ioc_offsets = {
            "descs_ptr": 0, "relocs_ptr": 8, "num_descs": 16, "num_relocs": 20,
            "required_features": 24, "flags": 28, "graph_handle": 32,
            "used_space_mask": 36, "abi_version": 40, "struct_size": 44,
            "reserved0": 48, "reserved1": 52,
        }
        for field, off in v2_ioc_offsets.items():
            asserts.append(f"offsetof(struct npu_ioc_graph_create_v2, {field}) == {off}u")
        src_text = (
            "#include <stddef.h>\n"
            '#include "uapi/litenpu.h"\n'
            + "".join(
                f"typedef char sa_{i}[( {cond} ) ? 1 : -1];\n"
                for i, cond in enumerate(asserts)
            )
            + "int litenpu_uapi_layout_probe(void) { return 0; }\n"
        )
        src = self.work / "uapi_layout_snapshot.c"
        src.write_text(src_text, encoding="utf-8")
        # Native compile.
        native_obj = self.work / "uapi_layout_snapshot_native.o"
        proc = _run(self.cc + ["-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic",
                               f"-I{KDIR / 'include'}", "-c", str(src), "-o", str(native_obj)])
        self.assertEqual(proc.returncode, 0, f"native UAPI layout compile failed:\n{proc.stderr}")
        # RV32 ILP32 32-bit compile (freestanding shim headers so no libc dependency).
        rv_cc = shutil.which("riscv64-unknown-elf-gcc")
        if not rv_cc:
            self.skipTest("riscv64-unknown-elf-gcc unavailable for RV32 UAPI layout check")
        rv_inc = self.work / "rv32_uapi_inc"
        (rv_inc / "sys").mkdir(parents=True, exist_ok=True)
        (rv_inc / "stdint.h").write_text(
            "#ifndef _RV32_STDINT_H\n#define _RV32_STDINT_H\n"
            "typedef __INT8_TYPE__ int8_t; typedef __UINT8_TYPE__ uint8_t;\n"
            "typedef __INT16_TYPE__ int16_t; typedef __UINT16_TYPE__ uint16_t;\n"
            "typedef __INT32_TYPE__ int32_t; typedef __UINT32_TYPE__ uint32_t;\n"
            "typedef __INT64_TYPE__ int64_t; typedef __UINT64_TYPE__ uint64_t;\n"
            "#endif\n", encoding="utf-8")
        (rv_inc / "stddef.h").write_text(
            "#ifndef _RV32_STDDEF_H\n#define _RV32_STDDEF_H\n"
            "typedef __SIZE_TYPE__ size_t;\n#define offsetof(t, m) __builtin_offsetof(t, m)\n"
            "#endif\n", encoding="utf-8")
        (rv_inc / "sys" / "ioctl.h").write_text(
            "#ifndef _RV32_SYS_IOCTL_H\n#define _RV32_SYS_IOCTL_H\n"
            "#define _IOC(d,t,n,s) ((((unsigned long)(d))<<30)|(((unsigned long)(s))<<16)|(((unsigned long)(t))<<8)|((unsigned long)(n)))\n"
            "#define _IO(t,n) _IOC(0u,(t),(n),0u)\n"
            "#define _IOR(t,n,s) _IOC(2u,(t),(n),sizeof(s))\n"
            "#define _IOW(t,n,s) _IOC(1u,(t),(n),sizeof(s))\n"
            "#define _IOWR(t,n,s) _IOC(3u,(t),(n),sizeof(s))\n"
            "#endif\n", encoding="utf-8")
        rv_obj = self.work / "uapi_layout_snapshot_rv32.o"
        proc = _run([rv_cc, "-march=rv32im", "-mabi=ilp32", "-ffreestanding",
                     "-std=c99", "-Wall", "-Wextra", "-Werror",
                     f"-I{rv_inc}", f"-I{KDIR / 'include'}", "-c", str(src), "-o", str(rv_obj)])
        self.assertEqual(proc.returncode, 0, f"RV32 UAPI layout compile failed:\n{proc.stderr}")
        self.assertTrue(rv_obj.is_file())


class TestGraphValidator(KernelHostTestBase):
    def _assert_parity(self, out: str) -> None:
        """Compare every kernel wrapper result against the generated Python evaluator."""
        lines = [ln for ln in out.splitlines() if ln.startswith("PARITY ")]
        self.assertGreater(len(lines), 40)
        seen: set[str] = set()
        for line in lines:
            parts = line.split()
            self.assertEqual(parts[0], "PARITY")
            name = parts[1]
            seen.add(name)
            fields: dict[str, str] = {}
            for tok in parts[2:]:
                key, value = tok.split("=", 1)
                fields[key] = value
            words = tuple(int(x, 16) for x in fields["words"].split(","))
            self.assertEqual(len(words), 16, name)
            geom = tuple(int(x) for x in fields["geom"].split(","))
            self.assertEqual(len(geom), 6, name)
            # Match the kernel's generated-default fallback for zero geometry fields.
            tm, tn, tk, simd, lanes, dma = (
                geom[0] or cap_gen.GEOMETRY_DEFAULT_TILE_M,
                geom[1] or cap_gen.GEOMETRY_DEFAULT_TILE_N,
                geom[2] or cap_gen.GEOMETRY_DEFAULT_TILE_K,
                geom[3] or cap_gen.GEOMETRY_DEFAULT_SIMD_K,
                geom[4] or cap_gen.GEOMETRY_DEFAULT_LANES_N,
                geom[5] or cap_gen.GEOMETRY_DEFAULT_DMA_BYTES,
            )
            featmask = int(fields["featmask"])
            dtmask = int(fields["dtmask"])
            onchip = int(fields["onchip"])
            c_rc = int(fields["rc"])
            c_feats = int(fields["feats"])
            c_mask = int(fields["mask"])
            c_min = tuple(int(x) for x in fields["min"].split(","))
            self.assertEqual(len(c_min), 6, name)

            res = hwd.evaluate_descriptor(
                words,
                tile_m=tm, tile_n=tn, tile_k=tk, simd_k=simd,
                lanes_n=lanes, dma_bytes=dma,
                feature_mask=featmask, dtype_mask=dtmask,
                onchip_bytes=onchip, check_config=True,
            )
            if res.ok:
                self.assertEqual(c_rc, 0, name)
                self.assertEqual(c_feats, res.required_features, name)
                self.assertEqual(c_mask, res.used_space_mask, name)
                self.assertEqual(c_min, tuple(res.min_space_bytes[1:7]), name)
            else:
                expected_rc = (
                    -errno.EACCES if res.error == "EACCES" else -errno.EINVAL
                )
                self.assertEqual(
                    c_rc, expected_rc,
                    f"{name}: Python error={res.error} id={res.error_id}",
                )
                self.assertEqual(
                    (c_feats, c_mask, c_min), (0, 0, (0,) * 6)
                )
        self.assertTrue({
            "op_set_base_desc_ok",
            "op_nop_fence_desc_ok",
            "im2col_cblks_x_tk_eq_stride",
            "gemm_epi_pc0",
            "gather_rows",
            "norm_op10_pc0",
            "dma_resize_nn",
            "dma_resize_pixel_bound",
            "bad_geometry_simd",
            "bad_dtype_mask",
            "bad_feature_lowbit",
            "onchip_overflow",
            "onchip_zero_capacity",
            "raw_space",
            "offset_span_overflow",
            "zero_geometry_defaults",
        }.issubset(seen), sorted(seen))

    def test_graph_validator_asan_dma16(self) -> None:
        out = self._build_run("graph_harness16", GRAPH_HARNESS_C, ["16"])
        for name in (
            "im2col_c_blks_x_tk_gt_stride_rejected",
            "w4_group_num_grps_no_u32_wrap",
            "spatial_stride_dma_unaligned_rejected",
            "bad_geometry_simd_rejected",
            "onchip_overflow_eacces",
        ):
            self.assertIn(f"PASS {name}", out)
        self._assert_parity(out)

    def test_graph_validator_asan_dma64(self) -> None:
        out = self._build_run("graph_harness64", GRAPH_HARNESS_C, ["64"])
        for name in (
            "gather_rows_index_span",
            "elemwise_op5_epi_span",
            "resize_pixel_bytes_bound_rejected",
            "layernorm_aux_nonzero_rejected",
            "offset_span_overflow_rejected",
        ):
            self.assertIn(f"PASS {name}", out)
        self._assert_parity(out)

    def test_graph_validator_asan_non_pow2_dma12(self) -> None:
        out = self._build_run("graph_harness12", GRAPH_HARNESS_C, ["12"])
        for name in (
            "lp_hwd_align_span_u64_non_pow2",
            "w4_group_k_le_groupsize",
            "w4_group_num_grps_no_u32_wrap",
            "gather_in_stride_unaligned_rejected",
            "bad_feature_lowbit_rejected",
        ):
            self.assertIn(f"PASS {name}", out)
        self._assert_parity(out)


class TestQueueFenceLifecycle(KernelHostTestBase):
    def test_fence_lifetime_and_batch_unwind_asan(self) -> None:
        out = self._build_run("queue_harness", QUEUE_HARNESS_C)
        for name in ("waiter_B_unregister_returns_false",
                     "batch_group_reg_failure_wait_before_bo_put",
                     "batch_sub_only_ok", "wait_second_enoent",
                     "batch_spread_removed_eopnotsupp",
                     "batch_spread_removed_no_side_effects",
                     "batch_group_fence_with_spread_eopnotsupp",
                     "batch_unknown_flag_einval",
                     "batch_unknown_precedence_einval",
                     "batch_group_fence_no_out_ok",
                     "irq_surprise_ff_immediate_bailout", "irq_bounded_16_iters",
                     "c2h_err_propagated_waiter_a",
                     "c2h_err_second_waiter_sees_cached_err",
                     "c2h_skipped_on_hw_error"):
            self.assertIn(f"PASS {name}", out)


class TestKernelKmemAndDevLifecycle(KernelHostTestBase):
    def test_kmem_alloc_sync_and_dev_release_asan(self) -> None:
        out_kmem = self._build_run("kmem_ops_harness", KMEM_OPS_HARNESS_C)
        for name in ("pool_init_ok", "kmem_alloc_calls_bo_alloc",
                     "kmem_subrange_sync_to_dev_passes_real_bo_and_off",
                     "kmem_subrange_sync_from_dev_passes_real_bo_and_off",
                     "kmem_untracked_fallback_off0",
                     "kmem_free_calls_bo_free"):
            self.assertIn(f"PASS {name}", out_kmem)

        out_rel = self._build_run("main_release_harness", MAIN_RELEASE_HARNESS_C)
        for name in (
            "dev_alloc_ok", "dev_release_ordering", "dev_release_invoked_once",
            "dispatch_bo_create_v4", "dispatch_bo_sync_v4",
            "dispatch_bo_import_dmabuf", "dispatch_bo_export_dmabuf",
            "dispatch_bo_write", "dispatch_bo_read", "dispatch_bo_query",
            "dispatch_bo_import_userptr", "dispatch_unknown_enotty",
        ):
            self.assertIn(f"PASS {name}", out_rel)

    def test_uapi_v4_bo_dispatch_and_validation_asan(self) -> None:
        out = self._build_run("uapi_v4_bo_harness", UAPI_V4_BO_HARNESS_C)
        for name in (
            "bo_create_host_rw_ok",
            "bo_create_host_rw_ring_align_ok",
            "bo_create_device_only_ok",
            "bo_create_device_only_align_ok",
            "bo_create_foreign_ok",
            "bo_create_reject_both_flags_einval",
            "bo_create_reject_both_with_ring_einval",
            "bo_create_reject_zero_flags_einval",
            "bo_create_reject_ring_without_access_einval",
            "bo_create_reject_unknown_flag_einval",
            "bo_create_reject_reserved_nonzero_einval",
            "bo_map_host_rw_ok",
            "bo_map_device_only_einval",
            "bo_sync_host_rw_ok",
            "bo_sync_device_only_to_dev_eopnotsupp",
            "bo_sync_device_only_from_dev_eopnotsupp",
            "bo_sync_bad_dir_einval",
            "bo_sync_unknown_handle_enoent",
            "bo_sync_foreign_handle_eperm",
            "bo_query_host_rw_ok",
            "bo_query_no_internal_leak",
            "bo_query_host_custom_align_ok",
            "bo_query_device_only_ok",
            "bo_query_device_only_custom_align_ok",
            "bo_query_reject_abi_v3",
            "bo_query_reject_bad_size",
            "bo_query_reject_nonzero_flags",
            "bo_query_reject_reserved0",
            "bo_query_reject_reserved1",
            "bo_query_reject_zero_handle",
            "bo_query_unknown_handle_enoent",
            "bo_query_foreign_handle_eperm",
            "bo_write_null_hook_eopnotsupp",
            "bo_read_null_hook_eopnotsupp",
            "bo_write_wired_hook_ok",
            "bo_read_wired_hook_ok",
            "bo_rw_reject_abi_v3",
            "bo_rw_reject_bad_size",
            "bo_rw_reject_nonzero_flags",
            "bo_rw_reject_reserved0",
            "bo_rw_reject_reserved1",
            "bo_rw_reject_null_user_ptr",
            "bo_rw_reject_zero_size",
            "bo_rw_reject_bo_offset_overflow",
            "bo_rw_reject_user_ptr_overflow",
            "bo_rw_reject_oob_range",
            "bo_rw_reject_unknown_handle_enoent",
            "bo_rw_reject_foreign_handle_eperm",
            "bo_userptr_null_hook_eopnotsupp",
            "bo_userptr_device_local_eopnotsupp",
            "bo_userptr_wired_hook_ok",
            "bo_userptr_reject_abi_v3",
            "bo_userptr_reject_bad_size",
            "bo_userptr_reject_reserved",
            "bo_userptr_reject_unknown_flags",
            "bo_userptr_reject_bad_usage",
            "bo_userptr_reject_null_ptr",
            "bo_userptr_reject_unaligned_ptr",
            "bo_userptr_reject_zero_size",
            "bo_userptr_reject_addr_overflow",
            "dmabuf_import_eopnotsupp",
            "dmabuf_export_eopnotsupp",
            "unknown_ioctl_enotty",
        ):
            with self.subTest(check=name):
                self.assertIn(f"PASS {name}", out)


# Every Xilinx PCI device ID the upstream LitePCIe PHYs can emit (`S7PCIEPHY` / `USPCIEPHY` /
# `USPPCIEPHY`: `<family base> + nlanes` computed in decimal, then read by Vivado as hex digits).
LITEPCIE_XILINX_DEVICE_IDS = frozenset({
    0x7021, 0x7022, 0x7024, 0x7028,                              # 7-Series Gen2 x1/x2/x4/x8
    0x8021, 0x8022, 0x8024, 0x8028,                              # UltraScale Gen2 x1/x2/x4/x8
    0x8031, 0x8032, 0x8034, 0x8038,                              # UltraScale Gen3 x1/x2/x4/x8
    0x9021, 0x9022, 0x9024, 0x9028, 0x9036,                      # UltraScale+ Gen2 x1/x2/x4/x8/x16
    0x9031, 0x9032, 0x9034, 0x9038, 0x9046,                      # UltraScale+ Gen3 x1/x2/x4/x8/x16
    0x9041, 0x9042, 0x9044, 0x9048, 0x9056,                      # UltraScale+ Gen4 x1/x2/x4/x8/x16
})


class TestPciBusDriver(KernelHostTestBase):
    _pci_out: str | None = None

    def _pci_harness_out(self) -> str:
        """Compile + run the PCI harness once per class (ASAN+UBSAN, `-pthread` for the race test)."""
        cls = type(self)
        if cls._pci_out is None:
            cls._pci_out = self._build_run("pci_harness", PCI_HARNESS_C, extra_flags=["-pthread"])
        return cls._pci_out

    def _assert_pass(self, names) -> None:
        out = self._pci_harness_out()
        for name in names:
            with self.subTest(check=name):
                self.assertIn(f"PASS {name}", out)

    def test_pci_dma_scrub_subrange_rmw_and_unplug_asan(self) -> None:
        self._assert_pass((
            "dma_addr_bits_48_rejected",
            "dma_addr_bits_32_mask_only",
            "dma_addr_bits_32_coherent_overflow",
            "sg_above_4g_rejected_eoverflow",
            "dev_only_vram_scrubbed",
            "user_bo_vram_scrubbed",
            "bo_alloc_sync_for_cpu",
            "subrange_c2h_syncs_only_sg1_bidir_then_from",
            "c2h_timeout_drained_and_synced_for_cpu",
            "h2c_timeout_drained_and_synced_for_cpu",
            "interior_unaligned_h2c_preserves_neighbors",
            "interior_unaligned_c2h_preserves_neighbors",
            "tail_rounding_used_sg_not_bounce",
            "single_beat_edge_h2c_preserves_16_17",
            "single_beat_edge_c2h_preserves_16_17",
            "iommu_coalesced_syncs_orig_nents",
            "ring_hint_bo_alloc_vmaps",
            "remove_unmapped_before_iommu_detach",
            "late_bo_free_no_unmap_after_detach",
            "shutdown_clears_msi_and_master",
        ))

    def test_pci_stuck_dma_engine_fails_transfer_and_fences_device(self) -> None:
        """A drain timeout must fail `run_dma`, clear bus mastering and wedge further DMA (`-EIO`)."""
        self._assert_pass((
            "probe_fails_when_engine_never_idles",
            "probe_never_idle_clears_master_before_free",
            "wedge_probe_ok",
            "c2h_never_idle_fails",
            "c2h_never_idle_clears_master",
            "c2h_never_idle_still_returns_cpu_ownership",
            "run_dma_c2h_after_wedge_eio",
            "run_dma_h2c_after_wedge_eio",
            "run_dma_partial_after_wedge_eio",
            "bo_alloc_after_wedge_eio",
            "bo_alloc_device_only_after_wedge_eio",
            "h2c_never_idle_fails",
            "h2c_never_idle_clears_master",
            "h2c_never_idle_still_returns_cpu_ownership",
            "partial_beat_never_idle_fails",
            "healthy_after_manual_unwedge_ok",
        ))

    def test_pci_remove_and_probe_error_quiesce_bus_master_before_unmap_free(self) -> None:
        self._assert_pass((
            "remove_clear_master_before_first_unmap",
            "remove_config_read_flushes_before_unmap",
            "remove_clear_master_before_free_coherent",
            "remove_unmap_uses_skip_cpu_sync",
            "remove_unmap_keeps_user_visible_pages",
            "probe_error_returns_core_register_rc",
            "probe_error_clear_master_before_free_coherent",
        ))

    def test_pci_swiotlb_sync_sequence_is_serialized_per_bo(self) -> None:
        """Whole-SG-entry SWIOTLB syncs of two ops on disjoint ranges of one entry must not interleave."""
        names = []
        for tag in ("c2h_c2h", "c2h_h2c"):
            names += [f"race_{tag}_{leaf}" for leaf in (
                "bo_alloc_ok", "both_ops_ok", "op2_blocked_until_op1_done",
                "sync_order_dev_cpu_dev_cpu", "op1_data_not_clobbered", "op2_data_intact")]
        self._assert_pass(["race_probe_ok"] + names)

    def test_pci_id_table_covers_every_litepcie_xilinx_phy(self) -> None:
        out = self._pci_harness_out()
        self._assert_pass(("pci_id_table_all_xilinx_vendor", "pci_id_table_registered_with_driver"))
        ids = [int(line.split()[1], 16) for line in out.splitlines() if line.startswith("PCIID ")]
        self.assertEqual(len(ids), len(set(ids)), f"duplicate PCI IDs in npu_pci_ids[]: {sorted(ids)}")
        self.assertEqual(set(ids), LITEPCIE_XILINX_DEVICE_IDS,
                         f"missing={sorted(LITEPCIE_XILINX_DEVICE_IDS - set(ids))} "
                         f"extra={sorted(set(ids) - LITEPCIE_XILINX_DEVICE_IDS)}")
        # IDs the previous hand-picked table already matched must stay.
        for keep in (0x7021, 0x7022, 0x7024, 0x9024, 0x9034):
            self.assertIn(keep, ids)

    def test_pci_id_table_matches_installed_litepcie_kernel_config(self) -> None:
        """Cross-check against upstream `litepcie/software/kernel/config.h` when LitePCIe is installed."""
        import importlib.util
        import re

        spec = importlib.util.find_spec("litepcie")
        if spec is None or not spec.submodule_search_locations:
            self.skipTest("litepcie not installed")
        cfg = Path(next(iter(spec.submodule_search_locations))) / "software" / "kernel" / "config.h"
        if not cfg.is_file():
            self.skipTest("litepcie kernel config.h not found")
        upstream = {int(m.group(1), 16)
                    for m in re.finditer(r"#define\s+PCIE_XILINX_DEVICE_ID_\w+\s+(0x[0-9a-fA-F]+)",
                                         cfg.read_text())}
        self.assertTrue(upstream, "no PCIE_XILINX_DEVICE_ID_* found upstream")
        out = self._pci_harness_out()
        ids = {int(line.split()[1], 16) for line in out.splitlines() if line.startswith("PCIID ")}
        self.assertEqual(upstream - ids, set(), "npu_pci_ids[] misses IDs the LitePCIe PHYs can emit")


class TestKernelSourcesCompileAgainstShim(KernelHostTestBase):
    SOURCES = [
        "core/npu_main.c", "core/npu_mem.c", "core/npu_graph.c",
        "core/npu_queue.c", "core/npu_telemetry.c", "core/npu_ops.c",
        "bus/npu_platform.c", "bus/npu_pci.c",
    ]

    def _syntax(self, src: str, extra: list[str]) -> None:
        r = _run(self.cc + ["-fsyntax-only", "-Wall", "-Wextra", "-Wno-unused-parameter",
                            "-Wno-format", "-DCONFIG_DEBUG_FS"] + extra + self.kflags +
                 [str(KDIR / src)])
        self.assertEqual(r.returncode, 0, f"{src} {extra}:\n{r.stderr}")
        self.assertNotIn("warning:", r.stderr, f"{src} {extra}:\n{r.stderr}")

    def test_all_sources_syntax_clean(self) -> None:
        for src in self.SOURCES:
            with self.subTest(src=src):
                self._syntax(src, [])

    def test_arch_and_version_variants(self) -> None:
        # Non-VexRiscv RISC-V (Zicbom/T-Head DMA ops) must use dma_sync_*, kernels >= 6.11 use void remove().
        for extra in (["-D__riscv"], ["-D__riscv", "-DCONFIG_RISCV_DMA_NONCOHERENT"],
                      ["-DLINUX_VERSION_CODE=396032"]):
            for src in ("bus/npu_platform.c", "core/npu_queue.c"):
                with self.subTest(src=src, extra=extra):
                    self._syntax(src, extra)

        # CONFIG_OF / CONFIG_PCI bus gating combinations in core/npu_main.c must compile warning-free.
        for extra in ([], ["-DCONFIG_OF"], ["-DCONFIG_PCI", "-DLITENPU_ENABLE_PCI_BUS=1"],
                      ["-DCONFIG_OF", "-DCONFIG_PCI", "-DLITENPU_ENABLE_PCI_BUS=1"]):
            with self.subTest(src="core/npu_main.c", extra=extra):
                self._syntax("core/npu_main.c", extra)

    def test_rv32_kernel_sources_no_64bit_div_helpers(self) -> None:
        """RV32 Linux kernel modules cannot link libgcc `__udivdi3`/`__umoddi3`/`__divdi3`/`__moddi3`."""
        rv_cc = shutil.which("riscv64-unknown-elf-gcc")
        rv_nm = shutil.which("riscv64-unknown-elf-nm")
        if not rv_cc or not rv_nm:
            self.skipTest("riscv64-unknown-elf toolchain unavailable")
        rv_shim = self.work / "rv32_shim"
        (rv_shim / "linux").mkdir(parents=True, exist_ok=True)
        (rv_shim / "sys").mkdir(parents=True, exist_ok=True)
        (rv_shim / "kshim.h").write_text(KSHIM_H)
        for name in SHIM_HEADERS:
            (rv_shim / "linux" / f"{name}.h").write_text('#include "../kshim.h"\n')
        for name in ("errno", "limits"):
            (rv_shim / "linux" / f"{name}.h").write_text('#include "../kshim.h"\n')
        (rv_shim / "linux" / "types.h").write_text("#include <stdint.h>\n")
        (rv_shim / "linux" / "stddef.h").write_text("#include <stddef.h>\n")
        (rv_shim / "linux" / "ioctl.h").write_text(
            "#define _IOC(d,t,n,s) (((d)<<30)|((s)<<16)|((t)<<8)|(n))\n"
            "#define _IO(t,n) _IOC(0,(t),(n),0)\n"
            "#define _IOR(t,n,s) _IOC(2,(t),(n),sizeof(s))\n"
            "#define _IOW(t,n,s) _IOC(1,(t),(n),sizeof(s))\n"
            "#define _IOWR(t,n,s) _IOC(3,(t),(n),sizeof(s))\n"
        )
        (rv_shim / "errno.h").write_text(
            "#define EPERM 1\n#define ENOENT 2\n#define EIO 5\n#define ENXIO 6\n"
            "#define EBADF 9\n#define ENOMEM 12\n#define EACCES 13\n#define EFAULT 14\n"
            "#define EBUSY 16\n#define ENODEV 19\n#define EINVAL 22\n#define ENOTTY 25\n"
            "#define ENOSPC 28\n#define ENOSYS 38\n#define EPROTO 71\n"
            "#define EOVERFLOW 75\n#define EOPNOTSUPP 95\n#define ETIMEDOUT 110\n"
        )
        (rv_shim / "sys" / "types.h").write_text("typedef long ssize_t;\ntypedef long long loff_t;\ntypedef unsigned int dev_t;\n")
        (rv_shim / "stdio.h").write_text("int snprintf(char *, __SIZE_TYPE__, const char *, ...);\n")
        (rv_shim / "stdlib.h").write_text("void *malloc(__SIZE_TYPE__);\nvoid *calloc(__SIZE_TYPE__, __SIZE_TYPE__);\nvoid free(void *);\n")
        (rv_shim / "string.h").write_text("void *memcpy(void *, const void *, __SIZE_TYPE__);\nvoid *memset(void *, int, __SIZE_TYPE__);\n__SIZE_TYPE__ strlen(const char *);\n")
        rv_kflags = [f"-I{rv_shim}" if fl == f"-I{self.shim}" else fl for fl in self.kflags]
        forbidden = {"__udivdi3", "__umoddi3", "__divdi3", "__moddi3"}
        for src in self.SOURCES:
            with self.subTest(src=src):
                obj = self.work / f"{Path(src).stem}_rv32.o"
                r = _run([rv_cc, "-march=rv32ima", "-mabi=ilp32", "-O2", "-c",
                          "-Wall", "-Wextra", "-Wno-unused-parameter", "-Wno-format",
                          "-DCONFIG_DEBUG_FS", *rv_kflags, str(KDIR / src), "-o", str(obj)])
                self.assertEqual(r.returncode, 0, f"RV32 compile failed for {src}:\n{r.stderr}")
                nm_r = _run([rv_nm, "-u", str(obj)])
                self.assertEqual(nm_r.returncode, 0)
                undefs = {tok.split()[-1] for tok in nm_r.stdout.splitlines() if tok.strip()}
                self.assertEqual(undefs & forbidden, set(),
                                 f"{src} references forbidden RV32 64-bit div helpers: {undefs & forbidden}")


if __name__ == "__main__":
    unittest.main()
