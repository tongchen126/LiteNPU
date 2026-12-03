/*
 * Static mock LiteX system.h for standalone RV32 freestanding compilation tests.
 */
#ifndef __SYSTEM_H
#define __SYSTEM_H

static inline void flush_cpu_dcache(void)
{
    __asm__ volatile(".word 0x500F\n" ::: "memory");
}

void flush_l2_cache(void);

#endif /* __SYSTEM_H */
