/*
 * aifes_hw.h - use the float multiplier IP (PL) for the dense layers of AIfES
 *
 * The IP (fmul_user_logic.v) has 4 registers:
 *   0x00 A, 0x04 B (writing B starts A*B), 0x08 RESULT, 0x0C COUNT (write = clear)
 *
 * Each dense layer of AIfES has a function pointer 'linear' that computes
 * Y = X.W + b (aimath_f32_default_linear by default). aifes_hw_attach() points
 * the 5 dense layers of the generated model to a version that does every
 * multiplication in the IP. The AIfES library itself is not modified.
 */
#ifndef AIFES_HW_H
#define AIFES_HW_H

#include <stdint.h>
#include "aifes.h"

/* Base address of the IP: see the Address Editor in Vivado or xparameters.h
 * (XPAR_<IP_NAME>_0_BASEADDR). Override it with -DFMUL_IP_BASEADDR=... if needed. */
#ifndef FMUL_IP_BASEADDR
#define FMUL_IP_BASEADDR   0x43C00000u
#endif

#define FMUL_REG_A         0x00u
#define FMUL_REG_B         0x04u
#define FMUL_REG_RESULT    0x08u
#define FMUL_REG_COUNT     0x0Cu

/* How the dense layers are computed */
#define HW_OFF          0   /* ARM only (aimath_f32_default_linear)                          */
#define HW_NAIVE        1   /* IP, 3 AXI accesses per multiplication: write A, write B, read  */
#define HW_REUSE        2   /* IP, A written once per input: write B, read (2 accesses)       */
#define HW_REUSE_SKIP0  3   /* HW_REUSE + inputs equal to 0 (after ReLU) are skipped          */

float    fmul_hw(float a, float b);              /* one multiplication in the IP              */
int      fmul_hw_selftest(int n);                /* n random products vs ARM, returns errors  */
void     aifes_hw_attach(int mode);              /* select HW_OFF / HW_NAIVE / ...            */
uint32_t fmul_hw_count(void);                    /* multiplications done by the IP            */
void     fmul_hw_count_clear(void);
uint64_t aifes_time_us(void);                    /* A9 global timer, in microseconds          */

#endif
