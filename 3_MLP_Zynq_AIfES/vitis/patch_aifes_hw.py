"""
patch_aifes_hw.py - add the IP (aifes_hw.c) and timing to the AIfES.c generated in Colab

    python3 patch_aifes_hw.py AIfES.c            -> writes main_ip.c (AIfES.c is not modified)

Changes:
  - #include "aifes_hw.h" and #define HW_MODE (HW_OFF / HW_NAIVE / HW_REUSE / HW_REUSE_SKIP0)
  - after the model is created: IP self-test (10000 products vs ARM) and selection of the mode
  - self-test of the 10 images: inference time (A9 global timer) and number of
    multiplications done by the IP
Put main_ip.c in the Vitis src/ folder INSTEAD of AIfES.c (only one main()).
"""
import sys

src = sys.argv[1] if len(sys.argv) > 1 else "AIfES.c"
dst = sys.argv[2] if len(sys.argv) > 2 else "main_ip.c"
s = open(src).read()

def replace_once(old, new):
    global s
    assert s.count(old) >= 1, "anchor not found: " + old
    s = s.replace(old, new, 1)

# 1. include + mode
replace_once('#define IMG_SIZE     784',
'''#include "aifes_hw.h"

/* Dense layers: HW_OFF (ARM only), HW_NAIVE, HW_REUSE or HW_REUSE_SKIP0 (see aifes_hw.h) */
#define HW_MODE      HW_REUSE

#define IMG_SIZE     784''')

# 2. IP check + mode selection after the model creation
replace_once('    xil_printf("Model created\\r\\n");',
'''    xil_printf("Model created\\r\\n");

#if HW_MODE != HW_OFF
    xil_printf("IP test: 1.5 * 2.0 = %d.%d (expected 3.0)\\r\\n", (int)fmul_hw(1.5f, 2.0f),
               (int)(fmul_hw(1.5f, 2.0f) * 10) % 10);
    int ip_err = fmul_hw_selftest(10000);
    xil_printf("IP self-test: %d / 10000 products different from the ARM\\r\\n", ip_err);
#endif
    aifes_hw_attach(HW_MODE);
    xil_printf("Dense layers: mode %d (0 = ARM, 1 = IP naive, 2 = IP reuse A, 3 = IP reuse A + skip 0)\\r\\n", HW_MODE);''')

# 3. timing + multiplication count in the self-test (first infer() only)
replace_once('''        int p = infer();
        ok_label += (p == test_labels[n]);''',
'''#if HW_MODE != HW_OFF
        fmul_hw_count_clear();
#endif
        uint64_t t0 = aifes_time_us();
        int p = infer();
        uint64_t dt = aifes_time_us() - t0;
        t_total += dt;
#if HW_MODE != HW_OFF
        mul_total += fmul_hw_count();
#endif
        ok_label += (p == test_labels[n]);''')

replace_once('    int ok_label = 0, ok_keras = 0;',
             '    int ok_label = 0, ok_keras = 0;\n    uint64_t t_total = 0, mul_total = 0;')

replace_once('''    xil_printf("Self-test: %d/%d vs label, %d/%d vs Keras\\r\\n", ok_label, N_TEST, ok_keras, N_TEST);''',
'''    xil_printf("Self-test: %d/%d vs label, %d/%d vs Keras\\r\\n", ok_label, N_TEST, ok_keras, N_TEST);
    xil_printf("Mean inference time: %d us (mode %d)\\r\\n", (int)(t_total / N_TEST), HW_MODE);
    xil_printf("Multiplications in the IP per inference: %d\\r\\n", (int)(mul_total / N_TEST));''')

# 4. print the scores of the self-test images too (to compare modes bit by bit)
replace_once('''        xil_printf("img %d: label=%d keras=%d aifes=%d\\r\\n", n, test_labels[n], keras_preds[n], p);''',
'''        xil_printf("img %d: label=%d keras=%d aifes=%d  ", n, test_labels[n], keras_preds[n], p);
        print_scores();''')

open(dst, "w").write(s)
print("written", dst)
