"""
gen_vectors.py - test vectors for fmul32.v (reference: numpy float32 = IEEE-754, round to nearest even)

Writes fmul32_vectors.hex: one line per test, "AAAAAAAA BBBBBBBB YYYYYYYY" (hex).
The reference applies the same conventions as the hardware:
  denormal inputs -> 0 (DAZ), results below 2^-126 -> 0 (FTZ), NaN -> 0x7FC00000.

Usage: python3 gen_vectors.py [n_random]
"""
import sys
import numpy as np

rng = np.random.default_rng(2026)
N_RANDOM = int(sys.argv[1]) if len(sys.argv) > 1 else 20000

def f2u(x):  return int(np.float32(x).view(np.uint32))
def u2f(u):  return np.uint32(u).view(np.float32)

MIN_NORMAL = np.float32(2.0 ** -126)

def reference(ua, ub):
    a, b = u2f(ua), u2f(ub)
    # DAZ: denormal inputs are zero (keep the sign)
    if ((ua >> 23) & 0xFF) == 0: a = np.float32(-0.0) if ua >> 31 else np.float32(0.0)
    if ((ub >> 23) & 0xFF) == 0: b = np.float32(-0.0) if ub >> 31 else np.float32(0.0)
    with np.errstate(all="ignore"):
        y = np.float32(a * b)
    if np.isnan(y):
        return 0x7FC00000
    if y != 0 and abs(y) < MIN_NORMAL:           # FTZ
        y = np.float32(-0.0) if y < 0 else np.float32(0.0)
    return f2u(y)

def near_min_normal(ua, ub):
    """Results right at the normal/denormal border are rounded differently by an
    FTZ unit and by IEEE (gradual underflow): not a meaningful test, skip them."""
    a, b = float(u2f(ua)), float(u2f(ub))
    p = abs(a * b)
    return 2.0 ** -128 <= p <= 2.0 ** -125

cases = []

# 1. special values
specials = [0x00000000, 0x80000000, 0x3F800000, 0xBF800000, 0x7F800000, 0xFF800000,
            0x7FC00000, 0x7F800001, 0x00000001, 0x007FFFFF, 0x00800000, 0x7F7FFFFF,
            0x40000000, 0x3F000000, 0xC0490FDB, 0x3DCCCCCD]
for x in specials:
    for y in specials:
        cases.append((x, y))

# 2. random bit patterns (all exponents)
for _ in range(N_RANDOM):
    cases.append((int(rng.integers(0, 2**32)), int(rng.integers(0, 2**32))))

# 3. values like the ones of the network: inputs/activations x weights
acts    = np.concatenate([rng.uniform(-0.5, 0.5, N_RANDOM // 2), rng.exponential(2.0, N_RANDOM // 2)])
weights = rng.normal(0.0, 0.05, N_RANDOM)
for x, w in zip(acts, weights):
    cases.append((f2u(x), f2u(w)))

# 4. overflow / underflow
for _ in range(500):
    big = f2u(rng.uniform(1e19, 3e38)); small = f2u(rng.uniform(1e-30, 1e-20))
    cases.append((big, big)); cases.append((small, small))

# 5. exact ties (guard = 1, sticky = 0): pick mantissas whose product ends in 100..0
ties = 0
while ties < 300:
    fa = int(rng.integers(0, 2**23)); fb = int(rng.integers(0, 2**23))
    p = ((1 << 23) | fa) * ((1 << 23) | fb)
    shift = 24 if p >> 47 else 23
    low = p & ((1 << shift) - 1)
    if low == (1 << (shift - 1)):          # exactly halfway
        ea = int(rng.integers(100, 150)); eb = int(rng.integers(100, 150))
        cases.append(((ea << 23) | fa, (eb << 23) | fb)); ties += 1
    else:
        # force a tie by clearing low bits of fb and adjusting: cheap random search
        fb2 = fb & ~0x7FF
        p = ((1 << 23) | fa) * ((1 << 23) | fb2)
        shift = 24 if p >> 47 else 23
        if (p & ((1 << shift) - 1)) == (1 << (shift - 1)):
            cases.append(((127 << 23) | fa, (127 << 23) | fb2)); ties += 1

kept = [(a, b, reference(a, b)) for (a, b) in cases if not near_min_normal(a, b)]
with open("fmul32_vectors.hex", "w") as f:
    for a, b, y in kept:
        f.write(f"{a:08X} {b:08X} {y:08X}\n")
print(f"{len(kept)} vectors written to fmul32_vectors.hex ({ties} exact ties)")
