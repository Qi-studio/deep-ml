import math
import numpy as np


def round_sig(x, bits):
    """Round x to `bits` significant binary digits, ties to even."""
    if x == 0.0:
        return 0.0
    m, e = math.frexp(x)

    return math.ldexp(round(math.ldexp(m, bits)), e - bits)


def limited_dot(a, b, bits=14):
    """Dot product with the running sum rounded to `bits` significant bits after every addition."""
    acc = 0.0
    for ai, bi in zip(a, b):
        acc = round_sig(acc + float(ai) * float(bi), bits)

    return acc

def promoted_dot(a, b, nc=128, bits=14):
    """Limited accumulation in runs of nc products, runs added into a float32 accumulator."""
    acc = np.float32(0.0)

    for start in range(0, len(a), nc):
        partial = limited_dot(
            a[start: start + nc],
            b[start: start + nc],
            bits
        )
        acc += np.float32(partial)
    return float(acc)


def accumulation_errors(a, b, nc=128, bits=14):
    """Return {'limited': rel_err, 'promoted': rel_err} against math.fsum of the products."""
    exact = math.fsum(float(ai)*float(bi) for ai, bi in zip(a, b))
    limited = limited_dot(a, b, bits)
    promoted = promoted_dot(a, b, nc, bits)

    denominator = abs(exact) if exact !=0 else 1.0
    return {
        "limited": abs(limited - exact) / denominator,
        "promoted": abs(promoted - exact) / denominator
    }
