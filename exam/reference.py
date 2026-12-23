"""The real quantizer of llama.cpp (compiled by ref/), called from Python. Only for making honest test files, not needed by the tool."""
import ctypes, os
import numpy as np
from formats import GGUF
HERE = os.path.dirname(os.path.abspath(__file__))
LIB = {}


def lib(build="on"):
    if build not in LIB:
        L = LIB[build] = ctypes.CDLL(f"{HERE}/ref/libq_{build}.dylib")
        for n in ("q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "q2_K", "q3_K", "q4_K", "q5_K", "q6_K", "iq4_nl", "iq4_xs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s"):
            f = getattr(L, "quantize_" + n); f.restype = ctypes.c_size_t
            f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    return LIB[build]


def quantize(name, x, weights=None, build="on"):
    """x: (rows, columns) float32. weights: one importance per column or None. Returns bytes (blocks, bytes per block)."""
    x = np.ascontiguousarray(x, np.float32); rows, cols = x.shape; _, n, size = GGUF[name]
    assert cols % n == 0, (name, cols)
    out = np.zeros((rows * cols // n, size), np.uint8)
    w = None if weights is None else np.ascontiguousarray(weights, np.float32)
    f = getattr(lib(build), "quantize_" + name.lower().replace("_k", "_K"))
    f(x.ctypes.data, out.ctypes.data, rows, cols, None if w is None else w.ctypes.data)
    return out
