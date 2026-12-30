import numpy as np
from numba import njit, prange, set_num_threads
from scipy import fft as sp_fft


def fft_seq(x):
    return np.fft.fft(x).astype(np.complex64)


def fft_parallel(x, workers=1):
    return sp_fft.fft(x, workers=workers).astype(np.complex64)


def corr_numpy_ref(x, h):
    return np.correlate(x, h, mode="valid").astype(np.complex64)


@njit(cache=False)
def _corr_seq_kernel(x, h):
    n = x.shape[0]
    m = h.shape[0]
    out_len = n - m + 1
    out = np.empty(out_len, dtype=np.complex64)
    for i in range(out_len):
        re = 0.0
        im = 0.0
        for k in range(m):
            a = x[i + k]
            b = h[k]
            re += a.real * b.real + a.imag * b.imag
            im += a.imag * b.real - a.real * b.imag
        out[i] = re + 1j * im
    return out


@njit(parallel=True, cache=False)
def _corr_parallel_kernel(x, h):
    n = x.shape[0]
    m = h.shape[0]
    out_len = n - m + 1
    out = np.empty(out_len, dtype=np.complex64)
    for i in prange(out_len):
        re = 0.0
        im = 0.0
        for k in range(m):
            a = x[i + k]
            b = h[k]
            re += a.real * b.real + a.imag * b.imag
            im += a.imag * b.real - a.real * b.imag
        out[i] = re + 1j * im
    return out


def corr_seq(x, h):
    return _corr_seq_kernel(x, h)


def corr_parallel(x, h, num_threads=1):
    set_num_threads(num_threads)
    return _corr_parallel_kernel(x, h)