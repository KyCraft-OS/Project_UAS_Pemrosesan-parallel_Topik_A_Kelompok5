import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import numpy as np
from threadpoolctl import threadpool_limits

from src.config import CPU_THREADS, IQ_STREAM_PATH, REL_ERROR_TOL
from src.cpu_ops import corr_parallel, corr_seq, fft_parallel, fft_seq
from src.utils import get_template, load_iq_stream, relative_error


def median_ms(fn, runs=3):
    fn()  # warm-up 1x
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def main():
    print("=== 1. VERIFIKASI DATASET LOKAL TOPIK A ===")
    stream = load_iq_stream()
    h = get_template(stream)
    size_mb = IQ_STREAM_PATH.stat().st_size / (1024 * 1024)
    print(f"File     : {IQ_STREAM_PATH.name} ({size_mb:.2f} MB)")
    print(f"Shape    : {stream.shape} | Dtype: {stream.dtype} | Template: {h.shape}")

    with threadpool_limits(limits=1):
        print("\n=== 2. UJI KEBENARAN CEPAT (N = 100,000, p = 4) ===")
        x_val = np.ascontiguousarray(stream[:100_000])
        err_fft = relative_error(fft_seq(x_val), fft_parallel(x_val, workers=4))
        err_corr = relative_error(corr_seq(x_val, h), corr_parallel(x_val, h, num_threads=4))
        print(f"FFT 1D       : rel_err = {err_fft:.3e} | {'OK' if err_fft < REL_ERROR_TOL else 'GAGAL'}")
        print(f"Korelasi 1D  : rel_err = {err_corr:.3e} | {'OK' if err_corr < REL_ERROR_TOL else 'GAGAL'}")
        assert err_fft < REL_ERROR_TOL and err_corr < REL_ERROR_TOL

        print("\n=== 3. LIVE SCALING DEMO — KORELASI 1D (N = 1,000,000) ===")
        x_demo = np.ascontiguousarray(stream[:1_000_000])
        t_seq = median_ms(lambda: corr_seq(x_demo, h))
        print(f"Sekuensial (p=1) : {t_seq:8.2f} ms | baseline")

        t1 = None
        for p in CPU_THREADS:
            tp = median_ms(lambda p=p: corr_parallel(x_demo, h, num_threads=p))
            if p == 1:
                t1 = tp
            sp = t1 / tp
            ef = (sp / p) * 100.0
            print(f"CPU Paralel p={p}  : {tp:8.2f} ms | speedup={sp:.2f}x | efisiensi={ef:.1f}%")

    print("\n[DEMO SIAP] Seluruh verifikasi & scaling berjalan normal.")


if __name__ == "__main__":
    main()