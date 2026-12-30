import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from threadpoolctl import threadpool_limits
from src.config import CPU_THREADS, REL_ERROR_TOL, SIGNAL_SIZES
from src.cpu_ops import corr_numpy_ref, corr_parallel, corr_seq, fft_parallel, fft_seq
from src.utils import get_template, load_iq_stream, relative_error


def test_fft(stream):
    print("=== Uji Kebenaran FFT ===")
    for n in SIGNAL_SIZES:
        x = stream[:n]
        ref = fft_seq(x)
        for p in CPU_THREADS:
            out = fft_parallel(x, workers=p)
            err = relative_error(ref, out)
            status = "OK" if err < REL_ERROR_TOL else "GAGAL"
            print(f"[FFT] N={n:>10,} | p={p} | rel_err={err:.3e} | {status}")
            assert err < REL_ERROR_TOL, f"FFT gagal pada N={n}, p={p}: err={err}"


def test_correlation(stream):
    print("\n=== Uji Kebenaran Korelasi ===")
    h = get_template(stream)

    for n in (10_000, 100_000):
        x = stream[:n]
        ref_np = corr_numpy_ref(x, h)
        out_seq = corr_seq(x, h)
        err = relative_error(ref_np, out_seq)
        status = "OK" if err < REL_ERROR_TOL else "GAGAL"
        print(f"[CORR vs NumPy] N={n:>10,} | p=1 | rel_err={err:.3e} | {status}")
        assert err < REL_ERROR_TOL, f"corr_seq berbeda dari np.correlate pada N={n}: err={err}"

    for n in SIGNAL_SIZES:
        x = stream[:n]
        ref = corr_seq(x, h)
        for p in CPU_THREADS:
            out = corr_parallel(x, h, num_threads=p)
            err = relative_error(ref, out)
            status = "OK" if err < REL_ERROR_TOL else "GAGAL"
            print(f"[CORR prange]   N={n:>10,} | p={p} | rel_err={err:.3e} | {status}")
            assert err < REL_ERROR_TOL, f"corr_parallel gagal pada N={n}, p={p}: err={err}"


def main():
    with threadpool_limits(limits=1):
        stream = load_iq_stream()
        test_fft(stream)
        test_correlation(stream)
    print("\nSEMUA UJI KEBENARAN CPU LOLOS (< 1e-4).")


if __name__ == "__main__":
    main()