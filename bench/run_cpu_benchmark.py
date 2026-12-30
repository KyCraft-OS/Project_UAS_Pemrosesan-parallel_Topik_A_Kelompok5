import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import CPU_THREADS, SIGNAL_SIZES, TIMED_RUNS, WARMUP_RUNS
from src.cpu_ops import corr_parallel, corr_seq, fft_parallel, fft_seq
from src.utils import get_template, load_iq_stream

RESULTS_DIR = BASE_DIR / "results"


def measure_ms(fn, *args, **kwargs):
    t0 = time.perf_counter()
    fn(*args, **kwargs)
    t1 = time.perf_counter()
    return (t1 - t0) * 1000.0


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stream = load_iq_stream()
    h = get_template(stream)

    cold_rows = []
    bench_rows = []

    with threadpool_limits(limits=1):
        # 1. Ukur Cold-Start (kompilasi JIT Numba & inisialisasi awal) pada N terkecil
        x_cold = np.ascontiguousarray(stream[: SIGNAL_SIZES[0]])
        print("=== Mengukur Cold-Start CPU ===")
        cold_specs = [
            ("fft", "seq", 1, fft_seq, (x_cold,), {}),
            ("fft", "cpu_par", 1, fft_parallel, (x_cold,), {"workers": 1}),
            ("corr", "seq", 1, corr_seq, (x_cold, h), {}),
            ("corr", "cpu_par", 1, corr_parallel, (x_cold, h), {"num_threads": 1}),
        ]
        for op, method, p, fn, args, kwargs in cold_specs:
            t_ms = measure_ms(fn, *args, **kwargs)
            cold_rows.append({
                "operation": op,
                "method": method,
                "N": SIGNAL_SIZES[0],
                "p": p,
                "coldstart_ms": t_ms,
            })
            print(f"[COLD] {op:>4} | {method:>7} | p={p} | {t_ms:.3f} ms")

        # 2. Benchmark Inti: FFT & Korelasi pada seluruh ukuran N
        for op in ("fft", "corr"):
            print(f"\n=== Benchmark CPU: {op.upper()} ===")
            for n in SIGNAL_SIZES:
                x = np.ascontiguousarray(stream[:n])

                # --- Sekuensial (Baseline Absolut) ---
                seq_fn = (lambda: fft_seq(x)) if op == "fft" else (lambda: corr_seq(x, h))
                for _ in range(WARMUP_RUNS):
                    seq_fn()
                seq_times = []
                for run in range(1, TIMED_RUNS + 1):
                    t_ms = measure_ms(seq_fn)
                    seq_times.append(t_ms)
                    bench_rows.append({
                        "operation": op,
                        "method": "seq",
                        "N": n,
                        "p": 1,
                        "run": run,
                        "time_ms": t_ms,
                    })
                print(f"[{op.upper()}] N={n:>10,} | seq     | p=1 | median={np.median(seq_times):.3f} ms")

                # --- CPU Paralel (Strong Scaling p = 1, 2, 4, 8) ---
                for p in CPU_THREADS:
                    par_fn = (
                        (lambda p=p: fft_parallel(x, workers=p))
                        if op == "fft"
                        else (lambda p=p: corr_parallel(x, h, num_threads=p))
                    )
                    for _ in range(WARMUP_RUNS):
                        par_fn()
                    par_times = []
                    for run in range(1, TIMED_RUNS + 1):
                        t_ms = measure_ms(par_fn)
                        par_times.append(t_ms)
                        bench_rows.append({
                            "operation": op,
                            "method": "cpu_par",
                            "N": n,
                            "p": p,
                            "run": run,
                            "time_ms": t_ms,
                        })
                    print(f"[{op.upper()}] N={n:>10,} | cpu_par | p={p} | median={np.median(par_times):.3f} ms")

    df_cold = pd.DataFrame(cold_rows)
    df_bench = pd.DataFrame(bench_rows)

    cold_path = RESULTS_DIR / "cpu_coldstart.csv"
    bench_path = RESULTS_DIR / "cpu_benchmark.csv"
    df_cold.to_csv(cold_path, index=False)
    df_bench.to_csv(bench_path, index=False)

    print(f"\n[OK] Cold-start tersimpan di {cold_path} ({len(df_cold)} baris)")
    print(f"[OK] Benchmark inti tersimpan di {bench_path} ({len(df_bench)} baris)")


if __name__ == "__main__":
    main()