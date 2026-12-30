import argparse
from pathlib import Path
import numpy as np
import pandas as pd

RESULTS_DIR = Path("results")


def load_data(cpu_path: Path, gpu_path: Path) -> pd.DataFrame:
    frames = []
    if cpu_path.exists():
        frames.append(pd.read_csv(cpu_path))
    if gpu_path.exists():
        frames.append(pd.read_csv(gpu_path))
    if not frames:
        raise FileNotFoundError("File CSV benchmark tidak ditemukan.")
    df = pd.concat(frames, ignore_index=True)
    return df[df["is_warmup"] == False].copy()


def make_dummy_df() -> pd.DataFrame:
    rows = []
    for op, seq_m, par_m, gpu_m in [
        ("fft", "numpy_seq", "scipy_fft", "cupy_fft"),
        ("correlation", "numba_seq", "numba_prange", "cupy_corr"),
    ]:
        for n in [10_000, 100_000, 1_000_000, 10_000_000]:
            base = (n / 10_000) * (0.2 if op == "fft" else 1.5)
            for r in range(1, 6):
                noise = 1.0 + (r - 3) * 0.015
                rows.append(("cpu", op, seq_m, n, 1, r, False, 0.0, base * noise, 0.0, base * noise, 0.0))
                for p in [1, 2, 4, 8]:
                    t = (base / (p * 0.72 if p > 1 else 0.95)) * noise
                    rows.append(("cpu", op, par_m, n, p, r, False, 0.0, t, 0.0, t, 1e-6))
                h2d = (0.4 + (n / 1e6) * 0.6) * noise
                kern = (0.15 + (n / 1e6) * (0.12 if op == "fft" else 0.4)) * noise
                d2h = (0.4 + (n / 1e6) * 0.6) * noise
                rows.append(("gpu_t4", op, gpu_m, n, 0, r, False, h2d, kern, d2h, h2d + kern + d2h, 1e-6))
    cols = [
        "device", "operation", "method", "n_samples", "threads", "run_id",
        "is_warmup", "h2d_ms", "kernel_ms", "d2h_ms", "total_ms", "rel_error",
    ]
    return pd.DataFrame(rows, columns=cols)


def compute_summary(df: pd.DataFrame) -> pd.DataFrame:
    agg = (
        df.groupby(["device", "operation", "method", "n_samples", "threads"], as_index=False)
        .agg(
            runs=("total_ms", "count"),
            median_h2d_ms=("h2d_ms", "median"),
            median_kernel_ms=("kernel_ms", "median"),
            median_d2h_ms=("d2h_ms", "median"),
            median_total_ms=("total_ms", "median"),
            mean_total_ms=("total_ms", "mean"),
            std_total_ms=("total_ms", "std"),
            max_rel_error=("rel_error", "max"),
        )
    )
    agg["std_total_ms"] = agg["std_total_ms"].fillna(0.0)
    return agg


def compute_scaling_and_karp_flatt(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for op, seq_m, par_m, gpu_m in [
        ("fft", "numpy_seq", "scipy_fft", "cupy_fft"),
        ("correlation", "numba_seq", "numba_prange", "cupy_corr"),
    ]:
        for n in sorted(summary["n_samples"].unique()):
            sub = summary[(summary["operation"] == op) & (summary["n_samples"] == n)]
            t_seq_row = sub[(sub["device"] == "cpu") & (sub["method"] == seq_m)]
            t_par1_row = sub[(sub["device"] == "cpu") & (sub["method"] == par_m) & (sub["threads"] == 1)]

            t_seq = float(t_seq_row["median_total_ms"].iloc[0]) if not t_seq_row.empty else np.nan
            t_par1 = float(t_par1_row["median_total_ms"].iloc[0]) if not t_par1_row.empty else np.nan

            # CPU Strong Scaling (Absolute S(p), Relative S(p), E(p), Karp-Flatt e)
            par_rows = sub[(sub["device"] == "cpu") & (sub["method"] == par_m)].sort_values("threads")
            for _, r in par_rows.iterrows():
                p = int(r["threads"])
                tp = float(r["median_total_ms"])
                s_abs = (t_seq / tp) if (np.isfinite(t_seq) and tp > 0) else np.nan
                s_rel = (t_par1 / tp) if (np.isfinite(t_par1) and tp > 0) else np.nan
                eff_abs = (s_abs / p) if (np.isfinite(s_abs) and p > 0) else np.nan
                eff_rel = (s_rel / p) if (np.isfinite(s_rel) and p > 0) else np.nan

                # Fraksi serial Karp-Flatt (hanya terdefinisi untuk p > 1)
                if p > 1 and np.isfinite(s_abs) and s_abs > 0:
                    kf_abs = ((1.0 / s_abs) - (1.0 / p)) / (1.0 - (1.0 / p))
                else:
                    kf_abs = np.nan

                if p > 1 and np.isfinite(s_rel) and s_rel > 0:
                    kf_rel = ((1.0 / s_rel) - (1.0 / p)) / (1.0 - (1.0 / p))
                else:
                    kf_rel = np.nan

                rows.append({
                    "operation": op,
                    "n_samples": int(n),
                    "device": "cpu",
                    "method": par_m,
                    "threads": p,
                    "median_total_ms": tp,
                    "mean_±_std_ms": f"{r['mean_total_ms']:.4f} ± {r['std_total_ms']:.4f}",
                    "speedup_abs": s_abs,
                    "speedup_rel": s_rel,
                    "efficiency_abs": eff_abs,
                    "efficiency_rel": eff_rel,
                    "karp_flatt_abs": kf_abs,
                    "karp_flatt_rel": kf_rel,
                    "max_rel_error": r["max_rel_error"],
                })

            # GPU Speedup terhadap sekuensial CPU
            gpu_row = sub[(sub["device"] == "gpu_t4") & (sub["method"] == gpu_m)]
            if not gpu_row.empty:
                g = gpu_row.iloc[0]
                t_gpu_total = float(g["median_total_ms"])
                t_gpu_kern = float(g["median_kernel_ms"])
                s_gpu_total = (t_seq / t_gpu_total) if (np.isfinite(t_seq) and t_gpu_total > 0) else np.nan
                s_gpu_kern = (t_seq / t_gpu_kern) if (np.isfinite(t_seq) and t_gpu_kern > 0) else np.nan
                rows.append({
                    "operation": op,
                    "n_samples": int(n),
                    "device": "gpu_t4",
                    "method": gpu_m,
                    "threads": 0,
                    "median_total_ms": t_gpu_total,
                    "mean_±_std_ms": f"{g['mean_total_ms']:.4f} ± {g['std_total_ms']:.4f}",
                    "speedup_abs": s_gpu_total,
                    "speedup_rel": s_gpu_kern,  # speedup kernel saja
                    "efficiency_abs": np.nan,
                    "efficiency_rel": np.nan,
                    "karp_flatt_abs": np.nan,
                    "karp_flatt_rel": np.nan,
                    "max_rel_error": g["max_rel_error"],
                })

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Analisis metrik benchmark Topik A.")
    parser.add_argument("--cpu-csv", type=Path, default=RESULTS_DIR / "cpu_benchmark.csv")
    parser.add_argument("--gpu-csv", type=Path, default=RESULTS_DIR / "gpu_benchmark.csv")
    parser.add_argument("--out-csv", type=Path, default=RESULTS_DIR / "metrics_summary.csv")
    parser.add_argument("--dummy", action="store_true", help="Uji skrip dengan data dummy.")
    args = parser.parse_args()

    df = make_dummy_df() if args.dummy else load_data(args.cpu_csv, args.gpu_csv)
    summary = compute_summary(df)
    metrics = compute_scaling_and_karp_flatt(summary)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.out_csv, index=False)

    print("=== RINGKASAN METRIK (BATCH 2 - ANALYZE_METRICS) ===")
    print(metrics.to_string(index=False))
    print(f"\nHasil tersimpan di: {args.out_csv}")


if __name__ == "__main__":
    main()
