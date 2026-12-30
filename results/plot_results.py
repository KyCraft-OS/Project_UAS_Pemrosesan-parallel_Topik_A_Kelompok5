import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path("results")
FIG_DIR = RESULTS_DIR / "figures"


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


def find_breakeven(sizes, t_cpu, t_gpu):
    log_n = np.log10(sizes)
    log_cpu = np.log10(t_cpu)
    log_gpu = np.log10(t_gpu)
    diff = log_gpu - log_cpu
    for i in range(len(diff) - 1):
        if diff[i] >= 0 and diff[i + 1] <= 0 and diff[i] != diff[i + 1]:
            frac = diff[i] / (diff[i] - diff[i + 1])
            n_be = 10 ** (log_n[i] + frac * (log_n[i + 1] - log_n[i]))
            t_be = 10 ** (log_cpu[i] + frac * (log_cpu[i + 1] - log_cpu[i]))
            return n_be, t_be
    return None


def plot_time_vs_size(df: pd.DataFrame, operation: str, out_file: Path):
    sub = df[df["operation"] == operation]
    if sub.empty:
        return

    med = sub.groupby(["device", "method", "threads", "n_samples"], as_index=False)[
        ["kernel_ms", "total_ms"]
    ].median()

    seq_method = "numpy_seq" if operation == "fft" else "numba_seq"
    par_method = "scipy_fft" if operation == "fft" else "numba_prange"
    gpu_method = "cupy_fft" if operation == "fft" else "cupy_corr"

    d_seq = med[(med["method"] == seq_method)].sort_values("n_samples")
    max_p = med[med["method"] == par_method]["threads"].max()
    d_par = med[(med["method"] == par_method) & (med["threads"] == max_p)].sort_values("n_samples")
    d_gpu = med[(med["method"] == gpu_method)].sort_values("n_samples")

    plt.figure(figsize=(7, 4.8), dpi=300)
    if not d_seq.empty:
        plt.loglog(d_seq["n_samples"], d_seq["total_ms"], "o-", label="Sekuensial (1 thread)")
    if not d_par.empty:
        plt.loglog(d_par["n_samples"], d_par["total_ms"], "s-", label=f"CPU Paralel ({int(max_p)} thread)")
    if not d_gpu.empty:
        plt.loglog(d_gpu["n_samples"], d_gpu["total_ms"], "^-", label="GPU T4 (dengan transfer H2D/D2H)")
        plt.loglog(d_gpu["n_samples"], d_gpu["kernel_ms"], "v--", label="GPU T4 (kernel saja)")

    if not d_par.empty and not d_gpu.empty:
        merged = pd.merge(
            d_par[["n_samples", "total_ms"]],
            d_gpu[["n_samples", "total_ms"]],
            on="n_samples",
            suffixes=("_cpu", "_gpu"),
        )
        be = find_breakeven(
            merged["n_samples"].to_numpy(),
            merged["total_ms_cpu"].to_numpy(),
            merged["total_ms_gpu"].to_numpy(),
        )
        if be is not None:
            n_be, t_be = be
            plt.scatter([n_be], [t_be], color="red", zorder=5, s=60, label=f"Break-even (N ≈ {n_be:.2e})")
            plt.annotate(
                f"Break-even\nN ≈ {n_be:.2e}",
                xy=(n_be, t_be),
                xytext=(n_be * 0.25, t_be * 3.0),
                arrowprops={"arrowstyle": "->", "color": "red"},
                fontsize=8,
            )

    plt.xlabel("Ukuran Sinyal (sampel)")
    plt.ylabel("Waktu Eksekusi Median (ms)")
    plt.title(f"Perbandingan Waktu Eksekusi {operation.upper()} (CPU vs. GPU)")
    plt.grid(True, which="both", linestyle=":", alpha=0.6)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_file)
    plt.close()


def plot_cpu_speedup(df: pd.DataFrame, out_file: Path):
    cpu_df = df[df["device"] == "cpu"]
    if cpu_df.empty:
        return

    max_n = cpu_df["n_samples"].max()
    sub = cpu_df[cpu_df["n_samples"] == max_n]
    med = sub.groupby(["operation", "method", "threads"], as_index=False)["total_ms"].median()

    plt.figure(figsize=(6.8, 4.5), dpi=300)
    threads_ref = sorted(med["threads"].unique())
    plt.plot(threads_ref, threads_ref, "k--", label="Speedup Ideal S(p) = p")

    for op, seq_m, par_m, marker in [
        ("fft", "numpy_seq", "scipy_fft", "o-"),
        ("correlation", "numba_seq", "numba_prange", "s-"),
    ]:
        t1_row = med[(med["operation"] == op) & (med["method"] == seq_m)]
        par_rows = med[(med["operation"] == op) & (med["method"] == par_m)].sort_values("threads")
        if t1_row.empty or par_rows.empty:
            continue
        t1 = float(t1_row["total_ms"].iloc[0])
        sp = t1 / par_rows["total_ms"].to_numpy()
        plt.plot(par_rows["threads"], sp, marker, label=f"CPU {op.upper()} (Absolute S(p))")

    plt.xlabel("Jumlah Thread, p")
    plt.ylabel("Speedup, S(p)")
    plt.title(f"Strong Scaling CPU Lokal (N = {max_n:,})")
    plt.xticks(threads_ref)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_file)
    plt.close()


def make_dummy_df() -> pd.DataFrame:
    rows = []
    for op, seq_m, par_m, gpu_m in [
        ("fft", "numpy_seq", "scipy_fft", "cupy_fft"),
        ("correlation", "numba_seq", "numba_prange", "cupy_corr"),
    ]:
        for n in [10_000, 100_000, 1_000_000, 10_000_000]:
            base = (n / 10_000) * (0.2 if op == "fft" else 1.5)
            rows.append(("cpu", op, seq_m, n, 1, 1, False, 0.0, base, 0.0, base, 0.0))
            for p in [1, 2, 4, 8]:
                t = base / (p * 0.72 if p > 1 else 0.95)
                rows.append(("cpu", op, par_m, n, p, 1, False, 0.0, t, 0.0, t, 1e-6))
            h2d = 0.4 + (n / 1e6) * 0.6
            kern = 0.15 + (n / 1e6) * (0.12 if op == "fft" else 0.4)
            d2h = 0.4 + (n / 1e6) * 0.6
            rows.append(("gpu_t4", op, gpu_m, n, 0, 1, False, h2d, kern, d2h, h2d + kern + d2h, 1e-6))
    cols = [
        "device", "operation", "method", "n_samples", "threads", "run_id",
        "is_warmup", "h2d_ms", "kernel_ms", "d2h_ms", "total_ms", "rel_error",
    ]
    return pd.DataFrame(rows, columns=cols)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-csv", type=Path, default=RESULTS_DIR / "cpu_benchmark.csv")
    parser.add_argument("--gpu-csv", type=Path, default=RESULTS_DIR / "gpu_benchmark.csv")
    parser.add_argument("--dummy", action="store_true")
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = make_dummy_df() if args.dummy else load_data(args.cpu_csv, args.gpu_csv)

    plot_time_vs_size(df, "fft", FIG_DIR / "waktu_vs_ukuran_fft.png")
    plot_time_vs_size(df, "correlation", FIG_DIR / "waktu_vs_ukuran_corr.png")
    plot_cpu_speedup(df, FIG_DIR / "speedup_cpu.png")
    print(f"Grafik tersimpan di {FIG_DIR}")


if __name__ == "__main__":
    main()