from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent
FIG_DIR = RESULTS_DIR / "figures"
CPU_CSV = RESULTS_DIR / "cpu_benchmark.csv"
GPU_CSV = RESULTS_DIR / "gpu_benchmark.csv"

OP_TITLES = {"fft": "FFT 1D (complex64)", "corr": "Korelasi Silang 1D (M=128)"}
N_LABELS = {10_000: r"$10^4$", 100_000: r"$10^5$", 1_000_000: r"$10^6$", 10_000_000: r"$10^7$"}
N_ORDER = [10_000, 100_000, 1_000_000, 10_000_000]
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})


def load_medians():
    cpu_df = pd.read_csv(CPU_CSV)
    gpu_df = pd.read_csv(GPU_CSV)

    cpu_med = (
        cpu_df.groupby(["operation", "method", "N", "p"], as_index=False)["time_ms"]
        .median()
        .rename(columns={"time_ms": "median_ms"})
    )
    gpu_med = (
        gpu_df.groupby(["operation", "N"], as_index=False)[["h2d_ms", "kernel_ms", "d2h_ms", "total_ms"]]
        .median()
    )
    return cpu_med, gpu_med


def plot_cpu_scaling_efficiency(cpu_med):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True)
    p_vals = [1, 2, 4, 8]

    for col, op in enumerate(["fft", "corr"]):
        sub = cpu_med[(cpu_med["operation"] == op) & (cpu_med["method"] == "cpu_par")]
        ax_sp = axes[0, col]
        ax_ef = axes[1, col]

        for idx, n in enumerate(N_ORDER):
            dn = sub[sub["N"] == n].sort_values("p")
            t1 = dn.loc[dn["p"] == 1, "median_ms"].values[0]
            ps = dn["p"].values
            sp = t1 / dn["median_ms"].values
            ef = sp / ps

            ax_sp.plot(ps, sp, marker="o", linewidth=1.8, color=COLORS[idx], label=f"N = {N_LABELS[n]}")
            ax_ef.plot(ps, ef, marker="s", linewidth=1.8, color=COLORS[idx], label=f"N = {N_LABELS[n]}")

        ax_sp.plot(p_vals, p_vals, linestyle="--", color="black", linewidth=1.2, label="Ideal (Linear)")
        ax_sp.set_title(f"{OP_TITLES[op]} — Strong Scaling")
        ax_sp.set_ylabel("Speedup Relatif ($S_p = T_1 / T_p$)")
        ax_sp.set_xticks(p_vals)
        ax_sp.legend(loc="best", frameon=True)

        ax_ef.axhline(1.0, linestyle="--", color="black", linewidth=1.1, label="Ideal ($E_p = 1$)")
        ax_ef.set_title(f"{OP_TITLES[op]} — Efisiensi Paralel")
        ax_ef.set_xlabel("Jumlah Thread CPU ($p$)")
        ax_ef.set_ylabel("Efisiensi ($E_p = S_p / p$)")
        ax_ef.set_xticks(p_vals)
        ax_ef.set_ylim(bottom=0)
        ax_ef.legend(loc="best", frameon=True)

    fig.tight_layout()
    out = FIG_DIR / "fig1_cpu_scaling_efficiency.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out}")


def plot_runtime_breakeven(cpu_med, gpu_med):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))

    for col, op in enumerate(["fft", "corr"]):
        ax = axes[col]
        seq = cpu_med[(cpu_med["operation"] == op) & (cpu_med["method"] == "seq")].set_index("N")["median_ms"]
        par = cpu_med[(cpu_med["operation"] == op) & (cpu_med["method"] == "cpu_par")]
        best_cpu = par.groupby("N")["median_ms"].min()
        gpu = gpu_med[gpu_med["operation"] == op].set_index("N")

        ax.plot(N_ORDER, [seq[n] for n in N_ORDER], marker="o", linewidth=1.9, color="#7f7f7f", label="CPU Sekuensial")
        ax.plot(N_ORDER, [best_cpu[n] for n in N_ORDER], marker="s", linewidth=2.0, color="#1f77b4", label="CPU Paralel Terbaik")
        ax.plot(N_ORDER, [gpu.loc[n, "total_ms"] for n in N_ORDER], marker="^", linewidth=2.0, color="#d62728", label="GPU Total (H2D+Kernel+D2H)")
        ax.plot(N_ORDER, [gpu.loc[n, "kernel_ms"] for n in N_ORDER], marker="D", linestyle="--", linewidth=1.7, color="#2ca02c", label="GPU Kernel Saja")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(N_ORDER)
        ax.set_xticklabels([N_LABELS[n] for n in N_ORDER])
        ax.set_title(f"{OP_TITLES[op]} — Waktu Eksekusi & Break-Even")
        ax.set_xlabel("Ukuran Sinyal ($N$ sampel)")
        ax.set_ylabel("Median Waktu Eksekusi (ms, skala log)")

        if op == "fft":
            be_n = 100_000
            be_text = "Break-even\n($N = 10^5$)"
            offset = (18, -34)
        else:
            be_n = 10_000
            be_text = "GPU unggul\nsejak $N = 10^4$"
            offset = (20, -28)

        be_y = gpu.loc[be_n, "total_ms"]
        ax.annotate(
            be_text,
            xy=(be_n, be_y),
            xytext=offset,
            textcoords="offset points",
            fontsize=8,
            color="#b22222",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d62728", alpha=0.92),
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2),
        )

        ax.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    out = FIG_DIR / "fig2_runtime_breakeven.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out}")


def plot_gpu_breakdown(gpu_med):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5), sharey=True)
    x = np.arange(len(N_ORDER))
    labels = [N_LABELS[n] for n in N_ORDER]

    for col, op in enumerate(["fft", "corr"]):
        ax = axes[col]
        g = gpu_med[gpu_med["operation"] == op].set_index("N").loc[N_ORDER]
        comp_sum = g["h2d_ms"] + g["kernel_ms"] + g["d2h_ms"]
        p_h2d = (g["h2d_ms"] / comp_sum * 100.0).values
        p_kern = (g["kernel_ms"] / comp_sum * 100.0).values
        p_d2h = (g["d2h_ms"] / comp_sum * 100.0).values

        ax.bar(x, p_h2d, width=0.55, color="#1f77b4", label="H2D (CPU → GPU)")
        ax.bar(x, p_kern, width=0.55, bottom=p_h2d, color="#2ca02c", label="Kernel GPU")
        ax.bar(x, p_d2h, width=0.55, bottom=p_h2d + p_kern, color="#ff7f0e", label="D2H (GPU → CPU)")

        for i in range(len(x)):
            if p_h2d[i] >= 8:
                ax.text(x[i], p_h2d[i] / 2, f"{p_h2d[i]:.1f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
            if p_kern[i] >= 8:
                ax.text(x[i], p_h2d[i] + p_kern[i] / 2, f"{p_kern[i]:.1f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
            if p_d2h[i] >= 8:
                ax.text(x[i], p_h2d[i] + p_kern[i] + p_d2h[i] / 2, f"{p_d2h[i]:.1f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 118)
        ax.set_title(f"{OP_TITLES[op]} — Proporsi Waktu GPU")
        ax.set_xlabel("Ukuran Sinyal ($N$ sampel)")
        if col == 0:
            ax.set_ylabel("Proporsi Waktu Total GPU (%)")
        ax.legend(loc="upper center", ncol=3, frameon=True, fontsize=8)

    fig.tight_layout()
    out = FIG_DIR / "fig3_gpu_breakdown.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out}")


def plot_karp_flatt(cpu_med):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    p_kf = [2, 4, 8]

    for col, op in enumerate(["fft", "corr"]):
        ax = axes[col]
        sub = cpu_med[(cpu_med["operation"] == op) & (cpu_med["method"] == "cpu_par")]

        for idx, n in enumerate(N_ORDER):
            dn = sub[sub["N"] == n].set_index("p")["median_ms"]
            t1 = dn[1]
            e_vals = []
            for p in p_kf:
                sp = t1 / dn[p]
                e = ((1.0 / sp) - (1.0 / p)) / (1.0 - (1.0 / p))
                e_vals.append(e)
            ax.plot(p_kf, e_vals, marker="o", linewidth=1.8, color=COLORS[idx], label=f"N = {N_LABELS[n]}")

        ax.axhline(0.0, linestyle="--", color="black", linewidth=1.1, label="Ideal ($e = 0$)")
        ax.set_title(f"{OP_TITLES[op]} — Metrik Karp–Flatt ($e$)")
        ax.set_xlabel("Jumlah Thread CPU ($p$)")
        ax.set_ylabel("Fraksi Serial Terukur ($e$)")
        ax.set_xticks(p_kf)
        ax.legend(loc="best", frameon=True)

    fig.tight_layout()
    out = FIG_DIR / "fig4_karp_flatt.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cpu_med, gpu_med = load_medians()
    plot_cpu_scaling_efficiency(cpu_med)
    plot_runtime_breakeven(cpu_med, gpu_med)
    plot_gpu_breakdown(gpu_med)
    plot_karp_flatt(cpu_med)
    print("\nSemua grafik 300 dpi berhasil dibuat di results/figures/.")


if __name__ == "__main__":
    main()