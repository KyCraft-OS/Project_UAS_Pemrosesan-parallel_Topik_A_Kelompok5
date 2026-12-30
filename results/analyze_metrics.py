import argparse
from pathlib import Path
import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent


def df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                vals.append("-" if np.isnan(v) else f"{v:.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def analyze_cpu(cpu_df: pd.DataFrame) -> pd.DataFrame:
    agg = (
        cpu_df.groupby(["operation", "method", "N", "p"], as_index=False)["time_ms"]
        .agg(runs="count", median_ms="median", mean_ms="mean", std_ms="std")
    )
    agg["std_ms"] = agg["std_ms"].fillna(0.0)

    rows = []
    for op in ["fft", "corr"]:
        sub_op = agg[agg["operation"] == op]
        for n in sorted(sub_op["N"].unique()):
            sub = sub_op[sub_op["N"] == n]
            seq_row = sub[sub["method"] == "seq"]
            par1_row = sub[(sub["method"] == "cpu_par") & (sub["p"] == 1)]

            t_seq = float(seq_row["median_ms"].iloc[0]) if not seq_row.empty else np.nan
            t_par1 = float(par1_row["median_ms"].iloc[0]) if not par1_row.empty else np.nan

            # Baris baseline sekuensial
            if not seq_row.empty:
                r = seq_row.iloc[0]
                rows.append({
                    "operation": op,
                    "N": int(n),
                    "method": "seq",
                    "p": 1,
                    "median_ms": float(r["median_ms"]),
                    "mean_std_ms": f"{r['mean_ms']:.3f} ± {r['std_ms']:.3f}",
                    "speedup_abs": 1.0,
                    "speedup_rel": np.nan,
                    "eff_abs": 1.0,
                    "eff_rel": np.nan,
                    "kf_abs": np.nan,
                    "kf_rel": np.nan,
                })

            # Baris CPU paralel (p = 1, 2, 4, 8)
            par_rows = sub[sub["method"] == "cpu_par"].sort_values("p")
            for _, r in par_rows.iterrows():
                p = int(r["p"])
                tp = float(r["median_ms"])
                s_abs = (t_seq / tp) if (np.isfinite(t_seq) and tp > 0) else np.nan
                s_rel = (t_par1 / tp) if (np.isfinite(t_par1) and tp > 0) else np.nan
                eff_abs = (s_abs / p) if np.isfinite(s_abs) else np.nan
                eff_rel = (s_rel / p) if np.isfinite(s_rel) else np.nan

                kf_abs = (((1.0 / s_abs) - (1.0 / p)) / (1.0 - (1.0 / p))) if (p > 1 and np.isfinite(s_abs) and s_abs > 0) else np.nan
                kf_rel = (((1.0 / s_rel) - (1.0 / p)) / (1.0 - (1.0 / p))) if (p > 1 and np.isfinite(s_rel) and s_rel > 0) else np.nan

                rows.append({
                    "operation": op,
                    "N": int(n),
                    "method": "cpu_par",
                    "p": p,
                    "median_ms": tp,
                    "mean_std_ms": f"{r['mean_ms']:.3f} ± {r['std_ms']:.3f}",
                    "speedup_abs": s_abs,
                    "speedup_rel": s_rel,
                    "eff_abs": eff_abs,
                    "eff_rel": eff_rel,
                    "kf_abs": kf_abs,
                    "kf_rel": kf_rel,
                })

    return pd.DataFrame(rows)


def analyze_gpu(gpu_df: pd.DataFrame, cpu_sum: pd.DataFrame) -> pd.DataFrame:
    agg = (
        gpu_df.groupby(["operation", "N"], as_index=False)
        .agg(
            runs=("total_ms", "count"),
            median_h2d_ms=("h2d_ms", "median"),
            median_kernel_ms=("kernel_ms", "median"),
            median_d2h_ms=("d2h_ms", "median"),
            median_total_ms=("total_ms", "median"),
            mean_total_ms=("total_ms", "mean"),
            std_total_ms=("total_ms", "std"),
        )
    )
    agg["std_total_ms"] = agg["std_total_ms"].fillna(0.0)

    rows = []
    for op in ["fft", "corr"]:
        sub = agg[agg["operation"] == op].sort_values("N")
        for _, g in sub.iterrows():
            n = int(g["N"])
            c_seq = cpu_sum[(cpu_sum["operation"] == op) & (cpu_sum["N"] == n) & (cpu_sum["method"] == "seq")]
            c_par = cpu_sum[(cpu_sum["operation"] == op) & (cpu_sum["N"] == n) & (cpu_sum["method"] == "cpu_par")]

            t_seq = float(c_seq["median_ms"].iloc[0]) if not c_seq.empty else np.nan
            t_best_cpu = float(c_par["median_ms"].min()) if not c_par.empty else np.nan
            best_p = int(c_par.loc[c_par["median_ms"].idxmin(), "p"]) if not c_par.empty else 0

            h2d = float(g["median_h2d_ms"])
            kern = float(g["median_kernel_ms"])
            d2h = float(g["median_d2h_ms"])
            tot = float(g["median_total_ms"])
            xfer_pct = ((h2d + d2h) / (h2d + kern + d2h)) * 100.0 if (h2d + kern + d2h) > 0 else np.nan

            rows.append({
                "operation": op,
                "N": n,
                "h2d_ms": h2d,
                "kernel_ms": kern,
                "d2h_ms": d2h,
                "gpu_total_ms": tot,
                "gpu_mean_std_ms": f"{g['mean_total_ms']:.3f} ± {g['std_total_ms']:.3f}",
                "transfer_pct": xfer_pct,
                "cpu_seq_ms": t_seq,
                "cpu_best_ms": t_best_cpu,
                "cpu_best_p": best_p,
                "speedup_gpu_vs_seq": (t_seq / tot) if (np.isfinite(t_seq) and tot > 0) else np.nan,
                "speedup_gpu_vs_cpu_best": (t_best_cpu / tot) if (np.isfinite(t_best_cpu) and tot > 0) else np.nan,
                "speedup_kern_vs_seq": (t_seq / kern) if (np.isfinite(t_seq) and kern > 0) else np.nan,
            })

    return pd.DataFrame(rows)


def build_markdown(cpu_sum: pd.DataFrame, gpu_sum: pd.DataFrame, cold_cpu_path: Path, cold_gpu_path: Path) -> str:
    sections = ["# Ringkasan Metrik Eksperimen Topik A\n"]

    sections.append("## 1. Strong Scaling, Efisiensi, & Karp–Flatt CPU\n")
    sections.append(df_to_md(cpu_sum) + "\n")

    sections.append("## 2. Perbandingan GPU (T4) vs CPU & Breakdown Transfer Memori\n")
    sections.append(df_to_md(gpu_sum) + "\n")

    sections.append("## 3. Ringkasan Titik Break-Even (GPU Total < CPU)\n")
    be_lines = []
    for op in ["fft", "corr"]:
        sub = gpu_sum[gpu_sum["operation"] == op].sort_values("N")
        win_seq = sub[sub["speedup_gpu_vs_seq"] > 1.0]["N"].tolist()
        win_par = sub[sub["speedup_gpu_vs_cpu_best"] > 1.0]["N"].tolist()
        be_lines.append(
            f"- **{op.upper()}**: GPU Total mulai menang atas CPU Sekuensial pada `N = {win_seq[0]:,}` "
            if win_seq else f"- **{op.upper()}**: GPU Total belum melampaui CPU Sekuensial pada rentang uji "
        )
        be_lines[-1] += (
            f"| menang atas CPU Paralel Terbaik pada `N = {win_par[0]:,}`."
            if win_par else "| belum melampaui CPU Paralel Terbaik pada rentang uji."
        )
    sections.append("\n".join(be_lines) + "\n")

    if cold_cpu_path.exists():
        sections.append("## 4. Cold-Start CPU\n")
        sections.append(df_to_md(pd.read_csv(cold_cpu_path)) + "\n")
    if cold_gpu_path.exists():
        sections.append("## 5. Cold-Start GPU\n")
        sections.append(df_to_md(pd.read_csv(cold_gpu_path)) + "\n")

    return "\n".join(sections)


def main():
    parser = argparse.ArgumentParser(description="Analisis metrik benchmark Topik A.")
    parser.add_argument("--cpu-csv", type=Path, default=RESULTS_DIR / "cpu_benchmark.csv")
    parser.add_argument("--gpu-csv", type=Path, default=RESULTS_DIR / "gpu_benchmark.csv")
    args = parser.parse_args()

    cpu_df = pd.read_csv(args.cpu_csv)
    gpu_df = pd.read_csv(args.gpu_csv)

    cpu_sum = analyze_cpu(cpu_df)
    gpu_sum = analyze_gpu(gpu_df, cpu_sum)

    cpu_out = RESULTS_DIR / "summary_cpu.csv"
    gpu_out = RESULTS_DIR / "summary_gpu.csv"
    md_out = RESULTS_DIR / "summary_tables.md"

    cpu_sum.to_csv(cpu_out, index=False)
    gpu_sum.to_csv(gpu_out, index=False)

    md_text = build_markdown(
        cpu_sum,
        gpu_sum,
        RESULTS_DIR / "cpu_coldstart.csv",
        RESULTS_DIR / "gpu_coldstart.csv",
    )
    md_out.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"[OK] Tersimpan:\n- {cpu_out}\n- {gpu_out}\n- {md_out}")


if __name__ == "__main__":
    main()
