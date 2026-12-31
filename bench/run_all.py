import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

STEPS = [
    [PY, str(ROOT / "data" / "download_verified_datasets.py"), "verify", "--topik", "A", "--out", str(ROOT / "data" / "verified")],
    [PY, str(ROOT / "tests" / "test_correctness.py")],
    [PY, str(ROOT / "bench" / "run_cpu_benchmark.py")],
    [PY, str(ROOT / "results" / "analyze_metrics.py")],
    [PY, str(ROOT / "results" / "plot_results.py")],
]

for cmd in STEPS:
    print(f"\n>>> Menjalankan: {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=ROOT)

print("\n[SELESAI] Seluruh tahapan reproduksi lokal berhasil dijalankan.")