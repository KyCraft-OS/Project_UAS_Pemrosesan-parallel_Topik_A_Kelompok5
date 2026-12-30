# Akselerasi Pemrosesan Sinyal RF (CPU Multi-Core vs. GPU)

Proyek Akhir Mata Kuliah Pemrograman Paralel – Kelompok 5 (Topik A).

## Anggota Kelompok
1. Dzaky Ramadhan Amir/2411511002
2. Leonard Dani Agustian/2411513028
3. Hafizh Ikhwanul Muslim/2411512022

## Spesifikasi Lingkungan Eksperimen
| Komponen | Mesin CPU Lokal | Mesin GPU Cloud (Google Colab T4) |
| :--- | :--- | :--- |
| Model CPU | Intel Core i7-1255U (2 P-core + 8 E-core, 10 fisik / 12 logis, L3 12 MB, hingga 4,7 GHz) | x86_64 |
| Core Fisik / Logis | 10 fisik / 12 logis | 1 fisik / 2 logis |
| RAM | 31.7 GB | 12.67 GB |
| Model GPU & VRAM | Uji CPU lokal | Tesla T4 (14.56 GB VRAM, CUDA Runtime 13000) |
| Sistem Operasi (OS) | Windows-11-10.0.26300-SP0 | Linux-6.6.159+-x86_64-with-glibc2.39 |
| Versi Python & GIL | Python 3.14.7 (64-bit, GIL aktif: `true`) | Python 3.13.18 (GIL aktif: `true`) |
| Mode Daya / Charger | Tercolok charger / Best Performance | Cloud VM (Google Colab) |
| Versi Pustaka Utama | NumPy 2.5.5, SciPy 1.18.1, Numba 0.68.1, Pandas 3.1.2, Matplotlib 3.11.2, Threadpoolctl 3.8.0 | CuPy 14.0.1, NumPy 2.4.6 |

## Struktur Repositori
- `bench/` — Skrip benchmark & pengujian dan notebook benchmark GPU Colab T4 (`bench/gpu_benchmark_topik_a.ipynb`)
- `data/` — Skrip verifikasi dan manifest dataset (data mentah tidak diunggah ke Git, dibangkitkan lokal dengan seed 2026)
- `results/` — Hasil JSON spesifikasi mesin & CSV/grafik benchmark
- `src/` — Implementasi sekuensial, CPU paralel, utilitas, dan konfigurasi
- `tests/` — Uji kebenaran output (< 1e-4)

## Cara Reproduksi

1. **Instalasi dependensi:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Verifikasi & pembangkitan dataset lokal (seed 2026):**
   ```bash
   python data/download_verified_datasets.py freeze --topik A --out data/verified
   python data/download_verified_datasets.py verify --topik A --out data/verified
   ```

3. **Uji kebenaran output (`< 1e-4`):**
   ```bash
   python tests/test_correctness.py
   ```

4. **Menjalankan benchmark & pembuatan grafik:**
   - **CPU lokal:** `python bench/run_cpu_benchmark.py` (benchmark penuh) dan `python bench/demo_live.py` (demo live cepat).
   - **GPU (Colab T4):** buka dan jalankan seluruh sel di `bench/gpu_benchmark_topik_a.ipynb`.
   - **Analisis metrik:** `python results/analyze_metrics.py`
   - **Pembuatan grafik:** `python results/plot_results.py`
