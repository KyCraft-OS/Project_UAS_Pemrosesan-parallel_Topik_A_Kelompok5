# Akselerasi Pemrosesan Sinyal RF (CPU Multi-Core vs. GPU)

Proyek Akhir Mata Kuliah Pemrograman Paralel – Kelompok 5 (Topik A).

## Anggota Kelompok
1. Dzaky Ramadhan Amir / 2411511002
2. Leonard Dani Agustian / 2411513028
3. Hafizh Ikhwanul Muslim / 2411512022

## Spesifikasi Lingkungan Eksperimen
| Komponen | Mesin CPU Lokal | Mesin GPU Cloud (Google Colab T4) |
| :--- | :--- | :--- |
| Model CPU | Intel Core i7-1255U (2 P-core + 8 E-core, 10 fisik / 12 logis, L3 12 MB, hingga 4,7 GHz) | x86_64 |
| Core Fisik / Logis | 10 fisik / 12 logis | 1 fisik / 2 logis |
| RAM | 31,7 GB | 12,67 GB |
| Model GPU & VRAM | – (uji CPU lokal) | Tesla T4 (14,56 GB VRAM, CUDA Runtime 13000) |
| Sistem Operasi (OS) | Windows-11-10.0.26300-SP0 | Linux-6.6.159+-x86_64-with-glibc2.39 |
| Versi Python & GIL | Python 3.14.7 (64-bit, GIL aktif: `true`) | Python 3.13.18 (GIL aktif: `true`) |
| Mode Daya / Charger | Tercolok charger / Best Performance | Cloud VM (Google Colab) |
| Versi Pustaka Utama | NumPy 2.5.5, SciPy 1.18.1, Numba 0.68.1, Pandas 3.1.2, Matplotlib 3.11.2, Threadpoolctl 3.8.0 | CuPy 14.0.1, NumPy 2.4.6 |

## Struktur Repositori
- `bench/` — Skrip benchmark CPU, skrip reproduksi satu perintah (`run_all.py`), demo live (`demo_live.py`), dan notebook GPU Colab T4 (`gpu_benchmark_topik_a.ipynb`)
- `data/` — Skrip verifikasi dan manifest dataset (data mentah tidak diunggah ke Git, dibangkitkan lokal dengan seed 2026)
- `results/` — Spesifikasi lingkungan (JSON), log CSV mentah, skrip analisis & grafik, serta gambar hasil 300 dpi
- `src/` — Implementasi sekuensial, CPU paralel, utilitas, dan konfigurasi
- `tests/` — Uji kebenaran output (`< 1e-4`)
- `requirements.lock` & `requirements.txt` — Daftar dependensi lingkungan Python

## Cara Reproduksi

1. **Instalasi dependensi:**
   ```bash
   pip install -r requirements.lock
   ```
   *(Atau menggunakan daftar paket utama: `pip install -r requirements.txt`)*

2. **Pembangkitan & verifikasi dataset lokal (seed 2026):**
   ```bash
   python data/download_verified_datasets.py freeze --topik A --out data/verified
   python data/download_verified_datasets.py verify --topik A --out data/verified
   ```

3. **Reproduksi satu perintah (verifikasi, uji kebenaran, benchmark CPU, analisis metrik, & pembuatan grafik):**
   ```bash
   python bench/run_all.py
   ```

4. **Eksekusi per bagian & Demo Live:**
   - **Uji kebenaran (`< 1e-4`):** `python tests/test_correctness.py`
   - **Benchmark penuh CPU lokal:** `python bench/run_cpu_benchmark.py`
   - **Demo live cepat CPU:** `python bench/demo_live.py`
   - **Benchmark & demo GPU (Colab T4):** buka dan jalankan `bench/gpu_benchmark_topik_a.ipynb`
   - **Analisis metrik & grafik dari CSV:** `python results/analyze_metrics.py` lalu `python results/plot_results.py`

## Catatan Penggunaan AI
Alat bantu AI digunakan sebatas untuk membantu pengecekan sintaks/debugging dan penyuntingan bahasa pada dokumentasi. Seluruh eksperimen dijalankan langsung pada perangkat uji lokal maupun Google Colab T4, dan semua angka pada tabel maupun grafik berasal langsung dari log CSV mentah di repositori.
