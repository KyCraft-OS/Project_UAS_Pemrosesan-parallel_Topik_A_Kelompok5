# Akselerasi Pemrosesan Sinyal RF (CPU Multi-Core vs. GPU)

Proyek Akhir Mata Kuliah Pemrograman Paralel – Kelompok 5 (Topik A).

## Anggota Kelompok
1. Dzaky Ramadhan Amir/2411511002
2. Leonard Dani Agustian/2411513028
3. Hafizh Ikhwanul Muslim/2411512022

## Spesifikasi Lingkungan Eksperimen
| Komponen | Mesin CPU Lokal | Mesin GPU Cloud (Google Colab T4) |
| :--- | :--- | :--- |
| Model CPU | [ISI DARI results/env_cpu.json] | [ISI DARI results/env_gpu.json] |
| Core Fisik / Logis | [ISI DARI results/env_cpu.json] | [ISI DARI results/env_gpu.json] |
| RAM | [ISI DARI results/env_cpu.json] | [ISI DARI results/env_gpu.json] |
| Model GPU & VRAM | [ISI DARI results/env_cpu.json] | [ISI DARI results/env_gpu.json] |
| Sistem Operasi (OS) | [ISI DARI results/env_cpu.json] | [ISI DARI results/env_gpu.json] |
| Versi Python & GIL | [ISI DARI results/env_cpu.json] | [ISI DARI results/env_gpu.json] |
| Mode Daya / Charger | [ISI DARI results/env_cpu.json] | [ISI DARI results/env_gpu.json] |
| Versi Pustaka Utama | [ISI DARI results/env_cpu.json] | [ISI DARI results/env_gpu.json] |

## Struktur Repositori
- `bench/` — Skrip benchmark & pengujian dan notebook benchmark GPU Colab T4 (`bench/gpu_benchmark_topik_a.ipynb`)
- `data/` — Skrip verifikasi dan manifest dataset (data mentah tidak diunggah ke Git, dibangkitkan lokal dengan seed 2026)
- `results/` — Hasil JSON spesifikasi mesin & CSV/grafik benchmark
- `src/` — Implementasi sekuensial, CPU paralel, utilitas, dan konfigurasi
- `tests/` — Uji kebenaran output (< 1e-4)

## Cara Reproduksi
1. **Instalasi dependensi dari lock file:**
   ```bash
   pip install -r requirements.lock
