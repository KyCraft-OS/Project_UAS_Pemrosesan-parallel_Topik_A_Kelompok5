from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
IQ_STREAM_PATH = BASE_DIR / "data" / "verified" / "topik_a" / "iq_stream_10M_complex64.npy"

SIGNAL_SIZES = [10_000, 100_000, 1_000_000, 10_000_000]
CPU_THREADS = [1, 2, 4, 8]
TEMPLATE_START = 1024
TEMPLATE_LEN = 128
REL_ERROR_TOL = 1e-4

WARMUP_RUNS = 2
TIMED_RUNS = 7