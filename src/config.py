from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"

DTYPE = "complex64"
THREAD_COUNTS = [1, 2, 4, 8]
REL_ERROR_TOL = 1e-4

IQ_STREAM_NAME = "iq_stream_10M"
FRAMES_FILENAME = "frames_sintetis_N2x128.npz"
