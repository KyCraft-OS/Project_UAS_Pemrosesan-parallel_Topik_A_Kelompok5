import os
import numpy as np
from src.config import IQ_STREAM_PATH, TEMPLATE_LEN, TEMPLATE_START


def lock_blas_threads():
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"


def load_iq_stream():
    return np.load(IQ_STREAM_PATH).astype(np.complex64, copy=False)


def get_template(stream):
    return np.ascontiguousarray(stream[TEMPLATE_START : TEMPLATE_START + TEMPLATE_LEN], dtype=np.complex64)


def relative_error(ref, test):
    ref_arr = np.asarray(ref, dtype=np.complex128)
    test_arr = np.asarray(test, dtype=np.complex128)
    denom = np.linalg.norm(ref_arr)
    if denom == 0.0:
        return float(np.linalg.norm(ref_arr - test_arr))
    return float(np.linalg.norm(ref_arr - test_arr) / denom)