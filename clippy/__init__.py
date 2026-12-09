"""Clippy: a free, local AI clipper (long video in, vertical 9:16 clips out)."""

import os

__version__ = "1.0.0"


def _one_blas_thread() -> None:
    """Frames are composed on many threads at once; numpy's BLAS starting its own threads under each of them makes the
    matrix products of the Lanczos warp several times slower. Set before numpy loads."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


_one_blas_thread()
