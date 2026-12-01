import os

from clippy import render


def test_composing_uses_up_to_sixteen_threads_and_keeps_them_fed():
    assert render.WORKERS == min(16, os.cpu_count() or 4)
    assert render.INFLIGHT == 2 * render.WORKERS
