"""The reduction (magic_workflow.py --peak-space detector) and the Detectors
tab of the NeXus window find the same peaks in the same file: the same
voxel angles, the same raw-TOF bins, the same search.  The reduction cuts the
frame to its time window (step 2), so the tab may find more peaks, but only
outside that window.

Needs Mantid and a NeXus file adapted for Mantid, one segment:

    MAGIC_TEST_NXS=run.nxs python -m pytest mantid_workflow/data_reduction/tests
"""
import os
import sys

import numpy as np
import pytest

FILE = os.environ.get("MAGIC_TEST_NXS", "")
pytestmark = pytest.mark.skipif(not os.path.exists(FILE),
                                reason="MAGIC_TEST_NXS not set")

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUI = os.path.join(HERE, "..", "..", "mantid_gui")


def test_same_peaks(tmp_path, monkeypatch):
    pytest.importorskip("mantid")
    h5py = pytest.importorskip("h5py")
    sys.path[:0] = [HERE, GUI]
    import magic_workflow as mw
    import nexus_geometry as geo
    import nexus_tabs
    monkeypatch.chdir(tmp_path)
    # no cut in lambda or 2theta: the same events as the raw file
    assert mw.main([FILE, "--steps", "load,propose,prepare,peaks",
                    "--peak-space", "detector", "--lambda", "0.01,20",
                    "--two-theta-min", "0", "--out", "same"]) in (0, None)
    state = next(iter(mw.RUN.values()))
    reduction = state["det_peaks"]
    with h5py.File(FILE, "r") as h:
        path = geo.banks(h)["magic_detector_a"]
        segs = geo.segments(h, path)
        tab = nexus_tabs.search_peaks(h, path, segs[0] if segs else None)
    # every peak of the reduction is a peak of the tab, at the same place
    used = np.zeros(len(tab["tof"]), dtype=bool)
    for g, n, t in zip(reduction["gamma"], reduction["nu"], reduction["tof"]):
        d = np.hypot(tab["gamma"] - g, tab["nu"] - n)
        k = int(np.argmin(d + 100*np.abs(np.log(tab["tof"]/t))))
        assert d[k] < 0.05 and abs(tab["tof"][k]/t - 1) < 1e-3
        used[k] = True
    # the tab sees the whole frame; the reduction only its time window (step
    # 2), so the tab may have more, but only outside that window
    lo, hi = state["t_window"]
    extra = tab["tof"][~used]
    assert ((extra < lo*1.01) | (extra > hi*0.99)).all()
