"""Peak search on the Detectors tab of the NeXus window, on a small synthetic
NeXus file (h5py; no Mantid).

    QT_QPA_PLATFORM=offscreen python -m pytest mantid_gui/tests
"""
import csv
import os
import sys

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import nexus_geometry as geo  # noqa: E402

PEAKS = [(30.0, 5.0, 20000.0), (50.0, -8.0, 40000.0), (70.0, 10.0, 30000.0)]


def make_file(path, seed=3):
    """A bank of voxels on a cylinder of 1 m (gamma 20..80 deg, nu -20..20
    deg, 4 depth levels), a flat background and three peaks; two segments
    (omega 0 and 10) with the same events."""
    rng = np.random.default_rng(seed)
    g = np.radians(np.arange(20.0, 80.0, 0.25))
    n = np.radians(np.arange(-20.0, 20.0, 0.25))
    G, N, L = np.meshgrid(g, n, np.arange(4), indexing="ij")
    r = 1.0 + 0.01*L
    x, z, y = r*np.sin(G), r*np.cos(G), r*np.tan(N)
    numbers = np.arange(1, x.size + 1)
    ids = [rng.choice(numbers, 300000)]
    tofs = [rng.uniform(1000.0, 70000.0, 300000)]
    gam = np.degrees(G).ravel()
    nu = np.degrees(np.arctan2(y, np.hypot(x, z))).ravel()
    for gc, nc, tc in PEAKS:
        near = numbers[(gam - gc)**2 + (nu - nc)**2 < 0.6**2]
        ids.append(rng.choice(near, 3000))
        tofs.append(rng.normal(tc, 0.002*tc, 3000))
    ids, tofs = np.concatenate(ids), np.concatenate(tofs)
    order = rng.permutation(len(ids))
    ids, tofs = ids[order], tofs[order]
    half = len(ids)
    with h5py.File(path, "w") as f:
        e = f.create_group("entry")
        e.attrs["NX_class"] = "NXentry"
        inst = e.create_group("instrument")
        inst.attrs["NX_class"] = "NXinstrument"
        bank = inst.create_group("magic_detector_a")
        bank.attrs["NX_class"] = "NXdetector"
        bank["x_pixel_offset"] = x.ravel()
        bank["y_pixel_offset"] = y.ravel()
        bank["z_pixel_offset"] = z.ravel()
        bank["detector_number"] = numbers
        ev = bank.create_group("data")
        ev.attrs["NX_class"] = "NXevent_data"
        ev["event_id"] = np.concatenate([ids, ids])
        ev["event_time_offset"] = (np.concatenate([tofs, tofs])*1e3
                                   ).astype(np.int64)
        ev["event_time_offset"].attrs["units"] = "ns"
        ev["event_time_zero"] = np.array([0, 10**9], dtype=np.int64)
        ev["event_index"] = np.array([0, half], dtype=np.int64)
        stick = e.create_group("sample_stick_rotation")
        stick["time"] = np.array([0, 10**9], dtype=np.int64)
        stick["value"] = np.array([0.0, 10.0])
    return path


def test_bank_picture_and_counts(tmp_path):
    f_nxs = make_file(tmp_path / "a.nxs")
    with h5py.File(f_nxs, "r") as h:
        path = geo.banks(h)["magic_detector_a"]
        segs = geo.segments(h, path)
        assert [s["omega"] for s in segs] == [0.0, 10.0]
        counts, _, hist = geo.bank_counts(h, path, segs[0])
        assert counts.sum() == hist.sum() == 309000
        flat = np.zeros(len(counts), dtype=int)          # everything: one pixel
        image = geo.bank_picture(h, path, segs[1], flat, np.array([0.0, 4e4,
                                                                   8e4]))
        assert image.shape == (1, 2) and image.sum() == 309000


def test_search_peaks_finds_the_three(tmp_path):
    import nexus_tabs
    f_nxs = make_file(tmp_path / "a.nxs")
    with h5py.File(f_nxs, "r") as h:
        path = geo.banks(h)["magic_detector_a"]
        seg = geo.segments(h, path)[0]
        out = nexus_tabs.search_peaks(h, path, seg, z_min=20)
    assert len(out["tof"]) == 3
    for gc, nc, tc in PEAKS:
        k = np.argmin(np.abs(out["tof"] - tc))
        assert out["gamma"][k] == pytest.approx(gc, abs=0.3)
        assert out["nu"][k] == pytest.approx(nc, abs=0.3)
        assert out["tof"][k] == pytest.approx(tc, rel=0.005)
        assert np.linalg.norm(out["xyz"][k]) == pytest.approx(1.0, abs=0.05)


def test_detectors_tab(tmp_path):
    pytest.importorskip("PyQt5")
    from qt_compat import QtWidgets
    import nexus_tabs
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    f_nxs = make_file(tmp_path / "a.nxs")
    with h5py.File(f_nxs, "r") as h:
        tab = nexus_tabs.DetectorsTab()
        tab.set_file(h, str(f_nxs))
        tab.peak_z.setText("20")
        tab.find_peaks()
        assert len(tab.peaks) == 6                        # 3 per segment
        assert tab.table.rowCount() == 6
        assert tab.lower.tabText(1) == "Peaks (6)"
        tab.table.selectRow(0)
        p = tab.peaks[tab.selected_peak]
        assert tab.tof_lo.value() < p["tof"]/1e3 < tab.tof_hi.value()
        assert [i.data(0x0100) for i in tab.segments.selectedItems()] == \
            [p["segment"]]
        name = tmp_path / "p.csv"
        nexus_tabs.write_peaks(str(name), tab.peaks, str(f_nxs))
        rows = list(csv.DictReader(open(name)))
        assert len(rows) == 6 and float(rows[0]["tof_us"]) > 0
    del app


def test_angle_view(tmp_path):
    """View 'γ, ν, TOF': the events binned as the search bins them, the
    found peaks drawn at their (γ, ν, TOF)."""
    pytest.importorskip("PyQt5")
    from qt_compat import QtWidgets
    import view3d
    import nexus_tabs
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    f_nxs = make_file(tmp_path / "a.nxs")
    with h5py.File(f_nxs, "r") as h:
        tab = nexus_tabs.DetectorsTab()
        tab.set_file(h, str(f_nxs))
        tab.peak_z.setText("20")
        tab.find_peaks()
        tab.segments.item(0).setSelected(True)
        tab.view_mode.setCurrentIndex(1)
        tab.draw()
        text = tab.info.text()
        assert "(γ, ν, TOF) bins" in text and "3 found peaks" in text, text
        assert tab.cloud is not None
        pos = tab.cloud["pos"]
        assert np.abs(pos).max() <= 2.0 + 1e-9         # the [-2, 2] box
        if view3d.BACKEND != "opengl":
            labels = [t.get_text() for t in tab.scene.ax.get_yticklabels()]
            assert any(lab for lab in labels)           # real gamma values
        tab.view_mode.setCurrentIndex(0)                # back: no error
        tab.draw()
    del app
