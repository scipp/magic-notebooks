"""Integration of the Detectors tab on synthetic NeXus files with a known
answer (h5py, no Mantid):

  sample   a cubic crystal: every reflection the bank sees, with
           counts = K |F|^2 Phi(lambda) lambda^4 / sin^2(theta) x the
           efficiency of the voxel hit; a flat background; a powder ring of
           the container at 2theta = 60 deg
  vanadium counts per voxel ~ efficiency x Phi(lambda), and the same ring
  empty    the ring alone (same monitor)

    QT_QPA_PLATFORM=offscreen python -m pytest mantid_gui/tests
"""
import os
import sys

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(HERE, "..", "..", "mantid_workflow",
                                "data_reduction"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import laue_index as li  # noqa: E402
import nexus_geometry as geo  # noqa: E402
import nexus_integration as ni  # noqa: E402
import peak_integration as pin  # noqa: E402

CELL = [5.0, 5.0, 5.0, 90.0, 90.0, 90.0]
INST = li.Instrument(30.0, 0.0, 0.0)
SIGMA_A, SIGMA_L = 0.25, 0.004
BAND = (0.8, 2.4)
RING = 60.0


def phi(lam):
    """The incident spectrum: a factor 6 across the band, max 1 at 1.3 A."""
    return np.exp(-((np.asarray(lam) - 1.3)/0.35)**2)


def f2_of(hkl):
    h, k, l = np.asarray(hkl).T
    return 1.0 + ((3*h + 5*k + 7*l) % 9)        # 1 .. 9, deterministic


def voxels_of():
    g = np.radians(np.arange(20.0, 80.0, 0.25))
    n = np.radians(np.arange(-15.0, 15.0, 0.25))
    G, N, L = np.meshgrid(g, n, np.arange(4), indexing="ij")
    r = 1.0 + 0.02*L
    xyz = np.column_stack([(r*np.sin(G)).ravel(), (r*np.tan(N)).ravel(),
                           (r*np.cos(G)).ravel()])
    return xyz


def model():
    u = li.u_from_beam_up(CELL, [1, 0, 3], [0, 1, 0])
    return li.Model(CELL, [u], "cubic", "P")


def _write(path, ids, tofs):
    xyz = voxels_of()
    with h5py.File(path, "w") as f:
        e = f.create_group("entry")
        e.attrs["NX_class"] = "NXentry"
        inst = e.create_group("instrument")
        inst.attrs["NX_class"] = "NXinstrument"
        bank = inst.create_group("bank_a")
        bank.attrs["NX_class"] = "NXdetector"
        for k, axis in enumerate("xyz"):
            bank[axis + "_pixel_offset"] = xyz[:, k]
        bank["detector_number"] = np.arange(1, len(xyz) + 1)
        ev = bank.create_group("data")
        ev.attrs["NX_class"] = "NXevent_data"
        ev["event_id"] = ids + 1
        ev["event_time_offset"] = np.round(tofs*1e3).astype(np.int64)
        ev["event_time_offset"].attrs["units"] = "ns"
        ev["event_time_zero"] = np.array([0, 1000], dtype=np.int64)
        ev["event_index"] = np.array([0, len(ids)//2], dtype=np.int64)


def make_files(folder, seed=5):
    rng = np.random.default_rng(seed)
    xyz = voxels_of()
    l2 = np.linalg.norm(xyz, axis=1)
    dirs = pin.unit(xyz)
    eff = rng.uniform(0.5, 1.5, len(xyz))
    eff[rng.random(len(xyz)) < 0.1] = 0.0        # dead voxels
    live = eff > 0
    voxels = pin.Voxels(xyz, live)
    tth = np.degrees(np.arccos(dirs[:, 2]))

    def tof_of(lam, vox):
        return lam*(INST.l1 + l2[vox])/li.CONVERT

    def by_efficiency(vox):
        return vox[rng.random(len(vox)) < eff[vox]/1.5]

    # the container ring: 2theta = 60 +- 0.4, lambda ~ Phi
    def ring(n):
        near = np.nonzero(live & (np.abs(tth - RING) < 0.4))[0]
        vox = by_efficiency(rng.choice(near, n))
        lam = rng.uniform(*BAND, len(vox))
        keep = rng.random(len(vox)) < phi(lam)/phi(1.3)
        return vox[keep], tof_of(lam[keep], vox[keep])

    # reflections
    m = model()
    pred = pin.predict_reflections(m, INST, np.eye(3), BAND)
    truth = []
    ids, tofs = [], []
    for hkl, d, lam in zip(pred["hkl"], pred["d"], pred["lam"]):
        vox0, angle = voxels.nearest(d[None])
        if angle[0] > 0.3:
            continue
        theta = np.radians(np.degrees(np.arccos(d[2]))/2)
        n = int(4000*f2_of(hkl)*phi(lam)*lam**4/np.sin(theta)**2/9)
        n = min(n, 30000)
        if n < 50:
            continue
        # directions around d (sigma 0.25 deg), depth level at random
        tilt = rng.normal(0, np.radians(SIGMA_A), (n, 2))
        a = np.cross(d, [0, 1, 0])
        a /= np.linalg.norm(a)
        b = np.cross(d, a)
        dd = pin.unit(d + tilt[:, :1]*a + tilt[:, 1:]*b)
        vox = voxels.nearest(dd)[0]
        # the depth at which it is absorbed: any of the 4 levels (the
        # nearest voxel by direction is one of them, they are aligned)
        vox = vox - vox % 4 + rng.integers(0, 4, len(vox))
        vox = by_efficiency(vox)
        t = tof_of(lam, vox)*np.exp(rng.normal(0, SIGMA_L, len(vox)))
        ids.append(vox)
        tofs.append(t)
        truth.append(dict(hkl=tuple(int(v) for v in hkl), counts=len(vox),
                          f2=float(f2_of(hkl)), lam=float(lam)))
    n_bg = 200000
    bg = by_efficiency(rng.choice(np.nonzero(live)[0], n_bg))
    ids.append(bg)
    tofs.append(rng.uniform(tof_of(BAND[0], bg), tof_of(BAND[1], bg)))
    r_vox, r_t = ring(400000)
    ids.append(r_vox)
    tofs.append(r_t)
    _write(os.path.join(folder, "sample.nxs"), np.concatenate(ids),
           np.concatenate(tofs))
    # vanadium: every live voxel, lambda ~ Phi, x efficiency; + the ring
    n_v = 3000000
    vox = by_efficiency(rng.choice(np.nonzero(live)[0], n_v))
    lam = rng.uniform(*BAND, len(vox))
    keep = rng.random(len(vox)) < phi(lam)/phi(1.3)
    vox, lam = vox[keep], lam[keep]
    e_vox, e_t = ring(400000)
    _write(os.path.join(folder, "vanadium.nxs"),
           np.concatenate([vox, e_vox]),
           np.concatenate([tof_of(lam, vox), e_t]))
    e_vox, e_t = ring(400000)
    _write(os.path.join(folder, "empty.nxs"), e_vox, e_t)
    return truth


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("integration")
    truth = make_files(str(folder))
    handles = {k: h5py.File(os.path.join(str(folder), k + ".nxs"), "r")
               for k in ("sample", "vanadium", "empty")}
    yield folder, truth, handles
    for h in handles.values():
        h.close()


def predicted_rows(handles, shape):
    h = handles["sample"]
    path = geo.banks(h)["bank_a"]
    live = ni.live_voxels([h, handles["vanadium"]], path)
    seg = geo.segments(h, path)[0]
    rows = ni.predict(h, path, seg, model(), INST, BAND, live, shape)
    for r in rows:
        r["lam"] = r["index"]["lam"]
    return h, path, seg, live, rows


def test_predict_finds_every_reflection(files):
    _, truth, handles = files
    shape = pin.Shape(SIGMA_A, SIGMA_L, 0.0, 3.5, 3.5)
    *_, rows = predicted_rows(handles, shape)
    found = {r["index"]["hkl"] for r in rows}
    assert {t["hkl"] for t in truth} <= found


def test_shape_is_measured(files):
    _, truth, handles = files
    h = handles["sample"]
    path = geo.banks(h)["bank_a"]
    shape0 = pin.Shape(SIGMA_A, SIGMA_L, 0.0, 3.5, 3.5)
    *_, rows = predicted_rows(handles, shape0)
    strong = sorted([r for r in rows if r["index"]["hkl"] in
                     {t["hkl"] for t in truth}],
                    key=lambda r: -f2_of([r["index"]["hkl"]])[0])[:40]
    seg = geo.segments(h, path)[0]
    live = ni.live_voxels([h], path)
    shape, info = ni.measure_shape(h, {(path, 0): (seg, strong)},
                                   pin.Shape(), {path: live})
    # voxels of 0.25 deg widen the measured angle a little
    assert 0.8*SIGMA_A < shape.sigma_a < 1.5*SIGMA_A
    assert 0.7*SIGMA_L < shape.c0 < 1.4*SIGMA_L
    assert 2.0 <= shape.n_a <= 6.0 and 2.0 <= shape.n_t <= 6.0


def test_net_normalisation_and_empty(files):
    _, truth, handles = files
    shape = pin.Shape(SIGMA_A, SIGMA_L, 0.0, 4.0, 4.0)
    h, path, seg, live, rows = predicted_rows(handles, shape)
    by_hkl = {t["hkl"]: t for t in truth}
    rows = [r for r in rows if r["index"]["hkl"] in by_hkl]
    voxels = pin.Voxels(geo.bank_positions(h, path)[0], live)
    notes = []
    van = ni.build_vanadium(handles["vanadium"], handles["empty"], path, seg,
                            INST, voxels, (0.7, 2.6), notes=notes)
    assert any("empty subtracted" in n for n in notes)
    out = ni.integrate(h, path, seg, rows, shape, INST, live,
                       empty=handles["empty"], vanadium=van)
    counts = np.array([by_hkl[r["index"]["hkl"]]["counts"] for r in rows])
    f2 = np.array([by_hkl[r["index"]["hkl"]]["f2"] for r in rows])
    net = np.array([o["I"] for o in out])
    sig = np.array([o["sigma"] for o in out])
    i_norm = np.array([o["i_norm"] for o in out])
    over = np.array([o["overlap"] for o in out])
    cover = np.array([o["coverage"] for o in out])
    ok = ~over & (cover > 0.9)
    assert ok.sum() >= 10
    # all the events of a reflection, within the errors (4 sigma inside
    # loses 0.03 % of a Gaussian)
    pull = (net[ok] - counts[ok])/sig[ok]
    assert abs(np.median(pull)) < 1.0 and np.std(pull) < 2.0
    # normalised: proportional to |F|^2, whatever the wavelength and angle
    ratio = i_norm[ok]/f2[ok]
    s_ratio = np.array([o["s_norm"] for o in out])[ok]/f2[ok]
    mean = np.average(ratio, weights=1/s_ratio**2)
    pulls = (ratio - mean)/s_ratio
    # within the errors (those of the vanadium, per lambda bin and depth
    # layer, dominate the strong reflections)
    assert np.std(pulls) < 2.0
    assert np.std(ratio)/np.mean(ratio) < 0.15
    # without the vanadium the spectrum is still in it
    raw = np.array([o["I"]*pin.lorentz(o["lam"], o["two_theta"])
                    for o in out])[ok]/f2[ok]
    assert np.std(raw)/np.mean(raw) > 2*np.std(ratio)/np.mean(ratio)


def test_empty_removes_the_ring(files):
    """A collar in angle sees the thin ring only partly, so on the ring a
    region keeps an excess; the empty (the same ring) takes it away."""
    _, truth, handles = files
    h = handles["sample"]
    path = geo.banks(h)["bank_a"]
    seg = geo.segments(h, path)[0]
    live = ni.live_voxels([h], path)
    shape = pin.Shape(SIGMA_A, SIGMA_L, 0.0, 4.0, 4.0, mode="collar")
    voxels = pin.Voxels(geo.bank_positions(h, path)[0], live)
    t = np.radians(RING)
    places = []
    for phi_ in np.radians(np.arange(-12.0, 12.1, 3.0)):
        d = np.array([np.sin(t)*np.cos(phi_), np.sin(t)*np.sin(phi_),
                      np.cos(t)])
        l2 = np.linalg.norm(voxels.xyz[voxels.nearest(d[None])[0][0]])
        for lam in (1.0, 1.5, 2.0):
            places.append(dict(
                gamma=float(np.degrees(np.arctan2(d[0], d[2]))),
                nu=float(np.degrees(np.arcsin(d[1]))), lam=lam,
                tof=float(lam*(INST.l1 + l2)/li.CONVERT)))
    with_ring = ni.integrate(h, path, seg, places, shape, INST, live)
    without = ni.integrate(h, path, seg, places, shape, INST, live,
                           empty=handles["empty"])
    a = np.array([o["I"] for o in with_ring])
    b = np.array([o["I"] for o in without])
    s = np.array([o["sigma"] for o in without])
    assert np.median(a/s) > 3.0            # the ring is seen
    assert abs(np.median(b/s)) < 1.0       # and removed


def test_fake_empty_is_refused(files):
    _, _, handles = files
    path = geo.banks(handles["sample"])["bank_a"]
    assert ni.empty_ratio(handles["vanadium"], handles["empty"], path) < 0.7
    assert ni.empty_ratio(handles["vanadium"], handles["vanadium"],
                          path) > 0.99


def test_integrate_window(files):
    pytest.importorskip("PyQt5")
    folder, truth, handles = files
    from qt_compat import QtWidgets
    import nexus_tabs
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    h = handles["sample"]
    tab = nexus_tabs.DetectorsTab()
    tab.set_file(h, str(folder / "sample.nxs"))
    tab.indexing = dict(model=model().as_dict(), instrument=INST.as_dict())
    dlg = tab.open_integrate([], predict=True)
    assert dlg.vanadium.text().endswith("vanadium.nxs")
    assert dlg.empty.text().endswith("empty.nxs")
    dlg.auto.setChecked(False)
    dlg.lam_band.setText("%g %g" % BAND)
    for edit, v in ((dlg.sigma_a, SIGMA_A), (dlg.c0, SIGMA_L),
                    (dlg.n_a, 4), (dlg.n_t, 4)):
        edit.setText("%g" % v)
    dlg.integrate()
    log = dlg.log.toPlainText()
    assert "predicted:" in log and "done:" in log, log
    heads = [tab.table.horizontalHeaderItem(i).text()
             for i in range(tab.table.columnCount())]
    assert "I norm" in heads and "found" in heads
    rows = tab.hkl_rows(3.0)
    assert len(rows) >= 10
    name = str(folder / "out.hkl")
    nexus_tabs.write_hkl(name, rows)
    lines = open(name).read().splitlines()
    assert lines[-1].split()[:3] == ["0", "0", "0"]
    assert os.path.exists(str(folder / "out.int"))
    dlg.close()
    del app


def test_vanadium_error_per_monitor():
    """The relative error of the vanadium is that of its counts, also when
    the counts were divided by a monitor (build_vanadium): before 20 Dec 2026
    counts per monitor (<< 1) gave sqrt(2) for every peak."""
    rng = np.random.default_rng(1)
    counts = rng.poisson(400.0, 1000).astype(float)
    layer = np.repeat(np.arange(4), 250)
    edges = np.linspace(0.5, 2.5, 21)
    hist = np.full((4, 20), 5000.0)
    raw = pin.Vanadium(counts, hist, layer, edges)
    scale = 1.44e9
    scaled = pin.Vanadium(counts/scale, hist/scale, layer, edges,
                          total_var=counts/scale**2,
                          layer_var=hist/scale**2)
    peak = np.repeat(np.arange(10), 5)
    vox = rng.choice(1000, 50, replace=False)
    lam = np.linspace(0.8, 2.0, 10)
    v_raw, rel_raw = raw.expected(peak, vox, lam)
    v_sc, rel_sc = scaled.expected(peak, vox, lam)
    assert np.allclose(v_sc*scale, v_raw)
    assert np.allclose(rel_sc, rel_raw)
    assert (rel_raw < 0.03).all()       # 5 voxels x 400 counts


def test_tof_gap_gives_the_unwrap(tmp_path):
    """Slow neutrons folded to the start of the frame (the McStas converter's
    --tof-window 22,92: 0..20.6 ms, then nothing to 22 ms): the unwrap
    point is found in the empty gap; without a gap it stays 0."""
    rng = np.random.default_rng(3)
    n = 200_000
    ids = rng.integers(0, len(voxels_of()), n)
    t = rng.uniform(22_000, 71_000, n)
    slow = rng.random(n) < 0.05
    t[slow] = rng.uniform(100, 20_600, slow.sum())
    _write(str(tmp_path / "gap.nxs"), ids, t)
    with h5py.File(str(tmp_path / "gap.nxs"), "r") as h:
        unwrap, note = geo.tof_gap(h)
    assert 20_600 <= unwrap <= 22_000, note
    _write(str(tmp_path / "flat.nxs"), ids, rng.uniform(5_000, 71_000, n))
    with h5py.File(str(tmp_path / "flat.nxs"), "r") as h:
        assert geo.tof_gap(h)[0] == 0.0
