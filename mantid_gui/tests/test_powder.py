"""Powder reduction of the Detectors tab on a synthetic powder with a known
answer (h5py, no Mantid), on the voxels and spectrum of test_integration:

  sample   rings at d_k: counts per voxel ~ K_k Phi(lambda) x the efficiency
           of the voxel, lambda = 2 d_k sin(theta) of the voxel, TOF spread
           0.2 %
  vanadium counts per voxel ~ efficiency x Phi(lambda)

so sample / vanadium integrated over a ring is K_k / (2 <sin theta>) x a
constant: in a group where every ring lies inside the band, the ratio of
two rings is K_k / K_j.  Also the
vanadium's 1 - A sin^2 theta fit, and the window.

    QT_QPA_PLATFORM=offscreen python -m pytest mantid_gui/tests
"""
import os
import sys

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_integration as ti  # noqa: E402  (paths, geometry, spectrum)

import nexus_geometry as geo  # noqa: E402
import nexus_integration as ni  # noqa: E402
import nexus_powder as npw  # noqa: E402
import peak_integration as pin  # noqa: E402

RINGS = {1.6: 1.0, 1.4: 2.0, 1.25: 0.5}         # d (A) -> K; lambda near the
                                                # peak of Phi in 2theta 45..65
SPREAD = 0.002


def make_powder(folder, seed=11):
    rng = np.random.default_rng(seed)
    xyz = ti.voxels_of()
    l2 = np.linalg.norm(xyz, axis=1)
    eff = rng.uniform(0.5, 1.5, len(xyz))
    eff[rng.random(len(xyz)) < 0.1] = 0.0
    live = np.nonzero(eff > 0)[0]
    half = np.sin(np.radians(pin.two_theta(xyz))/2)

    def tof_of(lam, vox):
        return lam*(ti.INST.l1 + l2[vox])/ti.li.CONVERT

    ids, tofs = [], []
    for d, k in RINGS.items():
        vox = rng.choice(live, 1_500_000)
        lam = 2*d*half[vox]
        keep = (lam > ti.BAND[0]) & (lam < ti.BAND[1]) & (
            rng.random(len(vox)) < k/2*ti.phi(lam)/ti.phi(1.3)*eff[vox]/1.5)
        vox = vox[keep]
        ids.append(vox)
        tofs.append(tof_of(lam[keep], vox)*np.exp(rng.normal(0, SPREAD,
                                                             len(vox))))
    ti._write(os.path.join(folder, "powder.nxs"), np.concatenate(ids),
              np.concatenate(tofs))
    vox = rng.choice(live, 4_000_000)
    lam = rng.uniform(*ti.BAND, len(vox))
    keep = rng.random(len(vox)) < ti.phi(lam)/ti.phi(1.3)*eff[vox]/1.5
    ti._write(os.path.join(folder, "powder_vanadium.nxs"), vox[keep],
              tof_of(lam[keep], vox[keep]))


@pytest.fixture(scope="module")
def powder(tmp_path_factory):
    folder = str(tmp_path_factory.mktemp("powder"))
    make_powder(folder)
    s = h5py.File(os.path.join(folder, "powder.nxs"), "r")
    v = h5py.File(os.path.join(folder, "powder_vanadium.nxs"), "r")
    yield folder, s, v
    s.close()
    v.close()


def test_rings_in_place_and_in_proportion(powder):
    folder, s, v = powder
    path = geo.banks(s)["bank_a"]
    segs = geo.segments(s, path)
    live = ni.live_voxels([s, v], path)
    # 2theta 45..65: every ring lies inside the band in both groups, so the
    # vanadium-weighted sin(theta) is the same for all of them
    edges = npw.tth_edges(s, path, segs, ti.INST.beam, live, 10.0, 45.0,
                          65.0)
    patterns = npw.focus(s, path, segs, v, ti.INST, edges,
                         lam_band=ti.BAND, live=live)
    assert len(patterns) == 2
    for p in patterns:
        # dtt1 of the group: 2 x 252.78 x L x sin(theta)
        theta = np.radians(p["tth"])/2
        assert p["dtt1"] == pytest.approx(
            npw.TWO_NEUTRON*(ti.INST.l1 + p["l2"])*np.sin(theta))
        area = {}
        for d in RINGS:
            near = np.abs(p["d"]/d - 1) < 6*SPREAD
            w = p["I"][near]*np.diff(np.log(p["d"]))[0]*p["d"][near]
            area[d] = w.sum()
            centre = np.sum(p["tof"][near]*p["I"][near])/p["I"][near].sum()
            assert centre == pytest.approx(p["dtt1"]*d, rel=5e-4)
        assert len(area) == 3
        ds = sorted(area)
        for a, b in zip(ds[:-1], ds[1:]):
            assert area[a]/area[b] == pytest.approx(RINGS[a]/RINGS[b],
                                                    rel=0.05)


def test_placzek_fit():
    rng = np.random.default_rng(3)
    eff = rng.uniform(0.5, 1.5, 3*4096*8)
    sin2 = np.array([np.linspace(0.02, 0.3, len(eff)),
                     np.linspace(0.2, 0.7, len(eff)),
                     np.linspace(0.5, 0.98, len(eff))])
    scales = np.array([1.0, 2.0, 0.5])
    rows = rng.poisson(2000*eff*(1 - 0.06*sin2)*scales[:, None]).astype(float)
    data = ([dict(index=k) for k in range(3)], rows, scales, sin2)
    a = ni.fit_placzek(None, None, data=data)
    assert a == pytest.approx(0.06, abs=0.004)
    ratio = ni._angle_ratios(data, a)
    assert np.median(ratio, axis=1) == pytest.approx([1, 1, 1], abs=0.003)


def test_powder_window(powder, tmp_path):
    from qt_compat import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    import nexus_tabs
    folder, s, v = powder
    tab = nexus_tabs.DetectorsTab()
    tab.draw = lambda *a, **k: None
    tab.set_file(s, os.path.join(folder, "powder.nxs"))
    tab.banks.item(0).setSelected(True)
    dlg = tab.open_powder()
    assert dlg.vanadium.text().endswith("powder_vanadium.nxs")
    dlg.band.setText("%g %g" % ti.BAND)
    dlg.width.setText("10")
    dlg.tth_range.setText("45 65")
    dlg.v_placzek.setText("0")
    dlg.reduce()
    assert len(dlg.patterns) == 2, dlg.log.toPlainText()
    name = str(tmp_path / "out.rcif")
    dlg.write(name)
    text = open(name).read()
    assert text.count("_tof_parameters_dtt1") == 2
    assert os.path.exists(str(tmp_path / "out.csv"))
    cryspy = pytest.importorskip("cryspy")
    blocks = cryspy.load_file(name).items
    assert {type(i).__name__ for i in blocks[0].items} >= {"TOFParameters",
                                                            "TOFMeasL"}
    dlg.close()
    app.processEvents()
