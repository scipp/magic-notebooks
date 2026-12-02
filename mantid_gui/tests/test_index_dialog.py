"""Index peaks window of the Detectors tab, on synthetic peaks with a known
crystal (laue_index tests make them):

    QT_QPA_PLATFORM=offscreen python -m pytest mantid_gui/tests
"""
import csv
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(HERE, "..", "..", "mantid_workflow",
                                "data_reduction", "tests"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt5")

from qt_compat import QtWidgets  # noqa: E402
import nexus_tabs  # noqa: E402
import index_dialog  # noqa: E402
import laue_index as li  # noqa: E402
from test_laue_index import MONO, make  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def tab_with_peaks(app, n_max=300):
    inst = li.Instrument(index_dialog.L1_FALLBACK, 2095.8, -260.9)
    peaks, model, _, hkl, _ = make(MONO, inst=inst, n_max=n_max)
    tab = nexus_tabs.DetectorsTab()
    omegas = np.degrees(np.array([np.arctan2(r[0, 2], r[0, 0])
                                  for r in peaks.rotation]))
    segment = {w: k for k, w in enumerate(sorted(set(np.round(omegas, 6))))}
    tab.peaks = [dict(bank="bank_a", path="/entry/instrument/bank_a",
                      segment=segment[round(w, 6)], omega=float(w), a=0.0,
                      b=0.0, flip=0.0, gamma=float(g), nu=float(n),
                      tof=float(t), net=1000.0 - k, z=50.0,
                      xyz=peaks.position[k], step=0.004)
                  for k, (w, g, n, t) in enumerate(zip(
                      omegas, peaks.gamma, peaks.nu, peaks.tof))]
    tab._fill_table()
    return tab, model, hkl


def test_observations_round_trip(app):
    tab, model, _ = tab_with_peaks(app, 40)
    obs = index_dialog.observations(tab.peaks)
    assert np.allclose(obs.position, [p["xyz"] for p in tab.peaks])
    assert np.allclose(obs.rotation[:, 1, 1], 1.0)


def test_index_window(app, tmp_path):
    tab, model, hkl = tab_with_peaks(app)
    tab.table.selectRow(0)
    for row in range(1, 120):
        tab.table.selectionModel().select(
            tab.table.model().index(row, 0),
            tab.table.selectionModel().Select |
            tab.table.selectionModel().Rows)
    rows = tab.selected_rows()
    assert len(rows) == 120
    dlg = tab.open_index(rows)
    assert dlg.label_peaks.text().startswith("<b>120 peaks</b>")
    # no cell: FFT, then the conventional cell
    dlg.get_ub()
    assert dlg.model is not None, dlg.log.toPlainText()
    best = li.possible_cells(dlg.model.ub())[0]
    assert best["system"] == "monoclinic"
    # a cell: its orientation, then RefUB with t0
    dlg.clear_ub()
    for e, v in zip(dlg.cell_edits, MONO):
        e.setText("%g" % v)
    dlg.get_ub()
    dlg.r_t0.setChecked(True)
    dlg.ref_ub()
    assert (dlg.assign["domain"] >= 0).all(), dlg.log.toPlainText()
    assert abs(float(dlg.t0.text()) - 2095.8) < 20
    # to all peaks: hkl columns in the table, and in the CSV
    dlg.apply(True)
    heads = [tab.table.horizontalHeaderItem(i).text()
             for i in range(tab.table.columnCount())]
    assert heads[9:12] == ["h", "k", "l"]
    assert all(p["index"]["hkl"] is not None for p in tab.peaks)
    found = np.array([p["index"]["hkl"] for p in tab.peaks])
    ops = [np.diag(s) for s in ([1, 1, 1], [-1, 1, -1], [1, -1, 1],
                                [-1, -1, -1])]
    assert any((found @ o == hkl).all() for o in ops)
    name = str(tmp_path / "peaks.csv")
    nexus_tabs.write_peaks(name, tab.peaks, "x.nxs")
    with open(name) as f:
        table = list(csv.DictReader(f))
    assert table[0]["h"] != "" and "lambda_A" in table[0]
    # the solution saved and read back
    ub_file = str(tmp_path / "ub.json")
    index_dialog.write_ub(ub_file, dlg.model, dlg.instrument(), "x.nxs")
    model2, inst2 = index_dialog.read_ub(ub_file)
    assert np.allclose(model2.ub(), dlg.model.ub())
    assert abs(inst2.t0 - float(dlg.t0.text())) < 1e-6
    dlg.close()


def test_twin_and_modulation_buttons(app):
    tab, model, _ = tab_with_peaks(app, 200)
    dlg = tab.open_index(list(range(len(tab.peaks))))
    for e, v in zip(dlg.cell_edits, MONO):
        e.setText("%g" % v)
    dlg.get_ub()
    before = (dlg.assign["domain"] >= 0).sum()
    dlg.add_domain()            # nothing left to index: no second domain
    assert len(dlg.model.domains) == 1 and before == len(tab.peaks)
    dlg.find_q()                # no satellites: says so, adds nothing
    assert not dlg.model.mods
    dlg.close()
