"""Powder reduction: the window the Powder… button of the Detectors tab
opens.  The work is nexus_powder.py (focusing in d per group of 2theta,
divided by the vanadium of the same voxels); files, instrument and the
vanadium's 1 - A sin^2 theta as in the Integrate window.

What it does, for the banks and segments selected in the tab (none = all):
  1. the instrument (the Index window's last Apply, or the file's defaults:
     L1, t0 from the choppers, the unwrap from the TOF gap);
  2. the vanadium's A (fitted from its bank angles, as Integrate does);
  3. every event to d with its voxel's 2theta and L2 in its segment, binned
     by group of 2theta; divided bin by bin by the vanadium (minus empty);
  4. a pattern per group against the focused TOF t = dtt1 d, plotted and
     exported for cryspy (.rcif, one TOF data block per group) and as CSV.
"""
import os
import time

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from qt_compat import QtCore, QtGui, QtWidgets

import integrate_dialog
import nexus_geometry as geo
import nexus_integration as ni
import nexus_powder as npw


class PowderDialog(integrate_dialog.FileHandles, QtWidgets.QDialog):

    def __init__(self, tab, parent=None):
        super().__init__(parent or tab)
        self.tab = tab
        self.setModal(False)
        self.setWindowTitle("Powder reduction")
        self.patterns = []
        self.header = []
        self.handles = {}
        outer = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QWidget()
        left.setMaximumWidth(420)
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.label = QtWidgets.QLabel()
        self.label.setWordWrap(True)
        ll.addWidget(self.label)

        box = QtWidgets.QGroupBox("Normalisation files")
        grid = QtWidgets.QGridLayout(box)
        self.vanadium = QtWidgets.QLineEdit(
            integrate_dialog.sibling(tab.path, "vanad"))
        self.empty = QtWidgets.QLineEdit(
            integrate_dialog.sibling(tab.path, "empty"))
        for r, (name, edit) in enumerate((("vanadium", self.vanadium),
                                          ("empty container", self.empty))):
            edit.setPlaceholderText("none")
            pick = QtWidgets.QPushButton("…")
            pick.setMaximumWidth(30)
            pick.clicked.connect(lambda _=False, e=edit: self._browse(e))
            grid.addWidget(QtWidgets.QLabel(name), r, 0)
            grid.addWidget(edit, r, 1)
            grid.addWidget(pick, r, 2)
        self.vanadium.setToolTip(
            "needed: the sample is divided by it, bin by bin, in the same "
            "voxels at the same d (efficiency, solid angle and spectrum "
            "belong to the voxel); all its bank angles are summed")
        self.empty.setToolTip("subtracted per scale from the sample and from "
                              "the vanadium")
        ll.addWidget(box)

        box = QtWidgets.QGroupBox("Focusing")
        form = QtWidgets.QFormLayout(box)
        self.width = QtWidgets.QLineEdit("%g" % npw.TTH_WIDTH)
        self.width.setToolTip("width (deg) of a group of 2θ: one pattern "
                              "each; every event is focused with its own "
                              "voxel's 2θ, so a wider group only adds "
                              "statistics, not width")
        form.addRow("2θ group width (°)", self.width)
        self.tth_range = QtWidgets.QLineEdit("auto")
        self.tth_range.setToolTip("from to (deg), or auto: all the 2θ the "
                                  "live voxels cover")
        form.addRow("2θ from to", self.tth_range)
        self.step = QtWidgets.QLineEdit("%g" % npw.D_STEP)
        self.step.setToolTip("bin width Δd/d (logarithmic bins)")
        form.addRow("bin Δd/d", self.step)
        self.band = QtWidgets.QLineEdit("0.3 20")
        self.band.setToolTip(
            "λ band (Å) of the events used; the bins with less vanadium "
            "than the fraction below are left out anyway")
        form.addRow("λ band (Å)", self.band)
        self.v_min = QtWidgets.QLineEdit("%g" % npw.V_MIN)
        self.v_min.setToolTip("a bin needs at least this fraction of the "
                              "median vanadium of its group")
        form.addRow("min vanadium", self.v_min)
        self.v_placzek = QtWidgets.QLineEdit("auto")
        self.v_placzek.setToolTip(
            "the vanadium's inelastic (Placzek) factor 1 - A sin²θ, as in "
            "the Integrate window: auto = fitted so that every voxel counts "
            "the same at every bank angle (%.2f with one bank angle); a "
            "number; 0 = none" % ni.PLACZEK_V)
        form.addRow("vanadium 1 - A sin²θ, A", self.v_placzek)
        self.scale_by = QtWidgets.QComboBox()
        self.scale_by.addItems(["monitor", "pulses"])
        form.addRow("scale by", self.scale_by)
        ll.addWidget(box)

        row = QtWidgets.QHBoxLayout()
        self.b_go = QtWidgets.QPushButton("Reduce")
        self.b_go.setStyleSheet("font-weight: bold; padding: 4px;")
        self.b_go.clicked.connect(self.reduce)
        self.b_export = QtWidgets.QPushButton("Export for cryspy…")
        self.b_export.setToolTip(
            "one TOF data block per group (.rcif: _tof_parameters_dtt1, "
            "2theta_bank, the points) and the same as CSV")
        self.b_export.setEnabled(False)
        self.b_export.clicked.connect(self.export)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.close)
        row.addWidget(self.b_go)
        row.addWidget(self.b_export)
        row.addWidget(close)
        ll.addLayout(row)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QtGui.QFontDatabase.systemFont(
            QtGui.QFontDatabase.FixedFont))
        self.log.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        ll.addWidget(self.log, 1)
        outer.addWidget(left)

        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        prow = QtWidgets.QHBoxLayout()
        self.axis = QtWidgets.QComboBox()
        self.axis.addItems(["focused TOF", "d"])
        self.axis.currentIndexChanged.connect(lambda *_: self.plot())
        self.which = QtWidgets.QListWidget()
        self.which.setSelectionMode(
            QtWidgets.QAbstractItemView.ExtendedSelection)
        self.which.setMaximumHeight(90)
        self.which.itemSelectionChanged.connect(self.plot)
        prow.addWidget(QtWidgets.QLabel("x"))
        prow.addWidget(self.axis)
        prow.addWidget(self.which, 1)
        rl.addLayout(prow)
        self.figure = Figure(figsize=(7, 5), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        rl.addWidget(self.canvas, 1)
        outer.addWidget(right, 1)
        self.resize(1200, 700)
        self.refresh_label()

    # ------------------------------------------------------------ helpers --
    def refresh_label(self):
        paths, segs = self.tab._selection()
        self.label.setText(
            "%s: bank(s) %s, %d segment(s)" % (
                os.path.basename(self.tab.path or "-"),
                ", ".join(p.split("/")[-1] for p in paths) or "none selected",
                len(segs)))

    def _browse(self, edit):
        name, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "NeXus file", os.path.dirname(self.tab.path or ""),
            "NeXus (*.nxs *.h5 *.hdf)")
        if name:
            edit.setText(name)

    def say(self, text):
        self.log.appendPlainText(text)
        self.log.verticalScrollBar().setValue(
            self.log.verticalScrollBar().maximum())
        QtWidgets.QApplication.processEvents()

    def _numbers(self, edit, n, what):
        try:
            values = [float(v) for v in edit.text().split()]
        except ValueError:
            values = []
        if len(values) != n:
            raise ValueError("%s: %d number(s)" % (what, n))
        return values

    # ------------------------------------------------------------- reduce --
    def reduce(self):
        try:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            self._reduce()
        except Exception as trouble:
            import traceback
            self.say("Reduce: %s" % trouble)
            self.say(traceback.format_exc())
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def _reduce(self):
        started = time.time()
        self.refresh_label()
        paths, segs = self.tab._selection()
        if not paths:
            raise ValueError("select a bank in the Detectors tab")
        v_handle = self._open(self.vanadium.text().strip())
        if v_handle is None:
            raise ValueError("a vanadium file is needed")
        e_handle = self._open(self.empty.text().strip())
        inst = integrate_dialog.tab_instrument(self.tab)
        how = self.scale_by.currentText()
        width = self._numbers(self.width, 1, "2θ group width")[0]
        lo = hi = None
        if self.tth_range.text().strip().lower() not in ("", "auto"):
            lo, hi = self._numbers(self.tth_range, 2, "2θ from to")
        step = self._numbers(self.step, 1, "bin Δd/d")[0]
        band = self._numbers(self.band, 2, "λ band")
        v_min = self._numbers(self.v_min, 1, "min vanadium")[0]
        self.say("instrument: L1 %.4f m, t0 %.1f %+.1f λ µs, unwrap below "
                 "%.0f µs" % (inst.l1, inst.t0, inst.t0_slope, inst.unwrap))
        self.header = ["sample %s" % self.tab.path,
                       "vanadium %s" % self.vanadium.text().strip(),
                       "empty %s" % (self.empty.text().strip() or "none"),
                       "L1 %.4f m, t0 %.1f %+.1f lambda us, unwrap %.0f us"
                       % (inst.l1, inst.t0, inst.t0_slope, inst.unwrap),
                       "segments %s" % "; ".join(
                           geo.segment_label(s) for s in segs if s)]
        self.patterns = []
        for path in paths:
            res = ni.resolve_placzek(v_handle, path, how, inst.beam,
                                     self.v_placzek.text())
            ni.say_placzek(self.say, path, res)
            live = ni.live_voxels([self.tab.handle, v_handle], path)
            edges = npw.tth_edges(self.tab.handle, path, segs, inst.beam,
                                  live, width, lo, hi)
            notes = []
            found = npw.focus(self.tab.handle, path, segs, v_handle, inst,
                              edges, step, band, how, e_handle, res["a"],
                              live, v_min, notes)
            for n in notes:
                self.say("  " + n)
            for p in found:
                p["bank"] = path.split("/")[-1]
                self.say("  %s 2θ %5.1f-%5.1f: mean %.2f°, dtt1 %.1f µs/Å, "
                         "d %.3f-%.3f Å, %d bins" % (
                             p["bank"], p["tth_range"][0], p["tth_range"][1],
                             p["tth"], p["dtt1"], p["d"].min(), p["d"].max(),
                             len(p["d"])))
            self.patterns += found
            self.header.append("%s: vanadium A %.4f (%s)" % (
                path.split("/")[-1], res["a"], res["source"]))
        self.say("done: %d patterns, %.1f s" % (len(self.patterns),
                                                time.time() - started))
        self.which.blockSignals(True)
        self.which.clear()
        for p in self.patterns:
            self.which.addItem("%s 2θ %.0f-%.0f" % (p["bank"],
                                                    *p["tth_range"]))
        for k in range(0, self.which.count(),
                       max(1, self.which.count()//4)):
            self.which.item(k).setSelected(True)
        self.which.blockSignals(False)
        self.b_export.setEnabled(bool(self.patterns))
        self.plot()

    def plot(self):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        rows = sorted(i.row() for i in self.which.selectedIndexes())
        use_d = self.axis.currentText() == "d"
        for k in rows:
            p = self.patterns[k]
            x = p["d"] if use_d else p["tof"]/1e3
            ax.plot(x, p["I"], lw=0.7, label="2θ %.0f-%.0f" % p["tth_range"])
        ax.set_xlabel("d (Å)" if use_d else "focused TOF (ms)")
        ax.set_ylabel("sample / vanadium")
        if rows:
            ax.legend(fontsize=8)
        self.canvas.draw_idle()

    def export(self):
        if not self.patterns:
            return
        stem = os.path.splitext(self.tab.path or "powder")[0] + "_powder"
        name, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "cryspy TOF data", stem + ".rcif", "cryspy (*.rcif)")
        if not name:
            return
        self.write(name)

    def write(self, name):
        npw.write_cryspy(name, self.patterns, self.header)
        csv = os.path.splitext(name)[0] + ".csv"
        npw.write_csv(csv, self.patterns)
        self.say("written %s and %s" % (name, csv))
