"""Index peaks: the window the peak table of the Detectors tab opens
(right click -> Index selected peaks).  The work is laue_index.py (numpy and
scipy, next to detector_peaks.py); this file only reads the fields, calls it
and shows what came out.

GetUB   no cell: FFT search with the strongest peaks (FFT: strongest), the
        reduced cell (Possible cells… then gives the conventional one); a cell: the orientation that indexes the most
        peaks; a cell and hkl along the beam / up (or a UB): that orientation.
RefUB   least squares in (direction, TOF) of the indexed peaks: orientation
        always; cell, t0, L1, sample offset, modulation vectors on request.
Apply   hkl (m, domain) and the residuals go to the table: to the peaks the
        window was opened with, or to all found peaks.
"""
import json
import os
import time

import numpy as np

from qt_compat import QtCore, QtGui, QtWidgets

import nexus_geometry as geo

import laue_index as li         # on sys.path through nexus_tabs
import chopper_t0

L1_FALLBACK = 159.397           # m, magic_workflow.py's L1 of MAGiC


def observations(peaks):
    """laue_index.Peaks of the tab's peak dicts: (gamma, nu) from the
    nominal sample position, raw TOF, L2 = |mean voxel position|, the
    goniometer of the segment (omega about +y), net as weight."""
    gamma = np.array([p["gamma"] for p in peaks], dtype=float)
    nu = np.array([p["nu"] for p in peaks], dtype=float)
    tof = np.array([p["tof"] for p in peaks], dtype=float)
    l2 = np.array([np.linalg.norm(p["xyz"]) for p in peaks], dtype=float)
    omega = np.array([0.0 if p.get("omega") is None or
                      not np.isfinite(p["omega"]) else p["omega"]
                      for p in peaks], dtype=float)
    return li.Peaks(gamma, nu, tof, l2, li.goniometer(omega))


def instrument_defaults(handle, path):
    """L1 (m) from the chains of the file, t0 and its slope from the
    pulse-shaping choppers (as magic_workflow.py); and where they came
    from."""
    notes = []
    l1 = None
    if handle is not None:
        try:
            comps = geo.components(handle)
            sample = next((c["path"] for c in comps if c["cls"] == "NXsample"),
                          None)
            if sample is not None:
                l1 = geo.source_distance(handle, sample, comps)
        except Exception:
            l1 = None
    beam = np.array([0.0, 0.0, 1.0])
    if handle is not None:
        try:
            where = {c["cls"]: c["pos"] for c in geo.components(handle)}
            source = where.get("NXmoderator", where.get("NXsource"))
            sample = where.get("NXsample", np.zeros(3))
            if source is not None:
                beam = (sample - source)/np.linalg.norm(sample - source)
        except Exception:
            pass
    if l1:
        notes.append("L1 %.4f m from the file" % l1)
    else:
        l1 = L1_FALLBACK
        notes.append("L1 %.3f m (MAGiC; not in the file)" % l1)
    t0, slope = chopper_t0.T0_FALLBACK
    found = chopper_t0.chopper_t0(path) if path else (None, "no file")
    if isinstance(found, dict):
        t0, slope = found["a"], found["b"]
        notes.append("t0 = %.1f %+.1f λ µs from the choppers" % (t0, slope))
    else:
        notes.append("t0 = %.1f %+.1f λ µs: diamond calibration (%s)"
                     % (t0, slope, found[1]))
    unwrap = 0.0
    if handle is not None:
        try:
            unwrap, text = geo.tof_gap(handle)
            notes.append(text)
        except Exception:
            unwrap = 0.0
    return dict(l1=l1, t0=t0, t0_slope=slope, beam=beam, unwrap=unwrap,
                note="; ".join(notes))


def _number(edit):
    text = edit.text().strip()
    if not text:
        return None
    return float(text)


def _vector(edit):
    text = edit.text().replace(",", " ").split()
    if not text:
        return None
    if len(text) != 3:
        raise ValueError("three numbers expected: %r" % edit.text())
    return np.array([float(t) for t in text])


class PossibleCells(QtWidgets.QDialog):
    """The conventional cells of the lattice; the one chosen is returned."""

    def __init__(self, cells, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Possible cells")
        self.cells = cells
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(QtWidgets.QLabel(
            "The lattice of the UB read as every Bravais lattice it fits "
            "(Le Page; as Mantid's ShowPossibleCells).<br>Choose one: the "
            "UB is transformed (h' = T h), the cell and system are set."))
        self.table = QtWidgets.QTableWidget(len(cells), 7)
        self.table.setHorizontalHeaderLabels(
            ["system", "centring", "a, b, c (Å)", "α, β, γ (°)",
             "err len %", "err angle °", "T"])
        for row, c in enumerate(cells):
            values = [c["system"], c["centring"],
                      "%.4f %.4f %.4f" % tuple(c["cell"][:3]),
                      "%.3f %.3f %.3f" % tuple(c["cell"][3:]),
                      "%.2f" % (100*c["error_len"]), "%.2f" % c["error_ang"],
                      " / ".join(" ".join("%d" % v for v in r)
                                 for r in c["t"])]
            for col, v in enumerate(values):
                self.table.setItem(row, col, QtWidgets.QTableWidgetItem(v))
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(
            QtWidgets.QAbstractItemView.SingleSelection)
        self.table.resizeColumnsToContents()
        if cells:
            self.table.selectRow(0)
        self.table.doubleClicked.connect(self.accept)
        lay.addWidget(self.table)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self.resize(820, 320)

    def chosen(self):
        rows = self.table.selectionModel().selectedRows()
        return self.cells[rows[0].row()] if rows else None


class IndexDialog(QtWidgets.QDialog):
    """Index the peaks the Detectors tab hands over (rows of tab.peaks)."""

    def __init__(self, tab, rows, parent=None):
        super().__init__(parent or tab)
        self.tab = tab
        self.setWindowTitle("Index peaks")
        self.setModal(False)
        self.model = None           # laue_index.Model
        self.assign = None          # index() of the dialog's peaks
        self.report = None
        defaults = instrument_defaults(tab.handle, tab.path)
        self.defaults = defaults

        outer = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QWidget()
        left.setMaximumWidth(470)
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.label_peaks = QtWidgets.QLabel()
        self.label_peaks.setWordWrap(True)
        take = QtWidgets.QPushButton("Take the table's selection")
        take.setToolTip("index the peaks now selected in the table "
                        "(none selected: all)")
        take.clicked.connect(self.take_selection)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.label_peaks, 1)
        row.addWidget(take)
        ll.addLayout(row)

        # ---- cell
        box = QtWidgets.QGroupBox("Unit cell (optional)")
        grid = QtWidgets.QGridLayout(box)
        self.cell_edits = []
        for i, name in enumerate(("a", "b", "c", "α", "β", "γ")):
            e = QtWidgets.QLineEdit()
            e.setPlaceholderText("Å" if i < 3 else "°")
            e.setToolTip("blank: what the crystal system implies (b = a "
                         "for cubic, ...; angles 90, γ 120 hexagonal); a "
                         "blank: no cell, GetUB searches one")
            grid.addWidget(QtWidgets.QLabel(name), i // 3*2, i % 3)
            grid.addWidget(e, i // 3*2 + 1, i % 3)
            self.cell_edits.append(e)
        self.system = QtWidgets.QComboBox()
        self.system.addItems(["auto"] + list(li.SYSTEMS))
        self.system.setToolTip("constraints of RefUB on the cell")
        self.centring = QtWidgets.QComboBox()
        self.centring.addItems(list(li.CENTRINGS))
        self.centring.setToolTip("GetUB with a cell matches only the "
                                 "reflections this centring allows")
        grid.addWidget(QtWidgets.QLabel("system"), 4, 0)
        grid.addWidget(self.system, 4, 1, 1, 2)
        grid.addWidget(QtWidgets.QLabel("centring"), 5, 0)
        grid.addWidget(self.centring, 5, 1, 1, 2)
        ll.addWidget(box)

        # ---- orientation
        box = QtWidgets.QGroupBox("Orientation (optional)")
        form = QtWidgets.QGridLayout(box)
        self.hkl_beam = QtWidgets.QLineEdit()
        self.hkl_beam.setPlaceholderText("e.g. 0 0 1")
        self.hkl_up = QtWidgets.QLineEdit()
        self.hkl_up.setPlaceholderText("e.g. 0 1 0")
        tip = ("with a cell: the reflection along the beam (+z) and the one "
               "up (+y) at ω = 0")
        self.hkl_beam.setToolTip(tip)
        self.hkl_up.setToolTip(tip)
        form.addWidget(QtWidgets.QLabel("hkl ∥ beam"), 0, 0)
        form.addWidget(self.hkl_beam, 0, 1)
        form.addWidget(QtWidgets.QLabel("hkl up"), 0, 2)
        form.addWidget(self.hkl_up, 0, 3)
        form.addWidget(QtWidgets.QLabel("UB (1/Å, Q = kf − ki = 2π R UB hkl)"),
                       1, 0, 1, 4)
        self.ub_table = QtWidgets.QTableWidget(3, 3)
        self.ub_table.horizontalHeader().setVisible(False)
        self.ub_table.verticalHeader().setVisible(False)
        self.ub_table.setMaximumHeight(92)
        self.ub_table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.Stretch)
        self.ub_table.setToolTip("filled by GetUB / RefUB; typed or loaded, "
                                 "it is used as it is")
        form.addWidget(self.ub_table, 2, 0, 1, 4)
        load = QtWidgets.QPushButton("Load…")
        save = QtWidgets.QPushButton("Save…")
        clear = QtWidgets.QPushButton("Clear")
        load.clicked.connect(self.load)
        save.clicked.connect(self.save)
        clear.clicked.connect(self.clear_ub)
        form.addWidget(load, 3, 1)
        form.addWidget(save, 3, 2)
        form.addWidget(clear, 3, 3)
        ll.addWidget(box)

        # ---- instrument
        box = QtWidgets.QGroupBox("Instrument (refine: tick)")
        form = QtWidgets.QGridLayout(box)
        self.l1 = QtWidgets.QLineEdit("%.4f" % defaults["l1"])
        self.t0 = QtWidgets.QLineEdit("%.1f" % defaults["t0"])
        self.t0_slope = QtWidgets.QLineEdit("%.1f" % defaults["t0_slope"])
        self.sample = QtWidgets.QLineEdit("0 0 0")
        self.unwrap = QtWidgets.QLineEdit("%g" % defaults.get("unwrap", 0))
        self.lam_range = QtWidgets.QLineEdit("0.3 20")
        self.lam_range.setToolTip(
            "peaks whose λ (with this t0, L1) is outside are not used and "
            "not indexed.\nA raw TOF below t0 gives λ < 0: the previous "
            "pulse's slow neutrons (see unwrap)")
        self.beam_source = QtWidgets.QCheckBox(
            "beam from the source position (as Mantid)")
        tilt = np.degrees(np.arccos(np.clip(defaults["beam"][2], -1, 1)))
        self.beam_source.setToolTip(
            "unticked: the beam along +z at the sample.  Ticked: along "
            "source → sample, as Mantid takes it\n(%.3f° off z in this "
            "file).  On the McStas MAGiC files +z fits better." % tilt)
        self.r_l1 = QtWidgets.QCheckBox("refine")
        self.r_t0 = QtWidgets.QCheckBox("refine")
        self.r_sample = QtWidgets.QCheckBox("refine")
        self.r_l1.setToolTip("not together with the cell: in TOF the cell "
                             "scale and L1 are one parameter")
        self.t0_slope.setToolTip("t0 = t0 + slope·λ; the slope acts as an "
                                 "effective L1 (L1 + slope·h/m), so it is "
                                 "refined through L1")
        self.unwrap.setToolTip("raw TOF below this (µs) belongs to the "
                               "previous pulse: + one frame (71.43 ms); "
                               "0 = none.  Filled from the empty TOF gap of "
                               "the events, if there is one")
        for r, (name, edit, flag) in enumerate((
                ("L1 (m)", self.l1, self.r_l1),
                ("t0 (µs)", self.t0, self.r_t0),
                ("t0 slope (µs/Å)", self.t0_slope, None),
                ("sample offset (mm)", self.sample, self.r_sample),
                ("unwrap below (µs)", self.unwrap, None),
                ("use λ from … to (Å)", self.lam_range, None))):
            form.addWidget(QtWidgets.QLabel(name), r, 0)
            form.addWidget(edit, r, 1)
            if flag is not None:
                form.addWidget(flag, r, 2)
        form.addWidget(self.beam_source, 6, 0, 1, 3)
        note = QtWidgets.QLabel("<small>%s</small>" % defaults["note"])
        note.setWordWrap(True)
        form.addWidget(note, 7, 0, 1, 3)
        ll.addWidget(box)

        # ---- twins, modulation
        box = QtWidgets.QGroupBox("Twins and modulation")
        form = QtWidgets.QGridLayout(box)
        self.label_domains = QtWidgets.QLabel("1 domain")
        add = QtWidgets.QPushButton("Add domain")
        add.setToolTip("a second orientation of the same cell, found among "
                       "the peaks not indexed yet (a twin)")
        add.clicked.connect(self.add_domain)
        drop = QtWidgets.QPushButton("Remove last")
        drop.clicked.connect(self.remove_domain)
        form.addWidget(self.label_domains, 0, 0)
        form.addWidget(add, 0, 1)
        form.addWidget(drop, 0, 2)
        self.mod_edits = []
        for j in range(3):
            e = QtWidgets.QLineEdit()
            e.setPlaceholderText("q%d (rlu), e.g. 0 0 0.5" % (j + 1))
            form.addWidget(e, 1 + j, 0, 1, 2)
            self.mod_edits.append(e)
        find_q = QtWidgets.QPushButton("Find q")
        find_q.setToolTip("a modulation vector from the peaks off the "
                          "lattice: their offsets from the nearest node "
                          "pile up at ±q")
        find_q.clicked.connect(self.find_q)
        form.addWidget(find_q, 1, 2)
        self.r_mods = QtWidgets.QCheckBox("refine q")
        form.addWidget(self.r_mods, 2, 2)
        self.max_order = QtWidgets.QSpinBox()
        self.max_order.setRange(0, 6)
        self.max_order.setValue(1)
        self.cross = QtWidgets.QCheckBox("cross terms")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("max order"))
        row.addWidget(self.max_order)
        row.addWidget(self.cross)
        form.addLayout(row, 4, 0, 1, 3)
        ll.addWidget(box)

        # ---- tolerances
        box = QtWidgets.QGroupBox("Search and refinement")
        form = QtWidgets.QGridLayout(box)
        self.tol = QtWidgets.QLineEdit("%g" % li.TOL)
        self.tol_sat = QtWidgets.QLineEdit("%g" % li.TOL_SATELLITE)
        self.tol_r = QtWidgets.QLineEdit("%g" % li.TOL_RADIAL)
        self.tol.setToolTip("across Q: every index within this of the node "
                            "(after scaling |Q| to the node)")
        self.tol_r.setToolTip(
            "along Q: |Q| (i.e. λ) may differ from the node's by this, "
            "relative.\nIn TOF Laue λ is measured worse than the direction "
            "(pulse length, t0),\nso the node is the nearest BY DIRECTION. "
            "0 = Mantid's IndexPeaks test")
        self.d_min = QtWidgets.QLineEdit("2.5")
        self.d_max = QtWidgets.QLineEdit("30")
        self.fft_peaks = QtWidgets.QLineEdit("%d" % li.FFT_STRONGEST)
        self.sigma_angle = QtWidgets.QLineEdit("%g" % li.SIGMA_ANGLE)
        self.sigma_tof = QtWidgets.QLineEdit("%g" % li.SIGMA_TOF)
        self.r_cell = QtWidgets.QCheckBox("refine the cell")
        self.r_cell.setChecked(True)
        items = (("hkl tolerance", self.tol), ("|Q| tolerance", self.tol_r),
                 ("satellites", self.tol_sat),
                 ("cell edge from (Å)", self.d_min), ("to", self.d_max),
                 ("σ angle (°)", self.sigma_angle),
                 ("σ TOF (dt/t)", self.sigma_tof),
                 ("FFT: strongest", self.fft_peaks))
        for k, (name, edit) in enumerate(items):
            form.addWidget(QtWidgets.QLabel(name), k // 2, (k % 2)*2)
            form.addWidget(edit, k // 2, (k % 2)*2 + 1)
        self.d_min.setToolTip("GetUB without a cell: the range of the "
                              "real-space cell edges searched")
        self.d_max.setToolTip(self.d_min.toolTip())
        self.fft_peaks.setToolTip(
            "GetUB without a cell: the lattice is searched with this many "
            "strongest peaks (net), then all peaks are indexed.\nWeak "
            "found peaks that belong to no reflection (background, "
            "scattering in the detector) spoil the search.  0 = all peaks")
        form.addWidget(self.r_cell, 4, 0, 1, 2)
        ll.addWidget(box)
        ll.addStretch(1)

        # ---- right: buttons and the log
        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        self.b_get = QtWidgets.QPushButton("GetUB")
        self.b_get.setToolTip(
            "find the UB: no cell given -> FFT search of the lattice; a "
            "cell -> its orientation; a cell and hkl beam/up (or a UB) -> "
            "that orientation")
        self.b_ref = QtWidgets.QPushButton("RefUB")
        self.b_ref.setToolTip("refine the UB and what is ticked, in the "
                              "measured directions and TOF")
        self.b_cells = QtWidgets.QPushButton("Possible cells…")
        self.b_get.clicked.connect(self.get_ub)
        self.b_ref.clicked.connect(self.ref_ub)
        self.b_cells.clicked.connect(self.possible_cells)
        for b in (self.b_get, self.b_ref):
            b.setStyleSheet("font-weight: bold; padding: 4px 14px;")
        row.addWidget(self.b_get)
        row.addWidget(self.b_ref)
        row.addWidget(self.b_cells)
        row.addStretch(1)
        rl.addLayout(row)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        self.log.setFont(font)
        self.log.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        rl.addWidget(self.log, 1)
        row = QtWidgets.QHBoxLayout()
        self.b_apply_sel = QtWidgets.QPushButton("Apply to these peaks")
        self.b_apply_all = QtWidgets.QPushButton("Apply to all peaks")
        self.b_apply_sel.setToolTip("hkl columns in the table for the peaks "
                                    "this window indexes")
        self.b_apply_all.setToolTip("hkl columns in the table for every "
                                    "found peak")
        self.b_apply_sel.clicked.connect(lambda: self.apply(False))
        self.b_apply_all.clicked.connect(lambda: self.apply(True))
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.close)
        row.addWidget(self.b_apply_sel)
        row.addWidget(self.b_apply_all)
        row.addStretch(1)
        row.addWidget(close)
        rl.addLayout(row)
        outer.addWidget(left)
        outer.addWidget(right, 1)
        self.resize(1150, 860)
        self.set_rows(rows)
        self._enable()

    # ------------------------------------------------------------ input --
    def set_rows(self, rows):
        """The peaks (indices into tab.peaks) this window works on."""
        self.rows = list(rows) if rows else list(range(len(self.tab.peaks)))
        peaks = [self.tab.peaks[r] for r in self.rows]
        self.obs = observations(peaks)
        self.net = np.array([p["net"] for p in peaks], dtype=float)
        segs = sorted({p["segment"] for p in peaks
                       if p["segment"] is not None})
        self.label_peaks.setText(
            "<b>%d peaks</b> of %d%s" % (
                len(self.rows), len(self.tab.peaks),
                ", %d segment%s" % (len(segs), "" if len(segs) == 1 else "s")
                if segs else ""))
        self.label_peaks.setToolTip("segments %s" % ", ".join(
            str(s) for s in segs))
        self.assign = None

    def take_selection(self):
        self.set_rows(self.tab.selected_rows())
        self.say("%d peaks taken from the table" % len(self.rows))
        if self.model is not None:
            self._index_and_report("with the current UB")

    def _cell(self):
        values = [_number(e) for e in self.cell_edits]
        system = self.system.currentText()
        if values[0] is None:
            return None, system
        if system == "auto":
            # what was left blank says the system: a alone is cubic, a and
            # c tetragonal (hexagonal with gamma 120)
            if values[1] is None and values[2] is None:
                system = "cubic"
            elif values[1] is None:
                system = "hexagonal" if values[5] is not None and \
                    abs(values[5] - 120) < 1 else "tetragonal"
        cell = li.complete_cell(values, None if system == "auto" else system)
        if cell is None:
            raise ValueError("the cell needs a, b and c (or a and a system "
                             "that implies the rest)")
        if system == "auto":
            system = li.guess_system(cell)
        return cell, system

    def _ub(self):
        values = []
        for i in range(3):
            for j in range(3):
                item = self.ub_table.item(i, j)
                text = item.text().strip() if item is not None else ""
                if not text:
                    return None
                values.append(float(text))
        return np.array(values).reshape(3, 3)

    def instrument(self):
        sample = _vector(self.sample)
        band = [float(v) for v in self.lam_range.text().replace(
            ",", " ").split()] or [0.0, np.inf]
        if len(band) != 2:
            raise ValueError("λ range: two numbers")
        return li.Instrument(
            float(self.l1.text()), float(self.t0.text()),
            float(self.t0_slope.text()),
            (sample if sample is not None else np.zeros(3))*1e-3,
            float(self.unwrap.text() or 0),
            self.defaults["beam"] if self.beam_source.isChecked()
            else (0.0, 0.0, 1.0), band)

    def _mods(self):
        return [v for v in (_vector(e) for e in self.mod_edits)
                if v is not None]

    def _tols(self):
        """Keywords of laue_index.index / refine_and_index."""
        return dict(tol=float(self.tol.text()),
                    tol_sat=float(self.tol_sat.text()),
                    tol_r=float(self.tol_r.text()))

    def _sigma(self):
        return float(self.sigma_angle.text()), float(self.sigma_tof.text())

    def _order(self):
        """Peaks strongest first."""
        return np.argsort(-self.net, kind="stable")

    # ----------------------------------------------------------- output --
    def say(self, text):
        self.log.appendPlainText(text)
        self.log.verticalScrollBar().setValue(
            self.log.verticalScrollBar().maximum())

    def _show_model(self):
        m = self.model
        if m is None:
            return
        for e, v in zip(self.cell_edits, m.cell):
            e.setText("%.5f" % v if e in self.cell_edits[:3] else "%.4f" % v)
        k = self.system.findText(m.system)
        if k >= 0:
            self.system.setCurrentIndex(k)
        k = self.centring.findText(m.centring)
        if k >= 0:
            self.centring.setCurrentIndex(k)
        ub = m.ub(0)
        for i in range(3):
            for j in range(3):
                self.ub_table.setItem(i, j, QtWidgets.QTableWidgetItem(
                    "%.7f" % ub[i, j]))
        for e, q in zip(self.mod_edits, list(m.mods) + [None]*3):
            if q is not None:
                e.setText("%.5f %.5f %.5f" % tuple(q))
        n = len(m.domains)
        self.label_domains.setText("%d domain%s" % (n, "" if n == 1 else "s"))
        self._enable()

    def _show_instrument(self, inst):
        self.l1.setText("%.5f" % inst.l1)
        self.t0.setText("%.2f" % inst.t0)
        self.sample.setText("%.3f %.3f %.3f" % tuple(inst.sample*1e3))

    def _enable(self):
        has = self.model is not None
        for b in (self.b_ref, self.b_cells, self.b_apply_sel,
                  self.b_apply_all):
            b.setEnabled(has)

    def _summary(self, assign, usable=None):
        n = len(assign["domain"])
        ok = assign["domain"] >= 0
        text = "indexed %d of %d (%.0f %%)" % (ok.sum(), n,
                                                100.0*ok.sum()/max(n, 1))
        if usable is not None and usable < n:
            text += ", %d outside the λ range" % (n - usable)
        if self.model is not None and len(self.model.domains) > 1:
            per = np.bincount(assign["domain"][ok],
                              minlength=len(self.model.domains))
            text += "; per domain %s, in more than one %d" % (
                " / ".join(str(x) for x in per), assign["overlap"].sum())
        if assign["m"].size:
            text += "; satellites %d" % (assign["m"][ok] != 0).any(
                axis=1).sum()
        return text

    def _cell_text(self, cell, esd=None):
        if esd is None or not np.any(esd):
            return ("a %.5f  b %.5f  c %.5f Å   α %.4f  β %.4f  γ %.4f°   "
                    "V %.2f Å³" % (*cell, li.volume_of(cell)))
        parts = []
        for name, v, e, digits in zip("abc" + "αβγ", cell, esd,
                                      [5]*3 + [4]*3):
            parts.append("%s %.*f" % (name, digits, v) +
                         (" ± %.*f" % (digits, e) if e else ""))
        return "  ".join(parts) + "   V %.2f Å³" % li.volume_of(cell)

    def _index_and_report(self, what):
        inst = self.instrument()
        q, lam = li.observed_q(self.obs, inst)
        self.assign = li.index(q, self.model, **self._tols())
        r_ang, r_tof = self._rms(self.obs, self.assign, inst)
        usable = int(np.isfinite(q).all(axis=1).sum())
        self.say("%s: %s;  rms Δangle %.3f°, ΔTOF/TOF %.4f" % (
            what, self._summary(self.assign, usable), r_ang, r_tof))

    def _rms(self, obs, assign, inst):
        ok = assign["domain"] >= 0
        if not ok.any():
            return np.nan, np.nan
        part = {k: v[ok] for k, v in assign.items()}
        _, angle, dtt = li.residuals(obs.subset(np.nonzero(ok)[0]),
                                     self.model, inst, part, self._sigma())
        return float(np.sqrt(np.nanmean(angle**2))), \
            float(np.sqrt(np.nanmean(dtt**2)))

    def _busy(self, on):
        if on:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        else:
            QtWidgets.QApplication.restoreOverrideCursor()

    # ---------------------------------------------------------- actions --
    def get_ub(self):
        self._busy(True)
        try:
            self._get_ub()
        except Exception as trouble:
            self.say("GetUB: %s" % trouble)
        finally:
            self._busy(False)

    def _get_ub(self):
        started = time.time()
        inst = self.instrument()
        q, lam = li.observed_q(self.obs, inst)
        tols = self._tols()
        cell, system = self._cell()
        centring = self.centring.currentText()
        mods = self._mods()
        common = dict(centring=centring, mods=mods,
                      max_order=self.max_order.value(),
                      cross=self.cross.isChecked())
        beam, up = _vector(self.hkl_beam), _vector(self.hkl_up)
        ub = self._ub()
        self.say("")
        if cell is not None and beam is not None and up is not None:
            u = li.u_from_beam_up(cell, beam, up)
            self.model = li.Model(cell, [u], system, **common)
            how = "the cell, hkl %s along the beam and %s up" % (
                " ".join("%g" % v for v in beam), " ".join("%g" % v
                                                         for v in up))
            self._orientation_only(inst)
        elif ub is not None and self.model is None:
            self.model = li.Model.from_ub(ub, **common)
            if cell is not None:
                self.model.system = system
            how = "the UB typed in"
        elif cell is not None:
            u, n, info = li.find_u(q, cell, centring, tols["tol"],
                                   order=self._order(), tol_r=tols["tol_r"],
                                   len_tol=max(0.02, tols["tol_r"]))
            self.model = li.Model(cell, [u], system, **common)
            how = ("the cell (%d pair matches tried, %d reflections)"
                   % (info["trials"], info["reflections"]))
            self._orientation_only(inst)
        else:
            ub, info = li.find_ub_fft(
                q, float(self.d_min.text()), float(self.d_max.text()),
                tols["tol"], strength=self.net,
                n_strongest=int(float(self.fft_peaks.text() or 0)))
            self.model = li.Model.from_ub(ub, **common)
            how = ("FFT, no cell (%d directions, the %d strongest of %d "
                   "peaks); the reduced cell"
                   % (info["directions"], info["peaks"], len(q)))
        self.say("GetUB from %s, %.2f s" % (how, time.time() - started))
        self.say("  cell  " + self._cell_text(self.model.cell))
        self._index_and_report("  ")
        if cell is None:
            cells = li.possible_cells(self.model.ub())
            self.say("  possible cells (Possible cells… to choose one):")
            for c in cells[:6]:
                self.say("    %-12s %s  %.4f %.4f %.4f  %.3f %.3f %.3f"
                         "  err %.2f%% %.2f°" % (
                             c["system"], c["centring"], *c["cell"],
                             100*c["error_len"], c["error_ang"]))
        self._show_model()

    def _orientation_only(self, inst):
        """After an orientation from a cell: refine U alone, once, so the
        tolerance of the first indexing does not decide alone."""
        try:
            self.model, _, _, _ = li.refine_and_index(
                self.obs, self.model, inst, dict(orientation=True),
                sigma=self._sigma(), rounds=2, **self._tols())
        except ValueError:
            pass

    def ref_ub(self):
        if self.model is None:
            return
        self._busy(True)
        try:
            self._ref_ub()
        except Exception as trouble:
            self.say("RefUB: %s" % trouble)
        finally:
            self._busy(False)

    def _sync_model(self):
        """What was edited by hand since GetUB goes into the model."""
        cell, system = self._cell()
        if cell is not None and not np.allclose(cell, self.model.cell,
                                                atol=1e-5):
            self.model.cell = cell
        if system and system != "auto":
            self.model.system = system
        self.model.centring = self.centring.currentText()
        self.model.mods = self._mods()
        self.model.max_order = self.max_order.value()
        self.model.cross = self.cross.isChecked()

    def _ref_ub(self):
        self._sync_model()
        inst = self.instrument()
        flags = dict(orientation=True, cell=self.r_cell.isChecked(),
                     t0=self.r_t0.isChecked(), l1=self.r_l1.isChecked(),
                     sample=self.r_sample.isChecked(),
                     mods=self.r_mods.isChecked() and bool(self.model.mods))
        if self.model.system != li.guess_system(self.model.cell, 0.01, 0.5) \
                and flags["cell"]:
            fit = li.cell_from(self.model.system, li.cell_free(
                self.model.system, self.model.cell))
            self.say("note: the cell is set to %s before refining: %s"
                     % (self.model.system, self._cell_text(fit)))
        model, inst2, assign, rep = li.refine_and_index(
            self.obs, self.model, inst, flags, sigma=self._sigma(),
            **self._tols())
        self.model, self.assign, self.report = model, assign, rep
        esd = dict(zip(rep["names"], rep["esd"]))
        self.say("")
        self.say("RefUB (%s), %d peaks, %.2f s" % (
            ", ".join(k for k, v in flags.items() if v), rep["n"],
            rep["seconds"]))
        self.say("  cell  " + self._cell_text(model.cell, rep["cell_esd"]
                                              if flags["cell"] else None))
        if flags["t0"]:
            self.say("  t0  %.2f ± %.2f µs" % (inst2.t0, esd["t0"]))
        if flags["l1"]:
            self.say("  L1  %.5f ± %.5f m" % (inst2.l1, esd["l1"]))
        if flags["sample"]:
            self.say("  sample offset  %s mm" % "  ".join(
                "%.3f ± %.3f" % (v*1e3, esd["sample_%s" % a]*1e3)
                for v, a in zip(inst2.sample, "xyz")))
        for j, qm in enumerate(model.mods):
            self.say("  q%d  %.5f %.5f %.5f%s" % (
                j + 1, *qm, "  ± %s" % " ".join(
                    "%.5f" % esd["q%d_%s" % (j + 1, a)] for a in "hkl")
                if flags["mods"] else ""))
        q2, _ = li.observed_q(self.obs, inst2)
        self.say("  rms Δangle %.3f°, ΔTOF/TOF %.4f, χ² %.2f;  %s%s" % (
            rep["rms_angle"], rep["rms_tof"], rep["chi2"],
            self._summary(assign, int(np.isfinite(q2).all(axis=1).sum())),
            "; %d indexed with no λ reaching the node" % rep["unreachable"]
            if rep["unreachable"] else ""))
        if len(model.domains) > 1:
            for d in range(1, len(model.domains)):
                angle, uvw, hkl = li.twin_law(model.domains[0],
                                              model.domains[d], model.b)
                self.say("  domain %d = domain 1 turned %.2f° about [%s] "
                         "(normal to (%s))" % (
                             d + 1, angle, " ".join("%.3f" % v for v in uvw),
                             " ".join("%.3f" % v for v in hkl)))
        self._show_instrument(inst2)
        self._show_model()

    def possible_cells(self):
        if self.model is None:
            return
        dialog = PossibleCells(li.possible_cells(self.model.ub()), self)
        if dialog.exec_() != QtWidgets.QDialog.Accepted:
            return
        c = dialog.chosen()
        if c is None:
            return
        keep = dict(mods=self.model.mods, max_order=self.model.max_order,
                    cross=self.model.cross)
        self.model = li.Model.from_ub(c["ub"], system=c["system"],
                                      centring=c["centring"], **keep)
        if c["system"] == "rhombohedral":
            self.model.system = "hexagonal"     # R-centred hexagonal axes
        self.say("")
        self.say("cell chosen: %s %s, T = %s" % (
            c["system"], c["centring"], " / ".join(
                " ".join("%d" % v for v in r) for r in c["t"])))
        self.say("  cell  " + self._cell_text(self.model.cell))
        for e in self.mod_edits:
            e.clear()           # q were in the old rlu
        self.model.mods = []
        self._index_and_report("  ")
        self._show_model()

    def add_domain(self):
        if self.model is None:
            self.say("Add domain: GetUB first")
            return
        try:
            inst = self.instrument()
            q, _ = li.observed_q(self.obs, inst)
            tols = self._tols()
            assign = li.index(q, self.model, **tols)
            rest = np.nonzero(assign["domain"] < 0)[0]
            if len(rest) < 3:
                self.say("Add domain: %d peaks not indexed - nothing to "
                         "find a twin in" % len(rest))
                return
            order = np.argsort(-self.net[rest], kind="stable")
            u, n, _ = li.find_u(q[rest], self.model.cell,
                                self.model.centring, tols["tol"],
                                order=order, tol_r=tols["tol_r"],
                                len_tol=max(0.02, tols["tol_r"]))
            self.model.domains.append(u)
            angle, uvw, hkl = li.twin_law(self.model.domains[0], u,
                                          self.model.b)
            self.say("")
            self.say("domain %d: %d of the %d peaks not indexed; turned "
                     "%.2f° about [%s] from domain 1" % (
                         len(self.model.domains), n, len(rest), angle,
                         " ".join("%.3f" % v for v in uvw)))
            self._index_and_report("  ")
            self._show_model()
        except Exception as trouble:
            self.say("Add domain: %s" % trouble)

    def remove_domain(self):
        if self.model is not None and len(self.model.domains) > 1:
            self.model.domains.pop()
            self._index_and_report("domain removed")
            self._show_model()

    def find_q(self):
        if self.model is None:
            self.say("Find q: GetUB first")
            return
        try:
            inst = self.instrument()
            q, _ = li.observed_q(self.obs, inst)
            assign = li.index(q, li.Model(self.model.cell,
                                          self.model.domains,
                                          self.model.system,
                                          self.model.centring),
                              **self._tols())
            found, n = li.find_modulation(q, self.model, assign,
                                          self._tols()["tol"])
            slot = next((e for e in self.mod_edits if not e.text().strip()),
                        None)
            if slot is None:
                self.say("Find q: three vectors already given")
                return
            slot.setText("%.4f %.4f %.4f" % tuple(found))
            self.model.mods = self._mods()
            self.model.max_order = max(self.max_order.value(), 1)
            self.max_order.setValue(self.model.max_order)
            self.say("")
            self.say("q = %.4f %.4f %.4f rlu from %d offsets of the peaks "
                     "off the lattice" % (*found, n))
            self._index_and_report("  with q")
        except Exception as trouble:
            self.say("Find q: %s" % trouble)

    def clear_ub(self):
        self.model = None
        self.ub_table.clearContents()
        self.say("UB cleared: GetUB starts from the cell (or from nothing)")
        self._enable()

    def apply(self, everything):
        if self.model is None:
            return
        try:
            self._sync_model()
            inst = self.instrument()
        except ValueError as trouble:
            self.say("Apply: %s" % trouble)
            return
        rows = list(range(len(self.tab.peaks))) if everything else self.rows
        obs = observations([self.tab.peaks[r] for r in rows])
        q, lam = li.observed_q(obs, inst)
        assign = li.index(q, self.model, **self._tols())
        ok = assign["domain"] >= 0
        angle = np.full(len(rows), np.nan)
        dtt = np.full(len(rows), np.nan)
        if ok.any():
            part = {k: v[ok] for k, v in assign.items()}
            _, a, t = li.residuals(obs.subset(np.nonzero(ok)[0]), self.model,
                                   inst, part, self._sigma())
            angle[ok], dtt[ok] = a, t
        result = {}
        for k, r in enumerate(rows):
            result[r] = dict(
                hkl=tuple(int(v) for v in assign["hkl"][k]) if ok[k] else None,
                m=tuple(int(v) for v in assign["m"][k]),
                domain=int(assign["domain"][k]) + 1 if ok[k] else 0,
                dev=float(assign["dev"][k]) if ok[k] else np.nan,
                lam=float(lam[k]), d=float(2*np.pi/np.linalg.norm(q[k])),
                dangle=float(angle[k]), dtof=float(dtt[k]))
        self.tab.set_indexing(result, dict(model=self.model.as_dict(),
                                           instrument=inst.as_dict()),
                              n_mods=len(self.model.mods),
                              n_domains=len(self.model.domains))
        self.say("")
        self.say("applied to %s: %s" % (
            "all %d peaks" % len(rows) if everything else
            "these %d peaks" % len(rows), self._summary(assign)))

    def save(self):
        if self.model is None:
            self.say("Save: nothing yet (GetUB first)")
            return
        stem = os.path.splitext(self.tab.path or "peaks")[0]
        name, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save UB", stem + "_ub.json", "JSON (*.json)")
        if not name:
            return
        try:
            inst = self.instrument()
        except ValueError:
            inst = None
        write_ub(name, self.model, inst, self.tab.path)
        self.say("saved to %s" % name)

    def load(self):
        name, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load UB", os.path.dirname(self.tab.path or ""),
            "JSON (*.json)")
        if not name:
            return
        try:
            model, inst = read_ub(name)
        except Exception as trouble:
            self.say("Load: %s" % trouble)
            return
        self.model = model
        if inst is not None:
            self._show_instrument(inst)
            self.t0_slope.setText("%.1f" % inst.t0_slope)
            self.unwrap.setText("%g" % inst.unwrap)
            self.lam_range.setText("%g %g" % inst.lam_range)
            self.beam_source.setChecked(abs(inst.beam[2] - 1.0) > 1e-12)
        self.say("loaded %s" % name)
        self.say("  cell  " + self._cell_text(model.cell))
        self._index_and_report("  ")
        self._show_model()


def write_ub(name, model, inst=None, source=""):
    data = dict(file=source or "", model=model.as_dict())
    if inst is not None:
        data["instrument"] = inst.as_dict()
    with open(name, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)


def read_ub(name):
    with open(name, encoding="utf-8") as f:
        data = json.load(f)
    model = li.Model.from_dict(data["model"])
    inst = None
    if "instrument" in data:
        d = data["instrument"]
        inst = li.Instrument(d["l1"], d["t0"], d["t0_slope"], d["sample"],
                             d.get("unwrap", 0.0), d.get("beam", (0, 0, 1)),
                             d.get("lam_range", (0.0, np.inf)))
    return model, inst
