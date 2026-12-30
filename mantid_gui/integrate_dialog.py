"""Integrate peaks: the window the peak table of the Detectors tab opens
(right click -> Integrate selected peaks, or Predict and integrate all
reflections).  The work is nexus_integration.py (events, files) on top of
peak_integration.py (the arithmetic, next to the reduction).

What it does, in order:
  1. the instrument and the UB from the last Apply of the Index window (or
     the file's defaults when the peaks are not indexed);
  2. the shape: sigma in angle and sigma_l(lambda, theta) = c0 lambda^p
     (+) m cot theta in time across the ridge of the mosaic (tilt),
     measured on the strongest found peaks, and the size n_a x n_t sigmas
     where the strong peaks saturate (99 %) - or typed in;
  3. per bank and segment, one pass over its events: net = inside -
     background (collar in angle, sidebands in time, or both; outliers of
     the background clipped);
  4. the empty container in the same regions, subtracted per monitor;
  5. normalisation: Lorentz sin^2(theta)/lambda^4 and the vanadium (minus
     empty) counts per A of the same voxels at the same wavelength;
  6. I, sigma, I norm, sigma, coverage and overlap go to the table.
"""
import glob
import os
import time

import numpy as np

from qt_compat import QtCore, QtGui, QtWidgets

import nexus_geometry as geo
import nexus_integration as ni

import laue_index as li         # on sys.path through nexus_tabs
import peak_integration as pin

try:
    import h5py
except ImportError:
    h5py = None


def sibling(path, word):
    """A file next to path with `word` in its name, sharing the most
    underscore-separated parts with it (merged_vanadium_PSC154.nxs for
    merged_SC_Fe4O5_PSC154.nxs), or ''."""
    if not path:
        return ""
    folder = os.path.dirname(os.path.abspath(path))
    parts = set(os.path.splitext(os.path.basename(path))[0].lower()
                .split("_"))
    best, score = "", -1
    for f in glob.glob(os.path.join(folder, "*.nxs")):
        name = os.path.splitext(os.path.basename(f))[0].lower()
        if word not in name or os.path.abspath(f) == os.path.abspath(path):
            continue
        common = len(parts & set(name.split("_")))
        if common > score:
            best, score = f, common
    return best


class FileHandles:
    """Open NeXus files of a window (self.handles), closed with it."""

    def _open(self, path):
        if not path:
            return None
        if path not in self.handles:
            self.handles[path] = h5py.File(path, "r")
        return self.handles[path]

    def closeEvent(self, event):
        for h in self.handles.values():
            try:
                h.close()
            except Exception:
                pass
        self.handles = {}
        super().closeEvent(event)


def tab_instrument(tab):
    """The instrument of the last Apply of the Index window, or the file's
    defaults (index_dialog.instrument_defaults) when nothing is indexed."""
    sol = tab.indexing
    if sol is not None:
        d = sol["instrument"]
        return li.Instrument(d["l1"], d["t0"], d["t0_slope"],
                             d["sample"], d.get("unwrap", 0.0),
                             d.get("beam", (0, 0, 1)),
                             d.get("lam_range", (0.0, np.inf)))
    import index_dialog
    d = index_dialog.instrument_defaults(tab.handle, tab.path)
    return li.Instrument(d["l1"], d["t0"], d["t0_slope"],
                         unwrap=d.get("unwrap", 0.0),
                         beam=d.get("beam", (0, 0, 1)),
                         lam_range=(0.3, 20.0))


class IntegrateDialog(FileHandles, QtWidgets.QDialog):
    """Integrate rows of tab.peaks; predict=True first adds every reflection
    the UB puts on the banks (the found ones are kept, not repeated)."""

    def __init__(self, tab, rows, predict=False, parent=None):
        super().__init__(parent or tab)
        self.tab = tab
        self.setModal(False)
        self.shape = None
        self.handles = {}
        outer = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QWidget()
        left.setMaximumWidth(470)
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.label_rows = QtWidgets.QLabel()
        self.label_rows.setWordWrap(True)
        ll.addWidget(self.label_rows)

        # ---- files
        box = QtWidgets.QGroupBox("Normalisation files")
        grid = QtWidgets.QGridLayout(box)
        self.vanadium = QtWidgets.QLineEdit(sibling(tab.path, "vanad"))
        self.empty = QtWidgets.QLineEdit(sibling(tab.path, "empty"))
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
            "a vanadium run with the same choppers.  It gives, per voxel, the "
            "incident spectrum x the efficiency x the solid angle; these "
            "belong to the voxel, not to 2θ (the bank turns about the "
            "sample), so it applies at every bank angle.  All its bank "
            "angles are summed (more statistics), or only the segment with "
            "the same bank angle (see the box below)")
        self.empty.setToolTip(
            "an empty-container run: subtracted from the sample in the same "
            "regions and from the vanadium (unless it is almost as strong as "
            "the vanadium, which means it is not an empty container)")
        self.sub_sample = QtWidgets.QCheckBox("subtract empty from the peaks")
        self.sub_sample.setChecked(True)
        self.sub_vanadium = QtWidgets.QCheckBox(
            "subtract empty from the vanadium")
        self.sub_vanadium.setChecked(True)
        self.v_all = QtWidgets.QCheckBox(
            "vanadium: sum all its bank angles")
        self.v_all.setChecked(True)
        self.v_all.setToolTip(
            "the efficiency, solid angle and spectrum of a voxel do not "
            "depend on the bank angle, so every vanadium segment (each per "
            "its own monitor) is summed: more statistics.  The log then "
            "gives the ratio of the vanadium counts between the bank angles "
            "per group of voxels: it should be 1; a departure means "
            "something that depends on the angle (background, the vanadium's "
            "own angular dependence).  Unticked: only the vanadium segment(s) "
            "at the bank angle of each sample segment")
        self.v_placzek = QtWidgets.QLineEdit("auto")
        self.v_placzek.setToolTip(
            "the vanadium's inelastic (Placzek) factor 1 - A sin²θ: its counts "
            "are divided by it, voxel by voxel at its own bank angle.  With "
            "L1 >> L2 an inelastic neutron arrives at almost its incident "
            "λ, so TOF cannot separate it, and the counts of a voxel fall "
            "with 2θ.  auto: A fitted so that every voxel counts the same at "
            "every bank angle of the vanadium (%.2f, about 3 m_n/M_V, with "
            "one bank angle); a number: that A; 0: no correction"
            % ni.PLACZEK_V)
        self.lorentz = QtWidgets.QCheckBox("Lorentz sin²θ/λ⁴")
        self.lorentz.setChecked(True)
        self.scale_by = QtWidgets.QComboBox()
        self.scale_by.addItems(["monitor", "pulses"])
        self.scale_by.setToolTip("what a segment is scaled by: the monitor "
                                 "counts in it (the pulses when there is "
                                 "no monitor), or the number of pulses")
        grid.addWidget(self.sub_sample, 2, 0, 1, 3)
        grid.addWidget(self.sub_vanadium, 3, 0, 1, 3)
        grid.addWidget(self.v_all, 4, 0, 1, 3)
        grid.addWidget(self.lorentz, 5, 0, 1, 2)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("scale by"))
        row.addWidget(self.scale_by)
        grid.addLayout(row, 6, 0, 1, 3)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("vanadium 1 - A sin²θ, A"))
        row.addWidget(self.v_placzek)
        grid.addLayout(row, 7, 0, 1, 3)
        ll.addWidget(box)

        # ---- shape
        box = QtWidgets.QGroupBox("Shape of a peak")
        grid = QtWidgets.QGridLayout(box)
        self.auto = QtWidgets.QCheckBox(
            "measure on the strongest found peaks")
        self.auto.setChecked(True)
        self.auto.setToolTip("σ from the second moments of the 150 "
                             "strongest found peaks, then the smallest size "
                             "holding 99 % of them")
        grid.addWidget(self.auto, 0, 0, 1, 4)
        self.sigma_a = QtWidgets.QLineEdit("%g" % pin.SIGMA_START[0])
        self.c0 = QtWidgets.QLineEdit("%g" % pin.SIGMA_START[1])
        self.power = QtWidgets.QLineEdit("0")
        self.n_a = QtWidgets.QLineEdit("3")
        self.n_t = QtWidgets.QLineEdit("3")
        self.tilt = QtWidgets.QLineEdit("0")
        self.mosaic = QtWidgets.QLineEdit("0")
        self.mosaic.setToolTip(
            "σ TOF(λ, θ)² = (c0 λ^p)² + (m cot θ)²: the wavelength spread of "
            "the mosaic that the tilt does not take out (dt/t per unit "
            "cot θ); 0 = σ TOF(λ) alone")
        self.tilt.setToolTip(
            "a mosaic spreads a peak into a ridge: ln t grows with 2θ as "
            "tilt·cot θ/2 per radian (tilt 1 for a pure mosaic, less when "
            "the size of the sample spreads the angle too).  The region "
            "is taken across the ridge; 0 = axes angle and time")
        self.c0.setToolTip("σ in time, dt/t, at λ = 1 Å; σ_t(λ) = c0 λ^p")
        self.power.setToolTip("σ_t(λ) = c0 λ^p: the choppers let through the "
                              "same time at every λ, so p < 0")
        items = (("σ angle (°)", self.sigma_a), ("σ TOF at 1 Å", self.c0),
                 ("λ power p", self.power), ("n angle (σ)", self.n_a),
                 ("n TOF (σ)", self.n_t), ("tilt", self.tilt),
                 ("σ TOF m (cot θ)", self.mosaic))
        for k, (name, edit) in enumerate(items):
            grid.addWidget(QtWidgets.QLabel(name), 1 + k // 2, (k % 2)*2)
            grid.addWidget(edit, 1 + k // 2, (k % 2)*2 + 1)
        self.mode = QtWidgets.QComboBox()
        self.mode.addItems(list(pin.MODES))
        self.mode.setToolTip(
            "collar: around the peak in angle, same time window (the twin of "
            "the workflow's collar across Q; a harmonic is at t/2, far "
            "away).  sidebands: the same voxels before and after in time.  "
            "both: the two together.  Cells above 3σ of the background "
            "(neighbouring reflections) are left out")
        self.collar = QtWidgets.QLineEdit("%g %g" % pin.COLLAR)
        self.collar.setToolTip("the background from n c1 to n c2 sigmas")
        grid.addWidget(QtWidgets.QLabel("background"), 5, 0)
        grid.addWidget(self.mode, 5, 1)
        grid.addWidget(QtWidgets.QLabel("from … to (×n)"), 5, 2)
        grid.addWidget(self.collar, 5, 3)
        measure = QtWidgets.QPushButton("Measure shape")
        measure.clicked.connect(self.measure)
        grid.addWidget(measure, 6, 0, 1, 2)
        ll.addWidget(box)

        # ---- reflections
        box = QtWidgets.QGroupBox("Reflections")
        grid = QtWidgets.QGridLayout(box)
        self.centre = QtWidgets.QComboBox()
        self.centre.addItems(["observed centroid", "predicted by the UB"])
        self.centre.setToolTip("where the region of a found peak is centred;"
                               " predicted reflections are always at the "
                               "predicted place")
        grid.addWidget(QtWidgets.QLabel("found peaks at"), 0, 0)
        grid.addWidget(self.centre, 0, 1, 1, 3)
        self.predict = QtWidgets.QCheckBox(
            "first predict every reflection the UB puts on the banks")
        self.predict.setChecked(predict)
        self.predict.setEnabled(tab.indexing is not None)
        grid.addWidget(self.predict, 1, 0, 1, 4)
        self.lam_band = QtWidgets.QLineEdit(self._default_band())
        self.d_min = QtWidgets.QLineEdit("0")
        self.lam_band.setToolTip("predicted reflections: their λ range")
        grid.addWidget(QtWidgets.QLabel("λ (Å)"), 2, 0)
        grid.addWidget(self.lam_band, 2, 1)
        grid.addWidget(QtWidgets.QLabel("d min (Å)"), 2, 2)
        grid.addWidget(self.d_min, 2, 3)
        self.min_cover = QtWidgets.QLineEdit("%g" % pin.MIN_COVERAGE)
        self.min_cover.setToolTip("below it a reflection is cut by the edge "
                                  "of the bank: flagged, and left out of "
                                  "the hkl export")
        grid.addWidget(QtWidgets.QLabel("min coverage"), 3, 0)
        grid.addWidget(self.min_cover, 3, 1)
        ll.addWidget(box)
        ll.addStretch(1)

        # ---- right: buttons and the log
        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        self.b_go = QtWidgets.QPushButton("Integrate")
        self.b_go.setStyleSheet("font-weight: bold; padding: 4px 14px;")
        self.b_go.clicked.connect(self.integrate)
        row.addWidget(self.b_go)
        row.addStretch(1)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.close)
        row.addWidget(close)
        rl.addLayout(row)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QtGui.QFontDatabase.systemFont(
            QtGui.QFontDatabase.FixedFont))
        self.log.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        rl.addWidget(self.log, 1)
        outer.addWidget(left)
        outer.addWidget(right, 1)
        self.resize(1150, 780)
        self.set_rows(rows)

    # ---------------------------------------------------------- input --
    def set_rows(self, rows):
        self.rows = list(rows)
        self.setWindowTitle("Integrate peaks")
        self.label_rows.setText(
            "<b>%d peaks</b> of %d%s" % (
                len(self.rows), len(self.tab.peaks),
                "" if self.tab.indexing is not None else
                " - not indexed: integrated at the found places, no hkl"))

    def _browse(self, edit):
        name, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "NeXus file", os.path.dirname(self.tab.path or ""),
            "NeXus (*.nxs *.h5 *.hdf)")
        if name:
            edit.setText(name)

    def _default_band(self):
        lam = [p["index"]["lam"] for p in self.tab.peaks
               if p.get("index", {}).get("hkl") is not None]
        if len(lam) < 3:
            return "0.6 2.0"
        lo, hi = np.percentile(lam, [1, 99])
        return "%.2f %.2f" % (0.95*lo, 1.05*hi)

    def say(self, text):
        self.log.appendPlainText(text)
        self.log.verticalScrollBar().setValue(
            self.log.verticalScrollBar().maximum())
        QtWidgets.QApplication.processEvents()


    def instrument(self):
        return tab_instrument(self.tab)

    def model(self):
        sol = self.tab.indexing
        return li.Model.from_dict(sol["model"]) if sol is not None else None

    def _typed_shape(self):
        collar = [float(v) for v in self.collar.text().split()]
        return pin.Shape(float(self.sigma_a.text()), float(self.c0.text()),
                         float(self.power.text()), float(self.n_a.text()),
                         float(self.n_t.text()), self.mode.currentText(),
                         collar, float(self.tilt.text() or 0),
                         float(self.mosaic.text() or 0))

    def _show_shape(self, shape):
        self.sigma_a.setText("%.4f" % shape.sigma_a)
        self.c0.setText("%.5f" % shape.c0)
        self.power.setText("%.3f" % shape.p)
        self.n_a.setText("%g" % shape.n_a)
        self.n_t.setText("%g" % shape.n_t)
        self.tilt.setText("%.3f" % shape.tilt)
        self.mosaic.setText("%.5f" % shape.m)

    # ---------------------------------------------------------- work --
    def _with_lambda(self, rows, inst, model, at_ub_ids=()):
        """gamma, nu, tof, lam of each row at the chosen centre (at the UB
        for the rows whose id() is in at_ub_ids)."""
        out = []
        found = [r for r in rows if not r.get("predicted")]
        if found:
            import index_dialog
            obs = index_dialog.observations(found)
            q, lam = li.observed_q(obs, inst)
            at_ub = self.centre.currentIndex() == 1 and model is not None
            for k, r in enumerate(found):
                c = dict(r, lam=float(lam[k]))
                ix = r.get("index")
                here = at_ub or (model is not None and id(r) in at_ub_ids)
                if here and ix and ix.get("hkl") is not None:
                    assign = dict(hkl=np.array([ix["hkl"]]),
                                  m=np.array([ix["m"]]).reshape(1, -1),
                                  domain=np.array([max(ix["domain"], 1) - 1]))
                    sub = obs.subset([k])
                    d, tof, lam_p, ok = li.predict(sub, inst, li.hkl_vectors(
                        model, assign))
                    if ok[0]:
                        c.update(gamma=float(np.degrees(np.arctan2(
                            d[0, 0], d[0, 2]))), nu=float(np.degrees(
                                np.arcsin(np.clip(d[0, 1], -1, 1)))),
                            tof=float(tof[0]), lam=float(lam_p[0]))
                out.append((r, c))
        for r in rows:
            if r.get("predicted"):
                out.append((r, dict(r, lam=r["index"]["lam"])))
        return out

    def measure(self):
        try:
            self._busy(True)
            self._measure()
        except Exception as trouble:
            self.say("Measure shape: %s" % trouble)
        finally:
            self._busy(False)

    def _measure(self):
        started = time.time()
        inst, model = self.instrument(), self.model()
        found = [p for p in self.tab.peaks if not p.get("predicted")
                 and np.isfinite(p.get("net", np.nan))]
        strong = sorted(found, key=lambda p: -p["net"])[:150]
        pairs = [c for _, c in self._with_lambda(strong, inst, model)
                 if np.isfinite(c["lam"]) and c["lam"] > 0]
        if len(pairs) < 8:
            raise ValueError("fewer than 8 found peaks with a usable λ")
        groups = {}
        segs = {}
        for c in pairs:
            path = c["path"]
            if path not in segs:
                segs[path] = geo.segments(self.tab.handle, path)
            seg = segs[path][c["segment"]] if c["segment"] is not None \
                else None
            groups.setdefault((path, c["segment"]), (seg, []))[1].append(c)
        live = self._live(set(segs))
        collar = [float(v) for v in self.collar.text().split()]
        shape, info = ni.measure_shape(self.tab.handle, groups, pin.Shape(),
                                       live, self.mode.currentText(), collar,
                                       inst)
        self.shape = shape
        self._show_shape(shape)
        self.say("shape from %d strong peaks, %.1f s: σ angle %.3f°, σ TOF "
                 "%.4f λ^%.2f ⊕ %.5f cot θ (dt/t), tilt %.3f (%d peaks), "
                 "size %g × %g σ"
                 % (info["peaks"], time.time() - started, shape.sigma_a,
                    shape.c0, shape.p, shape.m, shape.tilt,
                    info["tilt_peaks"], shape.n_a, shape.n_t))
        if info.get("p_at_limit"):
            self.say("  WARNING: the λ power of σ TOF is at a bound of the "
                     "fit: σ TOF(λ) is not well measured")
        for axis, curve in zip(("angle", "TOF"), info["curves"]):
            self.say("  saturation along %-5s n %s: %s" % (
                axis, " ".join("%g" % n for n in pin.N_GRID),
                " ".join("%.3f" % v for v in curve)))

    def _live(self, paths):
        """Live voxels per bank (sample and vanadium files), kept."""
        key = self.vanadium.text().strip()
        cache = self.__dict__.setdefault("_live_cache", {})
        extra = [self._open(key)]
        for p in paths:
            if (key, p) not in cache:
                cache[(key, p)] = ni.live_voxels([self.tab.handle] + extra, p)
        return {p: cache[(key, p)] for p in paths}

    def _busy(self, on):
        if on:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        else:
            QtWidgets.QApplication.restoreOverrideCursor()

    def integrate(self):
        try:
            self._busy(True)
            self._integrate()
        except Exception as trouble:
            import traceback
            self.say("Integrate: %s" % trouble)
            self.say(traceback.format_exc().splitlines()[-3])
        finally:
            self._busy(False)

    def _integrate(self):
        started = time.time()
        inst, model = self.instrument(), self.model()
        how = self.scale_by.currentText()
        if self.auto.isChecked() and self.shape is None:
            self._measure()
        shape = self._typed_shape()
        self.shape = shape
        rows = list(self.rows)
        if self.predict.isChecked() and model is not None:
            rows = self._predict(model, inst, shape)
        self.say("")
        self.say("integrating %d reflections; %g × %g σ, background %s"
                 % (len(rows), shape.n_a, shape.n_t, shape.mode))
        v_handle = self._open(self.vanadium.text().strip())
        e_handle = self._open(self.empty.text().strip())
        if v_handle is None:
            self.say("  no vanadium: I norm carries the Lorentz factor and "
                     "the monitor only, not the spectrum nor the efficiency")
        sub_sample = self.sub_sample.isChecked()
        sub_vanadium = self.sub_vanadium.isChecked()
        if v_handle is not None and e_handle is not None and \
                (sub_sample or sub_vanadium):
            ratio = ni.empty_ratio(v_handle, e_handle,
                                   self.tab.peaks[rows[0]]["path"], how)
            if ratio > 0.7:
                self.say("  WARNING: the empty file holds %.0f %% of the "
                         "vanadium's counts per monitor - it is not an empty "
                         "container (a vanadium again?).  It is subtracted "
                         "from nothing." % (100*ratio))
                sub_sample = sub_vanadium = False
            else:
                self.say("  empty / vanadium = %.0f %% of the counts per "
                         "monitor" % (100*ratio))
        elif e_handle is not None and sub_sample:
            self.say("  empty subtracted from the peaks (no vanadium to "
                     "check it against)")
        rows, twins, at_ub_ids = self._one_per_reflection(rows, model)
        groups = {}
        for index in rows:
            p = self.tab.peaks[index]
            groups.setdefault((p["path"], p["segment"]), []).append(index)
        paths = {k[0] for k in groups}
        live = self._live(paths)
        seg_of = {p: geo.segments(self.tab.handle, p) for p in paths}
        v_all = self.v_all.isChecked()
        placzek = {}
        if v_handle is not None:
            for path in sorted(paths):
                placzek[path] = self._vanadium_angles(v_handle, path, how,
                                                      inst.beam)
        vcache = {}
        results = {}
        notes = []
        for (path, s), members in sorted(groups.items(),
                                         key=lambda kv: str(kv[0])):
            seg = seg_of[path][s] if s is not None else None
            pairs = self._with_lambda([self.tab.peaks[i] for i in members],
                                      inst, model, at_ub_ids)
            use = [(i, c) for i, (_, c) in zip(members, pairs)
                   if np.isfinite(c["lam"]) and c["lam"] > 0]
            if not use:
                continue
            vanadium = None
            if v_handle is not None:
                key = (path, None if seg is None or v_all else seg.get("a"))
                if key not in vcache:
                    xyz, _ = geo.bank_positions(self.tab.handle, path,
                                                geo.pick_for(seg))
                    voxels = pin.Voxels(xyz, live[path])
                    band = self._band_for([c for _, c in use], inst)
                    vnotes = []
                    vcache[key] = ni.build_vanadium(
                        v_handle, e_handle if sub_vanadium else None, path,
                        None if v_all else seg, inst, voxels, band, how,
                        vnotes, placzek_a=placzek.get(path, 0.0))
                    for n in vnotes:
                        self.say("  A %s: %s" % (
                            "all" if v_all else "-" if key[1] is None
                            else "%g" % key[1], n))
                vanadium = vcache[key]
            out = ni.integrate(
                self.tab.handle, path, seg, [c for _, c in use], shape, inst,
                live[path], e_handle if sub_sample else None,
                vanadium, how, self.lorentz.isChecked(), notes)
            for (i, _), r in zip(use, out):
                results[i] = r
            self.say("  %s segment %s: %d reflections, %.1f s" % (
                path.split("/")[-1], "-" if s is None else s, len(use),
                time.time() - started))
        for n in sorted(set(notes)):
            self.say("  " + n)
        for i, first in twins.items():
            if first in results:
                results[i] = dict(results[first], duplicate=True,
                                  duplicate_of=first)
        self._finish(results)

    def _one_per_reflection(self, rows, model):
        """A reflection found as several peaks (pieces of one ridge, or both
        sides of the end of the frame) is integrated once, centred where the
        UB puts it, in the first row of the group; the others get a copy of
        its result, flagged as duplicates (cut: not exported).  Returns the
        rows to integrate, {other row: first row} and the ids of the rows to
        centre at the UB."""
        if model is None:
            return rows, {}, set()
        first_of = {}
        twins = {}
        keep = []
        for i in rows:
            p = self.tab.peaks[i]
            ix = p.get("index") or {}
            if ix.get("hkl") is None:
                keep.append(i)
                continue
            key = (p["path"], p["segment"], tuple(ix["hkl"]),
                   tuple(ix.get("m", ())), ix.get("domain"))
            if key in first_of:
                twins[i] = first_of[key]
            else:
                first_of[key] = i
                keep.append(i)
        groups = set(twins.values())
        if twins:
            self.say("  %d reflections found as more than one peak (%d "
                     "peaks): each integrated once, at its UB position"
                     % (len(groups), len(groups) + len(twins)))
        return keep, twins, {id(self.tab.peaks[i]) for i in groups}

    def _vanadium_angles(self, v_handle, path, how, beam):
        """The vanadium's A of 1 - A sin²θ (nexus_integration.
        resolve_placzek) and its counts per scale at each bank angle against
        the first, before and after (1 when the counts belong to the voxel
        alone).  Returns A."""
        try:
            res = ni.resolve_placzek(v_handle, path, how, beam,
                                     self.v_placzek.text())
        except Exception as trouble:
            self.say("  vanadium per bank angle: %s" % trouble)
            return ni.PLACZEK_V
        ni.say_placzek(self.say, path, res)
        return res["a"]

    def _band_for(self, rows, inst):
        lam = np.array([r["lam"] for r in rows])
        lo, hi = float(np.nanmin(lam)), float(np.nanmax(lam))
        try:
            band = [float(v) for v in self.lam_band.text().split()]
            lo, hi = min(lo, band[0]), max(hi, band[1])
        except (ValueError, IndexError):
            pass
        return (0.9*lo, 1.1*hi)

    def _predict(self, model, inst, shape):
        band = [float(v) for v in self.lam_band.text().split()]
        d_min = float(self.d_min.text() or 0)
        paths = sorted({p["path"] for p in self.tab.peaks}) or sorted(
            path for path in geo.banks(self.tab.handle).values()
            if ni.pulses(self.tab.handle, path, None))
        live = self._live(paths)
        have = {(p["path"], p["segment"], tuple(p["index"]["hkl"]),
                 tuple(p["index"]["m"]), p["index"]["domain"])
                for p in self.tab.peaks
                if p.get("index", {}).get("hkl") is not None}
        added = []
        started = time.time()
        for path in paths:
            for seg in geo.segments(self.tab.handle, path) or [None]:
                for r in ni.predict(self.tab.handle, path, seg, model, inst,
                                    band, live[path], shape, d_min):
                    key = (path, r["segment"], tuple(r["index"]["hkl"]),
                           tuple(r["index"]["m"]), r["index"]["domain"])
                    if key in have:
                        continue
                    have.add(key)
                    added.append(r)
        first = len(self.tab.peaks)
        self.tab.add_peaks(added)
        self.say("predicted: %d reflections on the banks not found by the "
                 "search, added to the table (%.1f s)"
                 % (len(added), time.time() - started))
        indexed = [i for i, p in enumerate(self.tab.peaks)
                   if p.get("index", {}).get("hkl") is not None
                   and i < first]
        self.predict.setChecked(False)          # once
        self.rows = sorted(set(indexed) | set(range(first,
                                                    len(self.tab.peaks))))
        self.set_rows(self.rows)
        return self.rows

    def _finish(self, results):
        """One common scale for I norm (its median = that of I over the
        reflections with I/sigma > 3), then into the table."""
        if not results:
            self.say("nothing integrated")
            return
        values = np.array([(r["I"], r["sigma"], r["i_norm"])
                           for r in results.values()
                           if not r.get("duplicate")])
        good = (values[:, 0] > 3*values[:, 1]) & np.isfinite(values[:, 2]) \
            & (values[:, 2] > 0)
        scale = float(np.median(values[good, 0])/np.median(values[good, 2])) \
            if good.sum() >= 3 else 1.0
        min_cover = float(self.min_cover.text() or 0)
        for r in results.values():
            r["i_norm"] *= scale
            r["s_norm"] *= scale
            r["cut"] = r["coverage"] < min_cover or bool(r.get("duplicate"))
        self.tab.set_integration(results)
        ratio = values[:, 0]/np.maximum(values[:, 1], 1e-12)
        over = sum(r["overlap"] for r in results.values())
        cut = sum(r["cut"] for r in results.values())
        self.say("done: %d reflections, I/σ > 3 for %d (median I/σ %.1f), "
                 "overlapping %d, coverage < %g for %d; I norm × %.4g so "
                 "that its median is that of I"
                 % (len(results), int((ratio > 3).sum()),
                    float(np.median(ratio)), over, min_cover, cut, scale))
