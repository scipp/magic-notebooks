"""MAGiC single-crystal reduction, step by step, with a picture after each step.

Since 26 Nov 2026 `python mantid_gui.py` opens the NeXus viewer
(nexus_window.py) as the main window; this window opens from its Windows menu
(Ctrl+R).  `--reduction-only` starts this window alone, as before.

    python mantid_gui.py            (Mantid's python; magic_workflow.py is found
                                     in ../mantid_workflow/data_reduction)
    python mantid_gui.py --workflow /path/to/magic_workflow.py
    python mantid_gui.py --demo     (no Mantid: invented data, to try the window)

Every button runs the workflow's own step; nothing is computed here that the
workflow does not compute.  See README.md.
"""
import os
import sys
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from qt_compat import QtCore, QtGui, QtWidgets, Signal  # noqa: E402

import engine as engine_module                           # noqa: E402
import hkl_export                                        # noqa: E402
import views                                             # noqa: E402

NEXUS = "NeXus (*.nxs *.hdf *.h5 *.nx5);;all files (*)"

# which views a step changes
REFRESH = {"load": ["detector"], "propose": [], "prepare": ["detector"],
           "peaks": ["q", "detector"], "resolution": [], "index": ["q", "stats", "detector"],
           "cell": ["q", "detector"], "normalise": ["norm"],
           "integrate": ["intensity"], "save": ["stats"]}


class Worker(QtCore.QThread):
    """Runs one job off the window's thread; the log comes back line by line."""
    line = Signal(str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, job, parent=None):
        super().__init__(parent)
        self.job = job

    def run(self):
        try:
            self.done.emit(self.job(self.line.emit))
        except Exception:
            self.failed.emit(traceback.format_exc())


class FileTable(QtWidgets.QTableWidget):
    """The NeXus files; one of them may be marked as the vanadium."""

    def __init__(self, parent=None):
        super().__init__(0, 2, parent)
        self.setHorizontalHeaderLabels(["V", "NeXus file"])
        self.horizontalHeader().setStretchLastSection(True)
        self.horizontalHeader().setSectionResizeMode(
            0, QtWidgets.QHeaderView.ResizeToContents)
        self.verticalHeader().setVisible(False)
        self.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.group = QtWidgets.QButtonGroup(self)
        self.group.setExclusive(False)
        self.group.buttonToggled.connect(self._one_only)
        self.setToolTip("Tick V on the file used for normalisation "
                        "(vanadium).  All other files are sample runs.")

    def _one_only(self, button, checked):
        if checked:
            for other in self.group.buttons():
                if other is not button and other.isChecked():
                    other.setChecked(False)

    def add(self, paths):
        have = set(self.paths())
        for path in paths:
            if path in have:
                continue
            row = self.rowCount()
            self.insertRow(row)
            mark = "vanad" in os.path.basename(path).lower() \
                and not self.vanadium()
            box = QtWidgets.QRadioButton()
            box.setAutoExclusive(False)
            box.setChecked(mark)
            self.group.addButton(box)
            self.setCellWidget(row, 0, box)
            item = QtWidgets.QTableWidgetItem(os.path.basename(path))
            item.setToolTip(path)
            item.setData(QtCore.Qt.UserRole, path)
            item.setFlags(item.flags() & ~QtCore.Qt.ItemIsEditable)
            self.setItem(row, 1, item)

    def remove_selected(self):
        for row in sorted({i.row() for i in self.selectedIndexes()},
                          reverse=True):
            self.group.removeButton(self.cellWidget(row, 0))
            self.removeRow(row)

    def paths(self):
        return [self.item(r, 1).data(QtCore.Qt.UserRole)
                for r in range(self.rowCount())]

    def vanadium(self):
        for r in range(self.rowCount()):
            box = self.cellWidget(r, 0)
            if box is not None and box.isChecked():
                return self.item(r, 1).data(QtCore.Qt.UserRole)
        return None


class ExportDialog(QtWidgets.QDialog):
    def __init__(self, parent=None, default=""):
        super().__init__(parent)
        self.setWindowTitle("Export reflections")
        form = QtWidgets.QFormLayout(self)
        self.format = QtWidgets.QComboBox()
        self.format.addItems(["SHELX HKLF 2 (h k l F² σ batch λ)",
                              "columns (h k l F² σ λ run)"])
        self.kept = QtWidgets.QCheckBox("only reflections with coverage "
                                        ">= the workflow's minimum")
        self.kept.setChecked(True)
        self.ratio = QtWidgets.QDoubleSpinBox()
        self.ratio.setRange(-1000, 1000)
        self.ratio.setValue(-1000)
        self.ratio.setToolTip("leave at -1000 to write every reflection")
        self.path = QtWidgets.QLineEdit(default)
        browse = QtWidgets.QPushButton("…")
        browse.clicked.connect(self._browse)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.path, 1)
        row.addWidget(browse)
        form.addRow("format", self.format)
        form.addRow("", self.kept)
        form.addRow("I/σ at least", self.ratio)
        form.addRow("file", row)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _browse(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Write reflections", self.path.text(),
            "hkl (*.hkl);;all files (*)")
        if path:
            self.path.setText(path)


class MainWindow(QtWidgets.QMainWindow):
    AUTO_PROPOSED = "auto (proposed by step 2)"

    def __init__(self, engine):
        super().__init__()
        self.engine = engine
        self.launch_directory = engine_module.normalize_workdir(os.getcwd())
        self.ui_settings = QtCore.QSettings("MAGiC", "mantid_gui")
        self.worker = None
        self.cache = {}                 # (tag, view) -> data
        self._pending = set()           # Q requests made while busy
        self._running = False
        self.setWindowTitle("MAGiC single crystal — magic_workflow steps")
        self.setWindowIcon(QtGui.QIcon(os.path.join(HERE, "icons", "MAGiC_Mantid.png")))
        self.resize(1500, 950)
        self._build()
        self._menus()

    def _menus(self):
        menu = self.menuBar().addMenu("&File")
        self.working_directory_action = menu.addAction(
            "Set Working Directory…", self.choose_working_directory)

    # ---------------------------------------------------------------- UI --
    def _build(self):
        left = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(left)
        lay.addWidget(QtWidgets.QLabel(
            "<b>Input NeXus files</b>  (raw data are read in place; tick V "
            "for vanadium)"))
        self.files = FileTable()
        self.files.setMinimumHeight(130)
        lay.addWidget(self.files, 1)
        row = QtWidgets.QHBoxLayout()
        add = QtWidgets.QPushButton("Add NeXus files…")
        add.clicked.connect(self._add_files)
        rm = QtWidgets.QPushButton("Remove")
        rm.clicked.connect(self.files.remove_selected)
        row.addWidget(add)
        row.addWidget(rm)
        lay.addLayout(row)

        lay.addWidget(QtWidgets.QLabel("<b>Workflow options</b>"))
        form = QtWidgets.QFormLayout()
        s = engine_module.Settings()
        self.f_cell = QtWidgets.QLineEdit(s.cell)
        self.f_cell.setPlaceholderText("auto (search for a cell)")
        self.f_centring = QtWidgets.QComboBox()
        self.f_centring.addItems(["P", "A", "B", "C", "I", "F", "Robv",
                                  "Rrev"])
        self.f_centring.setCurrentText(s.centring)
        self.f_t0 = QtWidgets.QLineEdit(s.t0)
        self.f_lam = QtWidgets.QLineEdit(s.lam)
        self.f_tth = QtWidgets.QLineEdit(s.two_theta_min)
        self.f_t0.setPlaceholderText("auto (from the choppers)")
        self.f_lam.setPlaceholderText(self.AUTO_PROPOSED)
        self.f_tth.setPlaceholderText(self.AUTO_PROPOSED)
        self.f_unwrap = QtWidgets.QLineEdit(s.unwrap)
        self.f_peaks = QtWidgets.QComboBox()
        self.f_peaks.addItem("Q space (FindPeaksMD)", "q")
        self.f_peaks.addItem("detector (γ, ν, TOF)", "detector")
        self.f_norm = QtWidgets.QComboBox()
        self.f_norm.addItems(["depth", "groups"])
        self.f_idf = QtWidgets.QLineEdit("")
        self.f_out = QtWidgets.QLineEdit("")
        self.f_out.setPlaceholderText("gui_run")
        self.f_md = QtWidgets.QCheckBox("keep MD workspaces (Q-space cloud; "
                                        "needs memory)")
        self.f_md.setChecked(True)
        self.f_extra = QtWidgets.QLineEdit("")
        self.f_extra.setPlaceholderText("any other option, e.g. --ub-per-run")
        tips = {
            self.f_cell: "--cell a,b,c[,α,β,γ]; empty = search for a cell",
            self.f_t0: "--t0 in µs; empty = t0(λ) from the two pulse-"
            "shaping choppers of each file (--t0 chopper)", self.f_lam: "--lambda lo,hi; empty = "
            "proposed by step 2", self.f_tth: "--two-theta-min; empty = "
            "proposed by step 2", self.f_unwrap: "--unwrap auto|ms; empty = off",
            self.f_idf: "--idf; empty = the geometry embedded in the files",
            self.f_peaks: "--peak-space: where step 4 looks for peaks.  "
            "Detector: in γ, ν and TOF of each run (the found peaks are "
            "drawn on the Detector tab), then converted to Q for indexing",
            self.f_out: "--out, stem of the files written in the working "
            "directory"}
        for w, t in tips.items():
            w.setToolTip(t)
        form.addRow("cell", self.f_cell)
        form.addRow("centring", self.f_centring)
        form.addRow("t0 (µs)", self.f_t0)
        form.addRow("λ band (Å)", self.f_lam)
        form.addRow("2θ min (deg)", self.f_tth)
        form.addRow("peak search", self.f_peaks)
        form.addRow("unwrap", self.f_unwrap)
        form.addRow("norm model", self.f_norm)
        form.addRow("IDF", self.f_idf)
        form.addRow("output stem", self.f_out)
        form.addRow("", self.f_md)
        form.addRow("extra", self.f_extra)
        lay.addLayout(form)
        self.apply = QtWidgets.QPushButton("Apply options  (resets the state)")
        self.apply.clicked.connect(self._apply)
        lay.addWidget(self.apply)

        lay.addWidget(QtWidgets.QLabel("<b>Steps</b>"))
        self.step_buttons = {}
        for name in engine_module.STEP_NAMES:
            b = QtWidgets.QPushButton(engine_module.STEP_TITLES[name])
            b.setStyleSheet("text-align: left; padding: 3px 8px;")
            b.clicked.connect(lambda _=False, n=name: self._run_step(n))
            lay.addWidget(b)
            self.step_buttons[name] = b
        self.run_all = QtWidgets.QPushButton("▶ Run all steps")
        self.run_all.clicked.connect(self._run_all)
        lay.addWidget(self.run_all)
        self.export = QtWidgets.QPushButton("Export hkl…")
        self.export.clicked.connect(self._export)
        lay.addWidget(self.export)
        self._set_step_state()

        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(440)

        right = QtWidgets.QWidget()
        rlay = QtWidgets.QVBoxLayout(right)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("run"))
        self.run_box = QtWidgets.QComboBox()
        self.run_box.currentIndexChanged.connect(self._run_changed)
        top.addWidget(self.run_box, 1)
        self.status = QtWidgets.QLabel("")
        top.addWidget(self.status)
        rlay.addLayout(top)
        self.tabs = QtWidgets.QTabWidget()
        self.views = {"detector": views.DetectorTab(),
                      "q": views.QSpaceTab(),
                      "norm": views.NormalisationTab(),
                      "intensity": views.IntensityTab(),
                      "stats": views.StatisticsTab()}
        self.views["q"].frame_wanted.connect(self._q_again)
        self.views["q"].slab_wanted.connect(self._q_fine)
        self.views["detector"].roi_wanted.connect(self._roi)
        self.views["stats"].cell_chosen.connect(self._use_cell)
        for key, title in (("detector", "Detector events (TOF)"),
                           ("q", "Q space"),
                           ("norm", "Normalisation"),
                           ("intensity", "Intensities"),
                           ("stats", "Cells && completeness")):
            self.tabs.addTab(self.views[key], title)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(20000)
        font = self.log.font()
        font.setFamily("Menlo, Consolas, monospace")
        font.setStyleHint(font.Monospace)
        self.log.setFont(font)
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        split.addWidget(self.tabs)
        split.addWidget(self.log)
        split.setSizes([680, 240])
        rlay.addWidget(split, 1)

        main = QtWidgets.QSplitter()
        main.addWidget(scroll)
        main.addWidget(right)
        main.setSizes([460, 1040])
        self.setCentralWidget(main)

    # ----------------------------------------------------------- helpers --
    def say(self, text):
        self.log.appendPlainText(text)

    def _add_files(self):
        paths = self.files.paths()
        start_dir = (os.path.dirname(paths[-1]) if paths
                     else self.launch_directory)
        if not os.path.isdir(start_dir):
            start_dir = self.launch_directory
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "NeXus files", start_dir, NEXUS)
        self.files.add(paths)

    def choose_working_directory(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose working directory", self.working_directory())
        if path:
            self.set_working_directory(path)

    def working_directory(self):
        path = self.ui_settings.value(
            "working_directory", self.launch_directory)
        path = engine_module.normalize_workdir(path, self.launch_directory)
        return path

    def set_working_directory(self, path):
        path = engine_module.normalize_workdir(path, self.launch_directory)
        self.ui_settings.setValue("working_directory", path)
        if self.engine.settings is not None:
            self.engine.settings.workdir = path
        self.say("working directory: %s" % path)
        return path

    def _settings(self):
        s = engine_module.Settings()
        van = self.files.vanadium()
        s.runs = [os.path.abspath(os.path.expanduser(p))
                  for p in self.files.paths() if p != van]
        s.vanadium = (os.path.abspath(os.path.expanduser(van))
                      if van else None)
        s.cell = self.f_cell.text()
        s.centring = self.f_centring.currentText()
        s.t0 = self.f_t0.text()
        s.lam = self.f_lam.text()
        s.two_theta_min = self.f_tth.text()
        s.unwrap = self.f_unwrap.text()
        s.norm_model = self.f_norm.currentText()
        s.peak_space = self.f_peaks.currentData() or "q"
        s.idf = self.f_idf.text()
        s.out = self.f_out.text()
        s.workdir = self.working_directory()
        s.keep_md = self.f_md.isChecked()
        s.extra = self.f_extra.text()
        return s

    def _busy(self, on, text=""):
        for w in list(self.step_buttons.values()) + [self.run_all, self.apply,
                                                      self.export]:
            w.setEnabled(not on)
        self.working_directory_action.setEnabled(not on)
        self.status.setText(text)
        if not on:
            self._set_step_state()

    def _show_proposed(self):
        """Put what step 2 proposed into the placeholders of empty fields."""
        shared = getattr(self.engine.mw, "SHARED", None) or {}
        lam, cut = shared.get("lam"), shared.get("cut")
        try:
            lam_text = ("auto: %.3g,%.3g" % tuple(lam)) if lam is not None \
                else self.AUTO_PROPOSED
        except (TypeError, ValueError):
            lam_text = self.AUTO_PROPOSED
        try:
            cut_text = ("auto: %.3g" % float(cut)) if cut is not None \
                else self.AUTO_PROPOSED
        except (TypeError, ValueError):
            cut_text = self.AUTO_PROPOSED
        self.f_lam.setPlaceholderText(lam_text)
        self.f_tth.setPlaceholderText(cut_text)

    def _set_step_state(self):
        self._show_proposed()
        done = self.engine.done if self.engine.mw else set()
        for name, b in self.step_buttons.items():
            b.setText(("✓ " if name in done else "   ")
                      + engine_module.STEP_TITLES[name])
        ready = self.engine.mw is not None
        for b in list(self.step_buttons.values()) + [self.run_all]:
            b.setEnabled(ready)
        self.export.setEnabled(ready and "integrate" in done)

    def _start(self, job, then, text):
        if self._running:
            return
        # read in this thread what the worker will need from the widgets
        self._qreq = self.views["q"].frame_request()
        self._running = True
        self._busy(True, text)
        self.worker = Worker(job, self)
        self.worker.line.connect(self.say)
        self.worker.done.connect(lambda result: self._finished(then, result))
        self.worker.failed.connect(self._failed)
        self.worker.start()

    def _finished(self, then, result):
        self._running = False
        self._busy(False, "")
        if then:
            then(result)
        # what was asked for while the worker was busy
        if "frame" in self._pending:
            self._pending.clear()
            self._q_again()
        elif "fine" in self._pending:
            self._pending.clear()
            self._q_fine()

    def _failed(self, text):
        self._running = False
        self._pending.clear()
        self._busy(False, "failed")
        self.say(text)
        QtWidgets.QMessageBox.warning(self, "Step failed",
                                      text.strip().splitlines()[-1])

    # ----------------------------------------------------------- actions --
    def _apply(self):
        settings = self._settings()
        if not settings.runs:
            QtWidgets.QMessageBox.information(self, "No runs",
                                              "Add at least one sample file.")
            return
        self.cache.clear()

        def job(emit):
            self.engine.configure(settings, emit)
            return None

        self._start(job, lambda _: self._after_apply(), "importing workflow…")

    def _after_apply(self):
        self.run_box.blockSignals(True)
        self.run_box.clear()
        self.run_box.addItems(self.engine.tags())
        self.run_box.blockSignals(False)
        self._set_step_state()
        self.say("ready: %d run(s)%s" % (
            len(self.engine.tags()),
            ", vanadium %s" % os.path.basename(self.engine.settings.vanadium)
            if self.engine.settings.vanadium else ", no vanadium"))

    def _tag(self):
        return self.run_box.currentText() or (self.engine.tags() or [""])[0]

    def _run_step(self, name):
        if name == "load":
            self.cache.clear()
        tag = self._tag()

        def job(emit):
            emit("")
            emit("-------- %s --------" % engine_module.STEP_TITLES[name])
            self.engine.run_step(name, emit)
            return self._collect(tag or self._first(), REFRESH.get(name, []),
                                 emit)

        self._start(job, self._show, "running: %s" % name)

    def _first(self):
        return (self.engine.tags() or [""])[0]

    def _run_all(self):
        self.cache.clear()
        tag = self._tag()

        def job(emit):
            for name in engine_module.STEP_NAMES:
                emit("")
                emit("-------- %s --------" % engine_module.STEP_TITLES[name])
                self.engine.run_step(name, emit, chain=True)
            return self._collect(tag or self._first(), list(self.views), emit)

        self._start(job, self._show, "running all steps")

    def _run_changed(self, *_):
        tag = self.run_box.currentText()
        if not tag or self.engine.mw is None:
            return
        self._start(lambda emit: self._collect(tag, list(self.views), emit),
                    self._show, "drawing %s" % tag)

    def _q_fine(self):
        """The slider stopped: the slab alone, finely binned."""
        tag = self._tag()
        want = self.views["q"].slab_request()
        if not tag or want is None:
            return
        if self._running:
            self._pending.add("fine")
            return

        def job(emit):
            try:
                return self.engine.q_slab(tag, *want)
            except Exception as trouble:
                emit("   (fine Q slab: %s)" % trouble)
                return None

        self._start(job, lambda fine: fine is not None and
                    self.views["q"].set_fine(fine), "binning the slab")

    def _roi(self, want):
        """A click on the detector view: I(lambda) of the voxels around it."""
        tag = self._tag()
        if not tag or self.engine.mw is None or self._running:
            self.views["detector"].set_profile({})
            if self._running:
                self.say("busy: click again when this step is done")
            return

        def job(emit):
            try:
                return self.engine.roi_profile(tag, want["rows"])
            except Exception as trouble:
                emit("   (ROI profile: %s)" % trouble)
                return None

        self._start(job, lambda found: self.views["detector"].set_profile(
            found or {}), "summing the ROI")

    def _use_cell(self, cell, centring):
        self.f_cell.setText(cell)
        if self.f_centring.findText(centring) >= 0:
            self.f_centring.setCurrentText(centring)
        self.say("cell %s, centring %s put into the options: press Apply "
                 "options and run again" % (cell, centring))

    def _q_again(self):
        """The normal changed: bin the events again in the new frame."""
        tag = self._tag()
        if not tag or self.engine.mw is None:
            return
        if self._running:
            self._pending.add("frame")
            return
        self._start(lambda emit: self._collect(tag, ["q"], emit), self._show,
                    "binning Q")

    # ------------------------------------------------- data for the views --
    def _collect(self, tag, which, emit):
        """Runs in the worker: reads what the workflow left (and Rebin/BinMD
        for the two event views), returns {view: data} for the window."""
        out = {}
        for view in which:
            key = (tag, view)
            try:
                if view == "detector":
                    if key not in self.cache:
                        self.cache[key] = self.engine.detector_events(
                            tag, emit=emit)
                    events = self.cache[key]
                    out[view] = dict(events, context=self.engine.
                                     detector_context(tag)) if events else None
                elif view == "q":
                    mode, vector = self._qreq
                    try:
                        frame = self.engine.q_frame(tag, mode, vector)
                        problem = ""
                    except Exception as trouble:
                        frame, problem = None, str(trouble)
                    out[view] = self.engine.q_space(tag, frame)
                    if problem:
                        out[view]["frame_error"] = problem
                    if out[view].get("frame_error"):
                        emit("   (Q view: %s)" % out[view]["frame_error"])
                elif view == "norm":
                    out[view] = self.engine.normalisation()
                elif view == "intensity":
                    out[view] = self.engine.reflections()
                elif view == "stats":
                    out[view] = self.engine.statistics()
            except Exception as trouble:
                emit("   (view %s: %s)" % (view, trouble))
        return out

    def _show(self, found):
        found = found or {}
        for view, data in found.items():
            if view == "intensity":
                self.views[view].set_data(data, self.engine.min_coverage())
            else:
                self.views[view].set_data(data)
        order = ["intensity", "stats", "norm", "q", "detector"]
        for view in order:
            if found.get(view) is not None and len(found) <= 2:
                self.tabs.setCurrentWidget(self.views[view])
                break

    # ------------------------------------------------------------ export --
    def _export(self):
        found = self.engine.reflections()
        if found is None:
            return
        tags, rows = found
        default = os.path.join(self.engine.settings.workdir,
                               "%s.hkl" % (self.engine.settings.out or "gui"))
        dialog = ExportDialog(self, default)
        if dialog.exec_() != QtWidgets.QDialog.Accepted:
            return
        keep = np.isfinite(rows[:, 3]) & np.isfinite(rows[:, 4])
        if dialog.kept.isChecked():
            keep &= rows[:, 8] >= self.engine.min_coverage()
        keep &= rows[:, 3]/np.maximum(rows[:, 4], 1e-9) >= dialog.ratio.value()
        tags, rows = tags[keep], rows[keep]
        path = dialog.path.text()
        order = list(dict.fromkeys(tags))
        if dialog.format.currentIndex() == 0:
            batch = np.array([order.index(t) + 1 for t in tags])
            scale = hkl_export.write_shelx_hklf2(path, rows[:, :3], rows[:, 3],
                                                 rows[:, 4], rows[:, 6], batch)
            self.say("wrote %s: %d reflections, HKLF 2, intensities x %.6g"
                     % (path, len(rows), scale))
            for n, t in enumerate(order):
                self.say("   batch %d = %s" % (n + 1, t))
        else:
            hkl_export.write_columns(path, rows[:, :3], rows[:, 3], rows[:, 4],
                                     rows[:, 6], tags)
            self.say("wrote %s: %d reflections" % (path, len(rows)))


def main(argv):
    # 26 Nov 2026: the main window is the NeXus viewer (nexus_window.py);
    # this reduction window opens from its Windows menu.  --reduction-only
    # starts this window alone, as before.
    if "--reduction-only" not in argv:
        import nexus_window
        return nexus_window.main(argv)
    demo = "--demo" in argv
    workflow = None
    if "--workflow" in argv:
        workflow = argv[argv.index("--workflow") + 1]
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(argv)
    app.setWindowIcon(QtGui.QIcon(os.path.join(HERE, "icons", "MAGiC_Mantid.png")))
    if demo:
        import fake_engine
        eng = fake_engine.FakeEngine()
    else:
        eng = engine_module.Engine(workflow)
    window = MainWindow(eng)
    window.show()
    if demo:
        window.files.add(["/demo/fe4o5_omega_0.nxs", "/demo/fe4o5_omega_20.nxs",
                          "/demo/vanadium.nxs"])
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
