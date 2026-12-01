"""McStas -> NeXus conversion window (stage 1), separate from the reduction.

    python mantid_gui/convert_window.py        (any Python with PyQt5)

or the button "McStas → NeXus…" in mantid_gui.py.  The window only builds the
command line of mantid_workflow/mcstas_to_nexus/batch_convert.py and runs it
as a separate process with a Python that has scipp + h5py + scipy (it need
not be the one running the window, so the window works from the Mantid
environment too).  Nothing here imports the converter or the reduction
workflow: the only link to either is the converter's command line, and the
NeXus files it writes.  See README.md.
"""
import glob
import os
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from qt_compat import QtCore, QtWidgets, Signal          # noqa: E402

AI = os.path.dirname(HERE)
CONVERTER = os.path.join(AI, "mantid_workflow", "mcstas_to_nexus",
                         "batch_convert.py")
NEEDS = ("scipp", "h5py", "scipy")
MCSTAS = "McStas HDF5 (*.h5 *.hdf5);;all files (*)"
CODA = "CODA NeXus (*.hdf *.h5 *.nxs);;all files (*)"
MODELS = ("auto", "abslogger", "analytical")


def python_has(python, modules=NEEDS, timeout=60):
    """'' if python imports every module, else the reason it does not."""
    if not python or not os.path.isfile(python):
        return "not a file"
    try:
        out = subprocess.run(
            [python, "-c", "import " + ", ".join(modules)],
            capture_output=True, text=True, timeout=timeout)
    except Exception as exc:                       # not executable, timeout
        return str(exc)
    if out.returncode:
        last = (out.stderr.strip().splitlines() or ["failed"])[-1]
        return last
    return ""


def candidate_pythons():
    """This Python, then the other conda/mamba environments next to it."""
    found = [sys.executable]
    prefix = os.path.abspath(sys.prefix)
    parent = os.path.dirname(prefix)
    roots = []
    if os.path.basename(parent) == "envs":          # .../envs/<name>
        roots.append(os.path.dirname(parent))       # the base installation
        envs = parent
    else:                                           # we are the base
        roots.append(prefix)
        envs = os.path.join(prefix, "envs")
    names = sorted(os.listdir(envs)) if os.path.isdir(envs) else []
    # environments called *scipp* first: that is where the converter runs
    names.sort(key=lambda n: "scipp" not in n.lower())
    for base in [os.path.join(envs, n) for n in names] + roots:
        for exe in ("bin/python3", "bin/python", "python.exe"):
            path = os.path.join(base, exe)
            if os.path.isfile(path):
                found.append(path)
                break
    unique = []
    for path in found:
        if os.path.realpath(path) not in map(os.path.realpath, unique):
            unique.append(path)
    return unique


class Finder(QtCore.QThread):
    """Looks for a Python with scipp off the window's thread."""
    found = Signal(str, str)              # path ('' = none), report

    def run(self):
        report = []
        for path in candidate_pythons():
            why = python_has(path)
            report.append("  %s: %s" % (path, why or "scipp, h5py, scipy ok"))
            if not why:
                self.found.emit(path, "\n".join(report))
                return
        self.found.emit("", "\n".join(report))


def path_row(edit, button):
    row = QtWidgets.QHBoxLayout()
    row.addWidget(edit, 1)
    row.addWidget(button)
    return row


class ConvertWindow(QtWidgets.QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("MAGiC — McStas → NeXus (batch_convert.py)")
        self.resize(1100, 800)
        self.settings = QtCore.QSettings("MAGiC", "convert_window")
        self.process = None
        self.finder = None
        self._buffer = ""
        self._current = None              # output being written
        self._dry = False
        self._build()
        self._restore()
        if not self.f_python.text().strip():
            self._find_python()

    # ---------------------------------------------------------------- UI --
    def _build(self):
        left = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(left)

        title = QtWidgets.QLabel("<b>McStas files</b>  (one batch)")
        title.setToolTip("all files are converted with one instrument "
                         "definition; run numbers follow the sorted names")
        lay.addWidget(title)
        self.files = QtWidgets.QListWidget()
        self.files.setSelectionMode(
            QtWidgets.QAbstractItemView.ExtendedSelection)
        self.files.setMinimumHeight(140)
        self.files.setTextElideMode(QtCore.Qt.ElideLeft)
        self.files.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        lay.addWidget(self.files, 1)
        row = QtWidgets.QHBoxLayout()
        for text, slot in (("Add files…", self._add_files),
                           ("Add folder…", self._add_folder),
                           ("Remove", self._remove),
                           ("Clear", self.files.clear)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        lay.addLayout(row)

        lay.addWidget(QtWidgets.QLabel("<b>Converter options</b>"))
        form = QtWidgets.QFormLayout()
        self.f_template = QtWidgets.QLineEdit()
        b = QtWidgets.QPushButton("…")
        b.clicked.connect(self._pick_template)
        form.addRow("CODA template", path_row(self.f_template, b))
        self.f_outdir = QtWidgets.QLineEdit(
            os.path.join(AI, "processed", "nexus"))
        b = QtWidgets.QPushButton("…")
        b.clicked.connect(self._pick_outdir)
        form.addRow("output folder", path_row(self.f_outdir, b))
        self.f_tof = QtWidgets.QLineEdit("22,92")
        form.addRow("TOF window (ms)", self.f_tof)
        self.f_epw = QtWidgets.QLineEdit("0.4")
        form.addRow("events per weight", self.f_epw)
        self.f_model = QtWidgets.QComboBox()
        self.f_model.addItems(MODELS)
        form.addRow("detector model", self.f_model)
        self.f_l1 = QtWidgets.QLineEdit("")
        self.f_l1.setPlaceholderText("empty = the converter's default")
        form.addRow("L1 (m)", self.f_l1)
        self.f_first = QtWidgets.QSpinBox()
        self.f_first.setRange(0, 10 ** 8)
        self.f_first.setValue(1)
        form.addRow("first run number", self.f_first)
        self.f_seed = QtWidgets.QSpinBox()
        self.f_seed.setRange(0, 2 ** 31 - 1)
        self.f_seed.setValue(1)
        form.addRow("seed", self.f_seed)
        self.f_skip = QtWidgets.QCheckBox("skip files already converted")
        form.addRow("", self.f_skip)
        # 23 Nov 2026: --merge, all runs of the list in ONE NeXus file
        self.f_merge_on = QtWidgets.QCheckBox("merge all files into one NeXus:")
        self.f_merge = QtWidgets.QLineEdit("merged.nxs")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.f_merge_on)
        row.addWidget(self.f_merge, 1)
        form.addRow("merge", row)
        self.f_merge_allow = QtWidgets.QLineEdit("")
        self.f_merge_allow.setPlaceholderText("empty = refuse any other "
                                              "difference")
        form.addRow("merge: also allow", self.f_merge_allow)
        self.f_merge_on.toggled.connect(self.f_merge.setEnabled)
        self.f_merge_on.toggled.connect(self.f_merge_allow.setEnabled)
        self.f_merge.setEnabled(False)
        self.f_merge_allow.setEnabled(False)
        self.f_extra = QtWidgets.QLineEdit("")
        self.f_extra.setPlaceholderText("any other option, e.g. --poisson "
                                        "--sample-name Fe4O5")
        form.addRow("extra", self.f_extra)
        tips = {
            self.f_template: "--template: the CODA file whose NeXus layout "
            "is copied (raw_data/coda/)",
            self.f_outdir: "--outdir.  Convert each McStas detector model "
            "into its own folder: the file names are the same",
            self.f_tof: "--tof-window lo,hi in true flight time (ms); empty "
            "= no window",
            self.f_epw: "--events-per-weight: the same for all runs that are "
            "merged (keeps the scale between runs); ~1 draw per McStas event",
            self.f_model: "--detector-model: auto reads it from each file",
            self.f_l1: "--l1: moderator-to-sample distance written into the "
            "IDF; empty = the converter's default (see its --help)",
            self.f_first: "--first-run: run number of the first file",
            self.f_seed: "--seed of the first run; the next ones add 1",
            self.f_skip: "--skip-existing",
            self.f_merge_on: "--merge: all the McStas runs of the list go "
            "into ONE file (in the output folder), one after the other on one "
            "pulse timeline; sample rotation, bank angles and spin flipper "
            "are written into their NXlogs with the time of each change. "
            "Same sample, choppers and instrument required, else refused. "
            "“Dry run” shows the check and the timeline.",
            self.f_merge: "name of the merged file",
            self.f_merge_allow: "--merge-allow: comma-separated settings "
            "that may differ anyway (on your responsibility)",
            self.f_extra: "added to the command line as it is"}
        for w, t in tips.items():
            w.setToolTip(t)
        lay.addLayout(form)

        lay.addWidget(QtWidgets.QLabel("<b>Programs</b>"))
        form = QtWidgets.QFormLayout()
        self.f_python = QtWidgets.QLineEdit()
        self.f_python.setToolTip("a Python with scipp, h5py and scipy (the "
                                 "converter needs no Mantid)")
        b = QtWidgets.QPushButton("…")
        b.clicked.connect(self._pick_python)
        find = QtWidgets.QPushButton("Find")
        find.setToolTip("look in this environment and the conda/mamba "
                        "environments next to it")
        find.clicked.connect(self._find_python)
        row = path_row(self.f_python, b)
        row.addWidget(find)
        form.addRow("Python (scipp)", row)
        self.f_converter = QtWidgets.QLineEdit(CONVERTER)
        b = QtWidgets.QPushButton("…")
        b.clicked.connect(self._pick_converter)
        form.addRow("converter", path_row(self.f_converter, b))
        lay.addLayout(form)

        row = QtWidgets.QHBoxLayout()
        self.b_dry = QtWidgets.QPushButton("Preview (dry run)")
        self.b_dry.setToolTip("--dry-run: reads the angles and the detector "
                              "model of every file, converts nothing")
        self.b_dry.clicked.connect(lambda: self._run(dry=True))
        self.b_run = QtWidgets.QPushButton("▶ Convert")
        self.b_run.clicked.connect(lambda: self._run(dry=False))
        self.b_stop = QtWidgets.QPushButton("Stop")
        self.b_stop.clicked.connect(self._stop)
        self.b_stop.setEnabled(False)
        for b in (self.b_dry, self.b_run, self.b_stop):
            row.addWidget(b)
        lay.addLayout(row)
        b = QtWidgets.QPushButton("Copy command line")
        b.clicked.connect(self._copy_command)
        lay.addWidget(b)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(540)

        right = QtWidgets.QWidget()
        rlay = QtWidgets.QVBoxLayout(right)
        top = QtWidgets.QHBoxLayout()
        self.progress = QtWidgets.QProgressBar()
        self.progress.setFormat("%v / %m files")
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.status = QtWidgets.QLabel("")
        top.addWidget(self.progress, 1)
        top.addWidget(self.status)
        rlay.addLayout(top)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(50000)
        self.log.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        font = self.log.font()
        font.setFamily("Menlo, Consolas, monospace")
        font.setStyleHint(font.Monospace)
        self.log.setFont(font)
        rlay.addWidget(self.log, 3)
        rlay.addWidget(QtWidgets.QLabel("<b>NeXus files in the output "
                                        "folder</b>"))
        self.outputs = QtWidgets.QTableWidget(0, 3)
        self.outputs.setHorizontalHeaderLabels(["file", "MB", "modified"])
        self.outputs.horizontalHeader().setStretchLastSection(True)
        self.outputs.horizontalHeader().setSectionResizeMode(
            0, QtWidgets.QHeaderView.Stretch)
        self.outputs.verticalHeader().setVisible(False)
        self.outputs.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers)
        rlay.addWidget(self.outputs, 1)
        self.f_outdir.editingFinished.connect(self._list_outputs)

        split = QtWidgets.QSplitter()
        split.addWidget(scroll)
        split.addWidget(right)
        split.setSizes([560, 640])
        self.setCentralWidget(split)

    # ---------------------------------------------------------- settings --
    FIELDS = ("template", "outdir", "tof", "epw", "l1", "extra", "python",
              "converter", "merge", "merge_allow")

    def _restore(self):
        s = self.settings
        for name in self.FIELDS:
            value = s.value(name)
            if value is not None:
                getattr(self, "f_" + name).setText(str(value))
        self.f_merge_on.setChecked(str(s.value("merge_on")) == "true")
        model = s.value("model")
        if model in MODELS:
            self.f_model.setCurrentText(model)
        files = s.value("files") or []
        if isinstance(files, str):
            files = [files]
        self._add(f for f in files if os.path.isfile(f))
        if not self.f_template.text():
            coda = sorted(glob.glob(os.path.join(AI, "raw_data", "coda",
                                                 "*.hdf")))
            if coda:
                self.f_template.setText(coda[-1])
        if not os.path.isfile(self.f_converter.text()):
            self.f_converter.setText(CONVERTER)
        self._list_outputs()

    def _save(self):
        s = self.settings
        for name in self.FIELDS:
            s.setValue(name, getattr(self, "f_" + name).text())
        s.setValue("model", self.f_model.currentText())
        s.setValue("merge_on", "true" if self.f_merge_on.isChecked()
                   else "false")
        s.setValue("files", self.paths())

    def closeEvent(self, event):
        if self.process is not None:
            answer = QtWidgets.QMessageBox.question(
                self, "Conversion running",
                "A conversion is running.  Stop it and close?")
            if answer != QtWidgets.QMessageBox.Yes:
                event.ignore()
                return
            self._stop()
        self._save()
        super().closeEvent(event)

    # ------------------------------------------------------------- files --
    def say(self, text):
        self.log.appendPlainText(text)

    def paths(self):
        return [self.files.item(i).text() for i in range(self.files.count())]

    def _add(self, paths):
        have = set(self.paths())
        for path in paths:
            path = os.path.abspath(path)
            if path not in have:
                self.files.addItem(path)
                self.files.item(self.files.count() - 1).setToolTip(path)
                have.add(path)

    def _start_dir(self):
        paths = self.paths()
        if paths:
            return os.path.dirname(paths[-1])
        return os.path.join(AI, "raw_data", "mcstas")

    def _add_files(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "McStas files", self._start_dir(), MCSTAS)
        self._add(sorted(paths))

    def _add_folder(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Folder with McStas *.h5", self._start_dir())
        if folder:
            found = sorted(glob.glob(os.path.join(folder, "*.h5")))
            self._add(found)
            self.say("added %d *.h5 from %s" % (len(found), folder))

    def _remove(self):
        for item in self.files.selectedItems():
            self.files.takeItem(self.files.row(item))

    def _pick_template(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "CODA template", os.path.join(AI, "raw_data", "coda"), CODA)
        if path:
            self.f_template.setText(path)

    def _pick_outdir(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Output folder", self.f_outdir.text() or AI)
        if folder:
            self.f_outdir.setText(folder)
            self._list_outputs()

    def _pick_python(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Python with scipp", os.path.dirname(sys.executable))
        if path:
            self.f_python.setText(path)
            why = python_has(path)
            self.say("%s: %s" % (path, why or "scipp, h5py, scipy ok"))

    def _pick_converter(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "batch_convert.py", os.path.dirname(CONVERTER),
            "Python (*.py)")
        if path:
            self.f_converter.setText(path)

    def _find_python(self):
        if self.finder is not None:
            return
        self.say("looking for a Python with %s ..." % ", ".join(NEEDS))
        self.finder = Finder(self)
        self.finder.found.connect(self._found_python)
        self.finder.start()

    def _found_python(self, path, report):
        self.finder = None
        self.say(report)
        if path:
            self.f_python.setText(path)
            self.say("-> using %s" % path)
        else:
            self.say("no Python with %s found; choose one with “…” (e.g. "
                     "<conda>/envs/scipp/bin/python)" % ", ".join(NEEDS))

    def _list_outputs(self):
        folder = self.f_outdir.text()
        files = sorted(glob.glob(os.path.join(folder, "*.nxs")),
                       key=os.path.getmtime, reverse=True)
        self.outputs.setRowCount(len(files))
        for row, path in enumerate(files):
            info = os.stat(path)
            stamp = QtCore.QDateTime.fromSecsSinceEpoch(int(info.st_mtime))
            for col, text in enumerate((os.path.basename(path),
                                        "%.0f" % (info.st_size / 1e6),
                                        stamp.toString("yyyy-MM-dd hh:mm"))):
                self.outputs.setItem(row, col,
                                     QtWidgets.QTableWidgetItem(text))
        self.outputs.resizeColumnToContents(1)

    # ----------------------------------------------------------- command --
    def command(self, dry):
        """The converter's command line, or raises ValueError."""
        files = self.paths()
        if not files:
            raise ValueError("add McStas files first")
        converter = self.f_converter.text().strip()
        if not os.path.isfile(converter):
            raise ValueError("converter not found: %s" % converter)
        cmd = [self.f_python.text().strip() or sys.executable, "-u",
               converter, "--mcstas"] + files
        template = self.f_template.text().strip()
        if not dry:
            if not os.path.isfile(template):
                raise ValueError("CODA template not found: %s" % template)
        cmd += ["--template", template or "none"]
        if self.f_outdir.text().strip():
            cmd += ["--outdir", self.f_outdir.text().strip()]
        tof = self.f_tof.text().replace(" ", "")
        if tof:
            try:
                lo, hi = (float(v) for v in tof.split(","))
            except ValueError:
                raise ValueError("TOF window must be lo,hi in ms: %s" % tof)
            cmd += ["--tof-window", "%g,%g" % (lo, hi)]
        epw = self.f_epw.text().strip()
        if epw:
            float(epw)
            cmd += ["--events-per-weight", epw]
        if self.f_model.currentText() != "auto":
            cmd += ["--detector-model", self.f_model.currentText()]
        l1 = self.f_l1.text().strip()
        if l1:
            cmd += ["--l1", l1]
        cmd += ["--first-run", str(self.f_first.value()),
                "--seed", str(self.f_seed.value())]
        if self.f_skip.isChecked():
            cmd.append("--skip-existing")
        if self.f_merge_on.isChecked():
            name = self.f_merge.text().strip()
            if not name:
                raise ValueError("give the name of the merged file")
            cmd += ["--merge", name]
            allow = self.f_merge_allow.text().replace(" ", "")
            if allow:
                cmd += ["--merge-allow", allow]
        cmd += shlex.split(self.f_extra.text())
        if dry:
            cmd.append("--dry-run")
        return cmd

    def _copy_command(self):
        try:
            cmd = self.command(dry=False)
        except ValueError as exc:
            self.say("! %s" % exc)
            return
        text = " ".join(shlex.quote(c) for c in cmd)
        QtWidgets.QApplication.clipboard().setText(text)
        self.say("copied:\n" + text)

    # --------------------------------------------------------------- run --
    def _run(self, dry):
        if self.process is not None:
            return
        try:
            cmd = self.command(dry)
        except ValueError as exc:
            self.say("! %s" % exc)
            return
        self._save()
        self._dry = dry
        self._current = None
        self._buffer = ""
        n = self.files.count()
        self.progress.setRange(0, n)
        self.progress.setValue(0)
        self.say("\n$ " + " ".join(shlex.quote(c) for c in cmd))
        proc = QtCore.QProcess(self)
        proc.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        proc.setProcessEnvironment(env)
        proc.setWorkingDirectory(AI)
        proc.readyReadStandardOutput.connect(self._read)
        proc.finished.connect(self._finished)
        proc.errorOccurred.connect(self._error)
        self.process = proc
        self._busy(True, "dry run …" if dry else "converting …")
        proc.start(cmd[0], cmd[1:])

    def _read(self):
        if self.process is None:
            return
        data = bytes(self.process.readAllStandardOutput()).decode(
            "utf-8", "replace")
        self._buffer += data
        *lines, self._buffer = self._buffer.split("\n")
        for line in lines:
            self._line(line.rstrip("\r"))

    def _line(self, line):
        self.say(line)
        text = line.strip()
        # "[2/5] a.h5 -> a.nxs  (run 2)"
        if text.startswith("[") and "/" in text.split("]")[0]:
            try:
                done = int(text[1:].split("/")[0]) - 1
                self.progress.setValue(done)
                if self.f_merge_on.isChecked():   # "[1/3] a.h5, from pulse 0"
                    name = self.f_merge.text().strip()
                    self._current = os.path.join(
                        self.f_outdir.text(), name if name.endswith(
                            (".nxs", ".hdf", ".h5", ".nx5")) else name + ".nxs")
                    self.status.setText(text.split("]")[1].split(",")[0].strip())
                    return
                self._current = os.path.join(
                    self.f_outdir.text(), text.split("->")[1].split()[0])
                self.status.setText(text.split("]")[1].split("->")[0].strip())
            except (ValueError, IndexError):
                pass

    def _finished(self, code, _status=None):
        if self._buffer:
            self._line(self._buffer)
            self._buffer = ""
        stopped = self.process is not None and self.process.property("stopped")
        self.process = None
        if not self._dry and not stopped and code == 0:
            self.progress.setValue(self.progress.maximum())
        if stopped:
            text = "stopped"
            if self._current and os.path.exists(self._current):
                self.say("NOTE: %s was being written and is incomplete; "
                         "delete it or convert again without “skip files "
                         "already converted”" % self._current)
        elif code == 0:
            text = "dry run done" if self._dry else "done"
        else:
            text = "finished with errors (exit %d), see the log" % code
        self.say("— %s —" % text)
        self._busy(False, text)
        self._list_outputs()

    def _error(self, error):
        if error == QtCore.QProcess.FailedToStart:
            self.say("! could not start %s" % self.f_python.text())
            self.process = None
            self._busy(False, "not started")

    def _stop(self):
        if self.process is not None:
            self.process.setProperty("stopped", True)
            self.process.kill()
            self.process.waitForFinished(5000)

    def _busy(self, on, text=""):
        for w in (self.b_dry, self.b_run):
            w.setEnabled(not on)
        self.b_stop.setEnabled(on)
        self.status.setText(text)


def main(argv):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(argv)
    window = ConvertWindow()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
