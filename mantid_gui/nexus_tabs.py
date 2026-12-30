"""The 3D instrument view, the Detectors tab and the Monitors tab of the
NeXus window.  They read the file with h5py through nexus_geometry.py; the
3D drawing is view3d.py (OpenGL via pyqtgraph, or matplotlib)."""
import csv
import os
import sys
import time

import numpy as np

from qt_compat import QtCore, QtWidgets

from matplotlib.backends.backend_qtagg import (FigureCanvasQTAgg,
                                               NavigationToolbar2QT)
from matplotlib.figure import Figure

import nexus_geometry as geo
import view3d

try:
    import h5py
except ImportError:
    h5py = None

CLASS_COLOUR = {
    "NXmoderator": (1.0, 0.55, 0.1, 1), "NXsource": (1.0, 0.55, 0.1, 1),
    "NXdisk_chopper": (0.95, 0.3, 0.3, 1), "NXmonitor": (0.3, 0.9, 0.4, 1),
    "NXaperture": (0.8, 0.8, 0.3, 1), "NXsample": (1, 1, 1, 1),
    "NXguide": (0.5, 0.6, 1.0, 1), "NXpolarizer": (0.6, 0.5, 1.0, 1),
    "NXflipper": (0.9, 0.5, 0.9, 1), "NXdetector": (0.3, 0.8, 1.0, 1),
}
BANK_COLOUR = [(0.3, 0.75, 1.0, 0.35), (1.0, 0.6, 0.3, 0.35)]


# the peak search is shared with the reduction (magic_workflow.py
# --peak-space detector): numpy and scipy only
WORKFLOW_DIR = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "mantid_workflow",
    "data_reduction"))
if WORKFLOW_DIR not in sys.path:
    sys.path.insert(0, WORKFLOW_DIR)
import detector_peaks  # noqa: E402

PEAK_COLUMNS = ["bank", "segment", "omega", "a", "gamma", "nu", "tof_ms",
                "net", "z"]


def search_peaks(handle, bank_path, seg=None, pixel=detector_peaks.PIXEL_DEG,
                 step=detector_peaks.TOF_STEP, z_min=None, min_net=0.0):
    """Peaks of one bank in one segment, in (gamma, nu, TOF).

    gamma and nu are those of the voxels at the bank angle of the segment
    (bank_positions with its pick), TOF the raw event_time_offset (no t0, no
    unwrapping), in logarithmic bins from detector_peaks.TOF_START to the end
    of the frame - the bins magic_workflow.py --peak-space detector uses.
    z_min None = the ladder of detector_peaks.find_peaks.  Returns a dict of
    arrays (gamma, nu, tof, net, z, xyz: mean position of the voxels of the
    peak's picture pixel) and the search figures (z_min, found, events).
    """
    xyz, _ = geo.bank_positions(handle, bank_path, geo.pick_for(seg))
    gamma, nu = detector_peaks.angles(xyz[:, 0], xyz[:, 1], xyz[:, 2])
    flat, shape, corner = detector_peaks.pixel_map(gamma, nu, pixel)
    n_pixels = shape[0]*shape[1]
    edges = detector_peaks.tof_edges(detector_peaks.TOF_START,
                                     detector_peaks.FRAME_US, step)
    picture = geo.bank_picture(handle, bank_path, seg, flat, edges)
    image = np.zeros((n_pixels, len(edges) - 1))
    image[:len(picture)] = picture
    image = image.reshape(shape + (len(edges) - 1,))
    used = flat >= 0
    hits = np.bincount(flat[used], minlength=n_pixels)
    covered = (hits > 0).reshape(shape)
    ladder = detector_peaks.Z_LADDER if z_min is None else (float(z_min),)
    out = detector_peaks.search(image, covered, corner, pixel, edges,
                                ladder=ladder, min_net=min_net)
    mean = np.column_stack([
        np.bincount(flat[used], weights=xyz[used, k], minlength=n_pixels)
        for k in range(3)])/np.maximum(hits, 1)[:, None]
    return dict(gamma=out["gamma"], nu=out["nu"], tof=out["tof"],
                net=out["net"], z=out["z"],
                xyz=mean[out["ig"]*shape[1] + out["inu"]], z_min=out["z_min"],
                found=out["found"], events=float(image.sum()),
                step=float(edges[1]/edges[0] - 1.0))


class _SortItem(QtWidgets.QTableWidgetItem):
    """A table cell shown as text and sorted by its number."""

    def __init__(self, text, number):
        super().__init__(text)
        self.number = number

    def __lt__(self, other):
        if isinstance(other, _SortItem) and self.number is not None and \
                other.number is not None:
            return self.number < other.number
        return self.text() < other.text()


def write_peaks(name, peaks, source=""):
    """The found peaks as CSV: one row per peak, TOF raw (no t0); with the
    hkl (m1.., domain, residuals, lambda, d) once they are indexed."""
    n_mods = max((len(p["index"]["m"]) for p in peaks if "index" in p),
                  default=-1)
    with open(name, "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        head = ["file", "bank", "segment", "omega_deg", "a_deg", "b_deg",
                "flip", "gamma_deg", "nu_deg", "tof_us", "net", "z"]
        if n_mods >= 0:
            head += ["h", "k", "l"] + ["m%d" % (j + 1) for j in range(n_mods)]
            head += ["domain", "dev_hkl", "dangle_deg", "dtof_rel",
                     "lambda_A", "d_A"]
        integ = any("integ" in p for p in peaks)
        if integ:
            head += ["source", "I", "sigma_I", "I_norm", "sigma_I_norm",
                     "coverage", "overlap"]
        out.writerow(head)
        for p in peaks:
            line = [source, p["bank"], "" if p["segment"] is None
                    else p["segment"]] + \
                ["%.6g" % p[k] for k in ("omega", "a", "b", "flip", "gamma",
                                         "nu", "tof", "net", "z")]
            if n_mods >= 0:
                ix = p.get("index")
                if ix is None or ix["hkl"] is None:
                    line += [""]*(3 + n_mods)
                else:
                    line += list(ix["hkl"]) + list(ix["m"])[:n_mods]
                if ix is None:
                    line += [""]*4
                else:
                    line += [ix["domain"] or ""] + ["%.5g" % ix[k] if
                                                    np.isfinite(ix[k]) else ""
                                                    for k in ("dev", "dangle",
                                                              "dtof")]
                line += ["%.6g" % ix[k] if ix is not None else ""
                         for k in ("lam", "d")]
            if integ:
                it = p.get("integ")
                line += ["predicted" if p.get("predicted") else "found"]
                line += ["%.6g" % it[k] if it else "" for k in
                         ("I", "sigma", "i_norm", "s_norm", "coverage")]
                line += [("1" if it["overlap"] else "0") if it else ""]
            out.writerow(line)


def write_hkl(name, rows):
    """SHELX HKLF 2 (h k l I sigma batch lambda; batch = segment + 1) of the
    normalised intensities, and the same in free columns (.int); returns
    the factor the HKLF 2 intensities were multiplied by to fit F8.2."""
    import hkl_export
    hkl = [p["index"]["hkl"] for p in rows]
    i = np.array([p["integ"]["i_norm"] for p in rows])
    s = np.array([p["integ"]["s_norm"] for p in rows])
    lam = np.array([p["integ"]["lam"] for p in rows])
    batch = [(p["segment"] or 0) + 1 for p in rows]
    scale = hkl_export.write_shelx_hklf2(name, hkl, i, s, lam, batch)
    hkl_export.write_columns(os.path.splitext(name)[0] + ".int", hkl, i, s,
                             lam, ["s%02d" % (b - 1) for b in batch])
    return scale


def fill_segments(box, segments, allow_all=True):
    box.blockSignals(True)
    box.clear()
    if allow_all:
        box.addItem("all (each segment at its own angles)", None)
    for s in segments:
        box.addItem(geo.segment_label(s), s["index"])
    box.blockSignals(False)


# ------------------------------------------------------------ instrument --
class InstrumentView(QtWidgets.QWidget):
    """3D view of the components of NXinstrument, with the banks."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.handle = None
        self.segs = []
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        self.area = QtWidgets.QComboBox()
        self.area.addItems(["sample area (±3 m)", "collimation (±10 m)",
                            "whole instrument"])
        self.segment = QtWidgets.QComboBox()
        self.segment.setToolTip("the bank angles and ω of this segment")
        self.pixels = QtWidgets.QSpinBox()
        self.pixels.setRange(1, 200)
        self.pixels.setValue(10)
        self.pixels.setPrefix("every ")
        self.pixels.setSuffix(". voxel")
        self.names = QtWidgets.QCheckBox("names")
        self.names.setChecked(True)
        for w in (QtWidgets.QLabel("show"), self.area, QtWidgets.QLabel(
                "segment"), self.segment, self.pixels, self.names):
            row.addWidget(w)
        row.addStretch(1)
        lay.addLayout(row)
        self.scene = view3d.Scene3D()
        lay.addWidget(self.scene, 1)
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        for w in (self.area, self.segment):
            w.currentIndexChanged.connect(self.draw)
        self.pixels.editingFinished.connect(self.draw)
        self.names.toggled.connect(self.draw)

    def set_file(self, handle):
        self.handle = handle
        self.segs = geo.segments(handle) if handle is not None else []
        fill_segments(self.segment, self.segs, allow_all=False)

    def draw(self):
        if self.handle is None:
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            self._draw()
        except Exception as trouble:
            self.info.setText("cannot draw: %s" % trouble)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def _draw(self):
        h = self.handle
        k = self.segment.currentData()
        seg = self.segs[k] if k is not None and k < len(self.segs) else None
        pick = geo.pick_for(seg)
        reach = [3.0, 10.0, 1e9][self.area.currentIndex()]
        comps = geo.components(h, pick)
        self.scene.clear()
        shown = [c for c in comps if np.linalg.norm(c["pos"]) <= reach
                 and c["cls"] not in ("NXpositioner", "NXcoordinate_system")]
        beam = sorted([c for c in comps if c["cls"] in (
            "NXmoderator", "NXdisk_chopper", "NXmonitor", "NXaperture",
            "NXguide", "NXpolarizer", "NXflipper", "NXsample")
            and np.linalg.norm(c["pos"]) <= reach], key=lambda c: c["pos"][2])
        if len(beam) > 1:
            self.scene.line(np.array([c["pos"] for c in beam]),
                            color=(1, 1, 0.6, 0.5), width=2)
        for c in shown:
            if c["cls"] == "NXdetector":
                continue
            col = CLASS_COLOUR.get(c["cls"], (0.8, 0.8, 0.8, 1))
            self.scene.points(c["pos"][None, :], color=col, size=10)
            if self.names.isChecked():
                self.scene.label(c["pos"][None, :], " " + c["name"], col)
        every = self.pixels.value()
        lines = []
        for n, (name, path) in enumerate(sorted(geo.banks(h).items())):
            xyz, _ = geo.bank_positions(h, path, pick)
            xyz = xyz[::every]
            if not len(xyz) or np.linalg.norm(xyz.mean(axis=0)) > reach:
                continue
            self.scene.points(xyz, color=BANK_COLOUR[n % 2], size=2)
            if self.names.isChecked():
                self.scene.label(xyz.mean(axis=0)[None, :], " " + name,
                                 BANK_COLOUR[n % 2][:3] + (1,))
            lines.append("%s: %d voxels shown" % (name, len(xyz)))
        self.scene.show_all()
        self.info.setText(
            "<small>%d components (origin = end of the depends_on chains, the "
            "sample; z along the beam, y up). %s. Bank angles: %s. Backend: "
            "%s.</small>" % (len(shown), "; ".join(lines),
                             geo.segment_label(seg) if seg else "first value",
                             view3d.BACKEND))


# ------------------------------------------------------------- detectors --
class DetectorsTab(QtWidgets.QWidget):
    """Events on the banks in 3D, for the banks and segments selected in the
    lists, in the TOF window dragged on the spectrum below; Draw applies."""

    CMAPS = ["plasma", "viridis", "inferno", "magma", "cividis", "turbo",
             "jet", "hot", "gray"]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.handle = None
        self.path = None
        self.segs = []
        self.dirty = True
        self.hist = None                 # (edges µs, counts) of last draw
        self.peaks = []                  # one dict per found peak
        self.selected_peak = None        # its index in self.peaks
        self.index_dialog = None         # index_dialog.IndexDialog
        self.integrate_dialog = None     # integrate_dialog.IntegrateDialog
        self.powder_dialog = None        # powder_dialog.PowderDialog
        self.indexing = None             # UB etc. of the last Apply
        self.index_columns = (0, 1)      # modulation vectors, domains
        outer = QtWidgets.QHBoxLayout(self)
        outer.setContentsMargins(2, 2, 2, 2)

        # ---- left column: lists and options
        side = QtWidgets.QWidget()
        side.setMaximumWidth(270)
        sl = QtWidgets.QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.addWidget(QtWidgets.QLabel("<b>banks</b> (Ctrl/Shift: several)"))
        self.banks = QtWidgets.QListWidget()
        self.banks.setSelectionMode(
            QtWidgets.QAbstractItemView.ExtendedSelection)
        self.banks.setMaximumHeight(70)
        sl.addWidget(self.banks)
        sl.addWidget(QtWidgets.QLabel("<b>segments</b> (none selected = all)"))
        self.segments = QtWidgets.QListWidget()
        self.segments.setSelectionMode(
            QtWidgets.QAbstractItemView.ExtendedSelection)
        sl.addWidget(self.segments, 1)
        row = QtWidgets.QHBoxLayout()
        b_all = QtWidgets.QPushButton("all")
        b_all.clicked.connect(self.segments.selectAll)
        b_none = QtWidgets.QPushButton("none")
        b_none.clicked.connect(self.segments.clearSelection)
        row.addWidget(b_all)
        row.addWidget(b_none)
        sl.addLayout(row)
        form = QtWidgets.QFormLayout()
        self.tof_lo = QtWidgets.QDoubleSpinBox()
        self.tof_hi = QtWidgets.QDoubleSpinBox()
        for box, v in ((self.tof_lo, 0.0), (self.tof_hi, 71.5)):
            box.setRange(0, 1000)
            box.setDecimals(2)
            box.setSuffix(" ms")
            box.setValue(v)
            box.editingFinished.connect(self._spin_to_span)
        form.addRow("TOF from", self.tof_lo)
        form.addRow("to", self.tof_hi)
        self.cmap = QtWidgets.QComboBox()
        self.cmap.addItems(self.CMAPS)
        form.addRow("colour map", self.cmap)
        self.log = QtWidgets.QCheckBox("log scale")
        self.log.setChecked(True)
        form.addRow("", self.log)
        self.vmin = QtWidgets.QLineEdit()
        self.vmax = QtWidgets.QLineEdit()
        for e in (self.vmin, self.vmax):
            e.setPlaceholderText("auto")
        form.addRow("min", self.vmin)
        form.addRow("max", self.vmax)
        self.size = QtWidgets.QSpinBox()
        self.size.setRange(1, 20)
        self.size.setValue(4)
        form.addRow("point size", self.size)
        self.opacity = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.opacity.setRange(1, 100)
        self.opacity.setValue(100)
        self.opacity.setToolTip(
            "opacity of the weakest voxels; it rises to 1 for the strongest.\n"
            "Shift + mouse wheel (or Ctrl/Cmd + wheel) over the 3D view\n"
            "changes it too; the plain wheel still zooms")
        self.opacity_label = QtWidgets.QLabel("100 %")
        row_o = QtWidgets.QHBoxLayout()
        row_o.addWidget(self.opacity, 1)
        row_o.addWidget(self.opacity_label)
        form.addRow("opacity", row_o)
        self.see_through = QtWidgets.QCheckBox("see through (no depth test)")
        self.see_through.setToolTip("nothing in front hides a point behind "
                                    "it; strong points are drawn last")
        form.addRow("", self.see_through)
        self.opacity.valueChanged.connect(self._opacity_changed)
        self.see_through.toggled.connect(self._opacity_changed)
        self.empty = QtWidgets.QCheckBox("empty voxels (grey)")
        form.addRow("", self.empty)
        sl.addLayout(form)
        self.view_mode = QtWidgets.QComboBox()
        self.view_mode.addItems(["detector (x, y, z)", "γ, ν, TOF"])
        self.view_mode.setToolTip(
            "detector: the events on the voxels where they are.\n"
            "γ, ν, TOF: the events binned as the peak search bins them\n"
            "(pixel and TOF dt/t of 'peaks' below, log TOF), each segment at\n"
            "its own bank angle; the found peaks sit where they were found")
        self.view_mode.currentIndexChanged.connect(lambda *_: self.draw())
        form.addRow("view", self.view_mode)
        go = QtWidgets.QPushButton("Draw")
        go.setStyleSheet("font-weight: bold; padding: 4px;")
        go.clicked.connect(self.draw)
        sl.addWidget(go)

        sl.addWidget(QtWidgets.QLabel("<b>peaks</b> in (γ, ν, TOF)"))
        pform = QtWidgets.QFormLayout()
        self.peak_pixel = QtWidgets.QDoubleSpinBox()
        self.peak_pixel.setRange(0.05, 5.0)
        self.peak_pixel.setSingleStep(0.05)
        self.peak_pixel.setValue(detector_peaks.PIXEL_DEG)
        self.peak_pixel.setSuffix(" °")
        self.peak_pixel.setToolTip("bin in γ and ν (the depth is summed)")
        pform.addRow("pixel", self.peak_pixel)
        self.peak_step = QtWidgets.QDoubleSpinBox()
        self.peak_step.setRange(0.0005, 0.05)
        self.peak_step.setDecimals(4)
        self.peak_step.setSingleStep(0.001)
        self.peak_step.setValue(detector_peaks.TOF_STEP)
        self.peak_step.setToolTip("TOF bin dt/t (logarithmic bins)")
        pform.addRow("TOF dt/t", self.peak_step)
        self.peak_z = QtWidgets.QLineEdit()
        self.peak_z.setPlaceholderText("auto")
        self.peak_z.setToolTip(
            "significance threshold (sum - background)/√background;\n"
            "auto: the loosest of z = 5 … 50 giving 150 - 800 peaks")
        pform.addRow("threshold z", self.peak_z)
        self.peak_net = QtWidgets.QDoubleSpinBox()
        self.peak_net.setRange(0, 1e9)
        self.peak_net.setDecimals(0)
        self.peak_net.setSingleStep(10)
        self.peak_net.setToolTip(
            "counts above the background a peak needs.  With a background\n"
            "near zero (simulations) z is large for a handful of events,\n"
            "so z alone does not separate weak peaks from noise")
        pform.addRow("min net", self.peak_net)
        self.show_peaks = QtWidgets.QCheckBox("show peaks")
        self.show_peaks.setChecked(True)
        self.show_peaks.setToolTip("cyan: the found peaks in the TOF window "
                                   "of the segments drawn; red: the one "
                                   "selected in the table")
        self.show_peaks.toggled.connect(self.draw)
        pform.addRow("", self.show_peaks)
        sl.addLayout(pform)
        prow = QtWidgets.QHBoxLayout()
        self.find = QtWidgets.QPushButton("Find peaks")
        self.find.setToolTip("search the selected banks and segments (none "
                             "selected = all), each segment on its own")
        self.find.clicked.connect(self.find_peaks)
        self.export = QtWidgets.QPushButton("Export…")
        self.export.setToolTip("the peak table as CSV")
        self.export.clicked.connect(self.export_peaks)
        prow.addWidget(self.find)
        prow.addWidget(self.export)
        sl.addLayout(prow)
        self.powder = QtWidgets.QPushButton("Powder…")
        self.powder.setToolTip(
            "powder reduction of the selected banks and segments (none "
            "selected = all): every event focused to d with its voxel's 2θ, "
            "per group of 2θ, divided by the vanadium; patterns against the "
            "focused TOF, exported for cryspy")
        self.powder.clicked.connect(self.open_powder)
        sl.addWidget(self.powder)
        outer.addWidget(side)

        # ---- right: 3D + colour bar, spectrum below
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        top = QtWidgets.QWidget()
        tl = QtWidgets.QHBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        self.scene = view3d.Scene3D()
        self.cloud = None
        target = getattr(self.scene, "view", None) or \
            getattr(self.scene, "canvas", None)
        if target is not None:
            target.installEventFilter(self)
        tl.addWidget(self.scene, 1)
        self.bar_fig = Figure(figsize=(0.9, 4))
        self.bar_canvas = FigureCanvasQTAgg(self.bar_fig)
        self.bar_canvas.setFixedWidth(90)
        tl.addWidget(self.bar_canvas)
        split.addWidget(top)
        below = QtWidgets.QWidget()
        bl = QtWidgets.QVBoxLayout(below)
        bl.setContentsMargins(0, 0, 0, 0)
        self.figure = Figure(figsize=(5, 2), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        bl.addWidget(self.canvas, 1)
        self.lower = QtWidgets.QTabWidget()
        self.lower.addTab(below, "Spectrum")
        self.table = QtWidgets.QTableWidget(0, len(PEAK_COLUMNS))
        self.table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(
            QtWidgets.QAbstractItemView.ExtendedSelection)
        self.table.setToolTip("click: show the peak; Ctrl/Shift: several; "
                              "right click: Index selected peaks…")
        self.table.verticalHeader().setVisible(False)
        # the widths from the first 100 rows: thousands of predicted
        # reflections would otherwise be measured cell by cell
        self.table.horizontalHeader().setResizeContentsPrecision(100)
        self.table.itemSelectionChanged.connect(self._peak_selected)
        self.table.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._table_menu)
        self.lower.addTab(self.table, "Peaks")
        lower = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(lower)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(self.lower, 1)
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)
        ll.addWidget(self.info)
        split.addWidget(lower)
        split.setSizes([560, 230])
        outer.addWidget(split, 1)
        self.span = None
        self._spectrum_axes()

    # ------------------------------------------------------------------
    def set_file(self, handle, path):
        self.handle, self.path = handle, path
        self.dirty = True
        self.hist = None
        self.peaks = []
        self.selected_peak = None
        self.indexing = None
        for name in ("index_dialog", "integrate_dialog", "powder_dialog"):
            if getattr(self, name) is not None:
                getattr(self, name).close()
                setattr(self, name, None)
        self._fill_table()
        self.banks.clear()
        bank_paths = geo.banks(handle) if handle is not None else {}
        for name, p in sorted(bank_paths.items()):
            ev = geo.event_group(handle, p)
            n = ev["event_time_offset"].shape[0] if ev is not None and \
                "event_time_offset" in ev else 0
            item = QtWidgets.QListWidgetItem("%s  (%d events)" % (name, n))
            item.setData(QtCore.Qt.UserRole, p)
            self.banks.addItem(item)
            item.setSelected(n > 0)
        if not self.banks.selectedItems() and self.banks.count():
            self.banks.item(0).setSelected(True)
        first = next(iter(sorted(bank_paths.values())), None)
        self.segs = geo.segments(handle, first) if handle is not None else []
        self.segments.clear()
        for s in self.segs:
            item = QtWidgets.QListWidgetItem(geo.segment_label(s))
            item.setData(QtCore.Qt.UserRole, s["index"])
            self.segments.addItem(item)

    def show_if_needed(self):
        if self.dirty:
            self.draw()

    # ---- the TOF window on the spectrum
    def _spectrum_axes(self):
        from matplotlib.widgets import SpanSelector
        self.figure.clear()
        self.ax = self.figure.add_subplot(111)
        self.ax.set_xlabel("event_time_offset (ms); drag to choose the "
                           "TOF window, then Draw")
        self.ax.set_ylabel("events")
        kwargs = dict(useblit=True, interactive=True, drag_from_anywhere=True,
                      props=dict(alpha=0.2, facecolor="C1"))
        try:
            self.span = SpanSelector(self.ax, self._span_moved, "horizontal",
                                     **kwargs)
        except TypeError:                       # older matplotlib
            self.span = SpanSelector(self.ax, self._span_moved, "horizontal",
                                     useblit=True)

    def _span_moved(self, lo, hi):
        if hi - lo <= 0:
            return
        self.tof_lo.setValue(lo)
        self.tof_hi.setValue(hi)

    def _spin_to_span(self):
        try:
            self.span.extents = (self.tof_lo.value(), self.tof_hi.value())
            self.canvas.draw_idle()
        except Exception:
            pass

    def _plot_spectrum(self, edges, counts):
        self._spectrum_axes()
        self.ax.stairs(counts, edges/1e3, color="C0")
        self.ax.set_xlim(edges[0]/1e3, edges[-1]/1e3)
        self._spin_to_span()
        self.canvas.draw_idle()

    # ---- drawing
    def _number(self, edit):
        try:
            return float(edit.text())
        except ValueError:
            return None

    def draw(self):
        if self.handle is None or self.banks.count() == 0:
            return
        self.dirty = False
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            self._draw()
        except Exception as trouble:
            self.info.setText("cannot draw: %s" % trouble)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def _draw(self):
        h = self.handle
        paths = [i.data(QtCore.Qt.UserRole) for i in
                 self.banks.selectedItems()]
        picked = sorted(i.data(QtCore.Qt.UserRole) for i in
                        self.segments.selectedItems())
        segs = [self.segs[k] for k in picked] if picked else \
            (self.segs or [None])
        tof = (1e3*self.tof_lo.value(), 1e3*self.tof_hi.value())
        if self.view_mode.currentIndex() == 1:
            return self._draw_angles(paths, segs, picked, tof)
        points, values, hist_total, edges = [], [], None, None
        lines = []
        self.scene.clear()
        self.cloud = None
        for path in paths:
            total = 0.0
            for seg in segs:
                counts, edges, hist = geo.bank_counts(h, path, seg, tof)
                hist_total = hist if hist_total is None else hist_total + hist
                hit = counts > 0
                total += counts.sum()
                if not hit.any():
                    continue
                xyz, _ = geo.bank_positions(h, path, geo.pick_for(seg))
                points.append(xyz[hit])
                values.append(counts[hit])
            if self.empty.isChecked():
                xyz, _ = geo.bank_positions(h, path, geo.pick_for(segs[0]))
                self.scene.points(xyz[::20], color=(0.5, 0.5, 0.5, 0.15),
                                  size=1)
            lines.append("%s: %.6g events in the window" % (
                path.split("/")[-1], total))
        vmin, vmax = self._number(self.vmin), self._number(self.vmax)
        log = self.log.isChecked()
        cmap = self.cmap.currentText()
        if points:
            p, v = np.vstack(points), np.concatenate(values)
            lo = vmin if vmin is not None else float(v.min())
            hi = vmax if vmax is not None else float(v.max())
            if log:
                lo = max(lo, 1e-3)
            self.cloud = self.scene.points(
                p, values=v, size=self.size.value(), log=log, cmap=cmap,
                vmin=np.log10(lo) if log else lo,
                vmax=np.log10(hi) if log else hi,
                opacity=self.opacity.value()/100.0,
                see_through=self.see_through.isChecked())
            self._colour_bar(cmap, lo, hi, log)
            lines.append("%d voxels with events, max %.4g per voxel"
                         % (len(v), v.max()))
        else:
            self.bar_fig.clear()
            self.bar_canvas.draw_idle()
        shown = self._draw_peaks(paths, segs, tof)
        if shown is not None:
            lines.append(shown)
        self.scene.points(np.zeros((1, 3)), color=(1, 1, 1, 1), size=8)
        self.scene.show_all()
        if hist_total is not None:
            self._plot_spectrum(edges, hist_total)
        segtext = ", ".join(str(k) for k in picked) if picked else "all"
        self.info.setText("<small>%s. Segments: %s. TOF %.2f–%.2f ms. "
                          "White dot = sample. Backend: %s.</small>" % (
                              "; ".join(lines), segtext, tof[0]/1e3,
                              tof[1]/1e3, view3d.BACKEND))

    # ---- peaks
    def _selection(self):
        paths = [i.data(QtCore.Qt.UserRole) for i in
                 self.banks.selectedItems()]
        picked = sorted(i.data(QtCore.Qt.UserRole) for i in
                        self.segments.selectedItems())
        segs = [self.segs[k] for k in picked] if picked else \
            (self.segs or [None])
        return paths, segs

    def find_peaks(self):
        if self.handle is None or self.banks.count() == 0:
            return
        try:
            z_min = float(self.peak_z.text()) if self.peak_z.text().strip() \
                else None
        except ValueError:
            self.info.setText("threshold z: a number, or empty for auto")
            return
        paths, segs = self._selection()
        started = time.time()
        found, notes = [], []
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            for path in paths:
                for seg in segs:
                    out = search_peaks(self.handle, path, seg,
                                       self.peak_pixel.value(),
                                       self.peak_step.value(), z_min,
                                       self.peak_net.value())
                    bank = path.split("/")[-1]
                    for k in range(len(out["tof"])):
                        found.append(dict(
                            bank=bank, path=path,
                            segment=None if seg is None else seg["index"],
                            omega=np.nan if seg is None else
                            seg.get("omega", np.nan),
                            a=np.nan if seg is None else seg.get("a", np.nan),
                            b=np.nan if seg is None else seg.get("b", np.nan),
                            flip=np.nan if seg is None else
                            seg.get("flip", np.nan),
                            gamma=float(out["gamma"][k]),
                            nu=float(out["nu"][k]),
                            tof=float(out["tof"][k]),
                            net=float(out["net"][k]), z=float(out["z"][k]),
                            xyz=out["xyz"][k], step=out["step"]))
                    notes.append("%s seg %s: %d (z ≥ %g)" % (
                        bank, "-" if seg is None else seg["index"],
                        len(out["tof"]), out["z_min"]))
                    self.info.setText("searching … " + "; ".join(notes[-3:]))
                    QtWidgets.QApplication.processEvents()
        except Exception as trouble:
            self.info.setText("peak search failed: %s" % trouble)
            return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self.peaks = found
        self.selected_peak = None
        self.indexing = None
        for name in ("index_dialog", "integrate_dialog", "powder_dialog"):
            if getattr(self, name) is not None:
                getattr(self, name).close()
                setattr(self, name, None)
        self._fill_table()
        self.lower.setCurrentWidget(self.table)
        self.draw()
        self.info.setText("<small>%d peaks in %.1f s. %s</small>" % (
            len(found), time.time() - started, "; ".join(notes)))

    def _columns(self):
        """(header, key or function of the peak, format) of the table."""
        cols = [("bank", "bank", None), ("segment", "segment", "%d"),
                ("ω", "omega", "%g"), ("A", "a", "%g"),
                ("γ (°)", "gamma", "%.2f"), ("ν (°)", "nu", "%.2f"),
                ("TOF (ms)", lambda p: p["tof"]/1e3, "%.3f"),
                ("net", "net", "%.0f"), ("z", "z", "%.1f")]
        if any("index" in p for p in self.peaks):
            n_mods, n_domains = self.index_columns

            def part(key, k=None):
                def get(p):
                    ix = p.get("index")
                    if ix is None or ix.get("hkl") is None:
                        return None
                    value = ix[key]
                    return value[k] if k is not None else value
                return get
            cols += [(name, part("hkl", k), "%d")
                     for k, name in enumerate("hkl")]
            cols += [("m%d" % (j + 1), part("m", j), "%d")
                     for j in range(n_mods)]
            if n_domains > 1:
                cols.append(("domain", part("domain"), "%d"))
            cols += [("Δhkl", part("dev"), "%.3f"),
                     ("Δangle (°)", part("dangle"), "%.3f"),
                     ("ΔTOF/TOF", part("dtof"), "%.4f"),
                     ("λ (Å)", lambda p: p["index"]["lam"] if "index" in p
                      else None, "%.4f"),
                     ("d (Å)", lambda p: p["index"]["d"] if "index" in p
                      else None, "%.4f")]
        if any("integ" in p for p in self.peaks):
            def integ(key):
                return lambda p: p["integ"][key] if "integ" in p else None
            cols += [("I", integ("I"), "%.1f"),
                     ("σ(I)", integ("sigma"), "%.1f"),
                     ("I/σ", lambda p: p["integ"]["I"]/p["integ"]["sigma"]
                      if "integ" in p and p["integ"]["sigma"] > 0 else None,
                      "%.1f"),
                     ("I norm", integ("i_norm"), "%.2f"),
                     ("σ(I norm)", integ("s_norm"), "%.2f"),
                     ("coverage", integ("coverage"), "%.2f"),
                     ("overlap", lambda p: ("yes" if p["integ"]["overlap"]
                                            else "") if "integ" in p else "",
                      None)]
        if any(p.get("predicted") for p in self.peaks):
            cols.insert(1, ("found", lambda p: "predicted"
                            if p.get("predicted") else "found", None))
        return cols

    def _fill_table(self):
        self.table.setSortingEnabled(False)
        self.table.clearContents()
        cols = self._columns()
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels([c[0] for c in cols])
        self.table.setRowCount(len(self.peaks))
        for row, p in enumerate(self.peaks):
            for col, (_, key, f) in enumerate(cols):
                value = key(p) if callable(key) else p[key]
                if f is None and value is None:
                    value = ""
                if f is None:
                    item = _SortItem(str(value), None)
                elif value is None or np.isnan(float(value)):
                    item = _SortItem("-", -np.inf)
                else:
                    item = _SortItem(f % value, float(value))
                if col == 0:
                    item.setData(QtCore.Qt.UserRole, row)
                self.table.setItem(row, col, item)
        self.table.setSortingEnabled(True)
        self.table.resizeColumnsToContents()
        self.lower.setTabText(self.lower.indexOf(self.table),
                              "Peaks (%d)" % len(self.peaks))

    def selected_rows(self):
        """Indices into self.peaks of the rows selected in the table."""
        out = []
        for index in self.table.selectionModel().selectedRows():
            item = self.table.item(index.row(), 0)
            if item is not None and item.data(QtCore.Qt.UserRole) is not None:
                out.append(int(item.data(QtCore.Qt.UserRole)))
        return sorted(out)

    def _table_menu(self, pos):
        if not self.peaks:
            return
        menu = QtWidgets.QMenu(self.table)
        rows = self.selected_rows()
        act_sel = menu.addAction("Index selected peaks (%d)…" % len(rows))
        act_sel.setEnabled(len(rows) >= 3)
        act_all = menu.addAction("Index all peaks (%d)…" % len(self.peaks))
        menu.addSeparator()
        act_int = menu.addAction("Integrate selected peaks (%d)…" % len(rows))
        act_int.setEnabled(len(rows) >= 1)
        act_pred = menu.addAction("Predict and integrate all reflections…")
        act_pred.setEnabled(self.indexing is not None)
        act_pred.setToolTip("needs the UB: Apply in the Index window first")
        act_hkl = menu.addAction("Export hkl (SHELX HKLF 2)…")
        act_hkl.setEnabled(any("integ" in p and p.get("index", {}).get("hkl")
                               is not None for p in self.peaks))
        menu.addSeparator()
        act_clear = menu.addAction("Clear hkl")
        act_clear.setEnabled(any("index" in p for p in self.peaks))
        chosen = menu.exec_(self.table.viewport().mapToGlobal(pos))
        if chosen is act_sel:
            self.open_index(rows)
        elif chosen is act_all:
            self.open_index(list(range(len(self.peaks))))
        elif chosen is act_int:
            self.open_integrate(rows)
        elif chosen is act_pred:
            self.open_integrate(rows, predict=True)
        elif chosen is act_hkl:
            self.export_hkl()
        elif chosen is act_clear:
            for p in self.peaks:
                p.pop("index", None)
            self.indexing = None
            self._fill_table()

    def open_index(self, rows):
        """The Index peaks window on these peaks (one window, reused)."""
        import index_dialog
        if self.index_dialog is None:
            self.index_dialog = index_dialog.IndexDialog(self, rows)
        else:
            self.index_dialog.set_rows(rows)
            self.index_dialog.say("%d peaks from the table" % len(rows))
        self.index_dialog.show()
        self.index_dialog.raise_()
        self.index_dialog.activateWindow()
        return self.index_dialog

    def open_integrate(self, rows, predict=False):
        """The Integrate peaks window on these peaks (one window)."""
        import integrate_dialog
        if self.integrate_dialog is None:
            self.integrate_dialog = integrate_dialog.IntegrateDialog(
                self, rows, predict)
        else:
            self.integrate_dialog.set_rows(rows)
            self.integrate_dialog.predict.setEnabled(
                self.indexing is not None)
            self.integrate_dialog.predict.setChecked(predict)
        self.integrate_dialog.show()
        self.integrate_dialog.raise_()
        self.integrate_dialog.activateWindow()
        return self.integrate_dialog

    def open_powder(self):
        """The Powder reduction window (one window)."""
        import powder_dialog
        if self.handle is None:
            return None
        if self.powder_dialog is None:
            self.powder_dialog = powder_dialog.PowderDialog(self)
        self.powder_dialog.refresh_label()
        self.powder_dialog.show()
        self.powder_dialog.raise_()
        self.powder_dialog.activateWindow()
        return self.powder_dialog

    def add_peaks(self, rows):
        """Predicted reflections into the table (after the found peaks)."""
        self.peaks.extend(rows)
        self._fill_table()

    def set_integration(self, results):
        """I, sigma, I norm ... of peaks (row -> dict) from the Integrate
        window."""
        for row, values in results.items():
            self.peaks[row]["integ"] = values
        self._fill_table()
        self.lower.setCurrentWidget(self.table)
        n = sum(1 for p in self.peaks if "integ" in p)
        self.info.setText("%d of %d reflections integrated"
                          % (n, len(self.peaks)))

    def hkl_rows(self, min_ratio=0.0):
        """Integrated, indexed, not cut by the bank edge, finite I norm,
        no satellites (HKLF 2 has no m)."""
        out = []
        for p in self.peaks:
            ix, it = p.get("index"), p.get("integ")
            if not ix or ix.get("hkl") is None or not it:
                continue
            if it.get("cut") or not np.isfinite(it["i_norm"]) or \
                    any(ix.get("m", ())):
                continue
            if it["sigma"] > 0 and it["I"]/it["sigma"] < min_ratio:
                continue
            out.append(p)
        return out

    def export_hkl(self):
        rows = self.hkl_rows()
        if not rows:
            self.info.setText("nothing to export: integrate indexed peaks "
                              "first")
            return
        stem = os.path.splitext(self.path or "peaks")[0]
        name, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export hkl", stem + ".hkl", "SHELX HKLF 2 (*.hkl)")
        if not name:
            return
        scale = write_hkl(name, rows)
        self.info.setText("%d reflections written to %s (HKLF 2, batch = "
                          "segment + 1, intensities × %.4g) and %s"
                          % (len(rows), name, scale,
                             os.path.splitext(name)[0] + ".int"))

    def set_indexing(self, result, solution, n_mods=0, n_domains=1):
        """hkl etc. of peaks (row -> dict) from the Index peaks window."""
        for row, values in result.items():
            self.peaks[row]["index"] = values
        self.indexing = solution
        self.index_columns = (n_mods, n_domains)
        self._fill_table()
        self.lower.setCurrentWidget(self.table)
        n = sum(1 for p in self.peaks if p.get("index", {}).get("hkl")
                is not None)
        self.info.setText("%d of %d peaks indexed" % (n, len(self.peaks)))

    def _peak_selected(self):
        row = self.table.currentRow()
        if row < 0 or not self.table.item(row, 0) or \
                not self.table.item(row, 0).isSelected():
            rows = self.table.selectionModel().selectedRows()
            if not rows:
                return
            row = rows[0].row()
        item = self.table.item(row, 0)
        index = item.data(QtCore.Qt.UserRole) if item is not None else None
        if index is None or index >= len(self.peaks):
            return
        p = self.peaks[index]
        self.selected_peak = index
        self.segments.clearSelection()
        if p["segment"] is not None:
            for k in range(self.segments.count()):
                if self.segments.item(k).data(QtCore.Qt.UserRole) == \
                        p["segment"]:
                    self.segments.item(k).setSelected(True)
        for k in range(self.banks.count()):
            self.banks.item(k).setSelected(
                self.banks.item(k).data(QtCore.Qt.UserRole) == p["path"])
        half = 3.0*p["step"]*p["tof"]
        self.tof_lo.setValue((p["tof"] - half)/1e3)
        self.tof_hi.setValue((p["tof"] + half)/1e3)
        self._spin_to_span()
        self.draw()

    def _draw_peaks(self, paths, segs, tof, place=None):
        """Markers of the peaks in the TOF window of what is drawn: found
        cyan, predicted (by the UB) magenta, the one selected in the table
        red.  place(peak) -> its 3D position (default: its voxels)."""
        if not self.peaks or not self.show_peaks.isChecked():
            return None
        place = place or (lambda p: p["xyz"])
        wanted = {None if s is None else s["index"] for s in segs}
        found, predicted, chosen = [], [], None
        for k, p in enumerate(self.peaks):
            if p["path"] not in paths or p["segment"] not in wanted:
                continue
            if not tof[0] <= p["tof"] <= tof[1]:
                continue
            if k == self.selected_peak:
                chosen = place(p)
            elif p.get("predicted"):
                predicted.append(place(p))
            else:
                found.append(place(p))
        if predicted:
            self.scene.points(np.array(predicted), color=(1.0, 0.3, 1.0, 1.0),
                              size=8, see_through=True)
        if found:
            self.scene.points(np.array(found), color=(0.2, 1.0, 1.0, 1.0),
                              size=12, see_through=True)
        if chosen is not None:
            self.scene.points(np.array([chosen]), color=(1.0, 0.1, 0.1, 1.0),
                              size=18, see_through=True)
        text = "%d found peaks" % (len(found) + (chosen is not None))
        if predicted:
            text += ", %d predicted reflections" % len(predicted)
        return text + " in this window"

    def _draw_angles(self, paths, segs, picked, tof):
        """The events in (gamma, nu, TOF), binned as the peak search bins
        them: picture pixel in gamma and nu (each segment at its bank
        angle), logarithmic TOF bins; one point per bin with events."""
        h = self.handle
        pixel, step = self.peak_pixel.value(), self.peak_step.value()
        lo = max(tof[0], detector_peaks.TOF_START)
        hi = min(tof[1], detector_peaks.FRAME_US)
        self.scene.clear()
        self.cloud = None
        lines, cols = [], []
        hist_total = edges_s = None
        if hi > lo*(1 + step):
            edges = detector_peaks.tof_edges(lo, hi, step)
            for path in paths:
                for seg in segs:
                    counts, edges_s, hist = geo.bank_counts(h, path, seg, tof)
                    hist_total = hist if hist_total is None else \
                        hist_total + hist
                    xyz, _ = geo.bank_positions(h, path, geo.pick_for(seg))
                    g, n = detector_peaks.angles(*xyz.T)
                    flat, shape, corner = detector_peaks.pixel_map(g, n, pixel)
                    pic = geo.bank_picture(h, path, seg, flat, edges)
                    ip, it = np.nonzero(pic)
                    if not len(ip):
                        continue
                    ig, inu = np.divmod(ip, shape[1])
                    cols.append(np.column_stack([
                        corner[0] + (ig + 0.5)*pixel,
                        corner[1] + (inu + 0.5)*pixel,
                        np.sqrt(edges[it]*edges[it + 1]), pic[ip, it]]))
        data = np.vstack(cols) if cols else np.zeros((0, 4))
        vmin, vmax = self._number(self.vmin), self._number(self.vmax)
        floor = vmin
        if floor is None and len(data):
            # by default the bins well above the typical one: the peaks,
            # not the background that would hide them
            floor = max(3.0, 10.0*float(np.median(data[:, 3])))
            lines.append("bins with >= %g events (10 x the median; 'min' "
                         "sets another)" % floor)
        if floor is not None:
            data = data[data[:, 3] >= floor]
        cap = 300_000 if view3d.BACKEND == "opengl" else view3d.MPL_POINTS
        if len(data) > cap:
            lines.append("the %d strongest of %d bins shown (raise min to "
                         "see the rest)" % (cap, len(data)))
            data = data[np.argsort(-data[:, 3], kind="stable")[:cap]]
        # one box: each axis scaled to [-2, 2]; TOF on a log scale
        peaks_in = [p for p in self.peaks if p["path"] in paths
                    and lo <= p["tof"] <= hi] if self.show_peaks.isChecked() \
            else []
        g_all = np.concatenate([data[:, 0], [p["gamma"] for p in peaks_in]])
        n_all = np.concatenate([data[:, 1], [p["nu"] for p in peaks_in]])
        if not len(g_all):
            self.bar_fig.clear()
            self.bar_canvas.draw_idle()
            self.scene.show_all()
            self.info.setText("<small>no events in this window</small>")
            return
        box = [(float(g_all.min()), float(g_all.max())),
               (float(n_all.min()), float(n_all.max())),
               (np.log(lo), np.log(hi))]

        def scale(v, r):
            return 4.0*(v - r[0])/max(r[1] - r[0], 1e-12) - 2.0

        def place(gamma, nu, t):
            return np.column_stack([scale(np.asarray(gamma), box[0]),
                                    scale(np.asarray(nu), box[1]),
                                    scale(np.log(np.asarray(t)), box[2])])
        log = self.log.isChecked()
        cmap = self.cmap.currentText()
        if len(data):
            v = data[:, 3]
            vlo = floor if floor is not None else float(v.min())
            vhi = vmax if vmax is not None else float(v.max())
            if log:
                vlo = max(vlo, 1e-3)
            self.cloud = self.scene.points(
                place(data[:, 0], data[:, 1], data[:, 2]), values=v,
                size=self.size.value(), log=log, cmap=cmap,
                vmin=np.log10(vlo) if log else vlo,
                vmax=np.log10(vhi) if log else vhi,
                opacity=self.opacity.value()/100.0,
                see_through=self.see_through.isChecked())
            self._colour_bar(cmap, vlo, vhi, log, "events per (γ, ν, TOF) bin")
            lines.append("%d (γ, ν, TOF) bins with events, max %.4g per bin"
                         % (len(v), v.max()))
        shown = self._draw_peaks(paths, segs, (lo, hi), lambda p: place(
            [p["gamma"]], [p["nu"]], [p["tof"]])[0])
        if shown is not None:
            lines.append(shown)
        self._angle_box(box)
        self.scene.show_all()
        if hist_total is not None:
            self._plot_spectrum(edges_s, hist_total)
        segtext = ", ".join(str(k) for k in picked) if picked else "all"
        self.info.setText(
            "<small>%s. Segments: %s (each at its bank angle). Pixel %.2f°, "
            "TOF dt/t %.4f (log), %.2f–%.2f ms. Box: γ across, ν up, TOF in "
            "depth. Backend: %s.</small>" % (
                "; ".join(lines), segtext, pixel, step, lo/1e3, hi/1e3,
                view3d.BACKEND))

    def _angle_box(self, box):
        """The edges of the [-2, 2] box and the ranges of its axes (OpenGL;
        matplotlib has its own axes, given the real values as ticks)."""
        g, n, t = box
        ticks = np.linspace(-2, 2, 5)

        def real(r, f=lambda v: v):
            return ["%.4g" % f(r[0] + (x + 2)/4*(r[1] - r[0])) for x in ticks]
        self.scene.axes("γ (°)", "ν (°)", "TOF (ms, log)",
                        ticks=(ticks, real(g), real(n),
                               real(t, lambda v: np.exp(v)/1e3)))
        if view3d.BACKEND != "opengl":
            return
        c = np.array([-2.0, 2.0])
        grey = (0.7, 0.7, 0.7, 0.5)
        for a in c:
            for b in c:
                self.scene.line(np.array([[-2, a, b], [2, a, b]]), grey)
                self.scene.line(np.array([[a, -2, b], [a, 2, b]]), grey)
                self.scene.line(np.array([[a, b, -2], [a, b, 2]]), grey)
        # OpenGL has no axes: 5 ticks along three edges of the box
        white = (1, 1, 1, 1)
        for x, gl_, nl_, tl_ in zip(ticks, real(g), real(n),
                                    real(t, lambda v: np.exp(v)/1e3)):
            self.scene.label(np.array([[x, -2.25, -2]]), "%s°" % gl_, white)
            self.scene.label(np.array([[-2.25, x, -2]]), "%s°" % nl_, white)
            self.scene.label(np.array([[2.1, -2.25, x]]), "%s ms" % tl_,
                             white)
        yellow = (1, 0.9, 0.4, 1)
        self.scene.label(np.array([[0, -2.7, -2]]), "γ", yellow)
        self.scene.label(np.array([[-2.7, 0, -2]]), "ν", yellow)
        self.scene.label(np.array([[2.4, -2.7, 0]]), "TOF (log)", yellow)

    def export_peaks(self):
        if not self.peaks:
            self.info.setText("no peaks to export: Find peaks first")
            return
        stem = os.path.splitext(self.path or "peaks")[0]
        name, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export peaks", stem + "_peaks.csv", "CSV (*.csv)")
        if not name:
            return
        write_peaks(name, self.peaks, self.path)
        self.info.setText("%d peaks written to %s" % (len(self.peaks), name))

    # ---- opacity: slider, Shift/Ctrl + wheel over the 3D view
    def _opacity_changed(self, *_):
        self.opacity_label.setText("%d %%" % self.opacity.value())
        if self.cloud is not None:
            self.scene.set_opacity(self.cloud, self.opacity.value()/100.0,
                                   self.see_through.isChecked())

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.Wheel:
            mods = event.modifiers()
            if mods & (QtCore.Qt.ShiftModifier | QtCore.Qt.ControlModifier
                       | QtCore.Qt.MetaModifier):
                delta = event.angleDelta()
                step = delta.y() or delta.x()      # Shift turns it sideways
                if step:
                    self.opacity.setValue(self.opacity.value()
                                          + (3 if step > 0 else -3))
                return True
        return super().eventFilter(obj, event)

    def _colour_bar(self, cmap, lo, hi, log, label="events per voxel"):
        from matplotlib import colormaps
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import LogNorm, Normalize
        self.bar_fig.clear()
        ax = self.bar_fig.add_axes([0.08, 0.05, 0.25, 0.9])
        norm = LogNorm(lo, max(hi, lo*1.001)) if log else \
            Normalize(lo, max(hi, lo + 1e-9))
        self.bar_fig.colorbar(ScalarMappable(norm=norm,
                                             cmap=colormaps[cmap]),
                              cax=ax, label=label)
        self.bar_canvas.draw_idle()


# -------------------------------------------------------------- monitors --
class MonitorsTab(QtWidgets.QWidget):
    """The beam monitors: spectrum against TOF (and λ without t0), and the
    count per pulse in time with the segment boundaries."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.handle = None
        self.dirty = True
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        row = QtWidgets.QHBoxLayout()
        self.axis = QtWidgets.QComboBox()
        self.axis.addItems(["TOF (ms)", "λ (Å), t0 below"])
        self.t0 = QtWidgets.QDoubleSpinBox()
        self.t0.setRange(-100000, 100000)
        self.t0.setDecimals(1)
        self.t0.setSuffix(" µs t0")
        self.t0.setToolTip("emission time subtracted before λ = t/(252.78 L)")
        self.per_segment = QtWidgets.QCheckBox("one curve per segment")
        self.logy = QtWidgets.QCheckBox("log y")
        for w in (QtWidgets.QLabel("x axis"), self.axis, self.t0,
                  self.per_segment, self.logy):
            row.addWidget(w)
            if hasattr(w, "toggled"):
                w.toggled.connect(self.draw)
        self.axis.currentIndexChanged.connect(self.draw)
        self.t0.editingFinished.connect(self.draw)
        row.addStretch(1)
        lay.addLayout(row)
        self.figure = Figure(figsize=(5, 4), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        lay.addWidget(NavigationToolbar2QT(self.canvas, self))
        lay.addWidget(self.canvas, 1)
        self.info = QtWidgets.QLabel("")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)

    def set_file(self, handle):
        self.handle = handle
        self.dirty = True

    def show_if_needed(self):
        if self.dirty:
            self.draw()

    def draw(self):
        if self.handle is None:
            return
        self.dirty = False
        try:
            self._draw()
        except Exception as trouble:
            self.info.setText("cannot draw: %s" % trouble)
            self.canvas.draw_idle()

    def _draw(self):
        h = self.handle
        mons = sorted(geo.monitors(h).items())
        comps = geo.components(h)
        where = {c["path"]: c["pos"] for c in comps}
        segs = geo.segments(h)
        self.figure.clear()
        rows = max(1, len(mons)) + 1
        notes = []
        use_lambda = self.axis.currentIndex() == 1
        ax_frames = self.figure.add_subplot(rows, 1, rows)
        first_frame = None
        for n, (name, path) in enumerate(mons):
            ax = self.figure.add_subplot(rows, 1, n + 1)
            d = geo.monitor_data(h, path)
            dist = geo.source_distance(h, path, comps)
            z = where.get(path, [np.nan]*3)[2]
            label = "%s  (z = %.2f m from the sample%s)" % (
                name, z, ", L = %.2f m from the moderator" % dist
                if dist else "")
            ax.set_title(label, fontsize=8, loc="left")
            ax.set_ylabel("counts")
            if "note" in d:
                ax.text(0.5, 0.5, "%s: %s in this file" % (name, d["note"]),
                        ha="center", va="center", transform=ax.transAxes,
                        color="0.4")
                ax.set_xticks([])
                ax.set_yticks([])
                notes.append("%s: %s" % (label, d["note"]))
                continue
            edges = d["tof_edges"]
            x = edges/1e3
            if use_lambda:
                if not dist:
                    notes.append("%s: no flight path, shown in TOF" % name)
                else:
                    x = (edges - self.t0.value())/(geo.NEUTRON*dist)
            if self.per_segment.isChecked() and d["kind"] == "histogram" \
                    and len(segs) > 1:
                frames = d["frame_times"]
                for s in segs:
                    take = (frames >= s["start"]) & (frames < s["stop"])
                    if take.any():
                        ax.stairs(d["signal"][take].sum(axis=0), x,
                                  label="seg %s" % s["index"])
                ax.legend(fontsize=6, ncol=4)
            else:
                ax.stairs(d["spectrum"], x)
            if self.logy.isChecked():
                ax.set_yscale("log")
            ax.set_xlabel("λ (Å)" if use_lambda and dist else
                          "time of flight (ms)", fontsize=8)
            if d.get("per_frame") is not None and d.get("frame_times") \
                    is not None and len(d["frame_times"]):
                first_frame = d["frame_times"][0] if first_frame is None \
                    else first_frame
                t = (d["frame_times"] - first_frame)*1e-9
                ax_frames.plot(t[:len(d["per_frame"])], d["per_frame"], ".",
                               ms=2, label=name)
            notes.append("%s: %s, total %.6g" % (name, d["kind"],
                                                 d["total"]))
        if not mons:
            notes.append("no NXmonitor in this file")
        if len(segs) > 1 and first_frame is not None:
            for s in segs[1:]:
                ax_frames.axvline((s["start"] - first_frame)*1e-9, color="k",
                                  lw=0.5, alpha=0.4)
        ax_frames.set_xlabel("time from the first frame (s); lines: segment "
                             "boundaries", fontsize=8)
        ax_frames.set_ylabel("counts per frame")
        if ax_frames.get_legend_handles_labels()[0]:
            ax_frames.legend(fontsize=7)
        self.canvas.draw_idle()
        self.info.setText("<small>%d NXmonitor: %s</small>" % (
            len(mons), "<br>".join(notes)))
