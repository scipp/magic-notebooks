"""MAGiC main window: a NeXus file viewer.

    python mantid_gui/mantid_gui.py        (opens this window)
    python mantid_gui/nexus_window.py      (the same)

Right: the list of NeXus files. Each can carry a tag (vanadium, sample, ...)
set through the context menu and shown as a small icon; under the name, a
line of metadata read from the file (sample, merged, omega / bank angles,
spin flipper, chopper speed, events, size).
Left, three tabs for the file selected in the list:
  NeXus Viewer  the tree (groups, datasets) and, to its right, the item
                selected: Values, Plot (1D dataset, NXlog, 2D image, TOF and
                detector histograms of NXevent_data), Attributes, and 3D: the
                components of NXinstrument (shown when it is selected);
  Detectors     the events on the banks in 3D, by segment and TOF window;
  Monitors      the beam monitors' spectra and counts per frame.

The reduction window (mantid_gui.MainWindow, unchanged) and the McStas -> NeXus
converter (convert_window.py) open from the Windows menu. The viewer only
reads files (h5py, read-only); it imports neither Mantid nor the workflow.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import engine as engine_module                      # noqa: E402
from qt_compat import QtCore, QtGui, QtWidgets, Signal  # noqa: E402

try:
    import h5py
except ImportError:                              # reported in the window
    h5py = None

from matplotlib.backends.backend_qtagg import (  # noqa: E402
    FigureCanvasQTAgg, NavigationToolbar2QT)
from matplotlib.figure import Figure             # noqa: E402

import nexus_tabs                                # noqa: E402

NEXUS = "NeXus (*.nxs *.nx5 *.hdf *.h5 *.hdf5);;all files (*)"
SUFFIXES = (".nxs", ".nx5", ".hdf", ".h5", ".hdf5")

# tag -> (letter, colour, meaning)
TAGS = {
    "vanadium":    ("V", "#2a7ab9", "normalisation run"),
    "sample":      ("S", "#3a9a3a", "sample run"),
    "background":  ("B", "#8a8a8a", "empty can / background"),
    "calibration": ("C", "#c07a10", "calibration (diamond, Si, ...)"),
    "bad":         ("✕", "#c03030", "do not use"),
}
SMALL = 64              # a dataset up to this size opens on the Values tab
MAX_READ = 2_000_000    # values read for one preview at most


def tag_icon(tag, size=14):
    """A small round icon with the tag's letter; transparent for no tag."""
    pix = QtGui.QPixmap(size, size)
    pix.fill(QtCore.Qt.transparent)
    if not tag:
        return QtGui.QIcon(pix)
    letter, colour, _ = TAGS.get(tag, (tag[:1].upper(), "#7a4ab0", ""))
    p = QtGui.QPainter(pix)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setBrush(QtGui.QColor(colour))
    p.setPen(QtCore.Qt.NoPen)
    p.drawEllipse(0, 0, size - 1, size - 1)
    p.setPen(QtGui.QColor("white"))
    font = p.font()
    font.setPixelSize(int(size*0.7))
    font.setBold(True)
    p.setFont(font)
    p.drawText(QtCore.QRect(0, 0, size, size), QtCore.Qt.AlignCenter, letter)
    p.end()
    return QtGui.QIcon(pix)


# ------------------------------------------------------------- metadata --
def _text(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, np.ndarray) and value.size == 1:
        return _text(value.reshape(-1)[0])
    if isinstance(value, np.generic):
        return str(value.item())
    return str(value)


def _nx_class(obj):
    return _text(obj.attrs.get("NX_class", b""))


def _read(group, path):
    try:
        return group[path][()]
    except Exception:
        return None


def _log_values(group):
    try:
        v = np.asarray(group["value"][()], dtype=float).ravel()
        return v[np.isfinite(v)]
    except Exception:
        return np.array([])


def _distinct(values, digits=2):
    out = []
    for v in np.round(values, digits):
        if all(abs(v - o) > 10**(-digits) for o in out):
            out.append(float(v))
    return out


def _fmt_list(values, unit=""):
    vals = sorted(set(values))
    if not vals:
        return ""
    if len(vals) == 1:
        return "%g%s" % (vals[0], unit)
    if len(vals) <= 4:
        return "/".join("%g" % v for v in vals) + unit
    return "%g…%g%s (%d)" % (vals[0], vals[-1], unit, len(vals))


def file_metadata(path):
    """What is worth knowing about a NeXus file at a glance, as a dict."""
    meta = dict(path=path, size=os.path.getsize(path)
                if os.path.exists(path) else 0)
    if h5py is None:
        meta["error"] = "h5py missing"
        return meta
    try:
        h = h5py.File(path, "r")
    except Exception as trouble:
        meta["error"] = str(trouble).splitlines()[0]
        return meta
    with h:
        entries = [k for k in h if _nx_class(h[k]) == "NXentry"] or list(h)
        if not entries:
            return meta
        e = h[entries[0]]
        meta["entry"] = entries[0]
        for key in ("title", "start_time", "end_time",
                    "experiment_identifier", "run_number"):
            v = _read(e, key)
            if v is not None:
                meta[key] = _text(v)
        for key, paths in (("sample", ("sample/name",)),
                           ("formula", ("sample/chemical_formula",
                                        "sample/formula"))):
            for p in paths:
                v = _read(e, p)
                if v is not None:
                    meta[key] = _text(v)
                    break
        events, banks, weighted, logs = 0, [], False, {}

        def visit(name, obj):
            nonlocal events, weighted
            if not isinstance(obj, h5py.Group):
                return
            cls = _nx_class(obj)
            if cls == "NXevent_data":
                for key in ("event_time_offset", "event_id"):
                    if key in obj:
                        n = obj[key].shape[0] if obj[key].shape else 0
                        events += n
                        if n:
                            parts = name.split("/")
                            banks.append(parts[-2] if len(parts) > 1
                                         else parts[-1])
                        break
                weighted |= "event_weight" in obj
            elif cls == "NXlog":
                logs[name] = obj
        try:
            e.visititems(visit)
        except Exception:
            pass
        meta.update(events=events, banks=banks, weighted=weighted)

        def log(*names):
            for name in names:
                for key, group in logs.items():
                    if key.endswith(name):
                        return _log_values(group)
            return np.array([])
        series = dict(
            omega=log("sample_stick_rotation/value", "sample_rotation/value",
                      "omega/value"),
            bank_a=log("detector_a_rotation/value"),
            bank_b=log("detector_b_rotation/value"),
            flip=log("spin_flipper/rf_power"))
        for key, values in series.items():
            meta[key] = _distinct(values)
        speed = log("pulse_shape_chopper_1/rotation_speed")
        if len(speed):
            meta["psc_hz"] = float(np.median(np.abs(speed)))
        # a merged file (batch_convert.py --merge): a setting changes in time
        meta["merged"] = any(len(v) > 1 and np.any(np.diff(v) != 0)
                             for v in series.values())
    return meta


def guess_tag(meta):
    """A first tag from the name and the sample; the user can change it."""
    text = " ".join(str(meta.get(k, "")) for k in
                    ("path", "sample", "title")).lower()
    if "vanad" in text or meta.get("formula", "").strip() == "V":
        return "vanadium"
    if "diamond" in text or "silicon" in text:
        return "calibration"
    if "empty" in text or "background" in text:
        return "background"
    return ""


def _count(n):
    for unit, div in (("G", 1e9), ("M", 1e6), ("k", 1e3)):
        if n >= div:
            return "%.3g%s" % (n/div, unit)
    return str(n)


def _bytes(n):
    for unit, div in (("GB", 2**30), ("MB", 2**20), ("kB", 2**10)):
        if n >= div:
            return "%.3g %s" % (n/div, unit)
    return "%d B" % n


def summary(meta):
    """The metadata line under the file name."""
    if "error" in meta:
        return "cannot read: %s" % meta["error"]
    parts = []
    if meta.get("sample"):
        parts.append(meta["sample"])
    if meta.get("merged"):
        parts.append("merged")
    if meta.get("omega"):
        parts.append("ω " + _fmt_list(meta["omega"], "°"))
    if meta.get("bank_a"):
        parts.append("A " + _fmt_list(meta["bank_a"], "°"))
    if meta.get("bank_b") and any(meta["bank_b"]):
        parts.append("B " + _fmt_list(meta["bank_b"], "°"))
    if meta.get("flip"):
        parts.append("flip " + _fmt_list(meta["flip"]))
    if "psc_hz" in meta:
        parts.append("PSC %.0f Hz" % meta["psc_hz"])
    if meta.get("events"):
        parts.append("%s ev%s" % (_count(meta["events"]),
                                  " (w)" if meta.get("weighted") else ""))
    parts.append(_bytes(meta.get("size", 0)))
    return " · ".join(parts)


def tooltip(meta):
    rows = ["<b>%s</b>: %s" % (key, meta[key]) for key in
            ("path", "entry", "title", "sample", "formula", "start_time",
             "end_time", "experiment_identifier", "run_number")
            if meta.get(key)]
    if meta.get("banks"):
        rows.append("<b>banks with events</b>: %s" % ", ".join(meta["banks"]))
    for key, name in (("omega", "sample rotation"), ("bank_a", "bank A angle"),
                      ("bank_b", "bank B angle"), ("flip", "spin flipper")):
        if meta.get(key):
            rows.append("<b>%s</b>: %s" % (name, ", ".join("%g" % v
                                                          for v in meta[key])))
    if meta.get("events"):
        rows.append("<b>events</b>: %d" % meta["events"])
    return "<br>".join(rows)


def nexus_in(folder):
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith(SUFFIXES))


# ------------------------------------------------------------ file list --
class TwoLineDelegate(QtWidgets.QStyledItemDelegate):
    """The file name in bold, the metadata line below it, smaller."""

    def sizeHint(self, option, index):
        size = super().sizeHint(option, index)
        if index.column() == 0 and index.data(QtCore.Qt.UserRole + 1):
            size.setHeight(int(option.fontMetrics.height()*2.5))
        return size

    def paint(self, painter, option, index):
        line = index.data(QtCore.Qt.UserRole + 1)
        if index.column() != 0 or not line:
            return super().paint(painter, option, index)
        opt = QtWidgets.QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        style = opt.widget.style() if opt.widget else \
            QtWidgets.QApplication.style()
        name = opt.text
        opt.text = ""
        style.drawControl(QtWidgets.QStyle.CE_ItemViewItem, opt, painter,
                          opt.widget)
        rect = style.subElementRect(QtWidgets.QStyle.SE_ItemViewItemText, opt,
                                    opt.widget)
        selected = bool(opt.state & QtWidgets.QStyle.State_Selected)
        pal = opt.palette
        painter.save()
        bold = QtGui.QFont(opt.font)
        bold.setBold(True)
        painter.setFont(bold)
        painter.setPen(pal.color(QtGui.QPalette.HighlightedText if selected
                                 else QtGui.QPalette.Text))
        half = rect.height()//2
        painter.drawText(QtCore.QRect(rect.left(), rect.top() + 1,
                                      rect.width(), half),
                         QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
                         QtGui.QFontMetrics(bold).elidedText(
                             name, QtCore.Qt.ElideMiddle, rect.width()))
        small = QtGui.QFont(opt.font)
        small.setPointSizeF(max(7.0, opt.font.pointSizeF()*0.85))
        painter.setFont(small)
        grey = pal.color(QtGui.QPalette.HighlightedText) if selected else \
            QtGui.QColor(128, 128, 128)
        painter.setPen(grey)
        painter.drawText(QtCore.QRect(rect.left(), rect.top() + half,
                                      rect.width(), half - 1),
                         QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter,
                         QtGui.QFontMetrics(small).elidedText(
                             line, QtCore.Qt.ElideRight, rect.width()))
        painter.restore()


class FileList(QtWidgets.QTreeWidget):
    """Right panel: name + metadata line + tag icon; tags remembered."""
    selected = Signal(str)

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.setHeaderLabels(["file", "tag"])
        self.setRootIsDecorated(False)
        self.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        self.setIconSize(QtCore.QSize(14, 14))
        self.header().setStretchLastSection(False)
        self.header().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.header().setSectionResizeMode(
            1, QtWidgets.QHeaderView.ResizeToContents)
        self.setItemDelegateForColumn(0, TwoLineDelegate(self))
        self.currentItemChanged.connect(self._current)
        self.setAcceptDrops(True)
        self.setDragDropMode(QtWidgets.QAbstractItemView.DropOnly)

    # tags live in QSettings ("MAGiC/nexus_window"), by absolute path
    def tags(self):
        raw = self.settings.value("tags", {}) or {}
        return dict(raw) if isinstance(raw, dict) else {}

    def tag_of(self, path):
        return self.tags().get(path, "")

    def set_tag(self, path, tag):
        tags = self.tags()
        if tag:
            tags[path] = tag
        else:
            tags.pop(path, None)
        self.settings.setValue("tags", tags)

    def add(self, paths):
        have = set(self.paths())
        first = None
        for path in paths:
            path = os.path.abspath(path)
            if path in have or not os.path.isfile(path):
                continue
            meta = file_metadata(path)
            if path not in self.tags():
                guess = guess_tag(meta)
                if guess:
                    self.set_tag(path, guess)
            item = QtWidgets.QTreeWidgetItem([os.path.basename(path), ""])
            item.setData(0, QtCore.Qt.UserRole, path)
            item.setData(0, QtCore.Qt.UserRole + 1, summary(meta))
            item.setToolTip(0, tooltip(meta))
            self.addTopLevelItem(item)
            self._show_tag(item)
            have.add(path)
            first = first or item
        self.settings.setValue("files", self.paths())
        if first is not None and self.currentItem() is None:
            self.setCurrentItem(first)

    def _show_tag(self, item):
        tag = self.tag_of(item.data(0, QtCore.Qt.UserRole))
        item.setIcon(0, tag_icon(tag))
        item.setText(1, tag)
        item.setToolTip(1, TAGS.get(tag, ("", "", tag))[2])

    def paths(self):
        return [self.topLevelItem(i).data(0, QtCore.Qt.UserRole)
                for i in range(self.topLevelItemCount())]

    def tagged(self, tag):
        return [p for p in self.paths() if self.tag_of(p) == tag]

    def remove_selected(self):
        for item in self.selectedItems():
            self.takeTopLevelItem(self.indexOfTopLevelItem(item))
        self.settings.setValue("files", self.paths())

    def refresh_selected(self):
        for item in self.selectedItems():
            meta = file_metadata(item.data(0, QtCore.Qt.UserRole))
            item.setData(0, QtCore.Qt.UserRole + 1, summary(meta))
            item.setToolTip(0, tooltip(meta))
        self.viewport().update()

    def _current(self, item, _old):
        if item is not None:
            self.selected.emit(item.data(0, QtCore.Qt.UserRole))

    def _menu(self, pos):
        items = self.selectedItems()
        if not items:
            return
        menu = QtWidgets.QMenu(self)
        sub = menu.addMenu("Tag as")
        for tag, (_, _, meaning) in TAGS.items():
            act = sub.addAction(tag_icon(tag), "%s  (%s)" % (tag, meaning))
            act.triggered.connect(lambda _=False, t=tag: self.tag_items(
                items, t))
        sub.addSeparator()
        sub.addAction("other…", lambda: self._tag_other(items))
        menu.addAction("Clear tag", lambda: self.tag_items(items, ""))
        menu.addSeparator()
        menu.addAction("Re-read metadata", self.refresh_selected)
        menu.addAction("Copy path", lambda: QtWidgets.QApplication.clipboard()
                       .setText("\n".join(i.data(0, QtCore.Qt.UserRole)
                                          for i in items)))
        menu.addAction("Remove from list", self.remove_selected)
        menu.exec_(self.viewport().mapToGlobal(pos))

    def tag_items(self, items, tag):
        if tag == "vanadium":
            # one vanadium at a time: that one file becomes --norm
            items = items[:1]
            for i in range(self.topLevelItemCount()):
                other = self.topLevelItem(i)
                path = other.data(0, QtCore.Qt.UserRole)
                if other not in items and self.tag_of(path) == "vanadium":
                    self.set_tag(path, "")
                    self._show_tag(other)
        for item in items:
            self.set_tag(item.data(0, QtCore.Qt.UserRole), tag)
            self._show_tag(item)

    def _tag_other(self, items):
        text, ok = QtWidgets.QInputDialog.getText(self, "Tag", "tag name:")
        if ok and text.strip():
            self.tag_items(items, text.strip().lower())

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = []
        for url in event.mimeData().urls():
            p = url.toLocalFile()
            if os.path.isdir(p):
                paths += nexus_in(p)
            elif p:
                paths.append(p)
        self.add(paths)


# --------------------------------------------------------------- viewer --
class NexusViewer(QtWidgets.QWidget):
    """Left panel: the HDF5 tree of one file and a preview of one item."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.path = None
        self.handle = None
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.title = QtWidgets.QLabel("<i>select a file on the right</i>")
        self.title.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        lay.addWidget(self.title)
        find = QtWidgets.QHBoxLayout()
        self.filter = QtWidgets.QLineEdit()
        self.filter.setPlaceholderText("find in the tree by name "
                                       "(e.g. rotation, chopper, event)")
        self.filter.returnPressed.connect(self.find)
        find.addWidget(self.filter, 1)
        go = QtWidgets.QPushButton("Find")
        go.clicked.connect(self.find)
        find.addWidget(go)
        lay.addLayout(find)
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["name", "NX class / dtype", "shape"])
        self.tree.setColumnWidth(0, 230)
        self.tree.setColumnWidth(1, 110)
        self.tree.itemExpanded.connect(self._expand)
        self.tree.currentItemChanged.connect(self._show)
        split.addWidget(self.tree)
        self.tabs = QtWidgets.QTabWidget()
        self.values = QtWidgets.QPlainTextEdit()
        self.values.setReadOnly(True)
        self.values.setFont(QtGui.QFontDatabase.systemFont(
            QtGui.QFontDatabase.FixedFont))
        plot = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(plot)
        pl.setContentsMargins(0, 0, 0, 0)
        self.figure = Figure(figsize=(5, 3), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        pl.addWidget(NavigationToolbar2QT(self.canvas, plot))
        pl.addWidget(self.canvas, 1)
        self.attrs = QtWidgets.QTableWidget(0, 2)
        self.attrs.setHorizontalHeaderLabels(["attribute", "value"])
        self.attrs.horizontalHeader().setStretchLastSection(True)
        self.attrs.verticalHeader().setVisible(False)
        self.tabs.addTab(self.values, "Values")
        self.tabs.addTab(plot, "Plot")
        self.tabs.addTab(self.attrs, "Attributes")
        self.instrument = nexus_tabs.InstrumentView()
        self.tabs.addTab(self.instrument, "3D")
        self.tabs.setTabToolTip(3, "3D view of the components of "
                                "NXinstrument; drawn when NXinstrument or "
                                "NXentry is selected")
        self._drawn_3d = False
        split.addWidget(self.tabs)
        split.setSizes([380, 520])
        lay.addWidget(split, 1)

    def close_file(self):
        if self.handle is not None:
            try:
                self.handle.close()
            except Exception:
                pass
        self.handle = None

    def open(self, path):
        self.close_file()
        self.tree.clear()
        self.figure.clear()
        self.canvas.draw_idle()
        self.attrs.setRowCount(0)
        self.path = path
        self.title.setText("<b>%s</b><br><small>%s</small>"
                           % (os.path.basename(path), path))
        if h5py is None:
            self.values.setPlainText("h5py is not installed in this Python")
            return
        try:
            self.handle = h5py.File(path, "r")
        except Exception as trouble:
            self.values.setPlainText("cannot open %s:\n%s" % (path, trouble))
            return
        self.instrument.set_file(self.handle)
        self._drawn_3d = False
        root = QtWidgets.QTreeWidgetItem(["/", "file", ""])
        root.setData(0, QtCore.Qt.UserRole, "/")
        self.tree.addTopLevelItem(root)
        self._fill(root)
        root.setExpanded(True)
        for i in range(root.childCount()):
            root.child(i).setExpanded(True)
        self.tree.setCurrentItem(root)

    def _fill(self, item):
        """The children of a group, made when it is first expanded."""
        if item.data(0, QtCore.Qt.UserRole + 1):
            return
        item.setData(0, QtCore.Qt.UserRole + 1, True)
        item.takeChildren()
        group = self.handle[item.data(0, QtCore.Qt.UserRole)]
        for name in group:
            try:
                obj = group[name]
            except Exception as trouble:         # e.g. a broken link
                item.addChild(QtWidgets.QTreeWidgetItem(
                    [name, "?", str(trouble)[:80]]))
                continue
            if isinstance(obj, h5py.Group):
                child = QtWidgets.QTreeWidgetItem(
                    [name, _nx_class(obj) or "group", "%d" % len(obj)])
                child.setIcon(0, self.style().standardIcon(
                    QtWidgets.QStyle.SP_DirIcon))
                if len(obj):
                    QtWidgets.QTreeWidgetItem(child, ["…"])
            else:
                child = QtWidgets.QTreeWidgetItem(
                    [name, str(obj.dtype),
                     "×".join(map(str, obj.shape)) or "scalar"])
                child.setIcon(0, self.style().standardIcon(
                    QtWidgets.QStyle.SP_FileIcon))
                if obj.size <= 1:
                    try:
                        child.setToolTip(0, _text(obj[()])[:200])
                    except Exception:
                        pass
            child.setData(0, QtCore.Qt.UserRole, obj.name)
            item.addChild(child)

    def _expand(self, item):
        if item.data(0, QtCore.Qt.UserRole):
            self._fill(item)

    def find(self):
        """Open the tree down to every item whose name contains the text."""
        text = self.filter.text().strip().lower()
        if not text or self.handle is None:
            return
        found = []

        def visit(name, _obj):
            if text in name.lower().split("/")[-1]:
                found.append(name)
        self.handle.visititems(visit)
        if not found:
            self.values.setPlainText("nothing named like '%s'" % text)
            self.tabs.setCurrentIndex(0)
            return
        first = None
        for full in found[:200]:
            item = self.tree.topLevelItem(0)
            for part in full.split("/"):
                self._fill(item)
                item.setExpanded(True)
                nxt = next((item.child(i) for i in range(item.childCount())
                            if item.child(i).text(0) == part), None)
                if nxt is None:
                    break
                item = nxt
            first = first or item
        self.tree.setCurrentItem(first)
        self.values.setPlainText("%d items named like '%s':\n/%s" % (
            len(found), text, "\n/".join(found[:200])))
        self.tabs.setCurrentIndex(0)

    # ------------------------------------------------------- preview --
    def _show(self, item, _old=None):
        if item is None or self.handle is None:
            return
        full = item.data(0, QtCore.Qt.UserRole)
        if not full:
            return
        try:
            obj = self.handle[full]
        except Exception as trouble:
            self.values.setPlainText(str(trouble))
            return
        self.attrs.setRowCount(0)
        for key, value in obj.attrs.items():
            r = self.attrs.rowCount()
            self.attrs.insertRow(r)
            self.attrs.setItem(r, 0, QtWidgets.QTableWidgetItem(key))
            self.attrs.setItem(r, 1, QtWidgets.QTableWidgetItem(
                _text(value)[:500]))
        self.figure.clear()
        if isinstance(obj, h5py.Group):
            self._group(obj)
        else:
            self._dataset(obj)
        self.canvas.draw_idle()

    def _group(self, group):
        cls = _nx_class(group)
        lines = ["%s   %s" % (group.name, cls), ""]
        for name in group:
            try:
                o = group[name]
            except Exception:
                lines.append("  %-32s (broken link)" % name)
                continue
            if isinstance(o, h5py.Group):
                lines.append("  %-32s %s/" % (name, _nx_class(o)))
                continue
            v = ""
            if o.size <= 4:
                try:
                    v = " = " + _text(o[()])[:80]
                except Exception:
                    pass
            lines.append("  %-32s %s %s%s" % (name, o.dtype, o.shape or "", v))
        plotted = False
        if cls == "NXlog" and "value" in group:
            plotted = self._plot_log(group)
        elif cls == "NXevent_data":
            plotted = self._plot_events(group, lines)
        elif cls == "NXdetector" and isinstance(group.get("data"), h5py.Group):
            plotted = self._plot_events(group["data"], lines)
        self.values.setPlainText("\n".join(lines))
        if cls == "NXinstrument":
            if not self._drawn_3d:
                self.instrument.draw()
                self._drawn_3d = True
            self.tabs.setCurrentWidget(self.instrument)
            return
        self.tabs.setCurrentIndex(1 if plotted else 0)

    def _plot_log(self, group):
        try:
            v = np.asarray(group["value"][()]).ravel()
            if v.dtype.kind not in "fiub" or v.size == 0:
                return False
            t = np.asarray(group["time"][()], dtype=float).ravel() \
                if "time" in group else np.arange(len(v), dtype=float)
            unit = _text(group["time"].attrs.get("units", b"")) \
                if "time" in group else ""
            if len(t) > 1 and unit == "ns":
                t, unit = (t - t[0])*1e-9, "s from the first entry"
            ax = self.figure.add_subplot(111)
            n = min(len(t), len(v))
            ax.step(t[:n], v[:n], where="post", marker=".")
            ax.set_xlabel("time (%s)" % unit if unit else "index")
            vu = _text(group["value"].attrs.get("units", b""))
            ax.set_ylabel(group.name.split("/")[-1] + (" (%s)" % vu
                                                       if vu else ""))
            ax.set_title(group.name, fontsize=9)
            return True
        except Exception:
            return False

    def _plot_events(self, group, lines):
        if "event_time_offset" not in group:
            return False
        tof = group["event_time_offset"]
        n = tof.shape[0] if tof.shape else 0
        if not n:
            lines.append("\n(no events)")
            return False
        pick = slice(0, min(n, MAX_READ))
        t = np.asarray(tof[pick], dtype=float)
        unit = _text(tof.attrs.get("units", b""))
        if unit == "ns":
            t, unit = t*1e-3, "µs"
        w = np.asarray(group["event_weight"][pick], dtype=float) \
            if "event_weight" in group else None
        rows = 2 if "event_id" in group else 1
        ax = self.figure.add_subplot(rows, 1, 1)
        ax.hist(t, bins=300, weights=w, histtype="step")
        ax.set_xlabel("event_time_offset (%s)" % unit)
        ax.set_ylabel("events" + (" (weighted)" if w is not None else ""))
        ax.set_title("%s: %d events%s" % (
            group.name, n, "" if n <= MAX_READ else
            " (first %d shown)" % MAX_READ), fontsize=9)
        if rows == 2:
            ids = np.asarray(group["event_id"][pick])
            ax2 = self.figure.add_subplot(2, 1, 2)
            ax2.hist(ids, bins=500, weights=w, histtype="step", color="C1")
            ax2.set_xlabel("event_id (detector)")
            ax2.set_ylabel("events")
            lines.append("\nevent_id: %d .. %d, %d distinct"
                         % (ids.min(), ids.max(), len(np.unique(ids))))
        if w is not None:
            lines.append("event_weight: sum %.6g, mean %.4g"
                         % (w.sum(), w.mean()))
        return True

    def _dataset(self, ds):
        lines = ["%s   %s %s" % (ds.name, ds.dtype, ds.shape or "scalar")]
        unit = _text(ds.attrs.get("units", b""))
        if unit:
            lines.append("units: %s" % unit)
        try:
            if ds.ndim and ds.size > MAX_READ:
                edge = max(1, int(MAX_READ ** (1.0/ds.ndim)))
                data = ds[tuple(slice(0, edge) for _ in range(ds.ndim))]
                lines.append("(large: only the first part is read)")
            else:
                data = ds[()]
        except Exception as trouble:
            self.values.setPlainText("\n".join(lines + [str(trouble)]))
            self.tabs.setCurrentIndex(0)
            return
        arr = np.asarray(data)
        lines.append("")
        if arr.dtype.kind in "SOUV" or arr.ndim == 0:
            lines += [_text(arr)] if arr.ndim == 0 else \
                [_text(x) for x in arr.ravel()[:500]]
            self.values.setPlainText("\n".join(lines))
            self.tabs.setCurrentIndex(0)
            return
        if arr.dtype.kind in "fiub" and arr.size:
            finite = arr[np.isfinite(arr)] if arr.dtype.kind == "f" else arr
            if finite.size:
                lines.append("min %g  max %g  mean %g  sum %g" % (
                    finite.min(), finite.max(), finite.mean(), finite.sum()))
        with np.printoptions(threshold=2000, linewidth=110):
            lines.append(str(arr if arr.size <= 20000 else arr.ravel()[:20000]))
        self.values.setPlainText("\n".join(lines))
        if arr.dtype.kind not in "fiub" or arr.size < 2:
            self.tabs.setCurrentIndex(0)
            return
        ax = self.figure.add_subplot(111)
        if arr.ndim == 1:
            ax.plot(arr, ".-" if arr.size <= 500 else "-", lw=0.7, ms=3)
            ax.set_xlabel("index")
            ax.set_ylabel(ds.name.split("/")[-1] + (" (%s)" % unit
                                                    if unit else ""))
        elif arr.ndim == 2 and arr.shape[1] <= 4:
            for j in range(arr.shape[1]):
                ax.plot(arr[:, j], label="column %d" % j)
            ax.legend(fontsize=8)
        else:
            img = arr.reshape(arr.shape[0], -1).astype(float)
            im = ax.imshow(img, aspect="auto", origin="lower",
                           interpolation="nearest")
            self.figure.colorbar(im, ax=ax)
        ax.set_title(ds.name, fontsize=9)
        self.tabs.setCurrentIndex(1 if arr.size > SMALL else 0)


# --------------------------------------------------------------- window --
class NexusWindow(QtWidgets.QMainWindow):
    def __init__(self, demo=False, workflow=None):
        super().__init__()
        self.demo = demo
        self.workflow = workflow
        self.reduction = None
        self.converter = None
        self.launch_directory = engine_module.normalize_workdir(os.getcwd())
        self.settings = QtCore.QSettings("MAGiC", "nexus_window")
        self.ui_settings = QtCore.QSettings("MAGiC", "mantid_gui")
        self.setWindowTitle("MAGiC — NeXus files")
        icon = os.path.join(HERE, "icons", "MAGiC_NeXus.png")
        if os.path.exists(icon):
            self.setWindowIcon(QtGui.QIcon(icon))
        self.resize(1500, 900)

        self.viewer = NexusViewer()
        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(QtWidgets.QLabel(
            "<b>NeXus files</b>  (right click: tag, e.g. vanadium)"))
        self.files = FileList(self.settings)
        self.files.selected.connect(self._select)
        rl.addWidget(self.files, 1)
        row = QtWidgets.QHBoxLayout()
        for text, slot in (("Add NeXus files…", self.add_files),
                           ("Remove", self.files.remove_selected)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        rl.addLayout(row)
        legend = "  ".join("<span style='color:%s'>●</span> %s" % (c, t)
                           for t, (_, c, _) in TAGS.items())
        hint = QtWidgets.QLabel("<small>%s</small>" % legend)
        hint.setWordWrap(True)
        rl.addWidget(hint)

        self.detectors = nexus_tabs.DetectorsTab()
        self.monitors = nexus_tabs.MonitorsTab()
        self.left = QtWidgets.QTabWidget()
        self.left.addTab(self.viewer, "NeXus Viewer")
        self.left.addTab(self.detectors, "Detectors")
        self.left.addTab(self.monitors, "Monitors")
        self.left.currentChanged.connect(self._tab_shown)
        split = QtWidgets.QSplitter()
        split.addWidget(self.left)
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        split.setSizes([1100, 400])
        self.setCentralWidget(split)
        self._menus()
        self.statusBar().showMessage(
            "h5py is missing: files cannot be read" if h5py is None
            else "ready")
        saved = self.settings.value("files", []) or []
        if isinstance(saved, str):
            saved = [saved]
        self.files.add([p for p in saved if os.path.exists(p)])

    def _menus(self):
        bar = self.menuBar()
        f = bar.addMenu("&File")
        f.addAction("Add NeXus files…", self.add_files,
                    QtGui.QKeySequence.Open)
        f.addAction("Remove selected", self.files.remove_selected)
        f.addSeparator()
        f.addAction("Set Working Directory…",
                    self.choose_working_directory)
        f.addSeparator()
        f.addAction("Quit", self.close, QtGui.QKeySequence.Quit)
        w = bar.addMenu("&Windows")
        w.addAction("Data reduction (magic_workflow steps)…",
                    self.open_reduction, QtGui.QKeySequence("Ctrl+R"))
        w.addAction("McStas → NeXus converter…", self.open_converter,
                    QtGui.QKeySequence("Ctrl+M"))
        w.addSeparator()
        w.addAction("Send the files to the reduction window",
                    lambda: self.open_reduction(send=True))
        h = bar.addMenu("&Help")
        h.addAction("About", lambda: QtWidgets.QMessageBox.information(
            self, "MAGiC", __doc__))

    def add_files(self):
        start = self.settings.value("last_dir", self.launch_directory)
        start = engine_module.normalize_workdir(start, self.launch_directory)
        if not os.path.isdir(start):
            start = self.launch_directory
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Add NeXus files", start, NEXUS)
        if paths:
            self.settings.setValue("last_dir", os.path.dirname(paths[0]))
            self._busy(lambda: self.files.add(paths))

    def working_directory(self):
        path = self.ui_settings.value(
            "working_directory", self.launch_directory)
        return engine_module.normalize_workdir(path, self.launch_directory)

    def choose_working_directory(self):
        if self.reduction is not None and self.reduction._running:
            QtWidgets.QMessageBox.information(
                self, "Workflow running",
                "Wait for the current workflow step to finish.")
            return
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose working directory", self.working_directory())
        if path:
            path = engine_module.normalize_workdir(path, self.launch_directory)
            self.ui_settings.setValue("working_directory", path)
            if self.reduction is not None:
                self.reduction.set_working_directory(path)
            self.statusBar().showMessage("Working directory: %s" % path, 10000)

    def _busy(self, job):
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            job()
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def _select(self, path):
        self._busy(lambda: self.viewer.open(path))
        self.detectors.set_file(self.viewer.handle, path)
        self.monitors.set_file(self.viewer.handle)
        self._tab_shown()
        tag = self.files.tag_of(path)
        self.statusBar().showMessage(path + ("   [%s]" % tag if tag else ""))

    def _tab_shown(self, _index=None):
        """Detectors and Monitors read the file only when they are shown."""
        tab = self.left.currentWidget()
        if tab in (self.detectors, self.monitors):
            tab.show_if_needed()

    # ------------------------------------------------- other windows --
    def open_reduction(self, send=False):
        """The reduction window of before, unchanged; the files are handed
        over the first time (vanadium tag -> V; background, calibration and
        bad are left out), and again from the menu."""
        if self.reduction is None:
            import mantid_gui as reduction_gui
            try:
                if self.demo:
                    import fake_engine
                    eng = fake_engine.FakeEngine()
                else:
                    import engine as engine_module
                    eng = engine_module.Engine(self.workflow)
            except Exception as trouble:
                QtWidgets.QMessageBox.warning(
                    self, "Data reduction",
                    "The reduction needs Mantid's Python:\n%s" % trouble)
                return
            self.reduction = reduction_gui.MainWindow(eng)
            send = True
        if send:
            vanadium = self.files.tagged("vanadium")[:1]
            skip = {"vanadium", "bad", "background", "calibration"}
            runs = [p for p in self.files.paths()
                    if self.files.tag_of(p) not in skip]
            table = self.reduction.files
            table.add(runs + vanadium)
            if vanadium:
                for r in range(table.rowCount()):
                    path = table.item(r, 1).data(QtCore.Qt.UserRole)
                    table.cellWidget(r, 0).setChecked(path == vanadium[0])
        self.reduction.show()
        self.reduction.raise_()
        self.reduction.activateWindow()

    def open_converter(self):
        import convert_window
        if self.converter is None:
            self.converter = convert_window.ConvertWindow()
        self.converter.show()
        self.converter.raise_()
        self.converter.activateWindow()

    def closeEvent(self, event):
        self.viewer.close_file()
        self.settings.setValue("files", self.files.paths())
        for w in (self.reduction, self.converter):
            if w is not None:
                w.close()
        super().closeEvent(event)


def main(argv):
    demo = "--demo" in argv
    workflow = argv[argv.index("--workflow") + 1] \
        if "--workflow" in argv else None
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(argv)
    icon = os.path.join(HERE, "icons", "MAGiC_NeXus.png")
    if os.path.exists(icon):
        app.setWindowIcon(QtGui.QIcon(icon))
    window = NexusWindow(demo=demo, workflow=workflow)
    window.show()
    window.files.add([a for a in argv[1:] if os.path.isfile(a)
                      and a.lower().endswith(SUFFIXES)])
    if "--reduction" in argv:
        window.open_reduction()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
