"""The tabs: one picture per thing a step produces.  Plotting only."""
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, \
    NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

from qt_compat import QtCore, QtWidgets, Signal

import hkl_export

RUN_COLOURS = ["C%d" % i for i in range(10)]


class PlotTab(QtWidgets.QWidget):
    """A matplotlib figure with its toolbar, a row of controls and a note."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure = Figure(figsize=(8, 6), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.controls = QtWidgets.QHBoxLayout()
        self.note = QtWidgets.QLabel("")
        self.note.setWordWrap(True)
        self.note.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(self.controls)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.note)

    def empty(self, text):
        self.figure.clear()
        self.figure.text(0.5, 0.5, text, ha="center", va="center",
                         color="0.4", wrap=True)
        self.canvas.draw_idle()


# ------------------------------------------------------------- detector --
class _Labelled(QtWidgets.QWidget):
    """A slider with a caption and a value text beside it."""
    changed = Signal()

    def __init__(self, caption, parent=None):
        super().__init__(parent)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.value = QtWidgets.QLabel("")
        self.value.setMinimumWidth(230)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        cap = QtWidgets.QLabel(caption)
        cap.setMinimumWidth(70)
        lay.addWidget(cap)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.value)
        self.slider.valueChanged.connect(lambda *_: self.changed.emit())


def _fill_gaps(values, steps):
    """NaN pixels take the mean of their finite neighbours, `steps` times:
    the gaps between voxels get an L2, the area off the bank stays NaN."""
    out = values.copy()
    for _ in range(steps):
        empty = ~np.isfinite(out)
        if not empty.any():
            break
        padded = np.pad(out, 1, constant_values=np.nan)
        stack = np.array([padded[1 + di:padded.shape[0] - 1 + di,
                                 1 + dj:padded.shape[1] - 1 + dj]
                          for di in (-1, 0, 1) for dj in (-1, 0, 1)
                          if di or dj])
        finite = np.isfinite(stack)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(finite, stack, 0).sum(0)/finite.sum(0)
        out = np.where(empty & (finite.sum(0) > 0), mean, out)
    return out


class DetectorTab(PlotTab):
    """Laue pattern of one bank in detector angles (gamma, nu) (step 1).

    gamma = atan2(x, z): the horizontal angle from the beam, as the bank
    angle; nu = atan2(y, sqrt(x^2 + z^2)): the elevation.  Depth is lost in
    these two angles, so it is a slider of its own: one depth level (bank A:
    the voxel numbering's 32 levels; otherwise 32 shells in distance from the
    vertical axis) or all of them.

    After NeuXtalViz (23 Nov 2026): the cursor reads lambda and hkl (once the
    run has a UB), a click sums the voxels within +-ROI of that point into
    I(lambda), and the reflections the UB predicts in the TOF window can be
    drawn on the picture.
    """
    roi_wanted = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.data = None
        self.context = None
        self.profile = None
        self._index = None
        self._roi = None
        self._ax = None
        self._pixel_l2 = None
        self.bank = QtWidgets.QComboBox()
        self.bank.currentIndexChanged.connect(self._bank_changed)
        self.log = QtWidgets.QCheckBox("log scale")
        self.log.setChecked(True)
        self.log.toggled.connect(self.draw)
        self.pixel = QtWidgets.QDoubleSpinBox()
        self.pixel.setRange(0.05, 5.0)
        self.pixel.setSingleStep(0.05)
        self.pixel.setValue(0.5)
        self.pixel.setSuffix(" °")
        self.pixel.setToolTip("size of a picture pixel in gamma and nu")
        self.pixel.valueChanged.connect(self._rebin)
        self.width = QtWidgets.QDoubleSpinBox()
        self.width.setRange(1.0, 1.0e6)
        self.width.setDecimals(0)
        self.width.setSuffix(" µs")
        self.width.setToolTip("width of the TOF window; the slider moves it "
                              "from TOF min to TOF max")
        self.width.valueChanged.connect(self._width_changed)
        self.all_depth = QtWidgets.QCheckBox("all depths")
        self.all_depth.setChecked(True)
        self.all_depth.toggled.connect(self.draw)
        self.roi = QtWidgets.QDoubleSpinBox()
        self.roi.setRange(0.1, 20.0)
        self.roi.setSingleStep(0.1)
        self.roi.setValue(1.0)
        self.roi.setPrefix("± ")
        self.roi.setSuffix(" °")
        self.roi.setToolTip("half-width in gamma and nu of the box a click "
                            "sums into I(λ)")
        self.predicted = QtWidgets.QCheckBox("predicted hkl")
        self.predicted.setToolTip("circles: reflections of the run's UB whose "
                                  "TOF falls in the window (steps 6-7)")
        self.predicted.toggled.connect(self.draw)
        self.found = QtWidgets.QCheckBox("found peaks")
        self.found.setChecked(True)
        self.found.setToolTip("crosses: the peaks step 4 found in (γ, ν, "
                              "TOF) whose TOF falls in the window "
                              "(--peak-space detector)")
        self.found.toggled.connect(self.draw)
        for w in (QtWidgets.QLabel("bank"), self.bank, self.log,
                  QtWidgets.QLabel("pixel"), self.pixel,
                  QtWidgets.QLabel("TOF width"), self.width, self.all_depth,
                  QtWidgets.QLabel("ROI"), self.roi, self.predicted,
                  self.found):
            self.controls.addWidget(w)
        self.controls.addStretch(1)
        self.tof = _Labelled("TOF")
        self.tof.changed.connect(self.draw)
        self.depth = _Labelled("depth")
        self.depth.changed.connect(self._depth_moved)
        self.cursor = QtWidgets.QLabel("")
        self.cursor.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        lay = self.layout()
        lay.insertWidget(1, self.tof)
        lay.insertWidget(2, self.depth)
        lay.addWidget(self.cursor)
        self.canvas.mpl_connect("motion_notify_event", self._moved)
        self.canvas.mpl_connect("button_press_event", self._clicked)
        self.empty("Step 1 (Load) fills this view.")

    # -- data --
    def set_data(self, data):
        context = (data or {}).get("context")
        same = (self.data is not None and data is not None
                and data.get("edges") is self.data.get("edges"))
        self.context = context
        if same:
            # the same events (another step ran): keep what is on screen
            self.data = data
            self.draw()
            return
        self.data = data
        self.profile = None
        self._roi = None
        if not data:
            self.empty("No raw workspace for this run.")
            return
        edges = data["edges"]
        step = edges[1] - edges[0]
        self.bank.blockSignals(True)
        self.bank.clear()
        self.bank.addItems(["bank %s" % k.upper() for k in data["banks"]])
        self.bank.blockSignals(False)
        self.width.blockSignals(True)
        self.width.setRange(step, edges[-1] - edges[0])
        self.width.setSingleStep(step)
        self.width.setValue(edges[-1] - edges[0])
        self.width.blockSignals(False)
        self._bank_changed()

    def set_profile(self, profile):
        self.profile = profile
        self.draw()

    def _bank(self):
        if not self.data:
            return None
        key = list(self.data["banks"])[max(self.bank.currentIndex(), 0)]
        return self.data["banks"][key]

    def _bank_changed(self, *_):
        bank = self._bank()
        if bank is None:
            return
        self._index = None              # the pixels of the other bank
        self.profile = None
        self._roi = None
        self.depth.slider.blockSignals(True)
        self.depth.slider.setRange(0, len(bank["depth"]) - 1)
        self.depth.slider.setValue(0)
        self.depth.slider.blockSignals(False)
        self._width_changed()
        self._rebin()

    def _width_changed(self, *_):
        if not self.data:
            return
        edges = self.data["edges"]
        step = edges[1] - edges[0]
        n = max(1, int(round(self.width.value()/step)))
        self.tof.slider.blockSignals(True)
        self.tof.slider.setRange(0, len(edges) - 1 - n)
        self.tof.slider.blockSignals(False)
        self.draw()

    def _depth_moved(self):
        if self.all_depth.isChecked():
            self.all_depth.blockSignals(True)
            self.all_depth.setChecked(False)
            self.all_depth.blockSignals(False)
        self.draw()

    def _rebin(self, *_):
        """Which picture pixel each voxel falls in (once per bank and size)."""
        bank = self._bank()
        if bank is None:
            return
        p = self.pixel.value()
        g0, g1 = bank["gamma"].min() - p, bank["gamma"].max() + p
        n0, n1 = bank["nu"].min() - p, bank["nu"].max() + p
        ng = max(1, int(np.ceil((g1 - g0)/p)))
        nn = max(1, int(np.ceil((n1 - n0)/p)))
        ig = np.clip(((bank["gamma"] - g0)/p).astype(int), 0, ng - 1)
        inu = np.clip(((bank["nu"] - n0)/p).astype(int), 0, nn - 1)
        self._index = dict(flat=ig*nn + inu, shape=(ng, nn),
                           extent=[g0, g0 + ng*p, n0, n0 + nn*p],
                           origin=(g0, n0), pixel=p)
        self.draw()

    # -- geometry (display only; the numbers come from the workflow) --
    def _pick(self, bank):
        if self.all_depth.isChecked():
            return np.ones(len(bank["level"]), bool)
        return bank["level"] == self.depth.slider.value()

    def _window(self):
        edges = self.data["edges"]
        step = edges[1] - edges[0]
        n = max(1, int(round(self.width.value()/step)))
        i0 = self.tof.slider.value()
        i1 = min(i0 + n, len(edges) - 1)
        return i0, i1, edges[i0], edges[i1]

    def _pixel_of(self, gamma, nu):
        g0, n0 = self._index["origin"]
        p = self._index["pixel"]
        ng, nn = self._index["shape"]
        ig = np.floor((np.asarray(gamma) - g0)/p).astype(int)
        inu = np.floor((np.asarray(nu) - n0)/p).astype(int)
        inside = (ig >= 0) & (ig < ng) & (inu >= 0) & (inu < nn)
        return np.clip(ig, 0, ng - 1)*nn + np.clip(inu, 0, nn - 1), inside

    def _lam_at(self, l2, tof):
        c = self.context
        return c["convert"]*(tof - c["t0"])/max(c["l1"] + l2, 1e-9)

    def _hkl_at(self, gamma, nu, lam):
        """Q_lab = sign k (z - d), Q_sample = R^T Q_lab, hkl = UB^-1 Q."""
        c = self.context
        g, n = np.radians(gamma), np.radians(nu)
        direction = np.array([np.cos(n)*np.sin(g), np.sin(n),
                              np.cos(n)*np.cos(g)])
        k = 2*np.pi/lam
        q_lab = c["sign"]*k*(np.array([0.0, 0.0, 1.0]) - direction)
        q_sample = c["R"].T @ q_lab
        return np.linalg.solve(c["ub"], q_sample), 2*np.pi/np.linalg.norm(
            q_sample)

    def _predicted_spots(self, bank):
        """gamma, nu, lambda, TOF and hkl of the predicted reflections."""
        c = self.context
        if not c or c.get("ub") is None or not len(c.get("pred_q", [])):
            return None
        u = c["sign"]*(c["R"] @ np.asarray(c["pred_q"]).T).T   # k(z - d)
        up = u[:, 2] > 1e-9
        u, hkl = u[up], np.asarray(c["pred_hkl"])[up]
        k = (u*u).sum(axis=1)/(2*u[:, 2])
        d = np.column_stack([-u[:, 0]/k, -u[:, 1]/k, 1 - u[:, 2]/k])
        gamma = np.degrees(np.arctan2(d[:, 0], d[:, 2]))
        nu = np.degrees(np.arctan2(d[:, 1], np.hypot(d[:, 0], d[:, 2])))
        lam = 2*np.pi/k
        flat, inside = self._pixel_of(gamma, nu)
        l2 = np.where(inside, self._pixel_l2[flat], np.nan)
        hit = inside & np.isfinite(l2)
        tof = c["t0"] + lam*(c["l1"] + l2)/c["convert"]
        return dict(gamma=gamma[hit], nu=nu[hit], lam=lam[hit],
                    tof=tof[hit], hkl=hkl[hit])

    # -- mouse --
    def _moved(self, event):
        if event.inaxes is not self._ax or self.data is None \
                or event.xdata is None:
            return
        gamma, nu = float(event.xdata), float(event.ydata)
        text = "γ = %.2f°  ν = %.2f°" % (gamma, nu)
        c = self.context
        if c and self._pixel_l2 is not None:
            flat, inside = self._pixel_of(gamma, nu)
            l2 = self._pixel_l2[flat] if inside else np.nan
            if np.isfinite(l2):
                _, _, t0, t1 = self._window()
                lam = self._lam_at(l2, 0.5*(t0 + t1))
                text += "   λ = %.3f Å at the window centre (L2 %.3f m)" % (
                    lam, l2)
                if c.get("ub") is not None and lam > 0:
                    hkl, d = self._hkl_at(gamma, nu, lam)
                    near = np.rint(hkl)
                    text += "   hkl = (%.2f %.2f %.2f), nearest %d %d %d   d = %.3f Å" \
                        % (tuple(hkl) + tuple(int(v) for v in near) + (d,))
                elif c.get("ub") is None:
                    text += "   (hkl after step 6)"
        self.cursor.setText(text)

    def _clicked(self, event):
        if event.inaxes is not self._ax or event.button != 1 \
                or event.xdata is None or self.toolbar.mode:
            return
        bank = self._bank()
        if bank is None:
            return
        gamma, nu, half = float(event.xdata), float(event.ydata), \
            self.roi.value()
        inside = self._pick(bank) & (np.abs(bank["gamma"] - gamma) <= half) \
            & (np.abs(bank["nu"] - nu) <= half)
        if not inside.any():
            self.note.setText("no voxel within ±%.1f° of γ = %.2f, ν = %.2f"
                              % (half, gamma, nu))
            return
        self._roi = (gamma, nu, half)
        self.profile = dict(pending=True)
        self.draw()
        self.roi_wanted.emit(dict(rows=np.asarray(bank["rows"])[inside],
                                  gamma=gamma, nu=nu, half=half))

    # -- picture --
    def draw(self, *_):
        bank = self._bank()
        if bank is None or self._index is None:
            return
        edges = self.data["edges"]
        i0, i1, t_lo, t_hi = self._window()
        self.tof.value.setText("%.0f – %.0f µs" % (t_lo, t_hi))
        level = self.depth.slider.value()
        pick = self._pick(bank)
        if self.all_depth.isChecked():
            self.depth.value.setText("all levels")
        else:
            self.depth.value.setText("level %d, ρ = %.3f m" % (
                level, bank["depth"][level]))
        size = int(np.prod(self._index["shape"]))
        per_voxel = bank["counts"][:, i0:i1].sum(axis=1)
        image = np.bincount(self._index["flat"][pick],
                            weights=per_voxel[pick], minlength=size)
        image = image.reshape(self._index["shape"]).T
        hits = np.bincount(self._index["flat"][pick], minlength=size)
        covered = hits.reshape(self._index["shape"]).T > 0
        if "l2" in bank:
            total = np.bincount(self._index["flat"][pick],
                                weights=bank["l2"][pick], minlength=size)
            with np.errstate(invalid="ignore", divide="ignore"):
                l2map = np.where(hits > 0, total/hits, np.nan)
            self._pixel_l2 = _fill_gaps(l2map.reshape(self._index["shape"]),
                                        2).ravel()
        else:
            self._pixel_l2 = None
        self.figure.clear()
        grid = self.figure.add_gridspec(2, 2, height_ratios=[5, 1.6])
        ax = self.figure.add_subplot(grid[0, :])
        self._ax = ax
        shown = np.where(covered, image, np.nan)
        positive = shown[np.isfinite(shown) & (shown > 0)]
        if self.log.isChecked() and len(positive):
            norm = LogNorm(vmin=max(positive.min(), 0.5), vmax=positive.max())
            shown = np.where(shown > 0, shown, np.nan)
        else:
            norm = None
        art = ax.imshow(shown, origin="lower", extent=self._index["extent"],
                        aspect="equal", cmap="viridis", norm=norm,
                        interpolation="nearest")
        ax.set_facecolor("0.85")
        ax.set_xlabel("γ (deg)")
        ax.set_ylabel("ν (deg)")
        ax.set_title("%s   TOF %.0f – %.0f µs   %s" % (
            self.bank.currentText(), t_lo, t_hi, self.depth.value.text()))
        self.figure.colorbar(art, ax=ax, label="counts", shrink=0.8)
        lines = ["%d voxels shown, %d events in the window; grey = no voxel "
                 "at that angle" % (int(pick.sum()),
                                    int(per_voxel[pick].sum()))]
        spots = None
        if self.predicted.isChecked() and self._pixel_l2 is not None:
            spots = self._predicted_spots(bank)
            if spots is None:
                lines.append("predicted hkl: no UB for this run yet "
                             "(steps 6-7)")
            else:
                now = (spots["tof"] >= t_lo) & (spots["tof"] <= t_hi)
                ax.scatter(spots["gamma"][now], spots["nu"][now], s=60,
                           facecolors="none", edgecolors="r", lw=0.8)
                if now.sum() <= 40:
                    for g, n, hkl in zip(spots["gamma"][now],
                                         spots["nu"][now], spots["hkl"][now]):
                        ax.annotate("%d %d %d" % tuple(int(v) for v in hkl),
                                    (g, n), xytext=(4, 4),
                                    textcoords="offset points", fontsize=7,
                                    color="r")
                lines.append("%d predicted reflections in this TOF window "
                             "(red; TOF from the mean L2 of the pixel)"
                             % int(now.sum()))
        found = (self.context or {}).get("found")
        if self.found.isChecked() and found is not None:
            now = (found["tof"] >= t_lo) & (found["tof"] <= t_hi)
            ax.scatter(found["gamma"][now], found["nu"][now], s=40,
                       marker="+", c="w", lw=0.9)
            lines.append("%d of %d found peaks in this TOF window (white +)"
                         % (int(now.sum()), len(found["tof"])))
        if self._roi:
            g, n, half = self._roi
            ax.add_patch(Rectangle((g - half, n - half), 2*half, 2*half,
                                   fill=False, ec="w", lw=1.0, ls="--"))
        spec = self.figure.add_subplot(grid[1, 0])
        total = bank["counts"][pick].sum(axis=0)
        spec.stairs(total, edges, color="k")
        spec.axvspan(t_lo, t_hi, color="C1", alpha=0.35)
        spec.set_xlabel("TOF (µs)")
        spec.set_ylabel("events")
        if self.log.isChecked() and (total > 0).any():
            spec.set_yscale("log")
        self._draw_profile(self.figure.add_subplot(grid[1, 1]), bank, spots)
        self.canvas.draw_idle()
        self.note.setText("\n".join(lines))

    def _draw_profile(self, ax, bank, spots):
        ax.set_xlabel("λ (Å)")
        ax.set_ylabel("events in ROI")
        p = self.profile
        if not self._roi or not p:
            ax.text(0.5, 0.5, "click the picture: I(λ) of the voxels\n"
                    "within ± ROI of that point", ha="center", va="center",
                    color="0.4", transform=ax.transAxes, fontsize=8)
            return
        g, n, half = self._roi
        if p.get("pending"):
            ax.text(0.5, 0.5, "summing the ROI…", ha="center", va="center",
                    color="0.4", transform=ax.transAxes)
            return
        ax.stairs(p["counts"], p["edges"], color="k")
        band = p.get("band")
        if band:
            ax.axvspan(band[0], band[1], color="C2", alpha=0.12)
        if self.log.isChecked() and (np.asarray(p["counts"]) > 0).any():
            ax.set_yscale("log")
        ax.set_title("γ %.2f, ν %.2f, ±%.1f°: %d voxels, %d events"
                     % (g, n, half, p.get("voxels", 0), p.get("events", 0)),
                     fontsize=8)
        if spots is None and self.context and self.context.get("ub") is not None \
                and self._pixel_l2 is not None:
            spots = self._predicted_spots(bank)
        if spots is not None:
            inside = (np.abs(spots["gamma"] - g) <= half) & \
                (np.abs(spots["nu"] - n) <= half)
            for lam, hkl in list(zip(spots["lam"][inside],
                                     spots["hkl"][inside]))[:30]:
                ax.axvline(lam, color="r", lw=0.6, alpha=0.7)
                ax.text(lam, 0.95, " %d %d %d" % tuple(int(v) for v in hkl),
                        color="r", fontsize=6, rotation=90, va="top",
                        transform=ax.get_xaxis_transform())


# -------------------------------------------------------------- Q space --
class QSpaceTab(PlotTab):
    """A slice of Q_sample perpendicular to a chosen normal (steps 4, 6, 7).

    The normal is a Q_sample axis, a reciprocal-lattice direction [h k l] of
    the run's UB, or any vector in Q_sample.  The slider moves the slice
    along the normal from -box to +box; the thickness is the slab summed.
    Found peaks (FindPeaksMD + CentroidPeaksMD) and predicted nodes of the UB
    are drawn as circles: a sphere of the given radius around each, cut by
    the slice plane, so a circle is largest where the slice goes through it.
    """
    frame_wanted = Signal()
    slab_wanted = Signal()          # the slider stopped: a fine picture

    MODES = [("Qx (sample)", "q", "1 0 0"), ("Qy (sample)", "q", "0 1 0"),
             ("Qz (sample)", "q", "0 0 1"), ("[h k l] of the UB", "hkl", "0 0 1"),
             ("vector in Q_sample", "q", "1 1 0")]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.data = None
        self.mode = QtWidgets.QComboBox()
        self.mode.addItems([m[0] for m in self.MODES])
        self.mode.setCurrentIndex(2)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.vector = QtWidgets.QLineEdit("0 0 1")
        self.vector.setMaximumWidth(110)
        self.vector.setToolTip("three numbers: h k l, or a vector in Q_sample")
        self.vector.returnPressed.connect(self.frame_wanted.emit)
        self.apply = QtWidgets.QPushButton("Set normal")
        self.apply.clicked.connect(self.frame_wanted.emit)
        self.thick = QtWidgets.QDoubleSpinBox()
        self.thick.setRange(0.005, 5.0)
        self.thick.setDecimals(3)
        self.thick.setSingleStep(0.01)
        self.thick.setValue(0.10)
        self.thick.setSuffix(" Å⁻¹")
        self.thick.valueChanged.connect(self.draw)
        self.radius = QtWidgets.QDoubleSpinBox()
        self.radius.setRange(0.01, 1.0)
        self.radius.setDecimals(3)
        self.radius.setSingleStep(0.01)
        self.radius.setValue(0.10)
        self.radius.setSuffix(" Å⁻¹")
        self.radius.setToolTip("radius of the sphere drawn around a peak")
        self.radius.valueChanged.connect(self.draw)
        self.log = QtWidgets.QCheckBox("log")
        self.log.setChecked(True)
        self.log.toggled.connect(self.draw)
        self.found = QtWidgets.QCheckBox("Display found peaks")
        self.found.setChecked(True)
        self.found.toggled.connect(self.draw)
        self.pred = QtWidgets.QCheckBox("Display predicted peaks")
        self.pred.setChecked(True)
        self.pred.toggled.connect(self.draw)
        self.labels = QtWidgets.QCheckBox("hkl labels")
        self.labels.toggled.connect(self.draw)
        for w in (QtWidgets.QLabel("normal"), self.mode, self.vector,
                  self.apply, QtWidgets.QLabel("thickness"), self.thick,
                  QtWidgets.QLabel("circle r"), self.radius, self.log):
            self.controls.addWidget(w)
        self.controls.addStretch(1)
        row = QtWidgets.QHBoxLayout()
        for w in (self.found, self.pred, self.labels):
            row.addWidget(w)
        row.addStretch(1)
        self.position = _Labelled("position")
        self.position.changed.connect(self.draw)
        lay = self.layout()
        lay.insertLayout(1, row)
        lay.insertWidget(2, self.position)
        self.position.slider.setRange(0, 1000)
        self.position.slider.setValue(500)
        self.fine = None
        self.position.slider.sliderReleased.connect(self.slab_wanted.emit)
        self.thick.editingFinished.connect(self.slab_wanted.emit)
        self.empty("Step 4 (Find peaks) fills this view.  The events need "
                   "'keep MD workspaces' on.")

    def _mode_changed(self, i):
        self.vector.setText(self.MODES[i][2])
        self.vector.setEnabled(i >= 3)
        self.frame_wanted.emit()

    def frame_request(self):
        """(mode, vector) as the engine's q_frame takes them."""
        try:
            vector = [float(v) for v in self.vector.text().replace(",", " ")
                      .split()]
        except ValueError:
            vector = []
        if len(vector) != 3:
            vector = [0.0, 0.0, 1.0]
        return self.MODES[self.mode.currentIndex()][1], vector

    def set_data(self, data):
        self.data = data
        self.fine = None
        self.draw()
        if data and data.get("grid") is not None:
            self.slab_wanted.emit()

    def slab_request(self):
        """(frame, centre, thickness) of the slice now shown, or None."""
        if not self.data or self.data.get("frame") is None or \
                self.data.get("grid") is None:
            return None
        return self.data["frame"], self._offset(), self.thick.value()

    def set_fine(self, fine):
        self.fine = fine
        self.draw()

    def _fine_matches(self, here):
        f = self.fine
        return (f is not None and f["frame"] is self.data.get("frame")
                and abs(f["centre"] - here) < 1e-9
                and abs(f["thickness"] - self.thick.value()) < 1e-9)

    def _offset(self):
        box = self.data["box"]
        return -box + 2*box*self.position.slider.value()/1000.0

    def draw(self, *_):
        d = self.data
        if not d or (d.get("grid") is None and d.get("peaks") is None):
            self.empty("No Q-space data for this run yet (step 4).")
            return
        frame = d.get("frame")
        if frame is None:
            self.empty("No slicing frame: %s" % d.get("frame_error", "?"))
            return
        n, u, v = frame["n"], frame["u"], frame["v"]
        box = d["box"]
        here = self._offset()
        half = self.thick.value()/2.0
        r = self.radius.value()
        self.figure.clear()
        ax = self.figure.add_subplot(1, 1, 1)
        covered = None
        grid = d.get("grid")
        fine = self._fine_matches(here)
        if grid is not None:
            eu, ev, en = d["edges"]
            centres = 0.5*(en[1:] + en[:-1])
            take = np.abs(centres - here) <= max(half, 0.5*(en[1] - en[0]))
            coarse = grid[:, :, take].sum(axis=2).T
            # where the detector reaches in this slice: the coarse picture,
            # one bin wider, so a predicted node is not dropped for landing
            # on an empty pixel of the fine one
            reach = coarse > 0
            reach[1:] |= reach[:-1].copy()
            reach[:-1] |= reach[1:].copy()
            reach[:, 1:] |= reach[:, :-1].copy()
            reach[:, :-1] |= reach[:, 1:].copy()
            covered = reach
            self._image_edges = (eu, ev)
            if fine:
                eu, ev = self.fine["edges"]
                image = self.fine["image"]
            else:
                image = coarse
            shown = np.where(image > 0, image, np.nan)
            norm = None
            if self.log.isChecked() and (image > 0).any():
                norm = LogNorm(vmin=max(np.nanmin(shown), 1e-3),
                               vmax=np.nanmax(shown))
            art = ax.imshow(shown, origin="lower",
                            extent=[eu[0], eu[-1], ev[0], ev[-1]],
                            aspect="equal", cmap="viridis", norm=norm,
                            interpolation="nearest")
            self.figure.colorbar(art, ax=ax, label="events", shrink=0.8)
        ax.set_facecolor("0.92")

        def cut(points):
            """Circle centres and radii of the spheres the slab cuts."""
            dist = points @ n - here
            hit = np.abs(dist) <= r + half
            inside = np.maximum(r*r - np.maximum(np.abs(dist) - half, 0)**2,
                                (0.25*r)**2)
            return hit, points @ u, points @ v, np.sqrt(inside)

        def on_data(pu, pv):
            if covered is None:
                return np.ones(len(pu), bool)
            eu, ev = self._image_edges
            iu = np.clip(np.searchsorted(eu, pu) - 1, 0, covered.shape[1] - 1)
            iv = np.clip(np.searchsorted(ev, pv) - 1, 0, covered.shape[0] - 1)
            return covered[iv, iu]

        from matplotlib.patches import Circle
        text = []
        peaks = d.get("peaks")
        if self.pred.isChecked() and d.get("pred") is not None:
            hit, pu, pv, rad = cut(d["pred"])
            hit &= on_data(pu, pv)
            for x, y, rr in zip(pu[hit], pv[hit], rad[hit]):
                ax.add_patch(Circle((x, y), rr, fill=False, ec="magenta",
                                    lw=0.9, ls="--"))
            if self.labels.isChecked():
                for (h, k, l), x, y in zip(d["pred_hkl"][hit], pu[hit],
                                           pv[hit]):
                    ax.annotate("%d %d %d" % (h, k, l), (x, y), fontsize=7,
                                color="magenta", xytext=(4, 4),
                                textcoords="offset points")
            text.append("%d predicted nodes in the slab" % hit.sum())
        if self.found.isChecked() and peaks is not None and len(peaks):
            hit, pu, pv, rad = cut(peaks)
            good = d.get("good")
            good = np.ones(len(peaks), bool) if good is None else \
                np.asarray(good, bool)
            for x, y, rr, g in zip(pu[hit], pv[hit], rad[hit], good[hit]):
                ax.add_patch(Circle((x, y), rr, fill=False,
                                    ec="red" if g else "orange", lw=1.2))
            text.append("%d found peaks in the slab (red = indexed, orange "
                        "= not)" % hit.sum())
        ax.set_xlim(-box, box)
        ax.set_ylim(-box, box)
        ax.set_xlabel("u, %s (Å⁻¹)" % frame["u_name"])
        ax.set_ylabel("v = n × u (Å⁻¹)")
        what = ("[%g %g %g]" % tuple(frame["vector"]) if frame["mode"] == "hkl"
                else "Q_sample (%.3f, %.3f, %.3f)" % tuple(n))
        ax.set_title("normal %s,  slice at %.3f Å⁻¹ ± %.3f" % (what, here,
                                                              half))
        self.position.value.setText("%.3f Å⁻¹ along the normal" % here)
        self.canvas.draw_idle()
        if peaks is not None and d.get("good") is not None:
            good = np.asarray(d["good"], bool)
            line = "%d of %d peaks indexed" % (good.sum(), len(peaks))
            if d.get("ratio") is not None:
                line += ", %.1f× chance" % d["ratio"]
            if d.get("cell"):
                line += ";  cell a=%.4f b=%.4f c=%.4f  α=%.2f β=%.2f γ=%.2f" \
                    % tuple(d["cell"][:6])
            text.append(line)
        if grid is not None:
            text.append("picture: %s" % ("fine slab, %d × %d bins" %
                        self.fine["image"].shape[::-1] if fine else
                        "coarse (while moving); the fine slab follows when "
                        "the slider is released"))
        if d.get("frame_error"):
            text.append("events not binned: %s" % d["frame_error"])
        elif grid is None:
            text.append("no events: switch on 'keep MD workspaces' and run "
                        "step 4 again")
        self.note.setText("\n".join(text))


# -------------------------------------------------------- normalisation --
class NormalisationTab(PlotTab):
    """The vanadium depth model of step 8: spectrum, depth, voxel efficiency."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.empty("Step 8 (Normalisation) fills this view.")

    def set_data(self, d):
        if not d or not len(d.get("flux", [])):
            self.empty("No vanadium model (step 8, with a file marked V).")
            return
        self.figure.clear()
        flux = np.ravel(np.asarray(d["flux"], dtype=float))
        lam = np.ravel(np.asarray(d["lam"], dtype=float))
        ax = self.figure.add_subplot(1, 3, 1)
        if len(flux) == len(lam):
            ax.plot(lam, flux, "k.-")
            ax.set_xlabel("λ (Å)")
        else:
            ax.plot(flux, "k.-")
        ax.set_ylabel("Φ(λ), max = 1")
        ax.set_title("incident spectrum (vanadium)")
        k = np.ravel(np.asarray(d.get("k", []), dtype=float))
        if len(k):
            ax = self.figure.add_subplot(1, 3, 2)
            ax.plot(np.arange(len(k)), np.exp(-k), "C0.-")
            ax.set_xlabel("depth level (front = 0)")
            ax.set_ylabel("exp(-k λ) at λ = 1 Å")
            ax.set_title("transmission in front of a voxel")
        eff = np.ravel(np.asarray(d.get("efficiency", []), dtype=float))
        eff = eff[np.isfinite(eff)]
        if len(eff):
            ax = self.figure.add_subplot(1, 3, 3)
            ax.hist(eff, bins=80, color="C0")
            ax.set_xlabel("ε (voxel)")
            ax.set_ylabel("voxels")
            ax.set_title("voxel efficiency, %d voxels" % len(eff))
        self.canvas.draw_idle()
        self.note.setText("the model of magic_workflow step 8 (norm model "
                          "'depth'); the 'groups' table has no picture here")


# ---------------------------------------------------------- intensities --
AXES = {"d (Å)": 5, "λ (Å)": 6, "2θ (deg)": 7, "coverage": 8, "I": 3,
        "σ(I)": 4, "I/σ": -1, "F² (reference)": -2, "I/(kF²)": -3}


class IntensityTab(PlotTab):
    """Integrated reflections (step 9) and, with a reference, the comparison."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tags = self.rows = None
        self.reference = None
        self.reference_name = ""
        self.min_coverage = 0.6
        self.x = QtWidgets.QComboBox()
        self.y = QtWidgets.QComboBox()
        for box in (self.x, self.y):
            box.addItems(list(AXES))
            box.currentIndexChanged.connect(self.draw)
        self.x.setCurrentText("d (Å)")
        self.y.setCurrentText("I")
        self.kept = QtWidgets.QCheckBox("kept only (coverage)")
        self.kept.setChecked(True)
        self.kept.toggled.connect(self.draw)
        self.logx = QtWidgets.QCheckBox("log x")
        self.logy = QtWidgets.QCheckBox("log y")
        self.logy.setChecked(True)
        for box in (self.logx, self.logy):
            box.toggled.connect(self.draw)
        self.compare = QtWidgets.QPushButton("Load reference hkl…")
        self.compare.clicked.connect(self.load_reference)
        for w in (QtWidgets.QLabel("x"), self.x, QtWidgets.QLabel("y"),
                  self.y, self.logx, self.logy, self.kept, self.compare):
            self.controls.addWidget(w)
        self.controls.addStretch(1)
        self.empty("Step 9 (Integrate) fills this view.")

    def set_data(self, found, min_coverage=0.6):
        self.min_coverage = min_coverage
        if found is None:
            self.tags = self.rows = None
            self.empty("Nothing integrated yet (step 9).")
            return
        self.tags, self.rows = found
        self.draw()

    def load_reference(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Reference reflections (cif2hkl or SHELX)", "",
            "hkl files (*.hkl *.txt *.dat);;all files (*)")
        if path:
            self.set_reference(path)

    def set_reference(self, path):
        self.reference = hkl_export.read_reference(path)
        self.reference_name = path
        if self.reference:
            # a trend of I/(k F^2) with lambda, d or 2theta is a missing or
            # wrong correction; the right panel is I/k against F^2 itself
            self.x.setCurrentText("λ (Å)")
            self.y.setCurrentText("I/(kF²)")
            self.logx.setChecked(False)
            self.logy.setChecked(False)
        self.draw()

    def _selection(self):
        rows, tags = self.rows, self.tags
        keep = np.ones(len(rows), bool)
        if self.kept.isChecked():
            keep &= rows[:, 8] >= self.min_coverage
        return rows[keep], tags[keep]

    def _scales(self, rows, tags, f2):
        """One k per run, as check_intensities.py's R_med."""
        k = np.full(len(rows), np.nan)
        stats = {}
        for tag in np.unique(tags):
            sel = tags == tag
            good = sel & (rows[:, 3]/np.maximum(rows[:, 4], 1e-9) > 3)
            got = hkl_export.agreement(rows[good, 3], f2[good])
            if got:
                k[sel] = got["k"]
                stats[tag] = got
        return k, stats

    def _column(self, name, rows, f2, k):
        code = AXES[name]
        if code >= 0:
            return rows[:, code]
        if code == -1:
            return rows[:, 3]/np.maximum(rows[:, 4], 1e-9)
        if code == -2:
            return f2
        return rows[:, 3]/(k*f2)

    @staticmethod
    def _error(name, rows, f2, k):
        """sigma of the plotted quantity, where it has one."""
        if name == "I":
            return rows[:, 4]
        if name == "I/(kF²)":
            return rows[:, 4]/(k*f2)
        return None

    def draw(self, *_):
        if self.rows is None:
            return
        rows, tags = self._selection()
        f2 = (hkl_export.lookup(self.reference, rows[:, :3])
              if self.reference else np.full(len(rows), np.nan))
        k, stats = self._scales(rows, tags, f2) if self.reference else \
            (np.full(len(rows), np.nan), {})
        self.figure.clear()
        with_ref = bool(self.reference)
        ax = self.figure.add_subplot(1, 2 if with_ref else 1, 1)
        xn, yn = self.x.currentText(), self.y.currentText()
        x = self._column(xn, rows, f2, k)
        y = self._column(yn, rows, f2, k)
        err = self._error(yn, rows, f2, k)
        for n, tag in enumerate(np.unique(tags)):
            sel = tags == tag
            ax.errorbar(x[sel], y[sel],
                        yerr=None if err is None else err[sel], fmt="o",
                        ms=3, lw=0.7, elinewidth=0.7, capsize=0,
                        color=RUN_COLOURS[n % 10], label=tag, alpha=0.85)
        ax.set_xlabel(xn)
        ax.set_ylabel(yn)
        if self.logx.isChecked():
            ax.set_xscale("log")
        if self.logy.isChecked():
            ax.set_yscale("log")
        if len(np.unique(tags)) <= 10:
            ax.legend(fontsize=7)
        lines = ["%d reflections shown (%d runs)" % (len(rows),
                                                     len(np.unique(tags)))]
        if with_ref:
            cmp_ = self.figure.add_subplot(1, 2, 2)
            matched = np.isfinite(f2) & (f2 > 0)
            for n, tag in enumerate(np.unique(tags)):
                sel = (tags == tag) & matched & np.isfinite(k)
                cmp_.errorbar(f2[sel], rows[sel, 3]/k[sel],
                              yerr=rows[sel, 4]/k[sel], fmt="o", ms=3,
                              color=RUN_COLOURS[n % 10], lw=0.6, label=tag)
            top = np.nanmax(f2[matched]) if matched.any() else 1.0
            low = np.nanmin(f2[matched]) if matched.any() else 0.1
            cmp_.plot([low, top], [low, top], "k--", lw=0.8)
            cmp_.set_xscale("log")
            cmp_.set_yscale("log")
            cmp_.set_xlabel("F² (reference)")
            cmp_.set_ylabel("I / k")
            cmp_.set_title("against %s" % self.reference_name.split("/")[-1])
            lines.append("%d of them found in the reference" % matched.sum())
            for tag, s in stats.items():
                lines.append("%s: n=%d  k=%.4g  R(F²)=%.3f  corr=%.3f  "
                             "(k = median I/F² of the stronger half, "
                             "I/σ>3)" % (tag, s["n"], s["k"], s["r"],
                                         s["corr"]))
        self.canvas.draw_idle()
        self.note.setText("\n".join(lines))


# ------------------------------------------------- cells and completeness --
CENTRING_OF = {"P": "P", "A": "A", "B": "B", "C": "C", "I": "I", "F": "F",
               "R": "Robv"}


class StatisticsTab(QtWidgets.QWidget):
    """Two tables of the workflow's own numbers (after NeuXtalViz):

    * step 6: the conventional cells Mantid's ShowPossibleCells reads the
      lattice as; "Use this cell" puts one into the cell and centring fields
      (then Apply options and run again);
    * step 10: completeness and redundancy by shell of d.
    """
    cell_chosen = Signal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cells = []
        lay = QtWidgets.QVBoxLayout(self)
        self.cells_title = QtWidgets.QLabel("<b>Possible cells</b> "
                                            "(step 6 fills this)")
        lay.addWidget(self.cells_title)
        self.cell_table = QtWidgets.QTableWidget(0, 10)
        self.cell_table.setHorizontalHeaderLabels(
            ["form", "error", "lattice", "a (Å)", "b (Å)", "c (Å)", "α (°)",
             "β (°)", "γ (°)", "V (Å³)"])
        self.cell_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectRows)
        self.cell_table.setSelectionMode(
            QtWidgets.QAbstractItemView.SingleSelection)
        self.cell_table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers)
        self.cell_table.doubleClicked.connect(lambda *_: self._use())
        lay.addWidget(self.cell_table, 1)
        row = QtWidgets.QHBoxLayout()
        self.use = QtWidgets.QPushButton("Use this cell")
        self.use.setToolTip("puts the selected cell and its centring into the "
                            "left panel; press Apply options and run again")
        self.use.clicked.connect(self._use)
        row.addWidget(self.use)
        row.addStretch(1)
        lay.addLayout(row)
        self.comp_title = QtWidgets.QLabel("<b>Completeness</b> "
                                           "(step 10 fills this)")
        lay.addWidget(self.comp_title)
        self.comp_table = QtWidgets.QTableWidget(0, 7)
        self.comp_table.setHorizontalHeaderLabels(
            ["d (Å)", "theory", "unique", "complete (%)", "redundancy",
             "rows", "⟨I/σ⟩"])
        self.comp_table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers)
        lay.addWidget(self.comp_table, 1)
        self.note = QtWidgets.QLabel("")
        self.note.setWordWrap(True)
        lay.addWidget(self.note)

    @staticmethod
    def _fill(table, rows):
        table.setRowCount(len(rows))
        for i, values in enumerate(rows):
            for j, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(value)
                item.setTextAlignment(QtCore.Qt.AlignRight |
                                      QtCore.Qt.AlignVCenter)
                table.setItem(i, j, item)
        table.resizeColumnsToContents()

    def set_data(self, data):
        data = data or {}
        found = data.get("cells") or {}
        self.cells = list(found.get("cells") or [])
        rows = []
        for c in self.cells:
            rows.append(["%d" % c["form"], "%.4f" % c["error"],
                         "%s %s%s" % (c["lattice"], c["centring"],
                                      "  (the --cell given)"
                                      if c.get("given") else "")]
                        + ["%.4f" % v for v in c["cell"][:3]]
                        + ["%.2f" % v for v in c["cell"][3:]]
                        + ["%.1f" % c["volume"]])
        self._fill(self.cell_table, rows)
        if found:
            self.cells_title.setText(
                "<b>Possible cells</b> of run %s (Mantid ShowPossibleCells, "
                "scalar error ≤ %.2f; most symmetric first)"
                % (found.get("tag", "?"), found.get("error", 0.2)))
        self.use.setEnabled(bool(self.cells))
        comp = data.get("completeness")
        lines = []
        if comp:
            self._fill(self.comp_table, [
                [r["shell"], "%d" % r["theory"], "%d" % r["unique"],
                 "%.1f" % r["completeness"], "%.2f" % r["redundancy"],
                 "%d" % r["observed"], "%.1f" % r["isig"]]
                for r in comp["rows"]])
            self.comp_title.setText(
                "<b>Completeness</b>, all runs together: point group %s, "
                "centring %s (reflections with coverage ≥ the minimum)"
                % (comp["group"], comp["centring"]))
            if comp.get("forbidden"):
                lines.append("%d kept reflections are forbidden by the "
                             "centring and are not counted"
                             % comp["forbidden"])
        else:
            self.comp_table.setRowCount(0)
        self.note.setText("\n".join(lines))

    def _use(self):
        rows = self.cell_table.selectionModel().selectedRows()
        if not rows or not self.cells:
            return
        c = self.cells[rows[0].row()]
        text = ",".join("%.5f" % v for v in c["cell"][:3]) + "," + \
            ",".join("%.3f" % v for v in c["cell"][3:])
        self.cell_chosen.emit(text, CENTRING_OF.get(c["centring"].upper()[:1],
                                                    "P"))
