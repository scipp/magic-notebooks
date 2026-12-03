"""A small 3D scene for the viewer: points (coloured), lines, labels.

OpenGL through pyqtgraph.opengl when pyqtgraph and PyOpenGL are installed
(fast: a million points turn smoothly); otherwise matplotlib's mplot3d, which
needs no OpenGL but draws at most MPL_POINTS points (a random subset).

    scene = Scene3D()
    scene.clear()
    scene.points(xyz, values=None, color=(r,g,b,a), size=3, cmap="viridis",
                 log=False)
    scene.line(xyz, color=(r,g,b,a), width=1)
    scene.label(xyz, text, color=(r,g,b,a))
    scene.show_all()            # camera on everything drawn
"""
import numpy as np

from qt_compat import QtWidgets

try:
    import pyqtgraph as pg
    import pyqtgraph.opengl as gl
    import OpenGL.GL  # noqa: F401   (pyqtgraph.opengl needs it)
    BACKEND = "opengl"
except Exception:                      # ImportError, or no OpenGL at all
    pg = gl = None
    BACKEND = "matplotlib"

MPL_POINTS = 40_000

# coordinates: NeXus/McStas have z along the beam and y up; the scene shows
# the beam along +x of the screen and y up, so (x, y, z) -> (z, x, y)


def _swap(xyz):
    xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
    return np.column_stack([xyz[:, 2], xyz[:, 0], xyz[:, 1]])


def colours(values, cmap="viridis", log=False, vmin=None, vmax=None):
    from matplotlib import colormaps
    v = np.asarray(values, dtype=float)
    if log:
        v = np.log10(np.maximum(v, 1e-12))
    lo = np.nanmin(v) if vmin is None else vmin
    hi = np.nanmax(v) if vmax is None else vmax
    scaled = (v - lo)/max(hi - lo, 1e-12)
    return colormaps[cmap](np.clip(scaled, 0, 1))


class Scene3D(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self._extent = []
        if BACKEND == "opengl":
            self.view = gl.GLViewWidget()
            self.view.setBackgroundColor((20, 22, 28))
            lay.addWidget(self.view, 1)
            self._items = []
        else:
            from matplotlib.backends.backend_qtagg import (
                FigureCanvasQTAgg, NavigationToolbar2QT)
            from matplotlib.figure import Figure
            self.figure = Figure(figsize=(5, 4), tight_layout=True)
            self.canvas = FigureCanvasQTAgg(self.figure)
            lay.addWidget(NavigationToolbar2QT(self.canvas, self))
            lay.addWidget(self.canvas, 1)
            note = QtWidgets.QLabel(
                "<small>matplotlib 3D (no OpenGL): install pyqtgraph and "
                "PyOpenGL for a fast OpenGL view. Drag to turn.</small>")
            note.setWordWrap(True)
            lay.addWidget(note)
            self.ax = None
        self.clear()

    # ----------------------------------------------------------------
    def clear(self):
        self._extent = []
        if BACKEND == "opengl":
            for item in self._items:
                self.view.removeItem(item)
            self._items = []
            grid = gl.GLGridItem()
            grid.setSize(4, 4)
            grid.setSpacing(0.5, 0.5)
            self.view.addItem(grid)
            self._items.append(grid)
        else:
            self.figure.clear()
            self.ax = self.figure.add_subplot(111, projection="3d")
            self.ax.set_xlabel("z (beam, m)")
            self.ax.set_ylabel("x (m)")
            self.ax.set_zlabel("y (up, m)")

    def points(self, xyz, values=None, color=(0.6, 0.8, 1.0, 0.8), size=3.0,
               cmap="viridis", log=False, vmin=None, vmax=None, opacity=None,
               see_through=False):
        """Draw points; returns a handle for set_opacity().

        opacity (0..1), with values: the alpha of the WEAKEST point; it rises
        to 1 for the strongest, so a weak cloud can be made transparent while
        the strong peaks deep in the detector stay opaque.  The points are
        drawn weakest first.  see_through switches the depth test off, so
        nothing in front hides a strong point behind it.
        """
        p = _swap(xyz)
        if not len(p):
            return None
        self._extent.append(p)
        scaled = None
        if values is not None:
            v = np.asarray(values, dtype=float)
            order = np.argsort(v, kind="stable")
            p, v = p[order], v[order]
            rgba = colours(v, cmap, log, vmin, vmax)
            w = np.log10(np.maximum(v, 1e-12)) if log else v
            lo = np.nanmin(w) if vmin is None else vmin
            hi = np.nanmax(w) if vmax is None else vmax
            scaled = np.clip((w - lo)/max(hi - lo, 1e-12), 0, 1)
        else:
            rgba = np.tile(np.asarray(color, dtype=float), (len(p), 1))
        handle = dict(pos=p, rgba=rgba, scaled=scaled, size=size, item=None,
                      see_through=see_through)
        if opacity is not None:
            rgba = self._alpha(handle, opacity)
        if BACKEND == "opengl":
            item = gl.GLScatterPlotItem(pos=p, color=rgba, size=size,
                                        pxMode=True)
            item.setGLOptions(self._gl_options(see_through))
            self.view.addItem(item)
            self._items.append(item)
            handle["item"] = item
        else:
            if len(p) > MPL_POINTS:
                pick = np.sort(np.random.default_rng(0).choice(
                    len(p), MPL_POINTS, replace=False))
                p, rgba = p[pick], rgba[pick]
            handle["item"] = self.ax.scatter(p[:, 0], p[:, 1], p[:, 2], c=rgba,
                                             s=size, depthshade=False,
                                             linewidths=0)
            handle["pick"] = locals().get("pick")
        return handle

    @staticmethod
    def _alpha(handle, opacity):
        rgba = handle["rgba"].copy()
        if handle["scaled"] is not None:
            rgba[:, 3] = opacity + (1.0 - opacity)*handle["scaled"]**2
        else:
            rgba[:, 3] = opacity
        return rgba

    @staticmethod
    def _gl_options(see_through):
        if not see_through:
            return "translucent"
        from OpenGL import GL
        return {GL.GL_DEPTH_TEST: False, GL.GL_BLEND: True,
                GL.GL_CULL_FACE: False,
                "glBlendFunc": (GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)}

    def set_opacity(self, handle, opacity, see_through=None):
        """Change the alpha of drawn points without reading anything again."""
        if not handle or handle.get("item") is None:
            return
        rgba = self._alpha(handle, opacity)
        if BACKEND == "opengl":
            handle["item"].setData(color=rgba)
            if see_through is not None and see_through != handle["see_through"]:
                handle["item"].setGLOptions(self._gl_options(see_through))
                handle["see_through"] = see_through
            self.view.update()
        else:
            pick = handle.get("pick")
            handle["item"].set_facecolor(rgba if pick is None else rgba[pick])
            self.canvas.draw_idle()

    def line(self, xyz, color=(1, 1, 1, 0.6), width=1.0):
        p = _swap(xyz)
        if len(p) < 2:
            return
        self._extent.append(p)
        if BACKEND == "opengl":
            item = gl.GLLinePlotItem(pos=p, color=color, width=width,
                                     antialias=True)
            self.view.addItem(item)
            self._items.append(item)
        else:
            self.ax.plot(p[:, 0], p[:, 1], p[:, 2], color=color[:3],
                         alpha=color[3] if len(color) > 3 else 1,
                         lw=width)

    def axes(self, x, y, z, ticks=None):
        """Names of the data axes x, y, z (shown as screen depth, across and
        up, as everything here: (x, y, z) -> (z, x, y)).  ticks: (positions,
        labels of x, of y, of z), for axes whose coordinates are scaled.
        matplotlib labels its axes; OpenGL has none, the caller labels."""
        if BACKEND == "opengl":
            return
        self.ax.set_xlabel(z)
        self.ax.set_ylabel(x)
        self.ax.set_zlabel(y)
        if ticks is not None:
            pos, lx, ly, lz = ticks
            self.ax.set_xticks(pos, lz)
            self.ax.set_yticks(pos, lx)
            self.ax.set_zticks(pos, ly)

    def label(self, xyz, text, color=(1, 1, 1, 1)):
        p = _swap(xyz)[0]
        if BACKEND == "opengl":
            if hasattr(gl, "GLTextItem"):
                item = gl.GLTextItem(pos=p, text=text,
                                     color=tuple(int(255*c) for c in color))
                self.view.addItem(item)
                self._items.append(item)
        else:
            self.ax.text(p[0], p[1], p[2], text, fontsize=7,
                         color=color[:3])

    def show_all(self):
        if not self._extent:
            self.draw()
            return
        p = np.vstack(self._extent)
        lo, hi = p.min(axis=0), p.max(axis=0)
        centre, size = (lo + hi)/2, float(np.max(hi - lo)) or 1.0
        if BACKEND == "opengl":
            self.view.opts["center"] = pg.Vector(*centre)
            self.view.setCameraPosition(distance=1.6*size, elevation=25,
                                        azimuth=-60)
        else:
            for setter, c in zip((self.ax.set_xlim, self.ax.set_ylim,
                                  self.ax.set_zlim), centre):
                setter(c - size/2, c + size/2)
            try:
                self.ax.set_box_aspect((1, 1, 1))
            except Exception:
                pass
        self.draw()

    def draw(self):
        if BACKEND == "opengl":
            self.view.update()
        else:
            self.canvas.draw_idle()
