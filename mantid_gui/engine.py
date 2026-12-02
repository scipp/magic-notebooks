"""The bridge between the GUI and magic_workflow.py.

The GUI adds no physics of its own: every step is the workflow's own step
function, run with the workflow's own options, and every picture is made from
what that step left behind (its Mantid workspaces and its per-run state).
The only Mantid calls made here are for LOOKING at that state:

  * Rebin of the raw event workspace into a few TOF slices, for the detector view;
  * BinMD of the Q-space workspace (kept with "keep MD"), for the Q view;
  * PreprocessDetectorsToMD, for voxel positions, if the workflow's own table
    is no longer there;
  * ExtractSpectra + ConvertUnits + Rebin + SumSpectra of the voxels around a
    clicked point of the detector view, for its I(lambda) profile (with the
    run's own t0 and L1, as the workflow's step 3 converts).

The cell list (step 6) and the completeness table (step 10) are the
workflow's own numbers, read from SHARED.

magic_workflow.py does not know this module exists; the dependency goes one
way only, so the reduction can be changed without touching the GUI (as long as
the step names and the per-run state keys below stay).
"""
import contextlib
import importlib
import importlib.util
import io
import os
import sys

import numpy as np

STEP_NAMES = ["load", "propose", "prepare", "peaks", "resolution", "index",
              "cell", "normalise", "integrate", "save"]

STEP_TITLES = {
    "load": "1. Load files",
    "propose": "2. Propose 2θ cut and λ band",
    "prepare": "3. Prepare (cuts, goniometer)",
    "peaks": "4. Find peaks",
    "resolution": "5. Resolution function",
    "index": "6. Index (orientation)",
    "cell": "7. Refine cell and UB",
    "normalise": "8. Normalisation (vanadium)",
    "integrate": "9. Integrate reflections",
    "save": "10. Write reflections",
}

# the columns of state["rows"] in memory (the csv adds "kept" after coverage)
ROW_COLUMNS = ["h", "k", "l", "intensity", "sigma", "d", "lambda", "two_theta",
               "coverage", "detector", "raw", "norm_depth", "norm_groups"]


class _LineWriter(io.TextIOBase):
    """A stream that hands every finished line to a callback."""

    def __init__(self, callback):
        self.callback = callback
        self.buffer = ""

    def write(self, text):
        self.buffer += str(text)
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            self.callback(line.replace("\x01", ""))
        return len(text)

    def flush(self):
        if self.buffer:
            self.callback(self.buffer.replace("\x01", ""))
            self.buffer = ""


def _basis(name, vector):
    """A BinMD basis vector.  Plain floats: '%r' of a numpy 2 float is
    'np.float64(0.5)', which BinMD cannot read."""
    return "%s,A^-1,%s" % (name, ",".join("%.10g" % float(c) for c in vector))


def default_workflow_path():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(here, "..", "mantid_workflow",
                                         "data_reduction", "magic_workflow.py"))


def normalize_workdir(path, base_dir=None):
    path = os.path.expanduser(str(path or base_dir or os.getcwd()))
    if not os.path.isabs(path) and base_dir:
        path = os.path.join(base_dir, path)
    return os.path.abspath(path)


class Settings:
    """What the left panel holds; turned into the workflow's command line."""

    def __init__(self):
        self.runs = []              # sample NeXus files
        self.vanadium = None        # the one file marked for normalisation
        self.cell = ""              # "a,b,c[,al,be,ga]"; empty = search
        self.centring = "P"         # the workflow's own default
        # empty = let the workflow decide: t0 from the choppers (--t0 chopper),
        # lambda band and 2theta cut proposed by step 2 from the data
        self.t0 = ""
        self.lam = ""
        self.two_theta_min = ""
        self.unwrap = "auto"
        self.idf = ""
        self.norm_model = "depth"
        self.peak_space = "q"        # step 4: q (FindPeaksMD) or detector
        self.out = "gui_run"
        self.workdir = os.getcwd()
        self.keep_md = True
        self.extra = ""             # any other workflow option, verbatim

    def argv(self):
        args = list(self.runs)
        if self.cell.strip():
            args += ["--cell", self.cell.strip()]
        if self.centring:
            args += ["--centring", self.centring]
        if self.t0.strip():
            args += ["--t0", self.t0.strip()]
        if self.lam.strip():
            args += ["--lambda", self.lam.strip()]
        if self.two_theta_min.strip():
            args += ["--two-theta-min", self.two_theta_min.strip()]
        if self.unwrap.strip():
            args += ["--unwrap", self.unwrap.strip()]
        if self.idf.strip():
            args += ["--idf", self.idf.strip()]
        if self.peak_space and self.peak_space != "q":
            args += ["--peak-space", self.peak_space]
        if self.vanadium:
            args += ["--norm", self.vanadium]
            if self.norm_model:
                args += ["--norm-model", self.norm_model]
        args += ["--out", self.out or "gui_run"]
        if self.keep_md:
            args += ["--keep-md"]
        if self.extra.strip():
            args += self.extra.split()
        return args


class Engine:
    """magic_workflow.py, imported as a module and driven step by step."""

    def __init__(self, workflow_path=None):
        self.workflow_path = workflow_path or default_workflow_path()
        self.mw = None
        self.settings = None
        self.done = set()

    # ------------------------------------------------------------ set-up --
    def configure(self, settings, emit=print):
        """A fresh copy of the workflow with these options (all state reset)."""
        path = self.workflow_path
        if not os.path.exists(path):
            raise FileNotFoundError("magic_workflow.py not found at %s" % path)
        folder = os.path.dirname(path)
        if folder not in sys.path:
            sys.path.insert(0, folder)
        self._drop_workspaces(emit)
        spec = importlib.util.spec_from_file_location("magic_workflow_gui",
                                                      path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.mw = module
        self.settings = settings
        self.done = set()
        settings.workdir = normalize_workdir(settings.workdir)
        os.makedirs(settings.workdir, exist_ok=True)
        os.chdir(settings.workdir)
        with self._captured(emit):
            files, _ = module.parse(settings.argv())
        if files is None:
            raise ValueError("the workflow refused these options (see log)")
        emit("workflow : %s" % path)
        emit("command  : magic_workflow.py %s" % " ".join(settings.argv()))
        emit("working directory: %s" % settings.workdir)

    def _drop_workspaces(self, emit):
        """A new configuration starts from nothing: the workflow's own
        workspaces (wf_...) of the previous one are deleted."""
        if self.mw is None:
            return
        try:
            from mantid.simpleapi import DeleteWorkspace, mtd
        except ImportError:
            return
        prefix = getattr(self.mw, "PREFIX", "wf") + "_"
        old = [n for n in mtd.getObjectNames() if n.startswith(prefix)]
        for name in old:
            try:
                DeleteWorkspace(name)
            except Exception:
                pass
        if old:
            emit("deleted %d workspaces of the previous set-up" % len(old))

    @contextlib.contextmanager
    def _captured(self, emit):
        writer = _LineWriter(emit)
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = writer
        try:
            yield
        finally:
            writer.flush()
            sys.stdout, sys.stderr = old_out, old_err

    # ------------------------------------------------------------ steps --
    def run_step(self, name, emit=print, chain=False):
        """One step of the workflow; with chain=False a missing earlier step
        is run first by the workflow itself (its own `need`)."""
        if self.mw is None:
            raise RuntimeError("press Apply settings first")
        table = dict(self.mw.STEPS)
        os.chdir(self.settings.workdir)
        self.mw.CHAIN[0] = bool(chain)
        with self._captured(emit):
            result = table[name]()
        self.done.add(name)
        return result

    # ------------------------------------------------------- what is there --
    def tags(self):
        if self.mw is None:
            return []
        return [tag for tag, _, _ in self.mw.each_run()]

    def state(self, tag):
        return self.mw.RUN.get(tag, {}) if self.mw else {}

    def has(self, tag, key):
        value = self.state(tag).get(key)
        return value is not None

    # ---------------------------------------------------- detector view --
    def detector_events(self, tag, n_tof=120, chunk=65536, emit=print):
        """Every bank of the raw workspace: the angles of each voxel, its depth
        level and its counts in n_tof TOF bins (float32).

        Rebin is done on blocks of spectra (ExtractSpectra + Rebin), so the
        histogram of a full MAGiC run never exists in Mantid all at once.
        """
        from mantid.simpleapi import (DeleteWorkspace, ExtractSpectra,
                                      PreprocessDetectorsToMD, Rebin, mtd)
        state = self.state(tag)
        raw = state.get("raw")
        if not raw or raw not in mtd:
            return None
        data = mtd[raw]
        lo, hi = float(data.getTofMin()), float(data.getTofMax())
        step = (hi - lo)/float(n_tof)
        total = data.getNumberHistograms()
        counts = np.zeros((total, n_tof), dtype=np.float32)
        tmp = "__gui_tof_block"
        for start in range(0, total, chunk):
            stop = min(start + chunk, total) - 1
            ExtractSpectra(InputWorkspace=raw, OutputWorkspace=tmp,
                           StartWorkspaceIndex=start, EndWorkspaceIndex=stop)
            Rebin(InputWorkspace=tmp, OutputWorkspace=tmp,
                  Params="%.10g,%.10g,%.10g" % (lo, step, hi), PreserveEvents=False)
            y = mtd[tmp].extractY()
            counts[start:stop + 1, :y.shape[1]] = y[:, :n_tof]
            emit("   detector view: spectra %d .. %d of %d" % (start, stop,
                                                               total))
        DeleteWorkspace(tmp)
        helper = self.mw.ws(tag, "det")
        if helper not in mtd:
            PreprocessDetectorsToMD(InputWorkspace=raw, OutputWorkspace=helper)
        table = mtd[helper]
        l2 = np.array(table.column("L2"))
        tth = np.array(table.column("TwoTheta"))
        phi = np.array(table.column("Azimuthal"))
        x = l2*np.sin(tth)*np.cos(phi)
        y = l2*np.sin(tth)*np.sin(phi)
        z = l2*np.cos(tth)
        ids = np.full(total, -1, dtype=np.int64)
        for detector, index in (state.get("index_of") or {}).items():
            if 0 <= index < total:
                ids[index] = detector
        banks = state.get("banks") or {"a": np.arange(total)}
        return dict(edges=lo + step*np.arange(n_tof + 1),
                    banks={letter: self._bank_view(rows, x, y, z, ids,
                                                   counts, letter)
                           for letter, rows in sorted(banks.items())})

    def _bank_view(self, rows, x, y, z, ids, counts, letter):
        """gamma, nu (deg) and a depth level of every voxel of one bank."""
        rows = np.asarray(rows)
        x, y, z = x[rows], y[rows], z[rows]
        rho = np.hypot(x, z)                    # distance from the vertical axis
        gamma = np.degrees(np.arctan2(x, z))
        nu = np.degrees(np.arctan2(y, rho))
        shape = getattr(self.mw, "BANK_A_SHAPE", None)
        level = None
        if letter == "a" and shape is not None and (ids[rows] > 0).all():
            along, ring, levels = shape
            level = ((ids[rows] - 1)//(along*ring)).astype(int)
            if level.max() >= levels:
                level = None
        if level is None:
            # no numbering known for this bank: 32 equal shells in rho
            edges = np.linspace(rho.min(), rho.max() + 1e-9, 33)
            level = np.clip(np.searchsorted(edges, rho, "right") - 1, 0, 31)
        depth = np.array([rho[level == n].mean() if (level == n).any()
                          else np.nan for n in range(level.max() + 1)])
        return dict(gamma=gamma, nu=nu, level=level, depth=depth,
                    counts=counts[rows], rows=rows,
                    l2=np.sqrt(x*x + y*y + z*z))

    def detector_context(self, tag):
        """What the detector view needs to turn (gamma, nu, TOF) into lambda
        and hkl, and to draw the predicted reflections: the goniometer R of
        the run, its UB (Q_sample = UB hkl, with 2 pi), t0 and L1."""
        state = self.state(tag)
        if not state or self.mw is None:
            return None
        sign = 1.0
        rotation = None
        try:
            from mantid.kernel import config
            from mantid.simpleapi import mtd
            if str(config["Q.convention"]).lower().startswith("cryst"):
                sign = -1.0             # Q = kf - ki
            name = self.mw.ws(tag, "data")
            if name in mtd:
                rotation = np.array(mtd[name].run().getGoniometer().getR())
        except Exception:
            pass
        if rotation is None:
            # step 3 not run yet: the rotation log as SetGoniometer will take
            # it, a right-handed turn about +y
            w = np.radians(float(state.get("omega") or 0.0))
            rotation = np.array([[np.cos(w), 0, np.sin(w)], [0, 1, 0],
                                 [-np.sin(w), 0, np.cos(w)]])
        t0 = 0.0
        if hasattr(self.mw, "run_t0"):
            try:
                t0 = float(self.mw.run_t0(state))
            except Exception:
                t0 = 0.0
        out = dict(R=rotation, sign=sign, t0=t0,
                   l1=float(state.get("l1") or 0.0),
                   convert=float(getattr(self.mw, "_CONVERT", 3.956e-3)),
                   band=self.mw.SHARED.get("lam"), ub=None,
                   found=state.get("det_peaks"))
        ub = self._ub(tag)
        if ub is not None:
            band = out["band"] or (0.5, 3.0)
            reach = 4*np.pi/max(float(band[0]), 0.2)
            box = state.get("box")
            q_max = min(float(box), reach) if box else reach
            out["ub"] = np.asarray(ub, dtype=float)
            out["pred_q"], out["pred_hkl"] = self.predicted(out["ub"], q_max)
        return out

    def roi_profile(self, tag, rows, bins=400):
        """I(lambda) summed over these workspace indices of the raw run."""
        from mantid.simpleapi import (ChangeBinOffset, ConvertUnits,
                                      DeleteWorkspace, ExtractSpectra, Rebin,
                                      SumSpectra, mtd)
        state = self.state(tag)
        raw = state.get("raw")
        if not raw or raw not in mtd or not len(rows):
            return None
        context = self.detector_context(tag) or {}
        tmp = "__gui_roi"
        ExtractSpectra(InputWorkspace=raw, OutputWorkspace=tmp,
                       WorkspaceIndexList=[int(i) for i in rows])
        t0 = float(context.get("t0") or 0.0)
        if t0:
            ChangeBinOffset(InputWorkspace=tmp, OutputWorkspace=tmp,
                            Offset=-t0)
        ConvertUnits(InputWorkspace=tmp, OutputWorkspace=tmp,
                     Target="Wavelength", EMode="Elastic")
        events = mtd[tmp].getNumberEvents()
        if not events:
            DeleteWorkspace(tmp)
            return dict(edges=np.array([0.0, 1.0]), counts=np.zeros(1),
                        voxels=len(rows), events=0,
                        band=context.get("band"))
        lo = max(0.05, float(mtd[tmp].getTofMin()))
        hi = float(mtd[tmp].getTofMax())
        step = max((hi - lo)/bins, 1e-4)
        Rebin(InputWorkspace=tmp, OutputWorkspace=tmp,
              Params="%.10g,%.10g,%.10g" % (lo, step, hi),
              PreserveEvents=False)
        SumSpectra(InputWorkspace=tmp, OutputWorkspace=tmp)
        edges = np.array(mtd[tmp].readX(0), dtype=float)
        counts = np.array(mtd[tmp].readY(0), dtype=float)
        DeleteWorkspace(tmp)
        return dict(edges=edges, counts=counts, voxels=len(rows),
                    events=int(events), band=context.get("band"))

    # ---------------------------------------------------------- Q view --
    def q_frame(self, tag, mode, vector):
        """The slicing frame: unit normal n and in-plane u, v (sample frame).

        mode "q": vector is a direction in Q_sample;  mode "hkl": a
        reciprocal-lattice direction h a* + k b* + l c* of this run's UB.
        """
        vector = np.asarray(vector, dtype=float)
        ub = self._ub(tag)
        names = ["Qx", "Qy", "Qz"]
        if mode == "hkl":
            if ub is None:
                raise ValueError("no UB for this run yet (steps 6-7)")
            normal = ub @ vector
            pool = [ub[:, i] for i in range(3)]
            names = ["a*", "b*", "c*"]
        else:
            normal = vector
            pool = list(np.eye(3))
        size = np.linalg.norm(normal)
        if size < 1e-12:
            raise ValueError("the normal is zero")
        n = normal/size
        scores = [abs(np.dot(p/np.linalg.norm(p), n)) for p in pool]
        first = int(np.argmin(scores))
        u = pool[first] - np.dot(pool[first], n)*n
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        return dict(n=n, u=u, v=v, u_name="along %s" % names[first],
                    mode=mode, vector=vector)

    def _ub(self, tag):
        state = self.state(tag)
        ub = state.get("ub")
        return state.get("basis") if ub is None else ub

    def q_space(self, tag, frame=None, bins=(240, 241, 160)):
        """What the Q view needs: the found peaks, the predicted nodes of the
        UB, and (with the MD workspace kept) the events binned in the frame."""
        state = self.state(tag)
        q = state.get("q")
        box = float(state.get("box") or (np.abs(q).max()*1.05 if q is not None
                                         and len(q) else 10.0))
        out = dict(peaks=q, counts=state.get("counts"), good=state.get("good"),
                   hkl=state.get("hkl"), box=box, frame=frame, grid=None,
                   ratio=state.get("index_ratio"),
                   cell=self.mw.SHARED.get("cell") if self.mw else None)
        ub = self._ub(tag)
        if ub is not None:
            out["pred"], out["pred_hkl"] = self.predicted(ub, box)
        md = state.get("md")
        if frame is None or not md:
            return out
        try:
            from mantid.simpleapi import mtd
        except ImportError:
            return out
        if md not in mtd:
            return out
        tmp = "__gui_q_slab"
        try:
            grid = self._bin_frame(md, tmp, frame, box, bins)
        except Exception as trouble:
            out["frame_error"] = "BinMD: %s" % str(trouble).strip().splitlines()[-1]
            return out
        out["grid"] = grid
        out["edges"] = [np.linspace(-box, box, b + 1) for b in bins]
        return out

    def _bin_frame(self, md, tmp, frame, box, bins):
        from mantid.simpleapi import BinMD, DeleteWorkspace, mtd
        BinMD(InputWorkspace=md, OutputWorkspace=tmp, AxisAligned=False,
              BasisVector0=_basis("U", frame["u"]),
              BasisVector1=_basis("V", frame["v"]),
              BasisVector2=_basis("N", frame["n"]),
              NormalizeBasisVectors=True,
              OutputExtents=[-box, box, -box, box, -box, box],
              OutputBins=list(bins))
        grid = np.array(mtd[tmp].getSignalArray(), dtype=np.float32)
        DeleteWorkspace(tmp)
        # the three bin counts differ, so the axis order follows from the shape
        grid = np.transpose(grid, [list(grid.shape).index(b) for b in bins])
        return np.nan_to_num(grid)

    def q_slab(self, tag, frame, centre, thickness, bins=(900, 901)):
        """One slab only, finely binned (BinMD with one bin along the normal):
        what the view shows once the slider stops."""
        state = self.state(tag)
        md = state.get("md")
        from mantid.simpleapi import BinMD, DeleteWorkspace, mtd
        if not md or md not in mtd:
            return None
        box = float(state.get("box"))
        tmp = "__gui_q_fine"
        lo, hi = centre - thickness/2.0, centre + thickness/2.0
        BinMD(InputWorkspace=md, OutputWorkspace=tmp, AxisAligned=False,
              BasisVector0=_basis("U", frame["u"]),
              BasisVector1=_basis("V", frame["v"]),
              BasisVector2=_basis("N", frame["n"]),
              NormalizeBasisVectors=True,
              OutputExtents=[-box, box, -box, box, lo, hi],
              OutputBins=[bins[0], bins[1], 1])
        grid = np.array(mtd[tmp].getSignalArray(), dtype=np.float32)
        DeleteWorkspace(tmp)
        want = (bins[0], bins[1], 1)
        grid = np.transpose(grid, [list(grid.shape).index(b) for b in want])
        return dict(image=np.nan_to_num(grid[:, :, 0]).T, centre=centre,
                    thickness=thickness, frame=frame,
                    edges=[np.linspace(-box, box, b + 1) for b in bins])

    def predicted(self, ub, q_max):
        """Every node of the UB the centring allows, with |Q| <= q_max."""
        reach = np.ceil(np.linalg.norm(np.linalg.inv(ub), axis=1)*q_max)
        reach = reach.astype(int)
        grid = np.mgrid[-reach[0]:reach[0] + 1, -reach[1]:reach[1] + 1,
                        -reach[2]:reach[2] + 1].reshape(3, -1).T
        grid = grid[np.abs(grid).sum(axis=1) > 0]
        centring = getattr(self.mw, "CENTRING", "P") if self.mw else "P"
        if centring and centring.upper() != "P":
            grid = grid[self.mw.allowed_by_centring(grid, centring)]
        q = (ub @ grid.T).T
        keep = np.linalg.norm(q, axis=1) <= q_max
        return q[keep], grid[keep]

    # ---------------------------------------------- normalisation view --
    def normalisation(self):
        table = self.mw.SHARED.get("norm") if self.mw else None
        if not table:
            return None
        depth = table.get("depth") or {}
        return dict(lam=np.asarray(depth.get("lam", table.get("lam"))),
                    model=self.settings.norm_model if self.settings else "",
                    flux=np.asarray(depth.get("flux", [])),
                    k=np.asarray(depth.get("k", [])),
                    efficiency=np.asarray(depth.get("efficiency", [])))

    def statistics(self):
        """The cell list of step 6 and the completeness of step 10."""
        if self.mw is None:
            return None
        return dict(cells=self.mw.SHARED.get("possible_cells"),
                    completeness=self.mw.SHARED.get("completeness"))

    def min_coverage(self):
        return float(getattr(self.mw, "MIN_COVERAGE", 0.6)) if self.mw else 0.6

    # ----------------------------------------------------- reflections --
    def reflections(self):
        """All integrated reflections of all runs: (run tags, array of rows)."""
        tags, rows = [], []
        for tag in self.tags():
            r = self.state(tag).get("rows")
            if r is None:
                continue
            r = np.asarray(r, dtype=float)
            rows.append(r[:, :len(ROW_COLUMNS)])
            tags += [tag]*len(r)
        if not rows:
            return None
        return np.array(tags), np.vstack(rows)
