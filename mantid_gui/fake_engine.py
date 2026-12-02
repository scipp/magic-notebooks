"""Invented data in the workflow's shapes, to try the window without Mantid.

    python mantid_gui.py --demo

Nothing here is physics worth trusting: a C-centred Fe4O5-like cell, random
orientations, a bank of voxels on a cylinder and Gaussian peaks.  It only
exercises the window with state laid out as magic_workflow.py lays it out.
"""
import time
import types

import numpy as np

import engine as engine_module

CELL = (2.8906, 9.8024, 12.5804, 90.0, 90.0, 90.0)


def _allowed(hkl, centring):
    if (centring or "P").upper() == "C":
        return (hkl[:, 0] + hkl[:, 1]) % 2 == 0
    return np.ones(len(hkl), bool)


def _rotation(seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q*np.sign(np.linalg.det(q))


class FakeEngine(engine_module.Engine):
    def configure(self, settings, emit=print):
        self.settings = settings
        self.done = set()
        tags = [engine_module.os.path.splitext(
            engine_module.os.path.basename(p))[0] for p in settings.runs]
        run = {t: {"path": p} for t, p in zip(tags, settings.runs)}
        mw = types.SimpleNamespace(RUN=run, SHARED={}, CENTRING=settings.centring,
                                   BANK="a", MIN_COVERAGE=0.6,
                                   allowed_by_centring=_allowed)
        mw.each_run = lambda: ((t, run[t]["path"], run[t]) for t in tags)
        mw.STEPS = [(n, (lambda n=n: self._step(n)))
                    for n in engine_module.STEP_NAMES]
        mw.CHAIN = [False]
        self.mw = mw
        emit("demo engine: %d runs, vanadium %s" % (len(tags),
                                                      settings.vanadium))
        emit("command  : magic_workflow.py %s" % " ".join(settings.argv()))

    def _step(self, name):
        print("   (demo) step %s" % name)
        time.sleep(0.2)
        rng = np.random.default_rng(1)
        a, b, c = CELL[:3]
        basis = 2*np.pi*np.diag([1/a, 1/b, 1/c])
        for n, (tag, _, state) in enumerate(self.mw.each_run()):
            ub = _rotation(n + 3) @ basis
            if name == "load":
                state["raw"] = "wf_%s_raw" % tag
                state["l1"] = 160.0
                state["omega"] = 10.0*n
            if name == "peaks":
                g = np.mgrid[-3:4, -10:11, -12:13].reshape(3, -1).T
                g = g[_allowed(g, "C") & (np.abs(g).sum(1) > 0)]
                q = (ub @ g.T).T
                size = np.linalg.norm(q, axis=1)
                pick = (size > 1.5) & (size < 7) & (rng.random(len(g)) < 0.25)
                q = q[pick] + rng.normal(0, 0.01, (pick.sum(), 3))
                noise = rng.uniform(-7, 7, (12, 3))
                state["q"] = np.vstack([q, noise])
                state["counts"] = rng.lognormal(5, 1.2, len(state["q"]))
                # events: around the found peaks and some nodes not found,
                # inside a shell (the detector coverage), plus background
                extra = (ub @ g[(size > 1.5) & (size < 7) & ~pick][::6].T).T
                centres = np.vstack([q, extra])
                cloud = np.repeat(centres, 60, axis=0) + rng.normal(
                    0, 0.03, (len(centres)*60, 3))
                bg = rng.normal(size=(40000, 3))
                bg *= (rng.uniform(1.5, 7, 40000)/np.linalg.norm(bg, axis=1))[:, None]
                state["_cloud"] = np.vstack([cloud, bg])
                state["box"] = 8.0
                state["_g"] = np.vstack([g[pick], np.zeros((12, 3), int)])
                state["md"] = "wf_%s_md" % tag
                if getattr(self.settings, "peak_space", "q") == "detector":
                    if getattr(self, "_det", None) is None:
                        self.detector_events(tag, emit=lambda *_: None)
                    spots = np.array(self._spots)
                    state["det_peaks"] = dict(gamma=spots[:, 0],
                                              nu=spots[:, 1], tof=spots[:, 2])
                print("   %-14s %d peaks" % (tag, len(state["q"])))
            if name == "index":
                state["basis"] = ub
                state["hkl"] = state["_g"]
                state["good"] = np.r_[np.ones(len(state["q"]) - 12, bool),
                                      np.zeros(12, bool)]
                state["index_ratio"] = 42.0
            if name == "index" and n == 0:
                self.mw.SHARED["possible_cells"] = dict(tag=tag, error=0.2, cells=[
                    dict(form=32, error=0.0012, lattice="Orthorhombic",
                         centring="C", cell=list(CELL), volume=356.5,
                         given=True),
                    dict(form=33, error=0.0910, lattice="Monoclinic",
                         centring="C", cell=[9.8024, 2.8906, 12.5804, 90.0,
                                             90.4, 90.0], volume=356.5,
                         given=False),
                    dict(form=31, error=0.0, lattice="Triclinic",
                         centring="P", cell=[2.8906, 5.1234, 12.5804, 90.0,
                                             90.0, 73.6], volume=178.2,
                         given=False)])
            if name == "cell":
                state["ub"] = ub
                self.mw.SHARED["cell"] = list(CELL)
            if name == "integrate":
                g = state["_g"][state["good"]]
                q = np.linalg.norm((ub @ g.T).T, axis=1)
                d = 2*np.pi/q
                lam = rng.uniform(0.7, 2.2, len(g))
                tth = 2*np.degrees(np.arcsin(np.clip(lam/(2*d), 0, 1)))
                f2 = _demo_f2(g)
                i = f2*0.3*rng.normal(1, 0.08, len(g))
                s = np.sqrt(np.abs(i)) + 0.5
                cov = rng.uniform(0.4, 1, len(g))
                state["rows"] = np.column_stack(
                    [g, i, s, d, lam, tth, cov, np.arange(len(g)), i,
                     np.ones(len(g)), np.ones(len(g))])
        if name == "save":
            self.mw.SHARED["completeness"] = dict(
                group="mmm", centring="C", forbidden=3, rows=[
                    dict(shell=s, theory=t, unique=u, completeness=100.0*u/t,
                         redundancy=r, observed=int(r*u), isig=i)
                    for s, t, u, r, i in (("4.90-1.70", 29, 25, 2.1, 41.0),
                                          ("1.70-1.24", 45, 43, 2.4, 22.0),
                                          ("1.24-1.03", 47, 43, 2.8, 12.0),
                                          ("1.03-0.89", 59, 46, 3.2, 7.5),
                                          ("0.89-0.80", 63, 35, 3.5, 4.1),
                                          ("overall", 243, 192, 2.8, 15.0))])
        if name == "normalise" and self.settings.vanadium:
            lam = np.linspace(0.6, 2.3, 40)
            self.mw.SHARED["norm"] = {"lam": lam, "depth": {
                "lam": lam, "flux": np.exp(-(lam - 1.1)**2/0.3),
                "efficiency": rng.normal(1, 0.05, 5000)}}

    def detector_events(self, tag, n_tof=120, emit=print, **_):
        rng = np.random.default_rng(2)
        edges = np.linspace(20000, 90000, n_tof + 1)
        banks = {}
        start = 0
        self._spots = []
        # bank A: a cylinder sector 15..125 deg, 32 depth levels; bank B: a
        # smaller one on the other side, further out
        for letter, (g0, g1, r0, cols, rows, levels) in {
                "a": (15, 125, 0.75, 120, 64, 32),
                "b": (-110, -40, 1.1, 64, 32, 32)}.items():
            gam = np.radians(np.linspace(g0, g1, cols))
            nu = np.linspace(-0.45, 0.45, rows)
            G, N, L = np.meshgrid(gam, nu, np.arange(levels), indexing="ij")
            rho = r0 + 0.012*L
            x, z = rho*np.sin(G), rho*np.cos(G)
            y = rho*np.tan(N)
            counts = rng.poisson(0.05, (x.size, n_tof)).astype(np.float32)
            g_deg = np.degrees(np.arctan2(x, z)).ravel()
            n_deg = np.degrees(np.arctan2(y, np.hypot(x, z))).ravel()
            level = L.ravel()
            for _ in range(80):
                gc = rng.uniform(g0, g1)
                nc = rng.uniform(-20, 20)
                k = rng.integers(n_tof)
                near = (g_deg - gc)**2 + (n_deg - nc)**2 < 0.8
                weight = np.exp(-0.15*level[near])
                counts[near, k] += rng.poisson(20*weight)
                if letter == "a":
                    self._spots.append((gc, nc, 0.5*(edges[k] + edges[k + 1])))
            depth = np.array([rho.ravel()[level == n].mean()
                              for n in range(levels)])
            l2 = np.sqrt(x*x + y*y + z*z).ravel()
            banks[letter] = dict(gamma=g_deg, nu=n_deg, level=level,
                                 depth=depth, counts=counts, l2=l2,
                                 rows=start + np.arange(x.size))
            start += x.size
        self._det = dict(edges=edges, banks=banks)
        return self._det

    def roi_profile(self, tag, rows, bins=300):
        """The demo's own events, summed in lambda (t0 = 0, L1 = 160 m)."""
        det = getattr(self, "_det", None) or self.detector_events(tag)
        counts = np.vstack([b["counts"] for b in det["banks"].values()])
        l2 = np.concatenate([b["l2"] for b in det["banks"].values()])
        rows = np.asarray(rows)
        centres = 0.5*(det["edges"][1:] + det["edges"][:-1])
        lam = 3.956e-3*centres[None, :]/(160.0 + l2[rows, None])
        edges = np.linspace(lam.min(), lam.max(), bins + 1)
        hist, _ = np.histogram(lam.ravel(), edges,
                               weights=counts[rows].ravel())
        return dict(edges=edges, counts=hist, voxels=len(rows),
                    events=int(counts[rows].sum()),
                    band=self.mw.SHARED.get("lam"))

    def q_space(self, tag, frame=None, bins=(120, 121, 80)):
        out = super().q_space(tag, None)
        out["frame"] = frame
        state = self.state(tag)
        if frame is None or state.get("_cloud") is None:
            return out
        box = out["box"]
        cloud = state["_cloud"]
        local = np.c_[cloud @ frame["u"], cloud @ frame["v"], cloud @ frame["n"]]
        edges = [np.linspace(-box, box, b + 1) for b in bins]
        grid, _ = np.histogramdd(local, bins=edges)
        out.update(grid=grid.astype(np.float32), edges=edges)
        return out

    def q_slab(self, tag, frame, centre, thickness, bins=(600, 601)):
        state = self.state(tag)
        box = float(state["box"])
        cloud = state["_cloud"]
        dist = cloud @ frame["n"] - centre
        part = cloud[np.abs(dist) <= thickness/2.0]
        edges = [np.linspace(-box, box, b + 1) for b in bins]
        image, _, _ = np.histogram2d(part @ frame["u"], part @ frame["v"],
                                     bins=edges)
        return dict(image=image.T.astype(np.float32), centre=centre,
                    thickness=thickness, frame=frame, edges=edges)


def _demo_f2(g):
    h, k, l = g.T
    return 40 + 400*np.cos(np.pi*(k*0.25 + l*0.37))**2*np.exp(
        -0.02*(h*h + k*k/10 + l*l/15))
