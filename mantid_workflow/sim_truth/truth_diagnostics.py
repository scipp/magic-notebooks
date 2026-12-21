#!/usr/bin/env python3
"""truth_diagnostics.py - use what only a simulation knows to test the workflow.

    python3 truth_diagnostics.py MCSTAS.h5 [--out DIR] [--t0 2095.8 --t0-slope -260.9]
                                 [--hkl raw_data/reference/cif_fe4o5_xtal.hkl]
                                 [--workflow STEM_RUN.csv --epw 2.5]

SIMULATION-ONLY DIAGNOSTICS (13 Nov 2026). Nothing in the conversion or the
reduction imports or reads this; it only compares the reduction with the truth.

The HighResolution McStas files (13 Nov 2026) carry, per detector event,
U1..U6 = ki_x, ki_y, ki_z, kf_x, kf_y, kf_z (1/A, lab frame: z beam, y up) of
the neutron at the sample, next to p, the absorption point x y z (frame of
arm_da = lab turned by da_gamma about y), t (TOF at absorption, s) and U0 (pulse
time). They also carry beam monitors at the sample (lambda vs TOF, lambda vs
emission time).  From these:

 1. t0(lambda) truth: TOF at the sample minus L1/v, from the lambda_t_sample
    monitor and from every event (t - (L1 + |r|)/v with v from |ki|); compared
    with the diamond calibration t0 + C lambda used by the workflow.
 2. lambda and 2theta that the instrument infers (TOF + absorption point) against
    the true ones; weight of events whose absorption point is not along kf
    (scattered inside the detector) and of inelastic events.
 3. Single crystal: hkl of every event from Q = kf - ki (orientation from the
    McStas cfg: a along the beam, c vertical at omega 0, signs chosen by the data);
    the weight that is Bragg, the weight between reflections (background truth),
    true summed weight per reflection.  With --workflow, the workflow's raw
    integrated counts against epw * true weight (integration fraction), and R(F^2)
    with "perfect integration" (true weight / workflow normalisation).
"""
import argparse
import os
import sys

import h5py
import numpy as np

H_OVER_MN = 3956.034  # m/s * A
TWO_PI = 2 * np.pi


def params(f):
    out = {}
    g = f["entry1/simulation/Param"]
    for k in g:
        v = g[k][()]
        v = v[0] if hasattr(v, "__len__") and len(v) else v
        if isinstance(v, bytes):
            v = v.decode()
        try:
            out[k] = float(v)
        except Exception:
            out[k] = v
    return out


def l1_of(f):
    comps = f["entry1/instrument/components"]
    short = {"_".join(k.split("_")[1:]): k for k in comps}
    origin = np.asarray(comps[short["arm_origin"]]["Position"][()], float) if "arm_origin" in short else np.zeros(3)
    for name in ("sampleMantid", "arm_sample_pos"):
        if name in short:
            return float(np.linalg.norm(np.asarray(comps[short[name]]["Position"][()], float) - origin))
    return 159.3987


def wq(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    if c[-1] <= 0:
        return np.nan
    return float(np.interp(q * c[-1], c, x[o]))


def say(*a):
    print(*a)
    sys.stdout.flush()


ap = argparse.ArgumentParser()
ap.add_argument("mcstas")
ap.add_argument("--out", default="processed/diagnostics/highres")
ap.add_argument("--t0", type=float, default=2095.8)
ap.add_argument("--t0-slope", type=float, default=-260.9)
ap.add_argument("--hkl", default="raw_data/reference/cif_fe4o5_xtal.hkl")
ap.add_argument("--cell", default="2.89060,9.80240,12.58040")
ap.add_argument("--workflow", default=None, help="workflow per-run csv of this run")
ap.add_argument("--epw", type=float, default=None, help="events per weight used by batch_convert")
ap.add_argument("--max-rows", type=int, default=0)
ap.add_argument("--axes", default="zxy",
                help="lab axis (x, y, z: z beam, y up) along a, b, c at omega 0; "
                     "zxy = a along the beam, c up (the Nov 2026 runs); xyz = "
                     "c along the beam, b up (sample_hkl_beam 0,0,1, "
                     "sample_hkl_vertical 0,1,0)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
stem = os.path.splitext(os.path.basename(a.mcstas))[0]
say("=" * 90)
say("truth diagnostics:", a.mcstas)

f = h5py.File(a.mcstas, "r")
P = params(f)
L1 = l1_of(f)
gamma = np.radians(P.get("da_gamma", 0.0))
omega = P.get("sample_omega", 0.0)
say(f"L1 {L1:.4f} m  da_gamma {np.degrees(gamma):.3f}  sample_omega {omega}  mosaic {P.get('sample_mosaicity')}  radius {P.get('sample_radius')}  beam_percent {P.get('beam_percent')}")


def t0_model(lam):
    return a.t0 + a.t0_slope * lam  # us


# ---------------------------------------------------------------- 1. monitor
say("\n--- 1. t0(lambda) truth from the beam monitors at the sample")
for grp in ("entry1/data", "entry1/beam_part/data"):
    if grp not in f:
        continue
    for k in f[grp]:
        if k.startswith("lambda_t_sample"):
            g = f[grp][k]
            I = g["data"][()]
            lam = g["Wavelength__Angs_"][()]
            tof = g["TOF__s_"][()] * 1e6
            say(f"  {grp}/{k}: lambda {lam[0]:.3f}..{lam[-1]:.3f}  TOF {tof[0]:.0f}..{tof[-1]:.0f} us  sum {I.sum():.4g}")
            say("   lambda   <TOF> us   t0_eff = <TOF> - L1/v (us)   rms width (us)   workflow t0(lambda)   diff")
            for lo in np.arange(0.5, 2.4, 0.1):
                m = (lam >= lo) & (lam < lo + 0.1)
                w = I[m].sum(axis=0)
                if w.sum() <= 0:
                    continue
                lc = float((lam[m][:, None] * I[m]).sum() / I[m].sum())
                mt = float((tof * w).sum() / w.sum())
                sd = float(np.sqrt((w * (tof - mt) ** 2).sum() / w.sum()))
                t0e = mt - L1 * lc / H_OVER_MN * 1e6
                say(f"   {lc:6.3f}  {mt:9.1f}  {t0e:9.1f}  {sd:9.1f}  {t0_model(lc):9.1f}  {t0e - t0_model(lc):+8.1f}")
        if k.startswith("acceptance_pulse_sample"):
            g = f[grp][k]
            I = g["data"][()]
            lam = g["Wavelength__Angs_"][()]
            te = g["Emission_time_from_frame_start"][()]
            say(f"  {grp}/{k}: emission time axis {te[0]:.4g}..{te[-1]:.4g} (units as stored)")
            for lo in (0.6, 0.9, 1.2, 1.5, 1.8, 2.1):
                m = (lam >= lo) & (lam < lo + 0.1)
                w = I[m].sum(axis=0)
                if w.sum() > 0:
                    mt = (te * w).sum() / w.sum()
                    say(f"     lambda {lo:.1f}-{lo+0.1:.1f}: mean emission time {mt:.5g}")
    break

# ---------------------------------------------------------------- events
key = [k for k in f["entry1/data"] if k.startswith("A_abs_logger_dat_list")][0]
ds = f["entry1/data"][key]["events"]
cols = f["entry1/data"][key].attrs.get("dataset columns")
cols = (cols.decode() if isinstance(cols, bytes) else str(cols)).split()
say(f"\nevents {ds.shape} columns {cols}")
if "U6" not in cols:
    raise SystemExit("no ki/kf columns (U1..U6) in this file - nothing to diagnose")
n = ds.shape[0] if not a.max_rows else min(a.max_rows, ds.shape[0])
E = ds[:n]
p, x, y, z, vx, vy, vz, t = (E[:, i] for i in range(8))
ki = E[:, 9:12]
kf = E[:, 12:15]
del E
c, s = np.cos(gamma), np.sin(gamma)
r = np.stack([x * c + z * s, y, -x * s + z * c], axis=1)  # lab
L2 = np.linalg.norm(r, axis=1)
kin = np.linalg.norm(ki, axis=1)
kfn = np.linalg.norm(kf, axis=1)
lam_i = TWO_PI / kin
lam_f = TWO_PI / kfn
W = p.sum()
say(f"total weight {W:.5g}, rows {n}")
first = (vx == 0) & (vy == 0) & (vz == 0)
say(f"rows with v = 0 (first logged absorption of a history): {first.mean()*100:.1f} % of rows, {p[first].sum()/W*100:.2f} % of weight")
inel = np.abs(kfn / kin - 1) > 1e-3
say(f"inelastic (|kf|/|ki| off by > 0.1 %): {p[inel].sum()/W*100:.3f} % of weight")

# direction of the absorption point vs kf
cosang = np.einsum("ij,ij->i", r / L2[:, None], kf / kfn[:, None])
ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
say("\n--- 2. absorption point vs kf direction (angle, deg), weighted quantiles 50/90/99 %: "
    f"{wq(ang, p, .5):.3f} {wq(ang, p, .9):.3f} {wq(ang, p, .99):.3f}")
for lim in (0.5, 1, 2, 5):
    say(f"   weight with angle > {lim} deg: {p[ang > lim].sum()/W*100:.2f} %")
say("   (> ~1 deg = neutron scattered between the sample and its absorption point: detector materials / sample environment)")

# t0 truth per event (elastic, along kf)
ok = (~inel) & (ang < 1.0)
v = H_OVER_MN / lam_i
t0e = (t - (L1 + L2) / v) * 1e6
say("\n--- 1b. t0 truth per event: t - (L1 + |r|)/v_true (us), elastic events along kf")
say("   lambda   median   p16   p84   workflow t0(lambda)  diff(median)")
for lo in np.arange(0.5, 2.4, 0.1):
    m = ok & (lam_i >= lo) & (lam_i < lo + 0.1)
    if p[m].sum() <= 0 or m.sum() < 50:
        continue
    lc = float(np.average(lam_i[m], weights=p[m]))
    med = wq(t0e[m], p[m], .5)
    say(f"   {lc:6.3f}  {med:8.1f} {wq(t0e[m], p[m], .16):8.1f} {wq(t0e[m], p[m], .84):8.1f}  {t0_model(lc):8.1f}  {med - t0_model(lc):+8.1f}")
lam_tof = (t * 1e6 - t0_model(lam_i)) * 1e-6 * H_OVER_MN / (L1 + L2)
# self-consistent: t0 depends on the inferred lambda; two iterations
for _ in range(3):
    lam_tof = (t * 1e6 - t0_model(lam_tof)) * 1e-6 * H_OVER_MN / (L1 + L2)
rel = lam_tof / lam_i - 1
say("\n--- 2b. lambda from TOF (workflow t0 model, true absorption point) / true lambda - 1, in %")
say("   lambda   median    p16     p84    weight %")
for lo in np.arange(0.5, 2.4, 0.2):
    m = ok & (lam_i >= lo) & (lam_i < lo + 0.2)
    if m.sum() < 50:
        continue
    say(f"   {lo+0.1:5.2f}  {100*wq(rel[m], p[m], .5):+7.3f} {100*wq(rel[m], p[m], .16):+7.3f} {100*wq(rel[m], p[m], .84):+7.3f}  {p[m].sum()/W*100:6.2f}")
# depth along the bank: distance from sample
say("   by L2 (absorption depth):")
for lo in np.arange(1.0, 1.9, 0.1):
    m = ok & (L2 >= lo) & (L2 < lo + 0.1)
    if m.sum() < 50:
        continue
    say(f"   L2 {lo:.1f}-{lo+0.1:.1f}  {100*wq(rel[m], p[m], .5):+7.3f} {100*wq(rel[m], p[m], .16):+7.3f} {100*wq(rel[m], p[m], .84):+7.3f}  {p[m].sum()/W*100:6.2f}")
tt_true = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", ki, kf) / (kin * kfn), -1, 1)))
tt_pos = np.degrees(np.arccos(np.clip(r[:, 2] / L2, -1, 1)))  # beam along +z
say(f"   2theta(absorption point) - 2theta(true), deg, quantiles 16/50/84: {wq(tt_pos-tt_true, p, .16):+.3f} {wq(tt_pos-tt_true, p, .5):+.3f} {wq(tt_pos-tt_true, p, .84):+.3f}")
pass

# ---------------------------------------------------------------- 3. crystal
if "fe4o5" not in stem.lower():
    say("\n(not a single-crystal file: section 3 skipped)")
    sys.exit(0)
say("\n--- 3. single crystal: hkl from Q = kf - ki")
cell = [float(v) for v in a.cell.split(",")]
Q = kf - ki
om = np.radians(omega)
best = None
rng = np.random.default_rng(0)
sel = rng.choice(n, size=min(n, 300000), replace=False, p=p / W)
AX = ["xyz".index(c_) for c_ in a.axes]       # lab column along a, b, c
for sense in (+1, -1):
    co, so = np.cos(sense * om), np.sin(sense * om)
    Ry = np.array([[co, 0, so], [0, 1, 0], [-so, 0, co]])  # lab -> sample: undo omega
    Qs = Q[sel] @ Ry
    for sa in (+1, -1):
        for sb in (+1, -1):
            for sc in (+1, -1):
                h = sa * Qs[:, AX[0]] * cell[0] / TWO_PI
                k = sb * Qs[:, AX[1]] * cell[1] / TWO_PI
                l = sc * Qs[:, AX[2]] * cell[2] / TWO_PI
                frac = np.sqrt((h - np.round(h)) ** 2 + (k - np.round(k)) ** 2 + (l - np.round(l)) ** 2)
                score = np.mean(frac < 0.05)
                if best is None or score > best[0]:
                    best = (score, sense, sa, sb, sc, Ry)
score, sense, sa, sb, sc, Ry = best
say(f"   orientation (axes {a.axes}): omega sense {sense:+d}, a sign {sa:+d}, b sign {sb:+d}, c sign {sc:+d}: {score*100:.1f} % of weight within 0.05 r.l.u. of a lattice point")
Qs = Q @ Ry
H = np.stack([sa * Qs[:, AX[0]] * cell[0], sb * Qs[:, AX[1]] * cell[1], sc * Qs[:, AX[2]] * cell[2]], axis=1) / TWO_PI
Hr = np.round(H).astype(int)
dH = H - Hr
G = TWO_PI * np.stack([Hr[:, 0] / cell[0], Hr[:, 1] / cell[1], Hr[:, 2] / cell[2]], axis=1)
Gn = np.linalg.norm(G, axis=1)
dQ = np.linalg.norm(TWO_PI * np.stack([dH[:, 0] / cell[0], dH[:, 1] / cell[1], dH[:, 2] / cell[2]], axis=1), axis=1)
rel_dq = dQ / np.maximum(Gn, 1e-9)
bragg = (Gn > 0) & (rel_dq < 0.01)
cfail = bragg & ((Hr[:, 0] + Hr[:, 1]) % 2 != 0)
say(f"   weight at a lattice point (|Q-G| < 1 % |G|): {p[bragg].sum()/W*100:.2f} %   of it C-forbidden (h+k odd): {p[cfail].sum()/W*100:.3f} %")
say(f"   weight between lattice points (background truth: multiple/incoherent/detector scattering): {p[~bragg].sum()/W*100:.2f} %")
say(f"   |Q-G|/|G| of Bragg events, quantiles 50/90/99: {wq(rel_dq[bragg], p[bragg], .5):.2e} {wq(rel_dq[bragg], p[bragg], .9):.2e} {wq(rel_dq[bragg], p[bragg], .99):.2e}")
ref = {}
if os.path.exists(a.hkl):
    for line in open(a.hkl):
        q = line.split()
        if line.lstrip().startswith("#") or len(q) < 6:
            continue
        try:
            ref[tuple(abs(int(v)) for v in q[:3])] = float(q[5])
        except ValueError:
            pass
say(f"   reference F^2 entries: {len(ref)}")
# per reflection (signed hkl in this frame)
b = np.where(bragg)[0]
keys = Hr[b]
uk, inv = np.unique(keys, axis=0, return_inverse=True)
inv = inv.ravel()
wsum = np.bincount(inv, weights=p[b])
lsum = np.bincount(inv, weights=p[b] * lam_i[b])
tsum = np.bincount(inv, weights=p[b] * tt_true[b])
ltof = np.bincount(inv, weights=p[b] * lam_tof[b])
nrow = np.bincount(inv)
rows = []
for j, hkl in enumerate(uk):
    F2 = ref.get(tuple(abs(int(v)) for v in hkl), np.nan)
    rows.append((int(hkl[0]), int(hkl[1]), int(hkl[2]), wsum[j], lsum[j] / wsum[j], ltof[j] / wsum[j], tsum[j] / wsum[j], int(nrow[j]), F2))
rows.sort(key=lambda r_: -r_[3])
out_csv = os.path.join(a.out, f"truth_{stem}_reflections.csv")
with open(out_csv, "w") as fo:
    fo.write("h,k,l,true_weight,lambda_true,lambda_tof,two_theta_true,rows,F2\n")
    for r_ in rows:
        fo.write("%d,%d,%d,%.6g,%.5f,%.5f,%.4f,%d,%.6g\n" % r_)
say(f"   {len(rows)} reflections with Bragg weight -> {out_csv}")
# kinematic check: true weight / (F^2 lambda^4 / sin^2 theta)  (Lorentz for TOF Laue) - extinction/absorption truth
arr = np.array([r_[3:] for r_ in rows if np.isfinite(r_[8]) and r_[8] > 0 and r_[7] >= 20], float)
if len(arr):
    w_, lt, _, tt, _, F2 = arr.T
    lor = lt ** 4 / np.sin(np.radians(tt / 2)) ** 2
    ratio = w_ / (F2 * lor)
    say("   true weight / (F^2 lambda^4 / sin^2 theta), relative to its median, by F^2 (extinction/flux shape, no instrument involved):")
    med = np.median(ratio)
    for lo, hi in ((0, 1), (1, 10), (10, 30), (30, 100), (100, 1e9)):
        m = (F2 >= lo) & (F2 < hi)
        if m.sum():
            say(f"      F^2 {lo:>5g}-{hi:<5g} n {m.sum():4d}  median {np.median(ratio[m])/med:.3f}")
    say("      by lambda:")
    for lo in np.arange(0.5, 2.4, 0.2):
        m = (lt >= lo) & (lt < lo + 0.2)
        if m.sum():
            say(f"      lambda {lo:.1f}-{lo+0.2:.1f} n {m.sum():4d}  median {np.median(ratio[m])/med:.3f}")

# ---------------------------------------------------------------- workflow comparison
if a.workflow and os.path.exists(a.workflow):
    import csv
    say(f"\n--- 3b. workflow {a.workflow} against the truth (match: |h| |k| |l| and lambda within 3 %)")
    truth = {}
    for r_ in rows:
        truth.setdefault(tuple(abs(v) for v in r_[:3]), []).append(r_)
    out = []
    for row in csv.DictReader(open(a.workflow)):
        if row.get("kept", "1") not in ("1", "True", "true"):
            continue
        hkl = tuple(abs(int(float(row[c_]))) for c_ in ("h", "k", "l"))
        lam = float(row["lambda"])
        cand = [t_ for t_ in truth.get(hkl, []) if abs(t_[4] / lam - 1) < 0.03]
        if not cand:
            out.append((hkl, lam, float(row["raw"]), np.nan, float(row["intensity"]), float(row.get("norm_depth", "nan") or "nan"), np.nan, float(row["sigma"]), float(row["two_theta"])))
            continue
        tw = sum(t_[3] for t_ in cand)
        F2 = cand[0][8]
        out.append((hkl, lam, float(row["raw"]), tw, float(row["intensity"]), float(row.get("norm_depth", "nan") or "nan"), F2, float(row["sigma"]), float(row["two_theta"])))
    nm = sum(1 for o in out if np.isnan(o[3]))
    say(f"   kept workflow reflections {len(out)}, without a true counterpart {nm}")
    good = [o for o in out if np.isfinite(o[3]) and o[3] > 0]
    if good and a.epw:
        fr = np.array([o[2] / (a.epw * o[3]) for o in good])
        say(f"   integration fraction raw / (epw * true weight): median {np.median(fr):.3f}  p16 {np.percentile(fr,16):.3f}  p84 {np.percentile(fr,84):.3f}")
        lam_ = np.array([o[1] for o in good]); tt_ = np.array([o[8] for o in good])
        for lo in np.arange(0.5, 2.4, 0.3):
            m = (lam_ >= lo) & (lam_ < lo + 0.3)
            if m.sum():
                say(f"      lambda {lo:.1f}-{lo+0.3:.1f} n {m.sum():3d}  median fraction {np.median(fr[m]):.3f}")
        for lo in range(0, 80, 15):
            m = (tt_ >= lo) & (tt_ < lo + 15)
            if m.sum():
                say(f"      2theta {lo:2d}-{lo+15:2d} n {m.sum():3d}  median fraction {np.median(fr[m]):.3f}")
    # R(F^2): workflow I vs perfect integration I_true = I * epw*tw/raw
    gg = [o for o in good if np.isfinite(o[6]) and o[6] > 0 and o[2] > 0]
    if gg and a.epw:
        I = np.array([o[4] for o in gg]); F2 = np.array([o[6] for o in gg])
        It = np.array([o[4] * a.epw * o[3] / o[2] for o in gg])
        for name, X in (("workflow", I), ("perfect integration", It)):
            k = np.median(X / F2)
            Rm = np.sum(np.abs(X / k - F2)) / np.sum(F2)
            say(f"   R(F^2) robust k, {name:20s}: n {len(X)}  R_med {Rm:.3f}  corr(log) {np.corrcoef(np.log(np.maximum(X,1e-9)), np.log(F2))[0,1]:.3f}")
    with open(os.path.join(a.out, f"truth_{stem}_vs_workflow.csv"), "w") as fo:
        fo.write("h,k,l,lambda,two_theta,raw,true_weight,intensity,sigma,norm_depth,F2\n")
        for o in out:
            fo.write("%d,%d,%d,%.5f,%.3f,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g\n" % (*o[0], o[1], o[8], o[2], o[3], o[4], o[7], o[5], o[6]))
say("done")
