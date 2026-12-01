#!/usr/bin/env python3
"""Standard Mantid algorithms against magic_workflow.py on the same MAGiC run.

    python3 mantid_workflow/talk/compare_standard_mantid.py [omega]   (from the folder AI)

Default: Fe4O5 Union order 1, omega 0, already reduced in
processed/reduction/fe4o5_union_order1.  Prepares the events exactly as the
workflow does (unwrap, t0 + C lambda, bank rotation, goniometer), then
  1. indexing: FindPeaksMD -> FindUBUsingLatticeParameters / FindUBUsingFFT ->
     IndexPeaks, against the workflow's count;
  2. integration of the SAME reflections (the workflow's kept list, the workflow's
     UB) with IntegratePeaksMD (sphere, several radii) and IntegrateEllipsoids;
     each raw integral gets the workflow's own normalisation factor of that
     reflection (I/raw from the workflow CSV), so only the integration differs;
     R(F^2) and corr against the F^2 of the simulation, k_med per run.
"""
import csv
import os
import sys
import time

import h5py
import numpy as np
from mantid.simpleapi import (LoadEventNexus, FilterByXValue, ChangeBinOffset, MergeRuns,
                              MoveInstrumentComponent, RotateInstrumentComponent,
                              ConvertUnits, CropWorkspace, SetGoniometer, ConvertToMD,
                              FindPeaksMD, FindUBUsingLatticeParameters, FindUBUsingFFT,
                              IndexPeaks, SetUB, CreatePeaksWorkspace, IntegratePeaksMD,
                              IntegrateEllipsoids, MaskDetectors, CloneWorkspace, mtd)

OMEGA = sys.argv[1] if len(sys.argv) > 1 else "0"
RUN = "sim_SC_fe4o5_sample_omega_%s_union_order1" % OMEGA
FILE = "processed/nexus/union_order1/%s.nxs" % RUN
WF_CSV = "processed/reduction/fe4o5_union_order1/fe4o5_o1_all.csv"
REF = "raw_data/reference/cif_fe4o5_xtal.hkl"
CELL = (2.8906, 9.8024, 12.5804)
UB = [0.34519, 0.00001, -0.00003, -0.00015, 0.00007, -0.07934, -0.00002, 0.10184, 0.00006]
T0_US, T0_SLOPE, LAMBDA = 2095.8, -260.9, (0.65, 2.25)
FRAME_US, SPLIT_US = 1.0e6 / 14.0, 21600.0

ref = {}
for line in open(REF):
    if line.lstrip().startswith("#") or len(line.split()) < 6:
        continue
    p = line.split()
    ref[tuple(abs(int(v)) for v in p[:3])] = float(p[5])

t_start = time.time()
ws = "ev"
LoadEventNexus(Filename=FILE, OutputWorkspace=ws, LoadMonitors=False)
FilterByXValue(InputWorkspace=ws, OutputWorkspace="_s", XMax=SPLIT_US)
FilterByXValue(InputWorkspace=ws, OutputWorkspace="_f", XMin=SPLIT_US)
ChangeBinOffset(InputWorkspace="_s", OutputWorkspace="_s", Offset=FRAME_US)
MergeRuns(InputWorkspaces="_f,_s", OutputWorkspace=ws)
inst = mtd[ws].getInstrument()
src = inst.getSource()
beam = src.getPos() - inst.getSample().getPos()
sh = T0_SLOPE * 3.9560e-3
MoveInstrumentComponent(Workspace=ws, ComponentName=src.getFullName(), X=beam.X() / beam.norm() * sh,
                        Y=beam.Y() / beam.norm() * sh, Z=beam.Z() / beam.norm() * sh,
                        RelativePosition=True)
ChangeBinOffset(InputWorkspace=ws, OutputWorkspace=ws, Offset=-T0_US)
with h5py.File(FILE, "r") as f:
    gamma = float(f["entry/instrument/detector_a_rotation/value/value"][0])
    omega = float(f["entry/instrument/sample_stick_rotation/value/value"][0])
RotateInstrumentComponent(Workspace=ws, ComponentName="magic_detector_a", X=0, Y=1, Z=0,
                          Angle=gamma, RelativeRotation=True)
MaskDetectors(Workspace=ws, DetectorList=list(range(491521, 622593)))
ConvertUnits(InputWorkspace=ws, OutputWorkspace=ws, Target="Wavelength")
CropWorkspace(InputWorkspace=ws, OutputWorkspace=ws, XMin=LAMBDA[0], XMax=LAMBDA[1])
SetGoniometer(Workspace=ws, Axis0="%f,0,1,0,1" % omega)
ConvertUnits(InputWorkspace=ws, OutputWorkspace="ev_tof", Target="TOF")
ConvertToMD(InputWorkspace=ws, OutputWorkspace="md", QDimensions="Q3D", dEAnalysisMode="Elastic",
            Q3DFrames="Q_sample", MinValues="-12,-12,-12", MaxValues="12,12,12",
            SplitInto="5", SplitThreshold="200", MaxRecursionDepth="7")
print("prepared in %.0f s" % (time.time() - t_start))

# 1. indexing -------------------------------------------------------------------
print("\n1. indexing, standard Mantid (cell given), %s" % RUN)
for factor in (1000, 4000):
    FindPeaksMD(InputWorkspace="md", OutputWorkspace="pk", MaxPeaks=400,
                PeakDistanceThreshold=0.25, DensityThresholdFactor=factor)
    n = mtd["pk"].getNumberPeaks()
    CloneWorkspace(InputWorkspace="pk", OutputWorkspace="pk_lat")
    try:
        FindUBUsingLatticeParameters(PeaksWorkspace="pk_lat", a=CELL[0], b=CELL[1], c=CELL[2],
                                     alpha=90, beta=90, gamma=90, Tolerance=0.12)
        lat = IndexPeaks(PeaksWorkspace="pk_lat", Tolerance=0.12)[0]
    except Exception as err:                                    # noqa: BLE001
        lat = "failed (%s)" % str(err).splitlines()[0][:60]
    CloneWorkspace(InputWorkspace="pk", OutputWorkspace="pk_fft")
    try:
        FindUBUsingFFT(PeaksWorkspace="pk_fft", MinD=2.5, MaxD=15.0, Tolerance=0.12)
        fft = IndexPeaks(PeaksWorkspace="pk_fft", Tolerance=0.12)[0]
    except Exception as err:                                    # noqa: BLE001
        fft = "failed (%s)" % str(err).splitlines()[0][:60]
    CloneWorkspace(InputWorkspace="pk", OutputWorkspace="pk_ub")
    SetUB(Workspace="pk_ub", UB=UB)
    known = IndexPeaks(PeaksWorkspace="pk_ub", Tolerance=0.12, CommonUBForAll=True)[0]
    print("  density factor %5d: %3d peaks found; FindUBUsingLatticeParameters indexes %s, "
          "FindUBUsingFFT %s; with the TRUE UB, IndexPeaks (isotropic tol 0.12) indexes %d"
          % (factor, n, lat, fft, known))

# 2. integration of the workflow's reflections ----------------------------------------
rows = [r for r in csv.DictReader(open(WF_CSV)) if r["run"] == RUN and r["kept"] == "1"
        and float(r["intensity"]) / float(r["sigma"]) > 3
        and ref.get((abs(int(r["h"])), abs(int(r["k"])), abs(int(r["l"]))), 0) > 0]
CreatePeaksWorkspace(InstrumentWorkspace="ev_tof", NumberOfPeaks=0, OutputWorkspace="pred")
SetUB(Workspace="pred", UB=UB)
SetGoniometer(Workspace="pred", Axis0="%f,0,1,0,1" % omega)
pw = mtd["pred"]
placed = []
for r in rows:
    # the workflow writes (h k l) in the crystallographic sign convention; with Mantid's
    # default Q convention and this UB the same reflection is (-h -k -l)
    try:
        pw.addPeak(pw.createPeakHKL([-float(r["h"]), -float(r["k"]), -float(r["l"])]))
        placed.append(r)
    except ValueError:
        pass            # not reachable with this UB (scattering direction), left out
print("  %d of %d reflections placed with the given UB" % (len(placed), len(rows)))
rows = placed
print("\n2. integration of the workflow's %d kept reflections (I/sigma > 3), same normalisation"
      % len(rows))


def to_I(raw):
    wf_raw = np.array([float(r["raw"]) for r in rows])
    wf_I = np.array([float(r["intensity"]) for r in rows])
    factor = np.where(wf_raw != 0, wf_I / wf_raw, np.nan)
    return np.asarray(raw, float) * factor


F_all = np.array([ref[(abs(int(r["h"])), abs(int(r["k"])), abs(int(r["l"])))] for r in rows])


def score(I, mask):
    I, F = I[mask], F_all[mask]
    up = F >= np.median(F)
    k = np.median(I[up] / F[up])
    kls = np.sum(I * F) / np.sum(F * F)
    return (int(mask.sum()), np.abs(I / k - F).sum() / F.sum(),
            np.abs(I / kls - F).sum() / F.sum(), np.corrcoef(I, F)[0, 1])


results = [("magic_workflow (ellipsoid in the local frame, measured size)",
            to_I([float(r["raw"]) for r in rows]))]
for radius in (0.08, 0.12, 0.20, 0.30):
    IntegratePeaksMD(InputWorkspace="md", PeaksWorkspace="pred", OutputWorkspace="int_s",
                     PeakRadius=radius, BackgroundInnerRadius=radius * 1.2,
                     BackgroundOuterRadius=radius * 1.5)
    results.append(("IntegratePeaksMD sphere r = %.2f A^-1 + shell" % radius,
                    to_I([mtd["int_s"].getPeak(i).getIntensity() for i in range(len(rows))])))
try:
    IntegrateEllipsoids(InputWorkspace="ev_tof", PeaksWorkspace="pred", OutputWorkspace="int_e",
                        RegionRadius=0.35, SpecifySize=False, IntegrateInHKL=False)
    results.append(("IntegrateEllipsoids (fitted shape, default)",
                    to_I([mtd["int_e"].getPeak(i).getIntensity() for i in range(len(rows))])))
except Exception as err:                                        # noqa: BLE001
    print("  IntegrateEllipsoids failed: %s" % str(err).splitlines()[0][:100])
for label, mask_name in (("each method on the reflections it returns (I > 0)", "own"),
                         ("all methods on the common reflections", "common")):
    common = np.ones(len(rows), bool)
    for _, I in results:
        common &= np.isfinite(I) & (I > 0)
    print("  -- %s%s" % (label, " (n = %d)" % common.sum() if mask_name == "common" else ""))
    for name, I in results:
        mask = (np.isfinite(I) & (I > 0)) if mask_name == "own" else common
        print("  %-60s n %3d  R_med %.3f  R_ls %.3f  corr %.3f" % (name, *score(I, mask)))
print("\ntotal %.0f s" % (time.time() - t_start))
