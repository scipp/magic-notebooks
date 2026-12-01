# -*- coding: utf-8 -*-
# Mantid Workbench: one simulated MAGiC run for screenshots (detector + Q space).
#
# КАК ПОЛЬЗОВАТЬСЯ (Mantid Workbench 6.16):
#   1. File > Open Script... > этот файл, затем Run (Ctrl+Enter). Около 1-2 минут.
#   2. Детектор: в окне Workspaces правый клик на "events_tof" > Show Instrument.
#      Вкладка Render: Display "Full 3D" или "Cylindrical Y"; шкала цвета Log;
#      диапазон по TOF можно сузить слайдером внизу, чтобы показать отдельные пятна.
#   3. Q-пространство: правый клик на "HKL" (или "Q_sample") > Show Slice Viewer.
#      Цвет Log. Ось X = [0,K,0], ось Y = [0,0,L], срез по [H,0,0] шириной 0.2.
#      Лучший срез для omega 0: H = -1 (почти вся интенсивность: -1 -5 l, -1 -7 l, -1 -9 l;
#      самые сильные -1 -5 3, -1 -5 4, -1 -5 2), второй: H = -2 (-2 -8 8, -2 -12 2).
#      В этой ориентации данные лежат при отрицательных H; H = 0 почти пустой.
#      Пики: в Slice Viewer кнопка "Overlay peaks" > "peaks_indexed".
#   4. Данные: Union, order 1 (без многократного рассеяния), omega 0. Для другой omega
#      замените в FILE "omega_0" на "omega_10", "omega_20" или "omega_30".
#   Если Workbench пишет "Operation not permitted": ему закрыт доступ к OneDrive.
#   Дайте доступ: System Settings > Privacy & Security > Full Disk Access >
#   MantidWorkbench, затем перезапустите Workbench.
#   Только для картинок: настоящая обработка — magic_workflow.py.

import os
import h5py

AI = ("/Users/iuriikibalin/Library/CloudStorage/OneDrive-esss.se/Projects/"
      "2026_MANTID_MAGiC_instrument_file/AI")
# If Workbench says "Operation not permitted", it has no access to the OneDrive folder:
# System Settings > Privacy & Security > Full Disk Access > MantidWorkbench, then restart it.


def find(name, project_path):
    return os.path.join(AI, project_path)


FILE = find("sim_SC_fe4o5_sample_omega_0_union_order1.nxs",
            "processed/nexus/union_order1/sim_SC_fe4o5_sample_omega_0_union_order1.nxs")
VANADIUM = find("sim_vanadium_union_v2.nxs",
                "processed/nexus/abslogger/sim_vanadium_union_v2.nxs")   # "" = none
CELL = (2.8906, 9.8024, 12.5804, 90.0, 90.0, 90.0)   # Fe4O5, Cmcm
T0_US = 2095.8          # emission time t0 + C lambda (diamond calibration, 12 Nov 2026)
T0_SLOPE = -260.9       # us per Angstrom, applied as an effective L1 + C h/m
LAMBDA = (0.65, 2.25)
FRAME_US = 1.0e6 / 14.0
SPLIT_US = 21600.0      # earlier events are slow neutrons of the previous pulse

from mantid.simpleapi import (LoadEventNexus, FilterByXValue, ChangeBinOffset,
                              MergeRuns, Rebin, MoveInstrumentComponent, RotateInstrumentComponent, ConvertUnits,
                              CropWorkspace, SetGoniometer, ConvertToMD, FindPeaksMD,
                              SetUB, IndexPeaks, FilterPeaks,
                              MaskDetectors, Divide, SumSpectra, DeleteWorkspace, mtd)


def prepare(path, name):
    LoadEventNexus(Filename=path, OutputWorkspace=name, LoadMonitors=False)
    # unfold the frame (as magic_workflow.py --unwrap auto)
    FilterByXValue(InputWorkspace=name, OutputWorkspace="_slow", XMax=SPLIT_US)
    FilterByXValue(InputWorkspace=name, OutputWorkspace="_fast", XMin=SPLIT_US)
    ChangeBinOffset(InputWorkspace="_slow", OutputWorkspace="_slow", Offset=FRAME_US)
    MergeRuns(InputWorkspaces="_fast,_slow", OutputWorkspace=name)
    DeleteWorkspace("_slow")
    DeleteWorkspace("_fast")
    # emission time t0 + C lambda == t0 with L1 + C h/m (as magic_workflow.py --t0-slope)
    inst = mtd[name].getInstrument()
    source = inst.getSource()
    beam = source.getPos() - inst.getSample().getPos()
    shift = T0_SLOPE * 3.9560e-3
    MoveInstrumentComponent(Workspace=name, ComponentName=source.getFullName(),
                            X=beam.X() / beam.norm() * shift,
                            Y=beam.Y() / beam.norm() * shift,
                            Z=beam.Z() / beam.norm() * shift, RelativePosition=True)
    ChangeBinOffset(InputWorkspace=name, OutputWorkspace=name, Offset=-T0_US)
    # bank A: the embedded IDF holds it at the reference angle 0, the run's angle is in
    # entry/instrument/detector_a_rotation (as magic_workflow.py: turn = +angle about +y)
    with h5py.File(path, "r") as f:
        gamma = float(f["entry/instrument/detector_a_rotation/value/value"][0])
    RotateInstrumentComponent(Workspace=name, ComponentName="magic_detector_a",
                              X=0, Y=1, Z=0, Angle=gamma, RelativeRotation=True)
    # bank B carries nothing in these simulations: mask it (ids above bank A)
    MaskDetectors(Workspace=name, DetectorList=list(range(491521, 622593)))
    return name


# --- events on the detector
prepare(FILE, "events")
Rebin(InputWorkspace="events", OutputWorkspace="events_tof", Params="20000,250,95000",
      PreserveEvents=False)

# --- goniometer from the file (sample_stick_rotation, written by the converter)
with h5py.File(FILE, "r") as f:
    omega = float(f["entry/instrument/sample_stick_rotation/value/value"][0])
# as magic_workflow.py: the log value itself, rotation about +y, sense +1
ConvertUnits(InputWorkspace="events", OutputWorkspace="events_lam", Target="Wavelength")
CropWorkspace(InputWorkspace="events_lam", OutputWorkspace="events_lam",
              XMin=LAMBDA[0], XMax=LAMBDA[1])
SetGoniometer(Workspace="events_lam", Axis0="%f,0,1,0,1" % omega)

# --- vanadium-normalised spectrum for the instrument view (counts / vanadium)
if VANADIUM and os.path.exists(VANADIUM):
    prepare(VANADIUM, "vanadium")
    ConvertUnits(InputWorkspace="vanadium", OutputWorkspace="vanadium", Target="Wavelength")
    Rebin(InputWorkspace="vanadium", OutputWorkspace="vanadium_lam",
          Params="%f,%f,%f" % (LAMBDA[0], LAMBDA[1] - LAMBDA[0], LAMBDA[1]), PreserveEvents=False)
    Rebin(InputWorkspace="events_lam", OutputWorkspace="events_lam1",
          Params="%f,%f,%f" % (LAMBDA[0], LAMBDA[1] - LAMBDA[0], LAMBDA[1]), PreserveEvents=False)
    Divide(LHSWorkspace="events_lam1", RHSWorkspace="vanadium_lam", OutputWorkspace="events_norm")
    DeleteWorkspace("events_lam1")
    DeleteWorkspace("vanadium")

# --- Q space
ConvertToMD(InputWorkspace="events_lam", OutputWorkspace="Q_sample", QDimensions="Q3D",
            dEAnalysisMode="Elastic", Q3DFrames="Q_sample", LorentzCorrection=False,
            MinValues="-12,-12,-12", MaxValues="12,12,12", SplitInto="2", SplitThreshold="50",
            MaxRecursionDepth="13")
# UB from magic_workflow.py for these runs (sample frame, the same for omega 0 and 20 with
# the goniometer applied; refined cell 2.89/9.83/12.6): a* along x, b* along z, c* along -y.
# A free Mantid UB search (FindUBUsingLatticeParameters) does not work on these data.
UB = "0.34519,0.00001,-0.00003, -0.00015,0.00007,-0.07934, -0.00002,0.10184,0.00006"
SetUB(Workspace="events_lam", UB=UB)
FindPeaksMD(InputWorkspace="Q_sample", OutputWorkspace="peaks", MaxPeaks=200,
            PeakDistanceThreshold=0.25, DensityThresholdFactor=4000)
SetUB(Workspace="peaks", UB=UB)
indexed = IndexPeaks(PeaksWorkspace="peaks", Tolerance=0.15, CommonUBForAll=True)[0]
FilterPeaks(InputWorkspace="peaks", OutputWorkspace="peaks_indexed",
            FilterVariable="h^2+k^2+l^2", Operator=">", FilterValue=0)
ConvertToMD(InputWorkspace="events_lam", OutputWorkspace="HKL", QDimensions="Q3D",
            dEAnalysisMode="Elastic", Q3DFrames="HKL", QConversionScales="HKL",
            LorentzCorrection=False, MinValues="-4,-16,-16", MaxValues="4,16,16",
            SplitInto="2", SplitThreshold="50", MaxRecursionDepth="13")
print("omega log %.1f deg; %d of %d peaks indexed with the Fe4O5 cell"
      % (omega, indexed, mtd["peaks"].getNumberPeaks()))
print("workspaces: events, events_tof (Show Instrument), events_norm, "
      "Q_sample / HKL (Show Slice Viewer), peaks_indexed (overlay)")
