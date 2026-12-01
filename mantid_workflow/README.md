# MAGiC: McStas simulation -> ESS NeXus -> single-crystal reduction in Mantid

Two independent blocks:

```
mcstas_to_nexus/   step 1: McStas *.h5 + CODA template -> ESS NeXus *.nxs   (scipp, no Mantid)
data_reduction/    step 2: ESS NeXus *.nxs -> integrated intensities       (Mantid)
docs/              STATUS.md (read first), plan_single_crystal.md (history; grep it), plan.md
```

Neither imports the other; the only link is the NeXus file. Each folder has
its own README.md with software, usage and known limitations.
`mcstas_to_nexus/` is self-contained and can be moved to its own repository.

Project folder layout (`AI/`):

```
raw_data/          inputs only: mcstas/ (McStas *.h5, MAGiC_instr.instr), coda/ (CODA files), reference/ (*.hkl)
mantid_workflow/   this folder: the algorithm
processed/         everything written by conversions, reductions and tests (nexus/, reduction/, logs/, diagnostics/)
archive/           old versions and research scripts (sx_magic.py, ...), not used
```

The chain needs only `raw_data/` and `mantid_workflow/`: the instrument
definition is rebuilt from `mcstas_to_nexus/dependencies/voxelization.py` at
every conversion and embedded in the NeXus files; no .npz/.npy/.png is read.
