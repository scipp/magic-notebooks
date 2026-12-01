#!/usr/bin/env python3
"""inspect_mcstas_h5.py - list what a McStas NeXus (.h5) file holds.

    python3 inspect_mcstas_h5.py FILE.h5 [FILE2.h5 ...] [--rows 5]

Prints every dataset (shape, dtype), the small string attributes (column
names, labels, variables), the instrument parameters, and for every event
list (2-D dataset with >= 6 columns) its column labels, the first rows and
per-column min / median / max of a sample.  Read-only; for diagnostics only.
"""
import sys
import h5py
import numpy as np

rows = 5
args = []
it = iter(sys.argv[1:])
for a in it:
    if a == "--rows":
        rows = int(next(it))
    else:
        args.append(a)


def sattr(v):
    if isinstance(v, bytes):
        v = v.decode(errors="replace")
    if isinstance(v, np.ndarray) and v.dtype.kind in "SO":
        v = " ".join(x.decode(errors="replace") if isinstance(x, bytes) else str(x) for x in v.ravel())
    s = str(v)
    return s if len(s) < 300 else s[:300] + " ..."


for fn in args:
    print("=" * 100)
    print(fn)
    f = h5py.File(fn, "r")
    params = {}
    events = []

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            if "/parameters/" in name and obj.size <= 4 and obj.dtype.kind in "SO":
                return
            att = {k: sattr(v) for k, v in obj.attrs.items()
                   if k not in ("NX_class",)}
            print(f"  D {name}  {obj.shape} {obj.dtype}  " +
                  "; ".join(f"{k}={v}" for k, v in att.items())[:400])
            if obj.ndim == 2 and obj.shape[1] >= 6 and obj.shape[0] > 10:
                events.append(name)
        else:
            if "parameters/" in name and name.count("/") and "value" in obj.attrs:
                params[name] = sattr(obj.attrs["value"])

    f.visititems(visit)
    # instrument parameters (McStas writes them as groups with attributes or datasets)
    for key in ("entry1/simulation/Param", "entry1/simulation/parameters"):
        if key in f:
            g = f[key]
            print("  --- parameters", key)
            for k in g:
                obj = g[k]
                val = obj[()] if isinstance(obj, h5py.Dataset) else dict(obj.attrs)
                print(f"     {k} = {sattr(val)}")
    for name in events:
        d = f[name]
        print("  --- events", name, d.shape)
        for k, v in d.attrs.items():
            print(f"     attr {k}: {sattr(v)}")
        par = d.parent
        for k, v in par.attrs.items():
            if k != "NX_class":
                print(f"     parent attr {k}: {sattr(v)}")
        n = d.shape[0]
        idx = np.sort(np.random.default_rng(0).choice(n, size=min(n, 200000), replace=False))
        s = d[idx[0]:idx[0] + 1]
        sample = d[:min(n, 200000)]
        np.set_printoptions(linewidth=250, precision=5, suppress=False)
        print("     first rows:")
        print(d[:rows])
        print("     column  min  median  max  n_unique(sample)")
        for c in range(d.shape[1]):
            col = sample[:, c]
            print(f"     {c:3d} {col.min(): .5g} {np.median(col): .5g} {col.max(): .5g} {len(np.unique(col))}")
    f.close()
