"""Duct benchmarks with a safe shift (above every possible mu = 1/Re_E, since Re_E >= 49.6)."""
import json, time
import numpy as np
from duct2d import Duct
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)
SIG = 1 / 45.0
R = {"square": [], "aspect": []}
for n in range(3, 9):
    d = Duct(n, n, 1.0); row = {"n": n, "N": d.Ny}
    for form in (1, 2):
        if n == 8 and form == 2: continue
        row[f"ReE_F{form}"] = float(d.ReE(form, sigma_guess=SIG))
    R["square"].append(row); log("square", row)
for A in [2, 4, 8]:
    for ny in [5, 6]:
        nz = ny + int(np.log2(A))
        d = Duct(ny, nz, float(A))
        R["aspect"].append({"A": A, "ny": ny, "nz": nz, "ReE_F1": float(d.ReE(1, sigma_guess=SIG))})
        log("aspect", R["aspect"][-1])
json.dump(R, open("results_duct.json", "w"), indent=1)
log("done")
