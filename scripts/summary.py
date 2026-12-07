"""Richardson-extrapolated classical reference values (Table 1, channel rows) and the optimal spanwise wavenumbers.
Reads results.json and writes summary.json, which measure2.py, vqe_m2.py and vqe_spec.py read."""
import json
import numpy as np

R = json.load(open("results.json"))
# numerical-precision limit of double-precision FD with a clamped biharmonic (h^-4 terms):
NMAX_ENERGY, NMAX_OS, NMAX_MEAS = 10, 11, 12
S = {}

def richardson(rows, key, nmax):
    rr = [r for r in rows if r["n"] <= nmax]
    a, c = rr[-2], rr[-1]
    ha, hc = 2 / (a["N"] + 1), 2 / (c["N"] + 1)
    return (c[key] * ha ** 2 - a[key] * hc ** 2) / (ha ** 2 - hc ** 2)

ec = R["energy"]["couette"]["rows"]; ep = R["energy"]["poiseuille"]["rows"]; osr = R["os"]["rows"]
S["ReE_couette_ext"] = richardson(ec, "ReE", NMAX_ENERGY)
S["ReE_poiseuille_ext"] = richardson(ep, "ReE", NMAX_ENERGY)
S["Rec_os_ext"] = richardson(osr, "Rec", NMAX_OS)
S["beta_couette"] = [r for r in ec if r["n"] == NMAX_ENERGY][0]["beta"]
S["beta_poiseuille"] = [r for r in ep if r["n"] == NMAX_ENERGY][0]["beta"]
S["alpha_os"] = [r for r in osr if r["n"] == NMAX_OS][0]["alpha"]
S["cr_os"] = [r for r in osr if r["n"] == NMAX_OS][0]["cr"]

def first_n_below(rows, key, ref, nmax, tol):
    for r in rows:
        if r["n"] <= nmax and abs(r[key] - ref) / ref < tol:
            return r["n"]
S["n_1pct"] = {"couette_energy": first_n_below(ec, "ReE", S["ReE_couette_ext"], NMAX_ENERGY, 0.01),
               "poiseuille_energy": first_n_below(ep, "ReE", S["ReE_poiseuille_ext"], NMAX_ENERGY, 0.01),
               "poiseuille_os": first_n_below(osr, "Rec", S["Rec_os_ext"], NMAX_OS, 0.01)}
S["n_0p1pct"] = {"couette_energy": first_n_below(ec, "ReE", S["ReE_couette_ext"], NMAX_ENERGY, 0.001),
                 "poiseuille_energy": first_n_below(ep, "ReE", S["ReE_poiseuille_ext"], NMAX_ENERGY, 0.001),
                 "poiseuille_os": first_n_below(osr, "Rec", S["Rec_os_ext"], NMAX_OS, 0.001)}


json.dump(S, open("summary.json", "w"), indent=1, default=float)
print(json.dumps({k: S[k] for k in ["ReE_couette_ext", "beta_couette", "ReE_poiseuille_ext", "beta_poiseuille", "Rec_os_ext", "alpha_os", "cr_os"]}, indent=1))
