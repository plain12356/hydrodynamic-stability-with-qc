"""Draws every data figure of the paper from the result files written by the other scripts.

Main text: Fig. 3 (fig2_theory_results), Fig. 4 (fig_benchmarks), Fig. 5 (fig3_circuit_cost) and Fig. 6 (fig_scaling).
Supplementary Information: Supplementary Figs. 1 to 6 (figS1_grid, figS2_encodings, figS3_duct_shots,
figS4_resolvent, figS5_shot_noise and fig_noise). Figs. 1 and 2 of the main text are drawings, not data plots.
The PDF and PNG files are written to the figures/ folder at the top of the repository.

python3 figures.py               draws the figures from the result files of a fresh run (run_all.sh does this).
python3 figures.py --published   draws them from the result files of the paper, stored in ../data/."""
import json, os, sys
import numpy as np
from matplotlib.ticker import NullFormatter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# With --published, the figures are drawn from the result files of the paper in ../data/ instead of a fresh run.
SRC = "../data" if "--published" in sys.argv else "."
OUT = "../figures"
os.makedirs(OUT, exist_ok=True)
J = lambda f: json.load(open(os.path.join(SRC, f)))
R1, RM, RV = J("results.json"), J("results_measure.json"), J("results_vqe.json")
RT, RD, RQ, RS = J("results_duct_trunc_tensor.json"), J("results_duct_trunc_diag.json"), J("results_duct_quantum.json"), J("results_duct_vite_spsa.json")
RN = J("m5/results_duct_noisy_vqe_split.json")
RNW = J("m5/results_duct_vite_newton.json"); RDS = J("m5/results_duct_settings.json")
RTH = J("m5/results_theory.json"); RDST = J("m5/results_dst_circuit_draper.json")
RC, RRV = J("results_resolvent_classical.json"), J("results_resolvent_variational.json")
N40, N10 = J("results_noisy_sweep_it40.json"), J("results_noisy_sweep_it10.json")
S1 = J("summary.json")

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 1.5, "lines.markersize": 4, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})
mk = dict(markeredgecolor="white", markeredgewidth=0.7)
W = 7.0


def label(ax, s):
    ax.text(-0.17, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK, va="bottom")


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.png", dpi=200, bbox_inches="tight")


def richardson(rows, key, nmax):
    rr = [r for r in rows if r["n"] <= nmax]
    a, c = rr[-2], rr[-1]
    ha, hc = 2 / (a["N"] + 1), 2 / (c["N"] + 1)
    return (c[key] * ha ** 2 - a[key] * hc ** 2) / (ha ** 2 - hc ** 2)




# ================================================================== Fig. 3: theory and encodings
fig, axs = plt.subplots(2, 2, figsize=(W, 4.9))
ax = axs.ravel()
# (a) shots vs N with Proposition 3
m1 = [r for r in R1["measure"]["poiseuille"]["rows"] if r["n"] <= 12]
ms = [r for r in RM["schemes"]["poiseuille"] if r["n"] <= 12]
ax[0].loglog([r["N"] for r in m1 if "shots_naive" in r], [r["shots_naive"] for r in m1 if "shots_naive" in r], "-o", color=ORANGE, label="term-wise Pauli", **mk)
ax[0].loglog([r["N"] for r in ms], [r["sine"]["shots"] for r in ms], "-o", color=BLUE, label="sine basis", **mk)
ax[0].loglog([r["N"] for r in ms], [r["clamp2"]["shots"] for r in ms], "-o", color=AQUA, label="spectral register", **mk)
vr = RTH["variance"]["poiseuille"]
ax[0].loglog([r["N"] for r in vr], [((r["sigma_P"] + 2 * r["normBx"]) / (0.01 * r["mean_P"])) ** 2 for r in vr], "--", color=INK, lw=0.8)
ax[0].loglog([r["N"] for r in vr], [(2 * r["sigma_P"] / (0.01 * r["mean_P"])) ** 2 for r in vr], "--", color=INK, lw=0.8, label="Proposition 3")
ax[0].text(350, 1e17, r"$\propto N^{8.3}$", color=INK); ax[0].text(1500, 4e13, r"$\propto N^{3.0}$", color=INK, ha="center")
ax[0].set_xlabel(r"grid points $N$"); ax[0].set_ylabel(r"shots for 1% error in Re$_E$")
ax[0].legend(loc="upper left", fontsize=6.5)
label(ax[0], "a")
# (b) relative bottom gap of H(zeta) at the critical Orr-Sommerfeld eigenvalue
cs = J("m5/results_cond_sectors.json")["rows"]; GS = J("m8/results_gap_spectral.json")
for key, col, lab in [("raw", ORANGE, "grid encoding"), ("pre", BLUE, "grid, preconditioned")]:
    rr = [r for r in cs if key == "pre" or r["n"] <= 9]
    ax[1].loglog([r["N"] for r in rr], [r[key]["gap_in_sector"] for r in rr], "-o", color=col, label=lab, **mk)
for K, sty in [(32, "-o")]:
    ax[1].loglog([r["N"] for r in GS], [r[f"K{K}"]["gap_in_sector"] for r in GS], sty, color=AQUA, label=f"spectral register, {K} modes", **mk)
ax[1].text(560, 1.2e-5, r"$\propto N^{-4.9}$", color=INK); ax[1].text(70, 1e-12, r"$\propto N^{-7.7}$", color=INK)
ax[1].set_xlabel(r"grid points $N$"); ax[1].set_ylabel(r"relative bottom gap of $H(\zeta)$")
ax[1].set_ylim(3e-15, 1e4); ax[1].legend(loc="upper right", fontsize=6.5)
label(ax[1], "b")
# (b) truncation with Proposition 2
for flow, col, lab in [("couette", BLUE, "plane Couette"), ("poiseuille", AQUA, "plane Poiseuille")]:
    tb = RTH["truncation_bound"][flow]
    ax[2].semilogy([r["qubits"] for r in tb], [r["rel_err"] for r in tb], "-o", color=col, label=lab, **mk)
    ax[2].semilogy([r["qubits"] for r in tb], [r["bound_2eps2"] for r in tb], ":", color=col, lw=1.3)
t2 = RT["n6"]["rows"]
ax[2].semilogy([r["qubits"] for r in t2], [abs(r["rel_err"]) for r in t2], "-o", color=ORANGE, label="square duct, tensor register", **mk)
tbd = J("m5/results_duct_trunc_bound.json")["n6"]["rows"]
ax[2].semilogy([r["qubits"] for r in tbd], [r["bound"] for r in tbd], ":", color=ORANGE, lw=1.3)
ax[2].plot([], [], ":", color=INK, lw=1.3, label="bound, Proposition 2")
ax[2].set_xlabel("variational qubits"); ax[2].set_ylabel(r"truncation error in Re$_E$")
ax[2].legend(loc="upper right", fontsize=6.5); ax[2].set_ylim(1e-13, 1e3)
label(ax[2], "c")
# (c) Newton (ratio) update vs regula falsi, duct VITE
for r, col, lab in [("r5", ORANGE, "6 qubits"), ("r4", BLUE, "5 qubits")]:
    six = r == "r5"
    sty = (dict(lw=2.4, markersize=7.0, markerfacecolor="white", markeredgecolor=col, markeredgewidth=1.3)
           if six else dict(lw=1.0, markersize=4.5, **mk))
    v = RS["vite"][r]; Rt = v["Re_target"]
    est = [h["Re"] for h in v["history"][1:]]
    ax[3].semilogy(range(1, len(est) + 1), [abs(e - Rt) / Rt for e in est], "--", marker="s", color=col,
                   label=f"{lab}, regula falsi", **sty)
    vn = RNW[r]; Rt = vn["Re_target"]
    ax[3].semilogy(range(1, len(vn["history"]) + 1), [abs(h["ratio"] - Rt) / Rt for h in vn["history"]], "-", marker="o",
                   color=col, label=f"{lab}, Newton update", **sty)
ax[3].set_xlabel("VITE solves (square duct)"); ax[3].set_ylabel(r"relative error of Re$_E$ estimate")
ax[3].legend(loc="upper right", fontsize=6.5); ax[3].set_ylim(1e-9, 0.3)
label(ax[3], "d")
fig.tight_layout(w_pad=2.0, h_pad=1.4)
save(fig, "fig2_theory_results")

# ================================================================== Fig. 5: correction cost against K
cn = {3: 18, 4: 95, 5: 423, 6: 1783, 7: 7319, 8: 29655}   # CNOT cost of a generic real b-qubit gate (Shende et al.)


def staircase_cost(fname, n):
    """CNOT count of the first staircase circuit at grid exponent n whose column error is below 1e-3."""
    for x in J(fname):
        if x["n"] == n and x["max_col_err"] < 1e-3:
            return x["gates"] * cn[x["k"]]
    return None


S9 = {2 ** k: staircase_cost(f"m5/results_compile_k{k}_r{k}.json", 9) for k in range(3, 9)}
for KK in [160, 192]:
    S9[KK] = staircase_cost(f"m5/results_compile_k8_r8_K{KK}.json", 9)
S10 = {128: staircase_cost("m5/results_compile_k7_r7.json", 10)}
P2 = J("m7/pos2.json"); PM = J("m7/permode.json")
R9 = {r["K"]: r["cx"] for r in P2 if r["n"] == 9}
per9 = R9[128] / 128
for K in [160, 192, 256]:
    R9[K] = K * per9                                      # reflections cost the same per mode, so the count is linear in K
R10 = {128: [r["cx"] for r in P2 if r["n"] == 10 and r["K"] == 128][0]}
per14 = np.mean(PM["14"]["per_mode"])
fig, ax = plt.subplots(1, 1, figsize=(3.3, 2.45))


def draw(a, full):
    a.axvspan(128, 160, color=INK2, alpha=0.12, lw=0)
    Ks = sorted(S9); a.loglog(Ks, [S9[K] for K in Ks], "-o", color=ORANGE, label=r"compiled staircases, $n=9$", zorder=3, **mk)
    Kr = sorted(R9); a.loglog(Kr, [R9[K] for K in Kr], "-s", color=BLUE, label=r"reflections, $n=9$", zorder=2, **mk)
    if full:
        a.loglog([128 * 0.95], list(S10.values()), "v", color=ORANGE, markersize=5, zorder=6, **mk)
        a.loglog([128 * 1.05], list(R10.values()), "^", color=BLUE, markersize=5, zorder=6, **mk)


draw(ax, False)
from matplotlib.lines import Line2D
h, l = ax.get_legend_handles_labels()
h += [Line2D([], [], ls="", marker="v", color=ORANGE, markersize=5, **mk), Line2D([], [], ls="", marker="^", color=BLUE, markersize=5, **mk)]
l += [r"compiled staircases, $n=10$ (inset)", r"reflections, $n=10$ (inset)"]
st = ax.loglog([1024], [per14 * 1024], "*", color=BLUE, markersize=9, markeredgecolor="white", markeredgewidth=0.5)[0]
h.append(st); l.append(r"reflections, $n=14$, $K=1024$")
ins = ax.inset_axes([0.60, 0.06, 0.38, 0.40])
draw(ins, True)
ins.set_xlim(100, 290); ins.set_ylim(9e4, 6.2e5)
ins.set_xticks([128, 160, 192, 256]); ins.set_xticklabels(["128", "160", "192", "256"], fontsize=5.5)
ins.xaxis.set_minor_formatter(NullFormatter()); ins.yaxis.set_minor_formatter(NullFormatter())
ins.set_yticks([1e5, 2e5, 4e5]); ins.set_yticklabels([r"$10^5$", r"$2\times10^5$", r"$4\times10^5$"], fontsize=5.5)
ins.text(143, 4.9e5, "crossover\n$n=9$", color=INK2, fontsize=5, ha="center", va="center")
ins.set_zorder(10)
ins.tick_params(length=2, pad=1); ins.set_facecolor("white")
for sp in ["top", "right"]:
    ins.spines[sp].set_visible(True)
ax.set_xlabel(r"modes per component $K$"); ax.set_ylabel("CNOT gates in the correction")
ax.set_xticks([8, 32, 128, 512]); ax.set_xticklabels(["8", "32", "128", "512"]); ax.xaxis.set_minor_formatter(NullFormatter())
ax.legend(h, l, loc="upper left", fontsize=5.6); ax.set_ylim(2e2, 3e7); ax.set_xlim(6, 1400)
fig.tight_layout()
fig.savefig(f"{OUT}/fig3_circuit_cost.pdf", bbox_inches="tight", dpi=300)
fig.savefig(f"{OUT}/fig3_circuit_cost.png", bbox_inches="tight", dpi=300)
print("Fig. 5 staircases n=9:", S9, "n=10:", S10, "reflections n=9:", R9, "n=10:", R10, "n=14, K=1024:", per14 * 1024)

# ================================================================== Supplementary Fig. 1: grid convergence and conditioning
fig, ax = plt.subplots(1, 2, figsize=(W, 2.4))
ec, ep, osr = R1["energy"]["couette"]["rows"], R1["energy"]["poiseuille"]["rows"], R1["os"]["rows"]
for name, rows, key, nmax, col in [("Couette, energy", ec, "ReE", 10, BLUE), ("Poiseuille, energy", ep, "ReE", 10, ORANGE),
                                   ("Poiseuille, Orr-Sommerfeld", osr, "Rec", 11, AQUA)]:
    ref = richardson(rows, key, nmax)
    rr = [r for r in rows if r["n"] <= (nmax if key == "ReE" else nmax - 1)]
    ax[0].loglog([r["N"] for r in rr], [abs(r[key] - ref) / ref for r in rr], "-o", color=col, label=name, **mk)
ax[0].loglog([8, 48], [0.45 * (x / 8) ** -2 for x in [8, 48]], "--", color=INK2, lw=0.8)
ax[0].text(9, 0.55, r"$\propto N^{-2}$", color=INK2)
ax[0].axhline(0.01, color=INK2, lw=0.6, ls=":")
ax[0].set_xlabel(r"grid points $N=2^n$"); ax[0].set_ylabel("relative error in critical Re")
ax[0].legend(loc="lower left", fontsize=6.5); ax[0].set_ylim(1e-6, 2)
label(ax[0], "a")
cs = J("m5/results_cond_sectors.json")["rows"]
for key, col in [("raw", ORANGE), ("pre", BLUE)]:
    rr = [r for r in cs if key == "pre" or r["n"] <= 9]
    ax[1].loglog([r["N"] for r in rr], [r[key]["gap_in_sector"] for r in rr], "-o", color=col, **mk)
    ax[1].loglog([r["N"] for r in rr], [r[key]["gap_all"] for r in rr], "--o", color=col, lw=0.9, markersize=4,
                 markerfacecolor="white", markeredgecolor=col)
ax[1].plot([], [], "-", color=ORANGE, label="without preconditioning")
ax[1].plot([], [], "-", color=BLUE, label=r"preconditioned with $B$")
ax[1].plot([], [], "-", color=INK2, label="within the critical sector")
ax[1].plot([], [], "--", color=INK2, label="across sectors")
ax[1].text(560, 1.2e-5, r"$\propto N^{-4.9}$", color=INK); ax[1].text(95, 2e-13, r"$\propto N^{-7.7}$", color=INK)
ax[1].set_xlabel(r"grid points $N$"); ax[1].set_ylabel(r"relative bottom gap of $H(\zeta)$")
ax[1].set_ylim(3e-15, 30); ax[1].legend(loc="upper right", fontsize=6.0, ncol=2)
label(ax[1], "b")
fig.tight_layout(w_pad=2)
save(fig, "figS1_grid")

# ================================================================== Supplementary Fig. 2: encodings and duct registers
fig, ax = plt.subplots(1, 2, figsize=(W, 2.9))
pos = [p for p in RV["position_vqe"] if p["flow"] == "couette"]
for n, mkr in [(5, "o"), (6, "s")]:
    pp = [p for p in pos if p["n"] == n]
    ax[0].loglog([p["params"] for p in pp], [abs(p["rel_err"]) for p in pp], "-" + mkr, color=ORANGE,
                 label=f"hardware-efficient, N={2**n}", alpha=1 if n == 5 else 0.6, **mk)
for n, mkr in [(5, "o"), (10, "s")]:
    mm = [r for r in RV["mps"]["couette"] if r["n"] == n and r["rel_err"] > 0]
    ax[0].loglog([r["params"] for r in mm], [abs(r["rel_err"]) for r in mm], "--" + mkr, color=INK2,
                 label=f"MPS truncation, N={2**n}", alpha=1 if n == 5 else 0.6, **mk)
for flow, col in [("couette", BLUE), ("poiseuille", AQUA)]:
    rows = RV["spectral_vqe"][flow]["rows"]
    best = {}
    for r in rows:
        k = r["params"]
        best[k] = min(best.get(k, 1e9), max(abs(r["rel_err_vs_grid"]), 1e-9))
    ks = sorted(best)
    ax[0].loglog(ks, [best[k] for k in ks], "o", color=col, label=f"spectral, {flow}, N=1024", **mk)
ax[0].set_xlabel("variational parameters"); ax[0].set_ylabel(r"relative error in Re$_E$")
ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=6, ncol=2); ax[0].set_ylim(1e-9, 1e6)
label(ax[0], "a")
ax[1].semilogy([r["qubits"] for r in t2], [abs(r["rel_err"]) for r in t2], "-o", color=ORANGE, label="tensor-product register", **mk)
s2 = RD["F1_n6"]["trunc"]
ax[1].semilogy([np.log2(K) + 1 for K, e in s2], [e for K, e in s2], "--o", color=INK2, label="Stokes-mode register", **mk)
ax[1].set_xlabel("variational qubits"); ax[1].set_ylabel(r"truncation error in Re$_E$")
ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=6.5, ncol=1)
label(ax[1], "b")
fig.tight_layout(w_pad=2)
save(fig, "figS2_encodings")

# ================================================================== Supplementary Fig. 3: duct shots against grid size
fig, ax = plt.subplots(1, 1, figsize=(3.4, 2.4))
sh = RV["shots"]["poiseuille"]
ax.loglog([2 ** r["n"] for r in sh], [r["shots_1pct_sine"] for r in sh], "-o", color=BLUE, label="channel, sine basis", **mk)
ax.loglog([2 ** r["n"] for r in sh], [r["shots_1pct_clamped"] for r in sh], "-o", color=AQUA, label="channel, spectral register", **mk)
ax.loglog([r["N"] for r in RDS], [r["shots_split"] for r in RDS], "-o", color=ORANGE, label="square duct, three settings", **mk)
ax.set_xlabel("grid points per direction"); ax.set_ylabel(r"shots for 1% error in Re$_E$")
ax.legend(loc="upper left", fontsize=6.3)
fig.tight_layout()
save(fig, "figS3_duct_shots")

# ================================================================== Fig. 4: benchmarks
SG = J("m5/results_sector_gaps_K.json"); RF6 = J("m5/results_resolvent_vite_full.json")["rows"]
RPAR = J("m5/results_resolvent_vite_parity.json")["combined"]
RDQ = J("results_duct_quantum.json")
w = np.array(RC["w"])
fig, axs = plt.subplots(2, 2, figsize=(W, 4.9)); ax = axs.ravel()
# (a) duct: cost of VQE vs VITE + Newton update
for r, col, lab in [("r4", BLUE, "5 qubits"), ("r5", ORANGE, "6 qubits")]:
    rows = RDQ["vqe_2d"][r]["rows"]
    ax[0].loglog([x["circuit_evals_cumulative"] for x in rows], [x["rel_err"] for x in rows], "--s", color=col,
                 label=f"VQE, {lab}", **mk)
    h = RNW[r]["history"]; cum = np.cumsum([x["evals"] for x in h])
    ax[0].loglog(cum, [x["ratio_rel_err"] for x in h], "-o", color=col, label=f"VITE + Newton, {lab}", **mk)
ax[0].set_xlabel("state preparations"); ax[0].set_ylabel(r"relative error of Re$_E$, square duct")
ax[0].legend(loc="lower left", fontsize=6.0, ncol=2); ax[0].set_ylim(1e-12, 3)
label(ax[0], "a")
# (b) resolvent gain, sectors and VITE
ax[1].semilogy(w, RC["G_ref"], "-", color=INK, lw=0.8, label="full grid (512 points)")
ws_ = SG["w"]
ax[1].semilogy(ws_, SG["K"]["32"]["G_even"], "--", color=AQUA, lw=1.0, label="even sector, 32 modes")
ax[1].semilogy(ws_, SG["K"]["32"]["G_odd"], ":", color=ORANGE, lw=1.3, label="odd sector, 32 modes")
for sec, col, lab in [("even", AQUA, "VITE, even sector"), ("odd", ORANGE, "VITE, odd sector")]:
    pts = [q for q in RPAR if q["sector"] == sec]
    ax[1].semilogy([q["w"] for q in pts], [q["G_vite"] for q in pts], "o", color=col, markersize=4.6, label=lab, **mk)
ax[1].set_xlabel(r"frequency $\omega$"); ax[1].set_ylabel(r"resolvent gain $G(\omega)$")
ax[1].legend(loc="upper right", fontsize=6.0)
label(ax[1], "b")
# (c) error with and without the symmetry split
for q in RPAR:
    if q["sector"] == "odd":
        ax[2].axvspan(q["w"] - 0.0125, q["w"] + 0.0125, color=GRID, lw=0)
ax[2].semilogy([r["w"] for r in RF6], [max(abs(r["rel_err_vs_truncated"]), 1e-12) for r in RF6], "s", color=ORANGE,
               markersize=4, label="one 6-qubit register, no split", **mk)
ax[2].semilogy([q["w"] for q in RPAR], [max(abs(q["rel_err_vs_truncated"]), 1e-12) for q in RPAR], "o", color=AQUA,
               markersize=4, label="two 5-qubit sectors", **mk)
ax[2].set_xlabel(r"frequency $\omega$"); ax[2].set_ylabel("relative error of VITE gain")
ax[2].set_ylim(1e-12, 1); ax[2].legend(loc="upper left", fontsize=6.0)
label(ax[2], "c")
# (d) warm-started sweep under shot noise
b = [q["beta"] for q in N40["points"]]
ax[3].plot(b, [q["Re_truncated"] for q in N40["points"]], "-", color=INK2, lw=1.2, label="exact (4-qubit register)")
ax[3].plot(b, [q["Re_estimate"] for q in N40["points"]], "-o", color=BLUE, label=r"$5.7\times10^6$ shots per point", **mk)
ax[3].plot(b, [q["Re_estimate"] for q in N10["points"]], "-o", color=ORANGE, label=r"$1.7\times10^6$ shots per point", **mk)
ax[3].set_xlabel(r"spanwise wavenumber $\beta$"); ax[3].set_ylabel(r"Re$_E(\beta)$, plane Poiseuille")
ax[3].legend(loc="upper right", fontsize=6.5); ax[3].set_ylim(48.5, 63.5)
label(ax[3], "d")
fig.tight_layout(w_pad=2.0, h_pad=1.4)
save(fig, "fig_benchmarks")

# ================================================================== Supplementary Fig. 4: mode count and in-sector gap
fig, ax = plt.subplots(1, 1, figsize=(3.4, 2.45))
Ks = [8, 16, 32, 64]
ax.loglog(Ks, [RC["spectral"][str(K)]["max_rel_err"] for K in Ks], "-o", color=BLUE, label=r"max error in gain", **mk)
ax.loglog(Ks, [SG["K"][str(K)]["min_gap"] for K in Ks], "-o", color=ORANGE, label="min in-sector gap", **mk)
ax.axhline(SG["grid_min_gap"], color=INK2, lw=0.6, ls=":")
ax.text(8.5, SG["grid_min_gap"] * 2.2, "in-sector gap, full grid", color=INK2, fontsize=6.5)
ax.set_xticks(Ks); ax.set_xticklabels([str(K) for K in Ks]); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel(r"modes $K$"); ax.set_ylim(1e-7, 30)
ax.legend(loc="upper right", fontsize=6.0)
fig.tight_layout()
save(fig, "figS4_resolvent")

# ================================================================== Supplementary Fig. 5: cold-start shot noise
fig, ax = plt.subplots(1, 1, figsize=(3.4, 2.45))
for shots, col in [(1000, ORANGE), (10000, BLUE)]:
    first = True
    for run in [r for r in RN["runs"] if r["shots"] == shots]:
        t = run["trajectory"]
        ax.loglog([q["shots_total"] for q in t], [abs(q["rel_err"]) for q in t], "-", color=col, lw=0.9, alpha=0.8,
                  label=f"{shots} shots per expectation" if first else None)
        first = False
ax.set_xlabel("cumulative shots"); ax.set_ylabel(r"relative error in Re$_E$ (exact, of iterate)")
ax.legend(loc="upper right", fontsize=6.5)
fig.tight_layout()
save(fig, "figS5_shot_noise")

# ================================================================== Supplementary Fig. 6: hardware noise
RNZ = J("m6/results_noise.json")
fig, ax = plt.subplots(1, 2, figsize=(W, 2.9))
p2 = [r["p2"] for r in RNZ["rows"]]
for key, lab, col, mkr in [("R_raw_rel", "raw", INK2, "o"), ("R_ro_rel", "readout inversion (RO)", ORANGE, "o"),
                           ("R_cal_rel", "RO + calibration rescaling", AQUA, "s"),
                           ("R_zne_rel", "RO + extrapolation", BLUE, "D"),
                           ("R_hybrid_rel", "RO + noise floor + extrapolation", "#7a4fd6", "^")]:
    v = [r[key] for r in RNZ["rows"]]
    ax[0].loglog(p2, [abs(x) for x in v], "-", color=col, lw=1.2, label=lab)
    ax[0].loglog([a for a, x in zip(p2, v) if x >= 0], [x for x in v if x >= 0], mkr, color=col, **mk)
    ax[0].loglog([a for a, x in zip(p2, v) if x < 0], [-x for x in v if x < 0], mkr, color=col, mfc="white", markeredgewidth=1.0)
ax[0].axhline(0.01, color=INK2, lw=0.6, ls=":"); ax[0].text(1.05e-4, 0.0125, "1%", color=INK2, fontsize=6.5)
ax[0].set_xlabel(r"two-qubit error rate $p_2$"); ax[0].set_ylabel(r"relative error of Re$_E$ (magnitude)")
h_, l_ = ax[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="upper center", ncol=3, fontsize=6.2, frameon=False, bbox_to_anchor=(0.5, 1.0))
label(ax[0], "a")
sv = RNZ["sensitivity_vs_K"]
Ks = [s_["K"] for s_ in sv]
ax[1].loglog(Ks, [s_["sensitivity"] for s_ in sv], "-o", color=BLUE, label=r"noise sensitivity $\bar D/\langle D\rangle$", **mk)
ax[1].loglog([4, 64], [8.78 * (k / 4) ** 4 for k in [4, 64]], "--", color=BLUE, lw=0.8, label=r"$\propto K^4$")
tb = RTH["truncation_bound"]["poiseuille"]
ax[1].loglog([2 ** r["r"] for r in tb], [r["rel_err"] for r in tb], "-s", color=AQUA, label=r"truncation error in Re$_E$", **mk)
ax[1].set_xlabel(r"modes per component $K$")
ax[1].legend(loc="upper left", fontsize=6.3)
from matplotlib.ticker import FixedLocator, FixedFormatter
ax[1].xaxis.set_major_locator(FixedLocator(Ks)); ax[1].xaxis.set_major_formatter(FixedFormatter([str(k) for k in Ks]))
ax[1].xaxis.set_minor_formatter(NullFormatter())
label(ax[1], "b")
fig.tight_layout(w_pad=2, rect=(0, 0, 1, 0.88))
save(fig, "fig_noise")

# ================================================================== Fig. 6: scaling of qubits and unknowns
fig, ax = plt.subplots(1, 2, figsize=(W, 2.4))
rr = np.arange(1, 11); K = 2.0 ** rr
for d, Nf, col in [(1, 2, BLUE), (2, 2, AQUA), (3, 3, ORANGE)]:
    q = int(np.ceil(np.log2(Nf))) + d * rr; unk = Nf * K ** d
    ax[0].semilogx(K, q, "-o", color=col, label=f"{d}D, {Nf} fields", base=2, **mk)
    ax[1].loglog(K, unk, "-o", color=col, label=f"{d}D, {Nf} fields", base=2, **mk)
for a_ in ax:
    a_.set_xlabel("modes per direction")
    a_.set_xticks([2, 8, 32, 128, 512]); a_.set_xticklabels(["2", "8", "32", "128", "512"]); a_.xaxis.set_minor_formatter(NullFormatter())
ax[0].plot([1024], [32], "*", color=ORANGE, markersize=10, markeredgecolor="white", markeredgewidth=0.5)
ax[0].annotate("triglobal: 32 qubits", (1024, 32), xytext=(40, 30), fontsize=6.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
ax[0].set_ylabel("register qubits"); ax[0].legend(loc="upper left", fontsize=6.5); ax[0].set_ylim(0, 36)
label(ax[0], "a")
ax[1].set_yscale("log", base=10)
ax[1].axhspan(1e9, 1e12, color=GRID, lw=0); ax[1].text(2.3, 2.2e9, "beyond matrix-free eigensolvers", color=INK2, fontsize=6.5)
ax[1].plot([1024], [3 * 2.0 ** 30], "*", color=ORANGE, markersize=10, markeredgecolor="white", markeredgewidth=0.5)
ax[1].annotate(r"triglobal: $3\times10^9$", (1024, 3 * 2.0 ** 30), xytext=(30, 2e10), fontsize=6.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
ax[1].set_ylabel("unknowns of the truncated problem"); ax[1].set_ylim(1, 1e12)
label(ax[1], "b")
fig.tight_layout(w_pad=2)
save(fig, "fig_scaling")
print("all figures written")
