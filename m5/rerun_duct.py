"""Re-runs of the duct variational solvers with the two changes adopted in the paper:
 (1) VITE with the Newton (ratio) Reynolds-number update of Proposition 1: Re <- <D>/<-P> of the converged state;
 (2) noisy-gradient VQE with the production split into two settings (P_uv, P_uw) that need no
     position-controlled rotation; D gets `shots`, each production setting shots/2 (same budget as before).
Writes m5/results_duct_vite_newton.json and m5/results_duct_noisy_vqe_split.json."""
import sys, json, time, os
os.chdir("."); sys.path.insert(0, ".")
import numpy as np
src = open("duct_vite_spsa.py").read()
head = src.split("R = {\"vite\"")[0]
ns = {}; exec(head, ns)
T0 = time.time(); log = lambda *a: print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)
lu, nu, C, d = ns["lu"], ns["nu"], ns["C"], ns["d"]
growth_circuit, n_params, vite = ns["growth_circuit"], ns["n_params"], ns["vite"]
rng = np.random.default_rng(99)
R = {}
for r in [4, 5]:
    K, m = 2 ** r, r + 1
    Dk, Pk = ns["ns"]["truncated"](lu, nu, C, K)
    Re_t = ns["ns"]["ReK"](Dk, Pk)
    theta = np.concatenate([rng.uniform(-0.5, 0.5, m), rng.normal(0, 0.05, n_params(m, 1) - m)]); n_layers = 1
    growth, hist, tot_steps, tot_evals = [], [], 0, 0
    Re_c = 0.9 * Re_t
    for it in range(10):
        H = np.diag(Dk) / Re_c + Pk
        E, var, theta, n_layers, st, ev = vite(H, m, theta, n_layers, growth=growth)
        tot_steps += st; tot_evals += ev
        psi = growth_circuit(theta[None, :], m, n_layers)[0]
        ratio = (psi @ (Dk * psi)) / (-(psi @ Pk @ psi))
        hist.append({"Re": Re_c, "lambda_min": E, "var": var, "layers": n_layers, "params": len(theta), "steps": st,
                     "evals": ev, "ratio": ratio, "ratio_rel_err": (ratio - Re_t) / Re_t})
        log(f"r={r} it={it} Re={Re_c:.8f} lam={E:.2e} ratio={ratio:.8f} relerr={(ratio-Re_t)/Re_t:.2e} steps={st} P={len(theta)}")
        if abs(ratio - Re_c) / Re_t < 1e-9:
            break
        Re_c = ratio
    R[f"r{r}"] = {"K": K, "qubits": m, "Re_target": Re_t, "Re_final": hist[-1]["ratio"],
                  "rel_err": (hist[-1]["ratio"] - Re_t) / Re_t, "history": hist, "growth": growth,
                  "total_steps": tot_steps, "total_state_evals": tot_evals, "final_params": len(theta), "final_layers": n_layers}
    log(f"r={r} final rel {R[f'r{r}']['rel_err']:.2e} evals {tot_evals} updates {len(hist)}")
json.dump(R, open("m5/results_duct_vite_newton.json", "w"), indent=1, default=float)

# ------------------------------------------------ noisy VQE with split production settings
noisy = src[src.index("# ---------------------------------------------------------------- noisy-gradient VQE"):src.index("def sampled_DP")]
exec(noisy, ns)
circuit, exact_DP = ns["circuit"], None
r, K, m, L = 4, 16, 5, 4
Dk, Pk = ns["ns"]["truncated"](lu, nu, C, K); Re_t = ns["ns"]["ReK"](Dk, Pk)
NN = d.Ny * d.Nz; Tu, Tvw = ns["Su"][:, :K], d.G @ ns["Psi"][:, :K]
P_ = (L + 1) * m
rng = np.random.default_rng(314)

def sampled_DP(c, shots):
    c = c / np.linalg.norm(c)
    Dh = rng.choice(Dk, size=shots, p=c ** 2).mean()
    u = Tu @ c[:K]; vw = Tvw @ c[K:]; v, w = vw[:NN], vw[NN:]
    nrm = u @ u + v @ v + w @ w
    est = 0.0
    for Ug, z in [(d.Uy, v), (d.Uz, w)]:          # pair setting: outcome +-Ug/2 on (u, z), 0 on the third component
        third = nrm - u @ u - z @ z
        probs = np.concatenate([(u + z) ** 2 / 2, (u - z) ** 2 / 2, [third]]) / nrm
        vals = np.concatenate([Ug / 2, -Ug / 2, [0.0]])
        est += rng.choice(vals, size=shots // 2, p=probs / probs.sum()).mean()
    return Dh, -est          # <P> (negative production)

def exact_DP(c):
    return c @ (Dk * c), c @ Pk @ c

out = {"Re_target": Re_t, "runs": [], "settings": "D (shots) + P_uv (shots/2) + P_uw (shots/2)"}
for shots in [1000, 10000]:
    for start in range(4):
        th = rng.uniform(-np.pi / 2, np.pi / 2, P_); mom = np.zeros(P_); vel = np.zeros(P_)
        b1, b2, total, traj = 0.9, 0.999, 0, []
        for k in range(300):
            lr = 0.06 / (1 + k / 100)
            cs = circuit(np.vstack([th, th + np.pi / 2 * np.eye(P_), th - np.pi / 2 * np.eye(P_)]), m, L)
            DP = np.array([sampled_DP(cc, shots) for cc in cs]); total += 2 * shots * len(cs)
            D0, P0 = DP[0]
            gD = (DP[1:P_ + 1, 0] - DP[P_ + 1:, 0]) / 2; gP = (DP[1:P_ + 1, 1] - DP[P_ + 1:, 1]) / 2
            grad = -(gP * D0 - P0 * gD) / D0 ** 2
            mom = b1 * mom + (1 - b1) * grad; vel = b2 * vel + (1 - b2) * grad ** 2
            th = th - lr * (mom / (1 - b1 ** (k + 1))) / (np.sqrt(vel / (1 - b2 ** (k + 1))) + 1e-12)
            if k % 50 == 49:
                De, Pe = exact_DP(cs[0]); traj.append({"iter": k + 1, "shots_total": total, "rel_err": (De / abs(Pe) - Re_t) / Re_t})
        c = circuit(th[None, :], m, L)[0]
        Dh, Ph = sampled_DP(c, 10 ** 5); est = Dh / abs(Ph)
        De, Pe = exact_DP(c); true = De / abs(Pe)
        out["runs"].append({"shots": shots, "start": start, "estimate_1e5": est, "Re_true": true,
                            "rel_err_true": (true - Re_t) / Re_t, "total_shots": total + 2 * 10 ** 5, "trajectory": traj})
        log(f"shots={shots} start={start} true rel={(true-Re_t)/Re_t:.2e} est={est:.3f} total={total:.2e}")
for shots in [1000, 10000]:
    rs = [x for x in out["runs"] if x["shots"] == shots]
    best = min(rs, key=lambda x: x["estimate_1e5"])
    out[f"selected_{shots}"] = {"rel_err_true": best["rel_err_true"], "estimate": best["estimate_1e5"],
                                "median_rel_err": float(np.median([x["rel_err_true"] for x in rs])),
                                "total_shots_all_starts": sum(x["total_shots"] for x in rs)}
    log("selected", shots, out[f"selected_{shots}"])
json.dump(out, open("m5/results_duct_noisy_vqe_split.json", "w"), indent=1, default=float)
