"""Hardware-noise study, part 4: noise-floor mitigation of the dissipation setting (Proposition 4b).
The optimum has negligible weight in the highest-dissipation modes, so their measured populations estimate
the depolarizing floor b = lambda/d; then <D> = (sum_i p_i d_i - b sum_i d_i)/(1 - d b) and <-P> is divided by
(1 - d b) and by the calibration contrast f of the production circuit. One noise level, no extrapolation."""
import json, numpy as np
exec(open("m6_common.py").read())
pop = c ** 2
order = np.argsort(d)
tail = order[-4:]                                   # four highest-dissipation register states
print("ideal populations of tail modes:", pop[tail])
R = json.load(open("./m6/results_noise.json"))
for row in R["rows"]:
    p1, p2, pm = row["p1"], row["p2"], row["pm"]
    pD, oD = probs(qcD, p1, p2, measD)
    q = readout(readout(pD, oD, pm), oD, pm, invert=True)
    # map distribution to register index
    T_ = q.reshape((2,) * len(oD)); pr = np.zeros(2 ** nq)
    for idx in np.ndindex(*T_.shape):
        bits = dict(zip(oD, idx)); pr[sum(bits[qq] << qq for qq in range(nq))] += T_[idx]
    b = max(pr[tail].mean(), 0.0); dim = 2 ** nq
    lam_s = dim * b
    D_floor = (pr @ d - b * d.sum()) / (1 - lam_s)
    P_floor = row["P_ro"] / (1 - lam_s) / row["contrast_f"]
    row["lambda_state_est"] = lam_s
    row["R_floor"] = D_floor / -P_floor
    row["R_floor_rel"] = (row["R_floor"] - ReK) / ReK
    row["D_floor_rel"] = D_floor / R["D0"] - 1
    print(f"p2={p2:.0e}: lambda_s={lam_s:.2e}  D_floor bias {row['D_floor_rel']:+.2e}  R_floor {row['R_floor_rel']:+.3e}  (zne {row['R_zne_rel']:+.3e})")
json.dump(R, open("./m6/results_noise.json", "w"), indent=1)
