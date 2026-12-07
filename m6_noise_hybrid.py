"""Hardware-noise study, part 5: hybrid mitigation = readout inversion + noise-floor subtraction for the
dissipation setting + zero-noise extrapolation for the production setting."""
import json, numpy as np
exec(open("m6_common.py").read())
R = json.load(open("./m6/results_noise.json"))
pop = c ** 2; tail = np.argsort(d)[-4:]
for row in R["rows"]:
    p1, p2, pm = row["p1"], row["p2"], row["pm"]
    Pv = []
    for s_ in [1, 2, 3]:
        pP, oP = probs(qcP, s_ * p1, s_ * p2, measP)
        Pv.append(expect_P(readout(readout(pP, oP, pm), oP, pm, invert=True), oP))
    Pz = 3 * Pv[0] - 3 * Pv[1] + Pv[2]
    Pl = 2 * Pv[0] - Pv[1]                                    # linear extrapolation (scales 1, 2)
    lam_s = row["lambda_state_est"]
    D_floor = R["D0"] * (1 + row["D_floor_rel"])
    row["P_zne_rel"] = Pz / R["P0"] - 1
    row["R_hybrid"] = D_floor / -Pz; row["R_hybrid_rel"] = row["R_hybrid"] / ReK - 1
    row["R_hybrid_lin"] = D_floor / -Pl; row["R_hybrid_lin_rel"] = row["R_hybrid_lin"] / ReK - 1
    print(f"p2={p2:.0e}: P_zne bias {row['P_zne_rel']:+.2e}  R_hybrid {row['R_hybrid_rel']:+.3e}  (linear {row['R_hybrid_lin_rel']:+.3e})  zne-all {row['R_zne_rel']:+.3e}")
json.dump(R, open("./m6/results_noise.json", "w"), indent=1)
