"""Tc from the Eliashberg functions in simulation/, with the Allen-Dynes formula.

LiGa2Rh, a measured superconductor, is the control for the unmeasured LiGa2Ru.
The q222 folders repeat the last step with only the 2x2x2 part of the phonon grid.
Writes results/simulation.json.
"""
import json

import numpy as np
from scipy.optimize import brentq

from common import ROOT

RY_IN_K = 157887.51
CONTROL, CONTROL_TC = "LiGa2Rh", 2.4        # Carnicom et al. 2019
SMEARINGS = range(2, 8)                     # 0.010 to 0.035 Ry
REFERENCE = 4                               # 0.020 Ry


def moments(name, i):
    """Coupling strength, logarithmic and root-mean-square phonon temperature (K)."""
    a = []
    for line in (ROOT / "simulation" / name / f"a2F.dos{i}").read_text().splitlines():
        try:
            a.append([float(x) for x in line.split()[:2]])
        except ValueError:                  # header and footer
            continue
    w, g = np.array([r for r in a if len(r) == 2]).T
    w = w * RY_IN_K
    step = w[1] - w[0]
    w, g = w[w > 10], g[w > 10]
    lam = 2 * np.sum(g / w) * step
    return lam, np.exp(2 / lam * np.sum(g * np.log(w) / w) * step), np.sqrt(2 / lam * np.sum(g * w) * step)


def allen_dynes(lam, wlog, w2, mu):
    l1 = 2.46 * (1 + 3.8 * mu)
    l2 = 1.82 * (1 + 6.3 * mu) * w2 / wlog
    f1 = (1 + (lam / l1) ** 1.5) ** (1 / 3)
    f2 = 1 + (w2 / wlog - 1) * lam ** 2 / (lam ** 2 + l2 ** 2)
    return f1 * f2 * wlog / 1.2 * np.exp(-1.04 * (1 + lam) / (lam - mu * (1 + 0.62 * lam)))


def main():
    names = sorted(p.name for p in (ROOT / "simulation").iterdir() if (p / "a2F.dos1").exists())
    scale = {}
    for i in SMEARINGS:                     # factor on the coupling that gives the control its measured Tc
        lam, wl, w2 = moments(CONTROL, i)
        scale[i] = brentq(lambda s: allen_dynes(lam * s, wl, w2, 0.13) - CONTROL_TC, 0.3, 1.5)
    out = {}
    for n in names:
        m = {i: moments(n, i) for i in SMEARINGS}
        cal = [allen_dynes(m[i][0] * scale[i], *m[i][1:], 0.13) for i in SMEARINGS]
        lam, wl, w2 = m[REFERENCE]
        out[n] = dict(coupling=round(lam, 2), omega_log_K=round(wl),
                      tc_mu_0_10=round(allen_dynes(lam, wl, w2, 0.10), 1), tc_mu_0_13=round(allen_dynes(lam, wl, w2, 0.13), 1),
                      tc_mu_0_10_range=[round(f([allen_dynes(*m[i], 0.10) for i in SMEARINGS]), 1) for f in (min, max)],
                      tc_mu_0_10_coarse_2x2x2_grid=round(allen_dynes(*moments(f"{n}/q222", REFERENCE), 0.10), 1),
                      tc_scaled_to_control=round(cal[REFERENCE - 2], 1),
                      tc_scaled_to_control_range=[round(min(cal), 1), round(max(cal), 1)])
    out = dict(control=dict(compound=CONTROL, tc_measured=CONTROL_TC, coupling_scale=round(scale[REFERENCE], 2)), compounds=out)
    print(json.dumps(out, indent=1))
    (ROOT / "results" / "simulation.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
