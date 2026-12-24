"""Formula parsing, charge check and the 81 UCI features, shared by all scripts."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
TOKEN = re.compile(r"([A-Z][a-z]?)([0-9]*\.?[0-9]*)")
PROPS = ["atomic_mass", "fie", "atomic_radius", "Density", "ElectronAffinity",
         "FusionHeat", "ThermalConductivity", "Valence"]
STATS = ["mean", "wtd_mean", "gmean", "wtd_gmean", "entropy", "wtd_entropy",
         "range", "wtd_range", "std", "wtd_std"]


def parse(formula):
    out = {}
    for el, n in TOKEN.findall(formula):
        out[el] = out.get(el, 0.0) + (float(n) if n else 1.0)
    return out


def fmt(comp):
    return "".join(f"{e}{v:.4f}".rstrip("0").rstrip(".") for e, v in comp.items())


def load():
    u = pd.read_csv(RAW / "unique_m.csv", low_memory=False)
    t = pd.read_csv(RAW / "train.csv")
    assert (u.critical_temp == t.critical_temp).all()
    return u, t


# Lowest common oxidation state of each cation. Using the lowest one makes the
# "too little oxygen" test conservative: any other choice needs more oxygen.
MIN_CHARGE = {
    **dict.fromkeys(["Li", "Na", "K", "Rb", "Cs", "Ag", "Tl", "Au"], 1),
    **dict.fromkeys(["Be", "Mg", "Ca", "Sr", "Ba", "Pb", "Zn", "Cd", "Sn", "Ni", "Co", "Fe",
                     "Mn", "Eu", "Pd", "Pt", "Cr"], 2),
    **dict.fromkeys(["Y", "Sc", "La", "Ce", "Pr", "Nd", "Sm", "Gd", "Tb", "Dy", "Ho", "Er",
                     "Tm", "Yb", "Lu", "Bi", "Al", "Ga", "In", "B", "Sb", "Ti", "V", "Ru",
                     "Rh"], 3),
    **dict.fromkeys(["Zr", "Hf", "Th", "Ge", "Si", "Nb", "Ta", "Mo", "W", "Re", "Ir", "Os"], 4),
    "Hg": 0, "C": 4,
}
MAX_ANION = {"O": 2, "F": 1, "Cl": 1, "Br": 1, "I": 1, "S": 2, "Se": 2, "Te": 2,
             "N": 3, "P": 3, "As": 3, "H": 1}


def copper_valence_ceiling(comp):
    """Largest average Cu valence the formula allows, or None if not a Cu oxide.

    Cu is never below +1 in an oxide, so a ceiling under +1 cannot be a real compound.
    """
    if "Cu" not in comp or "O" not in comp:
        return None
    neg = sum(MAX_ANION[e] * v for e, v in comp.items() if e in MAX_ANION)
    pos = 0.0
    for e, v in comp.items():
        if e == "Cu" or e in MAX_ANION:
            continue
        if e not in MIN_CHARGE:
            return None
        pos += MIN_CHARGE[e] * v
    return (neg - pos) / comp["Cu"]


def element_properties(u, t):
    """Recover the element property table behind train.csv (it is not shipped with it).

    mean_* and wtd_mean_* are linear in the element properties, so least squares is exact.
    """
    els = list(u.columns[:86])
    X = u[els].to_numpy(float)
    pres = (X > 0).astype(float)
    A = np.vstack([pres / pres.sum(1, keepdims=True), X / X.sum(1, keepdims=True)])
    used = pres.sum(0) > 0
    table = pd.DataFrame(index=[e for e, k in zip(els, used) if k])
    for p in PROPS:
        y = np.r_[t[f"mean_{p}"], t[f"wtd_mean_{p}"]]
        table[p] = np.linalg.lstsq(A[:, used], y, rcond=None)[0]
    return table


def _entropy(p):
    return -np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0).sum(1)


def features(comps, props):
    """The 81 features of Hamidieh (2018) for a list of {element: amount}."""
    els = list(props.index)
    X = np.array([[c.get(e, 0.0) for e in els] for c in comps])
    on = X > 0
    F = X / X.sum(1, keepdims=True)
    out = {"number_of_elements": on.sum(1)}
    for p in PROPS:
        T = np.where(on, props[p].to_numpy(), 0.0)
        logT = np.where(on, np.log(np.where(on, T, 1)), 0)
        n = on.sum(1)
        FT = F * T
        mean, wmean = T.sum(1) / n, FT.sum(1)
        nan = np.where(on, T, np.nan)
        fnan = np.where(on, FT, np.nan)
        vals = [mean, wmean, np.exp(logT.sum(1) / n), np.exp((F * logT).sum(1)),
                _entropy(T / T.sum(1, keepdims=True)),
                _entropy(FT / FT.sum(1, keepdims=True)),
                np.nanmax(nan, 1) - np.nanmin(nan, 1),
                np.nanmax(fnan, 1) - np.nanmin(fnan, 1), np.nanstd(nan, 1),
                np.sqrt((F * (T - wmean[:, None]) ** 2).sum(1))]
        out.update({f"{s}_{p}": v for s, v in zip(STATS, vals)})
    return pd.DataFrame(out)
