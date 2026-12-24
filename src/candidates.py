"""Untested compounds that published calculations expect to superconduct.

1. Join published electron-phonon Tc values (Cerqueira et al. 2023; Choudhary & Garrity 2022)
   to SuperCon by composition, to see which were ever measured.
2. Score the calculations, and a composition model trained on the repaired data, on the measured ones.
3. List the unmeasured ones. Writes data/candidates.csv and results/candidates_check.json.
"""
import json
import re
from functools import reduce
from math import gcd

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import roc_auc_score

from common import RAW, ROOT, features, parse
from link import official

LINE = re.compile(r"formula is (\S+) \. The\s+Tc_supercon is ([\d.]+?)\.? ")
MAGNETIC = re.compile(r"Mn|Fe|Co(?![a-z])|Ni|Cr|Ce|Pr|Nd|Sm|Eu|Gd|Tb|Dy|Ho|Er|Tm|Yb")
RADIOACTIVE_OR_TOXIC = re.compile(r"Tc|Pm|U|Pu|Np|Th|Be|Pa|Ac")
CPU = dict(n_estimators=300, min_samples_leaf=2, random_state=0, n_jobs=-1)


def reduced(c):
    """Whole-number formula with sorted elements, or None. Fractions are scaled up to 6 times."""
    for m in range(1, 7):
        v = [x * m for x in c.values()]
        if v and all(abs(x - round(x)) < 0.002 and round(x) > 0 for x in v):
            g = reduce(gcd, [round(x) for x in v])
            return "".join(f"{e}{round(x) // g if round(x) // g > 1 else ''}" for e, x in sorted(zip(c, v)))
    return None


def computed():
    rows = []
    for name, source in (("alex", "Cerqueira2023"), ("jarvis_dft", "Choudhary2022")):
        for part in ("train", "test"):
            d = pd.read_parquet(RAW / "computed" / f"{name}-{part}.pq")
            for text, cell in zip(d.input, d.output):
                f, tc = LINE.search(text).groups()
                n = len([x for x in cell.split("\n")[2:] if x.strip()])
                rows.append((source, f, reduced(parse(f)), float(tc), n))
    return pd.DataFrame(rows, columns=["source", "formula", "reduced", "tc_computed", "atoms"])


def measured():
    o, _ = official()
    cols = [f"m{a}{n}" for a in "abcdefghij" for n in "12"]
    oxide = o.element.fillna("").str.contains(r"O(?![sd])")
    plain = re.compile(r"(?:[A-Z][a-z]?\d*)+")
    out = []
    for r, ox, f in zip(o[cols].to_numpy(), oxide, o.element.fillna("")):
        if ox:                                  # oxygen is not in the m columns
            out.append(reduced(parse(f)) if plain.fullmatch(f) else None)
            continue
        c = {}
        try:
            for e, n in zip(r[::2], r[1::2]):
                if isinstance(e, str) and isinstance(n, str):
                    c[e.strip()] = c.get(e.strip(), 0) + float(n)
        except ValueError:
            c = {}
        out.append(reduced(c))
    tc = o[["tc", "tcsus", "t1", "t2", "t3"]].apply(pd.to_numeric, errors="coerce").max(axis=1)
    d = pd.DataFrame(dict(reduced=out, tc=tc, tcn=pd.to_numeric(o.tcn, errors="coerce"))).dropna(subset=["reduced"])
    return d.groupby("reduced").agg(tc_measured=("tc", "median"), tested_to=("tcn", "min"), records=("tc", "size"))


def nearest_records():
    """Element set -> [(fractions, formula, Tc or None, tested down to)], oxygen-free SuperCon records."""
    o, _ = official()
    cols = [f"m{a}{n}" for a in "abcdefghij" for n in "12"]
    tc = o[["tc", "tcsus", "t1", "t2", "t3"]].apply(pd.to_numeric, errors="coerce").max(axis=1)
    low = pd.to_numeric(o.tcn, errors="coerce")
    out = {}
    for r, f, t, n in zip(o[cols].to_numpy(), o.element.fillna(""), tc, low):
        c = {}
        try:
            for e, x in zip(r[::2], r[1::2]):
                if isinstance(e, str) and isinstance(x, str):
                    c[e.strip()] = c.get(e.strip(), 0) + float(x)
        except ValueError:
            continue
        if re.search(r"O(?![sd])", f):
            try:
                c = parse(f)
            except Exception:
                continue
        total = sum(c.values()) if c else 0
        if total > 0 and (t == t or n == n):
            out.setdefault(frozenset(c), []).append(({e: x / total for e, x in c.items()}, f, t, n))
    return out


def nearest(formula, records):
    c = parse(formula)
    total = sum(c.values())
    best = None
    for q, f, t, n in records.get(frozenset(c), []):
        d = sum(abs(c[e] / total - q[e]) for e in c) / 2
        if best is None or d < best[0]:
            best = (round(d, 3), f, t, n)
    return best or ("", "", "", "")


# Plain density-functional theory, used for all the computed values, is known to be unreliable here:
# open 3d or 4d shells (and Ag2+) in oxides and fluorides can make the real compound a magnet or an insulator.
CORRELATED = re.compile(r"^(?=.*(Ti|V|Cu|Ag|Rh|Ir|Os|Ru|Mo|Nb))(?=.*(O(?!s)|F(?!e)))")


def training(props):
    r = pd.read_csv(ROOT / "data" / "repaired.csv", keep_default_na=False)
    r = r[r.action != "drop"]
    s = pd.read_csv(ROOT / "data" / "stanev_audit.csv", keep_default_na=False, dtype=str)
    zero = s[s.zero_basis.isin(["tested_not_found", "comment_says_not_superconducting"])]["name"]
    comps = [parse(f) for f in list(np.where(r.repaired_material != "", r.repaired_material, r.material)) + list(zero)]
    y = np.r_[r.critical_temp.astype(float), np.zeros(len(zero))]
    ok = np.array([bool(c) and all(e in props.index for e in c) for c in comps])
    return [c for c, k in zip(comps, ok) if k], np.log1p(y[ok])


def main():
    props = pd.read_csv(ROOT / "data" / "element_properties.csv", index_col=0)
    best = computed().dropna().sort_values("tc_computed", ascending=False).drop_duplicates("reduced")
    best = best[[all(e in props.index for e in parse(f)) for f in best.reduced]]
    best = best.merge(measured(), left_on="reduced", right_index=True, how="left")
    comps, y = training(props)
    X = features(comps, props).to_numpy()
    F = features([parse(f) for f in best.reduced], props).to_numpy()

    # check: element combinations of the measured compounds are held out of training
    seen = best.records.notna() & ((best.tc_measured > 0) | best.tested_to.notna())
    held = {frozenset(parse(f)) for f in best[seen].reduced}
    keep = np.array([frozenset(c) not in held for c in comps])
    t = best[seen].assign(ml=np.expm1(ExtraTreesRegressor(**CPU).fit(X[keep], y[keep]).predict(F[seen.to_numpy()])))
    t["tc"] = t.tc_measured.fillna(0)

    def count(g):
        return dict(compounds=len(g), superconduct=int((g.tc > 0).sum()), at_least_5K=int((g.tc >= 5).sum()))
    out = dict(measured_compounds=count(t), computed_5K=count(t[t.tc_computed >= 5]),
               computed_5K_and_model_3K=count(t[(t.tc_computed >= 5) & (t.ml >= 3)]),
               computed_5K_and_model_below_3K=count(t[(t.tc_computed >= 5) & (t.ml < 3)]),
               spearman=dict(computed=round(t.tc.corr(t.tc_computed, method="spearman"), 2),
                             model=round(t.tc.corr(t.ml, method="spearman"), 2)),
               auc_at_least_5K=dict(computed=round(roc_auc_score(t.tc >= 5, t.tc_computed), 2),
                                    model=round(roc_auc_score(t.tc >= 5, t.ml), 2)))

    out["computed_5K_by_source"] = {k: count(g) for k, g in t[t.tc_computed >= 5].groupby("source")}

    best["tc_model"] = np.expm1(ExtraTreesRegressor(**CPU).fit(X, y).predict(F))
    mp = pd.concat([pd.read_csv(RAW / "computed" / f"mp20_{p}.csv") for p in ("train", "val", "test")])
    mp["reduced"] = [reduced(parse(f)) for f in mp.pretty_formula]
    mp = mp.sort_values("e_above_hull").drop_duplicates("reduced").set_index("reduced")
    s2 = pd.read_csv(ROOT / "data" / "supercon2_audit.csv", keep_default_na=False, low_memory=False)
    in_s2 = {reduced(parse(f)) for f in s2.formula}
    systems = pd.Series([frozenset(c) for c in comps]).value_counts()
    c = best[best.records.isna() & (best.tc_computed >= 5) & best.reduced.isin(mp.index) & ~best.reduced.isin(in_s2)
             & ~best.reduced.str.contains(MAGNETIC) & ~best.reduced.str.contains(RADIOACTIVE_OR_TOXIC)].copy()
    c["mp_id"], c["e_above_hull"], c["band_gap"] = (c.reduced.map(mp[k]) for k in ("material_id", "e_above_hull", "band_gap"))
    c = c[(c.e_above_hull <= 0.03) & (c.band_gap == 0)]
    c["same_elements_records"] = [int(systems.get(frozenset(parse(f)), 0)) for f in c.reduced]
    records = nearest_records()
    near = [nearest(f, records) for f in c.reduced]
    c["nearest_distance"], c["nearest_record"], c["nearest_tc"], c["nearest_tested_to"] = zip(*near)
    c["dft_unreliable"] = c.reduced.map(lambda f: bool(CORRELATED.search(f))).astype(int)
    # C: the same elements in almost the same proportions were already measured, so it is not really untested
    close = pd.to_numeric(c.nearest_distance, errors="coerce") <= 0.05
    c["tier"] = np.select([close, c.tc_model >= 3], ["C", "A"], "B")
    c = c.sort_values(["tier", "tc_model"], ascending=[True, False]).round({"tc_model": 2, "e_above_hull": 4})
    c = c[["formula", "tier", "tc_computed", "tc_model", "source", "atoms", "mp_id", "e_above_hull", "dft_unreliable",
           "same_elements_records", "nearest_record", "nearest_distance", "nearest_tc", "nearest_tested_to"]]
    c.to_csv(ROOT / "data" / "candidates.csv", index=False)
    k = c[c.tier == "C"]
    out["nearly_measured"] = dict(compounds=len(k), median_computed=round(k.tc_computed.median(), 1),
                                  nearest_record_at_least_5K=int((pd.to_numeric(k.nearest_tc) >= 5).sum()),
                                  nearest_record_at_least_1K=int((pd.to_numeric(k.nearest_tc) >= 1).sum()))
    out["candidates"] = c.tier.value_counts().to_dict()
    out["candidates"]["dft_unreliable"] = int(c.dft_unreliable.sum())
    print(json.dumps(out, indent=1))
    (ROOT / "results" / "candidates_check.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
