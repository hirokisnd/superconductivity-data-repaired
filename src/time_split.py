"""Can data up to a year predict what was measured later?

For each cutoff year the model is trained on rows published up to it and tested on the
next five years. The same model on a random split of the same sizes shows how much of the
usual score depends on having near-copies of the test materials in the training set.
Writes data/time_split.csv and results/time_split.json. Takes about two minutes.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor

from common import ROOT, features, parse
from link import official

CUTOFFS = [1980, 1985, 1990, 1995, 2000, 2005, 2010]
SPAN = 5
SEEDS = (0, 1, 2)
# First well-known member of families that later proved to be high-Tc, and measured Tc in K.
FAMILIES = [("copper oxides", 1986, "La1.85Ba0.15CuO4", 30), ("MgB2", 2001, "MgB2", 39),
            ("iron arsenides", 2008, "LaFeAsO0.9F0.1", 26), ("iron selenides", 2008, "FeSe", 8)]


def system(c):
    return "-".join(sorted(c))


def table():
    """Repaired UCI rows with a year, without withdrawn results, and the first year of each element set."""
    d = pd.read_csv(ROOT / "data" / "repaired.csv", keep_default_na=False)
    p = pd.read_csv(ROOT / "data" / "provenance.csv", keep_default_na=False, dtype=str)
    bad = pd.read_csv(ROOT / "data" / "retracted_rows.csv", dtype=str)
    bad = set(bad[(bad.dataset == "uci") & (bad.effect == "result_withdrawn")].row_id.astype(int))
    d["year"] = pd.to_numeric(p.year, errors="coerce")
    d = d[(d.action != "drop") & d.year.notna() & ~d.row.isin(bad)].copy()
    d["year"] = d.year.astype(int)
    d["comp"] = [parse(f) for f in d.repaired_material]
    # five rows cannot be right as dated: copper oxides with Ba "from 1974", and Tc above the 23.3 K record of the time
    early = d.year < 1986
    d = d[~(early & ((d.critical_temp > 23.3) | d.comp.map(lambda c: {"Cu", "O", "Ba"} <= set(c))))]
    d["system"] = d.comp.map(system)
    # SuperCon also has records that UCI left out; they can show an element set was known earlier
    o, _ = official()
    first = {}
    cols = [f"m{a}{n}" for a in "abcdefghij" for n in "1"]
    for r, f, y in zip(o[cols].to_numpy(), o.element.fillna(""), pd.to_numeric(o.year, errors="coerce")):
        els = {e.strip() for e in r if isinstance(e, str) and e.strip()}
        if "O" in parse(f):
            els.add("O")
        if y == y and els:
            s = "-".join(sorted(els))
            first[s] = min(first.get(s, 9999), int(y))
    own = d.groupby("system").year.min()
    d["system_first_year"] = [min(own[s], first.get(s, 9999)) for s in d.system]
    return d.reset_index(drop=True)


def fit_predict(X, y, tr, te):
    return np.mean([ExtraTreesRegressor(150, max_features=0.33, min_samples_leaf=2, n_jobs=-1,
                                        random_state=s).fit(X[tr], y[tr]).predict(X[te]) for s in SEEDS], axis=0)


def score(y, p, constant):
    """Error of the model and of always answering the training median; rank correlation."""
    if len(y) < 20:
        return dict(n=len(y))
    return dict(n=len(y), mae=round(np.abs(p - y).mean(), 2), mae_constant=round(np.abs(constant - y).mean(), 2),
                r2=round(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum(), 2),
                spearman=round(spearmanr(y, p)[0], 2))


def ranking(d, p):
    """One entry per new element set (its best sample): do the top predictions hold the best materials?"""
    g = pd.DataFrame(dict(system=d.system, tc=d.critical_temp, p=p)).groupby("system").max()
    k = max(1, round(len(g) / 10))
    top = g.sort_values("p", ascending=False).head(k)
    best = set(g.sort_values("tc", ascending=False).head(k).index)
    return dict(systems=len(g), picked=k, best_tenth_found=len(best & set(top.index)),
                expected_by_chance=round(k * k / len(g), 1), median_tc_picked=round(top.tc.median(), 1),
                median_tc_all=round(g.tc.median(), 1))


def main():
    d = table()
    props = pd.read_csv(ROOT / "data" / "element_properties.csv", index_col="element",
                        keep_default_na=False).astype(float)
    X, y, year = features(d.comp, props).to_numpy(), d.critical_temp.to_numpy(), d.year.to_numpy()
    first = d.system_first_year.to_numpy()
    d[["row", "year", "system", "system_first_year"]].to_csv(ROOT / "data" / "time_split.csv", index=False)
    cuo = np.array(["Cu" in x and "O" in x for x in d.comp])
    formula = d.repaired_material.to_numpy()
    out = dict(rows=len(d), span_years=SPAN, cutoffs=[], families=[])
    for c in CUTOFFS:
        tr = np.flatnonzero(year <= c)
        te = np.flatnonzero((year > c) & (year <= c + SPAN) & ~np.isin(formula, formula[tr]))
        p, new = fit_predict(X, y, tr, te), first[te] > c
        med = np.median(y[tr])
        # random split: same sizes, same pool of years, no formula in both parts
        pool = np.flatnonzero(year <= c + SPAN)
        f = pd.factorize(formula[pool])[0]
        order = np.random.default_rng(0).permutation(f.max() + 1)[f]
        rte = pool[order < np.quantile(order, len(te) / len(pool))]
        rtr = np.setdiff1d(pool, rte)
        rp = fit_predict(X, y, rtr, rte)
        r = dict(train_to=c, test_years=f"{c + 1}-{c + SPAN}", train_rows=len(tr),
                 random_split=score(y[rte], rp, np.median(y[rtr])), later_all=score(y[te], p, med),
                 later_known_elements=score(y[te][~new], p[~new], med),
                 later_new_elements=score(y[te][new], p[new], med),
                 new_systems=ranking(d.iloc[te[new]], p[new]),
                 new_systems_without_copper_oxides=ranking(d.iloc[te[new & ~cuo[te]]], p[new & ~cuo[te]]))
        out["cutoffs"].append(r)
        print(json.dumps(r), flush=True)
    for name, found, formula_, tc in FAMILIES:
        tr = np.flatnonzero(year < found)
        same = np.flatnonzero((year >= found) & (year <= found + SPAN))
        q = features([parse(formula_)], props).to_numpy()
        p = fit_predict(np.vstack([X, q]), y, tr, np.r_[same, len(X)])
        r = dict(family=name, train_before=found, formula=formula_, tc_measured=tc, tc_predicted=round(float(p[-1]), 1),
                 highest_tc_in_training=float(y[tr].max()),
                 predicted_above_percent_of_later_rows=round(100 * float((p[:-1] < p[-1]).mean())))
        out["families"].append(r)
        print(r, flush=True)
    (ROOT / "results" / "time_split.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
