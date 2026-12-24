"""Does the defect change model results? Same clean test rows for every training set."""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from common import ROOT, load, parse

SEEDS = (0, 1, 2)


def models(seed):
    return {
        "extra_trees": ExtraTreesRegressor(150, max_features=0.33, min_samples_leaf=2,
                                           n_jobs=-1, random_state=seed),
        "boosting": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06,
                                                  max_leaf_nodes=63, random_state=seed),
    }


def main():
    u, t = load()
    X0, y = t.iloc[:, :-1].to_numpy(), t.critical_temp.to_numpy()
    d = pd.read_csv(ROOT / "data" / "repaired.csv", keep_default_na=False)
    r = pd.read_csv(ROOT / "data" / "train_repaired.csv.gz")
    X1 = X0.copy()
    X1[r.row] = r[t.columns[:-1]].to_numpy()
    flagged = (d.rule != "").to_numpy()
    keep = (d.action != "drop").to_numpy()
    comps = [parse(f) for f in u.material.astype(str)]
    cuo = np.array(["Cu" in c and "O" in c for c in comps])
    groupings = {
        "new_formula": pd.factorize(u.material)[0],
        "new_element_set": pd.factorize(pd.Series(["-".join(sorted(c)) for c in comps]))[0],
    }
    rows = []
    for gname, g in groupings.items():
        for seed in SEEDS:
            pred = {}
            split = GroupKFold(5, shuffle=True, random_state=seed)
            for tr, te in split.split(X0, y, g):
                clean_cu = tr[cuo[tr] & ~flagged[tr]]
                nbad = flagged[tr].sum()
                rnd = np.random.default_rng(seed).choice(clean_cu, nbad, replace=False)
                sets = {"original": (X0, tr), "drop_flagged": (X0, tr[~flagged[tr]]),
                        "repaired": (X1, tr[keep[tr]]),
                        "control_drop_random": (X0, np.setdiff1d(tr, rnd))}
                for sname, (X, idx) in sets.items():
                    for mname, m in models(seed).items():
                        p = m.fit(X[idx], y[idx]).predict(X0[te])
                        pred.setdefault((sname, mname), np.zeros(len(y)))[te] = p
            for (sname, mname), p in pred.items():
                e = p - y
                for part, mask in {"clean_all": ~flagged, "clean_cu_oxides": ~flagged & cuo,
                                   "clean_tc_over_77": ~flagged & (y >= 77),
                                   "flagged_rows": flagged}.items():
                    rows.append(dict(split=gname, seed=seed, train=sname, model=mname, test=part,
                                     n=int(mask.sum()), mae=np.abs(e[mask]).mean(),
                                     rmse=np.sqrt((e[mask] ** 2).mean()), bias=e[mask].mean()))
            print(gname, seed, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "impact.csv", index=False, float_format="%.4f")
    s = out.groupby(["split", "model", "test", "train"])[["mae", "rmse", "bias"]].agg(["mean", "std"])
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
