"""Does removing the unsupported Tc = 0 labels help a superconductor / not classifier?"""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from common import ROOT, features, parse


def main():
    d = pd.read_csv(ROOT / "data" / "stanev_audit.csv", keep_default_na=False)
    props = pd.read_csv(ROOT / "data" / "element_properties.csv", index_col="element",
                        keep_default_na=False).astype(float)
    comps = [parse(f) for f in d.name]
    ok = np.array([set(c) <= set(props.index) for c in comps]) & (d.formula_rule == "").to_numpy()
    d, comps = d[ok].reset_index(drop=True), [c for c, k in zip(comps, ok) if k]
    X, y = features(comps, props).to_numpy(), (d.Tc.astype(float) > 0).to_numpy()
    good_zero = d.zero_basis.isin(["tested_not_found", "comment_says_not_superconducting"]).to_numpy()
    weak = ~y & ~good_zero
    g = pd.factorize(pd.Series(["-".join(sorted(c)) for c in comps]))[0]
    rows = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        p = {}
        for tr, te in GroupKFold(5, shuffle=True, random_state=seed).split(X, y, g):
            drop = rng.choice(tr[good_zero[tr]], weak[tr].sum(), replace=False)
            for name, idx in {"original": tr, "weak_zeros_removed": tr[~weak[tr]],
                              "control_sound_zeros_removed": np.setdiff1d(tr, drop)}.items():
                m = ExtraTreesClassifier(200, max_features=0.33, min_samples_leaf=2, n_jobs=-1,
                                         random_state=seed).fit(X[idx], y[idx])
                p.setdefault(name, np.zeros(len(y)))[te] = m.predict_proba(X[te])[:, 1]
        for name, q in p.items():
            t = ~weak
            rows.append(dict(seed=seed, train=name, n_test=int(t.sum()), auc=roc_auc_score(y[t], q[t]),
                             avg_precision_nonsc=average_precision_score(~y[t], 1 - q[t]),
                             recall_sc=(q[t & y] > .5).mean(), recall_nonsc=(q[t & ~y] <= .5).mean(),
                             weak_zeros_called_sc=(q[weak] > .5).mean()))
    r = pd.DataFrame(rows)
    r.to_csv(ROOT / "results" / "stanev_impact.csv", index=False, float_format="%.4f")
    print(r.groupby("train").agg(["mean", "std"]).round(4).T.to_string())


if __name__ == "__main__":
    main()
