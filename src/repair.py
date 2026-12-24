"""Build the repaired tables: data/repaired.csv, data/train_repaired.csv.gz, data/flags.jsonl.

Unknown oxygen is filled from the most similar formulas that do state their oxygen.
The fill is an estimate, so every filled row is marked and its expected error is measured.
"""
import json
import re

import numpy as np
import pandas as pd

from common import ROOT, element_properties, features, fmt, load, parse

K = 5


def cation_matrix(comps, els):
    X = np.array([[c.get(e, 0.0) for e in els] for c in comps])
    return X / X.sum(1, keepdims=True)


def fill_oxygen(query, ref, exclude_same=False):
    """Oxygen per non-oxygen atom: median over the K nearest distinct compositions."""
    els = sorted({e for c in query + ref for e in c} - {"O"})
    Q, R = cation_matrix(query, els), cation_matrix(ref, els)
    ratio = np.array([c["O"] / sum(v for e, v in c.items() if e != "O") for c in ref])
    out, dist = [], []
    for q in Q:
        d = np.abs(R - q).sum(1)
        if exclude_same:
            d = np.where(d < 1e-6, np.inf, d)
        near = np.argsort(d, kind="stable")[:K]
        # an exact match on the other elements outranks merely similar formulas
        if d[near[0]] < 1e-6:
            near = np.where(d < 1e-6)[0]
        out.append(np.median(ratio[near]))
        dist.append(d[near[0]])
    return np.array(out), np.array(dist)


def main():
    u, t = load()
    a = pd.read_csv(ROOT / "data" / "audit_all.csv", keep_default_na=False)
    comps = [parse(f) for f in u.material.astype(str)]
    props = element_properties(u, t)
    err = np.abs(features(comps, props)[t.columns[:-1]] - t.iloc[:, :-1]).to_numpy().max()
    print("feature reproduction, largest error over all 21263 x 81 values:", err)
    assert err < 1e-6

    good = [i for i, r in enumerate(a.rule) if r == "" and "O" in comps[i] and len(comps[i]) > 1]
    bare = np.where(a.rule == "oxygen_unknown_read_as_1")[0]
    ref = [comps[i] for i in good]
    # How good is the fill? Hide oxygen on Cu oxides that state it, never using the same cations.
    test = [i for i in good if comps[i].get("Cu", 0) > 0]
    test = list(np.random.default_rng(0).choice(test, 1500, replace=False))
    est, _ = fill_oxygen([comps[i] for i in test], ref, exclude_same=True)
    n = np.array([sum(v for e, v in comps[i].items() if e != "O") for i in test])
    true = np.array([comps[i]["O"] for i in test])
    rel = np.abs(est * n - true) / true
    rel_one = np.abs(1 - true) / true
    val = {"n": len(test), "median_rel_error": float(np.median(rel)),
           "p90_rel_error": float(np.quantile(rel, .9)),
           "median_rel_error_if_O_is_1": float(np.median(rel_one))}
    print(val)

    est, dist = fill_oxygen([comps[i] for i in bare], ref)
    action, conf, new = ["keep"] * len(a), [""] * len(a), list(u.material.astype(str))
    fixed = [dict(c) for c in comps]
    for i, r, d in zip(bare, est, dist):
        fixed[i]["O"] = round(r * sum(v for e, v in comps[i].items() if e != "O"), 3)
        new[i] = fmt(fixed[i])
        # far from anything known: do not guess
        ok = d <= 0.25 and not re.search(r"[FH]O$", a.material[i])   # F or H amount also unknown
        action[i] = "oxygen_estimated" if ok else "drop"
        conf[i] = "none" if not ok else "exact_cations" if d < 1e-6 else "similar_cations"
        if action[i] == "drop":
            new[i] = ""
    for i in np.where((a.rule == "typo") & (a.corrected != ""))[0]:
        new[i], action[i], conf[i] = a.corrected[i], "typo_corrected", "typo_table"
        fixed[i] = parse(new[i])
    for i in np.where((a.rule == "charge_impossible") | ((a.rule == "typo") & (a.corrected == ""))
                      | (a.rule == "dopant_amount_unknown_read_as_1"))[0]:
        new[i], action[i] = "", "drop"
    out = pd.DataFrame(dict(row=a.row, material=a.material, critical_temp=a.critical_temp,
                            rule=a.rule, action=action, repaired_material=new,
                            repair_basis=conf, note=a.note, cu_valence_ceiling=a.cu_valence_ceiling))
    out.to_csv(ROOT / "data" / "repaired.csv", index=False)
    print(out.action.value_counts())
    with open(ROOT / "data" / "flags.jsonl", "w") as fh:
        for r in out[out.rule != ""].to_dict("records"):
            fh.write(json.dumps({k: (None if v == "" else v) for k, v in r.items()}) + "\n")
    keep = np.array(action) != "drop"
    f = features([fixed[i] for i in np.where(keep)[0]], props)[t.columns[:-1]]
    f.insert(0, "row", np.where(keep)[0])
    f["critical_temp"] = t.critical_temp[keep].to_numpy()
    f.to_csv(ROOT / "data" / "train_repaired.csv.gz", index=False, float_format="%.8g",
             compression={"method": "gzip", "mtime": 0})
    props.to_csv(ROOT / "data" / "element_properties.csv", index_label="element", float_format="%.8g")
    (ROOT / "results" / "oxygen_fill_check.json").write_text(json.dumps(val, indent=1) + "\n")


if __name__ == "__main__":
    main()
