"""Compare data/new_superconductors.csv with SuperCon and use it as a test of the past.

1. Looks up each composition in SuperCon and fills the supercon_* columns: the element set's
   first year, the Tc on record, and earlier tests that found no superconductivity.
2. Trains the time-split model on repaired UCI rows (to 2016) and predicts the Tc of the
   ambient-pressure materials that were reported later.
Rewrites data/new_superconductors.csv and writes results/new_superconductors.json.
"""
import json

import numpy as np
import pandas as pd

from common import ROOT, features, parse
from link import official
from time_split import fit_predict, score, table

SAME = 0.02  # largest difference in atomic fractions for "the same composition"
CSV = ROOT / "data" / "new_superconductors.csv"


def supercon():
    """SuperCon records by element set: [(year, composition or None, Tc, lowest temperature tested, number)]."""
    o, _ = official()
    names = [f"m{a}1" for a in "abcdefghij"]
    amounts = [f"m{a}2" for a in "abcdefghij"]
    num = {c: pd.to_numeric(o[c], errors="coerce") for c in ("year", "tc", "tcn", "oz")}
    db = {}
    for els, qs, f, y, tc, tcn, oz, n in zip(o[names].to_numpy(), o[amounts].to_numpy(), o.element.fillna(""),
                                             num["year"], num["tc"], num["tcn"], num["oz"], o.num):
        c = {}
        for e, q in zip(els, qs):
            if isinstance(e, str) and e.strip():
                c[e.strip()] = c.get(e.strip(), 0) + pd.to_numeric(q, errors="coerce")
        if "O" in parse(f):
            c["O"] = oz if oz == oz else parse(f)["O"]
        if c:
            known = all(v == v and v > 0 for v in c.values())
            db.setdefault("-".join(sorted(c)), []).append((y, c if known else None, tc, tcn, n))
    return db


def distance(a, b):
    sa, sb = sum(a.values()), sum(b.values())
    return sum(abs(a[e] / sa - b[e] / sb) for e in a) / 2


def lookup(r, db):
    records = db.get(r.elements, [])
    years = [y for y, *_ in records if y == y]
    out = dict(supercon_elements_first_year=int(min(years)) if years else "", supercon_tc_k="",
               supercon_tc_year="", supercon_tc_record="", tested_before_to_k="", tested_before_year="",
               tested_before_record="")
    if not r.composition:
        return out
    c, tc = parse(r.composition), float(r.tc_k)
    same = [x for x in records if x[1] and distance(c, x[1]) < SAME]
    with_tc = [x for x in same if x[2] > 0]
    if with_tc:  # the record whose Tc is closest to ours
        y, _, t, _, n = min(with_tc, key=lambda x: abs(x[2] - tc))
        out |= dict(supercon_tc_k=t, supercon_tc_year=int(y) if y == y else "", supercon_tc_record=n)
    failed = [x for x in same if not x[2] > 0 and x[3] > 0 and x[0] < 2017]
    if failed:  # the coldest earlier test without superconductivity
        y, _, _, t, n = min(failed, key=lambda x: x[3])
        out |= dict(tested_before_to_k=t, tested_before_year=int(y), tested_before_record=n)
    return out


def main():
    d = pd.read_csv(CSV, dtype=str, keep_default_na=False)
    d = d[[c for c in d if not c.startswith(("supercon_", "tested_before_"))]]
    db = supercon()
    found = pd.DataFrame([lookup(r, db) for r in d.itertuples()]).astype(str)
    d = pd.concat([d, found], axis=1)
    tail = ["note", "arxiv", "arxiv_version", "doi", "title"]
    d = d[[c for c in d if c not in tail] + tail]
    d.to_csv(CSV, index=False)

    late = d[(d.pressure_gpa == "0") & (d.supercon_tc_year.replace("", "9999").astype(int) >= 2017)]
    ratio = [abs(float(a) / float(b) - 1) for a, b in zip(late.supercon_tc_k, late.tc_k) if a]

    # the model of time_split.py on materials reported after its training data ends
    t = table()
    t = t[t.year <= 2016].reset_index(drop=True)
    q = d[(d.pressure_gpa == "0") & (d.composition != "") & ~d.elements.str.fullmatch(r"\w+")]
    q = q.drop_duplicates("composition")
    q = q[~q.composition.isin(set(t.repaired_material))].reset_index(drop=True)
    comp = [parse(f) for f in q.composition]
    props = pd.read_csv(ROOT / "data" / "element_properties.csv", index_col="element",
                        keep_default_na=False).astype(float)
    ok = np.array([set(c) <= set(props.index) for c in comp])
    q, comp = q[ok].reset_index(drop=True), [c for c, k in zip(comp, ok) if k]
    X = features(list(t.comp) + comp, props).to_numpy()
    ytr, y = t.critical_temp.to_numpy(), q.tc_k.astype(float).to_numpy()
    p = fit_predict(X, ytr, np.arange(len(t)), np.arange(len(t), len(X)))
    new = ~q.elements.isin(set(t.system)).to_numpy()
    med = np.median(ytr)
    # fairer constant: the later materials are not copper oxides, so leave those out of the median
    plain = np.median(ytr[[not {"Cu", "O"} <= set(c) for c in t.comp]])
    worst = np.argsort(-np.abs(p - y))[:12]
    out = dict(rows=len(d), papers=int(d.arxiv.nunique()), route=d.route.value_counts().to_dict(),
               element_set_not_in_supercon=int((d.supercon_elements_first_year == "").sum()),
               earlier_test_without_superconductivity=int((d.tested_before_to_k != "").sum()),
               same_compound_in_supercon_since_2017=dict(rows=len(ratio), within_10_percent=sum(x <= 0.1 for x in ratio)),
               prediction=dict(train_rows=len(t), train_to=2016, all=score(y, p, med),
                               known_element_sets=score(y[~new], p[~new], med),
                               new_element_sets=score(y[new], p[new], med),
                               median_tc_in_training_without_copper_oxides=round(float(plain), 1),
                               mae_of_that_constant=round(float(np.abs(y - plain).mean()), 2),
                               median_tc_measured=round(float(np.median(y)), 1),
                               median_tc_predicted=round(float(np.median(p)), 1),
                               largest_errors=[dict(id=q.id[i], formula=q.formula[i], tc_measured=y[i],
                                                    tc_predicted=round(float(p[i]), 1)) for i in worst]))
    (ROOT / "results" / "new_superconductors.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
