"""Audit the Stanev et al. (2018) table: formulas, and what each Tc = 0 really means.

SuperCon keeps "looked for, not found down to T" (field tcn) apart from "no Tc given".
The 2018 table stores 0 for both. Writes data/stanev_audit.csv.
"""
import json
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from common import RAW, ROOT, copper_valence_ceiling, parse
from link import key, official

TC = ["tc", "t1", "t2", "t3", "tcsus"]
# measured only on a superconductor: critical fields and the superconducting gap
SC_ONLY = ["hc1zero", "phc1zero", "nhc1zero", "hc1t", "phc1t", "nhc1t", "hc2zero", "phc2zero",
           "nhc2zero", "hc2t", "phc2t", "nhc2t", "dhc2dt", "pdhc2dt", "ndhc2dt", "gap", "gapene"]
NOT_SC = re.compile(r"\bnot? ?(s/c|sc\b|supercond)|non-?supercond", re.I)


PRESSURE = re.compile(r"[GM]Pa|kbar|pressure", re.I)


def formula_rule(f):
    if f.endswith("OY"):
        return "oxygen_unknown_written_as_Y"     # a parser reads yttrium here
    if re.search(r"[A-Z][a-z]?[\d.]*O$", f) and "Cu" in f:
        return "oxygen_amount_missing"
    c = parse(f)
    v = copper_valence_ceiling(c)
    if v is not None and v < 1 and c.get("S", 0) <= c["O"]:
        return "charge_impossible"
    return ""


def main():
    s = pd.read_csv(RAW / "stanev_2018.csv")
    o, keys = official()
    num = {c: pd.to_numeric(o[c], errors="coerce").to_numpy() for c in TC + SC_ONLY + ["tcn", "oz"]}
    oxygen, stated = [], []
    for f, oz in zip(o.element.fillna(""), num["oz"]):
        plain = re.search(r"O[\d.]*[+-]?[a-zA-Z]|[+-]", re.sub(r"O[sd]", "", f)) is None
        oxygen.append(oz if oz > 0 else parse(f).get("O", 0.0))
        stated.append(plain or oz > 0)
    index = defaultdict(list)
    for j, k in enumerate(keys):
        if k:
            index[k].append(j)
    rows = []
    for i, (f, tc) in enumerate(zip(s.name, s.Tc)):
        base = dict(row=i, name=f, Tc=tc, formula_rule=formula_rule(f))
        if tc != 0:
            rows.append(base)
            continue
        comp = parse(re.sub("OY$", "O", f))   # OY means unknown oxygen, not yttrium
        js = [j for j in index.get(key(comp), []) if abs(oxygen[j] - comp.get("O", 0)) < 0.0051
              and (stated[j] or "O" not in comp or num["tcn"][j] >= 0)]
        tcs = [max(np.nan_to_num(num[c][j]) for c in TC) for j in js if stated[j]]
        tcs = [t for t in tcs if t > 0]
        low = [num["tcn"][j] for j in js if num["tcn"][j] >= 0]
        field = [j for j in js if stated[j] and any(num[c][j] > 0 for c in SC_ONLY)]
        said = [j for j in js if NOT_SC.search(str(o.commt[j]))]
        if tcs:
            basis = "contradicted_tc_reported"
        elif field and not low and not said:
            basis = "contradicted_superconducting_property"
        elif low:
            basis = "tested_not_found"
        elif said:
            basis = "comment_says_not_superconducting"
        elif js:
            basis = "no_result_recorded"
        else:
            basis = "no_matching_record"
        press = any(PRESSURE.search(f"{o.commt[j]} {o.title[j]}") for j in js)
        rows.append(dict(**base, zero_basis=basis, pressure_mentioned=press,
                         tested_down_to_K=min(low) if low else None,
                         reported_tc_min_K=min(tcs) if tcs else None,
                         reported_tc_max_K=max(tcs) if tcs else None,
                         supercon_nums=" ".join(o.num[j] for j in js[:20]),
                         refnos=" ".join(dict.fromkeys(str(o.refno[j]) for j in js[:20]))))
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "data" / "stanev_audit.csv", index=False)
    z = d[d.Tc == 0]
    out = dict(rows=len(d), zeros=len(z), zero_basis=z.zero_basis.value_counts().to_dict(),
               tested_only_above_4_2_K=int((z[z.zero_basis == "tested_not_found"].tested_down_to_K > 4.25).sum()),
               formula_rule=d.formula_rule[d.formula_rule != ""].value_counts().to_dict())
    print(json.dumps(out, indent=1))
    (ROOT / "results" / "stanev_audit.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
