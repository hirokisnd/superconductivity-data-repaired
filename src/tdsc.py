"""Carry the audit of the Stanev et al. (2018) table over to 3DSC, which is built on it.

3DSC (Sommer et al. 2023) pairs each composition with a crystal structure. Its compositions are
the 2018 ones, so each can be traced. Writes data/3dsc_audit.csv, one row per composition,
to be joined on formula_sc.
"""
import json
import re

import pandas as pd

from common import RAW, ROOT, parse
from link import key, official
from stanev import formula_rule

SUPPORTED = {"tested_not_found", "comment_says_not_superconducting"}
INDUCED = re.compile(r"\b(P|pressure)[- ]?induced (SC\b|s/c|supercond)", re.I)


def exact(f):
    return frozenset((e, round(v, 4)) for e, v in parse(f).items())


def main():
    s = pd.read_csv(ROOT / "data" / "stanev_audit.csv", keep_default_na=False, dtype=str)
    source = {}
    for n, tc, b, p in zip(s["name"], s.Tc.astype(float), s.zero_basis, s.pressure_mentioned):
        if b == "contradicted_tc_reported" and p == "True":
            b = "tc_reported_maybe_under_pressure"   # the zero may be right at ambient pressure
        source.setdefault(exact(n), []).append((n, tc, b))
    o, keys = official()
    tcs = o[["tc", "tcsus", "t1", "t2", "t3"]].apply(pd.to_numeric, errors="coerce").to_numpy()
    comment = o.commt.fillna("").tolist()
    index = {}
    for j, k in enumerate(keys):
        if k:
            index.setdefault(k, []).append(j)
    mp = pd.read_csv(RAW / "3dsc_mp.csv", comment="#", low_memory=False)
    ic = pd.read_csv(RAW / "3dsc_icsd.csv", skiprows=1, low_memory=False)
    rows, out = [], {}
    for name, d in (("MP", mp), ("ICSD", ic)):
        for f, tc in d[["formula_sc", "tc"]].drop_duplicates().itertuples(index=False):
            src = source.get(exact(f), [])
            basis, nums = "", ""
            if tc == 0:
                kinds = sorted({b for _, t, b in src if t == 0})
                # a zero counts as supported if any of its source rows is
                basis = "not_traced" if not kinds else "supported" if SUPPORTED & set(kinds) else kinds[0]
            else:
                js = [j for j in index.get(key(parse(f)), []) if (abs(tcs[j] - tc) < 0.006).any()]
                if js and all(INDUCED.search(comment[j]) for j in js):
                    basis, nums = "superconducts_only_under_pressure", " ".join(o.num[j] for j in js)
            rows.append(dict(subset=name, formula_sc=f, tc=tc, traced=bool(src),
                             formula_rule=formula_rule(src[0][0] if src else f), finding=basis, supercon_nums=nums))
        x = pd.DataFrame([q for q in rows if q["subset"] == name])
        out[name] = dict(rows=len(d), compositions=len(x), traced=int(x.traced.sum()), zeros=int((x.tc == 0).sum()),
                         findings=x[x.finding != ""].finding.value_counts().to_dict(),
                         formula_rules=x[x.formula_rule != ""].formula_rule.value_counts().to_dict())
    d = pd.DataFrame(rows)
    d = d[(d.formula_rule != "") | ~d.finding.isin(["", "supported", "not_traced"])]
    d.drop(columns="traced").to_csv(ROOT / "data" / "3dsc_audit.csv", index=False)
    print(json.dumps(out, indent=1))
    (ROOT / "results" / "3dsc_audit.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
