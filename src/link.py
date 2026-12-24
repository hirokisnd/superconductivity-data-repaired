"""Trace every UCI row to its record in the original NIMS SuperCon datasheet (Ver.240322).

UCI kept the SuperCon order, so repeated formulas are told apart by position.
Writes data/provenance.csv: row -> SuperCon number, reference, year, original formula, oxygen.
"""
import bisect
import json

import numpy as np
import pandas as pd

from common import RAW, ROOT, load, parse


def key(c):
    return tuple(sorted((e, round(v, 3)) for e, v in c.items() if e != "O"))


def official():
    o = pd.read_csv(RAW / "supercon_v240322.txt", sep="\t", header=None, dtype=str,
                    encoding_errors="replace", quoting=3)
    o.columns = o.iloc[1]
    o = o.iloc[2:].reset_index(drop=True)
    keys = []
    for r in o[[f"m{c}{n}" for c in "abcdefghij" for n in "12"]].to_numpy():
        c = {}
        for e, n in zip(r[::2], r[1::2]):
            if isinstance(e, str) and isinstance(n, str):
                try:
                    c[e.strip()] = c.get(e.strip(), 0) + float(n)
                except ValueError:
                    c = {}
                    break
        keys.append(key(c))
    return o, keys


def main():
    u, _ = load()
    o, keys = official()
    tc = pd.to_numeric(o.tc, errors="coerce").to_numpy()
    index = {}
    for j, k in enumerate(keys):
        if k:
            index.setdefault(k, []).append(j)
    cand = []
    for f, y in zip(u.material.astype(str), u.critical_temp):
        cand.append([j for j in index.get(key(parse(f)), []) if abs(tc[j] - y) < 0.006])
    # rows with one candidate fix the order; drop the few that break it
    single = [(i, c[0]) for i, c in enumerate(cand) if len(c) == 1]
    tails, idx, prev = [], [], []
    for n, (_, j) in enumerate(single):
        p = bisect.bisect_left(tails, j)
        prev.append(idx[p - 1] if p else -1)
        tails[p:p + 1], idx[p:p + 1] = [j], [n]
    chain, n = [], idx[-1]
    while n >= 0:
        chain.append(single[n])
        n = prev[n]
    chain = chain[::-1]
    ai, aj = [a for a, _ in chain], [b for _, b in chain]
    out, last = [], -1
    for i, c in enumerate(cand):
        p = bisect.bisect_left(ai, i)
        lo = aj[p - 1] if p else -1
        hi = aj[p] if p < len(aj) else len(o)
        if not c:
            out.append((None, "none"))
        elif len(c) == 1:
            out.append((c[0], "unique" if lo <= c[0] <= hi else "unique_out_of_order"))
        else:
            inside = [j for j in c if max(lo, last) < j < hi]
            if inside:
                last = inside[0]
                out.append((inside[0], "by_order" if len(inside) == 1 else "by_order_ambiguous"))
            else:
                out.append((min(c, key=lambda j: abs(j - lo)), "nearest"))
    rec = o.to_dict("records")
    rows = []
    for i, (j, how) in enumerate(out):
        r = rec[j] if j is not None else {}
        g = lambda k: r[k] if isinstance(r.get(k), str) else ""
        rows.append(dict(row=i, material=u.material[i], critical_temp=u.critical_temp[i],
                         link=how, supercon_num=g("num"), refno=g("refno"), year=g("year"),
                         original_formula=g("element"), oxygen_as_written=g("mo2"),
                         oxygen_measured=g("oz")))
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "data" / "provenance.csv", index=False)
    print(d.link.value_counts().to_dict())
    b = d[d.material.str.endswith("O")]
    m = b[b.link != "none"]
    letter = m.oxygen_as_written.str.fullmatch(r"[xyzXYZ]")
    s = dict(bare=len(b), linked=len(m), original_oxygen_is_just_a_letter=int(letter.sum()),
             original_oxygen_other=m.oxygen_as_written[~letter].value_counts().to_dict(),
             measured_oxygen_available=int((m.oxygen_measured != "").sum()),
             all_rows=len(d), all_linked=int((d.link != "none").sum()),
             with_year=int((d.year != "").sum()))
    print(s)
    (ROOT / "results" / "link_check.json").write_text(json.dumps(s, indent=1) + "\n")


if __name__ == "__main__":
    main()
