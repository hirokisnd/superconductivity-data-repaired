"""Audit the cleaned SuperCon2 table (materials and Tc extracted from arXiv papers by software).

Writes data/supercon2_audit.csv, one line per row of supercon2_v23.04.28_cleanup.csv.
Rules mark rows that are wrong or need a check. They never change a Tc.
"""
import json
import re

import numpy as np
import pandas as pd

from common import RAW, ROOT, parse
from link import official

ELEMENTS = set("""H D He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga
Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy
Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm""".split())

RARE = "Y|La|Pr|Nd|Sm|Eu|Gd|Dy|Ho|Er|Tm|Yb|Lu"
CODE = re.compile(r"(?<![A-Za-z])(Bi|Tl|Hg|Cu|Ru|Ba|Ca|Sr|Eu|K|Li|Na|Al|" + RARE +
                  r")\s*[-\u2212\u2013]?\s*(\d{3,5})(?!\d|\s*(?:K|GPa|nm|\u00c5)\b)")

# Acronyms whose letters happen to be element symbols (FeSCs = iron-based superconductors)
WORDS = re.compile(r"^(FeSCs?|IBSCs|FeBSC|SCs|NCSCs|SSAs|IVCs|PCs|CCs|SOC|SWCN|BCC|BKF|TaOs|CNCOC|"
                   r"BSCCO.*|BiSCCO|BSCoO|YBCoCO|LaPrCaBCO|(Y|Sm|Pr|Nd)BCO\s?\d*|NdLSCO|"
                   r".*SNSPDs?|NITiPr)$")

# Highest Tc allowed for the kind of formula, set above any well-established value.
# Above it, the number is usually another temperature (magnetic order, pseudogap) or a prediction.
CEILING = {"cuprate": 140, "cuprate_under_pressure": 166, "iron": 60, "iron_selenide": 110,
           "nickelate": 100, "element": 40, "other": 45}


def expand(code_el, digits):
    """Usual meaning of a shorthand such as Bi2212, as the undoped parent formula."""
    e, d = code_el, digits
    n = int(d[-1]) if len(d) == 4 else 0
    if e in ("Bi", "Tl", "Hg", "Cu") and len(d) == 4 and d[1] == "2" and int(d[2]) == n - 1 and n:
        m, a = int(d[0]), "Sr" if e == "Bi" else "Ba"
        oxygen = 2 * n + 2 + (2 if m == 2 else 0)
        if (e == "Bi" and m == 2) or (e == "Tl" and m in (1, 2)) or (e in ("Hg", "Cu") and m == 1):
            ca = "" if n == 1 else "Ca" + (str(n - 1) if n > 2 else "")
            return f"{e}{m if m > 1 else ''}{a}2{ca}Cu{n if n > 1 else ''}O{oxygen}"
    if re.fullmatch(RARE, e):
        table = {"123": f"{e}Ba2Cu3O7", "124": f"{e}Ba2Cu4O8", "247": f"{e}2Ba4Cu7O15",
                 "358": f"{e}3Ba5Cu8O18", "1111": f"{e}FeAsO"}
        if e == "La":
            table["214"] = "La2CuO4"
        if d in table:
            return table[d]
    if e in ("Ba", "Ca", "Sr", "Eu") and d == "122":
        return f"{e}Fe2As2"
    if e in ("Li", "Na") and d == "111":
        return f"{e}FeAs"
    return ""


def shorthand(raw_formula, raw_material, comp):
    """(code, parent formula) if the text is a structure code and was parsed as an element."""
    half = raw_formula[:len(raw_formula) // 2]
    text = half if half * 2 == raw_formula else raw_formula
    m = CODE.search(text)
    if not m and len(comp) == 1:
        m = CODE.search(raw_material)          # formula "Bi", text "UD Bi 2212"
        if m and m.group(1) not in comp:
            m = None
        if m and not expand(*m.groups()):
            m = None
    if m and max(comp.values()) < 100 and len(comp) > 1:
        m = None
    if m:
        return m.group(1) + m.group(2), expand(*m.groups())
    # BaK122, PbBi1212: a code after several letters, so an "amount" of 100 or more
    if len(comp) > 1 and max(comp.values()) >= 100 and set(comp) <= ELEMENTS:
        return text.replace(" ", ""), ""
    return "", ""


def kind(comp):
    s = set(comp)
    if s & {"H", "D", "T"}:
        return "hydrogen"
    if {"Cu", "O"} <= s:
        return "cuprate"
    if comp.get("C", 0) >= 20:
        return "other"
    if "Fe" in s and s & {"As", "P", "Se", "Te", "S"}:
        return "iron_selenide" if "Se" in s else "iron"
    if {"Ni", "O"} <= s:
        return "nickelate"
    return "element" if len(s) == 1 else "other"


def above_range(comp, tc, pressure):
    k = kind(comp)
    if k == "hydrogen":
        return False
    if k == "cuprate" and pressure:
        k = "cuprate_under_pressure"
    return tc > CEILING[k]


def check_on_curated():
    """The Tc rule on hand-curated SuperCon records, where it should almost never fire."""
    o, _ = official()
    o["t"] = pd.to_numeric(o.tc, errors="coerce")
    o = o[(o.t > 0) & o.element.notna()]
    comp = [parse(re.sub(r"O[a-z]?([+-].*)?$", "O", re.sub(r"[+-].*$", "", f))) for f in o.element]
    known = np.array([bool(c) and set(c) <= ELEMENTS for c in comp])
    hit = np.array([bool(k) and above_range(c, t, True) for c, t, k in zip(comp, o.t, known)])
    return int(known.sum()), o[hit][["num", "element", "tc", "refno"]]


def main():
    d = pd.read_csv(RAW / "supercon2_cleanup.csv", dtype=str, low_memory=False, keep_default_na=False)
    b = pd.read_csv(RAW / "supercon2_v22.12.03.csv", dtype=str, low_memory=False,
                    keep_default_na=False).set_index("id")
    rows, seen = [], {}
    for i, r in enumerate(d.to_dict("records")):
        raw = b.loc[r["id"]]
        comp, tc, rules = parse(r["formula"]), float(r["criticalTemperature"]), []
        code, parent = shorthand(raw.formula, r["rawMaterial"], comp)
        bad_formula = True
        if code:
            rules.append("shorthand_read_as_elements")
        elif WORDS.match(raw.formula.strip()):
            rules.append("acronym_read_as_elements")
        elif not set(comp) <= ELEMENTS:
            rules.append("symbol_is_not_an_element")
        else:
            bad_formula = False
        text = raw.criticalTemperature
        if r["criticalTemperatureUnit"] != "K":
            rules.append("tc_is_not_a_temperature")
        elif tc == 0:
            rules.append("tc_is_zero")
        elif re.search(r"below|down to|above|lower than|[<>\u2265]", text):
            rules.append("tc_is_only_a_bound")
        c = parse(parent) if parent else comp
        if (parent or not bad_formula) and above_range(c, tc, bool(raw.appliedPressure)):
            rules.append("tc_above_known_range")
        if not bad_formula and {"H", "D"} & set(comp) and "O" not in comp and "C" not in comp \
                and tc > 40 and not raw.appliedPressure:
            rules.append("hydride_without_pressure")
        same = (r["title"] or r["doi"] or r["hash"], r["formula"], raw.formula, tc, raw.appliedPressure)
        first = seen.setdefault(same, i)
        rows.append(dict(row=i, id=r["id"], formula=r["formula"], Tc=tc, rules=";".join(rules),
                         shorthand=code, parent_formula=parent,
                         repeats_row="" if first == i else first,
                         formula_as_extracted=raw.formula, tc_as_extracted=text,
                         pressure_as_extracted=raw.appliedPressure, doi=r["doi"], year=r["year"]))
    a = pd.DataFrame(rows)
    a.to_csv(ROOT / "data" / "supercon2_audit.csv", index=False)
    n, hits = check_on_curated()
    one = a[a.formula.map(lambda f: len(parse(f)) == 1)]
    out = dict(rows=len(a), flagged=int((a.rules != "").sum()),
               rules=a.rules[a.rules != ""].str.split(";").explode().value_counts().to_dict(),
               shorthand_with_parent=int((a.parent_formula != "").sum()),
               single_element_rows=len(one), single_element_rows_from_shorthand=int((one.shorthand != "").sum()),
               repeats=int((a.repeats_row != "").sum()),
               curated_records_checked=n, curated_records_over_ceiling=len(hits))
    print(json.dumps(out, indent=1))
    (ROOT / "results" / "supercon2_audit.json").write_text(json.dumps(out, indent=1) + "\n")
    hits.to_csv(ROOT / "results" / "supercon_over_ceiling.csv", index=False)
    return a, hits


if __name__ == "__main__":
    main()
