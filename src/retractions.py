"""Rows of public superconductor tables that come from retracted papers.

Input: the Retraction Watch data that Crossref publishes. Papers were chosen by hand from a
title search; SuperCon rows are matched by title, SuperCon2 rows by DOI, and tables without
references by composition and Tc. Writes data/retracted_papers.csv and data/retracted_rows.csv.
"""
import re

import pandas as pd

from common import RAW, ROOT, parse
from link import official

# Retraction Watch record -> (material as named in the paper, claimed Tc in K if the title or SuperCon states it)
RESULT = {   # the notice withdraws the result, or the data behind it
    6223: ("oligophenylenevinylene, field effect", ""), 2375: ("anthracene, tetracene and pentacene, field effect", ""),
    2116: ("C60, hole-doped by field effect", "52"), 2113: ("poly(3-hexylthiophene), field effect", ""),
    2109: ("C70, field effect", "7"), 2097: ("CaCuO2, field effect", ""), 959: ("spin-ladder cuprate, field effect", ""),
    1095: ("C60 with CHBr3 or CHCl3, field effect", "115"), 1091: ("C60, field effect", ""),
    16784: ("Rb-Tl-C60 and K-Tl-C60", "45"), 5403: ("YRh2Sn, LuRh2Sn and ScRh2Sn", "4.1"),
    5405: ("Ba-doped phenanthrene", ""), 5396: ("Ba-doped phenanthrene", ""), 35008: ("Eu under pressure", "2.75"),
    21713: ("LaRh2Ga2", ""), 42777: ("KOs2O6", "9.8"), 39363: ("C-S-H under pressure", "287.7"),
    50976: ("C-S-H under pressure", ""), 54291: ("Y-H under pressure", "262"), 48932: ("N-doped Lu-H", "294"),
    68417: ("Sn2-xAgxBa2-ySryCa2Cu3O10+d", ""),
}
PUBLICATION = {   # duplicate or copied text; the notice category says nothing about the measured values
    18639: "Cu0.5Tl0.5Ba2(Ca,Mg)2Cu3O10", 5421: "Cu1-xTlxBa2Ca2Cu3O10", 16751: "Cu0.5(Tl,Hg)0.5Ba2Ca3(Zn,Cu)4O12",
    5360: "MoS2, field effect", 5406: "LaFeAsO1-xFx", 22615: "Bi-2223", 6265: "Y3Ba5Cu8O18",
}
SHARED = {"C1S1"}   # C-S-H is stored under the formula of an unrelated 9 K compound


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def main():
    w = pd.read_csv(RAW / "retraction_watch.csv", encoding_errors="replace", low_memory=False).set_index("Record ID")
    o, _ = official()
    o["key"] = o.title.map(norm)
    tc = pd.to_numeric(o.tc, errors="coerce")
    papers, rows = [], []
    s2 = pd.read_csv(RAW / "supercon2_v22.12.03.csv", dtype=str, keep_default_na=False)
    clean = set(pd.read_csv(RAW / "supercon2_cleanup.csv", usecols=["id"], dtype=str).id)
    prov = pd.read_csv(ROOT / "data" / "provenance.csv", dtype=str, keep_default_na=False).set_index("supercon_num")
    uci = pd.read_csv(RAW / "train.csv", usecols=["critical_temp"]).critical_temp
    tables = {"stanev_2018": pd.read_csv(RAW / "stanev_2018.csv").set_axis(["f", "tc"], axis=1)}
    for name in ("3dsc_mp", "3dsc_icsd"):
        t = pd.read_csv(RAW / f"{name}.csv", skiprows=1, low_memory=False)
        tables[name] = t[["formula_sc", "tc"]].set_axis(["f", "tc"], axis=1).drop_duplicates()
    comp = {n: [frozenset(parse(str(f)).items()) for f in t.f] for n, t in tables.items()}

    def records(rec):
        title = norm(w.Title[rec])
        return o[(o.key == title) | (o.key == title.replace("inpyrochlore", "inbetapyrochlore"))]
    retracted = {i for rec in [*RESULT, *PUBLICATION] for i in records(rec).index}

    for rec in [*RESULT, *PUBLICATION]:
        p = w.loc[rec]
        doi = str(p.OriginalPaperDOI).replace("%3c", "<").replace("%3e", ">")
        effect = "result_withdrawn" if rec in RESULT else "publication_issue"
        material, claimed = RESULT.get(rec) or (PUBLICATION[rec], "")
        hit = records(rec)
        others = set()
        for i, r in hit.iterrows():
            same = o[(o.element == r.element) & ~o.index.isin(retracted) & (tc > 0)]
            others |= set() if r.element in SHARED else set(same.num)
            rows.append((doi, effect, "supercon", r.num, r.element, r.tc))
            if r.num in prov.index:
                n = int(prov.row[r.num])
                rows.append((doi, effect, "uci", n, prov.material[r.num], uci[n]))
            if len(same) or r.element in SHARED:    # a merged value also rests on other papers
                continue
            for name, t in tables.items():
                for j, c in enumerate(comp[name]):
                    if c == frozenset(parse(r.element).items()):
                        # merged tables hold one value per composition; keep it if this paper is its only positive source
                        rows.append((doi, effect, name, t.index[j] if name == "stanev_2018" else t.f.iloc[j], t.f.iloc[j], t.tc.iloc[j]))
        for r in s2[s2.doi.str.lower() == doi.lower()].itertuples():
            rows.append((doi, effect, "supercon2_cleaned" if r.id in clean else "supercon2_raw", r.id, r.rawMaterial, r.criticalTemperature))
        papers.append((doi, p.Title.strip(), p.Journal, pd.to_datetime(p.OriginalPaperDate).year, material, claimed, effect,
                       pd.to_datetime(p.RetractionDate).date(), p.RetractionDOI, rec, len(hit), len(others)))
    papers = pd.DataFrame(papers, columns=["doi", "title", "journal", "year", "material", "claimed_tc_k", "effect", "retraction_date",
                                           "notice_doi", "retraction_watch_id", "supercon_records", "other_supercon_records_same_formula"])
    papers.sort_values(["effect", "year", "doi"], ascending=[False, True, True]).to_csv(ROOT / "data" / "retracted_papers.csv", index=False)
    rows = pd.DataFrame(rows, columns=["doi", "effect", "dataset", "row_id", "formula", "tc_k"]).drop_duplicates()
    rows.sort_values(["dataset", "doi"], kind="stable").to_csv(ROOT / "data" / "retracted_rows.csv", index=False)
    print(rows.groupby(["dataset", "effect"]).size())


if __name__ == "__main__":
    main()
