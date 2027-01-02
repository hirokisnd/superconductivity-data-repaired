"""Checks on the published files. They need no raw download."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import copper_valence_ceiling, features, parse  # noqa: E402

D = pd.read_csv(ROOT / "data" / "repaired.csv", keep_default_na=False)
P = pd.read_csv(ROOT / "data" / "provenance.csv", keep_default_na=False, dtype=str)
T = pd.read_csv(ROOT / "data" / "train_repaired.csv.gz")


def test_row_numbers_line_up():
    assert len(D) == len(P) == 21263
    assert (D.row == np.arange(21263)).all()
    assert (D.material == P.material).all()


def test_every_flagged_row_has_an_action_and_only_those():
    assert ((D.rule != "") == (D.action != "keep")).all()
    assert (D[D.action == "drop"].repaired_material == "").all()


def test_unknown_oxygen_is_impossible_as_read():
    b = D[D.rule == "oxygen_unknown_read_as_1"]
    v = b.material.map(lambda f: copper_valence_ceiling(parse(f))).dropna()
    assert len(v) > 1800 and (v < 1).all()


def test_estimated_formulas_are_possible():
    b = D[D.action == "oxygen_estimated"]
    v = b.repaired_material.map(lambda f: copper_valence_ceiling(parse(f))).dropna()
    assert (v >= 1).all()


def test_estimate_changes_only_oxygen():
    for a, b in D[D.action == "oxygen_estimated"][["material", "repaired_material"]].to_numpy():
        x, y = parse(a), parse(b)
        assert {e: v for e, v in x.items() if e != "O"} == {e: v for e, v in y.items() if e != "O"}


def test_original_database_has_a_letter_where_uci_has_1():
    b = P[(D.rule == "oxygen_unknown_read_as_1") & (P.link != "none")]
    assert b.oxygen_as_written.str.fullmatch("[xyzXYZ]").mean() > 0.99


def test_feature_table_matches_repaired_formulas():
    assert T.row.tolist() == D[D.action != "drop"].row.tolist()
    props = pd.read_csv(ROOT / "data" / "element_properties.csv", index_col="element",
                        keep_default_na=False).astype(float)
    pick = T.sample(500, random_state=0)
    comps = [parse(f) for f in D.repaired_material[pick.row]]
    f = features(comps, props)
    assert np.allclose(f, pick[f.columns], rtol=1e-5, atol=1e-5)


def test_jsonl_holds_the_flagged_rows():
    rows = [json.loads(x) for x in open(ROOT / "data" / "flags.jsonl")]
    assert [r["row"] for r in rows] == D[D.rule != ""].row.tolist()


def test_stanev_audit():
    s = pd.read_csv(ROOT / "data" / "stanev_audit.csv", keep_default_na=False)
    assert (s.row == np.arange(16414)).all()
    assert ((s.Tc == 0) == (s.zero_basis != "")).all()
    assert (s[s.zero_basis == "tested_not_found"].tested_down_to_K != "").all()
    assert (s[s.zero_basis == "contradicted_tc_reported"].reported_tc_max_K.astype(float) > 0).all()
    known = s[s.name.isin(["Nb3Al1", "V3Si1", "Nb1N1", "Nb3Ge1"])]
    assert len(known) == 4 and known.zero_basis.str.startswith("contradicted").all()


def test_column_descriptions_match_files():
    pkg = json.load(open(ROOT / "datapackage.json"))
    for r in pkg["resources"]:
        if "schema" in r:
            f = pd.read_csv(ROOT / r["path"], keep_default_na=False, low_memory=False)
            assert list(f.columns) == [c["name"] for c in r["schema"]["fields"]]
            for c in r["schema"]["fields"]:
                if "enum" in c.get("constraints", {}):
                    assert set(f[c["name"]]) <= set(c["constraints"]["enum"])


def test_supercon2_audit():
    a = pd.read_csv(ROOT / "data" / "supercon2_audit.csv", keep_default_na=False, low_memory=False)
    assert (a.row == np.arange(18943)).all() and a.id.is_unique
    assert ((a.shorthand != "") == a.rules.str.contains("shorthand_read_as_elements")).all()
    rep = a[a.repeats_row != ""]
    first = a.loc[rep.repeats_row.astype(int)]
    assert (rep.repeats_row.astype(int) < rep.row).all()
    assert (rep.Tc.to_numpy() == first.Tc.to_numpy()).all()


def test_shorthand_meanings():
    from supercon2 import CEILING, above_range, expand
    assert expand("Bi", "2212") == "Bi2Sr2CaCu2O8"
    assert expand("Bi", "2201") == "Bi2Sr2CuO6"
    assert expand("Hg", "1223") == "HgBa2Ca2Cu3O8"
    assert expand("Tl", "2223") == "Tl2Ba2Ca2Cu3O10"
    assert expand("Y", "123") == "YBa2Cu3O7"
    assert expand("Bi", "1234") == ""
    # real records must stay inside the ceilings
    for f, tc in {"HgBa2Ca2Cu3O8": 134, "MgB2": 39, "SmFeAsO": 55, "Nb3Ge": 23, "FeSe": 100}.items():
        assert not above_range(parse(f), tc, False)
    assert above_range(parse("LaFeAsO"), 150, False) and CEILING["iron"] < 150


def test_supercon_corrections():
    c = pd.read_csv(ROOT / "data" / "supercon_corrections.csv", keep_default_na=False, dtype=str)
    assert not c.duplicated(["num", "field"]).any()
    assert (c.current != c.proposed).all() and (c.evidence != "").all()
    assert (c[c.basis == "paper"].source != "").all()


def test_nickelates():
    n = pd.read_csv(ROOT / "data" / "nickelates.csv", keep_default_na=False, dtype=str)
    assert n.id.is_unique and len(n) == 97 and n.arxiv.nunique() == 64
    assert n.arxiv.str.fullmatch(r"\d{4}\.\d{5}").all()
    num = n[["tc_onset_k", "tc_zero_k", "tc_other_k", "pressure_gpa"]].apply(pd.to_numeric)
    tc = num.iloc[:, :3]
    assert (tc.notna().any(axis=1) == (n.result == "superconducting")).all()
    assert tc.max().max() < 100 and num.pressure_gpa.max() <= 210
    both = num.dropna(subset=["tc_onset_k", "tc_zero_k"])
    assert (both.tc_onset_k > both.tc_zero_k).all()
    assert n[num.tc_zero_k.notna()].evidence.str.startswith("zero_resistance").all()


def test_3dsc_audit():
    a = pd.read_csv(ROOT / "data" / "3dsc_audit.csv", keep_default_na=False)
    assert not a.duplicated(["subset", "formula_sc", "tc"]).any()
    up = a.finding == "superconducts_only_under_pressure"
    assert (a[up].tc > 0).all() and (a[up].supercon_nums != "").all()
    assert (a[~up & (a.finding != "")].tc == 0).all()


def test_candidates():
    c = pd.read_csv(ROOT / "data" / "candidates.csv", keep_default_na=False)
    s = json.loads((ROOT / "results" / "candidates_check.json").read_text())
    assert c.formula.is_unique and (c.tc_computed >= 5).all() and (c.e_above_hull <= 0.03).all()
    near = pd.to_numeric(c.nearest_distance)
    assert ((near <= 0.05) == (c.tier == "C")).all()
    assert (c[c.tier == "A"].tc_model >= 2.995).all() and (c[c.tier == "B"].tc_model <= 3.005).all()
    assert all(s["candidates"][k] == (c.tier == k).sum() for k in "ABC")
    known = {frozenset(parse(f).items()) for f in D.material}
    assert not [f for f in c.formula if frozenset(parse(f).items()) in known]


def test_simulation():
    from simulation import CONTROL_TC, allen_dynes, moments
    s = json.loads((ROOT / "results" / "simulation.json").read_text())
    for name, r in s["compounds"].items():
        lam, wlog, w2 = moments(name, 4)
        # the coupling integrated here must match the one Quantum ESPRESSO printed (fourth broadening)
        printed = [x for x in (ROOT / "simulation" / name / "lambda").read_text().splitlines() if "Broadening" in x][3]
        assert abs(lam - float(printed.split()[3])) < 0.01
        assert abs(allen_dynes(lam, wlog, w2, 0.10) - r["tc_mu_0_10"]) < 0.06
        coarse = allen_dynes(*moments(name + "/q222", 4), 0.10)
        assert abs(coarse - r["tc_mu_0_10_coarse_2x2x2_grid"]) < 0.06
    assert abs(s["compounds"]["LiGa2Rh"]["tc_scaled_to_control"] - CONTROL_TC) < 0.05


def test_retractions():
    p = pd.read_csv(ROOT / "data" / "retracted_papers.csv", keep_default_na=False)
    r = pd.read_csv(ROOT / "data" / "retracted_rows.csv", keep_default_na=False, dtype=str)
    assert p.doi.is_unique and set(r.doi) <= set(p.doi) and not r.duplicated(["doi", "dataset", "row_id"]).any()
    u = r[r.dataset == "uci"]
    d = D.set_index("row").loc[u.row_id.astype(int)]
    assert (d.material.to_numpy() == u.formula.to_numpy()).all()
    assert np.allclose(d.critical_temp.to_numpy(), u.tc_k.astype(float))
    n = p.set_index("doi").supercon_records
    assert r[r.dataset == "supercon"].groupby("doi").size().to_dict() == n[n > 0].to_dict()


def test_hydrides():
    h = pd.read_csv(ROOT / "data" / "hydrides.csv", dtype=str, keep_default_na=False)
    assert h.id.is_unique and len(h) == 63 and h.arxiv.nunique() == 49
    assert h.tc_k.astype(float).between(1, 300).all() and h.pressure_gpa.astype(float).between(10, 400).all()
    assert h[["field_shift", "isotope_shift", "magnetic_signal"]].isin(["0", "1"]).all().all()
    # every row has some evidence, and rows without a resistance measurement have a magnetic one
    assert (h[h.resistance == "not_used"].magnetic_signal == "1").all()
    retracted = pd.read_csv(ROOT / "data" / "retracted_papers.csv", dtype=str, keep_default_na=False)
    assert not set(h[h.doi != ""].doi.str.lower()) & set(retracted.doi.str.lower())


def test_new_superconductors():
    n = pd.read_csv(ROOT / "data" / "new_superconductors.csv", dtype=str, keep_default_na=False)
    assert n.id.is_unique and len(n) == 232 and n.arxiv.nunique() == 206
    assert not n.duplicated(["formula", "pressure_gpa"]).any()
    assert n.tc_k.astype(float).between(0.05, 80).all()
    p = pd.to_numeric(n.pressure_gpa)
    assert ((p == 0) == ~n.route.eq("pressure")).sum() >= len(n) - 1  # sodium-graphite is made under pressure
    assert (n[n.pressure_gpa == ""].note != "").all()
    for r in n[n.composition != ""].itertuples():
        assert set(parse(r.composition)) == set(r.elements.split("-")), r.formula
    # nothing here was already listed before 2017 as an ambient-pressure superconductor with the same Tc, unless noted
    old = n[(n.pressure_gpa == "0") & (pd.to_numeric(n.supercon_tc_year) < 2017)]
    assert (old.note != "").all()
    retracted = pd.read_csv(ROOT / "data" / "retracted_papers.csv", dtype=str, keep_default_na=False)
    assert not set(n[n.doi != ""].doi.str.lower()) & set(retracted.doi.str.lower())
    r = json.loads((ROOT / "results" / "new_superconductors.json").read_text())
    assert r["rows"] == len(n) and r["earlier_test_without_superconductivity"] == (n.tested_before_to_k != "").sum()


def test_time_split():
    t = pd.read_csv(ROOT / "data" / "time_split.csv")
    assert t.row.is_unique and (t.system_first_year <= t.year).all()
    assert set(t.row) <= set(D[D.action != "drop"].row)
    assert (t.year.to_numpy() == pd.to_numeric(P.year[t.row]).to_numpy()).all()
    r = json.loads((ROOT / "results" / "time_split.json").read_text())
    # the published results were computed before row 13118 (1973) was dropped for its wrong Tc
    assert D.action[13118] == "drop" and P.year[13118] == "1973"
    years = pd.concat([t.year, pd.Series([1973])])
    assert r["rows"] == len(years)
    for c in r["cutoffs"]:
        assert c["train_rows"] == (years <= c["train_to"]).sum()
        assert c["random_split"]["mae"] < c["later_all"]["mae"]
