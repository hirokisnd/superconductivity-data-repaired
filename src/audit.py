"""Flag defective formulas in the UCI superconductivity data. Writes data/flags.csv."""
import re

import pandas as pd

from common import ROOT, copper_valence_ceiling, load, parse

# Hand-read typos: only cases where one reading is clearly intended.
TYPOS = {
    "Pr185Ce0.15Cu1O4": ("Pr1.85Ce0.15Cu1O4", "decimal point lost"),
    "La1.85Sr0.15Cu98Ni0.02O4": ("La1.85Sr0.15Cu0.98Ni0.02O4", "decimal point lost"),
    "La1.85Sr0.15CuNi0.037O4": ("La1.85Sr0.15Cu0.963Ni0.037O4", "Cu amount lost"),
    "La1.85Sr0.15CuNi0.04O4": ("La1.85Sr0.15Cu0.96Ni0.04O4", "Cu amount lost"),
    # these read correctly in the original SuperCon datasheet
    "Y0.8Pr0.2Ba23O7.6": ("Y0.8Pr0.2Ba2Cu3O7.6", "SuperCon has Ba2Cu3; Cu was lost"),
    "Sm12Cu2.96Ni0.04O6.88": ("Sm1Ba2Cu2.96Ni0.04O6.88", "SuperCon has Sm1Ba2; Ba was lost"),
    "Ba1Pb0.75Bi0.253": ("Ba1Pb0.75Bi0.25O3", "SuperCon has Bi0.25O3; O was lost"),
    # written O2N+3 for the series B1Sr2Ca(n-1)Cu(n)O(2n+3); UCI took N = 1 for every n
    "B1Sr2Ca2Cu3O5": ("B1Sr2Ca2Cu3O9", "SuperCon has O2N+3 with n = 3"),
    "B1Sr2Ca3Cu4O5": ("B1Sr2Ca3Cu4O11", "SuperCon has O2N+3 with n = 4"),
    "B1Sr2Ca4Cu5O5": ("B1Sr2Ca4Cu5O13", "SuperCon has O2N+3 with n = 5"),
    # wrong element in SuperCon itself, reported by liss-zy00 in issue 1; evidence in data/supercon_corrections.csv
    "Co0.44Mo0.56": ("C0.44Mo0.56", "carbon written as Co"),
    "Mg1Co1Ni3": ("Mg1C1Ni3", "carbon written as Co"),
    "Mg1Cu1Ni3": ("Mg1C1Ni3", "carbon written as Cu"),
    "Y2Cu2I2": ("Y2C2I2", "carbon written as Cu"),
    "Nb1C0.5Ni0.5": ("Nb1C0.5N0.5", "nitrogen written as Ni; the C:N ratio is not given in the record"),
    "Bi0.3Zn0.7": ("Bi0.3Zr0.7", "zirconium written as Zn"),
    "C1.45Y0.9Zn0.1": ("C1.45Y0.9Zr0.1", "zirconium written as Zn"),
    "Ir1.5O0.5Y1": ("Ir1.5Os0.5Y1", "osmium written as O"),
}
# The formula is right but Tc is wrong. Dropped, since critical_temp is never changed here.
TC_WRONG = {
    ("C0.44Mo0.56", 1.3): "Tc 13.0 K became 1.3 K, see data/supercon_corrections.csv; row 10499 has this formula at 13 K",
}
# A dopant written with no amount (HgBa2CuFO4). It became 1; the real amount is unknown.
NO_AMOUNT = re.compile(r"(?<![A-Z][a-z])[FH]O\d|Cu3FeO7|Cu1FeO4|CaBa2Cu3NiO")
CU_LOST = {"Y1Ba23O"}          # Y1Ba2Cu3Oz in SuperCon: both Cu and oxygen are wrong


def fix_typo(f):
    if f in TYPOS:
        return TYPOS[f]
    if re.search(r"IN0\.\d+O4$", f):   # In written IN, read as iodine + nitrogen
        return f.replace("IN", "In"), "In written as IN, read as I + N"
    return None


def main():
    u, _ = load()
    prov = pd.read_csv(ROOT / "data" / "provenance.csv", keep_default_na=False, dtype=str)
    rows = []
    for i, (f, tc) in enumerate(zip(u.material.astype(str), u.critical_temp)):
        comp = parse(f)
        v = copper_valence_ceiling(comp)
        rule = note = fixed = ""
        typo = fix_typo(f)
        if f in CU_LOST:
            rule, note = "typo", "SuperCon has Y1Ba2Cu3Oz; Cu was lost and oxygen is unknown"
        # O(1-z) really is close to 1 (iron arsenides), so those rows stay
        elif re.search(r"O$", f) and not prov.oxygen_as_written[i].startswith("1-"):
            rule, note = "oxygen_unknown_read_as_1", "formula ends in a bare O"
        elif (f, tc) in TC_WRONG:
            rule, note = "typo", TC_WRONG[f, tc]
        elif typo:
            rule, (fixed, note) = "typo", typo
        elif NO_AMOUNT.search(f):
            rule, note = "dopant_amount_unknown_read_as_1", "SuperCon gives no amount"
        elif v is not None and v < 1 and comp.get("S", 0) <= comp["O"]:   # skip sulfides
            rule, note = "charge_impossible", "needs copper below +1"
        rows.append(dict(row=i, material=f, critical_temp=tc, rule=rule,
                         cu_valence_ceiling=None if v is None else round(v, 3),
                         corrected=fixed, note=note))
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "data" / "audit_all.csv", index=False)
    fl = d[d.rule != ""]
    print(fl.rule.value_counts())
    b = d[d.rule == "oxygen_unknown_read_as_1"]
    cu = b[b.cu_valence_ceiling.notna()]
    ok = d[(d.rule == "") & d.cu_valence_ceiling.notna()]
    print("bare O with a copper check", len(cu), "impossible", (cu.cu_valence_ceiling < 1).sum())
    print("unflagged Cu oxides", len(ok), "min ceiling", ok.cu_valence_ceiling.min())
    print(d[d.rule.isin(["typo", "dopant_amount_unknown_read_as_1"])][["material", "corrected"]])


if __name__ == "__main__":
    main()
