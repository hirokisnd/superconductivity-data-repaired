"""Corrections proposed for the NIMS SuperCon datasheet Ver.240322.

Each entry was checked one by one by an AI (Claude), not by a person. `current` is asserted against the datasheet, so a stale or
mistyped entry fails. Writes data/supercon_corrections.csv.
"""
import re

import pandas as pd

from common import ROOT
from link import official

NAME = "The record's own name field"
# num, field, current, proposed, basis, evidence, source
E = [
    ("156315", "tc", "62", "6.2", "paper", "Paper: Tc of 5.8, 7.8, 8.0, 7.8 and 6.2 K for x = 0, 0.03, 0.05, 0.08 and 0.10",
     "https://arxiv.org/abs/0910.1711"),
    ("156315", "tcsus", "62", "6.2", "paper", "Same as tc", "https://arxiv.org/abs/0910.1711"),
    ("158158", "tc", "287", "28.7", "decimal_point_inferred",
     "The record's own onset (t3) is 33.5 K; paper abstract: Tc about 35 K for (Rb,Cs)EuFe4As4",
     "https://doi.org/10.1103/PhysRevB.98.014518"),
    ("158158", "t2", "287", "28.7", "decimal_point_inferred", "Same as tc", "https://doi.org/10.1103/PhysRevB.98.014518"),
    ("158159", "tc", "287", "28.7", "decimal_point_inferred", "Same as 158158", "https://doi.org/10.1103/PhysRevB.98.014518"),
    ("158159", "t2", "287", "28.7", "decimal_point_inferred", "Same as 158158", "https://doi.org/10.1103/PhysRevB.98.014518"),
    ("158771", "tc", "75", "7.5", "decimal_point_inferred",
     "Paper abstract: Tc slightly higher than Ca3Ir4Sn13, which is 6.8 K in record 158770",
     "https://doi.org/10.1103/PhysRevB.93.134505"),
    ("158771", "t2", "75", "7.5", "decimal_point_inferred", "Same as tc", "https://doi.org/10.1103/PhysRevB.93.134505"),
    ("157106", "t3", "39", "3.9", "decimal_point_inferred", "The record's own tc is 3.8 K", ""),
    ("4999", "element", "Y1Ba2Cu285Ni0.15O7-z", "Y1Ba2Cu2.85Ni0.15O7-z", "record_itself", NAME + " is YBa2(cu,Ni)3O7", ""),
    ("6884", "element", "Nd185Ce0.15Cu1O4-z", "Nd1.85Ce0.15Cu1O4-z", "record_itself", NAME + " is (Nd,Ce)2CuO4", ""),
    ("6997", "element", "Pr185Ce0.15Cu1O4", "Pr1.85Ce0.15Cu1O4", "record_itself", NAME + " is (Pr,Ce)2CuO4", ""),
    ("150976", "element", "La1.85Sr0.15Cu98Ni0.02O4", "La1.85Sr0.15Cu0.98Ni0.02O4", "record_itself", NAME + " is (La,Sr)2(Cu,Ni)O4", ""),
    ("30959", "element", "Sm1Ba-1Cu3O6.94", "Sm1Ba2Cu3O6.94", "record_itself", NAME + " is SmBa2Cu3Oz", ""),
    ("5648", "element", "Hg0.49Cr0.51Sr2Ca0.44Yo0.56Cu2O7.28", "Hg0.49Cr0.51Sr2Ca0.44Y0.56Cu2O7.28", "record_itself", NAME + " has Y; Yo is not an element", ""),
    ("5217", "element", "Lu0.1Py0.9Ba2Cu3O7", "Lu0.1Pr0.9Ba2Cu3O7", "record_itself", NAME + " is (Lu,Pr)Ba2Cu3O7", ""),
    ("12361", "element", "Nd1Ba2Cy2.85Zn0.15O7-y", "Nd1Ba2Cu2.85Zn0.15O7-y", "record_itself", NAME + " is NdBa2(Cu,Zn)3O7", ""),
    ("12634", "element", "Ho1Ba2Cu2.85No0.15O7-y", "Ho1Ba2Cu2.85Ni0.15O7-y", "record_itself", NAME + " is HoBa2(Cu,Ni)3O7", ""),
    ("20121", "element", "Hg1Sr2Tp0.333Ce0.667Cu2O6+z", "Hg1Sr2Tb0.333Ce0.667Cu2O6+z", "record_itself", NAME + " is HgSr2(Tb,Ce)Cu2O6", ""),
    ("617", "element", "La2O4", "La2Cu1O4", "record_itself", NAME + " is La2CuO4", ""),
    ("5801", "element", "Bi2Sr2Ca1I0.06O8.242", "Bi2Sr2Ca1Cu2I0.06O8.242", "record_itself", NAME + " is Bi2 Sr2 Ca Cu2 O8 Ix", ""),
    ("6498", "element", "Nd1.3Ba1.3Sr0.4O6.828", "Nd1.3Ba1.3Sr0.4Cu3O6.828", "record_itself", NAME + " is (Nd,Ba,Sr)3Cu3Oz", ""),
    ("6150", "element", "Bi2Sr2Ca2Oz", "Bi2Sr2Ca2Cu3Oz", "record_itself", NAME + " is (Bi,Pb)2Sr2Ca2Cu3O10", ""),
    ("7287", "element", "Bi1.6Pb0.4Sr2Ca3.6Oz", "Bi1.6Pb0.4Sr2Ca2Cu3.6Oz", "record_itself", "Title has Bi1.6Pb0.4Sr2Ca2Cu2+xOy", ""),
    ("7311", "element", "Bi1.95Sr1.45La0.6Ca1O6+z", "Bi1.95Sr1.45La0.6Cu1O6+z", "record_itself", NAME + " is Bi2(Sr,La)2CuO6", ""),
    # wrong element, reported by liss-zy00 in issue 1 and checked again here
    ("102920", "element", "Co0.44Mo0.56", "C0.44Mo0.56", "other_source",
     "Roberts (1976) p. 627 lists C0.44Mo0.56 at 13.0 K; so does record 40727", "https://doi.org/10.1063/1.555540"),
    ("103851", "element", "Bi0.3Zn0.7", "Bi0.3Zr0.7", "other_source",
     "Roberts (1976) p. 625 lists Bi0.3Zr0.7 at 1.51 K; so does record 100730", "https://doi.org/10.1063/1.555540"),
    ("100894", "element", "C1.45Y0.9Zn0.1", "C1.45Y0.9Zr0.1", "other_source",
     "US patent 3586641, Table II: (Y0.9Zr0.1)C1.45 at 13.0 K, and other rows equal those of this reference; "
     "NBS Technical Note 724 also has Zr for this reference, but Roberts (1976) p. 633 prints Zn",
     "https://patents.google.com/patent/US3586641A"),
    ("101537", "element", "Ir1.5O0.5Y1", "Ir1.5Os0.5Y1", "other_source",
     "CRC Handbook, Properties of Superconductors, lists Ir1.5Os0.5 at 2.4 K next to IrOsY at 2.6 K (it omits Y); "
     "record 103230 has Y1Ir1.5Os0.5 at 2.4 K; Roberts (1976) prints O. The 1959 paper was not read",
     "https://stuart.wimbush.eu/publications/non-doi/978-1-03-212171-0.pdf"),
    ("103856", "tc", "1.3", "13.0", "paper",
     "Laboratory version of the paper (UCRL-11533 Rev., 1964), abstract: 13.0 K for cubic molybdenum carbide; "
     "so do records 40727 and 100783. NBS Technical Note 482 prints 1.30 K for this paper",
     "https://escholarship.org/uc/item/1030h97r"),
    ("103856", "t2", "1.3", "13.0", "paper", "Same as tc", "https://escholarship.org/uc/item/1030h97r"),
    ("109951", "element", "Mg1Co1Ni3", "Mg1C1Ni3", "paper", "Paper: MgCNi3 with Tc of about 7.6 K",
     "https://arxiv.org/abs/cond-mat/0105280"),
    ("111030", "element", "Mg1Cu1Ni3", "Mg1C1Ni3", "paper", "Preprint of the paper: MgCNi3 with Tc of about 7.2 K",
     "https://arxiv.org/abs/cond-mat/0108397"),
    ("111029", "element", "Y2Cu2I2", "Y2C2I2", "record_itself", "Name field and title have Y2C2I2", ""),
    ("109222", "element", "Nb1C0.5Ni0.5", "Nb1C0.5N0.5", "record_itself",
     "Name field and title have NbC/NbN; the record says that the C:N ratio is not given, so 0.5 is not a measured amount", ""),
    ("158882", "element", "Bi2Sr2Cu1O8+d", "Bi2Sr2Ca1Cu2O8+d", "record_itself", "Title has Bi2Sr2CaCu2O8+delta; Tc is 91 K", ""),
]
MS = " is YBa2(Cu,Fe)3(O,S)7"
for num, cu, fe in (("7077", "2.85", "0.15"), ("7078", "2.55", "0.3"), ("7079", "2.55", "0.45")):
    s = f"Y1Ba2Ca{cu}Fe{fe}S{fe}Oz"
    # 7078: 2.55 + 0.3 does not add to 3, so the Cu amount may be wrong as well
    extra = "; amounts add to 2.85, not 3, so check them too" if num == "7078" else ""
    E.append((num, "element", s, s.replace("Ca", "Cu"), "record_itself", NAME + MS + extra, ""))
for num, y, ca in (("5654", "0.6", "0.4"), ("5655", "0.5", "0.5"), ("5656", "0.35", "0.65")):
    s = f"Hg0.8Mo0.2Sr2Y{y}Ca{ca}Ca2O6+z"
    E.append((num, "element", s, s.replace("Ca2O6", "Cu2O6"), "record_itself", NAME + " has Cu2 O6", ""))
for num, ba, la, ox in (("8619", "1.9", "0.1", "6.86"), ("8620", "1.8", "0.2", "6.81"), ("8621", "1.7", "0.3", "6.77"),
                        ("8622", "1.65", "0.35", "6.69"), ("8623", "1.6", "0.4", "6.68"), ("8624", "1.5", "0.5", "6.64")):
    s = f"Nd1Ba{ba}La{la}O{ox}"
    E.append((num, "element", s, s.replace("O", "Cu3O"), "record_itself", NAME + " is Nd(Ba, La)2Cu3Oz", ""))
for num, r in (("154865", "Eu"), ("154866", "Sm"), ("154867", "Nd")):
    s = f"{r}1Sr2Ta0.8Sn0.2O8-z"
    E.append((num, "element", s, s.replace("O8", "Cu2O8"), "record_itself", NAME + f" is {r}Sr2(Ta,Sn)Cu2O8-z", ""))


def main():
    o, _ = official()
    o = o.set_index("num")
    rows = [list(e) for e in E]
    for num, r in o[o.element.fillna("").str.contains(r"IN0\.|LI0\.")].iterrows():
        rows.append([num, "element", r.element, re.sub(r"IN(?=0\.)", "In", re.sub(r"LI(?=0\.)", "Li", r.element)),
                     "record_itself", f"{NAME} is {r['name']}; IN and LI read as I + N and L + I", ""])
    out = []
    for num, field, cur, new, basis, ev, src in rows:
        r = o.loc[num]
        assert r[field] == cur, (num, field, r[field], cur)
        assert new != cur
        out.append(dict(num=num, field=field, current=cur, proposed=new, basis=basis, evidence=ev,
                        source=src, refno=r.refno, name=r["name"], title=r.title))
    d = pd.DataFrame(out)
    d.to_csv(ROOT / "data" / "supercon_corrections.csv", index=False)
    print(len(d), d.num.nunique(), d.basis.value_counts().to_dict())


if __name__ == "__main__":
    main()
