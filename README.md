# Repaired superconductivity data

The [UCI superconductivity dataset](https://doi.org/10.24432/C53P47) (21,263 materials with their critical temperature, Tc) is a common training set for models that predict Tc. **In 1,921 of its rows the oxygen content is wrong.** The source database wrote it as an unknown, such as `YBa2Cu3Oz`. The letter was lost and the row became `YBa2Cu3O`, which is read as one oxygen atom instead of about seven.

The rows affected are mostly the copper oxides, the family with the highest Tc at normal pressure:

| Rows | Total | Oxygen unknown, read as 1 |
|---|---|---|
| All | 21,263 | 1,921 (9%) |
| Copper oxides | 10,532 | 1,901 (18%) |
| Tc of 77 K or more | 3,952 | 967 (24%) |

This repository flags those rows and 113 others, offers repaired formulas and features, and links UCI rows to their original records.

It also audits a second common table, [Stanev et al. (2018)](#second-table-stanev-et-al-2018), where 1,122 of the 3,966 materials listed with Tc = 0 have no record showing that they fail to superconduct.

A third table, [SuperCon2](#third-table-supercon2), was extracted from papers by software. There, 1,617 rows have a shorthand name or label such as `Bi2212` read as chemical elements.

日本語の要約は[下](#日本語)にあります。

## Use it

`data/train_repaired.csv.gz` replaces UCI's `train.csv`. It has the same 81 feature columns and target, plus `row`, the row number in the UCI file.

```python
import pandas as pd
train = pd.read_csv("data/train_repaired.csv.gz")
```

To only remove the defective rows from a copy you already have:

```python
flags = pd.read_csv("data/repaired.csv", keep_default_na=False)
train = pd.read_csv("train.csv")[(flags.rule == "").to_numpy()]
```

| File | Content |
|---|---|
| `data/repaired.csv` | Every UCI row: defect, action taken, repaired formula |
| `data/flags.jsonl` | Only the 2,034 defective rows |
| `data/train_repaired.csv.gz` | The 81 features, recomputed for 21,033 rows |
| `data/provenance.csv` | UCI row to SuperCon record number, reference, year and original formula |
| `data/element_properties.csv` | The element values behind the UCI features |
| `data/stanev_audit.csv` | Every row of the 2018 table: formula defects and the basis for each Tc = 0 |
| `data/supercon2_audit.csv` | Every row of the cleaned SuperCon2 table: rules triggered, parent compound, repeats |
| `data/supercon_corrections.csv` | 62 proposed corrections for the NIMS SuperCon datasheet itself |
| `data/3dsc_audit.csv` | Compositions in 3DSC with an unsupported Tc = 0, or a Tc that exists only under pressure |
| `data/nickelates.csv` | 97 measurements on nickel oxides from 64 papers, 2019 to 2026, which SuperCon does not cover |
| `data/candidates.csv` | 100 compounds that published calculations expect to superconduct at 5 K or above and that these databases have no record of |
| `simulation/`, `results/simulation.json` | Electron-phonon calculation for LiGa2Ru and for the control LiGa2Rh |
| `data/retracted_papers.csv` | 28 retracted papers on superconductors, with the notice and what it withdraws |
| `data/retracted_rows.csv` | The rows of SuperCon, UCI, Stanev 2018, 3DSC and SuperCon2 that come from those papers |
| `data/not_reproduced.csv` | 11 published retests that did not find the reported superconductivity |
| `data/hydrides.csv` | 63 measurements of superconducting hydrogen compounds from 49 papers, mostly at 90 to 320 GPa |
| `data/new_superconductors.csv` | 232 superconductors (or new phases, or the first superconductivity under pressure) reported from 2017 to 2026, from 206 papers |
| `data/time_split.csv`, `results/time_split.json` | Year of each UCI row and of its element combination, for "train on the past, test on the future" |
| `datapackage.json` | Machine-readable description of every column |

## Defects

| `rule` | Rows | Meaning |
|---|---|---|
| `oxygen_unknown_read_as_1` | 1,921 | Oxygen was a letter or absent in the source |
| `charge_impossible` | 71 | Oxygen is stated, but too low for the metals present. Many of these are already wrong or incomplete in the source |
| `typo` | 26 | Lost or misplaced decimal point, lost element or wrong element, such as `Pr185Ce0.15Cu1O4`, or `Mg1Co1Ni3` for MgCNi3 |
| `dopant_amount_unknown_read_as_1` | 16 | Such as `HgBa2CuFO4`, where the source gives no fluorine amount |

## Evidence

- **Original records.** 21,194 of 21,263 UCI rows were matched to the [NIMS SuperCon datasheet](https://doi.org/10.48505/nims.4487). Of the 1,921 oxygen rows, 1,908 were matched, and 1,900 of those have only a letter (`z`, `x` or `y`) for oxygen. The other 8 have no amount.
- **Chemistry.** All 1,901 affected copper oxides would need copper below +1, which does not occur in oxides. The test assumes the lowest usual charge for every other metal, so it favours the row.
- **Features.** The code reproduces all 81 original features on all 21,263 rows to within 1e-7, so differences in the repaired table come from the formulas alone.

## How oxygen was filled in

1,780 rows received an estimate, taken from rows with the same or the most similar other elements. **An estimate is not a measurement.** `repair_basis` says which kind each row has. Tc was not used.

On 1,500 copper oxides with known oxygen, hidden for the test, 90% of estimates were within 4.3%. Rows with no close match were dropped, 230 in total across all defects.

## Effect on models

Mean absolute error in K, on the same defect-free test rows each time. Average of three 5-fold runs:

| Test | Model | Original | Defective rows removed | Repaired |
|---|---|---|---|---|
| Unseen element combinations, all | Extra Trees | 8.01 | 7.85 | **7.73** |
| Unseen element combinations, all | Boosting | 7.62 | 7.51 | **7.48** |
| Unseen element combinations, Tc ≥ 77 K | Extra Trees | 15.41 | 14.95 | **13.89** |
| Unseen element combinations, Tc ≥ 77 K | Boosting | 12.79 | 12.52 | **11.85** |
| Unseen formulas, all | Extra Trees | 4.84 | 4.83 | 4.80 |
| Unseen formulas, all | Boosting | 5.31 | 5.25 | 5.29 |

The repair helps when a model must predict element combinations it has not seen, which is the case that matters in a search. For close variants of known materials it makes almost no difference. In the Tc ≥ 77 K test, boosting improved in two of three runs and was 0.9% worse in the third. Per-run numbers, and a control that removes the same number of sound rows, are in `results/impact.csv`.

These model results, and those for the time split and the candidates below, were computed before the corrections reported in issue 1 were added (listed under [Corrections to SuperCon itself](#corrections-to-supercon-itself)). Repeating this table and the time split with the first seven of them changed no conclusion: the averages above moved by at most 0.36 K (13.89 became 14.25), which is mostly the effect of retraining with a different random order. The repaired data still gave the lowest error in the four rows with unseen element combinations.

## Second table: Stanev et al. (2018)

The [2018 table](https://github.com/vstanev1/Supercon) (16,414 rows) is used to teach models which materials do not superconduct. It gives Tc = 0 to 3,966 of them. SuperCon separates "looked for and not found down to temperature T" from "no Tc given", but the table stores 0 for both. Each zero was traced back:

| `zero_basis` | Rows | Meaning |
|---|---|---|
| `tested_not_found` | 2,729 | Tested; the lowest temperature reached is in `tested_down_to_K` |
| `comment_says_not_superconducting` | 115 | Stated in a comment |
| `no_result_recorded` | 962 | A record exists but gives no result either way |
| `no_matching_record` | 39 | No usable record found |
| `contradicted_tc_reported` | 80 | SuperCon has a Tc for this formula, such as Nb3Al, V3Si and NbN |
| `contradicted_superconducting_property` | 41 | A critical field or gap is recorded, mostly Nb-Ti type alloys |

The last four groups, 1,122 rows, should not be used as proof that a material does not superconduct. Some reported Tc values were measured under pressure or on films, so they are not always a property of the plain material. `pressure_mentioned` marks 32 of those 80 rows. Of the tested rows, 259 were only tested above 4.25 K.

On well-supported rows with unseen element combinations, removing the 1,122 rows from training raised the ROC AUC of an Extra Trees classifier from 0.811 to 0.821, in all five runs. It finds more superconductors (94% against 91%) but recognises fewer non-superconductors (42% against 49%) at the default threshold, because it has fewer negative examples.

The table also has 89 formulas ending in `OY`, where Y means "unknown amount" but a parser reads yttrium. They are marked in `formula_rule`.

That zeros were averaged into some Tc values, and that Nb3Al, V3Si and NbN are among the zeros, was reported earlier in [3DSC issue 3](https://github.com/aimat-lab/3DSC/issues/3).

## Third table: SuperCon2

[SuperCon2](https://github.com/lfoppiano/supercon) holds materials and Tc values that software extracted from arXiv papers. This audit covers its cleaned version, `supercon2_v23.04.28_cleanup.csv` (18,943 rows). `rules` lists every problem found in a row:

| Rule | Rows | Meaning |
|---|---|---|
| `shorthand_read_as_elements` | 1,617 | A structure code or sample label read as a formula. `Bi2212` means Bi2Sr2CaCu2O8, but the table has the element Bi |
| `acronym_read_as_elements` | 103 | `FeSCs` (iron-based superconductors) became Fe, S and Cs |
| `symbol_is_not_an_element` | 643 | Such as `RFeAsO`, where R stands for any rare earth |
| `tc_above_known_range` | 893 | Tc is higher than any well-established value for this kind of formula. Usually another temperature (magnetic order, pseudogap), a prediction, or a wrong formula |
| `hydride_without_pressure` | 252 | Tc over 40 K in a hydrogen compound with no pressure given |
| `tc_is_zero`, `tc_is_only_a_bound`, `tc_is_not_a_temperature` | 87 | Such as "down to 1.8 K" stored as Tc = 1.8 |

In total 3,574 rows (19%) have at least one. A further 2,128 only repeat an earlier row from the same paper (`repeats_row`).

**More than half of the rows listed as pure elements are not elements.** Of 2,861 such rows, 1,552 come from a shorthand, mostly for copper oxides. For example, 747 rows for `Bi2212` have a median Tc of 86 K. `parent_formula` gives the usual meaning for 1,536 rows. It is the undoped parent compound, not the exact sample.

The Tc ceilings (in `src/supercon2.py`) were tested on 25,029 hand-curated SuperCon records. Only 25 exceed them (0.1%), against 4.7% here. Those 25 are listed in `results/supercon_over_ceiling.csv`, and several look like errors in SuperCon itself, such as CsEuFe4As4 at 287 K.

The rules are signs of a problem, not proof. The papers were not opened, so check a row flagged only by `tc_above_known_range` or `hydride_without_pressure` before discarding it.

## Corrections to SuperCon itself

`data/supercon_corrections.csv` lists 62 proposed corrections in 57 records of the NIMS datasheet (Ver.240322). An AI (Claude) checked them one by one, no person has, and `basis` says how strong each one is:

- `paper` (6, in 4 records): the value was checked in the paper or its preprint. LaFePO0.9F0.1 is listed at 62 K, and the paper says 6.2 K.
- `other_source` (4): the original paper was not read, but a printed survey, a handbook or a patent by the same authors has the other element at the same Tc. `Co0.44Mo0.56` at 13 K is the carbide `C0.44Mo0.56`.
- `decimal_point_inferred` (7, in 4 records): the value contradicts the paper's abstract or the record's other fields, and moving the decimal point fixes it. The exact value is a guess. CsEuFe4As4 is listed with Tc 287 K and an onset of 33.5 K.
- `record_itself` (45): the formula contradicts the record's own name or title. For example, the name says `Cu2 O6` and the formula says `Ca2O6`.

These have not been confirmed by NIMS.

Nine of these records were reported by [liss-zy00 in issue 1](https://github.com/hirokisnd/superconductivity-data-repaired/issues/1). In eight, one element was written for another (Co or Cu for C, Ni for N, Zn for Zr, O for Os), and the formula is also corrected in `data/repaired.csv` and `data/train_repaired.csv.gz`. In the ninth, record 103856, the formula is right but Tc is 1.3 K instead of 13.0 K. This repository does not change `critical_temp`, so that UCI row (13118) is dropped; row 10499 has the same formula at 13 K. The weakest of the nine is record 101537, `Ir1.5Os0.5Y1`: its 1959 paper was not read, and the handbook that prints osmium leaves out yttrium.

## 3DSC, the dataset with crystal structures

[3DSC](https://github.com/aimat-lab/3DSC) (Sommer et al. 2023) pairs the compositions of the 2018 table with crystal structures, so it inherits the table's zeros. Its own filters removed almost all of the formula defects: only one is left.

| | 3DSC_MP | 3DSC_ICSD |
|---|---|---|
| Compositions | 5,759 | 9,150 |
| With Tc = 0 | 1,776 | 2,438 |
| of these, no record supports the zero | 296 (17%) | 655 (27%) |
| Tc > 0 that was reached only under pressure | 19 | 19 |

The last row matters because the structures are normally those at ambient pressure. BI3 is listed with 1.86 K, but SuperCon says it superconducts only above 23 GPa. The count is a minimum: it includes only records whose comment says "pressure-induced".

`data/3dsc_audit.csv` has one row per composition and joins on `formula_sc`. `tc_reported_maybe_under_pressure` marks zeros that may be right at ambient pressure, and these are not counted as unsupported. The [doubt about the zeros](https://github.com/aimat-lab/3DSC/issues/3) had been raised in that project before.

## Nickel oxides, 2019 to 2026

SuperCon has 8 records dated after 2020 and none for La3Ni2O7, reported at about 80 K in 2023. `data/nickelates.csv` adds 97 measurements from 64 arXiv papers: formula, structure type, sample form, substrate, pressure, onset and zero-resistance Tc, and the kind of evidence. Six rows are samples in which superconductivity was looked for and not found.

- Every row gives the arXiv number and version. `src/check_literature.py` downloads each paper and looks for the numbers. In 85 of the 91 rows with a Tc, the numbers lie within 300 characters of each other. The other six were read again: four are stated further apart in the text, and two come from the abstract.
- Formula, sample form, substrate and evidence were read by an AI (Claude) and are not covered by that check. Claude read the passages that state a Tc, not every paper in full.
- Definitions of "onset" differ between papers, by 14 K in one case. Compare `tc_zero_k` where it exists.
- `evidence` separates a resistance drop from zero resistance and from diamagnetism. A drop alone is weaker evidence.
- The table is a selection. It leaves out papers that are not on arXiv, values shown only in figures, and most of the pressure points within a paper.

## Values from retracted papers

Public tables still hold values from papers that were withdrawn. `data/retracted_rows.csv` lists them. Matching used the Retraction Watch data published by Crossref (version of 2026-12-23).

| Table | Rows from withdrawn results | Examples |
|---|---|---|
| NIMS SuperCon | 15 | Lu-H-N at 294 K, C-S-H at 287.7 K, C60 with CHBr3 at 115 K |
| UCI 464 | 12 | C60 with CHBr3 at 115 K, C60 at 52 K, YRh2Sn at 4.1 K |
| Stanev 2018 | 7 | C70 at 7 K, LuRh2Sn at 2.9 K |
| 3DSC | 4 (MP), 1 (ICSD) | ScRh2Sn at 2 K, Eu |

SuperCon marks six of its rows with a caution in the comment field, but the tables made from it dropped the comment.

- `effect = result_withdrawn`: the notice withdraws the result or its data. Remove these rows, with one exception: KOs2O6 is a superconductor according to 13 other SuperCon records, so only the withdrawn paper's value is in doubt (`other_supercon_records_same_formula`).
- `effect = publication_issue`: duplicated or copied text. The notice category says nothing about the measurement.
- Being on this list says nothing about the authors. Read the notice (`notice_doi`) for the reason.
- For tables that cite no papers, rows were matched by composition, and only where no other SuperCon record gives a positive Tc for it. Tc of Eu in those tables, 1.375 K, is the average of the withdrawn 2.75 K and a zero.
- The search used words in titles, so some retracted papers are surely missing. Expressions of concern without a retraction are left out.

`data/not_reproduced.csv` is a small, incomplete list of published retests that disagree with an earlier claim, such as ScInAu2, NbB and LK-99. `finding` separates "traced to an impurity" from "not seen" and "the compound could not be made". A failed retest does not prove that the first report was wrong. [roomtsc.com](https://roomtsc.com/wiki/claims/) keeps a list of room-temperature claims.

## Hydrogen compounds under pressure

Hydrides hold the highest Tc values on record, but only at pressures near those inside the Earth. SuperCon covers few of them after 2015. `data/hydrides.csv` lists 63 measurements from 49 arXiv papers with Tc, pressure and, above all, how the superconductivity was shown.

- `resistance` is `zero` (25 rows), `near_zero` (8), `residual` (3), `drop` (24) or `not_used` (3), as the authors describe it. A drop alone is weaker evidence.
- `field_shift`, `isotope_shift` and `magnetic_signal` are 1 where the same paper reports that kind of evidence. 0 means that we did not find it in the text, not that a test failed.
- The numbers were compared with the text of each paper by `src/check_literature.py`: in 60 of 63 rows they lie within 300 characters of each other, and the other three were read again. The evidence columns were read by an AI (Claude) from the relevant passages and are not covered by that check.
- Claims from retracted papers (C-S-H, N-doped Lu-H, one Y-H paper) are left out, and so is a later C-S-H report at 260 K (arXiv 2302.08622) from the same line of claims; see the section above. The 298 K value for LaSc2H24 is recent, and a later attempt did not obtain the compound (`data/not_reproduced.csv`).
- The table is a selection: papers not on arXiv are missing, such as those on LaBeH8 and BiH4, and most papers give more pressure points than are listed.
- Large tables of *calculated* hydrides already exist, such as [Zenodo 11502305](https://zenodo.org/records/11502305) and [14800413](https://zenodo.org/records/14800413). This one holds measurements only.

## Superconductors reported since 2017

The UCI table ends in 2016. `data/new_superconductors.csv` lists 232 materials that arXiv papers from 2017 to 2026 report as superconducting, one row each, with Tc and pressure. It is meant as fresh test data for models trained on the older tables.

- `route` is `as_made` (110 rows), `doped` (26), `alloy` (20), `intercalated` (4) or `pressure` (72). `pressure_gpa` is 0 for ambient pressure and blank where the paper gives no single value.
- `composition` is a formula that a program can parse, with small unknown deficits dropped. It is blank where the content is a variable.
- `tested_before_to_k` shows an earlier test in SuperCon that found no superconductivity in the same composition down to that temperature. This holds for 27 rows. Usually the new report used pressure, another crystal form or a lower temperature. W3Re2C is different: 6.2 K now, nothing down to 1.0 K in 1971.
- `supercon_tc_k` is the closest Tc in SuperCon for the same composition. SuperCon does not record pressure in these columns, so compare it only for ambient rows. The 135 rows with a blank `supercon_elements_first_year` have an element combination that SuperCon does not have at all.
- `text_*` are keyword flags set by a program, 1 where the paper mentions zero resistance, a diamagnetic signal or a heat-capacity anomaly. They do not judge the evidence, and 0 does not mean that a test failed.

**Checks.** The values were read by an AI (Claude). In 230 of 232 rows Tc and pressure lie within 300 characters of each other in the paper (`results/new_superconductors_check.json`); the other two carry a note. That check cannot tell an onset from a zero-resistance Tc, and the table mixes both. A separate check: SuperCon has its own records from 2017 or later for 27 of the ambient-pressure rows, and 25 of them agree within 10%. Compounds that SuperCon already listed with a similar Tc before 2017 were removed, and no DOI in the table is in the Retraction Watch list.

**Limits.** This is a selection from titles and abstracts, not a complete list, and it does not prove that a report was the first. Hydrides and nickelates have their own tables. Disputed claims such as LK-99 are left out. Much larger tables extracted by language models exist, such as [AutoSuperCon](https://arxiv.org/abs/2611.15627) and [NEMAD](https://arxiv.org/abs/2512.10847); this one is small and only holds materials reported as new.

**Would a model trained on data up to 2016 have predicted them?** Only roughly. The model of the next section, tested on 132 ambient-pressure materials, has a mean error of 3.4 K and a rank correlation of 0.42. Most of these Tc values are low (median 3.2 K), and always answering 5.7 K, the median of the older data without copper oxides, gives 4.36 K. The largest miss is La2O2Bi3AgS6, 0.5 K measured and 21 K predicted. All materials here do superconduct, so this says nothing about telling superconductors from other materials.

## Can past data predict later discoveries?

Models for Tc are usually scored on a random part of the data, where near-copies of each test material are in the training set. `src/time_split.py` trains on rows published up to a year and tests on the five years after it.

Mean error in K (always answering the median of the training data in brackets):

| Tested on | Random split | Later papers, known elements | Later papers, new element combinations |
|---|---|---|---|
| 1981 to 1985 | 1.1 (4.0) | 1.7 (5.8) | 2.5 (3.2) |
| 1986 to 1990 | 3.4 (19.7) | 23.8 (25.3) | 57.2 (57.6) |
| 1991 to 1995 | 4.4 (27.1) | 12.4 (47.9) | 17.7 (47.6) |
| 1996 to 2000 | 5.5 (30.0) | 11.6 (41.7) | 12.3 (35.0) |
| 2001 to 2005 | 5.0 (30.1) | 8.9 (27.9) | 12.7 (21.6) |
| 2006 to 2010 | 5.2 (28.8) | 6.5 (27.5) | 11.5 (17.2) |
| 2011 to 2015 | 4.8 (27.4) | 4.8 (14.5) | 9.3 (15.8) |

- **Errors on later papers are about 1.6 to 3.4 times those of a random split** in the periods after 1990, and larger again for new element combinations. The test sets differ in content, so compare each number with its bracket too.
- **It did not foresee the new families.** Trained on data before each discovery, it gives La1.85Ba0.15CuO4 4 K (measured about 30 K), MgB2 6 K (39 K), LaFeAsO0.9F0.1 12 K (26 K) and FeSe 3 K (8 K). For copper oxides the test period 1986 to 1990 is no better than answering the median.
- **It is good at ranking within known families.** Among new element combinations in 2006 to 2010, its top tenth held 26 of the best 30. Nearly all of that is copper oxides: without them it found 4 of 26, against 2.6 by chance. For 2001 to 2005 it found 0 of 14.

To build your own split, train on `year <= T` and test on `year > T`; a row is a new element combination if `system_first_year > T`. That column uses all of SuperCon, including records that UCI left out.

Limits: the year is that of the SuperCon record matched to the row, and SuperCon has some wrong years. Five rows that cannot be right as dated were removed, such as copper oxides from "1974", whose record cites an unrelated paper. A comparison of journal volume numbers, possible only for the larger journals, suggests that under 1% of the remaining rows are off by three years or more. Rows from withdrawn papers were removed. One model type was tested.

## Compounds worth testing

`data/candidates.csv` lists 100 compounds without a record in SuperCon or SuperCon2 for which a published electron-phonon calculation gives Tc of 5 K or more. **None is a confirmed superconductor, and none is a high-temperature one.** The calculated values are not ours: they come from Cerqueira et al. and Choudhary and Garrity (credits below). What this table adds is the check of which compounds were already measured, how often such calculations turned out right, and a second opinion from a composition model trained on the repaired data.

How far to trust it, from compounds that have both a calculation and a measurement (`results/candidates_check.json`; the model never saw these element combinations):

| Selection | Compounds | Superconduct | Measured Tc of 5 K or more |
|---|---|---|---|
| Calculated Tc of 5 K or more | 169 | 131 | 71 |
| ... and model Tc of 3 K or more | 17 | 16 | 13 |
| ... and model Tc below 3 K | 152 | 115 | 58 |

By source, 101 of 119 (Cerqueira et al.) and 30 of 50 (Choudhary and Garrity) superconduct, and 51 and 20 reach 5 K.

These rates are optimistic for the list, because SuperCon mostly records compounds that do superconduct, and crystal structures were not compared, only compositions. Seventeen compounds is also a small sample.

- **Tier A** (23): both indicators agree. **Tier B** (62): only the calculation. **Tier C** (15): the same elements in almost the same proportions were already measured, so these are not really untested. For tier C the calculation gives a median of 9.1 K, but only 2 of the 15 neighbours were measured at 5 K or more. That is a warning for the whole list.
- `dft_unreliable = 1` marks 8 oxides and fluorides, such as LiTiO2 and SrCuO3, whose calculated metal may in reality be a magnet or an insulator. Skip them unless you know the compound.
- `nearest_record` gives the closest measured composition with the same elements. Many entries are ordered cells that stand for an alloy, and some may never have been made: Materials Project includes hypothetical structures. Check that a compound exists before planning work on it.
- The calculations ignore effects that lower Tc in some families: large vibrations of light atoms in hydrides (TaH2, VH, TiH) and spin fluctuations in vanadium-rich metals. Cerqueira et al. name both.
- LiMoN2 is a known proposal by Cerqueira et al., not a new one.
- Magnetic elements, f-elements with open shells, beryllium and radioactive elements were left out.

## Own simulation of one candidate

The coupling between electrons and lattice vibrations was computed again, more finely than in a quick screening, for LiGa2Ru (tier B; JARVIS gives 7.2 K). LiGa2Rh, the same structure and a measured superconductor at 2.4 K ([Carnicom et al. 2019](https://oar.princeton.edu/bitstream/88435/pr19c6s16c/1/Importance%20of%20Specific%20Heat%20Characterization%20when%20Reporting%20New%20Superconductors-%20An%20Example%20of%20Superconductivity%20in%20LiGa%202%20Rh.pdf)), went through the same steps as a control.

| | LiGa2Rh (control) | LiGa2Ru (candidate) |
|---|---|---|
| Coupling strength λ | 0.78 | 0.74 |
| Tc, μ* = 0.10 | 5.7 K | 5.2 K |
| Tc, μ* = 0.13 | 4.6 K | 4.0 K |
| Tc after scaling λ so that the control is right | 2.4 K (by construction) | 2.0 K (1.7 to 2.2) |
| Measured | 2.4 K | no record found |

**The control failed as an absolute prediction: the method gives about twice the measured Tc.** So the 5 K for LiGa2Ru should not be believed as it stands. If the error is the same in both compounds, which is an assumption, LiGa2Ru becomes superconducting near 2 K, well below the published 7.2 K. No unstable vibration was found in either compound at the 8 wave vectors computed, so the cubic Heusler structure is at least locally stable. Other structures of LiGa2Ru were not compared.

**The grid of phonon wave vectors matters as much as the compound.** Repeating the last step with only the 2×2×2 part of the grid changes the result at μ* = 0.10 from 5.7 K to 1.8 K for LiGa2Rh and from 5.2 K to 4.9 K for LiGa2Ru. So 2×2×2 is not enough here, and 4×4×4 was not checked against a finer grid. This affects the candidate list: the values with `source = Choudhary2022` (19 of 100) come from a screening that used grids starting at 2×2×2, which Cerqueira et al. also call too coarse. Prefer the entries from Cerqueira et al., who used denser grids. A calculation of TiNbRu2 was started and stopped before it gave a result, because it would have taken about 12 hours to repeat an already published value with a method that failed its control.

Method: Quantum ESPRESSO 7.5, PBE, norm-conserving PseudoDojo potentials, 76 Ry, Heusler cell relaxed to a = 6.014 Å (LiGa2Rh, 6.000 Å measured) and 6.023 Å (LiGa2Ru), k-grid 8×8×8 with 16×16×16 for the coupling, q-grid 4×4×4, no spin-orbit coupling. Values are for 0.020 Ry broadening; `results/simulation.json` has the range over 0.010 to 0.035 Ry. Inputs, dynamical matrices and spectral functions are in `simulation/`.

## Limits

- Apart from the list of candidates, this does not propose superconductors. It improves the data used to look for them.
- The defects were found by rules and record matching. Papers were not read one by one, and other errors surely remain.
- 170 record links are ambiguous between near-identical entries (`link = by_order_ambiguous`).
- UCI's paper says oxygen such as `O7-X` was replaced by an approximation. Those rows are not flagged here.

## Reproduce

Put these files in `raw/` and check them with `sha256sum -c raw.sha256`: `train.csv` and `unique_m.csv` from UCI, and the "oxide and metallic" table of SuperCon Ver.240322 saved as `supercon_v240322.txt`, and `Supercon_data.csv` from the Stanev repository saved as `stanev_2018.csv`. From the SuperCon2 repository take `supercon2_v22.12.03.csv` and the cleaned table, saved as `supercon2_cleanup.csv`. From the 3DSC repository take `3DSC_MP.csv` and `3DSC_ICSD_only_IDs.csv`, saved as `3dsc_mp.csv` and `3dsc_icsd.csv`.

The candidates need seven more files in `raw/computed/`, listed in `raw.sha256`: the train and test parquet files of the Hugging Face datasets `knc6/supercon_tc_alex` (saved as `alex-*.pq`) and `knc6/supercon_tc_jarvis_dft` (saved as `jarvis_dft-*.pq`), and `mp_20` from the CDVAE repository (saved as `mp20_*.csv`).

```sh
pip install -r requirements.txt
python src/link.py && python src/audit.py && python src/repair.py
python src/impact.py      # about 6 minutes on 4 cores
python src/supercon2.py && python src/supercon_corrections.py
python src/stanev.py && python src/stanev_impact.py    # about 2 minutes
python src/tdsc.py
python src/candidates.py    # about 2 minutes
python src/simulation.py    # Tc from the files in simulation/
python src/retractions.py    # needs retraction_watch.csv in raw/
python src/check_literature.py    # downloads 319 papers, needs pdftotext
python src/time_split.py    # about 2 minutes
python src/new_superconductors.py
python -m pytest tests    # needs only the published files
```

The copies used here came from public GitHub mirrors of the two datasets, because the original hosts could not be reached. The UCI file was identical in three mirrors.

## Licence and credit

Data: CC BY 4.0. It derives from Hamidieh, K. (2018), *Superconductivty Data*, UCI Machine Learning Repository, and from *MDR SuperCon Datasheet Ver.240322*, National Institute for Materials Science, both CC BY 4.0. The SuperCon2 audit derives from Foppiano, L. et al. (2023), [doi:10.1080/27660400.2022.2153633](https://doi.org/10.1080/27660400.2022.2153633). The 3DSC audit derives from Sommer, T. et al. (2023), [doi:10.1038/s41597-023-02721-y](https://doi.org/10.1038/s41597-023-02721-y), CC BY 4.0. The calculated Tc values derive from Cerqueira, T. F. T., Sanna, A. and Marques, M. A. L. (2023), [arXiv:2307.10728](https://arxiv.org/abs/2307.10728), CC BY 4.0, and from Choudhary, K. and Garrity, K. (2022), [arXiv:2205.00060](https://arxiv.org/abs/2205.00060), JARVIS-DFT. Stability and band gaps come from the Materials Project, CC BY 4.0. The simulation uses [PseudoDojo](https://www.pseudo-dojo.org) inputs, CC BY 4.0, turned into potentials with ONCVPSP, and [Quantum ESPRESSO](https://www.quantum-espresso.org). Retraction data: [Retraction Watch via Crossref](https://gitlab.com/crossref/retraction-watch-data). Code: MIT.

The analysis was written and run by Claude (Anthropic) at the request of the repository owner. No domain expert has reviewed it. Corrections are welcome as issues.

## 日本語

超伝導になる温度(Tc)の予測によく使われる UCI のデータセットで、21,263件中1,921件の酸素量が誤っていました。元のデータベースでは `YBa2Cu3Oz` のように「酸素量は不明」と書かれていたものが、文字が落ちて「酸素1個」と読まれています。Tc が 77 K 以上の材料では約4件に1件が該当します。

このリポジトリでは、該当行の一覧、修正した化学式と特徴量、元の記録への対応表を公開しています。補った酸素量は推定値で、測定値ではありません。

別の表(Stanev ほか 2018年)も点検しました。「Tc = 0」とされた3,966件のうち1,122件は、超伝導にならないことを示す記録が見つかりませんでした。Nb3Al のように超伝導体として知られる材料も含まれます。

論文から自動抽出された SuperCon2(整理済みの18,943件)では、3,574件に問題の印を付けました。最も多いのは、`Bi2212` のような略称やラベルを元素として読んだもので、1,617件あります。

結晶構造付きのデータ 3DSC にも、同じ問題が引き継がれています。Tc = 0 の組成のうち、根拠となる記録がないものは、公開版の3DSC_MPで1,776件中296件、3DSC_ICSDで2,438件中655件です。

SuperCon にほとんど入っていない2019年以降のニッケル酸化物は、論文64本から97件の測定を集め、`data/nickelates.csv` に出典付きでまとめました。

`data/candidates.csv` は、公開済みの計算で Tc が 5 K 以上とされ、SuperCon と SuperCon2 に記録がない100物質の一覧です。超伝導が確認された物質ではなく、高温超伝導の候補でもありません。測定済みの物質で確かめると、計算で 5 K 以上とされた169物質のうち、実際に 5 K 以上だったのは71物質でした。15物質は、ほぼ同じ組成がすでに測定されていたため、区分 C に分けています。

候補のうち LiGa2Ru は、電子と格子振動の結びつきを自分たちでも計算しました。ただし、答え合わせに使った LiGa2Rh(実測 2.4 K)の計算値は 4.6〜5.7 K で、実測の約2倍になりました。同じずれがあると仮定して補正すると、LiGa2Ru の Tc は約 2 K です。公開済みの計算値 7.2 K より、かなり低い見込みです。 計算値は、格子振動をどれだけ細かく調べるかでも大きく変わりました(LiGa2Rh で 1.8 K と 5.7 K)。粗い計算に基づく19物質(`source = Choudhary2022`)は、特に慎重に扱ってください。

撤回された論文の値が、公開データに残っていることも確かめました。該当する行は SuperCon に15件、UCI に12件、Stanev 2018 に7件、3DSC に5件あり、`data/retracted_rows.csv` にまとめています。C-S-H の 287.7 K や、C60 の 52 K などです。

水素を多く含む高圧の超伝導体は、論文49本から63件の測定を集め、`data/hydrides.csv` にまとめました。Tc と圧力のほかに、電気抵抗がゼロになったか、磁場や同位体、磁気の測定でも確かめられたかを分けて記録しています。撤回された論文の値は入れていません。

2017年以降に報告された超伝導体も、論文206本から232件集め、`data/new_superconductors.csv` にまとめました。よく使われる UCI のデータは2016年までなので、それで学習した予測モデルを新しい問題で試すのに使えます。Tc と圧力は、230件で論文の本文と一致しました。SuperCon に2017年以降の記録がある27件と比べると、25件が 10% 以内で一致しています。27件は、昔の測定では超伝導が見つからなかった組成です。題名と要旨から選んだもので、すべてを網羅してはいません。

「過去のデータで後の発見を当てられるか」も試しました。ある年までのデータで学習し、その後の5年間の材料を予測すると、1990年以降の誤差は、ふつうの無作為な分け方の約1.6〜3.4倍になりました。銅酸化物、MgB2、鉄系の登場は、どれも事前には予測できていません。一方、すでに知られた系統の中での順位づけは得意でした。年ごとの分け方は `data/time_split.csv` にあります。
