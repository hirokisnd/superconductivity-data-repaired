# Repaired formulas for the UCI superconductivity dataset

The [UCI superconductivity dataset](https://doi.org/10.24432/C53P47) (21,263 materials with their critical temperature, Tc) is a common training set for models that predict Tc. **In 1,921 of its rows the oxygen content is wrong.** The source database wrote it as an unknown, such as `YBa2Cu3Oz`. The letter was lost and the row became `YBa2Cu3O`, which is read as one oxygen atom instead of about seven.

The rows affected are mostly the copper oxides, the family with the highest Tc at normal pressure:

| Rows | Total | Oxygen unknown, read as 1 |
|---|---|---|
| All | 21,263 | 1,921 (9%) |
| Copper oxides | 10,532 | 1,901 (18%) |
| Tc of 77 K or more | 3,952 | 967 (24%) |

This repository flags those rows and 104 others, offers repaired formulas and features, and links UCI rows to their original records.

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
| `data/flags.jsonl` | Only the 2,025 defective rows |
| `data/train_repaired.csv.gz` | The 81 features, recomputed for 21,034 rows |
| `data/provenance.csv` | UCI row to SuperCon record number, reference, year and original formula |
| `data/element_properties.csv` | The element values behind the UCI features |
| `datapackage.json` | Machine-readable description of every column |

## Defects

| `rule` | Rows | Meaning |
|---|---|---|
| `oxygen_unknown_read_as_1` | 1,921 | Oxygen was a letter or absent in the source |
| `charge_impossible` | 71 | Oxygen is stated, but too low for the metals present. Many of these are already wrong or incomplete in the source |
| `typo` | 17 | Lost decimal point or element, such as `Pr185Ce0.15Cu1O4` |
| `dopant_amount_unknown_read_as_1` | 16 | Such as `HgBa2CuFO4`, where the source gives no fluorine amount |

## Evidence

- **Original records.** 21,194 of 21,263 UCI rows were matched to the [NIMS SuperCon datasheet](https://doi.org/10.48505/nims.4487). Of the 1,921 oxygen rows, 1,908 were matched, and 1,900 of those have only a letter (`z`, `x` or `y`) for oxygen. The other 8 have no amount.
- **Chemistry.** All 1,901 affected copper oxides would need copper below +1, which does not occur in oxides. The test assumes the lowest usual charge for every other metal, so it favours the row.
- **Features.** The code reproduces all 81 original features on all 21,263 rows to within 1e-7, so differences in the repaired table come from the formulas alone.

## How oxygen was filled in

1,780 rows received an estimate, taken from rows with the same or the most similar other elements. **An estimate is not a measurement.** `repair_basis` says which kind each row has. Tc was not used.

On 1,500 copper oxides with known oxygen, hidden for the test, 90% of estimates were within 4.3%. Rows with no close match were dropped, 229 in total across all defects.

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

## Limits

- This does not propose a new superconductor. It improves the data used to look for one.
- The defects were found by rules and record matching. Papers were not read one by one, and other errors surely remain.
- 170 record links are ambiguous between near-identical entries (`link = by_order_ambiguous`).
- UCI's paper says oxygen such as `O7-X` was replaced by an approximation. Those rows are not flagged here.

## Reproduce

Put three files in `raw/` and check them with `sha256sum -c raw.sha256`: `train.csv` and `unique_m.csv` from UCI, and the "oxide and metallic" table of SuperCon Ver.240322 saved as `supercon_v240322.txt`.

```sh
pip install -r requirements.txt
python src/link.py && python src/audit.py && python src/repair.py
python src/impact.py      # about 6 minutes on 4 cores
python -m pytest tests    # needs only the published files
```

The copies used here came from public GitHub mirrors of the two datasets, because the original hosts could not be reached. The UCI file was identical in three mirrors.

## Licence and credit

Data: CC BY 4.0. It derives from Hamidieh, K. (2018), *Superconductivty Data*, UCI Machine Learning Repository, and from *MDR SuperCon Datasheet Ver.240322*, National Institute for Materials Science, both CC BY 4.0. Code: MIT.

The analysis was written and run by Claude (Anthropic) at the request of the repository owner. No domain expert has reviewed it. Corrections are welcome as issues.

## 日本語

超伝導になる温度(Tc)の予測によく使われる UCI のデータセットで、21,263件中1,921件の酸素量が誤っていました。元のデータベースでは `YBa2Cu3Oz` のように「酸素量は不明」と書かれていたものが、文字が落ちて「酸素1個」と読まれています。Tc が 77 K 以上の材料では約4件に1件が該当します。

このリポジトリでは、該当行の一覧、修正した化学式と特徴量、元の記録への対応表を公開しています。補った酸素量は推定値で、測定値ではありません。
