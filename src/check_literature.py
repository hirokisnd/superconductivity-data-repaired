"""Check the numbers in nickelates.csv, hydrides.csv and new_superconductors.csv against the text of its arXiv preprint.

A row passes when its Tc values and pressure all occur within WINDOW characters of
each other in the text or the abstract. Downloads the PDFs from the public arXiv
bucket; needs pdftotext. Writes results/<table>_check.json.
"""
import json
import re
import subprocess
import urllib.request

import pandas as pd

from common import ROOT

WINDOW = 300
PDF = "https://storage.googleapis.com/arxiv-dataset/arxiv/arxiv/pdf/{}/{}v{}.pdf"
BOLD = {0x1D7CE + i: str(i % 10) for i in range(50)}  # mathematical digits


def text(arxiv, version):
    f = ROOT / "raw" / "arxiv" / f"{arxiv}v{version}.pdf"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(PDF.format(arxiv[:4], arxiv, version), f)
    t = subprocess.run(["pdftotext", "-layout", f, "-"], capture_output=True, text=True).stdout
    return re.sub(r"\s+", " ", t).translate(BOLD)


def number(x):
    x = re.sub(r"\.0$", "", x)
    return re.compile(r"(?<![\d.])" + re.escape(x) + r"(?:\.0)?(?!\.?\d)")


def spread(t, values):
    """Smallest distance that covers all values, measured from the first one."""
    first, *rest = [number(v) for v in values]
    best = None
    for a in first.finditer(t):
        d = [min((abs(b.start() - a.start()) for b in p.finditer(t)), default=None) for p in rest]
        if None not in d:
            best = min(max(d, default=0), 10**9 if best is None else best)
    return best


def check(name, tc):
    d = pd.read_csv(ROOT / "data" / f"{name}.csv", dtype=str, keep_default_na=False)
    cache, far, checked = {}, [], 0
    for r in d.itertuples():
        values = [getattr(r, c) for c in tc if getattr(r, c)]
        values += [r.pressure_gpa] if r.pressure_gpa not in ("", "0") else []
        if not any(getattr(r, c) for c in tc):
            continue
        checked += 1
        t = cache.setdefault(r.arxiv, None) or text(r.arxiv, r.arxiv_version)
        cache[r.arxiv] = t
        s = spread(t, values)
        if s is None or s > WINDOW:
            far.append({"id": r.id, "values": values, "spread": s})
    out = {"rows": len(d), "papers": d.arxiv.nunique(), "rows_with_numbers": checked,
           "within_window": checked - len(far), "window_characters": WINDOW, "read_again": far}
    (ROOT / "results" / f"{name}_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    check("nickelates", ["tc_onset_k", "tc_zero_k", "tc_other_k"])
    check("hydrides", ["tc_k"])
    check("new_superconductors", ["tc_k"])
