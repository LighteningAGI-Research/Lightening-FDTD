r"""Export: Touchstone `.sNp` and CSV.

`.sNp` is written only for a **complete matrix** (all N runs done): Touchstone has no
representation for "only one column computed", and zero-padding would make circuit
simulators silently use wrong numbers. A single run produces CSV only.
"""

from __future__ import annotations

import csv
import os

import numpy as np

from ..i18n import t

C_THZ_PER_UM = 299.792458  # f[1/um] x 0.299792458 = f[THz]


def _order(ids):
    import re

    def key(x):
        m = re.fullmatch(r"p(\d+)", x)
        return (0, int(m.group(1))) if m else (1, x)

    return sorted(ids, key=key)


def csv_rows(d) -> list[dict]:
    S = {k: np.array(v[0]) + 1j * np.array(v[1]) for k, v in d["S"].items()}
    rows = []
    for i, f in enumerate(d["freqs"]):
        row = {"f_1_per_um": f, "lambda_nm": 1000.0 / f}
        for k, v in S.items():
            row[f"|{k}|"] = abs(v[i])
            row[f"arg_{k}"] = float(np.angle(v[i]))
            row[f"re_{k}"] = v[i].real
            row[f"im_{k}"] = v[i].imag
        rows.append(row)
    return rows


def write_csv(d, path):
    rows = csv_rows(d)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def write_touchstone(summary: dict, path, z0: float = 50.0):
    """summary comes from `results.matrix()`: {freqs, injected, rows, S[out][in]}."""
    ids = _order(summary["rows"])
    n = len(ids)
    f = np.asarray(summary["freqs"])
    missing = [i for i in _order(summary["injected"]) if i not in ids]
    S = summary["S"]

    def val(o, i, q):
        v = S.get(o, {}).get(i)
        if v is None:
            raise ValueError(t("note.export_missing_s", out=o, inn=i))
        return complex(v[0][q], v[1][q])

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        # Comments stay ASCII: most Touchstone readers parse Latin-1/ASCII, so non-ASCII
        # comments would turn into mojibake.
        fh.write(f"! lightening-fdtd touchstone export ({summary.get('schema', '')})\n")
        fh.write("! port order: " + ",".join(ids) + "\n")
        fh.write(f"# THZ S RI R {z0:g}\n")
        for q, fq in enumerate(f):
            cells = [f"{fq * C_THZ_PER_UM:.12g}"]
            for o in ids:
                for i in ids:
                    v = val(o, i, q)
                    cells.append(f"{v.real:.9g}")
                    cells.append(f"{v.imag:.9g}")
            fh.write(" ".join(cells) + "\n")
    return path


def write_summary_csv(summary: dict, path):
    ids = _order(summary["rows"])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["f_1_per_um", "lambda_nm"] + [f"|S[{o},{i}]|" for o in ids for i in ids])
        for q, fq in enumerate(summary["freqs"]):
            cells = [fq, 1000.0 / fq]
            for o in ids:
                for i in ids:
                    v = summary["S"][o][i]
                    cells.append(abs(complex(v[0][q], v[1][q])))
            w.writerow(cells)
    return path
