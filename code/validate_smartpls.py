"""Check pls.py against the authors' SmartPLS 4 report for a moderated model on the same file.

That model has socio-cultural barriers (SCB) as a moderator of the paths from training
quality (TQ) to skill acquisition (SA) and to market linkages (ML). SmartPLS 4 estimated the
interaction with its two-stage approach (execution log: "Running second stage"):

  stage 1  the main-effects model (with SCB -> SA and SCB -> ML) is estimated by PLS, which
           fixes the outer weights and the standardized construct scores;
  stage 2  SA and ML are each regressed by least squares on the stage-1 scores of TQ and SCB
           and on their product. The product is the plain product of the two standardized
           scores; it is not standardized again. Its coefficient is the reported interaction.

This was established by comparison: the stage-1 outer weights equal the report's weights to
machine precision, and the stage-2 regression gives the report's interaction coefficients.

If the script reproduces the report's path coefficients, loadings, weights, R-squared values,
reliability figures, HTMT ratios, VIFs and construct scores, the engine used for Paper 1 is
the same calculation as SmartPLS 4.

Writes results/validation_smartpls.csv.
"""

from pathlib import Path
import warnings

import numpy as np
import openpyxl
import pandas as pd

import data
import pls

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parents[1] / "results"
NAME = {"MLS": "ML", "SA": "SA", "SCB": "SCB", "SL": "SL", "SN": "SN", "TQ": "TQ", "SCB x TQ": "SCBxTQ"}


def report_rows():
    ws = openpyxl.load_workbook(data.SMARTPLS_REPORT, read_only=True, data_only=True)["complete"]
    return [r[1:] for r in ws.iter_rows(values_only=True)]


def block_after(rows, title, start=0, header=None):
    """Rows of the first table after `title` (optionally after a header row whose first cell is blank)."""
    i = next(k for k in range(start, len(rows)) if rows[k][0] == title)
    if header is not None:
        i = next(k for k in range(i, len(rows)) if rows[k][0] in (None, "") and rows[k][1] == header)
    out = []
    for r in rows[i + 1:]:
        if r[0] in (None, "") and out:
            break
        if r[0] not in (None, ""):
            out.append(r)
    return out, i


def main():
    X, _ = data.load()
    blocks = {k: data.BLOCKS[k] for k in ["TQ", "SCB", "SA", "ML", "SN", "SL"]}
    stage1 = pls.Model(blocks, [("TQ", "SA"), ("TQ", "ML"), ("SCB", "SA"), ("SCB", "ML"),
                                ("SA", "SL"), ("ML", "SL"), ("SN", "SL")])
    A1 = stage1.matrix(X)
    e1 = pls.fit(stage1, A1)
    Y = e1["Y"]
    P = stage1.pos
    product = Y[:, P["TQ"]] * Y[:, P["SCB"]]
    stage2 = {}
    for dv in ["SA", "ML"]:
        R = np.column_stack([np.ones(len(Y)), Y[:, P["TQ"]], Y[:, P["SCB"]], product])
        b = np.linalg.lstsq(R, Y[:, P[dv]], rcond=None)[0]
        fitted = R @ b
        r2 = 1 - np.sum((Y[:, P[dv]] - fitted) ** 2) / np.sum((Y[:, P[dv]] - Y[:, P[dv]].mean()) ** 2)
        vif = np.diag(np.linalg.inv(np.corrcoef(R[:, 1:], rowvar=False)))
        stage2[dv] = dict(TQ=b[1], SCB=b[2], SCBxTQ=b[3], R2=r2, VIF=dict(zip(["TQ", "SCB", "SCBxTQ"], vif)))

    def coef(a, b):
        if b in stage2:
            return stage2[b][a]
        return pls.path(stage1, e1, a, b)

    rows = report_rows()
    checks = []

    # Path coefficients
    tab, at = block_after(rows, "Path coefficients", header="Path coefficients")
    for r in tab:
        a, b = [NAME[t.strip()] for t in r[0].split("->")]
        checks.append(("path", r[0], r[1], coef(a, b)))

    # Outer loadings and weights
    for title, key in [("Outer loadings", "L"), ("Outer weights", "W")]:
        tab, _ = block_after(rows, title, start=at, header=title)
        for r in tab:
            ind, con = [t.strip() for t in r[0].replace("->", "<-").split("<-")]
            if con == "SCB x TQ":
                continue
            j = stage1.pos[NAME[con]]
            k = stage1.blocks[NAME[con]].index(ind)
            checks.append((title.lower(), r[0], r[1], e1[key][j][k]))

    # R-square
    tab, _ = block_after(rows, "R-square", header="R-square")
    for r in tab:
        c = NAME[r[0]]
        checks.append(("R-square", r[0], r[1], stage2[c]["R2"] if c in stage2 else e1["R2"][stage1.pos[c]]))

    # Reliability
    rel = pls.reliability(stage1, A1, e1)
    tab, _ = block_after(rows, "Construct reliability and validity", header="Cronbach's alpha")
    for r in tab:
        c = NAME[r[0]]
        for label, val, key in zip(["alpha", "rho_A", "rho_C", "AVE"], r[1:5], ["alpha", "rho_A", "rho_C", "AVE"]):
            checks.append(("reliability", f"{r[0]} {label}", val, rel[c][key]))

    # HTMT (depends only on the indicator data)
    H = pls.htmt_matrix(stage1, A1)
    tab, _ = block_after(rows, "Heterotrait-monotrait ratio (HTMT) - List", header="Heterotrait-monotrait ratio (HTMT)")
    for r in tab:
        a, b = [NAME[t.strip()] for t in r[0].split("<->")]
        val = H.get((a, b), H.get((b, a)))
        if val is not None:
            checks.append(("HTMT", r[0], r[1], val))

    # Outer VIF
    V = pls.outer_vif(stage1, A1)
    tab, _ = block_after(rows, "Outer model - List", header="VIF")
    for r in tab:
        if r[0] in V:
            checks.append(("outer VIF", r[0], r[1], V[r[0]]))

    # Inner VIF
    IV = pls.inner_vif(stage1, e1)
    tab, _ = block_after(rows, "Inner model - List", header="VIF")
    for r in tab:
        a, b = [NAME[t.strip()] for t in r[0].split("->")]
        checks.append(("inner VIF", r[0], r[1], stage2[b]["VIF"][a] if b in stage2 else IV[(a, b)]))

    # Construct scores, all 396 x 7
    i = next(k for k, r in enumerate(rows) if r[0] == "Latent variables")
    h = next(k for k in range(i, len(rows)) if rows[k][0] in (None, "") and rows[k][1] == "MLS")
    names = [c for c in rows[h][1:] if c is not None]
    sc = np.array([r[1:1 + len(names)] for r in rows[h + 1:h + 1 + 396]], dtype=float)
    ours = np.column_stack([product if NAME[c] == "SCBxTQ" else Y[:, P[NAME[c]]] for c in names])
    checks.append(("scores", "max |difference| over 396 x 7 scores", 0.0, float(np.max(np.abs(sc - ours)))))

    df = pd.DataFrame(checks, columns=["quantity", "item", "smartpls", "script"])
    df["abs_diff"] = (df["smartpls"] - df["script"]).abs()
    df.loc[df["quantity"] == "scores", "abs_diff"] = df.loc[df["quantity"] == "scores", "script"]
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "validation_smartpls.csv", index=False)
    summary = df.groupby("quantity")["abs_diff"].agg(["count", "max"])
    print(summary.to_string())
    print("largest difference overall: %.2e" % df["abs_diff"].max())
    print("iterations: stage 1 %d" % e1["iterations"])
    return df


if __name__ == "__main__":
    main()
