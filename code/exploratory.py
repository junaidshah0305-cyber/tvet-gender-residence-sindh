"""Exploratory checks written after the planned results were seen. They are labelled as
exploratory in the paper and are not used to decide any hypothesis.

Why they were added: women scored about half a standard deviation higher than men on every
construct, including socio-cultural barriers, whose items are worded so that agreement means
more difficulty. Two descriptive checks help a reader judge what that level gap means.

1. Item-level differences in mean agreement, women minus men and rural minus urban, for all
   35 items, with the six items where agreement describes a difficulty listed separately
   (SCB1-SCB4 and the shock items SL4 and SL5).
2. Reported employment status, a behavioural report collected on the same form, by gender and
   by residence, and the mean market-linkage score by employment status within each gender.
3. Correlations of the barrier composite with the other composites (primary item sets).

The market-linkage score is the unweighted mean of the market-linkage items kept in the
primary model (MLS2 and MLS4); the planned four-item mean is also recorded.

Writes results/exploratory.json.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import data
import pls
from analysis import REFINED_DROP, make_model

RESULTS = Path(__file__).resolve().parents[1] / "results"
NEGATIVE = ["SCB1", "SCB2", "SCB3", "SCB4", "SL4", "SL5"]


def welch(a, b):
    t = stats.ttest_ind(a, b, equal_var=False)
    return float(a.mean() - b.mean()), float(t.pvalue)


def main():
    X, info = data.load()
    women = info["gender"].eq("women").to_numpy()
    rural = info["residence"].eq("rural").to_numpy()
    urban = info["residence"].eq("urban").to_numpy()
    out = {"items": {}}
    for code in data.ITEMS:
        x = X[code].to_numpy(float)
        dg, pg = welch(x[women], x[~women])
        dr, pr = welch(x[rural], x[urban])
        out["items"][code] = dict(gender_diff=dg, gender_p=pg, residence_diff=dr, residence_p=pr,
                                  negative=code in NEGATIVE)
    pos = [c for c in data.ITEMS if c not in NEGATIVE]
    g = pd.DataFrame(out["items"]).T
    out["summary"] = {
        "gender: positive items, range of differences": [float(g.loc[pos, "gender_diff"].min()), float(g.loc[pos, "gender_diff"].max())],
        "gender: negative items, range of differences": [float(g.loc[NEGATIVE, "gender_diff"].min()), float(g.loc[NEGATIVE, "gender_diff"].max())],
        "gender: number of 35 items with women higher": int((g["gender_diff"] > 0).sum()),
        "residence: range of differences, all items": [float(g["residence_diff"].min()), float(g["residence_diff"].max())],
        "residence: items with p < 0.05": int((g["residence_p"].astype(float) < 0.05).sum()),
    }
    # Share of answers that are 4 or 5 across all 35 items, per respondent
    agree = (X.to_numpy() >= 4).mean(axis=1)
    d, p = welch(agree[women], agree[~women])
    out["agreement_share"] = dict(women=float(agree[women].mean()), men=float(agree[~women].mean()), diff=d, p=p)

    emp = info["employment"]
    tab = pd.crosstab(emp, info["gender"])
    chi = stats.chi2_contingency(tab.loc[["Full-time", "Part-time", "Contract or temporary", "Unemployed"]])
    out["employment_by_gender"] = {k: {kk: int(vv) for kk, vv in v.items()} for k, v in tab.to_dict().items()}
    out["employment_by_gender_chi2"] = dict(chi2=float(chi[0]), df=int(chi[2]), p=float(chi[1]))
    ft = emp.eq("Full-time").to_numpy()
    out["full_time_share"] = dict(women=float(ft[women].mean()), men=float(ft[~women].mean()),
                                  rural=float(ft[rural].mean()), urban=float(ft[urban].mean()))
    tabr = pd.crosstab(emp[rural | urban], info["residence"][rural | urban])
    chir = stats.chi2_contingency(tabr.loc[["Full-time", "Part-time", "Contract or temporary", "Unemployed"]])
    out["employment_by_residence_chi2"] = dict(chi2=float(chir[0]), df=int(chir[2]), p=float(chir[1]))

    # Unweighted mean of the market-linkage items (1-5) by employment status within gender
    ml_items = [c for c in data.BLOCKS["ML"] if c not in REFINED_DROP]
    out["ml_items"] = ml_items
    out["ml_by_employment"] = ml_by_employment(X[ml_items].mean(axis=1).to_numpy(), emp, women)
    out["ml_by_employment_planned_items"] = ml_by_employment(X[data.BLOCKS["ML"]].mean(axis=1).to_numpy(), emp, women)

    # Correlation of the barrier composite with the other composites, primary item sets
    m = make_model("refined barriers")
    est = pls.fit(m, m.matrix(X))
    C = est["C"]
    out["barrier_correlations"] = {n: float(C[m.pos["SCB"], m.pos[n]]) for n in m.names if n != "SCB"}

    (RESULTS / "exploratory.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "items"}, indent=1))
    print("negative items:", {c: round(out["items"][c]["gender_diff"], 2) for c in NEGATIVE})


def ml_by_employment(ml, emp, women):
    rows = {}
    for gname, mask in [("women", women), ("men", ~women)]:
        for status in ["Full-time", "Part-time", "Contract or temporary", "Unemployed"]:
            sel = mask & emp.eq(status).to_numpy()
            rows[f"{gname} | {status}"] = dict(n=int(sel.sum()), ml_mean=float(ml[sel].mean()))
        employed = mask & emp.isin(["Full-time", "Part-time", "Contract or temporary"]).to_numpy()
        unemployed = mask & emp.eq("Unemployed").to_numpy()
        d, p = welch(ml[employed], ml[unemployed])
        rows[f"{gname} | employed minus unemployed"] = dict(diff=d, p=p)
    return rows


if __name__ == "__main__":
    main()
