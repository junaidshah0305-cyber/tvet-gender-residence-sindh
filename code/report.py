"""Turn results/pregroup.json and results/groups.json into the tables used in the paper.

Writes results/tables.md. Every number printed in the manuscript comes from this file.
"""

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
NAMES = {"TQ": "Training quality", "SA": "Skill acquisition", "ML": "Market linkages",
         "SN": "Support networks", "SL": "Sustainable livelihood", "SCB": "Socio-cultural barriers"}
PATH_LABEL = {"TQ->SA": "TQ → SA", "TQ->ML": "TQ → ML", "SA->SL": "SA → SL", "ML->SL": "ML → SL",
              "SN->SL": "SN → SL", "market route": "TQ → ML → SL (product)",
              "skills route": "TQ → SA → SL (product)", "SCB->SA": "SCB → SA", "SCB->ML": "SCB → ML",
              "SCB->SL": "SCB → SL"}


def f(x, d=3):
    s = f"{x:.{d}f}"
    return s.replace("-", "−")


def p(x):
    if x < 0.001:
        return "< 0.001"
    return f"{x:.3f}"


def ci(lo, hi, d=3):
    return f"[{f(lo, d)}, {f(hi, d)}]"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def main():
    pre = json.loads((RESULTS / "pregroup.json").read_text())
    grp = json.loads((RESULTS / "groups.json").read_text())
    md = [f"# Tables for Paper 1\n\nPooled stage run at {pre['run_at']}; group stage run at {grp['run_at']}. "
          f"{pre['B']:,} resamples or permutations throughout; base seed {pre['seed']}.\n"]

    s = pre["sample"]
    gr = s["gender_by_residence"]
    rows = []
    for res in ["rural", "urban", "semi-urban", "written-in"]:
        w, m = gr[res].get("women", 0), gr[res].get("men", 0)
        rows.append([res, str(w), str(m), str(w + m)])
    rows.append(["total", str(s["gender"]["women"]), str(s["gender"]["men"]), "396"])
    md += ["## Sample: gender by residence (box ticked)\n", table(["Residence", "Women", "Men", "Total"], rows),
           f"\nχ²(1) for gender × rural/urban = {s['chi2_gender_rural_urban']['chi2']:.2f}, p = {p(s['chi2_gender_rural_urban']['p'])}\n"]
    md += ["Age: " + json.dumps(s["age"]) + "; written-in ages " + str(s["written_in_ages"]),
           "\nEmployment: " + json.dumps(s["employment"]),
           "\nEmployment by gender: " + json.dumps(s["employment_by_gender"]),
           "\nEmployment by residence: " + json.dumps(s["employment_by_residence"]),
           "\nEducation: " + json.dumps(s["education"]),
           "\nUniform answering: " + json.dumps({k: s[k] for k in ["uniform", "uniform_by_value", "uniform_by_gender", "uniform_by_residence"]}),
           "\nUnder 18: " + json.dumps({k: s[k] for k in ["under18_by_gender", "under18_by_residence"]}) + "\n"]

    # Measurement, pooled
    for variant in ["primary", "core", "barriers"]:
        m = pre["pooled"][variant]["measurement"]
        rows = []
        for c, r in m["reliability"].items():
            if r["alpha"] is None:
                continue
            loads = [v for k, v in m["loadings"].items() if k in variant_items(c, variant)]
            rows.append([NAMES[c], f"{len(loads)}", f"{f(min(loads))}–{f(max(loads))}", f(r["alpha"]), f(r["rho_A"]),
                         f(r["rho_C"]), f(r["AVE"])])
        md += [f"## Measurement, pooled ({variant})\n",
               table(["Construct", "Items", "Loadings", "α", "ρA", "ρC", "AVE"], rows), ""]
    hb = pre["pooled"]["primary"]["htmt_bootstrap"]
    rows = [[k, f(v["estimate"]), f(v["upper95"]), f(v["upper975"])] for k, v in sorted(hb.items(), key=lambda kv: -kv[1]["estimate"])]
    md += ["## HTMT, pooled primary, with bootstrap upper bounds\n", table(["Pair", "HTMT", "95th pct", "97.5th pct"], rows), ""]
    md += ["HTMT without uniform answering: " + json.dumps({k: round(v, 3) for k, v in pre["pooled"]["primary_without_uniform_htmt"].items()}),
           "\nHTMT with six-item livelihood: " + json.dumps({k: round(v, 3) for k, v in pre["pooled"]["core_htmt"].items()}) + "\n"]
    md += ["Outer VIF (pooled): " + json.dumps({k: round(v, 3) for k, v in pre["pooled"]["primary"]["measurement"]["outer_vif"].items()}) + "\n"]
    md += ["Loadings (pooled primary): " + json.dumps({k: round(v, 3) for k, v in pre["pooled"]["primary"]["measurement"]["loadings"].items()}) + "\n"]
    md += ["Loadings (pooled core): " + json.dumps({k: round(v, 3) for k, v in pre["pooled"]["core"]["measurement"]["loadings"].items()}) + "\n"]

    # Pooled structural model
    for variant in ["primary", "core", "barriers"]:
        P = pre["pooled"][variant]
        rows = []
        for k, v in P["paths"].items():
            rows.append([PATH_LABEL.get(k, k), f(v["estimate"]), f(v["se"]), f(v["t"], 2), ci(v["lo"], v["hi"]),
                         f(P["f2"][k]) if k in P["f2"] else "", f(P["inner_vif"][k]) if k in P["inner_vif"] else ""])
        md += [f"## Pooled structural model ({variant}), N = {P['n']}\n",
               table(["Path", "β", "SE", "t", "95% CI", "f²", "Inner VIF"], rows),
               "\nR²: " + "; ".join(f"{NAMES[c]} {f(v['estimate'])} {ci(v['lo'], v['hi'])}" for c, v in P["R2"].items()) + "\n"]

    md += ["## Precision (pre-group)\n", "```", json.dumps(pre["precision"], indent=1), "```",
           "Equivalence: " + json.dumps(pre["equivalence"]) + "\n"]

    # Group results
    for vname, entry in grp["variants"].items():
        md.append(f"# Variant: {vname}\n")
        for cname, res in entry["contrasts"].items():
            focal, ref = ("Women", "Men") if cname == "gender" else ("Rural", "Urban")
            md.append(f"## {vname} | {cname}: {focal} n = {res['n_focal']}, {ref} n = {res['n_reference']}\n")
            rows = []
            for c, v in res["micom"].items():
                rows.append([NAMES[c], f(v["c"], 4), f(v["c_q05"], 4), p(v["c_p"]), "yes" if v["compositional"] else "NO",
                             f(v["mean_diff"]), ci(v["mean_lo"], v["mean_hi"]), p(v["mean_p_two"]),
                             f(v["logvar_diff"]), ci(v["logvar_lo"], v["logvar_hi"]), p(v["logvar_p_two"])])
            md += ["MICOM\n", table(["Construct", "c", "5% quantile", "p", "Step 2", "Mean diff", "95% perm. interval",
                                     "p", "log var ratio", "95% perm. interval", "p"], rows), ""]
            rows = []
            for c, v in res["levels"].items():
                mic = res["micom"][c]
                rows.append([NAMES[c], f(v["focal_mean_1to5"], 2) + f" ({f(v['focal_sd_1to5'], 2)})",
                             f(v["reference_mean_1to5"], 2) + f" ({f(v['reference_sd_1to5'], 2)})",
                             f(v["diff_1to5"], 2), f(v["diff_sd_units"]), p(mic["mean_p_lower"]), p(mic["mean_p_two"])])
            md += ["Levels (1–5 scale, mean (SD)); difference focal − reference\n",
                   table(["Construct", focal, ref, "Diff (1–5)", "Diff (SD units)", "p one-sided (lower)", "p two-sided"], rows), ""]
            rows = []
            for k, v in res["paths"].items():
                rows.append([PATH_LABEL.get(k, k), f(v["focal"]) + " " + ci(v["focal_lo"], v["focal_hi"]),
                             f(v["reference"]) + " " + ci(v["reference_lo"], v["reference_hi"]),
                             f(v["diff"]), ci(v["diff_lo95"], v["diff_hi95"]), ci(v["diff_lo90"], v["diff_hi90"]),
                             p(v["p_lower"]), p(v["p_two"])])
            md += ["Paths\n", table(["Path", f"{focal} β [95% CI]", f"{ref} β [95% CI]", "Diff", "95% CI", "90% CI",
                                     "p one-sided (lower)", "p two-sided"], rows), ""]
            md += ["R² focal: " + json.dumps({k: round(v, 3) for k, v in res["R2_focal"].items()}) +
                   "; R² reference: " + json.dumps({k: round(v, 3) for k, v in res["R2_reference"].items()}),
                   "\nInner VIF focal: " + json.dumps({k: round(v, 3) for k, v in res["inner_vif_focal"].items()}) +
                   "; reference: " + json.dumps({k: round(v, 3) for k, v in res["inner_vif_reference"].items()})]
            for side in ["focal", "reference"]:
                mm = res[f"measurement_{side}"]
                rel = "; ".join(f"{c}: α {f(r['alpha'])}, ρA {f(r['rho_A'])}, ρC {f(r['rho_C'])}, AVE {f(r['AVE'])}"
                                for c, r in mm["reliability"].items() if r["alpha"] is not None)
                lo = min(mm["loadings"].values())
                hmax = max(mm["htmt"].items(), key=lambda kv: kv[1])
                md.append(f"\nMeasurement {side}: {rel}. Lowest loading {f(lo)} "
                          f"({min(mm['loadings'], key=mm['loadings'].get)}). HTMT: " +
                          json.dumps({k: round(v, 3) for k, v in mm["htmt"].items()}) + f". Max outer VIF {f(max(mm['outer_vif'].values()))}.")
            md.append("")
        rows = []
        for h, d in entry["decisions"].items():
            extra = ""
            if "p_lower" in d:
                extra = f"p = {p(d['p_lower'])}" + (f", Holm {p(d['p_holm'])}" if "p_holm" in d else "")
            if "lo90" in d:
                extra = f"90% CI {ci(d['lo90'], d['hi90'])}, margin ±{d['margin']:.2f}, p two-sided {p(d['p_two'])}"
            if "diff_1to5" in d:
                extra += f", {f(d['diff_1to5'], 2)} on 1–5 scale"
            rows.append([h, d.get("path", "ML level"), f(d["diff"]), extra, d["decision"]])
        md += [f"## Decisions ({vname})\n", table(["Hypothesis", "Quantity", "Difference", "Test", "Decision"], rows), ""]
        if "pooled_regressions" in entry:
            for cname, r in entry["pooled_regressions"].items():
                rows = [[k, f(v["estimate"]), ci(v["lo"], v["hi"])] for k, v in r.items()]
                md += [f"## Barriers, pooled regressions ({cname})\n", table(["Quantity", "Estimate", "95% CI"], rows), ""]
            md.append("SCB compositional invariance: " + json.dumps(entry["barriers_compositional"]) + "\n")
    (RESULTS / "tables.md").write_text("\n".join(md))
    print("wrote", RESULTS / "tables.md")


def variant_items(construct, variant):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import data
    if construct == "SL" and variant == "core":
        return data.SL_CORE
    return data.BLOCKS[construct]


if __name__ == "__main__":
    main()
