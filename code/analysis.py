"""All analyses for Paper 1, in the order fixed by the analysis plan.

Run in stages:

    python3 analysis.py pregroup   # pooled model, precision, equivalence margin (no group split)
    python3 analysis.py groups     # invariance, group tests, robustness analyses (planned item sets)
    python3 analysis.py refined    # the same analyses with the item sets kept after the wording
                                   # review (a declared change to the plan; see REFINED_DROP)
    python3 analysis.py group-htmt # HTMT bootstrap upper bounds inside each group, refined model
    python3 analysis.py without-sn # refined model without support networks (robustness analysis)

The first stage writes analysis-plan/PRE-GROUP-ADDENDUM.md with a time stamp. The second
stage refuses to run until that file exists, and it reads the equivalence margin from it.
Each resampling step has its own seed, recorded in the output.

Terms used below
  focal group      women (gender contrast) or rural graduates (residence contrast)
  reference group  men or urban graduates
  difference       focal minus reference, so a negative value means "lower for the focal group"
"""

import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import data
import pls

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
PLAN = HERE.parent / "analysis-plan"
ADDENDUM = PLAN / "PRE-GROUP-ADDENDUM.md"
B = 5000
SEED = 20261203
Z95, Z80 = stats.norm.ppf(0.95), stats.norm.ppf(0.80)

CONSTRUCTS = ["TQ", "SA", "ML", "SN", "SL"]
PATHS = [("TQ", "SA"), ("TQ", "ML"), ("SA", "SL"), ("ML", "SL"), ("SN", "SL")]
LABEL = {"TQ": "training quality", "SA": "skill acquisition", "ML": "market linkages",
         "SN": "support networks", "SL": "sustainable livelihood", "SCB": "socio-cultural barriers"}


# Wording review (a declared change to the plan, made after the planned measurement results
# were seen). Two rules, applied to every item from its wording alone: (1) an item is kept only
# if its wording describes its own construct and no other construct in the model; (2) when two
# items in a block ask the same question, the second is dropped. The livelihood items dropped
# here are those left out of the six-item outcome that the plan already used as robustness
# analysis 3. Barrier items SCB1-SCB4 all pass both rules.
REFINED_DROP = {
    "TQ6": "asks whether the respondent would like further training, not about its quality",
    "TQ9": "asks the same question as TQ3 (length of the training)",
    "SA3": "rates the hands-on sessions, a feature of the training itself (training quality)",
    "MLS1": "describes finding or improving employment, an outcome (sustainable livelihood)",
    "MLS3": "describes gaining employable skills (skill acquisition)",
    "SN1": "rates the training provider's support during the programme (training quality)",
    "SL2": "repeats a skill item (skill acquisition)",
    "SL3": "repeats a network item (support networks)",
    "SL4": "asks about economic or environmental shocks, not the graduate's own position",
    "SL5": "asks about seasonal effects on work, not the graduate's own position",
    "SL6": "asks about local institutions, not the graduate's own position",
    "SL7": "asks about government policy, not the graduate's own position",
}


def rng_for(*labels):
    """Independent random stream for each named step, so steps can be re-run one at a time."""
    key = [SEED] + [sum(ord(ch) * (i + 1) for i, ch in enumerate(str(x))) for x in labels]
    return np.random.default_rng(np.random.SeedSequence(key))


def make_model(variant):
    blocks = {k: list(data.BLOCKS[k]) for k in CONSTRUCTS}
    paths = list(PATHS)
    if variant == "core":
        blocks["SL"] = list(data.SL_CORE)
    if variant in ("barriers", "refined barriers"):
        blocks["SCB"] = list(data.BLOCKS["SCB"])
        paths += [("SCB", "SA"), ("SCB", "ML"), ("SCB", "SL")]
    if variant.startswith("refined"):
        blocks = {k: [x for x in v if x not in REFINED_DROP] for k, v in blocks.items()}
    if variant == "refined without support networks":
        del blocks["SN"]
        paths = [pq for pq in paths if "SN" not in pq]
    return pls.Model(blocks, paths)


def stat_keys(model):
    keys = [f"{a}->{b}" for a, b in model.paths]
    return keys + ["market route", "skills route"]


def stat_vector(model, est):
    v = [pls.path(model, est, a, b) for a, b in model.paths]
    d = dict(zip([f"{a}->{b}" for a, b in model.paths], v))
    v += [d["TQ->ML"] * d["ML->SL"], d["TQ->SA"] * d["SA->SL"]]
    return np.array(v)


def pct(draws, q):
    return np.percentile(draws, q, axis=0)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


# ---------------------------------------------------------------------------
# Pooled estimation
# ---------------------------------------------------------------------------

def pooled(model, A, label):
    est = pls.fit(model, A)
    keys = stat_keys(model)
    rng = rng_for("pooled bootstrap", label)
    n = len(A)
    draws = np.empty((B, len(keys)))
    r2 = np.empty((B, model.J))
    for b in range(B):
        e = pls.fit(model, A[rng.integers(0, n, n)])
        draws[b] = stat_vector(model, e)
        r2[b] = e["R2"]
    obs = stat_vector(model, est)
    lo, hi = pct(draws, 2.5), pct(draws, 97.5)
    out = {
        "n": n,
        "paths": {k: dict(estimate=obs[i], se=draws[:, i].std(ddof=1), lo=lo[i], hi=hi[i],
                          t=obs[i] / draws[:, i].std(ddof=1)) for i, k in enumerate(keys)},
        "R2": {model.names[j]: dict(estimate=est["R2"][j], lo=np.percentile(r2[:, j], 2.5),
                                    hi=np.percentile(r2[:, j], 97.5)) for j in model.endog},
        "f2": {f"{a}->{b}": v for (a, b), v in pls.f_squared(model, est).items()},
        "inner_vif": {f"{a}->{b}": v for (a, b), v in pls.inner_vif(model, est).items()},
        "measurement": measurement(model, A, est),
        "seed_label": f"pooled bootstrap | {label}",
    }
    return out, est


def measurement(model, A, est):
    rel = pls.reliability(model, A, est)
    loadings = {}
    weights = {}
    for j, name in enumerate(model.names):
        for code, l, w in zip(model.blocks[name], est["L"][j], est["W"][j]):
            loadings[code] = l
            weights[code] = w
    H = {f"{a}-{b}": v for (a, b), v in pls.htmt_matrix(model, A).items()}
    return {"reliability": rel, "loadings": loadings, "weights": weights, "htmt": H,
            "outer_vif": pls.outer_vif(model, A)}


def htmt_bootstrap(model, A, label):
    rng = rng_for("htmt bootstrap", label)
    n = len(A)
    names = list(pls.htmt_matrix(model, A))
    draws = np.empty((B, len(names)))
    for b in range(B):
        H = pls.htmt_matrix(model, A[rng.integers(0, n, n)])
        draws[b] = [H[k] for k in names]
    obs = pls.htmt_matrix(model, A)
    return {f"{a}-{b}": dict(estimate=obs[(a, b)], upper95=np.percentile(draws[:, i], 95),
                             upper975=np.percentile(draws[:, i], 97.5))
            for i, (a, b) in enumerate(names)}


# ---------------------------------------------------------------------------
# Two-group contrast: MICOM, permutation test, stratified bootstrap
# ---------------------------------------------------------------------------

def contrast(model, A, g, label):
    """g is a boolean array over the comparison rows: True = focal group."""
    keys = stat_keys(model)
    J = model.J
    n1 = int(g.sum())
    A1, A0 = A[g], A[~g]
    e1, e0 = pls.fit(model, A1), pls.fit(model, A0)
    v1, v0 = stat_vector(model, e1), stat_vector(model, e0)
    d_obs = v1 - v0

    Zp = pls.standardize(A)

    def composite_corr(w1, w0):
        c = np.empty(J)
        for j, s in enumerate(model.slices):
            y1, y0 = Zp[:, s] @ w1[j], Zp[:, s] @ w0[j]
            c[j] = np.corrcoef(y1, y0)[0, 1]
        return c

    c_obs = composite_corr(e1["W"], e0["W"])

    # Permutation test (Chin and Dibbern, 2010) and MICOM step 2 (Henseler et al., 2016),
    # computed on the same random reassignments of the group labels.
    rng = rng_for("permutation", label)
    d_perm = np.empty((B, len(keys)))
    c_perm = np.empty((B, J))
    for b in range(B):
        idx = rng.permutation(len(A))
        gb = np.zeros(len(A), bool)
        gb[idx[:n1]] = True
        f1, f0 = pls.fit(model, A[gb]), pls.fit(model, A[~gb])
        d_perm[b] = stat_vector(model, f1) - stat_vector(model, f0)
        c_perm[b] = composite_corr(f1["W"], f0["W"])

    p_lower = ((d_perm <= d_obs).sum(axis=0) + 1) / (B + 1)
    p_two = ((np.abs(d_perm) >= np.abs(d_obs)).sum(axis=0) + 1) / (B + 1)
    c_q05 = np.percentile(c_perm, 5, axis=0)
    c_p = ((c_perm <= c_obs).sum(axis=0) + 1) / (B + 1)

    # MICOM step 3: composite means and variances, using weights from the pooled
    # comparison sample, so both groups are scored by the same rule.
    ep = pls.fit(model, A)
    Y = ep["Y"]
    mean_obs = Y[g].mean(0) - Y[~g].mean(0)
    lv_obs = np.log(Y[g].var(0)) - np.log(Y[~g].var(0))
    rng3 = rng_for("micom step 3", label)
    mean_perm = np.empty((B, J))
    lv_perm = np.empty((B, J))
    for b in range(B):
        gb = np.zeros(len(A), bool)
        gb[rng3.permutation(len(A))[:n1]] = True
        mean_perm[b] = Y[gb].mean(0) - Y[~gb].mean(0)
        lv_perm[b] = np.log(Y[gb].var(0)) - np.log(Y[~gb].var(0))
    scale = pls.scale_scores(model, A, ep)

    # Stratified bootstrap: resample within each group, keeping the group sizes.
    rngb = rng_for("stratified bootstrap", label)
    bv1 = np.empty((B, len(keys)))
    bv0 = np.empty((B, len(keys)))
    for b in range(B):
        f1 = pls.fit(model, A1[rngb.integers(0, len(A1), len(A1))])
        f0 = pls.fit(model, A0[rngb.integers(0, len(A0), len(A0))])
        bv1[b], bv0[b] = stat_vector(model, f1), stat_vector(model, f0)
    bd = bv1 - bv0

    out = {
        "n_focal": n1, "n_reference": int((~g).sum()),
        "paths": {}, "micom": {}, "levels": {},
        "measurement_focal": measurement(model, A1, e1),
        "measurement_reference": measurement(model, A0, e0),
        "inner_vif_focal": {f"{a}->{b}": v for (a, b), v in pls.inner_vif(model, e1).items()},
        "inner_vif_reference": {f"{a}->{b}": v for (a, b), v in pls.inner_vif(model, e0).items()},
        "R2_focal": {model.names[j]: e1["R2"][j] for j in model.endog},
        "R2_reference": {model.names[j]: e0["R2"][j] for j in model.endog},
        "seed_labels": [f"permutation | {label}", f"micom step 3 | {label}", f"stratified bootstrap | {label}"],
    }
    for i, k in enumerate(keys):
        out["paths"][k] = dict(
            focal=v1[i], focal_lo=np.percentile(bv1[:, i], 2.5), focal_hi=np.percentile(bv1[:, i], 97.5),
            reference=v0[i], reference_lo=np.percentile(bv0[:, i], 2.5), reference_hi=np.percentile(bv0[:, i], 97.5),
            diff=d_obs[i], diff_lo95=np.percentile(bd[:, i], 2.5), diff_hi95=np.percentile(bd[:, i], 97.5),
            diff_lo90=np.percentile(bd[:, i], 5), diff_hi90=np.percentile(bd[:, i], 95),
            p_lower=p_lower[i], p_two=p_two[i])
    for j, name in enumerate(model.names):
        out["micom"][name] = dict(
            c=c_obs[j], c_q05=c_q05[j], c_p=c_p[j], compositional=bool(c_obs[j] >= c_q05[j]),
            mean_diff=mean_obs[j], mean_lo=np.percentile(mean_perm[:, j], 2.5),
            mean_hi=np.percentile(mean_perm[:, j], 97.5),
            mean_p_two=((np.abs(mean_perm[:, j]) >= abs(mean_obs[j])).sum() + 1) / (B + 1),
            mean_p_lower=((mean_perm[:, j] <= mean_obs[j]).sum() + 1) / (B + 1),
            logvar_diff=lv_obs[j], logvar_lo=np.percentile(lv_perm[:, j], 2.5),
            logvar_hi=np.percentile(lv_perm[:, j], 97.5),
            logvar_p_two=((np.abs(lv_perm[:, j]) >= abs(lv_obs[j])).sum() + 1) / (B + 1))
        out["levels"][name] = dict(
            focal_mean_1to5=scale[g, j].mean(), reference_mean_1to5=scale[~g, j].mean(),
            focal_sd_1to5=scale[g, j].std(ddof=1), reference_sd_1to5=scale[~g, j].std(ddof=1),
            diff_1to5=scale[g, j].mean() - scale[~g, j].mean(),
            diff_sd_units=mean_obs[j])
    return out


def pooled_barrier_regressions(A, g, label, variant="barriers"):
    """Robustness analysis 1, part 2: does perceived barriers account for a level or slope gap?

    Scores come from the barriers model estimated on the pooled comparison rows. G = 1 for the
    focal group. All construct scores are standardized; products are plain products.
    """
    model = make_model(variant)

    def compute(Asub, gsub):
        e = pls.fit(model, Asub)
        Y = e["Y"]
        tq, scb, ml = Y[:, model.pos["TQ"]], Y[:, model.pos["SCB"]], Y[:, model.pos["ML"]]
        G = gsub.astype(float)

        def ols(cols):
            Xm = np.column_stack([np.ones(len(ml))] + cols)
            return np.linalg.lstsq(Xm, ml, rcond=None)[0][1:]

        gap = ols([G])[0]
        gap_adj = ols([G, scb])[0]
        slope = ols([tq, G, G * tq])[2]
        b = ols([tq, G, G * tq, scb, scb * tq])
        return np.array([gap, gap_adj, slope, b[2], b[4]])

    obs = compute(A, g)
    rng = rng_for("pooled barrier regressions", label)
    i1, i0 = np.flatnonzero(g), np.flatnonzero(~g)
    draws = np.empty((B, 5))
    for b in range(B):
        idx = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
        draws[b] = compute(A[idx], g[idx])
    names = ["level gap", "level gap given barriers", "slope gap (TQ->ML)",
             "slope gap given barriers x TQ", "barriers x TQ"]
    return {k: dict(estimate=obs[i], lo=np.percentile(draws[:, i], 2.5), hi=np.percentile(draws[:, i], 97.5))
            for i, k in enumerate(names)}


# ---------------------------------------------------------------------------
# Stage 1: pooled model, precision and equivalence margin
# ---------------------------------------------------------------------------

def sample_description(X, info):
    gr = pd.crosstab(info["gender"], info["residence"])
    tick = info["residence"].isin(["rural", "urban"])
    chi = stats.chi2_contingency(pd.crosstab(info.loc[tick, "gender"], info.loc[tick, "residence"]), correction=False)
    desc = {
        "gender": info["gender"].value_counts().to_dict(),
        "residence": info["residence"].value_counts().to_dict(),
        "age": info["age"].value_counts().to_dict(),
        "written_in_ages": info.attrs["written_in_ages"],
        "employment": info["employment"].value_counts().to_dict(),
        "employment_by_gender": pd.crosstab(info["employment"], info["gender"]).to_dict(),
        "employment_by_residence": pd.crosstab(info["employment"], info["residence"]).to_dict(),
        "education": info["education"].value_counts().to_dict(),
        "gender_by_residence": gr.to_dict(),
        "chi2_gender_rural_urban": dict(chi2=chi[0], df=int(chi[2]), p=chi[1]),
        "uniform": int(info["uniform"].sum()),
        "uniform_by_value": pd.Series(X.to_numpy()[info["uniform"].to_numpy(), 0]).value_counts().sort_index().to_dict(),
        "uniform_by_gender": info.loc[info["uniform"], "gender"].value_counts().to_dict(),
        "uniform_by_residence": info.loc[info["uniform"], "residence"].value_counts().to_dict(),
        "under18_by_gender": info.loc[info["age"] == "under 18", "gender"].value_counts().to_dict(),
        "under18_by_residence": info.loc[info["age"] == "under 18", "residence"].value_counts().to_dict(),
    }
    return desc


def stage_pregroup():
    X, info = data.load()
    assert data.check_against_smartpls(X), "analysis file differs from the SmartPLS indicator data"
    out = {"run_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "B": B, "seed": SEED}
    out["sample"] = sample_description(X, info)

    res = {}
    for variant in ["primary", "core", "barriers"]:
        model = make_model(variant)
        res[variant], est = pooled(model, model.matrix(X), f"pooled {variant}")
        if variant == "primary":
            res[variant]["htmt_bootstrap"] = htmt_bootstrap(model, model.matrix(X), "pooled primary")
            res[variant]["cross_loadings"] = pd.DataFrame(
                pls.cross_loadings(model, model.matrix(X), est), index=model.indicators,
                columns=model.names).to_dict()
    # Measurement checks on the 349 respondents who did not answer uniformly (pooled only)
    keep = ~info["uniform"].to_numpy()
    m = make_model("primary")
    res["primary_without_uniform_htmt"] = {f"{a}-{b}": v for (a, b), v in pls.htmt_matrix(m, m.matrix(X)[keep]).items()}
    m_core = make_model("core")
    res["core_htmt"] = {f"{a}-{b}": v for (a, b), v in pls.htmt_matrix(m_core, m_core.matrix(X)).items()}
    out["pooled"] = res

    # Precision before any group estimate (rule in plan section 5)
    se = {k: v["se"] for k, v in res["primary"]["paths"].items()}
    N = len(X)
    groups = {"gender": (191, 205), "residence": (168, 165), "gender without uniform": (163, 186),
              "residence without uniform": (152, 140)}
    prec = {}
    for name, (n1, n0) in groups.items():
        # Approximation: a group of size n has a standard error of about SE_pooled * sqrt(N / n).
        row = {}
        for k in ["TQ->SA", "TQ->ML", "ML->SL", "SA->SL", "SN->SL"]:
            se_diff = se[k] * np.sqrt(N / n1 + N / n0)
            row[k] = dict(se_diff=se_diff, mdd=(Z95 + Z80) * se_diff)
        row["level gap (SD units)"] = (Z95 + Z80) * np.sqrt(1 / n1 + 1 / n0)
        prec[name] = row
    out["precision"] = prec

    # Equivalence margin for H4 (rule 3): keep 0.15 if the two one-sided tests have at least
    # 80 per cent power at a true difference of zero for both contrasts; otherwise use the
    # smallest margin from 0.15 to 0.18 (steps of 0.01) that reaches 80 per cent, capped at 0.18.
    def tost_power(delta, se_d):
        return max(0.0, 2 * stats.norm.cdf(delta / se_d - Z95) - 1)

    se_g = prec["gender"]["TQ->SA"]["se_diff"]
    se_r = prec["residence"]["TQ->SA"]["se_diff"]
    margin = 0.18
    for delta in [0.15, 0.16, 0.17, 0.18]:
        if min(tost_power(delta, se_g), tost_power(delta, se_r)) >= 0.80:
            margin = delta
            break
    out["equivalence"] = dict(margin=margin, power_gender=tost_power(margin, se_g),
                              power_residence=tost_power(margin, se_r), se_diff_gender=se_g, se_diff_residence=se_r)

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "pregroup.json").write_text(json.dumps(out, indent=1, default=float))

    p = res["primary"]["paths"]
    lines = [
        "# Pre-group addendum to the frozen analysis plan",
        "",
        f"Written by `code/analysis.py pregroup` at {out['run_at']}, before any model, composite mean or test split by gender or residence was computed.",
        "",
        "## Pooled reduced model (N = 396), 5,000 bootstrap draws",
        "",
        "| Path | Estimate | Bootstrap SE | 95% percentile interval |",
        "| --- | --- | --- | --- |",
    ]
    for k in ["TQ->SA", "TQ->ML", "SA->SL", "ML->SL", "SN->SL"]:
        lines.append(f"| {k} | {p[k]['estimate']:.3f} | {p[k]['se']:.3f} | [{p[k]['lo']:.3f}, {p[k]['hi']:.3f}] |")
    lines += ["", "## Smallest detectable differences (80% power, one-sided 5%)", "",
              "| Contrast | TQ->SA | TQ->ML | ML->SL | Level gap (SD units) |", "| --- | --- | --- | --- | --- |"]
    for name, row in prec.items():
        lines.append(f"| {name} | {row['TQ->SA']['mdd']:.3f} | {row['TQ->ML']['mdd']:.3f} | {row['ML->SL']['mdd']:.3f} | {row['level gap (SD units)']:.3f} |")
    eq = out["equivalence"]
    lines += ["", "Rows without uniform answering use the same approximation (pooled standard error scaled by "
              "the square root of N over the group size), so they are rough guides only.", "",
              "## Equivalence margin for H4", "",
              "Rule, written before this run: keep the working margin of ±0.15 if the equivalence test "
              "(90 per cent interval inside the margin) has at least 80 per cent power at a true difference "
              "of zero for both contrasts; otherwise take the smallest margin from 0.15 to 0.18, in steps of "
              "0.01, that reaches 80 per cent for both; never more than 0.18. Power is 2Φ(Δ/SE − 1.645) − 1, "
              "with SE the standard error of the group difference implied by the pooled bootstrap.", "",
              f"Margin fixed at ±{eq['margin']:.2f}. Power of the equivalence test at a true difference of zero: "
              f"gender {eq['power_gender']:.2f}, residence {eq['power_residence']:.2f} "
              f"(standard error of the difference about {eq['se_diff_gender']:.3f} and {eq['se_diff_residence']:.3f}).", ""]
    ADDENDUM.write_text("\n".join(lines))
    print("\n".join(lines))


# ---------------------------------------------------------------------------
# Stage 2: group contrasts and robustness analyses
# ---------------------------------------------------------------------------

def decide(primary, h1_paths, margin):
    """Apply decision rules 1-5 of the analysis plan to one variant's results."""
    dec = {}
    for contrast_name, res in primary.items():
        mic = res["micom"]
        inv = {k: v["compositional"] for k, v in mic.items()}
        P = res["paths"]
        tag = "2" if contrast_name == "gender" else "3"
        for letter, key, needs in [("a", "TQ->ML", ["TQ", "ML"]), ("b", "ML->SL", ["ML", "SL"])]:
            h = f"H{tag}{letter}"
            if not all(inv[c] for c in needs):
                word = "not tested (invariance)"
            elif not h1_paths[key]:
                word = "reported, not interpreted (H1 failed)"
            else:
                word = "supported" if (P[key]["diff"] < 0 and P[key]["p_lower"] < 0.05) else "not supported"
            dec[h] = dict(path=key, diff=P[key]["diff"], p_lower=P[key]["p_lower"], decision=word)
        h = "H4a" if contrast_name == "gender" else "H4b"
        q = P["TQ->SA"]
        if not (inv["TQ"] and inv["SA"]):
            word = "not tested (invariance)"
        elif -margin < q["diff_lo90"] and q["diff_hi90"] < margin:
            word = "supported"
        elif q["p_two"] < 0.05:
            word = "not supported"
        else:
            word = "inconclusive"
        dec[h] = dict(path="TQ->SA", diff=q["diff"], lo90=q["diff_lo90"], hi90=q["diff_hi90"],
                      p_two=q["p_two"], margin=margin, decision=word)
        h = "H5a" if contrast_name == "gender" else "H5b"
        m = mic["ML"]
        if not inv["ML"]:
            word = "not tested (invariance)"
        else:
            word = "supported" if (m["mean_diff"] < 0 and m["mean_p_lower"] < 0.05) else "not supported"
        dec[h] = dict(diff=m["mean_diff"], p_lower=m["mean_p_lower"], diff_1to5=res["levels"]["ML"]["diff_1to5"],
                      decision=word)
    paths_h = ["H2a", "H2b", "H3a", "H3b"]
    adj = holm([dec[h]["p_lower"] for h in paths_h])
    for h, a in zip(paths_h, adj):
        dec[h]["p_holm"] = a
    adj5 = holm([dec["H5a"]["p_lower"], dec["H5b"]["p_lower"]])
    dec["H5a"]["p_holm"], dec["H5b"]["p_holm"] = adj5
    return dec


def stage_groups():
    if not ADDENDUM.exists():
        sys.exit("Run the pregroup stage first: the equivalence margin must be fixed before any group run.")
    pre = json.loads((RESULTS / "pregroup.json").read_text())
    margin = pre["equivalence"]["margin"]
    X, info = data.load()
    women = (info["gender"] == "women").to_numpy()
    rural = (info["residence"] == "rural").to_numpy()
    ticked = info["residence"].isin(["rural", "urban"]).to_numpy()
    keep = ~info["uniform"].to_numpy()

    out = {"run_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "B": B, "seed": SEED,
           "margin": margin, "variants": {}}
    variants = {
        "primary": ("primary", np.ones(len(X), bool)),
        "without uniform answering": ("primary", keep),
        "six-item livelihood": ("core", np.ones(len(X), bool)),
        "barriers": ("barriers", np.ones(len(X), bool)),
    }
    for vname, (mname, rows) in variants.items():
        model = make_model(mname)
        A = model.matrix(X)
        res = {}
        res["gender"] = contrast(model, A[rows], women[rows], f"{vname} gender")
        sel = rows & ticked
        res["residence"] = contrast(model, A[sel], rural[sel], f"{vname} residence")
        # H1 (pooled signs) is decided on the primary model; the six-item variant has its own pooled fit.
        source = "core" if vname == "six-item livelihood" else "primary"
        h1 = {k: v["lo"] > 0 for k, v in pre["pooled"][source]["paths"].items()}
        entry = {"contrasts": res, "decisions": decide(res, h1, margin)}
        if vname == "barriers":
            entry["barriers_compositional"] = {c: res[c]["micom"]["SCB"]["compositional"] for c in res}
        if vname == "barriers":
            entry["pooled_regressions"] = {
                "gender": pooled_barrier_regressions(model.matrix(X), women, "barriers gender"),
                "residence": pooled_barrier_regressions(model.matrix(X)[ticked], rural[ticked], "barriers residence"),
            }
        out["variants"][vname] = entry
        print(f"done: {vname}", flush=True)
        for h, d in entry["decisions"].items():
            print(f"   {h}: {d['decision']}  diff={d['diff']:.3f}")

    (RESULTS / "groups.json").write_text(json.dumps(out, indent=1, default=float))


def tost_power(delta, se_d):
    return max(0.0, 2 * stats.norm.cdf(delta / se_d - Z95) - 1)


def stage_refined():
    """All pooled and group analyses with the item sets kept after the wording review.

    The equivalence margin is the one fixed before the first group run (PRE-GROUP-ADDENDUM.md);
    it is not re-derived. Results go to results/refined.json; the planned-item results in
    pregroup.json and groups.json are left as they are and serve as a robustness analysis.
    """
    pre = json.loads((RESULTS / "pregroup.json").read_text())
    margin = pre["equivalence"]["margin"]
    X, info = data.load()
    women = (info["gender"] == "women").to_numpy()
    rural = (info["residence"] == "rural").to_numpy()
    ticked = info["residence"].isin(["rural", "urban"]).to_numpy()
    keep = ~info["uniform"].to_numpy()

    out = {"run_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "B": B, "seed": SEED,
           "margin": margin, "dropped": REFINED_DROP, "pooled": {}, "variants": {}}
    for v in ["refined", "refined barriers"]:
        model = make_model(v)
        A = model.matrix(X)
        res, est = pooled(model, A, f"pooled {v}")
        res["blocks"] = model.blocks
        if v == "refined":
            res["htmt_bootstrap"] = htmt_bootstrap(model, A, "pooled refined")
            res["cross_loadings"] = pd.DataFrame(pls.cross_loadings(model, A, est), index=model.indicators,
                                                 columns=model.names).to_dict()
            res["htmt_without_uniform"] = {f"{a}-{b}": h for (a, b), h in pls.htmt_matrix(model, A[keep]).items()}
            ek = pls.fit(model, A[keep])
            res["reliability_without_uniform"] = pls.reliability(model, A[keep], ek)
        out["pooled"][v] = res
    print("done: pooled", flush=True)

    se = {k: v["se"] for k, v in out["pooled"]["refined"]["paths"].items()}
    N = len(X)
    sizes = {"gender": (191, 205), "residence": (168, 165), "gender without uniform": (163, 186),
             "residence without uniform": (152, 140)}
    prec = {}
    for name, (n1, n0) in sizes.items():
        row = {}
        for k in ["TQ->SA", "TQ->ML", "ML->SL", "SA->SL", "SN->SL"]:
            se_diff = se[k] * np.sqrt(N / n1 + N / n0)
            row[k] = dict(se_diff=se_diff, mdd=(Z95 + Z80) * se_diff)
        row["level gap (SD units)"] = (Z95 + Z80) * np.sqrt(1 / n1 + 1 / n0)
        prec[name] = row
    out["precision"] = prec
    se_g, se_r = prec["gender"]["TQ->SA"]["se_diff"], prec["residence"]["TQ->SA"]["se_diff"]
    out["equivalence"] = dict(margin=margin, power_gender=tost_power(margin, se_g),
                              power_residence=tost_power(margin, se_r), se_diff_gender=se_g, se_diff_residence=se_r)

    h1 = {k: v["lo"] > 0 for k, v in out["pooled"]["refined"]["paths"].items()}
    variants = {
        "primary": ("refined", np.ones(len(X), bool)),
        "without uniform answering": ("refined", keep),
        "barriers": ("refined barriers", np.ones(len(X), bool)),
    }
    for vname, (mname, rows) in variants.items():
        model = make_model(mname)
        A = model.matrix(X)
        res = {}
        res["gender"] = contrast(model, A[rows], women[rows], f"refined {vname} gender")
        sel = rows & ticked
        res["residence"] = contrast(model, A[sel], rural[sel], f"refined {vname} residence")
        entry = {"contrasts": res, "decisions": decide(res, h1, margin)}
        if vname == "barriers":
            entry["barriers_compositional"] = {c: res[c]["micom"]["SCB"]["compositional"] for c in res}
            entry["pooled_regressions"] = {
                "gender": pooled_barrier_regressions(A, women, "refined barriers gender", mname),
                "residence": pooled_barrier_regressions(A[ticked], rural[ticked], "refined barriers residence", mname),
            }
        out["variants"][vname] = entry
        print(f"done: {vname}", flush=True)
        for h, d in entry["decisions"].items():
            print(f"   {h}: {d['decision']}  diff={d['diff']:.3f}", flush=True)

    (RESULTS / "refined.json").write_text(json.dumps(out, indent=1, default=float))


def stage_group_htmt():
    """HTMT with bootstrap upper bounds inside each group, primary (refined) model.

    Uses the same bootstrap as the pooled HTMT check, drawn within the group's own rows.
    Results go to results/refined_group_htmt.json.
    """
    X, info = data.load()
    model = make_model("refined")
    A = model.matrix(X)
    groups = {
        "women": (info["gender"] == "women").to_numpy(),
        "men": (info["gender"] == "men").to_numpy(),
        "rural": (info["residence"] == "rural").to_numpy(),
        "urban": (info["residence"] == "urban").to_numpy(),
    }
    out = {"run_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "B": B, "seed": SEED,
           "groups": {}}
    for name, rows in groups.items():
        out["groups"][name] = {"n": int(rows.sum()),
                               "htmt": htmt_bootstrap(model, A[rows], f"refined group {name}")}
        print(f"done: {name}", flush=True)
    (RESULTS / "refined_group_htmt.json").write_text(json.dumps(out, indent=1, default=float))


def stage_without_sn():
    """Robustness analysis: the refined model without support networks.

    Support networks carry no hypothesis. Among rural graduates their HTMT ratios with skill
    acquisition and market linkages have bootstrap upper bounds above 1 (refined_group_htmt.json),
    so every contrast is repeated without them. Results go to results/refined_without_sn.json.
    """
    pre = json.loads((RESULTS / "pregroup.json").read_text())
    margin = pre["equivalence"]["margin"]
    X, info = data.load()
    women = (info["gender"] == "women").to_numpy()
    rural = (info["residence"] == "rural").to_numpy()
    ticked = info["residence"].isin(["rural", "urban"]).to_numpy()
    mname = "refined without support networks"
    model = make_model(mname)
    A = model.matrix(X)
    res_pooled, _ = pooled(model, A, f"pooled {mname}")
    h1 = {k: v["lo"] > 0 for k, v in res_pooled["paths"].items()}
    res = {"gender": contrast(model, A, women, f"{mname} gender"),
           "residence": contrast(model, A[ticked], rural[ticked], f"{mname} residence")}
    out = {"run_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "B": B, "seed": SEED,
           "margin": margin, "blocks": model.blocks, "pooled": res_pooled,
           "contrasts": res, "decisions": decide(res, h1, margin)}
    for h, d in out["decisions"].items():
        print(f"   {h}: {d['decision']}  diff={d['diff']:.3f}", flush=True)
    (RESULTS / "refined_without_sn.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "pregroup":
        stage_pregroup()
    elif stage == "groups":
        stage_groups()
    elif stage == "refined":
        stage_refined()
    elif stage == "group-htmt":
        stage_group_htmt()
    elif stage == "without-sn":
        stage_without_sn()
    else:
        sys.exit(__doc__)
