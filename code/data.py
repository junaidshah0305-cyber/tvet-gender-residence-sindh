"""Build the analysis file for Paper 1 from the Google Forms export.

The analysis file is the first 396 rows of the form export. Those rows are the
indicator data in the authors' SmartPLS 4 report for a moderated model estimated on
the same file, in the same order and with every answer unchanged (checked by `check_against_smartpls`).
Two later responses, sent on 21 January 2025 and 10 July 2025, are outside the
collection period and are not used.

Nothing here writes respondent-level data to disk. The free-text institute column
and the free-text residence answers are read only to assign categories.
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT / "Data sets"
CSV = DATA_DIR / "Enhancing Youth Technical Training Programs for Sustainable Livelihoods.csv"
SMARTPLS_REPORT = DATA_DIR / "TVET R&V.xlsx"

N_ANALYSIS = 396

# Form questions 9-43 in order. Codes follow question order within each construct.
ITEMS = (
    [f"TQ{i}" for i in range(1, 10)]      # questions 9-17, training quality
    + [f"SCB{i}" for i in range(1, 5)]    # questions 18-21, socio-cultural barriers
    + [f"MLS{i}" for i in range(1, 5)]    # questions 22-25, market linkages
    + [f"SA{i}" for i in range(1, 4)]     # questions 26-28, skill acquisition
    + [f"SN{i}" for i in range(1, 4)]     # questions 29-31, support networks
    + [f"SL{i}" for i in range(1, 13)]    # questions 32-43, sustainable livelihood
)

BLOCKS = {
    "TQ": [f"TQ{i}" for i in range(1, 10)],
    "SCB": [f"SCB{i}" for i in range(1, 5)],
    "ML": [f"MLS{i}" for i in range(1, 5)],
    "SA": [f"SA{i}" for i in range(1, 4)],
    "SN": [f"SN{i}" for i in range(1, 4)],
    "SL": [f"SL{i}" for i in range(1, 13)],
}
# Six items that describe the graduate's own economic position (robustness analysis 3).
SL_CORE = ["SL1", "SL8", "SL9", "SL10", "SL11", "SL12"]


def _first_option(text):
    """Return the English part of a form answer, before any Urdu or Sindhi text."""
    return re.split(r"\s{2,}|[؀-ۿ]", str(text).strip())[0].strip()


def english_item_text():
    """English wording of questions 9-43, taken from the form export's column headers."""
    header = pd.read_csv(CSV, nrows=0).columns[9:44]
    out = {}
    for code, h in zip(ITEMS, header):
        # Question 18 prints a Sindhi letter where the hyphen of "socio-cultural" belongs.
        h = re.sub(r"(?<=[A-Za-z])ڏ(?=[A-Za-z])", "-", h)
        english = re.split(r"[؀-ۿ]", h)[0]
        english = re.sub(r"^\s*\d+\)\s*", "", english).strip()
        out[code] = re.sub(r"\s+", " ", english)
    return out


def load():
    """Return (X, info).

    X    : DataFrame, 396 x 35 Likert answers, 1 = strongly disagree ... 5 = strongly agree.
    info : DataFrame with gender, residence (as ticked), age band, employment status,
           education, and a flag for respondents who gave the same answer to all 35 items.
    """
    raw = pd.read_csv(CSV)
    if raw.shape[1] != 45:
        raise ValueError("unexpected number of columns in the form export")
    rows = raw.iloc[:N_ANALYSIS]

    X = rows.iloc[:, 9:44].astype(int).copy()
    X.columns = ITEMS
    if X.isna().any().any() or not X.isin([1, 2, 3, 4, 5]).all().all():
        raise ValueError("Likert answers outside 1-5 or missing")

    gender = rows.iloc[:, 1].map(_first_option).map({"1) Female": "women", "2) Male": "men"})
    residence_raw = rows.iloc[:, 3].map(_first_option)
    residence = residence_raw.map({"1) Rural": "rural", "2) Urban": "urban", "3) Semi Urban": "semi-urban"})
    residence = residence.fillna("written-in")
    age_raw = rows.iloc[:, 2].map(_first_option)
    age = age_raw.map({
        "1) Under 18": "under 18",
        "2) 18-23 years old": "18-23",
        "3) 24-29 years old": "24-29",
        "4) 30-35 years old": "30-35",
    }).fillna("written-in age")
    employment = rows.iloc[:, 6].map(_first_option)
    employment = employment.where(
        employment.isin(["Unemployed", "Full-time", "Contract or temporary", "Part-time"]), "other (written in)")
    education = rows.iloc[:, 4].map(_first_option)

    values = X.to_numpy()
    uniform = values.max(axis=1) == values.min(axis=1)

    info = pd.DataFrame({
        "gender": gender.to_numpy(),
        "residence": residence.to_numpy(),
        "age": age.to_numpy(),
        "employment": employment.to_numpy(),
        "education": education.to_numpy(),
        "uniform": uniform,
    })
    if info["gender"].isna().any():
        raise ValueError("gender not recognised for some rows")
    written_in_ages = sorted(int(a) for a in age_raw[age.eq("written-in age")])
    info.attrs["written_in_ages"] = written_in_ages
    return X.reset_index(drop=True), info


def smartpls_indicator_data():
    """Read the 'Indicator data (original)' table from the SmartPLS 4 report."""
    import openpyxl
    ws = openpyxl.load_workbook(SMARTPLS_REPORT, read_only=True, data_only=True)["complete"]
    rows = list(ws.iter_rows(values_only=True))
    start = next(i for i, r in enumerate(rows) if r[1] == "Indicator data (original)")
    head = next(i for i in range(start, start + 6) if rows[i][1] == "Case index")
    names = [h for h in rows[head][1:] if h is not None]
    data = []
    for r in rows[head + 1:]:
        if r[1] is None or not str(r[1]).isdigit():
            break
        data.append(r[1:1 + len(names)])
    return pd.DataFrame(data, columns=names).drop(columns="Case index").astype(float)


def check_against_smartpls(X):
    """Confirm that the analysis file equals the SmartPLS indicator data, row by row."""
    pls = smartpls_indicator_data()
    same = pls.shape == (N_ANALYSIS, 35) and np.array_equal(X[pls.columns].to_numpy(float), pls.to_numpy())
    return bool(same)


if __name__ == "__main__":
    X, info = load()
    print("analysis file:", X.shape, "| equals SmartPLS indicator data:", check_against_smartpls(X))
    print(info["gender"].value_counts().to_dict(), info["residence"].value_counts().to_dict())
    print("uniform answering:", int(info["uniform"].sum()))
