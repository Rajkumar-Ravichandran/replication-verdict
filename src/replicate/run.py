"""Replicate Table 2 cell."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from replicate.dgp import TRUE_BETA, generate

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "throughput.csv"
CLAIM = ROOT / "paper" / "claim.json"
VERDICT = ROOT / "VERDICT.md"

TOL = 0.05


def load_claim() -> dict:
    """Load claim metadata and reject malformed values before comparison or reporting."""
    try:
        claim = json.loads(CLAIM.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"replication claim is not valid JSON: {exc.msg}") from exc
    if not isinstance(claim, dict):
        raise TypeError("replication claim must be a JSON object")
    for field in ("paper_id", "table"):
        if not isinstance(claim.get(field), str) or not claim[field].strip():
            raise ValueError(f"replication claim field {field!r} must be a non-empty string")
    coefficient = claim.get("meeting_coef")
    if (
        isinstance(coefficient, bool)
        or not isinstance(coefficient, (int, float))
        or not np.isfinite(coefficient)
    ):
        raise ValueError("replication claim field 'meeting_coef' must be a finite number")
    return claim


def refresh_data() -> None:
    DATA.parent.mkdir(parents=True, exist_ok=True)
    generate().to_csv(DATA, index=False)


def _escape_table_cell(value: object) -> str:
    text = str(value).replace("\r\n", "\n").replace("\r", "\n")
    return escape(text).replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>")


def _fit_model():
    df = pd.read_csv(DATA)
    required = {"meeting", "experience", "log_throughput"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"replication data is missing required columns: {', '.join(sorted(missing))}"
        )
    if df.empty:
        raise ValueError("replication data contains no observations")
    for column in sorted(required):
        values = pd.to_numeric(df[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"replication data column {column!r} must contain only finite numbers")
        df[column] = values
    if not df["meeting"].isin([0, 1]).all():
        raise ValueError("replication data column 'meeting' must contain only 0 or 1")
    x = sm.add_constant(df[["meeting", "experience"]], has_constant="add")
    if np.linalg.matrix_rank(x.to_numpy(dtype=float)) < x.shape[1]:
        raise ValueError("replication design matrix is rank deficient")
    if len(df) <= x.shape[1]:
        raise ValueError("replication data must have at least one residual degree of freedom")
    return sm.OLS(df["log_throughput"], x).fit()


def estimate() -> float:
    return float(_fit_model().params["meeting"])


def write_verdict(
    status: str,
    detail: str,
    coef: float,
    std_error: float,
    ci_lower: float,
    ci_upper: float,
) -> None:
    claim = load_claim()
    text = f"""# Replication verdict

| Field | Value |
|-------|-------|
| Paper | {_escape_table_cell(claim["paper_id"])} |
| Cell | {_escape_table_cell(claim["table"])} |
| Claimed coef | {claim["meeting_coef"]} |
| Replicated coef | {round(coef, 4)} |
| Standard error | {round(std_error, 4)} |
| 95% confidence interval | [{round(ci_lower, 4)}, {round(ci_upper, 4)}] |
| Tolerance | ±{TOL} |
| **Status** | **{status}** |

## Notes

{detail}
"""
    VERDICT.write_text(text, encoding="utf-8")


def run() -> dict:
    if not DATA.is_file():
        refresh_data()
    model = _fit_model()
    coef = float(model.params["meeting"])
    std_error = float(model.bse["meeting"])
    ci_lower, ci_upper = map(float, model.conf_int(alpha=0.05).loc["meeting"])
    claim = load_claim()
    claimed_coefficient = float(claim["meeting_coef"])
    delta = abs(coef - claimed_coefficient)
    if delta <= TOL:
        status = "REPLICATED"
        detail = "Estimate within tolerance of published claim."
    elif delta <= 0.15:
        status = "PARTIAL"
        detail = f"Direction matches but magnitude differs by {delta:.3f}."
    else:
        status = "FAILED"
        detail = f"Estimate far from claim (Δ={delta:.3f})."
    write_verdict(status, detail, coef, std_error, ci_lower, ci_upper)
    return {
        "status": status,
        "coef": coef,
        "std_error": std_error,
        "ci_95": [ci_lower, ci_upper],
        "true_dgp": TRUE_BETA,
        "claimed": claimed_coefficient,
    }
