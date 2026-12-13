from pathlib import Path

import pandas as pd
import pytest

from replicate.dgp import generate
from replicate.run import TOL, estimate, refresh_data, run


def test_replicates_within_tolerance(tmp_path: Path, monkeypatch) -> None:
    data = tmp_path / "t.csv"
    verdict = tmp_path / "V.md"
    claim = tmp_path / "claim.json"
    claim.write_text(
        '{"paper_id":"WP","table":"T2","meeting_coef":-0.42}',
        encoding="utf-8",
    )
    monkeypatch.setattr("replicate.run.DATA", data)
    monkeypatch.setattr("replicate.run.VERDICT", verdict)
    monkeypatch.setattr("replicate.run.CLAIM", claim)
    refresh_data()
    out = run()
    assert out["status"] == "REPLICATED"
    assert abs(out["coef"] - (-0.42)) <= TOL + 0.02
    assert out["std_error"] > 0
    assert out["ci_95"][0] < out["coef"] < out["ci_95"][1]
    assert out["ci_95"][0] < -0.42 < out["ci_95"][1]
    assert "95% confidence interval" in verdict.read_text(encoding="utf-8")


def test_estimate_stable(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("replicate.run.DATA", tmp_path / "throughput.csv")
    refresh_data()
    c1 = estimate()
    c2 = estimate()
    assert abs(c1 - c2) < 1e-9


@pytest.mark.parametrize("n", [0, -1, 1.5, True])
def test_generator_rejects_invalid_sample_size(n) -> None:
    with pytest.raises(ValueError, match="n must be a positive integer"):
        generate(n=n)


def test_estimate_rejects_rank_deficient_design(tmp_path, monkeypatch) -> None:
    data = tmp_path / "collinear.csv"
    pd.DataFrame(
        {
            "meeting": [0, 1, 0, 1],
            "experience": [5, 5, 5, 5],
            "log_throughput": [2.0, 1.6, 2.1, 1.7],
        }
    ).to_csv(data, index=False)
    monkeypatch.setattr("replicate.run.DATA", data)

    with pytest.raises(ValueError, match="design matrix is rank deficient"):
        estimate()


def test_estimate_rejects_saturated_model_without_residual_degrees_of_freedom(
    tmp_path, monkeypatch
) -> None:
    data = tmp_path / "saturated.csv"
    pd.DataFrame(
        {
            "meeting": [0, 1, 0],
            "experience": [1, 2, 3],
            "log_throughput": [2.0, 1.6, 2.1],
        }
    ).to_csv(data, index=False)
    monkeypatch.setattr("replicate.run.DATA", data)

    with pytest.raises(ValueError, match="at least one residual degree of freedom"):
        estimate()


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        (pd.DataFrame(columns=["unrelated"]), "missing required columns"),
        (
            pd.DataFrame(columns=["meeting", "experience", "log_throughput"]),
            "contains no observations",
        ),
    ],
)
def test_estimate_rejects_invalid_replication_data(tmp_path, monkeypatch, frame, message):
    data = tmp_path / "invalid.csv"
    frame.to_csv(data, index=False)
    monkeypatch.setattr("replicate.run.DATA", data)

    with pytest.raises(ValueError, match=message):
        estimate()


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("meeting", "unknown", "finite numbers"),
        ("experience", float("inf"), "finite numbers"),
        ("log_throughput", float("nan"), "finite numbers"),
        ("meeting", 2, "only 0 or 1"),
    ],
)
def test_estimate_rejects_invalid_values(tmp_path, monkeypatch, column, value, message):
    data = tmp_path / "invalid-values.csv"
    frame = pd.DataFrame(
        {"meeting": [0, 1], "experience": [3.0, 5.0], "log_throughput": [2.0, 1.8]}
    )
    frame[column] = frame[column].astype(object)
    frame.loc[0, column] = value
    frame.to_csv(data, index=False)
    monkeypatch.setattr("replicate.run.DATA", data)

    with pytest.raises(ValueError, match=message):
        estimate()


@pytest.mark.parametrize(
    "claim_text",
    [
        "[]",
        '{"paper_id":"WP","table":"T2","meeting_coef":"-0.42"}',
        '{"paper_id":"WP","table":"T2","meeting_coef":NaN}',
    ],
)
def test_run_rejects_invalid_claim_before_writing_verdict(tmp_path, monkeypatch, claim_text):
    data = tmp_path / "data.csv"
    claim = tmp_path / "claim.json"
    verdict = tmp_path / "VERDICT.md"
    generate().to_csv(data, index=False)
    claim.write_text(claim_text, encoding="utf-8")
    monkeypatch.setattr("replicate.run.DATA", data)
    monkeypatch.setattr("replicate.run.CLAIM", claim)
    monkeypatch.setattr("replicate.run.VERDICT", verdict)

    with pytest.raises((TypeError, ValueError), match="replication claim"):
        run()
    assert not verdict.exists()


def test_run_escapes_claim_metadata_in_markdown_table(tmp_path, monkeypatch):
    data = tmp_path / "data.csv"
    claim = tmp_path / "claim.json"
    verdict = tmp_path / "VERDICT.md"
    generate().to_csv(data, index=False)
    claim.write_text(
        '{"paper_id":"<img src=x>|spoof\\nrow","table":"Table 2<b>|3","meeting_coef":-0.42}',
        encoding="utf-8",
    )
    monkeypatch.setattr("replicate.run.DATA", data)
    monkeypatch.setattr("replicate.run.CLAIM", claim)
    monkeypatch.setattr("replicate.run.VERDICT", verdict)

    run()

    text = verdict.read_text(encoding="utf-8")
    assert "| Paper | &lt;img src=x&gt;\\|spoof<br>row |" in text
    assert "| Cell | Table 2&lt;b&gt;\\|3 |" in text


@pytest.mark.parametrize("seed", [-1, 1.5, True])
def test_generator_rejects_invalid_seed(seed) -> None:
    with pytest.raises(ValueError, match="seed must be a non-negative integer"):
        generate(seed=seed)
