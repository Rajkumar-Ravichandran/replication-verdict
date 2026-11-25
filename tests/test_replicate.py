from pathlib import Path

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


def test_estimate_stable() -> None:
    refresh_data()
    c1 = estimate()
    c2 = estimate()
    assert abs(c1 - c2) < 1e-9
