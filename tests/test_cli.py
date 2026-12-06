"""CLI 테스트 — CSV 한 장으로 진단·추정·비교가 끝까지 도는지.

노트북을 열지 않고 재현 가능한 결과를 얻는 경로이므로, 종료 코드와 표 골격을
함께 검증한다.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from uspatial.cli import main


@pytest.fixture()
def csv_path(tmp_path, sim_slm):
    side = 10
    coords = [(col * 100.0, row * 100.0) for row in range(side) for col in range(side)]
    frame = pd.DataFrame(
        {
            "y": sim_slm["y"],
            "x1": sim_slm["X"][:, 0],
            "x2": sim_slm["X"][:, 1],
            "lon": [c[0] for c in coords],
            "lat": [c[1] for c in coords],
        }
    )
    path = tmp_path / "tracts.csv"
    frame.to_csv(path, index=False)
    return str(path), frame


class TestExamples:
    def test_lists_datasets(self, capsys):
        assert main(["examples"]) == 0
        out = capsys.readouterr().out
        assert "columbus" in out
        assert "baltim" in out


class TestEstimate:
    def test_text_output(self, csv_path, capsys):
        path, _ = csv_path
        code = main(
            ["estimate", "--data", path, "--y", "y", "--x", "x1,x2", "--coords", "lon,lat",
             "--knn", "6", "--method", "SLM"]
        )
        out = capsys.readouterr().out
        assert code == 0
        assert "Spatial Lag Model" in out
        assert "rho" in out
        assert "Weights: n=100" in out

    def test_markdown_output(self, csv_path, capsys):
        path, _ = csv_path
        assert (
            main(
                ["estimate", "--data", path, "--y", "y", "--x", "x1,x2", "--coords", "lon,lat",
                 "--method", "SEM", "--format", "markdown"]
            )
            == 0
        )
        out = capsys.readouterr().out
        assert "| Variable |" in out
        assert "SEM" in out

    def test_latex_output(self, csv_path, capsys):
        path, _ = csv_path
        assert (
            main(
                ["estimate", "--data", path, "--y", "y", "--x", "x1,x2", "--coords", "lon,lat",
                 "--method", "OLS", "--format", "latex"]
            )
            == 0
        )
        out = capsys.readouterr().out
        assert r"\begin{table}" in out

    def test_impacts_are_printed(self, csv_path, capsys):
        path, _ = csv_path
        assert (
            main(
                ["estimate", "--data", path, "--y", "y", "--x", "x1,x2", "--coords", "lon,lat",
                 "--method", "SLM", "--impacts", "20"]
            )
            == 0
        )
        out = capsys.readouterr().out
        assert "Direct / indirect / total effects" in out
        assert "direct_se" in out

    def test_output_csv_written(self, csv_path, tmp_path):
        path, frame = csv_path
        target = tmp_path / "fitted.csv"
        assert (
            main(
                ["estimate", "--data", path, "--y", "y", "--x", "x1,x2", "--coords", "lon,lat",
                 "--method", "OLS", "--output", str(target)]
            )
            == 0
        )
        written = pd.read_csv(target)
        assert {"fitted", "resid"} <= set(written.columns)
        assert len(written) == len(frame)


class TestDiagnose:
    def test_prints_lm_rule_and_recommendation(self, csv_path, capsys):
        path, _ = csv_path
        code = main(
            ["diagnose", "--data", path, "--y", "y", "--x", "x1,x2", "--coords", "lon,lat",
             "--knn", "6", "--permutations", "99"]
        )
        out = capsys.readouterr().out
        assert code == 0
        assert "Moran's I" in out
        assert "Recommended model:" in out
        assert "LM-Lag" in out

    def test_lisa_csv_output(self, csv_path, tmp_path, capsys):
        path, _ = csv_path
        target = tmp_path / "lisa.csv"
        assert (
            main(
                ["diagnose", "--data", path, "--y", "y", "--x", "x1,x2", "--coords", "lon,lat",
                 "--permutations", "99", "--lisa", "--output", str(target)]
            )
            == 0
        )
        frame = pd.read_csv(target)
        assert {"lisa_cluster", "lisa_p"} <= set(frame.columns)


class TestCompare:
    def test_text_table(self, csv_path, capsys):
        path, _ = csv_path
        assert (
            main(
                ["compare", "--data", path, "--y", "y", "--x", "x1,x2", "--coords", "lon,lat",
                 "--methods", "OLS,SLM,SEM", "--json"]
            )
            == 0
        )
        out = capsys.readouterr().out
        assert "AIC" in out
        payload = json.loads(out[out.index("{") :])
        assert set(payload) == {"OLS", "SLM", "SEM"}
        assert payload["SLM"]["rho"] is not None

    def test_unknown_method_is_rejected(self, csv_path):
        path, _ = csv_path
        with pytest.raises(SystemExit):
            main(
                ["compare", "--data", path, "--y", "y", "--x", "x1,x2", "--coords", "lon,lat",
                 "--methods", "OLS,2SLS"]
            )


class TestErrors:
    def test_knn_larger_than_sample_is_rejected(self, csv_path):
        path, _ = csv_path
        with pytest.raises(SystemExit, match="--knn"):
            main(["estimate", "--data", path, "--y", "y", "--x", "x1,x2", "--coords", "lon,lat",
                  "--knn", "500"])

    def test_missing_coordinates_is_a_clear_error(self, csv_path):
        path, _ = csv_path
        with pytest.raises(SystemExit, match="--coords"):
            main(["estimate", "--data", path, "--y", "y", "--x", "x1,x2"])

    def test_unknown_column_returns_error_code(self, csv_path, capsys):
        path, _ = csv_path
        code = main(
            ["estimate", "--data", path, "--y", "y", "--x", "nope", "--coords", "lon,lat"]
        )
        assert code == 2
        assert "not found" in capsys.readouterr().err


def test_missing_value_error_is_reported(tmp_path, capsys):
    frame = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, np.nan, 5.0, 6.0],
            "x1": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "lon": [0, 1, 2, 3, 4, 5],
            "lat": [0, 1, 2, 3, 4, 5],
        }
    )
    path = tmp_path / "bad.csv"
    frame.to_csv(path, index=False)
    code = main(
        ["estimate", "--data", str(path), "--y", "y", "--x", "x1", "--coords", "lon,lat",
         "--knn", "2"]
    )
    assert code == 2
    assert "NaN" in capsys.readouterr().err
