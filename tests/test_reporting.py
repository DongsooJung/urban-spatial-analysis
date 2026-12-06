"""출판용 표 유틸 테스트 — Markdown / LaTeX 서식과 유의성 표기."""
from __future__ import annotations

import pandas as pd
import pytest

from uspatial.models import SpatialModel
from uspatial.reporting import (
    coefficient_table,
    escape_latex,
    latex_table,
    markdown_table,
    model_comparison_table,
)


@pytest.fixture()
def slm_result(sim_slm):
    frame = pd.DataFrame(
        {"y": sim_slm["y"], "x1": sim_slm["X"][:, 0], "x2": sim_slm["X"][:, 1]}
    )
    return SpatialModel(frame, "y", ["x1", "x2"], w=sim_slm["weights"], method="SLM").fit()


class TestCoefficientTable:
    def test_columns_and_formatting(self, slm_result):
        table = coefficient_table(slm_result, decimals=2)
        assert list(table.columns) == ["Coefficient", "Std. error", "z", "p", ""]
        assert table.loc["x1", ""] == "***"
        assert len(table.loc["x1", "Coefficient"].split(".")[1]) == 2

    def test_nan_is_rendered_as_na(self, slm_result):
        slm_result.p_values["x2"] = float("nan")
        table = coefficient_table(slm_result)
        assert table.loc["x2", "p"] == "n/a"


class TestMarkdown:
    def test_header_and_rows(self, slm_result):
        text = markdown_table(coefficient_table(slm_result), caption="Table 1")
        lines = text.splitlines()
        assert lines[0] == "**Table 1**"
        assert lines[2].startswith("| Variable |")
        assert len(lines) == 3 + len(slm_result.coefficients) + 1  # caption+blank, header+sep, rows
        assert "CONSTANT" in text

    def test_custom_index_name(self, slm_result):
        text = markdown_table(coefficient_table(slm_result), index_name="변수")
        assert "| 변수 |" in text


class TestLatex:
    def test_escapes_underscores(self):
        assert escape_latex("W_x1") == r"W\_x1"
        assert escape_latex("a & b % c") == r"a \& b \% c"

    def test_booktabs_structure(self, slm_result):
        text = latex_table(
            coefficient_table(slm_result),
            caption="SEM estimates",
            label="tab:sem",
            notes=["*** p<0.001."],
        )
        assert r"\begin{table}[htbp]" in text
        assert r"\toprule" in text and r"\bottomrule" in text
        assert r"\caption{SEM estimates}" in text
        assert r"\label{tab:sem}" in text
        assert "x1" in text
        for name in slm_result.coefficients.index:
            assert name in text
        assert text.count(r"\\") >= len(slm_result.coefficients) + 2

    def test_special_characters_in_variable_names(self, slm_result):
        table = coefficient_table(slm_result)
        table.index = [name.replace("x1", "x_1") for name in table.index]
        text = latex_table(table, caption="a_b & c")
        assert r"a\_b \& c" in text
        assert r"x\_1" in text


class TestComparisonTable:
    def test_columns(self, sim_slm):
        frame = pd.DataFrame(
            {"y": sim_slm["y"], "x1": sim_slm["X"][:, 0], "x2": sim_slm["X"][:, 1]}
        )
        results = [
            SpatialModel(frame, "y", ["x1", "x2"], method="OLS").fit(),
            SpatialModel(frame, "y", ["x1", "x2"], w=sim_slm["weights"], method="SLM").fit(),
        ]
        table = model_comparison_table(results)
        assert list(table.index) == ["OLS", "SLM"]
        assert {"N", "k", "AIC", "BIC", "R²", "rho", "lambda", "ΔAIC"} <= set(table.columns)
        assert table.loc["SLM", "ΔAIC"] == "0.000"
        assert table.loc["OLS", "rho"] == "n/a"
