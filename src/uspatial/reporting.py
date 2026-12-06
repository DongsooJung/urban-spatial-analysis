"""
출판용 요약표 유틸리티

분석 결과를 논문·보고서에 바로 붙일 수 있는 표(Markdown/LaTeX)로 바꾼다.
숫자 서식과 유의성 별표 규칙을 한 곳에 모아, 표마다 서식이 달라지는 일을 막는다.

Example:
    >>> from uspatial.reporting import markdown_table, latex_table
    >>> print(markdown_table(sem.to_frame(), caption="Table 3. SEM estimates"))
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from uspatial.models import SpatialResults, compare_models

_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def escape_latex(text: str) -> str:
    """LaTeX 특수문자 이스케이프 (변수명의 밑줄 등)."""
    return "".join(_LATEX_ESCAPES.get(char, char) for char in str(text))


def _format(value: object, decimals: int) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, str):
        return value
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return "n/a"
    return f"{number:.{decimals}f}"


def coefficient_table(result: SpatialResults, decimals: int = 3) -> pd.DataFrame:
    """
    모형 하나의 계수표 (문자열 서식).

    Columns: Coefficient, Std. error, z, p, '' (stars)
    """
    frame = result.to_frame()
    table = pd.DataFrame(
        {
            "Coefficient": [_format(v, decimals) for v in frame["coefficient"]],
            "Std. error": [_format(v, decimals) for v in frame["std_err"]],
            "z": [_format(v, decimals - 1) for v in frame["z_stat"]],
            "p": [_format(v, 3) for v in frame["p_value"]],
            "": frame["stars"].to_numpy(),
        },
        index=frame.index,
    )
    table.attrs["method"] = result.method
    table.attrs["dependent"] = result.dependent
    return table


def markdown_table(
    table: pd.DataFrame,
    caption: str | None = None,
    index_name: str = "Variable",
) -> str:
    """DataFrame → GitHub/Notion 호환 Markdown 표."""
    frame = table.copy()
    frame.index.name = index_name
    lines: list[str] = []
    if caption:
        lines.append(f"**{caption}**")
        lines.append("")
    header = [f" {index_name} "] + [f" {c} " for c in frame.columns]
    lines.append("|" + "|".join(header) + "|")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for index, row in frame.iterrows():
        cells = [f" {index} "] + [f" {value} " for value in row]
        lines.append("|" + "|".join(cells) + "|")
    return "\n".join(lines)


def latex_table(
    table: pd.DataFrame,
    caption: str | None = None,
    label: str | None = None,
    index_name: str = "Variable",
    notes: Sequence[str] = (),
) -> str:
    """DataFrame → booktabs 스타일 LaTeX 표 (컴파일 가능한 최소 골격)."""
    columns = list(table.columns)
    spec = "l" + "r" * len(columns)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
    ]
    if caption:
        lines.append(rf"\caption{{{escape_latex(caption)}}}")
    if label:
        lines.append(rf"\label{{{escape_latex(label)}}}")
    lines.append(rf"\begin{{tabular}}{{{spec}}}")
    lines.append(r"\toprule")
    header = " & ".join([escape_latex(index_name)] + [escape_latex(c) for c in columns])
    lines.append(header + r" \\")
    lines.append(r"\midrule")
    for index, row in table.iterrows():
        cells = [escape_latex(index)] + [
            escape_latex(str(value)) if value != "" else "" for value in row
        ]
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    if notes:
        lines.append(r"\par\smallskip")
        lines.append(r"\begin{minipage}{\linewidth}\footnotesize")
        for note in notes:
            lines.append(escape_latex(note) + r"\\")
        lines.append(r"\end{minipage}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def model_comparison_table(
    results: Sequence[SpatialResults], decimals: int = 3
) -> pd.DataFrame:
    """모형 여러 개를 한 표로 비교 (AIC/BIC/pseudo R²/ρ/λ)."""
    frame = compare_models(results)
    table = pd.DataFrame(index=frame.index)
    table["N"] = [str(int(v)) for v in frame["n"]]
    table["k"] = [str(int(v)) for v in frame["k"]]
    table["log L"] = [_format(v, decimals) for v in frame["log_likelihood"]]
    table["AIC"] = [_format(v, decimals) for v in frame["aic"]]
    table["BIC"] = [_format(v, decimals) for v in frame["bic"]]
    table["R²"] = [_format(v, decimals) for v in frame["r2"]]
    table["rho"] = [_format(v, decimals) for v in frame["rho"]]
    table["lambda"] = [_format(v, decimals) for v in frame["lambda"]]
    table["ΔAIC"] = [_format(v, decimals) for v in frame["delta_aic"]]
    table.index.name = "Model"
    return table
