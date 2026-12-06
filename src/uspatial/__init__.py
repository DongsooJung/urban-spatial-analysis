"""
Urban Spatial Econometric Analysis — 공간계량 분석 라이브러리

PySAL(spreg·esda·libpysal)과 mgwr를 감싸 도시·부동산 연구의 표준 워크플로를
제공한다: 가중행렬 → 공간 진단(Moran's I / LISA / LM) → 모형 추정
(OLS·SLM·SEM·SDM·GWR) → 직접·간접효과 분해 → 출판용 표.

사용 예:
    >>> from uspatial import SpatialModel, build_weights, select_model
    >>> w = build_weights(gdf, method="queen")
    >>> selection = select_model(gdf, "log_price", ["inc", "dist_cbd"], w)
    >>> print(selection.recommendation)          # 'SLM' | 'SEM' | 'OLS' | 'SDM'
    >>> result = selection.fit(gdf, "log_price", ["inc", "dist_cbd"], w)
    >>> print(result.summary())

명령줄:
    python -m uspatial examples
    python -m uspatial estimate --data tracts.csv --y log_price --x inc,dist_cbd \\
        --coords lon,lat --knn 6 --method SEM
"""

from uspatial.data import describe_dataset, load_example
from uspatial.diagnostics import (
    LisaResult,
    LMTestResult,
    MoranResult,
    gearys_c,
    lm_diagnostics,
    local_moran,
    morans_i,
    residual_moran,
    spatial_chow_test,
    variance_inflation_factor,
)
from uspatial.models import (
    SelectionResult,
    SpatialModel,
    SpatialResults,
    compare_models,
    impacts_decomposition,
    select_model,
)
from uspatial.reporting import (
    coefficient_table,
    latex_table,
    markdown_table,
    model_comparison_table,
)
from uspatial.weights import build_weights, weights_summary

__version__ = "0.2.0"
__author__ = "Dongsoo Jung"
__email__ = "jds068888@gmail.com"

__all__ = [
    # models
    "SpatialModel",
    "SpatialResults",
    "SelectionResult",
    "select_model",
    "compare_models",
    "impacts_decomposition",
    # diagnostics
    "morans_i",
    "gearys_c",
    "local_moran",
    "lm_diagnostics",
    "variance_inflation_factor",
    "spatial_chow_test",
    "residual_moran",
    "MoranResult",
    "LisaResult",
    "LMTestResult",
    # weights & data
    "build_weights",
    "weights_summary",
    "load_example",
    "describe_dataset",
    # reporting
    "coefficient_table",
    "markdown_table",
    "latex_table",
    "model_comparison_table",
]
