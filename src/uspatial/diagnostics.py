"""
공간 자기상관 진단 및 모형 선택 검정

Pipeline
--------
1. 전역 자기상관 존재 여부 — Moran's I, Geary's C
2. 국지적 패턴 식별 — LISA (Local Moran) 및 HH/LL/HL/LH 군집 라벨
3. OLS vs SLM vs SEM 선택 — Anselin & Florax (1995) LM / Robust LM 규칙
4. 보조 진단 — VIF(다중공선성), Chow 검정(계수 구조 안정성)

References
----------
- Anselin, L. (1988). *Spatial Econometrics: Methods and Models*. Springer.
- Anselin, L. (1995). Local indicators of spatial association—LISA.
  *Geographical Analysis*, 27(2), 93-115.
- Anselin, L. & Florax, R. (1995). Small sample properties of tests for spatial
  dependence in regression models. In *New Directions in Spatial Econometrics*.
- Anselin, L., Bera, A., Florax, R. & Yoon, M. (1996). Simple diagnostic tests
  for spatial dependence. *Regional Science and Urban Economics*, 26(1), 77-104.
- Geary, R. C. (1954). The contiguity ratio and statistical mapping.
  *The Incorporated Statistician*, 5(3), 115-146.
"""
from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from libpysal.weights import W
from scipy import stats

logger = logging.getLogger(__name__)

#: LISA 사분면 → 군집 라벨 (Anselin 1995, LeSage & Pace 2009 표기)
QUADRANT_LABELS: dict[int, str] = {1: "HH", 2: "LH", 3: "LL", 4: "HL"}
QUADRANT_MEANING: dict[str, str] = {
    "HH": "high-high (hot spot)",
    "LL": "low-low (cold spot)",
    "HL": "high-low (spatial outlier)",
    "LH": "low-high (spatial outlier)",
    "NS": "not significant",
}

Method = Literal["OLS", "SLM", "SEM", "SDM"]


def _p_value_or_nan(value: Any) -> float:
    """esda/spreg가 None을 돌려주는 경우(순열 0회 등)를 NaN으로 정규화한다."""
    if value is None:
        return float("nan")
    return float(value)


def _as_float_array(values: Sequence[float] | np.ndarray | pd.Series, name: str) -> np.ndarray:
    """1차원 실수 배열로 변환하고 NaN/무한값을 거부한다."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        array = array.ravel()
    if array.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return array


def _check_weight_alignment(w: W, n: int) -> None:
    if w.n != n:
        raise ValueError(f"weights have n={w.n} rows but the data has {n} observations")


# ======================================================================
# 전역 Moran's I
# ======================================================================
@dataclass
class MoranResult:
    """전역 Moran's I 결과.

    ``p_value``는 정규근사 p값, ``p_sim``은 순열검정 p값이다. 관측 수가 적거나
    분포 가정이 의심스러우면 ``p_sim``을 보고한다.
    """

    statistic: float
    expected: float
    variance: float
    z_score: float
    p_value: float
    p_sim: float
    permutations: int

    def is_significant(self, alpha: float = 0.05) -> bool:
        """순열검정 기준 유의 여부."""
        return bool(np.isfinite(self.p_sim) and self.p_sim < alpha)

    def interpret(self, alpha: float = 0.05) -> str:
        """한 줄 해석. 방향(양/음)과 유의성을 함께 말한다."""
        if not np.isfinite(self.p_sim):
            direction = (
                "positive" if self.statistic > self.expected else "negative"
            )
            return (
                f"I={self.statistic:.3f}: {direction} spatial autocorrelation "
                "(no permutation p-value)"
            )
        if not self.is_significant(alpha):
            return (
                f"I={self.statistic:.3f} (E[I]={self.expected:.3f}): "
                f"no significant spatial autocorrelation at alpha={alpha}"
            )
        if self.statistic > self.expected:
            return (
                f"I={self.statistic:.3f} (p_sim={self.p_sim:.3f}): "
                "significant POSITIVE spatial autocorrelation — similar values cluster"
            )
        return (
            f"I={self.statistic:.3f} (p_sim={self.p_sim:.3f}): "
            "significant NEGATIVE spatial autocorrelation — neighbours differ (checkerboard)"
        )


def morans_i(
    values: np.ndarray | pd.Series,
    w: W,
    permutations: int = 999,
    transformation: str = "R",
    seed: int | None = None,
) -> MoranResult:
    """
    전역 Moran's I 계산.

    I = (n / Σᵢⱼwᵢⱼ) × (Σᵢⱼwᵢⱼ(xᵢ - x̄)(xⱼ - x̄)) / Σᵢ(xᵢ - x̄)²

    Args:
        values: 관심 변수 1D array
        w: 공간가중행렬
        permutations: 순열검정 반복 수 (0이면 정규근사만)
        transformation: 'R' (row-standardize), 'B' (binary), 'V' (var-stabilize)
        seed: 순열검정 재현용 시드

    Returns:
        MoranResult

    Raises:
        ValueError: 값이 비었거나 NaN/무한값을 포함, 또는 W 크기가 맞지 않는 경우
    """
    from esda.moran import Moran

    y = _as_float_array(values, "values")
    _check_weight_alignment(w, len(y))
    if permutations < 0:
        raise ValueError("permutations must be >= 0")
    if seed is not None:
        np.random.seed(seed)

    result = Moran(y, w, permutations=permutations, transformation=transformation)
    return MoranResult(
        statistic=float(result.I),
        expected=float(result.EI),
        variance=float(result.VI_norm),
        z_score=float(result.z_norm),
        p_value=float(result.p_norm),
        p_sim=_p_value_or_nan(getattr(result, "p_sim", None)),
        permutations=int(permutations),
    )


# ======================================================================
# Geary's C
# ======================================================================
@dataclass
class GearyResult:
    """전역 Geary's C 결과. C < 1이면 양의 공간자기상관, C > 1이면 음."""

    statistic: float
    expected: float
    z_score: float
    p_value: float
    p_sim: float
    permutations: int

    def is_significant(self, alpha: float = 0.05) -> bool:
        return bool(np.isfinite(self.p_sim) and self.p_sim < alpha)

    def interpret(self, alpha: float = 0.05) -> str:
        if not self.is_significant(alpha):
            return f"C={self.statistic:.3f}: no significant spatial autocorrelation"
        if self.statistic < self.expected:
            return f"C={self.statistic:.3f}: positive spatial autocorrelation (C < 1)"
        return f"C={self.statistic:.3f}: negative spatial autocorrelation (C > 1)"


def gearys_c(
    values: np.ndarray | pd.Series,
    w: W,
    permutations: int = 999,
    transformation: str = "R",
    seed: int | None = None,
) -> GearyResult:
    """전역 Geary's C 계산 (Moran's I와 상보적 — 차이 제곱에 기반)."""
    from esda.geary import Geary

    y = _as_float_array(values, "values")
    _check_weight_alignment(w, len(y))
    if permutations < 0:
        raise ValueError("permutations must be >= 0")
    if seed is not None:
        np.random.seed(seed)

    result = Geary(y, w, permutations=permutations, transformation=transformation)
    return GearyResult(
        statistic=float(result.C),
        expected=float(result.EC),
        z_score=float(result.z_norm),
        p_value=float(result.p_norm),
        p_sim=_p_value_or_nan(getattr(result, "p_sim", None)),
        permutations=int(permutations),
    )


# ======================================================================
# 국지적 LISA (Local Moran's I)
# ======================================================================
@dataclass
class LisaResult:
    """LISA 분석 결과.

    ``local_i``는 관측치별 Iᵢ, ``quadrants``는 1=HH, 2=LH, 3=LL, 4=HL이다.
    ``cluster_labels``는 유의하지 않은 관측을 'NS'로 표시한 라벨 Series이고,
    ``significant``는 ``p_sim < significance_level`` 마스크다.
    """

    local_i: np.ndarray
    z_scores: np.ndarray
    p_values: np.ndarray
    quadrants: np.ndarray
    significant: np.ndarray
    cluster_labels: pd.Series

    def counts(self) -> dict[str, int]:
        """유의한 군집별 관측 수 (NS 포함)."""
        return self.cluster_labels.value_counts().to_dict()

    def summary(self) -> str:
        counts = self.counts()
        total = int(self.significant.sum())
        parts = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        return f"LISA: {total} significant of {len(self.local_i)} units ({parts})"


def local_moran(
    values: np.ndarray | pd.Series,
    w: W,
    significance_level: float = 0.05,
    permutations: int = 999,
    transformation: str = "R",
    seed: int | None = None,
) -> LisaResult:
    """
    LISA (Local Moran's I) 계산.

    Quadrant 해석:
        HH (1): 본인·이웃 모두 high → 핫스팟
        LH (2): 본인 low, 이웃 high → 음의 아웃라이어
        LL (3): 본인·이웃 모두 low → 콜드스팟
        HL (4): 본인 high, 이웃 low → 양의 아웃라이어

    Returns:
        LisaResult — 관측 순서(입력 배열 순서) 기준.

    Raises:
        ValueError: 값이 비었거나 NaN/무한값을 포함, W 크기 불일치, 유의수준 범위 오류
    """
    from esda.moran import Moran_Local

    y = _as_float_array(values, "values")
    _check_weight_alignment(w, len(y))
    if not 0.0 < significance_level < 1.0:
        raise ValueError("significance_level must be in (0, 1)")
    if permutations < 0:
        raise ValueError("permutations must be >= 0")
    if seed is not None:
        np.random.seed(seed)

    result = Moran_Local(y, w, permutations=permutations, transformation=transformation)
    quadrants = np.asarray(result.q, dtype=int)
    # permutations=0이면 esda가 p_sim 속성 자체를 만들지 않는다 → 전부 비유의로 둔다.
    raw_p = getattr(result, "p_sim", None)
    p_values = (
        np.full(len(y), np.nan, dtype=float) if raw_p is None else np.asarray(raw_p, dtype=float)
    )
    significant = p_values < significance_level
    labels = pd.Series(
        [
            QUADRANT_LABELS[q] if sig else "NS"
            for q, sig in zip(quadrants, significant, strict=True)
        ],
        name="cluster",
    )
    return LisaResult(
        local_i=np.asarray(result.Is, dtype=float),
        z_scores=np.asarray(result.z, dtype=float),
        p_values=p_values,
        quadrants=quadrants,
        significant=significant,
        cluster_labels=labels,
    )


# ======================================================================
# LM 진단 (모형 선택)
# ======================================================================
@dataclass
class LMTestResult:
    """
    Anselin-Florax-Rey LM 검정 결과.

    Decision rule (Anselin & Florax 1995):
        1. LM-Lag, LM-Error 모두 유의하지 않음 → OLS
        2. 하나만 유의 → 해당 모형 (LM-Lag → SLM, LM-Error → SEM)
        3. 둘 다 유의 → Robust LM 중 더 유의한 쪽

    ``sdm_supported``는 LM-WX(공간 시차 X) 검정이 유의한지를 별도로 알려 준다.
    LM 검정만으로 SDM을 고르는 것은 표준 절차가 아니므로 ``recommendation``에는
    반영하지 않고, SDM 검토 여부를 판단하는 보조 신호로만 제공한다.
    """

    lm_lag: float
    lm_lag_p: float
    lm_error: float
    lm_error_p: float
    robust_lm_lag: float
    robust_lm_lag_p: float
    robust_lm_error: float
    robust_lm_error_p: float
    recommendation: Method
    lm_wx: float | None = None
    lm_wx_p: float | None = None
    sdm_supported: bool = False
    rule: str = ""

    def to_frame(self) -> pd.DataFrame:
        """검정 5종(stat, p) 표 — 출판용."""
        rows = [
            ("LM-Lag", self.lm_lag, self.lm_lag_p),
            ("Robust LM-Lag", self.robust_lm_lag, self.robust_lm_lag_p),
            ("LM-Error", self.lm_error, self.lm_error_p),
            ("Robust LM-Error", self.robust_lm_error, self.robust_lm_error_p),
        ]
        if self.lm_wx is not None:
            rows.append(("LM-WX (SLX)", self.lm_wx, self.lm_wx_p or float("nan")))
        return pd.DataFrame(rows, columns=["test", "statistic", "p_value"]).set_index("test")


def _stat_p(pair: Any) -> tuple[float, float]:
    """spreg가 돌려주는 (statistic, p-value) 튜플을 안전하게 푼다."""
    try:
        statistic, p_value = pair[0], pair[1]
    except (TypeError, IndexError, KeyError) as exc:  # pragma: no cover - 방어적
        raise ValueError(f"cannot read (statistic, p-value) from {pair!r}") from exc
    return float(statistic), float(p_value)


def lm_diagnostics(
    ols_result: Any,
    w: W | None = None,
    alpha: float = 0.05,
    include_sdm: bool = False,
) -> LMTestResult:
    """
    OLS  잔차 기반 Lagrange Multiplier 진단.

    ``spreg.OLS(..., spat_diag=True)`` 결과에서 LM-Lag, LM-Error, Robust LM 값을
    읽어 모형을 추천한다.

    Args:
        ols_result: ``spreg.OLS`` 결과 객체 (``spat_diag=True``로 추정해야 함)
        w: 사용하지 않음. 호환성을 위해 남겨 둔 인자.
        alpha: 유의수준
        include_sdm: True이면 LM-WX가 유의할 때 추천을 SDM으로 올린다.

    Raises:
        ValueError: ``spat_diag=True``로 추정하지 않아 LM 통계량이 없는 경우
    """
    missing = [
        name
        for name in ("lm_lag", "lm_error", "rlm_lag", "rlm_error")
        if getattr(ols_result, name, None) is None
    ]
    if missing:
        raise ValueError(
            "OLS results lack LM statistics "
            f"({', '.join(missing)}); estimate with spreg.OLS(..., spat_diag=True)"
        )

    lm_lag, lm_lag_p = _stat_p(ols_result.lm_lag)
    lm_error, lm_error_p = _stat_p(ols_result.lm_error)
    rlm_lag, rlm_lag_p = _stat_p(ols_result.rlm_lag)
    rlm_error, rlm_error_p = _stat_p(ols_result.rlm_error)

    lm_wx = lm_wx_p = None
    raw_wx = getattr(ols_result, "lm_wx", None)
    if raw_wx is not None:
        lm_wx, lm_wx_p = _stat_p(raw_wx)

    lag_sig = lm_lag_p < alpha
    error_sig = lm_error_p < alpha

    if lag_sig and not error_sig:
        recommendation: Method = "SLM"
        rule = (
            f"LM-Lag significant (p={lm_lag_p:.3f}) but LM-Error not "
            f"(p={lm_error_p:.3f}) → SLM"
        )
    elif error_sig and not lag_sig:
        recommendation = "SEM"
        rule = (
            f"LM-Error significant (p={lm_error_p:.3f}) but LM-Lag not "
            f"(p={lm_lag_p:.3f}) → SEM"
        )
    elif lag_sig and error_sig:
        if rlm_lag_p <= rlm_error_p:
            recommendation = "SLM"
            rule = (
                "Both LM tests significant → compare robust tests: "
                f"Robust LM-Lag p={rlm_lag_p:.3f} ≤ Robust LM-Error p={rlm_error_p:.3f} → SLM"
            )
        else:
            recommendation = "SEM"
            rule = (
                "Both LM tests significant → compare robust tests: "
                f"Robust LM-Error p={rlm_error_p:.3f} < Robust LM-Lag p={rlm_lag_p:.3f} → SEM"
            )
    else:
        recommendation = "OLS"
        rule = (
            f"Neither LM-Lag (p={lm_lag_p:.3f}) nor LM-Error (p={lm_error_p:.3f}) "
            f"significant at alpha={alpha} → OLS"
        )

    sdm_supported = bool(lm_wx_p is not None and lm_wx_p < alpha)
    if include_sdm and sdm_supported:
        recommendation = "SDM"
        rule += f"; LM-WX significant (p={lm_wx_p:.3f}) → SDM"

    return LMTestResult(
        lm_lag=lm_lag,
        lm_lag_p=lm_lag_p,
        lm_error=lm_error,
        lm_error_p=lm_error_p,
        robust_lm_lag=rlm_lag,
        robust_lm_lag_p=rlm_lag_p,
        robust_lm_error=rlm_error,
        robust_lm_error_p=rlm_error_p,
        recommendation=recommendation,
        lm_wx=lm_wx,
        lm_wx_p=lm_wx_p,
        sdm_supported=sdm_supported,
        rule=rule,
    )


# ======================================================================
# 추가 진단
# ======================================================================
def variance_inflation_factor(X: pd.DataFrame | np.ndarray) -> pd.Series:
    """
    다중공선성 진단 (VIF). 5 이상이면 주의, 10 이상은 심각.

    상수항이 없으면 내부에서 추가한 뒤 결과에서 제외한다. VIF는 상수항을 포함한
    설계행렬에서 계산해야 정의된다.

    Raises:
        ValueError: 열이 2개 미만이거나 비수치/결측값을 포함한 경우
    """
    if isinstance(X, pd.DataFrame):
        frame = X.select_dtypes(include=[np.number])
        if frame.shape[1] != X.shape[1]:
            bad = [c for c in X.columns if c not in frame.columns]
            raise ValueError(f"non-numeric columns in X: {bad}")
        if frame.isna().any().any():
            raise ValueError("X contains missing values")
        names = list(frame.columns)
        array = frame.to_numpy(dtype=float)
    else:
        array = np.asarray(X, dtype=float)
        if array.ndim != 2:
            raise ValueError("X must be 2-dimensional")
        if not np.all(np.isfinite(array)):
            raise ValueError("X contains NaN or infinite values")
        names = [f"x{i}" for i in range(array.shape[1])]

    if array.shape[1] < 2:
        raise ValueError("VIF needs at least two regressors")

    from statsmodels.stats.outliers_influence import variance_inflation_factor as _vif
    from statsmodels.tools import add_constant

    design = add_constant(array, has_constant="add")
    values = [
        float(_vif(design, i)) if np.var(design[:, i]) > 0 else float("inf")
        for i in range(1, design.shape[1])
    ]
    return pd.Series(values, index=names, name="VIF")


def spatial_chow_test(
    y: np.ndarray | pd.Series,
    X: np.ndarray | pd.DataFrame,
    groups: np.ndarray | pd.Series,
    names: Sequence[str] | None = None,
) -> dict:
    """
    계수 구조 안정성 검정 (Chow test).

    지역·시기 등으로 나눈 하위표본에서 계수가 같은지 F 검정한다.

        F = [(SSR_pooled - Σ SSR_g) / (K·(G-1))] / [Σ SSR_g / (N - G·K)]

    ``X`` 에는 필요한 상수항 열을 **직접 포함**시킨다(모형에 상수항이 있는 경우
    ``np.column_stack([np.ones(n), X])``). 상수항을 빼면 그룹별 절편 차이를 검정하지
    못해 F 값이 달라진다.

    공간 단위가 그룹 경계를 넘어 상호작용하는 경우(공간 시차)는 이 검정이
    포착하지 못하므로, 그룹별 SLM/SEM 추정과 함께 해석해야 한다.

    Returns:
        dict: f_stat, df1, df2, p_value, ssr_pooled, ssr_within, group_sizes

    Raises:
        ValueError: 그룹이 2개 미만이거나, 어떤 그룹의 관측 수가 계수 수 이하인 경우
    """
    y_arr = _as_float_array(y, "y")
    if isinstance(X, pd.DataFrame):
        names = list(X.columns) if names is None else list(names)
        X_arr = X.to_numpy(dtype=float)
    else:
        X_arr = np.asarray(X, dtype=float)
        if names is None:
            names = [f"x{i}" for i in range(X_arr.shape[1])]
    if X_arr.ndim != 2 or X_arr.shape[0] != y_arr.size:
        raise ValueError("X must be 2-dimensional with the same rows as y")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("X contains NaN or infinite values")

    group_arr = np.asarray(groups)
    if group_arr.size != y_arr.size:
        raise ValueError("groups must have the same length as y")
    levels = pd.unique(group_arr)
    if levels.size < 2:
        raise ValueError("need at least two groups")
    k = X_arr.shape[1]

    def _ssr(yy: np.ndarray, xx: np.ndarray) -> float:
        beta, *_ = np.linalg.lstsq(xx, yy, rcond=None)
        resid = yy - xx @ beta
        return float(resid @ resid)

    ssr_pooled = _ssr(y_arr, X_arr)
    ssr_within = 0.0
    group_sizes: dict[str, int] = {}
    for level in levels:
        mask = group_arr == level
        n_g = int(mask.sum())
        if n_g <= k:
            raise ValueError(
                f"group {level!r} has n={n_g} but the model has K={k} coefficients; "
                "Chow test is undefined"
            )
        group_sizes[str(level)] = n_g
        ssr_within += _ssr(y_arr[mask], X_arr[mask])

    df1 = k * (levels.size - 1)
    df2 = int(y_arr.size - levels.size * k)
    if df2 <= 0:
        raise ValueError("not enough residual degrees of freedom for the Chow test")

    if ssr_within <= 0:
        f_stat = float("inf")
        p_value = 0.0
    else:
        f_stat = ((ssr_pooled - ssr_within) / df1) / (ssr_within / df2)
        p_value = float(stats.f.sf(f_stat, df1, df2))

    return {
        "f_stat": float(f_stat),
        "df1": int(df1),
        "df2": int(df2),
        "p_value": float(p_value),
        "ssr_pooled": ssr_pooled,
        "ssr_within": ssr_within,
        "group_sizes": group_sizes,
        "names": list(names),
    }


def residual_moran(
    residuals: np.ndarray | pd.Series,
    w: W,
    permutations: int = 999,
    seed: int | None = None,
) -> MoranResult:
    """모형 잔차의 공간자기상관 검정 — 남은 공간 구조(모형 오설정) 점검."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return morans_i(residuals, w, permutations=permutations, seed=seed)
