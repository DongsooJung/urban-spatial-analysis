"""
공간 자기상관 진단 및 모형 선택 검정

3단계 의사결정 지원:
    1. 전역 자기상관 존재 여부 (Moran's I)
    2. 국지적 패턴 식별 (LISA)
    3. SLM vs SEM 중 어느 모형인가 (LM / Robust LM)

참고: Anselin, L. (1995). Local indicators of spatial association—LISA.
      Geographical Analysis, 27(2), 93-115.
"""
from __future__ import annotations

import contextlib
import io
import logging
import warnings
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from libpysal.weights import W
from scipy import stats

logger = logging.getLogger(__name__)


# ======================================================================
# 전역 Moran's I
# ======================================================================
@dataclass
class MoranResult:
    """전역 Moran's I 결과."""

    statistic: float
    expected: float
    variance: float
    z_score: float
    p_value: float
    p_sim: float               # 순열검정 p-value
    permutations: int

    def is_significant(self, alpha: float = 0.05) -> bool:
        return self.p_sim < alpha

    def interpret(self, alpha: float = 0.05) -> str:
        """결과 해석 문자열 (순열검정 p 기준)."""
        direction = "양(+)의 공간 자기상관 (비슷한 값끼리 모임)" if self.statistic > self.expected \
            else "음(−)의 공간 자기상관 (상반된 값이 이웃함)"
        if self.is_significant(alpha):
            verdict = f"유의함 (순열 p={self.p_sim:.4f} < {alpha})"
        else:
            verdict = f"유의하지 않음 (순열 p={self.p_sim:.4f}) → 공간적으로 무작위와 구분되지 않음"
        return (f"Moran's I = {self.statistic:.4f} (기댓값 {self.expected:.4f}, "
                f"z = {self.z_score:.3f}): {direction}, {verdict}")


def morans_i(
    values: np.ndarray,
    w: W,
    permutations: int = 999,
    transformation: str = "R",
) -> MoranResult:
    """
    전역 Moran's I 계산.

    I = (n / Σᵢⱼwᵢⱼ) × (Σᵢⱼwᵢⱼ(xᵢ - x̄)(xⱼ - x̄)) / Σᵢ(xᵢ - x̄)²

    Args:
        values: 관심 변수 1D array
        w: 공간가중행렬
        permutations: 순열검정 반복 수 (Monte Carlo)
        transformation: 'R' (row-standardize), 'B' (binary), 'V' (var-stabilize)

    Returns:
        MoranResult
    """
    from esda.moran import Moran

    values = np.asarray(values, dtype=float).ravel()
    if len(values) != w.n:
        raise ValueError(f"values 길이({len(values)})와 w 관측 수({w.n})가 다릅니다.")
    m = Moran(values, w, transformation=transformation.lower(), permutations=permutations)
    return MoranResult(
        statistic=float(m.I),
        expected=float(m.EI),
        variance=float(m.VI_norm),
        z_score=float(m.z_norm),
        p_value=float(m.p_norm),
        p_sim=float(m.p_sim) if permutations else float("nan"),
        permutations=int(permutations),
    )


# ======================================================================
# 국지적 LISA (Local Moran's I)
# ======================================================================
@dataclass
class LisaResult:
    """LISA 분석 결과."""

    local_i: np.ndarray           # 각 관측치의 Iᵢ
    z_scores: np.ndarray
    p_values: np.ndarray
    quadrants: np.ndarray         # 1=HH, 2=LH, 3=LL, 4=HL
    significant: np.ndarray       # Boolean mask
    cluster_labels: pd.Series     # 'HH' | 'LL' | 'HL' | 'LH' | 'NS'


def local_moran(
    values: np.ndarray,
    w: W,
    significance_level: float = 0.05,
    permutations: int = 999,
    seed: int = 12345,
) -> LisaResult:
    """
    LISA (Local Moran's I) 계산.

    Quadrant 해석:
        HH (1): 본인·이웃 모두 high → 핫스팟
        LH (2): 본인 low, 이웃 high → 음의 아웃라이어
        LL (3): 본인·이웃 모두 low → 콜드스팟
        HL (4): 본인 high, 이웃 low → 양의 아웃라이어

    p 값은 조건부 순열검정이며 다중비교 보정을 하지 않는다 (Anselin 1995).
    seed 로 순열을 고정해 재현 가능하게 한다.

    Returns:
        LisaResult
    """
    from esda.moran import Moran_Local

    values = np.asarray(values, dtype=float).ravel()
    if len(values) != w.n:
        raise ValueError(f"values 길이({len(values)})와 w 관측 수({w.n})가 다릅니다.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lm = Moran_Local(values, w, permutations=permutations, seed=seed)
    significant = lm.p_sim < significance_level
    names = np.array(["", "HH", "LH", "LL", "HL"])
    labels = np.where(significant, names[lm.q], "NS")
    return LisaResult(
        local_i=np.asarray(lm.Is),
        z_scores=np.asarray(lm.z_sim),
        p_values=np.asarray(lm.p_sim),
        quadrants=np.asarray(lm.q),
        significant=significant,
        cluster_labels=pd.Series(labels, name="cluster"),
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
        2. 하나만 유의 → 해당 모형
        3. 둘 다 유의 → Robust LM 중 더 유의한 쪽
    """

    lm_lag: float
    lm_lag_p: float
    lm_error: float
    lm_error_p: float
    robust_lm_lag: float
    robust_lm_lag_p: float
    robust_lm_error: float
    robust_lm_error_p: float
    recommendation: Literal["OLS", "SLM", "SEM", "SDM"]


def lm_diagnostics(ols_result: Any, w: W, alpha: float = 0.05) -> LMTestResult:
    """
    OLS 잔차 기반 Lagrange Multiplier 진단과 모형 추천 (Anselin et al. 1996).

    Args:
        ols_result: spreg.OLS 객체, 또는 method='OLS' 인 SpatialResults
        w: 공간가중행렬
        alpha: 유의수준

    추천 규칙:
        1. LM-Lag, LM-Error 모두 유의하지 않음 → OLS
        2. 하나만 유의 → 해당 모형
        3. 둘 다 유의 → Robust LM 중 하나만 유의하면 그 모형,
           둘 다 유의하거나 둘 다 아니면 Robust 통계량이 큰 쪽 (Anselin & Rey 2014)

    Returns:
        LMTestResult
    """
    from spreg.diagnostics_sp import LMtests

    raw = getattr(ols_result, "raw_result", ols_result)
    if getattr(ols_result, "method", "OLS") != "OLS" or not hasattr(raw, "u"):
        raise ValueError("lm_diagnostics 에는 OLS 결과가 필요합니다.")
    with contextlib.redirect_stdout(io.StringIO()):
        lm = LMtests(raw, w, tests=["lme", "lml", "rlme", "rlml"])
    lag, lag_p = (float(v) for v in lm.lml)
    err, err_p = (float(v) for v in lm.lme)
    rlag, rlag_p = (float(v) for v in lm.rlml)
    rerr, rerr_p = (float(v) for v in lm.rlme)

    lag_sig, err_sig = lag_p < alpha, err_p < alpha
    if not lag_sig and not err_sig:
        rec = "OLS"
    elif lag_sig != err_sig:
        rec = "SLM" if lag_sig else "SEM"
    else:
        rlag_sig, rerr_sig = rlag_p < alpha, rerr_p < alpha
        if rlag_sig != rerr_sig:
            rec = "SLM" if rlag_sig else "SEM"
        else:
            # 둘 다 유의하거나 둘 다 아니면 Robust 통계량이 큰 쪽 (Anselin & Rey 2014)
            rec = "SLM" if rlag >= rerr else "SEM"

    return LMTestResult(
        lm_lag=lag, lm_lag_p=lag_p, lm_error=err, lm_error_p=err_p,
        robust_lm_lag=rlag, robust_lm_lag_p=rlag_p,
        robust_lm_error=rerr, robust_lm_error_p=rerr_p,
        recommendation=rec,
    )


# ======================================================================
# 추가 진단
# ======================================================================
def variance_inflation_factor(X: pd.DataFrame) -> pd.Series:
    """다중공선성 진단 (VIF). 5 이상이면 경고, 10 이상은 심각.

    VIF_j = 1 / (1 − R²_j), R²_j 는 x_j 를 나머지 변수와 상수항에 회귀한 결정계수.
    """
    if X.shape[1] < 2:
        return pd.Series(1.0, index=X.columns, name="VIF")
    M = X.to_numpy(dtype=float)
    out = {}
    for j, name in enumerate(X.columns):
        target = M[:, j]
        others = np.column_stack([np.ones(len(M)), np.delete(M, j, axis=1)])
        coef, *_ = np.linalg.lstsq(others, target, rcond=None)
        resid = target - others @ coef
        ss_tot = np.sum((target - target.mean()) ** 2)
        r2 = 1.0 - resid @ resid / ss_tot if ss_tot > 0 else 1.0
        out[name] = np.inf if r2 >= 1.0 else 1.0 / (1.0 - r2)
    return pd.Series(out, name="VIF")


def spatial_chow_test(
    y: np.ndarray,
    X: np.ndarray,
    groups: np.ndarray,
    w: W,
) -> dict:
    """구조 안정성 Chow 검정 (지역별 계수 차이) + 공간 자기상관 점검.

    H0: 모든 그룹의 회귀계수가 같다.
        F = [(SSR_pooled − Σ SSR_g) / (k(G−1))] / [Σ SSR_g / (n − kG)]

    고전적 F 검정은 오차가 독립이라고 가정한다. 그래서 w 로 그룹별 모형 잔차의
    Moran's I 를 함께 계산해, 유의하면 결과를 그대로 믿지 말라는 신호를 준다
    (그때는 spreg 의 regimes 모형을 쓰는 것이 맞다).

    Args:
        y: (n,) 종속변수
        X: (n, p) 설명변수 (상수항은 자동 추가)
        groups: (n,) 그룹 라벨

    Returns:
        {'F_stat', 'p_value', 'df_num', 'df_den', 'n_groups',
         'residual_moran_i', 'residual_moran_p'}
    """
    y = np.asarray(y, dtype=float).ravel()
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    groups = np.asarray(groups)
    n = len(y)
    if not (len(X) == len(groups) == n):
        raise ValueError("y, X, groups 의 길이가 다릅니다.")
    Xc = np.column_stack([np.ones(n), X])
    k = Xc.shape[1]
    labels = np.unique(groups)
    G = len(labels)
    if G < 2:
        raise ValueError("그룹이 2개 이상 필요합니다.")

    def ssr(Xm, ym):
        coef, *_ = np.linalg.lstsq(Xm, ym, rcond=None)
        r = ym - Xm @ coef
        return float(r @ r), r

    ssr_pooled, _ = ssr(Xc, y)
    ssr_groups = 0.0
    resid = np.empty(n)
    for g in labels:
        m = groups == g
        if m.sum() <= k:
            raise ValueError(f"그룹 {g!r} 의 관측 수가 모수 수({k})보다 많아야 합니다.")
        s_g, r_g = ssr(Xc[m], y[m])
        ssr_groups += s_g
        resid[m] = r_g
    df_num, df_den = k * (G - 1), n - k * G
    F = ((ssr_pooled - ssr_groups) / df_num) / (ssr_groups / df_den)
    moran = morans_i(resid, w, permutations=0)
    return {
        "F_stat": float(F),
        "p_value": float(stats.f.sf(F, df_num, df_den)),
        "df_num": int(df_num),
        "df_den": int(df_den),
        "n_groups": int(G),
        "residual_moran_i": moran.statistic,
        "residual_moran_p": moran.p_value,
    }
