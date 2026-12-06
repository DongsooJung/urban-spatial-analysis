"""
공간계량 분석용 시각화 모듈 (geopandas·matplotlib).

제공 함수:
    - plot_choropleth          : 변수 단계구분도
    - plot_moran_scatter        : Moran 산점도
    - plot_lisa_cluster         : LISA 클러스터 맵
    - plot_weights_connectivity : W 행렬 연결 구조
    - plot_gwr_coefficients     : GWR 국지 계수 맵
    - plot_residual_map         : 잔차 공간 패턴
"""
from __future__ import annotations

import logging

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from libpysal.weights import W

logger = logging.getLogger(__name__)

# Brand palette
COLORS = {
    "navy": "#1B3A5C",
    "gold": "#D4AF37",
    "mint": "#4ecca3",
    "red": "#e74c3c",
    "blue": "#3498db",
    "orange": "#f39c12",
    "gray": "#95a5a6",
}

# LISA 표준 색상 (splot 기본)
LISA_COLORS = {
    "HH": "#d7191c",   # 진빨강
    "LL": "#2c7bb6",   # 진파랑
    "HL": "#fdae61",   # 주황
    "LH": "#abd9e9",   # 하늘
    "NS": "#cccccc",   # 회색 (비유의)
}


def _axes(ax, figsize=(8, 7)):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def plot_choropleth(
    gdf: gpd.GeoDataFrame,
    column: str,
    scheme: str = "Quantiles",
    k: int = 5,
    cmap: str = "YlOrRd",
    ax=None,
    title: str | None = None,
) -> plt.Axes:
    """
    단계구분도.

    Args:
        gdf: 폴리곤 GeoDataFrame
        column: 매핑할 컬럼명
        scheme: 'Quantiles' | 'EqualInterval' | 'NaturalBreaks' | 'FisherJenks' (mapclassify)
        k: 계급 수
    """
    if column not in gdf.columns:
        raise ValueError(f"컬럼 없음: {column}")
    ax = _axes(ax)
    gdf.plot(column=column, scheme=scheme, k=k, cmap=cmap, legend=True, ax=ax,
             edgecolor="white", linewidth=0.4,
             legend_kwds={"loc": "lower left", "fontsize": 8})
    ax.set_title(title or f"{column} ({scheme}, k={k})")
    ax.set_axis_off()
    return ax


def plot_moran_scatter(
    values: np.ndarray,
    w: W,
    ax=None,
    title: str | None = None,
) -> plt.Axes:
    """
    Moran 산점도.

    x축: 표준화된 값 z, y축: 공간지연 Wz. 회귀선 기울기 = Moran's I (행표준화 W).

    4분면:
        Q1 (HH): +z, +Wz → 핫스팟
        Q2 (LH): -z, +Wz → 음의 아웃라이어
        Q3 (LL): -z, -Wz → 콜드스팟
        Q4 (HL): +z, -Wz → 양의 아웃라이어
    """
    values = np.asarray(values, dtype=float).ravel()
    if len(values) != w.n:
        raise ValueError("values 길이와 w 관측 수가 다릅니다.")
    z = (values - values.mean()) / values.std()
    wz = w.sparse @ z
    slope = float(z @ wz / (z @ z))
    ax = _axes(ax, figsize=(6, 6))
    ax.scatter(z, wz, s=25, color=COLORS["navy"], alpha=0.8, edgecolor="white")
    xs = np.array([z.min(), z.max()])
    ax.plot(xs, slope * xs, color=COLORS["red"], lw=2, label=f"기울기 = {slope:.3f}")
    ax.axhline(0, color=COLORS["gray"], lw=0.8)
    ax.axvline(0, color=COLORS["gray"], lw=0.8)
    for txt, (x, y) in {"HH": (0.95, 0.95), "LH": (0.05, 0.95), "LL": (0.05, 0.05),
                        "HL": (0.95, 0.05)}.items():
        ax.text(x, y, txt, transform=ax.transAxes, ha="center", va="center",
                color=LISA_COLORS[txt], fontweight="bold")
    ax.set_xlabel("z (표준화 값)")
    ax.set_ylabel("Wz (공간지연)")
    ax.set_title(title or "Moran 산점도")
    ax.legend(loc="lower right")
    return ax


def plot_lisa_cluster(
    gdf: gpd.GeoDataFrame,
    lisa_result,
    ax=None,
    title: str | None = None,
) -> plt.Axes:
    """
    LISA 클러스터 맵.

    Args:
        gdf: 분석 대상 GeoDataFrame
        lisa_result: diagnostics.local_moran() 결과
    """
    labels = np.asarray(lisa_result.cluster_labels)
    if len(labels) != len(gdf):
        raise ValueError("lisa_result 와 gdf 의 관측 수가 다릅니다.")
    ax = _axes(ax)
    colors = [LISA_COLORS[c] for c in labels]
    gdf.plot(color=colors, ax=ax, edgecolor="white", linewidth=0.4)
    from matplotlib.patches import Patch
    present = [c for c in ["HH", "LL", "HL", "LH", "NS"] if c in set(labels)]
    counts = pd.Series(labels).value_counts()
    ax.legend(handles=[Patch(color=LISA_COLORS[c], label=f"{c} ({counts[c]})") for c in present],
              loc="upper right", fontsize=8)
    ax.set_title(title or "LISA 클러스터")
    ax.set_axis_off()
    return ax


def plot_weights_connectivity(
    gdf: gpd.GeoDataFrame,
    w: W,
    ax=None,
    edge_alpha: float = 0.3,
    edge_color: str | None = None,
) -> plt.Axes:
    """W 행렬의 연결 구조 시각화 (중심점 사이 이웃 엣지)."""
    import warnings

    from matplotlib.collections import LineCollection

    if w.n != len(gdf):
        raise ValueError("w 관측 수와 gdf 행 수가 다릅니다.")
    ax = _axes(ax)
    gdf.plot(ax=ax, color="#f4f4f4", edgecolor=COLORS["gray"], linewidth=0.4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        cent = gdf.geometry.centroid
    pos = {idx: (pt.x, pt.y) for idx, pt in zip(w.id_order, cent, strict=False)}
    segments = [(pos[i], pos[j]) for i in w.id_order for j in w.neighbors[i] if i < j or
                i not in w.neighbors.get(j, [])]
    ax.add_collection(LineCollection(segments, colors=edge_color or COLORS["navy"],
                                     alpha=edge_alpha, linewidths=0.8))
    ax.scatter([p[0] for p in pos.values()], [p[1] for p in pos.values()], s=6,
               color=COLORS["red"], zorder=3)
    ax.set_title(f"공간가중행렬 연결 ({len(segments)}개 연결)")
    ax.set_axis_off()
    return ax


def plot_gwr_coefficients(
    gdf: gpd.GeoDataFrame,
    gwr_result,
    variable: str,
    cmap: str = "RdBu_r",
    ax=None,
) -> plt.Axes:
    """GWR 국지 계수 지도 (0을 중심으로 대칭 색상)."""
    local = getattr(gwr_result, "local_params", None)
    if local is None:
        raise ValueError("method='GWR' 로 추정한 SpatialResults 가 필요합니다.")
    if variable not in local.columns:
        raise ValueError(f"GWR 계수에 없는 변수: {variable} (가능: {list(local.columns)})")
    vals = local[variable].to_numpy()
    lim = float(np.max(np.abs(vals)))
    ax = _axes(ax)
    gdf.assign(_beta=vals).plot(column="_beta", cmap=cmap, vmin=-lim, vmax=lim, legend=True,
                                ax=ax, edgecolor="white", linewidth=0.4)
    ax.set_title(f"GWR 국지 계수: {variable}")
    ax.set_axis_off()
    return ax


def plot_residual_map(
    gdf: gpd.GeoDataFrame,
    residuals: np.ndarray,
    title: str = "Model Residuals",
    ax=None,
) -> plt.Axes:
    """
    모형 잔차의 공간 분포.

    공간 패턴이 보이면 → SLM/SEM 추가 적용 필요 신호.
    """
    residuals = np.asarray(residuals, dtype=float).ravel()
    if len(residuals) != len(gdf):
        raise ValueError("residuals 길이와 gdf 행 수가 다릅니다.")
    lim = float(np.max(np.abs(residuals)))
    ax = _axes(ax)
    gdf.assign(_resid=residuals).plot(column="_resid", cmap="RdBu_r", vmin=-lim, vmax=lim,
                                      legend=True, ax=ax, edgecolor="white", linewidth=0.4)
    ax.set_title(title)
    ax.set_axis_off()
    return ax


def plot_model_comparison(comparison_df: pd.DataFrame) -> plt.Figure:
    """
    여러 모형의 R²/AIC/BIC 비교 막대그래프 (3-panel). AIC·BIC 는 낮을수록 좋다.

    Args:
        comparison_df: compare_models()의 반환 DataFrame ('method' 는 열 또는 인덱스)
    """
    if "method" not in comparison_df.columns and comparison_df.index.name == "method":
        comparison_df = comparison_df.reset_index()
    needed = {"method", "r2", "aic", "bic"}
    if not needed <= set(comparison_df.columns):
        raise ValueError(f"comparison_df 에 {sorted(needed)} 열이 필요합니다.")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    palette = [COLORS["navy"], COLORS["gold"], COLORS["mint"], COLORS["blue"], COLORS["orange"]]
    for ax, metric, best in zip(axes, ["r2", "aic", "bic"], [max, min, min], strict=False):
        vals = comparison_df[metric].astype(float)
        bars = ax.bar(comparison_df["method"], vals,
                      color=[palette[i % len(palette)] for i in range(len(vals))])
        if vals.notna().any():
            b = int(np.nanargmax(vals) if best is max else np.nanargmin(vals))
            bars[b].set_edgecolor(COLORS["red"])
            bars[b].set_linewidth(2.5)
            lo, hi = np.nanmin(vals), np.nanmax(vals)
            pad = (hi - lo) * 0.3 or abs(hi) * 0.05 or 1.0
            ax.set_ylim(lo - pad if metric != "r2" else 0, hi + pad * 0.5)
        ax.set_title({"r2": "R² (높을수록 좋음)", "aic": "AIC (낮을수록 좋음)",
                      "bic": "BIC (낮을수록 좋음)"}[metric])
    fig.tight_layout()
    return fig
