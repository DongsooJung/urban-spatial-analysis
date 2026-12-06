"""
공간계량 모형 5종 통합 인터페이스

OLS / SLM / SEM / SDM / GWR을 단일 클래스로 다룰 수 있도록 설계.

모형 수식 요약:
    OLS : y = Xβ + ε
    SLM : y = ρWy + Xβ + ε               (spatial lag of y)
    SEM : y = Xβ + u, u = λWu + ε         (spatial error)
    SDM : y = ρWy + Xβ + WXθ + ε          (Durbin = Lag + spatial X)
    GWR : yᵢ = β₀(uᵢ,vᵢ) + Σₖβₖ(uᵢ,vᵢ)xᵢₖ + εᵢ  (local regression)

추정은 PySAL ``spreg``(ML)와 ``mgwr``(GWR)에 위임하고, 이 모듈은
(1) 입력 정합성 검사, (2) 표준 결과 컨테이너, (3) 모형 비교·효과 분해·
(4) 출판용 표를 담당한다. 계수 해석의 핵심은 :func:`impacts_decomposition` —
SLM/SDM에서 β는 한계효과가 아니다(LeSage & Pace 2009, ch.2).

References
----------
- Anselin, L. (1988). *Spatial Econometrics: Methods and Models*. Springer.
- LeSage, J. & Pace, R.K. (2009). *Introduction to Spatial Econometrics*. CRC.
- Fotheringham, A.S., Brunsdon, C. & Charlton, M. (2002). *GWR*.
"""
from __future__ import annotations

import contextlib
import io
import logging
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from libpysal.weights import W
from scipy import stats

from uspatial.diagnostics import LMTestResult, lm_diagnostics

logger = logging.getLogger(__name__)

ModelMethod = Literal["OLS", "SLM", "SEM", "SDM", "GWR"]
METHODS: tuple[ModelMethod, ...] = ("OLS", "SLM", "SEM", "SDM", "GWR")
CONSTANT = "CONSTANT"

MODEL_TITLES: dict[str, str] = {
    "OLS": "Ordinary Least Squares (OLS)",
    "SLM": "Spatial Lag Model (SLM, ML)",
    "SEM": "Spatial Error Model (SEM, ML)",
    "SDM": "Spatial Durbin Model (SDM, ML)",
    "GWR": "Geographically Weighted Regression (GWR)",
}


# ======================================================================
# helpers
# ======================================================================
def significance_stars(p_value: float) -> str:
    """관례적 유의성 표기: *** p<0.001, ** p<0.01, * p<0.05, . p<0.1."""
    if not np.isfinite(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    if p_value < 0.1:
        return "."
    return ""


def _scalar(value: Any) -> float:
    """spreg가 (1, 1) 배열로 돌려주는 스칼라(ρ, λ 등)를 float로 꺼낸다."""
    return float(np.asarray(value).ravel()[0])


def _numeric_series(df: pd.DataFrame, column: str, kind: str) -> np.ndarray:
    if column not in df.columns:
        raise ValueError(f"{kind} column not found: {column!r}")
    series = df[column]
    if not pd.api.types.is_numeric_dtype(series):
        raise ValueError(f"{kind} column {column!r} is not numeric (dtype={series.dtype})")
    array = series.to_numpy(dtype=float)
    if not np.all(np.isfinite(array)):
        missing = int(np.size(array) - np.isfinite(array).sum())
        raise ValueError(
            f"{kind} column {column!r} contains {missing} NaN/infinite value(s); "
            "drop or impute them before estimating"
        )
    return array


def _aligned_weights(df: pd.DataFrame, w: W | None) -> W | None:
    """W의 id 순서를 데이터프레임 행 순서에 맞춘다.

    spreg는 행 순서로 관측을 맞추므로, W와 df의 id 집합이 같고 순서만 다르면
    재정렬하고, 집합이 다르면 조용히 틀린 결과를 내지 않도록 예외를 던진다.
    """
    if w is None:
        return None
    if w.n != len(df):
        raise ValueError(f"weights have n={w.n} rows but the data has {len(df)} observations")
    order = list(w.id_order)
    index = list(df.index)
    if order == index:
        return w
    if set(order) == set(index):
        logger.info("reordering weights to match the data frame index")
        # libpysal 4.x에는 W.reorder가 없다(remap_ids는 in-place). 원본을 건드리지
        # 않도록 사전 순서를 바꾼 새 W를 만든다 — W는 공유 픽스처일 수 있다.
        reordered = W(
            {i: list(w.neighbors[i]) for i in index},
            {i: list(w.weights[i]) for i in index},
            index,
            silence_warnings=True,
        )
        reordered.transform = w.transform
        return reordered
    raise ValueError(
        "weights and data frame index do not contain the same ids; "
        "build W from the same GeoDataFrame (use_index=True) or reset the index"
    )


def _design(df: pd.DataFrame, x_cols: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """상수항을 포함한 설계행렬.

    spreg는 상수항이 없으면 스스로 추가하므로(check_constant) 항상 명시적으로
    넣고 이름을 CONSTANT로 고정한다 — 계수 이름과 결과 표가 어긋나지 않게 한다.
    """
    columns = [np.ones(len(df)), *(_numeric_series(df, name, "X") for name in x_cols)]
    return np.column_stack(columns), [CONSTANT, *x_cols]


@contextlib.contextmanager
def quiet_spreg():
    """spreg 추정기는 생성자에서 모형 이름을 stdout에 찍는다 — CLI 출력을 위해 막는다."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        yield


def _w_dense(w: W) -> np.ndarray:
    """W를 dense 배열로. 행 표준화가 아니면 경고한다(효과 분해의 통상 해석 전제)."""
    if getattr(w, "transform", "R") not in ("R", "r"):
        warnings.warn(
            "impacts are conventionally computed with row-standardized weights; "
            f"this W has transform={w.transform!r}",
            stacklevel=3,
        )
    matrix = np.asarray(w.full()[0], dtype=float)
    if matrix.shape != (w.n, w.n):
        raise ValueError("unexpected weight matrix shape")
    return matrix


# ======================================================================
# 결과 컨테이너
# ======================================================================
@dataclass
class SpatialResults:
    """공간계량 모형 추정 결과 표준 컨테이너."""

    method: ModelMethod
    coefficients: pd.Series
    std_errors: pd.Series
    p_values: pd.Series
    r2: float
    dependent: str = ""
    adj_r2: float | None = None
    pseudo_r2: float | None = None
    log_likelihood: float | None = None
    aic: float | None = None
    bic: float | None = None
    rho: float | None = None               # SLM/SDM
    rho_std_err: float | None = None
    lambda_: float | None = None           # SEM
    lambda_std_err: float | None = None
    theta: pd.Series | None = None         # SDM WX 계수
    residuals: np.ndarray | None = None
    fitted_values: np.ndarray | None = None
    sigma2: float | None = None
    n: int = 0
    k: int = 0
    weights: Any = field(default=None, repr=False)      # libpysal W
    local: pd.DataFrame | None = field(default=None, repr=False)  # GWR 국지계수
    raw_result: Any = field(default=None, repr=False)   # 원본 spreg/mgwr 객체

    @property
    def local_params(self) -> pd.DataFrame | None:
        """GWR 국지계수 행렬 (``local`` 의 별칭 — 기존 분석 스크립트·시각화 호환)."""
        return self.local

    # ------------------------------------------------------------------
    def summary(self) -> str:
        """가독성 있는 요약 문자열 (콘솔·로그용)."""
        lines = ["=" * 78, f"{MODEL_TITLES.get(self.method, self.method)}"]
        if self.dependent:
            lines.append(f"Dependent variable: {self.dependent}")
        fit = [f"N = {self.n}", f"k = {self.k}"]
        if self.pseudo_r2 is not None:
            # ML 모형은 OLS식 R² 대신 pseudo R²(Squared correlation)를 보고한다.
            fit.append(f"pseudo R2 = {self.pseudo_r2:.4f}")
        elif np.isfinite(self.r2):
            fit.append(f"R2 = {self.r2:.4f}")
        if self.adj_r2 is not None:
            fit.append(f"adj. R2 = {self.adj_r2:.4f}")
        for label, value in (("log L", self.log_likelihood), ("AIC", self.aic), ("BIC", self.bic)):
            if value is not None:
                fit.append(f"{label} = {value:.3f}")
        lines.append("  ".join(fit))
        if self.rho is not None:
            part = f"Spatial lag  rho = {self.rho:.4f}"
            if self.rho_std_err is not None:
                z = self.rho / self.rho_std_err
                part += (
                    f" (SE {self.rho_std_err:.4f}, z = {z:.2f}, "
                    f"p = {2 * stats.norm.sf(abs(z)):.3f})"
                )
            lines.append(part)
        if self.lambda_ is not None:
            part = f"Spatial error  lambda = {self.lambda_:.4f}"
            if self.lambda_std_err is not None:
                z = self.lambda_ / self.lambda_std_err
                part += (
                    f" (SE {self.lambda_std_err:.4f}, z = {z:.2f}, "
                    f"p = {2 * stats.norm.sf(abs(z)):.3f})"
                )
            lines.append(part)
        lines.append("-" * 78)
        lines.append(f"{'Variable':<18}{'Coef.':>12}{'Std.Err.':>12}{'z / t':>10}{'P>|z|':>10}  ")
        for name in self.coefficients.index:
            coef = self.coefficients[name]
            se = self.std_errors.get(name, float("nan"))
            p = self.p_values.get(name, float("nan"))
            stat = coef / se if se and np.isfinite(se) else float("nan")
            lines.append(
                f"{name:<18}{coef:>12.4f}{se:>12.4f}{stat:>10.3f}{p:>10.3f}  "
                f"{significance_stars(p)}"
            )
        if CONSTANT in self.coefficients.index:
            lines.append("-" * 78)
            lines.append("Note: CONSTANT is the model intercept.")
        lines.append("=" * 78)
        return "\n".join(lines)

    def to_frame(self) -> pd.DataFrame:
        """계수 테이블 DataFrame (coef / std_err / z / p / stars)."""
        stat = self.coefficients / self.std_errors.replace(0.0, np.nan)
        frame = pd.DataFrame(
            {
                "coefficient": self.coefficients,
                "std_err": self.std_errors,
                "z_stat": stat,
                "p_value": self.p_values,
            }
        )
        frame["stars"] = [significance_stars(p) for p in frame["p_value"]]
        frame.attrs["method"] = self.method
        frame.attrs["dependent"] = self.dependent
        return frame

    def __str__(self) -> str:  # pragma: no cover - 편의
        return self.summary()


# ======================================================================
# 메인 클래스
# ======================================================================
class SpatialModel:
    """
    공간계량 모형 통합 인터페이스.

    Example:
        >>> from uspatial import SpatialModel, build_weights
        >>> w = build_weights(columbus_gdf, method="queen")
        >>> model = SpatialModel(
        ...     df=columbus_gdf,
        ...     y="CRIME",
        ...     X=["INC", "HOVAL"],
        ...     w=w,
        ...     method="SEM",
        ... )
        >>> res = model.fit()
        >>> print(res.summary())
    """

    def __init__(
        self,
        df: pd.DataFrame,
        y: str,
        X: Sequence[str],
        w: W | None = None,
        method: ModelMethod = "OLS",
        coords: np.ndarray | None = None,
    ):
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}; choose one of {METHODS}")
        if not X:
            raise ValueError("at least one X column is required")
        if y in X:
            raise ValueError("the dependent variable cannot also be a regressor")
        self.df = df
        self.y_col = y
        self.X_cols = list(X)
        self.w = w
        self.method = method
        self.coords = None if coords is None else np.asarray(coords, dtype=float)
        self._validate()

    # ------------------------------------------------------------------
    def fit(self) -> SpatialResults:
        """Estimate the specified spatial model."""
        fitters = {
            "OLS": self._fit_ols,
            "SLM": self._fit_slm,
            "SEM": self._fit_sem,
            "SDM": self._fit_sdm,
            "GWR": self._fit_gwr,
        }
        if self.method not in fitters:
            raise ValueError(
                f"unknown method {self.method!r}; expected one of {sorted(fitters)}"
            )
        return fitters[self.method]()

    # ------------------------------------------------------------------
    def _fit_ols(self) -> SpatialResults:
        """spreg.OLS + 공간 진단(spat_diag=True)."""
        from spreg import OLS

        y = _numeric_series(self.df, self.y_col, "y")
        x, names = _design(self.df, self.X_cols)
        with quiet_spreg():
            raw = OLS(
                y,
                x,
                w=self.w,
                spat_diag=self.w is not None,
                name_y=self.y_col,
                name_x=names,
            )
        coef = np.asarray(raw.betas, dtype=float).ravel()
        se = np.asarray(raw.std_err, dtype=float).ravel()
        p_values = 2 * stats.t.sf(np.abs(coef / se), df=max(len(y) - len(names), 1))
        return SpatialResults(
            method="OLS",
            coefficients=pd.Series(coef, index=names),
            std_errors=pd.Series(se, index=names),
            p_values=pd.Series(p_values, index=names),
            r2=float(raw.r2),
            dependent=self.y_col,
            adj_r2=float(getattr(raw, "ar2", np.nan)),
            log_likelihood=float(raw.logll),
            aic=float(raw.aic),
            bic=float(raw.schwarz),
            residuals=np.asarray(raw.u, dtype=float).ravel(),
            fitted_values=np.asarray(raw.predy, dtype=float).ravel(),
            sigma2=_scalar(raw.sig2),
            n=int(raw.n),
            k=len(names),
            weights=self.w,
            raw_result=raw,
        )

    # ------------------------------------------------------------------
    def _ml_fit(self, y: np.ndarray, x: np.ndarray, names: list[str], method: ModelMethod):
        """ML_Lag / ML_Error 공통 경로."""
        from spreg import ML_Error, ML_Lag

        estimator = ML_Lag if method in ("SLM", "SDM") else ML_Error
        with quiet_spreg():
            return estimator(y, x, w=self.w, name_y=self.y_col, name_x=names)

    def _pack_ml(
        self,
        raw: Any,
        names: list[str],
        method: ModelMethod,
        theta: pd.Series | None = None,
    ) -> SpatialResults:
        coef_all = np.asarray(raw.betas, dtype=float).ravel()
        se_all = np.asarray(raw.std_err, dtype=float).ravel()
        coef = coef_all[: len(names)]
        se = se_all[: len(names)]
        p_values = 2 * stats.norm.sf(np.abs(coef / se))
        rho = _scalar(raw.rho) if method in ("SLM", "SDM") else None
        lam = _scalar(raw.lam) if method == "SEM" else None
        return SpatialResults(
            method=method,
            coefficients=pd.Series(coef, index=names),
            std_errors=pd.Series(se, index=names),
            p_values=pd.Series(p_values, index=names),
            r2=float(getattr(raw, "pr2", float("nan"))),
            dependent=self.y_col,
            pseudo_r2=float(getattr(raw, "pr2", float("nan"))),
            log_likelihood=float(raw.logll),
            aic=float(raw.aic),
            bic=float(raw.schwarz),
            rho=rho,
            rho_std_err=float(se_all[len(names)]) if rho is not None else None,
            lambda_=lam,
            lambda_std_err=float(se_all[len(names)]) if lam is not None else None,
            theta=theta,
            residuals=np.asarray(raw.u, dtype=float).ravel(),
            fitted_values=(
                np.asarray(raw.predy, dtype=float).ravel()
                if getattr(raw, "predy", None) is not None
                else None
            ),
            sigma2=_scalar(getattr(raw, "sig2", np.nan)),
            n=int(raw.n),
            k=len(names),
            weights=self.w,
            raw_result=raw,
        )

    # ------------------------------------------------------------------
    def _fit_slm(self) -> SpatialResults:
        """spreg.ML_Lag (Maximum Likelihood)."""
        y = _numeric_series(self.df, self.y_col, "y")
        x, names = _design(self.df, self.X_cols)
        raw = self._ml_fit(y, x, names, "SLM")
        return self._pack_ml(raw, names, "SLM")

    def _fit_sem(self) -> SpatialResults:
        """spreg.ML_Error (Maximum Likelihood)."""
        y = _numeric_series(self.df, self.y_col, "y")
        x, names = _design(self.df, self.X_cols)
        raw = self._ml_fit(y, x, names, "SEM")
        return self._pack_ml(raw, names, "SEM")

    def _fit_sdm(self) -> SpatialResults:
        """
        Spatial Durbin Model.

        Implementation: WX = W @ X (상수항 제외)를 X에 붙여 ML_Lag로 추정.
        계수 β는 직접효과가 아니며 :func:`impacts_decomposition`으로 분해한다.
        """
        from spreg import ML_Lag

        y = _numeric_series(self.df, self.y_col, "y")
        x_plain = np.column_stack([_numeric_series(self.df, name, "X") for name in self.X_cols])
        wx = np.asarray(self.w.sparse.dot(x_plain), dtype=float)
        wx_names = [f"W_{name}" for name in self.X_cols]

        columns: list[np.ndarray] = [np.ones((len(y), 1)), x_plain, wx]
        names: list[str] = [CONSTANT, *self.X_cols, *wx_names]
        design = np.column_stack(columns)

        with quiet_spreg():
            raw = ML_Lag(y, design, w=self.w, name_y=self.y_col, name_x=names)
        theta = pd.Series(
            np.asarray(raw.betas, dtype=float).ravel()[
                len(names) - len(wx_names) : len(names)
            ],
            index=wx_names,
        )
        return self._pack_ml(raw, names, "SDM", theta=theta)

    # ------------------------------------------------------------------
    def _fit_gwr(self) -> SpatialResults:
        """mgwr.gwr.GWR — 국지적 회귀 (adaptive bisquare, AICc 대역폭)."""
        coords = self._gwr_coords()  # 입력 오류는 의존성 오류보다 먼저 알린다
        try:
            from mgwr.gwr import GWR
            from mgwr.sel_bw import Sel_BW
        except ImportError as exc:  # pragma: no cover - 선택 의존성
            raise ImportError(
                "GWR requires the optional dependency 'mgwr' (pip install 'uspatial[gwr]')"
            ) from exc

        y = _numeric_series(self.df, self.y_col, "y").reshape(-1, 1)
        x_full, names_full = _design(self.df, self.X_cols)
        x, names = x_full[:, 1:], names_full[1:]  # mgwr는 자체 상수항을 넣는다
        bandwidth = Sel_BW(coords, y, x, kernel="bisquare", fixed=False).search(
            criterion="AICc"
        )
        raw = GWR(coords, y, x, bandwidth, kernel="bisquare", fixed=False, constant=True).fit()

        params = np.asarray(raw.params, dtype=float)
        t_values = np.asarray(raw.tvalues, dtype=float)
        local_names = [CONSTANT, *names] if params.shape[1] == len(names) + 1 else names
        local = pd.DataFrame(params, columns=local_names)
        with np.errstate(divide="ignore", invalid="ignore"):
            local_se = pd.DataFrame(np.abs(params / t_values), columns=local_names)
        mean_coef = local.mean()
        mean_se = local_se.mean().replace([np.inf, -np.inf], np.nan)
        p_values = pd.Series(
            2 * stats.norm.sf(np.abs(mean_coef / mean_se)), index=local_names
        )
        return SpatialResults(
            method="GWR",
            coefficients=mean_coef,
            std_errors=mean_se,
            p_values=p_values,
            r2=float(getattr(raw, "R2", float("nan"))),
            dependent=self.y_col,
            adj_r2=float(getattr(raw, "adj_R2", np.nan)),
            aic=float(getattr(raw, "aicc", getattr(raw, "aic", np.nan))),
            bic=float(getattr(raw, "bic", np.nan)),
            residuals=np.asarray(raw.resid_response, dtype=float).ravel(),
            fitted_values=(
                np.asarray(getattr(raw, "mu", None), dtype=float).ravel()
                if getattr(raw, "mu", None) is not None
                else None
            ),
            n=len(y),
            k=len(local_names),
            weights=self.w,
            local=local,
            raw_result=raw,
        )

    def _gwr_coords(self) -> np.ndarray:
        if self.coords is not None:
            coords = self.coords
        elif hasattr(self.df, "geometry"):
            geometry = self.df.geometry
            if set(geometry.geom_type.unique()) <= {"Point", "MultiPoint"}:
                coords = np.column_stack([geometry.x, geometry.y])
            else:
                points = geometry.representative_point()
                coords = np.column_stack([points.x, points.y])
        else:
            raise ValueError(
                "GWR needs coordinates: pass coords=[[x, y], ...] or a GeoDataFrame with geometry"
            )
        if coords.shape != (len(self.df), 2):
            raise ValueError("coords must have shape (n, 2)")
        if not np.all(np.isfinite(coords)):
            raise ValueError("coords contain NaN or infinite values")
        return coords

    # ------------------------------------------------------------------
    def _validate(self) -> None:
        """입력 검증 — 조용한 오답보다 빠른 실패."""
        n = len(self.df)
        if n < 4:
            raise ValueError(f"at least 4 observations are required (got {n})")
        y = _numeric_series(self.df, self.y_col, "y")
        missing = [c for c in self.X_cols if c not in self.df.columns]
        if missing:
            raise ValueError(f"X columns not found: {missing}")
        x, names = _design(self.df, self.X_cols)
        if np.linalg.matrix_rank(x) < x.shape[1]:
            warnings.warn(
                "design matrix is rank deficient (collinear regressors); "
                "coefficients are not identified",
                RuntimeWarning,
                stacklevel=2,
            )
        if self.method in ("SLM", "SEM", "SDM") and self.w is None:
            raise ValueError(f"method={self.method} requires a spatial weights matrix w")
        if self.w is not None:
            self.w = _aligned_weights(self.df, self.w)
        if np.ptp(y) == 0:
            raise ValueError("the dependent variable is constant; nothing to estimate")


# ======================================================================
# 모형 비교
# ======================================================================
def compare_models(results: Sequence[SpatialResults]) -> pd.DataFrame:
    """
    여러 모형의 적합도를 단일 DataFrame으로 비교.

    Returns:
        columns=['method', 'n', 'k', 'log_likelihood', 'aic', 'bic', 'r2',
                 'pseudo_r2', 'rho', 'lambda', 'delta_aic']

    Example:
        >>> df = compare_models([ols_res, slm_res, sem_res, sdm_res])
        >>> df.sort_values('aic').head()
    """
    if not results:
        raise ValueError("no results to compare")
    rows = [
        {
            "method": r.method,
            "n": r.n,
            "k": r.k,
            "log_likelihood": r.log_likelihood,
            "aic": r.aic,
            "bic": r.bic,
            "r2": r.r2,
            "pseudo_r2": r.pseudo_r2,
            "rho": r.rho,
            "lambda": r.lambda_,
        }
        for r in results
    ]
    frame = pd.DataFrame(rows).set_index("method")
    aic = frame["aic"].astype(float)
    frame["delta_aic"] = aic - aic.min()
    return frame


# ======================================================================
# 직접·간접·총 효과 분해
# ======================================================================
def impacts_decomposition(
    result: SpatialResults,
    w: W | None = None,
    draws: int = 0,
    seed: int = 0,
    include_constant: bool = False,
) -> pd.DataFrame:
    """
    SLM/SDM의 Direct / Indirect / Total Effect 분해.

    LeSage & Pace (2009): SLM의 β는 직접 해석 불가.
    실제 한계효과는 S_r(W) = (I - ρW)⁻¹ (Iβ_r + Wθ_r) 이며,
    대각 평균 = Direct, (행합 평균 - Direct) = Indirect, 합 = Total 이다.

    Args:
        result: SLM 또는 SDM 추정 결과
        w: 사용할 W. None이면 결과에 저장된 W
        draws: 0보다 크면 β와 ρ의 점근분포에서 그 횟수만큼 추출해 표준오차를 계산
        seed: 시뮬레이션 재현용 시드
        include_constant: 상수항의 효과를 표에 포함할지

    Returns:
        DataFrame(index=variable, columns=direct/indirect/total[, *_se])

    Raises:
        ValueError: ρ가 없는 모형(OLS/SEM/GWR)이거나 W가 없는 경우
    """
    if result.rho is None:
        raise ValueError(
            f"impacts are only defined for models with a spatial lag (SLM/SDM), got {result.method}"
        )
    weights = w if w is not None else result.weights
    if weights is None:
        raise ValueError("a spatial weights matrix is required to decompose impacts")
    rho = float(result.rho)
    if abs(rho) >= 1:
        raise ValueError(f"rho={rho} is outside (-1, 1); impacts are undefined")

    matrix_w = _w_dense(weights)
    n = matrix_w.shape[0]
    identity = np.eye(n)

    beta = result.coefficients.to_numpy(dtype=float)
    names = list(result.coefficients.index)
    theta = np.zeros_like(beta)
    if result.theta is not None:
        theta = np.array(
            [float(result.theta.get(f"W_{name}", 0.0)) for name in names], dtype=float
        )
    keep = [
        i for i, name in enumerate(names) if include_constant or name != CONSTANT
    ]

    def _effects(rho_value: float, beta_value: np.ndarray, theta_value: np.ndarray) -> np.ndarray:
        inverse = np.linalg.inv(identity - rho_value * matrix_w)
        effects = np.empty((len(names), 3), dtype=float)
        for row, i in enumerate(range(len(names))):
            s_r = inverse * beta_value[i] + (inverse @ matrix_w) * theta_value[i]
            direct = float(np.trace(s_r) / n)
            total = float(s_r.sum() / n)
            effects[row] = (direct, total - direct, total)
        return effects

    point = _effects(rho, beta, theta)

    table = pd.DataFrame(
        point[keep],
        index=[names[i] for i in keep],
        columns=["direct", "indirect", "total"],
    )

    if draws > 0:
        rng = np.random.default_rng(seed)
        se_beta = result.std_errors.to_numpy(dtype=float)
        se_rho = result.rho_std_err
        if se_rho is None:
            raise ValueError("rho standard error is required for simulation-based SEs")
        samples = np.empty((draws, len(keep), 3), dtype=float)
        for draw in range(draws):
            rho_draw = float(np.clip(rng.normal(rho, se_rho), -0.999, 0.999))
            beta_draw = rng.normal(beta, np.where(np.isfinite(se_beta), se_beta, 0.0))
            samples[draw] = _effects(rho_draw, beta_draw, theta)[keep]
        table["direct_se"] = samples[:, :, 0].std(axis=0, ddof=1)
        table["indirect_se"] = samples[:, :, 1].std(axis=0, ddof=1)
        table["total_se"] = samples[:, :, 2].std(axis=0, ddof=1)

    table.attrs["rho"] = rho
    table.attrs["draws"] = draws
    return table


# ======================================================================
# 모형 선택 (진단 → 추정)
# ======================================================================
@dataclass
class SelectionResult:
    """LM 진단으로 고른 모형과 그 근거."""

    ols: SpatialResults
    diagnostics: LMTestResult
    recommendation: str

    def summary(self) -> str:
        lines = [self.ols.summary(), "", "Model selection (Anselin & Florax rule):"]
        lines.append(f"  {self.diagnostics.rule}")
        if self.diagnostics.sdm_supported:
            lines.append(
                "  Note: LM-WX is significant; consider SDM as a robustness check "
                "(lag + spatially lagged X)."
            )
        lines.append(f"  Recommended model: {self.recommendation}")
        return "\n".join(lines)

    def fit(self, df: pd.DataFrame, y: str, X: Sequence[str], w: W, **kwargs) -> SpatialResults:
        """추천 모형을 실제로 추정한다."""
        if self.recommendation == "OLS":
            return self.ols
        return SpatialModel(df=df, y=y, X=X, w=w, method=self.recommendation, **kwargs).fit()


def select_model(
    df: pd.DataFrame,
    y: str,
    X: Sequence[str],
    w: W,
    alpha: float = 0.05,
    include_sdm: bool = False,
) -> SelectionResult:
    """
    OLS 추정 → LM 진단 → 추천 모형까지 한 번에 수행.

    Example:
        >>> sel = select_model(gdf, "CRIME", ["INC", "HOVAL"], w)
        >>> print(sel.summary())
        >>> sem = sel.fit(gdf, "CRIME", ["INC", "HOVAL"], w)
    """
    ols = SpatialModel(df=df, y=y, X=X, w=w, method="OLS").fit()
    diagnostics = lm_diagnostics(ols.raw_result, w=w, alpha=alpha, include_sdm=include_sdm)
    return SelectionResult(
        ols=ols, diagnostics=diagnostics, recommendation=diagnostics.recommendation
    )
