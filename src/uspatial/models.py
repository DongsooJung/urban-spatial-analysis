"""
공간계량 모형 5종 통합 인터페이스

OLS / SLM / SEM / SDM / GWR을 단일 클래스로 다룰 수 있도록 설계.

모형 수식 요약:
    OLS : y = Xβ + ε
    SLM : y = ρWy + Xβ + ε               (spatial lag of y)
    SEM : y = Xβ + u, u = λWu + ε         (spatial error)
    SDM : y = ρWy + Xβ + WXθ + ε          (Durbin = Lag + spatial X)
    GWR : yᵢ = β₀(uᵢ,vᵢ) + Σₖβₖ(uᵢ,vᵢ)xᵢₖ + εᵢ  (local regression)
"""
from __future__ import annotations

import contextlib
import io
import logging
import warnings
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import geopandas as gpd
import numpy as np
import pandas as pd
from libpysal.weights import W

logger = logging.getLogger(__name__)

ModelMethod = Literal["OLS", "SLM", "SEM", "SDM", "GWR"]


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
    adj_r2: Optional[float] = None
    log_likelihood: Optional[float] = None
    aic: Optional[float] = None
    bic: Optional[float] = None
    rho: Optional[float] = None               # SLM/SDM
    lambda_: Optional[float] = None           # SEM
    theta: Optional[pd.Series] = None         # SDM WX 계수
    residuals: Optional[np.ndarray] = None
    fitted_values: Optional[np.ndarray] = None
    n: int = 0
    k: int = 0
    raw_result: Any = field(default=None, repr=False)  # 원본 spreg/mgwr 객체
    w: Optional[W] = field(default=None, repr=False)
    local_params: Optional[pd.DataFrame] = field(default=None, repr=False)  # GWR

    def to_frame(self) -> pd.DataFrame:
        """계수 테이블 (coef, std_err, z, p). SDM 의 WX 계수(theta)도 포함한다."""
        table = pd.DataFrame({
            "coef": self.coefficients,
            "std_err": self.std_errors,
            "p": self.p_values,
        })
        with np.errstate(divide="ignore", invalid="ignore"):
            table.insert(2, "z", table["coef"] / table["std_err"])
        table.index.name = "variable"
        return table

    def summary(self) -> str:
        """가독성 있는 요약 문자열."""
        r2_name = "R²" if self.method in ("OLS", "GWR") else "pseudo R²"
        lines = [f"=== {self.method} ===", f"N = {self.n}, k = {self.k}",
                 f"{r2_name} = {self.r2:.4f}"]
        if self.adj_r2 is not None:
            lines[-1] += f"  (adj. {self.adj_r2:.4f})"
        fit = []
        if self.log_likelihood is not None:
            fit.append(f"logL = {self.log_likelihood:.3f}")
        if self.aic is not None:
            fit.append(f"AIC = {self.aic:.3f}")
        if self.bic is not None:
            fit.append(f"BIC = {self.bic:.3f}")
        if fit:
            lines.append("  ".join(fit))
        if self.rho is not None:
            lines.append(f"rho (공간시차) = {self.rho:.4f}")
        if self.lambda_ is not None:
            lines.append(f"lambda (공간오차) = {self.lambda_:.4f}")
        if self.method == "GWR":
            lines.append("계수는 국지 추정치의 중앙값입니다 (local_params 참고).")
        lines.append("")
        lines.append(f"{'variable':<16}{'coef':>12}{'std_err':>12}{'z':>9}{'p':>9}")
        for name, row in self.to_frame().iterrows():
            lines.append(f"{str(name):<16}{row['coef']:>12.4f}{row['std_err']:>12.4f}"
                         f"{row['z']:>9.3f}{row['p']:>9.4f}")
        return "\n".join(lines)


# ======================================================================
# 메인 클래스
# ======================================================================
class SpatialModel:
    """
    공간계량 모형 통합 인터페이스 (PySAL spreg·mgwr 래퍼).

    Example:
        >>> from uspatial import SpatialModel, build_weights, load_example
        >>> gdf = load_example("columbus")
        >>> w = build_weights(gdf, method="queen")
        >>> res = SpatialModel(gdf, y="CRIME", X=["INC", "HOVAL"], w=w, method="SLM").fit()
        >>> print(res.summary())
    """

    def __init__(
        self,
        df: gpd.GeoDataFrame | pd.DataFrame,
        y: str,
        X: list[str],
        w: Optional[W] = None,
        method: ModelMethod = "OLS",
        gwr_kernel: str = "bisquare",
        gwr_fixed: bool = False,
    ):
        self.df = df
        self.y_col = y
        self.X_cols = list(X)
        self.w = w
        self.method = method
        self.gwr_kernel = gwr_kernel
        self.gwr_fixed = gwr_fixed

        self._validate()

    # ------------------------------------------------------------------
    def fit(self) -> SpatialResults:
        """지정한 공간계량 모형을 추정한다."""
        fitters = {
            "OLS": self._fit_ols,
            "SLM": self._fit_slm,
            "SEM": self._fit_sem,
            "SDM": self._fit_sdm,
            "GWR": self._fit_gwr,
        }
        if self.method not in fitters:
            raise ValueError(f"Unknown method: {self.method}")
        # spreg 는 추정 중 모형 이름을 표준출력에 찍으므로 조용히 흡수한다.
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore", category=FutureWarning)
            # spreg 조건수 계산·최적화 내부의 수치 경고 (결과에는 영향 없음)
            warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"spreg\..*")
            warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"scipy\..*")
            return fitters[self.method]()

    # ------------------------------------------------------------------
    def _arrays(self) -> tuple[np.ndarray, np.ndarray]:
        y = self.df[[self.y_col]].to_numpy(dtype=float)
        X = self.df[self.X_cols].to_numpy(dtype=float)
        return y, X

    def _ml_method(self) -> str:
        return "full" if len(self.df) <= 1000 else "lu"

    @staticmethod
    def _series(values, names) -> pd.Series:
        return pd.Series(np.asarray(values, dtype=float).ravel(), index=names)

    def _fit_ols(self) -> SpatialResults:
        """spreg.OLS. w 가 있으면 LM 진단·잔차 Moran's I 를 함께 계산한다."""
        import spreg

        y, X = self._arrays()
        kw = dict(name_y=self.y_col, name_x=self.X_cols)
        if self.w is not None:
            kw.update(w=self.w, spat_diag=True, moran=True)
        res = spreg.OLS(y, X, **kw)
        names = list(res.name_x)
        return SpatialResults(
            method="OLS",
            coefficients=self._series(res.betas, names),
            std_errors=self._series(res.std_err, names),
            p_values=self._series([t[1] for t in res.t_stat], names),
            r2=float(res.r2),
            adj_r2=float(res.ar2),
            log_likelihood=float(res.logll),
            aic=float(res.aic),
            bic=float(res.schwarz),
            residuals=res.u.ravel(),
            fitted_values=res.predy.ravel(),
            n=int(res.n),
            k=int(res.k),
            raw_result=res,
            w=self.w,
        )

    def _from_ml(self, res, method: ModelMethod, spatial_name: str) -> SpatialResults:
        names = list(res.name_x)
        coef = self._series(res.betas, names)
        se = self._series(res.std_err, names)
        p = self._series([z[1] for z in res.z_stat], names)
        param = float(coef[spatial_name])
        keep = [n for n in names if n != spatial_name]
        resid = res.u.ravel()
        out = SpatialResults(
            method=method,
            coefficients=coef[keep],
            std_errors=se[keep],
            p_values=p[keep],
            r2=float(res.pr2),
            log_likelihood=float(res.logll),
            aic=float(res.aic),
            bic=float(res.schwarz),
            residuals=resid,
            fitted_values=res.predy.ravel(),
            n=int(res.n),
            k=int(res.k),
            raw_result=res,
            w=self.w,
        )
        if method == "SEM":
            out.lambda_ = param
        else:
            out.rho = param
        return out

    def _fit_slm(self) -> SpatialResults:
        """spreg.ML_Lag (최대우도)."""
        import spreg

        y, X = self._arrays()
        res = spreg.ML_Lag(y, X, w=self.w, method=self._ml_method(),
                           name_y=self.y_col, name_x=self.X_cols)
        return self._from_ml(res, "SLM", "W_" + self.y_col)

    def _fit_sem(self) -> SpatialResults:
        """spreg.ML_Error (최대우도)."""
        import spreg

        y, X = self._arrays()
        res = spreg.ML_Error(y, X, w=self.w, method=self._ml_method(),
                             name_y=self.y_col, name_x=self.X_cols)
        return self._from_ml(res, "SEM", "lambda")

    def _fit_sdm(self) -> SpatialResults:
        """Spatial Durbin Model: ML_Lag 에 WX 를 추가 (slx_lags=1)."""
        import spreg

        y, X = self._arrays()
        res = spreg.ML_Lag(y, X, w=self.w, slx_lags=1, method=self._ml_method(),
                           name_y=self.y_col, name_x=self.X_cols)
        out = self._from_ml(res, "SDM", "W_" + self.y_col)
        wx = [f"W_{c}" for c in self.X_cols]
        out.theta = out.coefficients[wx]
        return out

    def _fit_gwr(self) -> SpatialResults:
        """mgwr GWR — AICc 로 대역폭을 고른 국지 회귀 (중심점 좌표 사용)."""
        from mgwr.gwr import GWR
        from mgwr.sel_bw import Sel_BW

        y, X = self._arrays()
        coords = _coords(self.df)
        bw = Sel_BW(coords, y, X, kernel=self.gwr_kernel, fixed=self.gwr_fixed).search()
        res = GWR(coords, y, X, bw, kernel=self.gwr_kernel, fixed=self.gwr_fixed).fit()
        names = ["CONSTANT", *self.X_cols]
        local = pd.DataFrame(res.params, columns=names, index=self.df.index)
        local_se = pd.DataFrame(res.bse, columns=names, index=self.df.index)
        tvals = local / local_se
        # 다중검정 보정 임계 t (da Silva & Fotheringham 2016)
        crit = float(res.critical_tval())
        sig_share = (tvals.abs() > crit).mean()
        out = SpatialResults(
            method="GWR",
            coefficients=local.median(),
            std_errors=local_se.median(),
            p_values=pd.Series(np.nan, index=names),
            r2=float(res.R2),
            adj_r2=float(res.adj_R2),
            log_likelihood=float(res.llf),
            aic=float(res.aicc),
            bic=float(res.bic),
            residuals=res.resid_response.ravel(),
            fitted_values=res.predy.ravel(),
            n=int(res.n),
            k=int(res.k),
            raw_result=res,
            w=self.w,
            local_params=local,
        )
        out.raw_result.bandwidth = bw
        out.raw_result.share_significant = sig_share
        return out

    def _validate(self) -> None:
        """입력 검증."""
        if self.y_col not in self.df.columns:
            raise ValueError(f"y 컬럼 없음: {self.y_col}")
        missing = [c for c in self.X_cols if c not in self.df.columns]
        if missing:
            raise ValueError(f"X 컬럼 누락: {missing}")
        if self.method in ("SLM", "SEM", "SDM") and self.w is None:
            raise ValueError(f"method={self.method}에는 w가 필요합니다")
        if self.method == "GWR" and not isinstance(self.df, gpd.GeoDataFrame):
            raise ValueError("method=GWR 에는 geometry 가 있는 GeoDataFrame 이 필요합니다")
        if self.w is not None and self.w.n != len(self.df):
            raise ValueError(
                f"w 의 관측 수({self.w.n})와 데이터 행 수({len(self.df)})가 다릅니다")
        if self.w is not None:
            _check_alignment(self.w, self.df)
        if self.df[[self.y_col, *self.X_cols]].isna().to_numpy().any():
            raise ValueError("y·X 에 결측치가 있습니다")


def _check_alignment(w: W, df: pd.DataFrame) -> None:
    """w 의 관측 순서(id_order)와 데이터 행 순서가 같은지 확인한다.

    w 를 만든 뒤 데이터를 정렬하면 길이는 같아도 y·X 와 이웃 관계가 어긋나
    추정이 조용히 틀어진다. id 가 데이터 인덱스와 같은 집합이면 순서까지 검사한다.
    (id 가 인덱스와 다른 체계면 순서를 알 수 없으므로 검사하지 않는다.)
    """
    ids = list(w.id_order)
    index = list(df.index)
    if ids == index:
        return
    try:
        same_set = set(ids) == set(index)
    except TypeError:
        return
    if same_set:
        raise ValueError(
            "w 의 관측 순서(id_order)와 데이터 행 순서가 다릅니다. w 를 만든 뒤 데이터를 "
            "정렬·재배열했다면 df.loc[w.id_order] 로 맞추거나 w 를 다시 만드세요.")


def _coords(gdf: gpd.GeoDataFrame) -> np.ndarray:
    geom = gdf.geometry
    if not set(geom.geom_type.unique()) <= {"Point"}:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            geom = geom.centroid
    return np.column_stack([geom.x.to_numpy(), geom.y.to_numpy()])


# ======================================================================
# 모형 비교
# ======================================================================
def compare_models(results: list[SpatialResults]) -> pd.DataFrame:
    """
    여러 모형의 적합도를 단일 DataFrame으로 비교.

    Returns:
        columns=['method', 'n', 'k', 'log_L', 'aic', 'bic', 'r2', 'rho', 'lambda']

    주의: GWR 의 aic 열은 AICc 다.

    Example:
        >>> df = compare_models([ols_res, slm_res, sem_res, sdm_res])
        >>> df.sort_values('aic').head()
    """
    rows = [{
        "method": r.method, "n": r.n, "k": r.k, "log_L": r.log_likelihood,
        "aic": r.aic, "bic": r.bic, "r2": r.r2, "rho": r.rho, "lambda": r.lambda_,
    } for r in results]
    return pd.DataFrame(rows, columns=["method", "n", "k", "log_L", "aic", "bic", "r2",
                                       "rho", "lambda"])


def impacts_decomposition(
    slm_result: SpatialResults,
    n_simulations: int = 0,
    seed: int = 0,
) -> pd.DataFrame:
    """
    SLM/SDM의 Direct / Indirect / Total Effect 분해 (LeSage & Pace 2009).

    SLM 의 β 는 한계효과가 아니다. 변수 k 의 효과 행렬은
        SLM: S_k = (I − ρW)⁻¹ β_k
        SDM: S_k = (I − ρW)⁻¹ (β_k I + θ_k W)
    이며, Direct = 대각 평균, Total = 행합 평균, Indirect = Total − Direct.

    Args:
        slm_result: method 가 'SLM' 또는 'SDM' 인 결과
        n_simulations: > 0 이면 추정 공분산으로 모수를 뽑아 효과의 표준오차를 계산

    Returns:
        columns=['variable', 'direct', 'indirect', 'total'] (+ *_se 열)
    """
    if slm_result.method not in ("SLM", "SDM"):
        raise ValueError("impacts_decomposition 은 SLM/SDM 결과에만 적용됩니다.")
    if slm_result.w is None or slm_result.rho is None:
        raise ValueError("결과에 w 와 rho 가 필요합니다.")
    w = slm_result.w
    W_ = w.sparse.toarray() if hasattr(w, "sparse") else np.asarray(w)
    n = W_.shape[0]
    variables = [v for v in slm_result.coefficients.index
                 if v != "CONSTANT" and not str(v).startswith("W_")]

    def effects(rho: float, beta: dict, theta: dict) -> dict:
        A = np.linalg.inv(np.eye(n) - rho * W_)
        AW = A @ W_
        out = {}
        for v in variables:
            S = A * beta[v] + AW * theta.get(v, 0.0)
            direct = float(np.trace(S) / n)
            total = float(S.sum() / n)
            out[v] = (direct, total - direct, total)
        return out

    coef = slm_result.coefficients
    theta = {v: float(coef[f"W_{v}"]) for v in variables if f"W_{v}" in coef.index}
    base = effects(slm_result.rho, coef.to_dict(), theta)
    table = pd.DataFrame(
        [(v, *base[v]) for v in variables], columns=["variable", "direct", "indirect", "total"])

    if n_simulations > 0:
        raw = slm_result.raw_result
        names = list(raw.name_x)
        mean = np.asarray(raw.betas, dtype=float).ravel()
        cov = np.asarray(raw.vm, dtype=float)
        rng = np.random.default_rng(seed)
        draws = rng.multivariate_normal(mean, cov, size=n_simulations)
        rho_name = [nm for nm in names if nm.startswith("W_") and nm[2:] not in variables
                    and nm[2:] != "CONSTANT"][-1]
        sims = []
        for d in draws:
            p = dict(zip(names, d))
            th = {v: p[f"W_{v}"] for v in theta}
            r = p[rho_name]
            if abs(r) >= 1:
                continue
            sims.append(effects(r, p, th))
        for j, col in enumerate(["direct", "indirect", "total"]):
            table[f"{col}_se"] = [float(np.std([s[v][j] for s in sims], ddof=1))
                                  for v in variables]
    return table
