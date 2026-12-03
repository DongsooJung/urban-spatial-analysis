"""공간계량 모형·진단 테스트.

기준값:
    - OLS: Anselin (1988) Spatial Econometrics, Columbus CRIME ~ INC + HOVAL 공표값
    - SLM/SEM/SDM: PySAL spreg 1.9 (queen, 행표준화) 결과를 회귀 기준으로 고정
    - 공간승수: 행표준화 W 에서 총효과 = β/(1−ρ), SDM 은 (β+θ)/(1−ρ) (해석식)
"""
import numpy as np
import pandas as pd
import pytest

import uspatial
from uspatial.data import load_example
from uspatial.diagnostics import (
    lm_diagnostics,
    local_moran,
    morans_i,
    spatial_chow_test,
    variance_inflation_factor,
)
from uspatial.models import SpatialModel, compare_models, impacts_decomposition
from uspatial.weights import build_weights

X = ["INC", "HOVAL"]


@pytest.fixture(scope="module")
def columbus():
    gdf = load_example("columbus")
    return gdf, build_weights(gdf, method="queen")


@pytest.fixture(scope="module")
def fits(columbus):
    gdf, w = columbus
    return {m: SpatialModel(gdf, "CRIME", X, w=w, method=m).fit()
            for m in ["OLS", "SLM", "SEM", "SDM", "GWR"]}


def _lattice(n_side=12, seed=0, rho=0.0, lam=0.0):
    """격자 위 SLM/SEM 데이터 생성 (참값 β = [1, 2, −1])."""
    import geopandas as gpd
    from shapely.geometry import box

    rng = np.random.default_rng(seed)
    cells = [box(i, j, i + 1, j + 1) for i in range(n_side) for j in range(n_side)]
    gdf = gpd.GeoDataFrame({"x1": rng.normal(size=len(cells)),
                            "x2": rng.normal(size=len(cells))}, geometry=cells)
    w = build_weights(gdf, method="rook")
    W = w.sparse.toarray()
    n = len(cells)
    A = np.linalg.inv(np.eye(n) - rho * W)
    B = np.linalg.inv(np.eye(n) - lam * W)
    xb = 1 + 2 * gdf["x1"].to_numpy() - gdf["x2"].to_numpy()
    gdf["y"] = A @ (xb + B @ rng.normal(0, 0.5, n))
    return gdf, w


def test_public_api():
    assert uspatial.__version__ == "0.2.0"
    for name in ["SpatialModel", "build_weights", "load_example", "morans_i", "local_moran",
                 "lm_diagnostics", "compare_models", "impacts_decomposition"]:
        assert hasattr(uspatial, name)


class TestModels:
    def test_ols_matches_anselin_1988(self, fits):
        r = fits["OLS"]
        np.testing.assert_allclose(r.coefficients.to_numpy(), [68.6190, -1.5973, -0.2739],
                                   atol=1e-4)
        assert r.r2 == pytest.approx(0.5524, abs=1e-4)
        assert r.log_likelihood == pytest.approx(-187.377, abs=1e-3)
        assert r.aic == pytest.approx(380.754, abs=1e-3)

    def test_spatial_lag(self, fits):
        r = fits["SLM"]
        assert r.rho == pytest.approx(0.4233, abs=1e-4)
        np.testing.assert_allclose(r.coefficients.to_numpy(), [45.6032, -1.0487, -0.2663],
                                   atol=1e-3)
        assert r.log_likelihood == pytest.approx(-182.674, abs=1e-3)
        assert r.aic == pytest.approx(373.348, abs=1e-3)
        assert "W_CRIME" not in r.coefficients.index

    def test_spatial_error(self, fits):
        r = fits["SEM"]
        assert r.lambda_ == pytest.approx(0.5468, abs=1e-3)
        np.testing.assert_allclose(r.coefficients.to_numpy(), [60.2795, -0.9573, -0.3046],
                                   atol=1e-3)
        assert r.log_likelihood == pytest.approx(-183.749, abs=1e-3)
        assert r.rho is None

    def test_spatial_durbin(self, fits):
        r = fits["SDM"]
        assert r.rho == pytest.approx(0.4035, abs=1e-3)
        assert list(r.theta.index) == ["W_INC", "W_HOVAL"]
        assert r.log_likelihood > fits["SLM"].log_likelihood     # SLM 을 포함하는 모형

    def test_gwr(self, fits, columbus):
        r = fits["GWR"]
        assert r.local_params.shape == (49, 3)
        assert r.r2 > fits["OLS"].r2                              # 국지 모형이 더 잘 맞음
        assert r.raw_result.bandwidth > 0
        assert r.p_values.isna().all()
        assert "중앙값" in r.summary()

    def test_spatial_models_beat_ols(self, fits):
        aic = compare_models(list(fits.values())).set_index("method")["aic"]
        assert aic["SLM"] < aic["OLS"] and aic["SEM"] < aic["OLS"]

    def test_summary_and_frame(self, fits):
        table = fits["SLM"].to_frame()
        assert list(table.columns) == ["coef", "std_err", "z", "p"]
        assert table.loc["INC", "z"] == pytest.approx(
            table.loc["INC", "coef"] / table.loc["INC", "std_err"])
        s = fits["SLM"].summary()
        assert "rho" in s and "pseudo R²" in s and "INC" in s
        assert "lambda" in fits["SEM"].summary()
        assert "adj." in fits["OLS"].summary()

    def test_compare_models_columns(self, fits):
        df = compare_models([fits["OLS"], fits["SEM"]])
        assert list(df.columns) == ["method", "n", "k", "log_L", "aic", "bic", "r2", "rho",
                                    "lambda"]
        assert df.loc[1, "lambda"] == pytest.approx(fits["SEM"].lambda_)

    def test_recovers_simulated_lag(self):
        gdf, w = _lattice(n_side=15, seed=3, rho=0.5)
        r = SpatialModel(gdf, "y", ["x1", "x2"], w=w, method="SLM").fit()
        assert r.rho == pytest.approx(0.5, abs=0.08)
        np.testing.assert_allclose(r.coefficients[["x1", "x2"]], [2, -1], atol=0.1)

    def test_rejects_reordered_frame(self, columbus, fits):
        gdf, w = columbus
        shuffled = gdf.sort_values("CRIME")
        with pytest.raises(ValueError, match="id_order"):
            SpatialModel(shuffled, "CRIME", X, w=w, method="SLM")
        # 다시 맞추면 원래 결과와 같다
        realigned = shuffled.loc[w.id_order]
        r = SpatialModel(realigned, "CRIME", X, w=w, method="SLM").fit()
        assert r.rho == pytest.approx(fits["SLM"].rho)
        # 정렬된 데이터로 w 를 다시 만들어도 같은 추정
        w2 = build_weights(shuffled, method="queen")
        r2 = SpatialModel(shuffled, "CRIME", X, w=w2, method="SLM").fit()
        assert r2.rho == pytest.approx(fits["SLM"].rho, abs=1e-6)

    def test_validation(self, columbus):
        gdf, w = columbus
        with pytest.raises(ValueError):
            SpatialModel(gdf, "NOPE", X)
        with pytest.raises(ValueError):
            SpatialModel(gdf, "CRIME", ["NOPE"])
        with pytest.raises(ValueError):
            SpatialModel(gdf, "CRIME", X, method="SEM")             # w 필요
        with pytest.raises(ValueError):
            SpatialModel(pd.DataFrame(gdf.drop(columns="geometry")), "CRIME", X, method="GWR")
        with pytest.raises(ValueError):
            SpatialModel(gdf.head(10), "CRIME", X, w=w, method="SLM")  # w 크기 불일치
        bad = gdf.copy()
        bad.loc[0, "INC"] = np.nan
        with pytest.raises(ValueError, match="결측"):
            SpatialModel(bad, "CRIME", X)
        m = SpatialModel(gdf, "CRIME", X)
        m.method = "XYZ"
        with pytest.raises(ValueError):
            m.fit()


class TestImpacts:
    def test_slm_total_is_multiplier(self, fits):
        r = fits["SLM"]
        table = impacts_decomposition(r).set_index("variable")
        for v in X:
            assert table.loc[v, "total"] == pytest.approx(r.coefficients[v] / (1 - r.rho))
            assert table.loc[v, "direct"] + table.loc[v, "indirect"] == pytest.approx(
                table.loc[v, "total"])
            assert abs(table.loc[v, "direct"]) > abs(r.coefficients[v])   # 되먹임 효과

    def test_sdm_total(self, fits):
        r = fits["SDM"]
        table = impacts_decomposition(r).set_index("variable")
        for v in X:
            expected = (r.coefficients[v] + r.coefficients[f"W_{v}"]) / (1 - r.rho)
            assert table.loc[v, "total"] == pytest.approx(expected)

    def test_simulated_standard_errors(self, fits):
        table = impacts_decomposition(fits["SLM"], n_simulations=300, seed=1)
        assert {"direct_se", "indirect_se", "total_se"} <= set(table.columns)
        assert (table[["direct_se", "indirect_se", "total_se"]] > 0).all().all()

    def test_requires_lag_model(self, fits):
        with pytest.raises(ValueError):
            impacts_decomposition(fits["SEM"])


class TestDiagnostics:
    def test_moran_crime(self, columbus):
        gdf, w = columbus
        m = morans_i(gdf["CRIME"].to_numpy(), w)
        assert m.statistic == pytest.approx(0.5002, abs=1e-4)
        assert m.expected == pytest.approx(-1 / 48)
        assert m.is_significant()
        assert "양(+)" in m.interpret() and "유의함" in m.interpret()

    def test_moran_random_not_significant(self, columbus):
        gdf, w = columbus
        noise = np.random.default_rng(0).normal(size=len(gdf))
        m = morans_i(noise, w)
        assert not m.is_significant()
        assert "유의하지 않음" in m.interpret()
        with pytest.raises(ValueError):
            morans_i(noise[:10], w)

    def test_local_moran(self, columbus):
        gdf, w = columbus
        lisa = local_moran(gdf["CRIME"].to_numpy(), w)
        labels = lisa.cluster_labels
        assert set(labels) <= {"HH", "LL", "HL", "LH", "NS"}
        assert (labels[~lisa.significant] == "NS").all()
        assert (labels == "HH").sum() > 0 and (labels == "LL").sum() > 0
        again = local_moran(gdf["CRIME"].to_numpy(), w)
        assert (again.cluster_labels == labels).all()             # seed 재현성
        with pytest.raises(ValueError):
            local_moran(np.ones(3), w)

    def test_lm_recommends_slm_for_columbus(self, fits, columbus):
        lm = lm_diagnostics(fits["OLS"], columbus[1])
        assert lm.lm_lag == pytest.approx(8.898, abs=1e-3)
        assert lm.lm_error == pytest.approx(5.206, abs=1e-3)
        assert lm.recommendation == "SLM"
        lm_raw = lm_diagnostics(fits["OLS"].raw_result, columbus[1])
        assert lm_raw.recommendation == "SLM"

    @pytest.mark.parametrize("rho,lam,expected", [(0.0, 0.0, "OLS"), (0.0, 0.7, "SEM"),
                                                  (0.6, 0.0, "SLM")])
    def test_lm_rule_on_simulated_data(self, rho, lam, expected):
        gdf, w = _lattice(n_side=15, seed=5, rho=rho, lam=lam)
        ols = SpatialModel(gdf, "y", ["x1", "x2"], w=w).fit()
        assert lm_diagnostics(ols, w).recommendation == expected

    def test_lm_requires_ols(self, fits, columbus):
        with pytest.raises(ValueError):
            lm_diagnostics(fits["SLM"], columbus[1])

    def test_vif(self):
        rng = np.random.default_rng(0)
        a = rng.normal(size=500)
        df = pd.DataFrame({"a": a, "b": a + rng.normal(0, 0.3, 500), "c": rng.normal(size=500)})
        vif = variance_inflation_factor(df)
        r = np.corrcoef(df["a"], df["b"])[0, 1]
        assert vif["c"] == pytest.approx(1.0, abs=0.05)
        assert vif["a"] == pytest.approx(1 / (1 - r ** 2), rel=0.05)
        assert variance_inflation_factor(df[["c"]])["c"] == 1.0
        dup = df.assign(d=df["a"])
        assert np.isinf(variance_inflation_factor(dup)["d"])

    def test_chow_matches_interaction_model(self, columbus):
        gdf, w = columbus
        y = gdf["CRIME"].to_numpy()
        Xm = gdf[X].to_numpy()
        g = gdf["EW"].to_numpy()
        res = spatial_chow_test(y, Xm, g, w)
        # 상호작용 모형과의 F 검정으로 독립 재계산
        Xr = np.column_stack([np.ones(len(y)), Xm])
        Xu = np.column_stack([Xr, Xr * g[:, None]])
        ssr = lambda A: np.sum((y - A @ np.linalg.lstsq(A, y, rcond=None)[0]) ** 2)  # noqa: E731
        F = ((ssr(Xr) - ssr(Xu)) / 3) / (ssr(Xu) / (len(y) - 6))
        assert res["F_stat"] == pytest.approx(F)
        assert res["df_num"] == 3 and res["df_den"] == 43
        assert 0 <= res["residual_moran_p"] <= 1

    def test_chow_errors(self, columbus):
        gdf, w = columbus
        y = gdf["CRIME"].to_numpy()
        with pytest.raises(ValueError):
            spatial_chow_test(y, gdf["INC"].to_numpy(), np.zeros(len(y)), w)
        with pytest.raises(ValueError):
            spatial_chow_test(y[:-1], gdf["INC"].to_numpy(), gdf["EW"].to_numpy(), w)
        tiny = np.r_[np.zeros(len(y) - 2), 1, 1]
        with pytest.raises(ValueError):
            spatial_chow_test(y, gdf[X].to_numpy(), tiny, w)
