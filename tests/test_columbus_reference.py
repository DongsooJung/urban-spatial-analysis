"""Columbus 공표값·방법론 기준 회귀 테스트 (Anselin 1988 / spreg 기준값).

합성 격자 테스트(`test_models.py`, `test_diagnostics.py`)는 방법론의 참값 복원력을
검증하고, 이 파일은 **실제 데이터의 공표값**을 고정한다. 둘은 서로 다른 실패 모드를
잡는다: 전자는 표본 생성·추정 절차의 오류를, 후자는 데이터 로딩·가중행렬·spreg
연동이 조용히 바뀌는 것을 잡는다.

기준값: Anselin (1988) *Spatial Econometrics* 의 Columbus CRIME ~ INC + HOVAL
(queen 인접, 행 표준화). logL·AIC 는 PySAL spreg 1.x 계산값.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from uspatial.data import load_example
from uspatial.diagnostics import lm_diagnostics, local_moran, morans_i, spatial_chow_test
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
    return {
        m: SpatialModel(gdf, "CRIME", X, w=w, method=m).fit()
        for m in ["OLS", "SLM", "SEM", "SDM", "GWR"]
    }


class TestPublishedValues:
    def test_ols_matches_anselin_1988(self, fits):
        r = fits["OLS"]
        np.testing.assert_allclose(
            r.coefficients.to_numpy(), [68.6190, -1.5973, -0.2739], atol=1e-4
        )
        assert r.r2 == pytest.approx(0.5524, abs=1e-4)
        assert r.log_likelihood == pytest.approx(-187.377, abs=1e-3)
        assert r.aic == pytest.approx(380.754, abs=1e-3)

    def test_spatial_lag(self, fits):
        r = fits["SLM"]
        assert r.rho == pytest.approx(0.4233, abs=1e-4)
        np.testing.assert_allclose(
            r.coefficients.to_numpy(), [45.6032, -1.0487, -0.2663], atol=1e-3
        )
        assert r.log_likelihood == pytest.approx(-182.674, abs=1e-3)
        assert r.aic == pytest.approx(373.348, abs=1e-3)
        assert "W_CRIME" not in r.coefficients.index

    def test_spatial_error(self, fits):
        r = fits["SEM"]
        assert r.lambda_ == pytest.approx(0.5468, abs=1e-3)
        np.testing.assert_allclose(
            r.coefficients.to_numpy(), [60.2795, -0.9573, -0.3046], atol=1e-3
        )
        assert r.log_likelihood == pytest.approx(-183.749, abs=1e-3)
        assert r.rho is None

    def test_spatial_durbin(self, fits):
        r = fits["SDM"]
        assert r.rho == pytest.approx(0.4035, abs=1e-3)
        assert list(r.theta.index) == ["W_INC", "W_HOVAL"]
        assert r.log_likelihood > fits["SLM"].log_likelihood  # SLM 을 포함하는 모형

    def test_gwr(self, fits):
        r = fits["GWR"]
        # local_params 는 local 의 별칭 (기존 스크립트·시각화 호환)
        assert r.local_params is r.local
        assert r.local_params.shape == (49, 3)
        assert r.r2 > fits["OLS"].r2
        assert r.local_params["INC"].std() > 0.1          # 국지 계수의 공간 변동
        assert not r.to_frame().empty

    def test_spatial_models_beat_ols(self, fits):
        aic = compare_models(list(fits.values()))["aic"]
        assert aic["SLM"] < aic["OLS"] and aic["SEM"] < aic["OLS"]
        assert compare_models(list(fits.values()))["delta_aic"].min() == 0.0

    def test_frame_and_summary(self, fits):
        table = fits["SLM"].to_frame()
        assert {"coefficient", "std_err", "z_stat", "p_value"} <= set(table.columns)
        assert table.loc["INC", "z_stat"] == pytest.approx(
            table.loc["INC", "coefficient"] / table.loc["INC", "std_err"]
        )
        text = fits["SLM"].summary()
        assert "rho" in text and "INC" in text
        assert "lambda" in fits["SEM"].summary()


class TestImpactsReference:
    def test_slm_total_is_multiplier(self, fits):
        r = fits["SLM"]
        table = impacts_decomposition(r)
        for v in X:
            assert table.loc[v, "total"] == pytest.approx(r.coefficients[v] / (1 - r.rho))
            assert table.loc[v, "direct"] + table.loc[v, "indirect"] == pytest.approx(
                table.loc[v, "total"]
            )
            assert abs(table.loc[v, "direct"]) > abs(r.coefficients[v])  # 되먹임 효과

    def test_sdm_total(self, fits):
        r = fits["SDM"]
        table = impacts_decomposition(r)
        for v in X:
            expected = (r.coefficients[v] + r.theta[f"W_{v}"]) / (1 - r.rho)
            assert table.loc[v, "total"] == pytest.approx(expected)

    def test_requires_lag_model(self, fits):
        with pytest.raises(ValueError):
            impacts_decomposition(fits["SEM"])


class TestDiagnosticsReference:
    def test_moran_crime(self, columbus):
        gdf, w = columbus
        m = morans_i(gdf["CRIME"].to_numpy(), w, permutations=999, seed=0)
        assert m.statistic == pytest.approx(0.5002, abs=1e-4)
        assert m.expected == pytest.approx(-1 / 48)
        assert m.is_significant()

    def test_local_moran_crime(self, columbus):
        gdf, w = columbus
        lisa = local_moran(gdf["CRIME"].to_numpy(), w, seed=0)
        assert set(lisa.cluster_labels.unique()) <= {"HH", "LL", "HL", "LH", "NS"}
        assert (lisa.cluster_labels[~lisa.significant] == "NS").all()
        assert lisa.counts().get("HH", 0) > 0

    def test_lm_recommends_slm_for_columbus(self, fits, columbus):
        lm = lm_diagnostics(fits["OLS"].raw_result, columbus[1])
        assert lm.lm_lag == pytest.approx(8.898, abs=1e-3)
        assert lm.lm_error == pytest.approx(5.206, abs=1e-3)
        assert lm.recommendation == "SLM"

    def test_lm_requires_ols(self, fits):
        with pytest.raises(ValueError):
            lm_diagnostics(fits["SLM"])

    def test_chow_matches_interaction_model(self, columbus):
        gdf, _w = columbus
        y = gdf["CRIME"].to_numpy()
        # 상수항을 포함해야 상호작용 모형(그룹별 절편·기움기)과 같은 검정이 된다.
        x_matrix = np.column_stack([np.ones(len(y)), gdf[X].to_numpy()])
        group = gdf["EW"].to_numpy()
        res = spatial_chow_test(y, x_matrix, group, names=["const", *X])

        # 상호작용 모형과의 F 검정으로 독립 재계산
        restricted = np.column_stack([np.ones(len(y)), gdf[X].to_numpy()])
        unrestricted = np.column_stack([restricted, restricted * group[:, None]])

        def ssr(a):
            return float(np.sum((y - a @ np.linalg.lstsq(a, y, rcond=None)[0]) ** 2))

        f_stat = ((ssr(restricted) - ssr(unrestricted)) / 3) / (
            ssr(unrestricted) / (len(y) - 6)
        )
        assert res["f_stat"] == pytest.approx(f_stat)
        assert res["df1"] == 3 and res["df2"] == 43
        assert 0 <= res["p_value"] <= 1


def test_reordered_frame_is_realigned(columbus, fits):
    """W 와 데이터프레임 행 순서가 다르면 원본을 건드리지 않고 W 를 재정렬한다."""
    gdf, w = columbus
    shuffled = gdf.sort_values("CRIME")
    result = SpatialModel(shuffled, "CRIME", X, w=w, method="SLM").fit()
    assert result.rho == pytest.approx(fits["SLM"].rho, abs=1e-6)
    # 입력 W 는 변경되지 않는다
    assert list(w.id_order) == list(gdf.index)


def test_validation_errors(columbus):
    gdf, w = columbus
    with pytest.raises(ValueError):
        SpatialModel(gdf, "NOPE", X)
    with pytest.raises(ValueError):
        SpatialModel(gdf, "CRIME", ["NOPE"])
    with pytest.raises(ValueError):
        SpatialModel(gdf, "CRIME", X, method="SEM").fit()  # w 필요
    with pytest.raises(ValueError):
        SpatialModel(pd.DataFrame(gdf.drop(columns="geometry")), "CRIME", X, method="GWR").fit()
    with pytest.raises(ValueError):
        SpatialModel(gdf.head(10), "CRIME", X, w=w, method="SLM")  # w 크기 불일치
    bad = gdf.copy()
    bad.loc[bad.index[0], "INC"] = np.nan
    with pytest.raises(ValueError):
        SpatialModel(bad, "CRIME", X)
    model = SpatialModel(gdf, "CRIME", X)
    model.method = "XYZ"
    with pytest.raises(ValueError):
        model.fit()
