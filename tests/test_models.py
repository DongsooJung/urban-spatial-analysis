"""공간계량 모형 테스트 — 추정 복원력·결과 컨테이너·효과 분해·모형 선택.

핵심 검증은 "참값을 아는 합성 표본에서 추정기가 참값을 되찾는가"다.
합성 표본은 ``tests/_synthetic.py``가 (I − ρW)⁻¹을 직접 만들어 생성하므로,
추정 결과가 나빠지면 데이터가 아니라 추정 경로(적층·정렬·부호)의 문제다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from uspatial.models import (
    CONSTANT,
    SpatialModel,
    _aligned_weights,
    compare_models,
    impacts_decomposition,
    select_model,
    significance_stars,
)


def string_id_weights(w):
    """id를 'u0'…'u99' 문자열로 바꾼 W.

    libpysal 4.x의 ``remap_ids``는 ``id_order``만 바꾸고 이웃 사전 키는 그대로 두어
    혼란을 만든다. 정렬 검증에는 키까지 일관된 W가 필요하므로 직접 만든다.
    """
    from libpysal.weights import W

    ids = [f"u{i}" for i in range(w.n)]
    neighbors = {f"u{i}": [f"u{j}" for j in w.neighbors[i]] for i in range(w.n)}
    weights = {f"u{i}": list(w.weights[i]) for i in range(w.n)}
    out = W(neighbors, weights, ids, silence_warnings=True)
    out.transform = "R"
    return out


def frame_of(sim) -> pd.DataFrame:
    return pd.DataFrame(
        {"y": sim["y"], "x1": sim["X"][:, 0], "x2": sim["X"][:, 1]}
    )


# ----------------------------------------------------------------------
# OLS
# ----------------------------------------------------------------------
class TestOLS:
    def test_recovers_coefficients_on_iid_data(self, grid_rook):
        """공간 시차가 없는 자료에서는 OLS가 참값을 되찾아야 한다.

        (SLM 자료에 OLS를 적합하면 ρ를 무시하므로 계수가 편향된다 —
        :meth:`test_ols_is_biased_on_lag_data`에서 그 편향을 확인한다.)
        """
        rng = np.random.default_rng(12)
        n = grid_rook.n
        x1, x2 = rng.normal(size=n), rng.normal(size=n)
        y = 1.0 + 2.0 * x1 - 1.5 * x2 + rng.normal(scale=0.4, size=n)
        result = SpatialModel(
            pd.DataFrame({"y": y, "x1": x1, "x2": x2}), "y", ["x1", "x2"]
        ).fit()
        beta = result.coefficients
        assert beta[CONSTANT] == pytest.approx(1.0, abs=0.25)
        assert beta["x1"] == pytest.approx(2.0, abs=0.15)
        assert beta["x2"] == pytest.approx(-1.5, abs=0.15)
        assert result.method == "OLS"
        assert result.n == 100 and result.k == 3
        assert "OLS" in result.summary()

    def test_ols_ignores_the_lag_and_is_biased(self, sim_slm):
        result = SpatialModel(frame_of(sim_slm), "y", ["x1", "x2"], method="OLS").fit()
        # ρ를 무시하면 β가 편향된다: 이것이 공간계량 모형이 필요한 이유다.
        assert abs(result.coefficients["x2"] - (-1.5)) > 0.2

    def test_result_container_fields(self, sim_slm):
        result = SpatialModel(frame_of(sim_slm), "y", ["x1", "x2"]).fit()
        assert list(result.coefficients.index) == [CONSTANT, "x1", "x2"]
        assert result.std_errors.gt(0).all()
        assert result.p_values.between(0, 1).all()
        assert result.residuals.shape == (100,)
        assert result.fitted_values is not None
        assert 0 < result.r2 <= 1
        assert result.aic is not None and result.bic is not None
        assert result.rho is None and result.lambda_ is None

    def test_to_frame_has_stars_column(self, sim_slm):
        result = SpatialModel(frame_of(sim_slm), "y", ["x1", "x2"]).fit()
        frame = result.to_frame()
        assert list(frame.columns) == ["coefficient", "std_err", "z_stat", "p_value", "stars"]
        assert frame.loc["x1", "stars"] == "***"
        assert frame.attrs["method"] == "OLS"


# ----------------------------------------------------------------------
# SLM / SEM / SDM 복원력
# ----------------------------------------------------------------------
class TestSpatialLag:
    def test_recovers_rho_and_beta(self, sim_slm):
        result = SpatialModel(
            frame_of(sim_slm), "y", ["x1", "x2"], w=sim_slm["weights"], method="SLM"
        ).fit()
        assert result.rho == pytest.approx(0.6, abs=0.12)
        assert result.rho_std_err is not None and result.rho_std_err > 0
        assert result.coefficients["x1"] == pytest.approx(2.0, abs=0.12)
        assert result.coefficients["x2"] == pytest.approx(-1.5, abs=0.12)
        assert result.lambda_ is None
        assert "rho" in result.summary()

    def test_lag_model_beats_ols_on_lag_data(self, sim_slm):
        frame = frame_of(sim_slm)
        ols = SpatialModel(frame, "y", ["x1", "x2"], method="OLS").fit()
        slm = SpatialModel(frame, "y", ["x1", "x2"], w=sim_slm["weights"], method="SLM").fit()
        assert slm.aic < ols.aic

    def test_spatial_error_ignores_lag_data(self, sim_slm):
        result = SpatialModel(
            frame_of(sim_slm), "y", ["x1", "x2"], w=sim_slm["weights"], method="SEM"
        ).fit()
        assert result.lambda_ is not None
        assert result.rho is None


class TestSpatialError:
    def test_recovers_lambda_and_beta(self, sim_sem):
        result = SpatialModel(
            frame_of(sim_sem), "y", ["x1", "x2"], w=sim_sem["weights"], method="SEM"
        ).fit()
        assert result.lambda_ == pytest.approx(0.5, abs=0.2)
        assert result.coefficients["x1"] == pytest.approx(2.0, abs=0.1)
        assert result.coefficients["x2"] == pytest.approx(-1.5, abs=0.1)
        assert result.rho is None
        assert "lambda" in result.summary()

    def test_error_model_beats_ols_on_error_data(self, sim_sem):
        frame = frame_of(sim_sem)
        ols = SpatialModel(frame, "y", ["x1", "x2"], method="OLS").fit()
        sem = SpatialModel(frame, "y", ["x1", "x2"], w=sim_sem["weights"], method="SEM").fit()
        assert sem.aic < ols.aic


class TestSpatialDurbin:
    def test_carries_lagged_x_coefficients(self, sim_sdm):
        result = SpatialModel(
            frame_of(sim_sdm), "y", ["x1", "x2"], w=sim_sdm["weights"], method="SDM"
        ).fit()
        assert list(result.coefficients.index) == [CONSTANT, "x1", "x2", "W_x1", "W_x2"]
        assert result.rho == pytest.approx(0.5, abs=0.15)
        assert result.theta is not None
        assert result.coefficients["x1"] == pytest.approx(2.0, abs=0.12)
        assert result.theta["W_x1"] == pytest.approx(0.8, abs=0.3)


# ----------------------------------------------------------------------
# 모형 비교
# ----------------------------------------------------------------------
class TestCompareModels:
    def test_table_structure_and_delta_aic(self, sim_slm):
        frame = frame_of(sim_slm)
        results = [
            SpatialModel(frame, "y", ["x1", "x2"], method="OLS").fit(),
            SpatialModel(frame, "y", ["x1", "x2"], w=sim_slm["weights"], method="SLM").fit(),
            SpatialModel(frame, "y", ["x1", "x2"], w=sim_slm["weights"], method="SEM").fit(),
        ]
        table = compare_models(results)
        assert list(table.index) == ["OLS", "SLM", "SEM"]
        assert {"aic", "bic", "r2", "pseudo_r2", "rho", "lambda", "delta_aic"} <= set(table.columns)
        assert table["delta_aic"].min() == pytest.approx(0.0)
        assert table.loc["SLM", "delta_aic"] == pytest.approx(0.0, abs=1e-9)

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="no results"):
            compare_models([])


# ----------------------------------------------------------------------
# 직접·간접·총 효과 (LeSage & Pace)
# ----------------------------------------------------------------------
class TestImpacts:
    def test_total_effect_equals_beta_over_one_minus_rho(self, sim_slm):
        """행 표준화 W에서는 행합이 정확히 1/(1-ρ)이라 총효과가 해석적으로 정해진다."""
        result = SpatialModel(
            frame_of(sim_slm), "y", ["x1", "x2"], w=sim_slm["weights"], method="SLM"
        ).fit()
        table = impacts_decomposition(result)
        factor = 1 / (1 - result.rho)
        assert table.loc["x1", "total"] == pytest.approx(
            result.coefficients["x1"] * factor, rel=1e-9
        )
        assert table.loc["x1", "total"] == pytest.approx(
            table.loc["x1", "direct"] + table.loc["x1", "indirect"]
        )

    def test_direct_effect_exceeds_beta_when_rho_positive(self, sim_slm):
        result = SpatialModel(
            frame_of(sim_slm), "y", ["x1", "x2"], w=sim_slm["weights"], method="SLM"
        ).fit()
        table = impacts_decomposition(result)
        assert table.loc["x1", "direct"] > result.coefficients["x1"]
        assert table.loc["x1", "indirect"] > 0

    def test_zero_rho_collapses_to_ols_coefficients(self, grid_rook):
        rng = np.random.default_rng(77)
        n = grid_rook.n
        x = rng.normal(size=(n, 2))
        y = 1 + 2 * x[:, 0] - 1.5 * x[:, 1] + rng.normal(scale=0.4, size=n)
        frame = pd.DataFrame({"y": y, "x1": x[:, 0], "x2": x[:, 1]})
        result = SpatialModel(frame, "y", ["x1", "x2"], w=grid_rook, method="SLM").fit()
        table = impacts_decomposition(result)
        assert abs(result.rho) < 0.1
        assert table.loc["x1", "direct"] == pytest.approx(result.coefficients["x1"], abs=0.02)
        assert table.loc["x1", "indirect"] == pytest.approx(0.0, abs=0.02)

    def test_sdm_includes_theta_channel(self, sim_sdm):
        result = SpatialModel(
            frame_of(sim_sdm), "y", ["x1", "x2"], w=sim_sdm["weights"], method="SDM"
        ).fit()
        table = impacts_decomposition(result)
        # θ_x1=0.8이므로 총효과는 β만 있을 때보다 커야 한다.
        assert table.loc["x1", "total"] > table.loc["x1", "direct"]
        assert table.loc["x1", "indirect"] > 0

    def test_constant_can_be_included(self, sim_slm):
        result = SpatialModel(
            frame_of(sim_slm), "y", ["x1", "x2"], w=sim_slm["weights"], method="SLM"
        ).fit()
        assert CONSTANT not in impacts_decomposition(result).index
        assert CONSTANT in impacts_decomposition(result, include_constant=True).index

    def test_simulation_standard_errors(self, sim_slm):
        result = SpatialModel(
            frame_of(sim_slm), "y", ["x1", "x2"], w=sim_slm["weights"], method="SLM"
        ).fit()
        table = impacts_decomposition(result, draws=50, seed=1)
        assert {"direct_se", "indirect_se", "total_se"} <= set(table.columns)
        assert (table["direct_se"] > 0).all()
        first = impacts_decomposition(result, draws=50, seed=1)
        pd.testing.assert_frame_equal(table, first)

    def test_requires_lag_model(self, sim_slm):
        ols = SpatialModel(frame_of(sim_slm), "y", ["x1", "x2"], method="OLS").fit()
        with pytest.raises(ValueError, match="only defined for models with a spatial lag"):
            impacts_decomposition(ols)

    def test_requires_weights(self, sim_slm):
        result = SpatialModel(
            frame_of(sim_slm), "y", ["x1", "x2"], w=sim_slm["weights"], method="SLM"
        ).fit()
        result.weights = None
        with pytest.raises(ValueError, match="weights matrix is required"):
            impacts_decomposition(result)


# ----------------------------------------------------------------------
# 모형 선택
# ----------------------------------------------------------------------
class TestSelectModel:
    def test_recommends_slm_on_lag_data_and_fits_it(self, sim_slm):
        frame = frame_of(sim_slm)
        selection = select_model(frame, "y", ["x1", "x2"], sim_slm["weights"])
        assert selection.recommendation == "SLM"
        assert "Recommended model: SLM" in selection.summary()
        fitted = selection.fit(frame, "y", ["x1", "x2"], sim_slm["weights"])
        assert fitted.method == "SLM"

    def test_ols_recommendation_returns_ols(self, grid_rook):
        rng = np.random.default_rng(31)
        n = grid_rook.n
        x = rng.normal(size=(n, 2))
        y = 1 + x[:, 0] + rng.normal(scale=0.5, size=n)
        frame = pd.DataFrame({"y": y, "x1": x[:, 0], "x2": x[:, 1]})
        selection = select_model(frame, "y", ["x1", "x2"], grid_rook)
        assert selection.recommendation == "OLS"
        assert selection.fit(frame, "y", ["x1", "x2"], grid_rook).method == "OLS"


# ----------------------------------------------------------------------
# 입력 검증 · W 정렬
# ----------------------------------------------------------------------
class TestValidation:
    def test_unknown_method(self, sim_slm):
        with pytest.raises(ValueError, match="unknown method"):
            SpatialModel(frame_of(sim_slm), "y", ["x1"], method="2SLS")

    def test_missing_columns(self, sim_slm):
        with pytest.raises(ValueError, match="not found"):
            SpatialModel(frame_of(sim_slm), "y", ["nope"])

    def test_y_in_x(self, sim_slm):
        with pytest.raises(ValueError, match="dependent variable"):
            SpatialModel(frame_of(sim_slm), "y", ["y", "x1"])

    def test_nan_rejected(self, sim_slm):
        frame = frame_of(sim_slm).copy()
        frame.loc[0, "x1"] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            SpatialModel(frame, "y", ["x1", "x2"])

    def test_constant_y_rejected(self, sim_slm):
        frame = frame_of(sim_slm).copy()
        frame["y"] = 1.0
        with pytest.raises(ValueError, match="constant"):
            SpatialModel(frame, "y", ["x1", "x2"])

    def test_requires_weights_for_spatial_models(self, sim_slm):
        with pytest.raises(ValueError, match="requires a spatial weights matrix"):
            SpatialModel(frame_of(sim_slm), "y", ["x1", "x2"], method="SEM")

    def test_weight_size_mismatch(self, sim_slm):
        small = frame_of(sim_slm).iloc[:-5]
        with pytest.raises(ValueError, match="weights have n"):
            SpatialModel(small, "y", ["x1", "x2"], w=sim_slm["weights"], method="SLM")

    def test_collinear_design_warns(self, grid_rook):
        rng = np.random.default_rng(5)
        n = grid_rook.n
        x1 = rng.normal(size=n)
        frame = pd.DataFrame({"y": rng.normal(size=n), "x1": x1, "x1_copy": x1 * 2})
        with pytest.warns(RuntimeWarning, match="rank deficient"):
            SpatialModel(frame, "y", ["x1", "x1_copy"])

    def test_too_few_observations(self, grid_rook):
        frame = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x1": [0.0, 1.0, 2.0]})
        with pytest.raises(ValueError, match="at least 4"):
            SpatialModel(frame, "y", ["x1"])


class TestWeightAlignment:
    def test_reorders_weights_to_frame_index(self, grid_rook, sim_slm):
        """W의 id 순서와 df index 순서가 다르면 행이 어긋난다 — 재정렬 검증."""
        weights = string_id_weights(grid_rook)
        frame = frame_of(sim_slm).copy()
        frame.index = [f"u{i}" for i in range(len(frame))][::-1]

        aligned = _aligned_weights(frame, weights)
        assert list(aligned.id_order) == list(frame.index)

        reordered = SpatialModel(
            frame, "y", ["x1", "x2"], w=weights, method="SLM"
        ).fit()
        straight = SpatialModel(
            frame.iloc[::-1].reset_index(drop=True),
            "y",
            ["x1", "x2"],
            w=grid_rook,
            method="SLM",
        ).fit()
        assert reordered.rho == pytest.approx(straight.rho, abs=1e-6)

    def test_unknown_ids_raise(self, grid_rook, sim_slm):
        weights = string_id_weights(grid_rook)
        frame = frame_of(sim_slm).copy()
        frame.index = [f"z{i}" for i in range(len(frame))]
        with pytest.raises(ValueError, match="same ids"):
            _aligned_weights(frame, weights)


def test_significance_stars_thresholds():
    assert significance_stars(0.0005) == "***"
    assert significance_stars(0.005) == "**"
    assert significance_stars(0.03) == "*"
    assert significance_stars(0.08) == "."
    assert significance_stars(0.5) == ""
    assert significance_stars(float("nan")) == ""


def test_summary_does_not_leak_spreg_stdout(capsys, sim_slm):
    """spreg 추정기의 모형명 print가 CLI/노트북 출력을 오염시키지 않아야 한다."""
    result = SpatialModel(
        frame_of(sim_slm), "y", ["x1", "x2"], w=sim_slm["weights"], method="SLM"
    ).fit()
    captured = capsys.readouterr()
    assert "ML_Lag" not in captured.out
    assert isinstance(result.summary(), str)


# ----------------------------------------------------------------------
# GWR (선택 의존성: mgwr)
# ----------------------------------------------------------------------
class TestGWR:
    def _frame(self, grid_points):
        side = 10
        rng = np.random.default_rng(1)
        n = len(grid_points)
        x2 = rng.normal(size=n)
        slope = np.array([col for _ in range(side) for col in range(side)], dtype=float) / 10.0
        x1 = rng.normal(size=n)
        y = 2.0 + slope * x1 - 1.0 * x2 + rng.normal(scale=0.3, size=n)
        return grid_points.assign(y=y, x1=x1, x2=x2)

    def test_local_coefficients_and_fit(self, grid_points):
        pytest.importorskip("mgwr")
        result = SpatialModel(self._frame(grid_points), "y", ["x1", "x2"], method="GWR").fit()
        assert result.method == "GWR"
        assert result.local is not None and result.local.shape == (len(grid_points), 3)
        assert result.coefficients["x2"] == pytest.approx(-1.0, abs=0.15)
        assert result.fitted_values is not None
        assert result.residuals.shape == (len(grid_points),)
        assert "GWR" in result.summary()

    def test_spatially_varying_slope_is_detected(self, grid_points):
        pytest.importorskip("mgwr")
        result = SpatialModel(self._frame(grid_points), "y", ["x1", "x2"], method="GWR").fit()
        # 참 기울기가 0→0.9로 변하므로 국지계수의 표준편차가 0보다 충분히 크다.
        assert result.local["x1"].std() > 0.1

    def test_coords_can_be_passed_for_plain_frames(self, grid_points):
        pytest.importorskip("mgwr")
        frame = pd.DataFrame(
            {"y": self._frame(grid_points)["y"], "x1": self._frame(grid_points)["x1"],
             "x2": self._frame(grid_points)["x2"]}
        )
        coords = np.column_stack([grid_points.geometry.x, grid_points.geometry.y])
        result = SpatialModel(frame, "y", ["x1", "x2"], method="GWR", coords=coords).fit()
        assert result.local.shape[0] == len(frame)

    def test_requires_coordinates_when_no_geometry(self, sim_slm):
        frame = frame_of(sim_slm)  # 일반 DataFrame — geometry 없음
        with pytest.raises(ValueError, match="needs coordinates"):
            SpatialModel(frame, "y", ["x1", "x2"], method="GWR").fit()
