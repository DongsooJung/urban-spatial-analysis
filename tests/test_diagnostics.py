"""공간 진단 테스트 — Moran's I, Geary's C, LISA, LM 규칙, VIF, Chow.

정답을 아는 합성 격자를 쓴다. 예:
* 체커보드(인접 셀이 항상 반대값) → 강한 **음**의 공간자기상관
* 남→북 단조 증가 → 강한 **양**의 공간자기상관
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from uspatial.diagnostics import (
    QUADRANT_LABELS,
    gearys_c,
    lm_diagnostics,
    local_moran,
    morans_i,
    residual_moran,
    spatial_chow_test,
    variance_inflation_factor,
)
from uspatial.models import SpatialModel

N_SIDE = 10


def checkerboard(side: int = N_SIDE) -> np.ndarray:
    return np.array([(row + col) % 2 for row in range(side) for col in range(side)], dtype=float)


def gradient(side: int = N_SIDE) -> np.ndarray:
    return np.array([row for row in range(side) for _ in range(side)], dtype=float)


# ----------------------------------------------------------------------
# Moran's I
# ----------------------------------------------------------------------
class TestMoransI:
    def test_checkerboard_is_strongly_negative(self, grid_rook):
        result = morans_i(checkerboard(), grid_rook, permutations=199, seed=1)
        assert result.statistic < -0.5
        assert result.statistic < result.expected
        assert result.is_significant()
        assert "NEGATIVE" in result.interpret()

    def test_gradient_is_strongly_positive(self, grid_rook):
        result = morans_i(gradient(), grid_rook, permutations=199, seed=1)
        assert result.statistic > 0.5
        assert result.is_significant()
        assert "POSITIVE" in result.interpret()

    def test_iid_noise_is_not_significant(self, grid_rook):
        # 시드 고정: 순수 잡음이 우연히 유의해지는 표본을 피한다(공간 패턴 없음).
        values = np.random.default_rng(0).normal(size=grid_rook.n)
        result = morans_i(values, grid_rook, permutations=999, seed=0)
        assert abs(result.statistic) < 0.2
        assert not result.is_significant()
        assert "no significant spatial autocorrelation" in result.interpret()

    def test_permutation_p_value_is_reproducible(self, grid_rook):
        values = np.random.default_rng(5).normal(size=grid_rook.n)
        first = morans_i(values, grid_rook, permutations=199, seed=11)
        second = morans_i(values, grid_rook, permutations=199, seed=11)
        assert first.p_sim == second.p_sim

    def test_zero_permutations_reports_nan_and_interpretation(self, grid_rook):
        result = morans_i(gradient(), grid_rook, permutations=0)
        assert np.isnan(result.p_sim)
        assert not result.is_significant()
        assert "no permutation p-value" in result.interpret()

    def test_expected_value_matches_row_standardized_formula(self, grid_rook):
        result = morans_i(gradient(), grid_rook, permutations=0)
        assert result.expected == pytest.approx(-1.0 / (grid_rook.n - 1))

    def test_input_validation(self, grid_rook):
        with pytest.raises(ValueError, match="empty"):
            morans_i(np.array([]), grid_rook)
        with pytest.raises(ValueError, match="NaN"):
            morans_i(np.array([1.0, np.nan] + [0.0] * (grid_rook.n - 2)), grid_rook)
        with pytest.raises(ValueError, match="weights have n"):
            morans_i(np.zeros(grid_rook.n - 1), grid_rook)
        with pytest.raises(ValueError, match="permutations"):
            morans_i(gradient(), grid_rook, permutations=-1)


# ----------------------------------------------------------------------
# Geary's C
# ----------------------------------------------------------------------
class TestGearysC:
    def test_checkerboard_c_above_one(self, grid_rook):
        result = gearys_c(checkerboard(), grid_rook, permutations=99, seed=1)
        assert result.statistic > 1.0
        assert result.expected == pytest.approx(1.0)
        assert result.is_significant()
        assert "negative" in result.interpret()

    def test_gradient_c_below_one(self, grid_rook):
        result = gearys_c(gradient(), grid_rook, permutations=99, seed=1)
        assert result.statistic < 1.0
        assert "positive" in result.interpret()

    def test_moran_and_geary_agree_on_direction(self, grid_rook):
        values = gradient()
        assert morans_i(values, grid_rook, permutations=0).statistic > 0
        assert gearys_c(values, grid_rook, permutations=0).statistic < 1


# ----------------------------------------------------------------------
# LISA
# ----------------------------------------------------------------------
class TestLocalMoran:
    def test_quadrant_labels_are_consistent(self, grid_rook):
        result = local_moran(gradient(), grid_rook, permutations=199, seed=2)
        for quadrant, label in zip(result.quadrants, result.cluster_labels, strict=True):
            assert label in (QUADRANT_LABELS[quadrant], "NS")
        assert (result.cluster_labels != "NS").sum() == int(result.significant.sum())

    def test_hot_and_cold_spots_appear_in_gradient(self, grid_rook):
        result = local_moran(gradient(), grid_rook, permutations=199, seed=2)
        labels = set(result.cluster_labels.unique())
        assert "HH" in labels  # 남쪽(낮은 값) / 북쪽(높은 값) 양 끝단
        assert "LL" in labels
        counts = result.counts()
        assert counts.get("NS", 0) + counts.get("HH", 0) + counts.get("LL", 0) == grid_rook.n

    def test_zero_permutations_everything_not_significant(self, grid_rook):
        result = local_moran(gradient(), grid_rook, permutations=0)
        assert not result.significant.any()
        assert set(result.cluster_labels.unique()) == {"NS"}
        assert "0 significant" in result.summary()

    def test_significance_level_changes_mask(self, grid_rook):
        strict = local_moran(gradient(), grid_rook, significance_level=0.001, permutations=199, seed=4)
        loose = local_moran(gradient(), grid_rook, significance_level=0.2, permutations=199, seed=4)
        assert strict.significant.sum() <= loose.significant.sum()

    def test_validation(self, grid_rook):
        with pytest.raises(ValueError, match="significance_level"):
            local_moran(gradient(), grid_rook, significance_level=1.5)
        with pytest.raises(ValueError, match="NaN"):
            local_moran(np.full(grid_rook.n, np.inf), grid_rook)


# ----------------------------------------------------------------------
# LM 규칙 (결정 규칙을 고정된 가짜 통계량으로 검증)
# ----------------------------------------------------------------------
def fake_ols(lm_lag, lm_error, rlm_lag, rlm_error, lm_wx=None):
    return SimpleNamespace(
        lm_lag=lm_lag,
        lm_error=lm_error,
        rlm_lag=rlm_lag,
        rlm_error=rlm_error,
        lm_wx=lm_wx,
    )


class TestLMRules:
    def test_only_lag_significant_selects_slm(self):
        result = lm_diagnostics(fake_ols((10.0, 0.001), (1.0, 0.30), (0.1, 0.70), (0.2, 0.60)))
        assert result.recommendation == "SLM"
        assert "LM-Lag significant" in result.rule

    def test_only_error_significant_selects_sem(self):
        result = lm_diagnostics(fake_ols((1.0, 0.40), (10.0, 0.001), (0.1, 0.80), (0.2, 0.60)))
        assert result.recommendation == "SEM"
        assert "LM-Error significant" in result.rule

    def test_both_significant_and_robust_lag_wins(self):
        result = lm_diagnostics(fake_ols((10.0, 0.001), (10.0, 0.001), (8.0, 0.004), (3.0, 0.08)))
        assert result.recommendation == "SLM"
        assert "Robust LM-Lag" in result.rule

    def test_both_significant_and_robust_error_wins(self):
        result = lm_diagnostics(fake_ols((10.0, 0.001), (10.0, 0.001), (2.0, 0.15), (9.0, 0.002)))
        assert result.recommendation == "SEM"

    def test_neither_significant_keeps_ols(self):
        result = lm_diagnostics(fake_ols((1.0, 0.30), (1.0, 0.40), (0.1, 0.70), (0.2, 0.60)))
        assert result.recommendation == "OLS"

    def test_alpha_is_respected(self):
        result = lm_diagnostics(
            fake_ols((4.0, 0.04), (1.0, 0.40), (0.1, 0.70), (0.2, 0.60)), alpha=0.01
        )
        assert result.recommendation == "OLS"

    def test_lm_wx_supports_sdm_without_overriding_by_default(self):
        result = lm_diagnostics(
            fake_ols((10.0, 0.001), (10.0, 0.001), (8.0, 0.004), (3.0, 0.08), lm_wx=(20.0, 0.001))
        )
        assert result.recommendation == "SLM"
        assert result.sdm_supported is True

        with_sdm = lm_diagnostics(
            fake_ols((10.0, 0.001), (10.0, 0.001), (8.0, 0.004), (3.0, 0.08), lm_wx=(20.0, 0.001)),
            include_sdm=True,
        )
        assert with_sdm.recommendation == "SDM"

    def test_to_frame_lists_tests(self):
        result = lm_diagnostics(
            fake_ols((10.0, 0.001), (10.0, 0.001), (8.0, 0.004), (3.0, 0.08), lm_wx=(20.0, 0.001))
        )
        frame = result.to_frame()
        assert {"LM-Lag", "Robust LM-Error", "LM-WX (SLX)"} <= set(frame.index)
        assert frame.loc["LM-Lag", "statistic"] == pytest.approx(10.0)

    def test_requires_spatial_diagnostics(self):
        with pytest.raises(ValueError, match="spat_diag=True"):
            lm_diagnostics(SimpleNamespace(lm_lag=None, lm_error=None, rlm_lag=None, rlm_error=None))


# ----------------------------------------------------------------------
# 실제 OLS와의 통합 — SLM 자료에서는 LM-Lag가 유의해야 한다
# ----------------------------------------------------------------------
class TestLMIntegration:
    def test_slm_data_recommends_slm(self, sim_slm):
        frame = pd.DataFrame(
            {"y": sim_slm["y"], "x1": sim_slm["X"][:, 0], "x2": sim_slm["X"][:, 1]}
        )
        ols = SpatialModel(frame, "y", ["x1", "x2"], w=sim_slm["weights"], method="OLS").fit()
        result = lm_diagnostics(ols.raw_result, w=sim_slm["weights"])
        assert result.lm_lag_p < 0.05
        assert result.recommendation == "SLM"

    def test_iid_data_recommends_ols(self, grid_rook):
        rng = np.random.default_rng(21)
        n = grid_rook.n
        x1 = rng.normal(size=n)
        x2 = rng.normal(size=n)
        y = 1 + 2 * x1 - x2 + rng.normal(scale=0.5, size=n)
        frame = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
        ols = SpatialModel(frame, "y", ["x1", "x2"], w=grid_rook, method="OLS").fit()
        result = lm_diagnostics(ols.raw_result, w=grid_rook)
        assert result.recommendation == "OLS"


# ----------------------------------------------------------------------
# 잔차 공간자기상관
# ----------------------------------------------------------------------
class TestResidualMoran:
    def test_ols_leaves_spatial_structure_on_slm_data(self, sim_slm):
        frame = pd.DataFrame(
            {"y": sim_slm["y"], "x1": sim_slm["X"][:, 0], "x2": sim_slm["X"][:, 1]}
        )
        ols = SpatialModel(frame, "y", ["x1", "x2"], w=sim_slm["weights"], method="OLS").fit()
        resid = residual_moran(ols.residuals, sim_slm["weights"], permutations=199, seed=9)
        assert resid.statistic > 0.2
        assert resid.is_significant()


# ----------------------------------------------------------------------
# VIF
# ----------------------------------------------------------------------
class TestVIF:
    def test_independent_columns_are_close_to_one(self):
        rng = np.random.default_rng(0)
        frame = pd.DataFrame(rng.normal(size=(200, 2)), columns=["a", "b"])
        vif = variance_inflation_factor(frame)
        assert list(vif.index) == ["a", "b"]
        assert (vif < 1.5).all()

    def test_collinear_pair_is_flagged(self):
        rng = np.random.default_rng(1)
        a = rng.normal(size=100)
        frame = pd.DataFrame({"a": a, "a_twice": 2 * a + 1e-9 * rng.normal(size=100)})
        vif = variance_inflation_factor(frame)
        assert vif.max() > 10

    def test_accepts_numpy(self):
        rng = np.random.default_rng(2)
        vif = variance_inflation_factor(rng.normal(size=(50, 3)))
        assert list(vif.index) == ["x0", "x1", "x2"]

    def test_rejects_non_numeric_missing_and_single_column(self):
        with pytest.raises(ValueError, match="non-numeric"):
            variance_inflation_factor(pd.DataFrame({"a": [1, 2, 3], "b": list("xyz")}))
        with pytest.raises(ValueError, match="missing"):
            variance_inflation_factor(pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [1.0, 2.0, 3.0]}))
        with pytest.raises(ValueError, match="at least two"):
            variance_inflation_factor(pd.DataFrame({"a": [1.0, 2.0, 3.0]}))


# ----------------------------------------------------------------------
# Chow 검정
# ----------------------------------------------------------------------
class TestSpatialChow:
    def _data(self, slope_shift: float, seed: int = 7):
        rng = np.random.default_rng(seed)
        groups = np.array(["A"] * 60 + ["B"] * 60)
        x = rng.normal(size=120)
        y = 1.0 + 2.0 * x + slope_shift * (groups == "B") * x + rng.normal(scale=0.3, size=120)
        X = np.column_stack([np.ones(120), x])
        return y, X, groups

    def test_same_coefficients_not_rejected(self):
        y, X, groups = self._data(0.0)
        out = spatial_chow_test(y, X, groups, names=["const", "x"])
        assert out["p_value"] > 0.05
        assert out["df1"] == 2
        assert set(out["group_sizes"]) == {"A", "B"}

    def test_slope_break_is_detected(self):
        y, X, groups = self._data(3.0)
        out = spatial_chow_test(y, X, groups)
        assert out["p_value"] < 0.01
        assert out["f_stat"] > 1

    def test_accepts_dataframe_and_series(self):
        y, X, groups = self._data(0.0)
        out = spatial_chow_test(pd.Series(y), pd.DataFrame(X, columns=["const", "x"]), pd.Series(groups))
        assert out["names"] == ["const", "x"]

    def test_validation(self):
        y, X, groups = self._data(0.0)
        with pytest.raises(ValueError, match="at least two groups"):
            spatial_chow_test(y, X, np.array(["A"] * len(y)))
        with pytest.raises(ValueError, match="coefficients"):
            spatial_chow_test(y[:3], X[:3], np.array(["A", "A", "B"]))
        with pytest.raises(ValueError, match="same length"):
            spatial_chow_test(y, X, groups[:-1])
