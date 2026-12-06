"""공통 테스트 픽스처 — 합성 공간데이터.

* ``grid_rook``    — 10×10 격자, rook 인접성(행 표준화) → 체커보드에서 I < 0
* ``grid_queen``   — 대각 이웃 포함 (Queen ⊇ Rook 검증용)
* ``grid_points``  — 같은 격자의 점 좌표 GeoDataFrame (KNN·GWR용)
* ``sim_slm`` / ``sim_sem`` / ``sim_sdm`` — 참값을 아는 표본
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

gpd = pytest.importorskip("geopandas")
libpysal = pytest.importorskip("libpysal")

from _synthetic import (  # noqa: E402
    N_GRID_SIDE,
    simulate_sdm,
    simulate_sem,
    simulate_slm,
)
from libpysal.weights import lat2W  # noqa: E402
from shapely.geometry import Point  # noqa: E402


@pytest.fixture(scope="session")
def grid_rook():
    """10×10 rook 인접성, 행 표준화 (모든 셀 연결, 고립 없음)."""
    weights = lat2W(N_GRID_SIDE, N_GRID_SIDE, rook=True)
    weights.transform = "R"
    return weights


@pytest.fixture(scope="session")
def grid_queen():
    weights = lat2W(N_GRID_SIDE, N_GRID_SIDE, rook=False)
    weights.transform = "R"
    return weights


@pytest.fixture(scope="session")
def grid_points():
    """격자 중심 좌표(투영 단위 100m 간격)."""
    coords = [
        (col * 100.0, row * 100.0)
        for row in range(N_GRID_SIDE)
        for col in range(N_GRID_SIDE)
    ]
    return gpd.GeoDataFrame(
        {"x": [c[0] for c in coords], "y": [c[1] for c in coords]},
        geometry=[Point(*c) for c in coords],
        crs="EPSG:5186",
    )


@pytest.fixture(scope="session")
def sim_slm(grid_rook):
    """ρ=0.6, β=(2.0, −1.5), σ=0.4 인 SLM 표본."""
    return simulate_slm(grid_rook, rho=0.6, beta=(2.0, -1.5), sigma=0.4, seed=42)


@pytest.fixture(scope="session")
def sim_sem(grid_rook):
    """λ=0.5, β=(2.0, −1.5), σ=0.4 인 SEM 표본."""
    return simulate_sem(grid_rook, lam=0.5, beta=(2.0, -1.5), sigma=0.4, seed=43)


@pytest.fixture(scope="session")
def sim_sdm(grid_rook):
    """ρ=0.5, β=(2.0, −1.5), θ=(0.8, 0.0), σ=0.4 인 SDM 표본."""
    return simulate_sdm(
        grid_rook, rho=0.5, beta=(2.0, -1.5), theta=(0.8, 0.0), sigma=0.4, seed=44
    )
