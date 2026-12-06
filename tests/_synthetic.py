"""합성 공간데이터 생성기 (테스트 전용).

실제 데이터(Columbus 등)는 네트워크·라이선스·버전에 따라 값이 바뀌어 회귀
테스트에 부적합하다. 여기서는 해석이 검증 가능한 격자 기반 표본을 만든다.
"""
from __future__ import annotations

import numpy as np

N_GRID_SIDE = 10
N = N_GRID_SIDE * N_GRID_SIDE


def design_matrix(n: int = N, seed: int = 0) -> np.ndarray:
    """상수항 없는 2변수 설계행렬 (표준정규)."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 2))


def spatial_lag_inverse(weights, rho: float) -> np.ndarray:
    """(I − ρW)⁻¹ — 참값 생성과 효과 분해 검증에 함께 쓴다."""
    matrix = np.asarray(weights.full()[0], dtype=float)
    return np.linalg.inv(np.eye(matrix.shape[0]) - rho * matrix)


def simulate_slm(weights, rho: float = 0.6, beta=(2.0, -1.5), sigma: float = 0.4, seed: int = 42):
    rng = np.random.default_rng(seed)
    x = design_matrix(seed=seed + 1)
    epsilon = rng.normal(scale=sigma, size=weights.n)
    y = spatial_lag_inverse(weights, rho) @ (x @ np.asarray(beta) + epsilon)
    return {"y": y, "X": x, "beta": np.asarray(beta), "rho": rho, "weights": weights}


def simulate_sem(weights, lam: float = 0.5, beta=(2.0, -1.5), sigma: float = 0.4, seed: int = 43):
    rng = np.random.default_rng(seed)
    x = design_matrix(seed=seed + 1)
    epsilon = rng.normal(scale=sigma, size=weights.n)
    y = x @ np.asarray(beta) + spatial_lag_inverse(weights, lam) @ epsilon
    return {"y": y, "X": x, "beta": np.asarray(beta), "lam": lam, "weights": weights}


def simulate_sdm(
    weights,
    rho: float = 0.5,
    beta=(2.0, -1.5),
    theta=(0.8, 0.0),
    sigma: float = 0.4,
    seed: int = 44,
):
    rng = np.random.default_rng(seed)
    x = design_matrix(seed=seed + 1)
    matrix = np.asarray(weights.full()[0], dtype=float)
    epsilon = rng.normal(scale=sigma, size=weights.n)
    y = spatial_lag_inverse(weights, rho) @ (
        x @ np.asarray(beta) + matrix @ (x @ np.asarray(theta)) + epsilon
    )
    return {
        "y": y,
        "X": x,
        "beta": np.asarray(beta),
        "theta": np.asarray(theta),
        "rho": rho,
        "weights": weights,
    }
