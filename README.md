# Urban Spatial Econometric Analysis · 도시 공간계량 분석

> 파이썬과 GIS 기반 도시정책 평가용 공간계량 모형
> Spatial econometric models for urban policy evaluation using Python and GIS

[![CI](https://github.com/DongsooJung/urban-spatial-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/DongsooJung/urban-spatial-analysis/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Coverage](https://img.shields.io/badge/coverage-%E2%89%A590%25%20gated-brightgreen?style=flat-square)](.github/workflows/ci.yml)
[![PySAL](https://img.shields.io/badge/PySAL-spreg%20%C2%B7%20esda-orange?style=flat-square)](https://pysal.org)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

## 개요 · Overview

도시 데이터(주택가격·범죄율·인프라 품질)는 인접 지역 간 **공간 자기상관**을 갖습니다. 이를 무시한 전통적 회귀모형은 편향된 계수와 잘못된 정책 결론을 낳습니다. 본 저장소는 공간 가중행렬 구축부터 SLM·SEM·SDM·GWR 추정까지 완결된 공간계량 파이프라인을 제공합니다.

Urban data — property values, crime rates, infrastructure quality — exhibits **spatial autocorrelation** across neighboring areas. Traditional regression that ignores this yields biased coefficients and invalid policy recommendations. This repository implements a complete spatial econometric pipeline, from spatial weight matrix construction to SLM/SEM/SDM/GWR estimation.

## 문제와 접근 · Problem & Approach

1. **공간 가중행렬 / Spatial Weight Matrix** — Queen 인접성, K-최근접, 거리 기반 (`weights.py`)
2. **공간 시차 모형 / Spatial Lag Model (SLM)** — 내생적 공간 상호작용 포착
3. **공간 오차 모형 / Spatial Error Model (SEM)** — 공간 상관 잔차 보정
4. **공간 더빈 모형 / Spatial Durbin Model (SDM)** — 시차·오차 효과 결합
5. **지리가중회귀 / Geographically Weighted Regression (GWR)** — 국지적 계수 추정
6. **진단 / Diagnostics** — Moran's I, LM 검정, LISA 군집 (`diagnostics.py`)

## 빠른 예시 · Example

```python
import uspatial as u

gdf = u.load_example("columbus")                    # libpysal 동봉 데이터, 네트워크 불필요
w = u.build_weights(gdf, method="queen")
ols = u.SpatialModel(gdf, "CRIME", ["INC", "HOVAL"], w=w).fit()
print(u.lm_diagnostics(ols, w).recommendation)      # → 'SLM'
slm = u.SpatialModel(gdf, "CRIME", ["INC", "HOVAL"], w=w, method="SLM").fit()
print(slm.summary())
u.impacts_decomposition(slm, n_simulations=1000)    # 직접·간접·총효과 + 표준오차
```

## 구현 현황 · Implementation Status

| 기능 | 함수 | 상태 | 검증 |
|------|------|------|------|
| 공간가중행렬 5종 (queen·rook·knn·distance·kernel) | `build_weights` | ✅ | 단위테스트 |
| OLS + 공간 진단 | `SpatialModel(method="OLS")` | ✅ | Anselin (1988) 공표값 일치 |
| SLM · SEM · SDM (최대우도) | `method="SLM"/"SEM"/"SDM"` | ✅ | spreg 기준값, 모의자료 ρ 복원 |
| GWR (AICc 대역폭) | `method="GWR"` | ✅ | 국지 계수·R² |
| 직접·간접·총효과 (LeSage & Pace) | `impacts_decomposition` | ✅ | 해석식 β/(1−ρ), (β+θ)/(1−ρ) 일치 |
| Moran's I · LISA | `morans_i`, `local_moran` | ✅ | CRIME I = 0.500 |
| LM 검정과 모형 추천 | `lm_diagnostics` | ✅ | Columbus → SLM, 모의자료 OLS·SEM 판별 |
| VIF · 구조 안정성 Chow 검정 | `variance_inflation_factor`, `spatial_chow_test` | ✅ | 해석식·상호작용 모형과 일치 |
| 시각화 7종 | `visualization.py` | ✅ | 스모크 테스트 |
| 한국 KOSIS·NSDI 실데이터 연결 | — | 🗺 로드맵 | — |

## 정확성 검증 · Validation (Columbus, queen 행표준화)

| 모형 | 상수 | INC | HOVAL | 공간계수 | logL | AIC |
|------|------|-----|-------|----------|------|-----|
| OLS (Anselin 1988) | 68.619 | −1.597 | −0.274 | — | −187.377 | 380.754 |
| SLM | 45.603 | −1.049 | −0.266 | ρ = 0.423 | −182.674 | 373.348 |
| SEM | 60.280 | −0.957 | −0.305 | λ = 0.547 | −183.749 | 373.499 |
| SDM | 44.320 | −0.920 | −0.297 | ρ = 0.403 | −181.639 | 375.279 |

LM 진단은 LM-Lag p = 0.003, LM-Error p = 0.023, Robust LM-Lag p = 0.053, Robust LM-Error p = 0.83 으로 SLM을 추천합니다. 전체 흐름과 지도는 [노트북](notebooks/01_columbus_full_analysis.ipynb)에 실행 결과와 함께 있습니다.

## 기술 스택 · Tech Stack

- **Core:** Python 3.11+, PySAL (libpysal, spreg, esda, mgwr), GeoPandas, mapclassify
- **Visualization:** Matplotlib

## 프로젝트 구조 · Repository Structure

```
urban-spatial-analysis/
├── src/uspatial/
│   ├── weights.py              # 공간 가중행렬 (W) 구축
│   ├── models.py               # OLS·SLM·SEM·SDM·GWR, 효과 분해
│   ├── diagnostics.py          # Moran's I, LM 검정, LISA
│   ├── data.py                 # 데이터 로딩·전처리
│   └── visualization.py        # Choropleth · 군집 지도
├── notebooks/
│   └── 01_columbus_full_analysis.ipynb   # 전체 분석 워크플로(Columbus 예제)
├── data/README.md              # 데이터 출처 및 다운로드 안내
├── docs/ARCHITECTURE.md        # 설계·방법론 문서
├── tests/                      # 48개 테스트, 커버리지 90% 미만이면 CI 실패
├── CONTRIBUTING.md
├── pyproject.toml
└── LICENSE
```

## 빠른 시작 · Quick Start

```bash
git clone https://github.com/DongsooJung/urban-spatial-analysis.git
cd urban-spatial-analysis
pip install -e ".[dev]"
pytest --cov --cov-fail-under=90
jupyter notebook notebooks/01_columbus_full_analysis.ipynb
```

## 연구 맥락 · Research Context

서울대학교 건설환경공학부(스마트도시공학) 박사과정 연구를 지원하며, 군 공항 이전 영향 분석과 대중교통중심개발(TOD) 평가 등 도시정책 평가에 적용됩니다.

This work supports doctoral research at Seoul National University, Department of Civil & Environmental Engineering (Smart City Engineering), applied to urban policy evaluation including military airport relocation impact analysis and transit-oriented development assessment.

## 참고문헌 · References

- Anselin, L. (1988). *Spatial Econometrics: Methods and Models*. Springer.
- LeSage, J. & Pace, R.K. (2009). *Introduction to Spatial Econometrics*. CRC Press.
- Anselin, L., Bera, A. K., Florax, R., & Yoon, M. J. (1996). Simple diagnostic tests for spatial dependence. *Regional Science and Urban Economics*, 26(1), 77–104.
- Anselin, L. (1995). Local indicators of spatial association — LISA. *Geographical Analysis*, 27(2), 93–115.
- Fotheringham, A. S., Brunsdon, C., & Charlton, M. (2002). *Geographically Weighted Regression*. Wiley.
- Rey, S.J. & Anselin, L. (2010). PySAL: A Python Library of Spatial Analytical Methods.

## 라이선스 · License

MIT License — 자세한 내용은 [LICENSE](LICENSE) 참조.

## 저자 · Author

**정동수 (Dongsoo Jung)** — 서울대학교 박사과정 · 스마트도시공학
[GitHub @DongsooJung](https://github.com/DongsooJung)
