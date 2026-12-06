# Changelog

[Keep a Changelog](https://keepachangelog.com/ko/1.1.0/) 형식과 [유의적 버전](https://semver.org/lang/ko/)을 따릅니다.

## [0.2.0] - 2026-12-06

### Added

**모형 (`uspatial.models`)**
- `SpatialModel`: OLS(spreg, 공간 진단 포함), SLM·SEM(ML), SDM(ML_Lag + WX), GWR(mgwr, AICc 대역폭).
- `SpatialResults.summary()`, `to_frame()`; GWR 국지 계수 `local_params`.
- `compare_models`(ΔAIC 포함), `impacts_decomposition`(LeSage–Pace 직접·간접·총효과, 선택적 시뮬레이션 표준오차).
- `select_model` — OLS 적합 → LM/Robust LM 진단 → 추천 모형 → `fit()`까지 한 번에.

**진단 (`uspatial.diagnostics`)**
- `morans_i`(esda, 순열 p값·시드 재현), `local_moran`(LISA, HH/LL/HL/LH 라벨·군집 수), `lm_diagnostics`
  (LM-Lag/Error·Robust LM 4종 + Anselin–Florax 결정 규칙, `include_sdm` 시 LM-WX),
  `variance_inflation_factor`, `spatial_chow_test`.
- 신규: `gearys_c`, `residual_moran`, `MoranResult.interpret()` / `GearyResult.interpret()` 한 줄 해석.

**보고·도구**
- `uspatial.reporting`: `coefficient_table`, `markdown_table`, `latex_table`(booktabs, 식별자 이스케이프),
  `model_comparison_table`.
- `python -m uspatial` CLI — `examples`, `diagnose`, `estimate`, `compare`.
- 시각화 7종 (단계구분도, Moran 산점도, LISA, 연결망, GWR 계수, 잔차 지도, 모형 비교).
- `pyproject.toml` 패키징(`uspatial`), `gwr` 선택 의존성, ruff·pytest 설정, 커버리지 게이트, wheel 빌드 검사 CI.
- Anselin (1988) 공표값 대조 회귀 테스트, 합성 격자 기반 회귀 테스트, 실행 결과가 포함된 노트북.
- `publish.yml`: GitHub 릴리스 발행 시 테스트 → 태그·버전 일치 검사 → PyPI Trusted Publishing 배포.

### Changed
- `load_example`: libpysal 에 동봉된 데이터(columbus·baltim)는 네트워크 없이 읽음.
- GWR 은 공간가중행렬 대신 geometry 가 있는 GeoDataFrame 을 요구.
- `SpatialModel` 은 상수항 이름을 `CONSTANT` 로 통일하고, NaN·상수 y·가중행렬/데이터 id 불일치를 거부하며,
  `W` 를 데이터 인덱스에 맞춰 재정렬(원본 비파괴).
- `spreg`의 stdout 배너를 억제해 CLI 출력을 깔끔하게 유지.
- CITATION.cff 의 패키지 버전을 0.2.0 으로 갱신, 노트북 결론을 실제 결과로 정정(LM 진단은 SEM 이 아니라 SLM 추천).

### Fixed
- `lm_diagnostics` 의 미정의 `Any` 주석과 미구현 본문 — 전체 LM/Robust LM 표와 결정 규칙 반환.
- `local_moran` 의 `permutations=0` 처리(esda 가 `p_sim` 을 생략하는 경우).
- `variance_inflation_factor` 의 미구현 본문 — 입력 검증 후 VIF Series 반환.

### Removed / moved
- `src/` 최상위의 `models.py`·`diagnostics.py`·`spatial_weights.py`: 문법 오류로 import 불가했고
  어디서도 참조하지 않던 옛 파일. `src/uspatial/` 이 대체하며, 원문은 삭제하지 않고 `legacy/`(참고용)와
  git 이력에 보존.

## [0.1.0] - 2026-11-25

- 최초 공개: 공간가중행렬, 예제 데이터 로더.
