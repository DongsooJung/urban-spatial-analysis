# Changelog

[Keep a Changelog](https://keepachangelog.com/ko/1.1.0/) 형식과 [유의적 버전](https://semver.org/lang/ko/)을 따릅니다.

## [0.2.0] - 2026-12-04

### Added
- `SpatialModel`: OLS(spreg, 공간 진단 포함), SLM·SEM(ML), SDM(ML_Lag + WX), GWR(mgwr, AICc 대역폭) 구현.
- `SpatialResults.summary()`, `to_frame()`; GWR 국지 계수 `local_params`.
- `compare_models`, `impacts_decomposition`(SLM·SDM 직접·간접·총효과, 몬테카를로 표준오차).
- `morans_i`, `local_moran`(재현 가능한 seed), `lm_diagnostics`(Anselin et al. 1996 규칙, Robust 가 모두 유의하면 통계량이 큰 쪽 — Anselin & Rey 2014),
  `variance_inflation_factor`, `spatial_chow_test`(잔차 Moran's I 동반).
- 시각화 7종 (단계구분도, Moran 산점도, LISA, 연결망, GWR 계수, 잔차 지도, 모형 비교).
- `pyproject.toml` 패키징(`uspatial`), ruff, 커버리지 90% 게이트, wheel 빌드 검사 CI.
- Anselin (1988) 공표값 대조 회귀 테스트, 실행 결과가 포함된 노트북.
- `publish.yml`: GitHub 릴리스 발행 시 테스트 → 태그·버전 일치 검사 → PyPI Trusted Publishing 배포.

### Changed
- `load_example`: libpysal 에 동봉된 데이터(columbus·baltim)는 네트워크 없이 읽음.
- GWR 은 공간가중행렬 대신 geometry 가 있는 GeoDataFrame 을 요구.
- CITATION.cff 의 패키지 버전을 0.2.0 으로 갱신.
- 노트북 결론을 실제 결과로 정정 (LM 진단은 SEM 이 아니라 SLM 을 추천).

### Removed
- `src/` 최상위의 `models.py`·`diagnostics.py`·`spatial_weights.py`: 문법 오류로 import 불가했고
  어디서도 참조하지 않던, `src/uspatial/` 이전의 옛 파일.

## [0.1.0] - 2026-11-25

- 최초 공개: 공간가중행렬, 예제 데이터 로더.
