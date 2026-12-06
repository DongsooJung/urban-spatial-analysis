# legacy/ — 패키지 이전 초안 (참고용)

`uspatial` 패키지(`src/uspatial/`)가 생기기 전에 `src/` 바로 아래에 두었던
모듈 3개를 옮겨 둔 것입니다.

| 파일 | 대체 모듈 |
|---|---|
| `models.py` | `uspatial.models` (`SpatialModel`, `SpatialResults`) |
| `diagnostics.py` | `uspatial.diagnostics` (`morans_i`, `local_moran`, `lm_diagnostics`) |
| `spatial_weights.py` | `uspatial.weights` (`build_weights`) |

**이 파일들은 동작하지 않습니다.** 들여쓰기가 깨져 있어 파이썬이 파싱하지 못하고
(초기 스켈레톤 커밋에서 문서 블록을 잘못 들여쓰기한 상태), 어떤 테스트·워크플로도
참조하지 않습니다. 같은 이름의 모듈이 `src/`에 남아 있으면 `import diagnostics`가
패키지 대신 깨진 파일을 집어 오므로 `src/` 밖으로 옮겼습니다.

남겨 둔 이유는 이력·문구 참고용입니다. 필요 없다고 판단되면 삭제해도 되며,
API는 모두 `src/uspatial/`에서 대체되었습니다.
