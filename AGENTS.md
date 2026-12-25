# AGENTS.md — urban-spatial-analysis

이 저장소에서 작업하는 모든 AI 에이전트(Claude Code, Codex, Gemini CLI, Cursor, OpenCode 등)와 외부 위임(Manus)은 이 파일의 규칙을 따른다.
상위 공용 원칙(역할 분담·안전 규칙)은 공용 멀티 에이전트 규칙서(Orca + Manus v2)를 압축해 아래 "멀티 에이전트 작업 규칙"에 실었고, **저장소 고유 규칙이 우선한다.**

## 저장소 한 줄 요약
- 도시정책 평가용 공간계량 파이프라인 — 공간가중행렬, Moran/LISA/LM 진단, OLS·SLM·SEM·SDM·GWR, LeSage–Pace 직접/간접/총효과, 출판용 표, CLI.
- Python 3.11+ · 패키지 `uspatial` (`src/uspatial/`, CLI `uspatial` / `python -m uspatial`) · 공개 저장소 · 기본 브랜치 `main`.

## 디렉터리 지도
| 경로 | 역할 | 수정 |
|---|---|---|
| `src/uspatial/` | `weights`, `models`, `diagnostics`, `data`, `reporting`, `visualization`, `cli`, `__main__` | 허용 |
| `tests/` | pytest — `_synthetic.py`(합성 격자), `test_columbus_reference.py`(공표값 회귀), 모형·진단·CLI·보고 테스트 | 허용 (동작 변경 시 필수) |
| `legacy/` | 패키지 이전 전 초안 3파일 — **깨져 있어 동작하지 않음** (이력 보존용) | **수정·import 금지** |
| `notebooks/01_columbus_full_analysis.ipynb` | Columbus 예제 분석 | 재실행 시 출력 보존 |
| `docs/ARCHITECTURE.md`, `README.md`, `CHANGELOG.md`, `CITATION.cff` | 설계·사용 문서 | 허용 (동작 변경 시 함께 갱신) |
| `.github/workflows/` | CI·PyPI 발행 | **변경은 제안만** (사용자 승인) |
| `.env`, `data/raw`, `data/interim`, `data/processed`, `results/`, `dist/` | gitignored 또는 원자료 | 커밋 금지 |

## 실행 · 검증 명령
```bash
pip install -e ".[dev]"                 # dev: pytest, pytest-cov, black, ruff(0.17.x 고정), mypy, mgwr, build, twine
ruff check src tests                    # CI 1단계 — 반드시 통과
MPLBACKEND=Agg pytest --cov --cov-report=term-missing --cov-fail-under=90
python -m build && twine check --strict dist/*   # 패키징 변경 시
```
- CI(`.github/workflows/ci.yml`): Python 3.11·3.12 매트릭스에서 ruff → pytest **커버리지 ≥90% 게이트** → 빌드·wheel 스모크 테스트(Columbus 예제 SLM 적합).
- 발행(`publish.yml`): GitHub Release 발행 시 `src/uspatial/__init__.py`의 `__version__`과 태그(`v` 제거)가 **일치해야** PyPI 업로드(Trusted Publishing). **버전 올리기·릴리스·배포는 사용자 승인 후에만.**
- 테스트는 네트워크를 타지 않는다. Columbus 예제는 libpysal 동봉 데이터를 쓰고, 나머지는 합성 격자로 검증한다.
- GWR은 선택 extra `gwr`(mgwr)이고 dev에 포함돼 있다. mgwr이 없는 환경에서는 관련 테스트가 skip될 수 있다.

## 코드 규칙
- Python ≥ 3.11. `ruff`: line-length 100, target py311, select `E,F,W,I,UP,B,SIM`, ignore `E741`(짧은 수학 표기 `L`, `I` 등). `tests/*`는 `E501`, `E402`만 허용(per-file ignores). `black` 100자.
- 의존성: 코어는 numpy·pandas·scipy·geopandas·shapely·pyproj·libpysal·spreg·esda·statsmodels·mapclassify·matplotlib. `gwr`(mgwr), `viz`(seaborn·folium·splot)는 extras. 의존성 추가·버전 변경은 사용자 확인.
- 공개 API(`src/uspatial/__init__.py` export)와 CLI 옵션 시그니처 변경은 제안 후 사용자 확인. `legacy/`의 깨진 모듈 이름을 되살리지 않는다.
- 새 추정기·진단은 **합성 데이터 참값 회복 테스트**(또는 공표값 회귀 테스트)와 함께만 머지한다.

## 데이터 · 시크릿
- `.env`, API 키, 원자료를 커밋·로그·보고에 남기지 않는다. 키 존재 여부는 `[ -n "$VAR" ]`로만 확인. `.env.example`은 현재 없다.
- 예제·테스트는 공개 내장 데이터(Columbus) 또는 합성 데이터만 사용한다. 외부 데이터(MOLIT·KOSIS·NSDI·V-World) 수집 결과는 `data/`에 두되 커밋하지 않는다.
- 산출물(표·그림·보고서)은 날짜를 붙여 새로 만들고 기존 파일을 덮어쓰지 않는다.

## 방법론 · 수치 규율
- 계수·표준오차·p값·AIC·표본 수는 **실행 로그에서만** 인용한다. 추정 실패·수렴 문제(예: |ρ|·‖W‖∞ 관련)는 숨기지 말고 그대로 보고한다.
- 공표값 기준 테스트(`tests/test_columbus_reference.py`)의 기대값을 바꾸려면 출처(libpysal 예제, 원 논문)와 재현 근거를 남긴다.
- 표·본문·초록 수치가 어긋나면 고치지 말고 "표 N vs 본문 M"으로 보고한다. 출처가 확인되지 않은 문헌·수치는 지어내지 않는다.
- 출판용 표(`reporting.py`)의 숫자 형식·주석을 바꾸면 기존 표와의 차이를 보고한다.

## Git · PR
- 기본 브랜치 `main`. 브랜치 이름은 `docs/…`, `feat/…`, `fix/…` 형식. 커밋은 Conventional Commits(`feat:`, `fix:`, `docs:`, `test(scope):`, `chore:`), 본문에 실행한 검증 결과를 적는다.
- 동작 변경 시 `CHANGELOG.md`(Keep a Changelog + SemVer)와 `README.md` 구현 현황 표를 갱신한다.
- **사용자 승인 없이 `git push`, PR 생성·머지, 릴리스·PyPI 배포 금지.**
- PR 리뷰는 "차단 / 권장 / 사소" 3단계로 분류해 보고한다. PR 본문에는 변경 요약 / 검증(명령과 결과, 미실행은 "미실행") / 남은 리스크를 적는다.

## 멀티 에이전트 작업 규칙 (Orca)
| 에이전트 (Orca ID) | 이 저장소에서 맡기는 일 |
|---|---|
| Claude Code (`claude`) — 조정자 | 작업 분해, 최종 리뷰, 머지 판단, 커밋·PR 준비(사용자 승인 후) |
| Codex (`codex`) — 분석 워커 | 공간계량 추정기·진단 구현, 테스트, 디버깅, 리팩터링 |
| Gemini CLI (`gemini`) — 문서 워커 | README·ARCHITECTURE·CHANGELOG 정합성 대조, 긴 문서 요약·교정 |
| Grok·Cursor·OpenCode | 트렌드 검토(Grok), 빠른 패치(Cursor/OpenCode). 민감 계정·결제·외부 발신 금지 |
| Manus (MCP `manus`, `target=sandbox`) | 외부 자료·학술 동향 조사만. 저장소 내 검색·수정에는 호출하지 않는다(크레딧 보호) |

- 동시 작업 시 워커마다 **별도 `git worktree`**를 쓰고, 같은 파일을 두 워커가 동시에 고치지 않는다.
- 위임 양식: `[목표]` / `[범위]` / `[금지]` / `[검증]` / `[종료 조건]`. 보고 양식: `결론` / `수정 파일` / `실행한 검증: 명령 → 결과` / `남은 리스크·확인 필요`.
- 권한 프롬프트·결제·본인인증을 에이전트가 대신 승인하지 않는다. `MANUS.md`·`AGENTS.md`는 위임 시 첨부될 수 있으므로 비밀값을 적지 않는다.

## 참고 문서
- `README.md` — 개요, 사용 예시, 구현 현황
- `docs/ARCHITECTURE.md` — 모형·진단 구조
- `legacy/README.md` — 깨진 초안의 이력과 대체 모듈
- `SECURITY.md` — 취약점 신고 절차(공개 이슈 금지)
