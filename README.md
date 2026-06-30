# SPX Options Pro Suite (v5.0)

SpotGamma의 "Sharpen Your Skills" 데모 세션에서 다루는 핵심 기능을 tastytrade API 기반으로
SPX 지수 옵션 단일 종목에 한정해 재구현한 프로젝트입니다.

## 포함된 기능

| 모듈 | 대응하는 SpotGamma 기능 | 설명 |
|---|---|---|
| `core/market.py` + `core/strategy.py` | GEX 핵심 / 전략 추천 | Net GEX, Call/Put Wall, Zero Gamma, regime별 전략 후보 |
| `core/trace.py` | TRACE | 시간대별 GEX 시계열 기록 → wall 안정성(강한 지지/저항 vs 약한 지지/저항) 추적 |
| `core/volatility_dashboard.py` | Volatility Dashboard | 만기별 ATM IV term structure, backwardation/contango 판별, 예상 이동폭 표 |
| `core/hiro_flow.py` | Enhanced HIRO | DXLink Trade 이벤트 실시간 스트리밍 → Lee-Ready tick rule로 매수/매도 주도 추정 → 딜러 헤징 압력 계산 |
| `core/options_calculator.py` | Options Calculator | Black-Scholes 전체 그릭스(delta/gamma/theta/vega/rho), what-if 시나리오 시뮬레이션 |
| `core/strategy_synth.py` | (신규, SpotGamma에 없는 통합 기능) | 위 4개 신호를 종합해 GEX 후보의 컨빅션 점수를 재계산, 최종 "1순위 전략"을 추천 |
| `paper_trader.py` | — | 페이퍼 트레이딩 엔진 (기존 v4.1 유지) |

## 중요한 한계 (반드시 읽어주세요)

1. **HIRO 근사치**: SpotGamma의 정확한 딜러 헤징 추정 알고리즘은 비공개입니다.
   `hiro_flow.py`는 공개된 시장미시구조 이론(Lee-Ready tick rule)에 기반한 근사치이며,
   SpotGamma와 동일한 수치가 나오지 않습니다. 방향성 참고용으로만 사용하세요.
2. **HIRO는 기본 비활성**: 실시간 옵션 체결 스트리밍은 비용과 지연이 크므로
   대시보드 사이드바에서 명시적으로 켜야 동작합니다.
3. **Term Structure 비용**: Volatility Dashboard는 더 넓은 만기 범위(`term_max_dte`, 기본 60일)의
   옵션 체인을 추가로 받아오므로 GEX 단독 대비 API 호출이 늘어납니다.
4. **투자 권유 아님**: 모든 출력은 교육/참고용이며 투자 자문이 아닙니다.

## 설치

```bash
pip install -r requirements.txt
cp .env.example .env
# .env에 TASTY_CLIENT_SECRET, TASTY_REFRESH_TOKEN 입력
```

## 실행

```bash
streamlit run app.py
```

대시보드는 7개 탭으로 구성됩니다:
1. **GEX Dashboard** — 기존 v4.1과 동일한 핵심 GEX 뷰
2. **TRACE** — 당일 GEX 시계열, wall 안정성, regime 전환 이력
3. **Volatility Dashboard** — term structure, 예상 이동폭 표
4. **HIRO Flow** — 실시간 딜러 헤징 압력 (옵션, 기본 비활성)
5. **Calculator** — 그릭스 계산기 + what-if 시나리오
6. **통합 추천** — 모든 신호를 합산한 최종 1순위 전략
7. **Paper Trade** — 페이퍼 트레이딩 현황 + 이메일 브리프 프리뷰

## 자동화 (이메일 브리프 + 페이퍼 트레이딩)

```bash
python gex_mailer.py --test          # 리포트만 출력 (이메일 미설정 시)
python gex_mailer.py --paper-entry    # 조건 충족 시 신규 페이퍼 진입
python gex_mailer.py --update         # 기존 포지션 업데이트
python gex_mailer.py --close          # 포지션 강제 종료
```

systemd로 주기 실행하려면 `gex-dashboard-v4.service`, `gex-mailer-v4.service` 참고
(파일명은 유지, 필요 시 v5로 리네임).

## TRACE 데이터 누적 방식

`trace_history.jsonl`에 호출마다 한 줄씩 append됩니다. 날짜가 바뀌면
`load_today_history()`가 자동으로 오늘자 포인트만 필터링하므로 별도 정리가 필요 없습니다.
디스크 정리가 필요하면 주기적으로 이 파일을 로테이션하세요.

## 통합 추천 로직 (`strategy_synth.py`)의 설계 철학

기존 GEX 점수(0-100)는 그대로 1차 필터로 유지하고, 다음 세 가지 독립 신호로
**가점/감점**만 적용합니다:

- **TRACE**: wall이 안정적(여러 스냅샷에서 거의 안 움직임)이면 그 레벨 기준 전략 신뢰도 ↑
- **Vol Term Structure**: backwardation(이벤트 리스크)이면 credit 전략 ↓, long vol 전략 ↑
- **HIRO Flow**: 실시간 딜러 압력 방향이 후보 방향과 일치하면 ↑, 충돌하면 ↓

3개 신호 중 2개 이상이 같은 방향으로 가점되면 `"A+ Setup (다중 신호 일치)"`로 표시됩니다.
이는 SpotGamma 자체에는 없는, 이 프로젝트만의 통합 컨빅션 레이어입니다.
