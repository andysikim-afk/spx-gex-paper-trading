from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import pandas as pd


# ── 기존 모델 (GEX 코어) ──────────────────────────────────────────────────

@dataclass
class OptionRow:
    expiration: date
    strike: float
    option_type: str  # C or P
    symbol: str
    streamer_symbol: str = ""
    multiplier: int = 100


@dataclass
class MarketStats:
    symbol: str
    spot: float
    ref_spx: float | None
    net_gex: float
    call_gex: float
    put_gex: float
    call_oi: float
    put_oi: float
    call_wall: float | None
    put_wall: float | None
    zero_gamma: float | None
    expected_move_1d: float
    atm_iv: float | None = None
    zero_gamma_raw: float | None = None
    zero_gamma_method: str = "unavailable"
    rows: int = 0
    rows_with_oi: int = 0

    @property
    def regime(self) -> str:
        if self.net_gex <= -20e9:
            return "Strong Negative Gamma"
        if self.net_gex < 0:
            return "Negative Gamma"
        if self.net_gex >= 20e9:
            return "Strong Positive Gamma"
        return "Positive Gamma"


@dataclass
class TradeLeg:
    side: str  # BUY or SELL
    option_type: str  # C or P
    strike: float
    expiration: str | None = None
    symbol: str | None = None
    qty: int = 1
    entry_price: float | None = None
    current_price: float | None = None


@dataclass
class TradeCandidate:
    name: str
    score: int
    direction: str
    use_when: str
    structure: str
    target: str
    invalidation: str
    rationale: str
    max_loss: str
    recommended_dte: str
    dte_reason: str
    legs: list[TradeLeg] = field(default_factory=list)
    rank: int = 0


@dataclass
class MentalCheck:
    confidence: str
    fomo_risk: str
    tilt_risk: str
    suggested_size: float
    note: str


# ── 신규: TRACE (지지/저항 시계열) ────────────────────────────────────────

@dataclass
class GexSnapshotPoint:
    """시계열 저장용 단일 시점 GEX 스냅샷 (TRACE 차트의 한 점)."""
    timestamp_utc: str
    spot: float
    net_gex: float
    call_wall: float | None
    put_wall: float | None
    zero_gamma: float | None
    regime: str


@dataclass
class TraceHistory:
    """오늘 하루 누적된 GEX 시계열. 지지/저항 강도 변화를 추적."""
    points: list[GexSnapshotPoint] = field(default_factory=list)

    def call_wall_stability(self) -> float:
        """최근 N개 포인트에서 call_wall이 얼마나 안 움직였는지 (0=불안정, 1=완전고정)."""
        walls = [p.call_wall for p in self.points[-12:] if p.call_wall is not None]
        if len(walls) < 2:
            return 0.0
        spread = max(walls) - min(walls)
        avg = sum(walls) / len(walls)
        if avg == 0:
            return 0.0
        return max(0.0, 1.0 - (spread / avg) * 20.0)

    def put_wall_stability(self) -> float:
        walls = [p.put_wall for p in self.points[-12:] if p.put_wall is not None]
        if len(walls) < 2:
            return 0.0
        spread = max(walls) - min(walls)
        avg = sum(walls) / len(walls)
        if avg == 0:
            return 0.0
        return max(0.0, 1.0 - (spread / avg) * 20.0)


# ── 신규: Volatility Dashboard (term structure) ──────────────────────────

@dataclass
class TermPoint:
    expiration: str
    dte: int
    atm_iv: float
    straddle_price: float | None = None
    implied_move_pts: float | None = None


@dataclass
class VolTermStructure:
    points: list[TermPoint] = field(default_factory=list)

    @property
    def is_inverted(self) -> bool:
        """단기 IV가 장기 IV보다 높으면 역전 (이벤트 리스크 신호)."""
        if len(self.points) < 2:
            return False
        sorted_pts = sorted(self.points, key=lambda p: p.dte)
        return sorted_pts[0].atm_iv > sorted_pts[-1].atm_iv

    @property
    def front_back_spread(self) -> float | None:
        if len(self.points) < 2:
            return None
        sorted_pts = sorted(self.points, key=lambda p: p.dte)
        return sorted_pts[0].atm_iv - sorted_pts[-1].atm_iv


# ── 신규: HIRO 스타일 실시간 플로우 ───────────────────────────────────────

@dataclass
class FlowTick:
    timestamp_utc: str
    symbol: str
    strike: float
    option_type: str
    price: float
    size: int
    bid: float | None
    ask: float | None
    side: str  # "BUY", "SELL", "UNKNOWN" — Lee-Ready 근사
    notional: float
    delta_hedge_estimate: float  # 딜러가 헤지해야 할 추정 델타 노출 (sign 포함)


@dataclass
class FlowSummary:
    """일정 시간 윈도우 동안 누적된 net flow 압력."""
    window_start_utc: str
    window_end_utc: str
    call_buy_notional: float = 0.0
    call_sell_notional: float = 0.0
    put_buy_notional: float = 0.0
    put_sell_notional: float = 0.0
    net_dealer_delta_pressure: float = 0.0  # 양수=딜러 매수 헤지 압력, 음수=매도 압력
    tick_count: int = 0

    @property
    def net_call_flow(self) -> float:
        return self.call_buy_notional - self.call_sell_notional

    @property
    def net_put_flow(self) -> float:
        return self.put_buy_notional - self.put_sell_notional

    @property
    def bias(self) -> str:
        total = abs(self.net_call_flow) + abs(self.net_put_flow)
        if total < 1.0:
            return "Neutral"
        call_bullish = self.net_call_flow > 0
        put_bearish = self.net_put_flow < 0  # put 매도는 변동성 죽이는 베어 헤지 청산
        if call_bullish and self.net_dealer_delta_pressure > 0:
            return "Bullish Flow"
        if not call_bullish and self.net_dealer_delta_pressure < 0:
            return "Bearish Flow"
        return "Mixed Flow"


# ── 신규: Options Calculator ──────────────────────────────────────────────

@dataclass
class GreeksResult:
    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float
    price_estimate: float


@dataclass
class ScenarioResult:
    spot_move_pts: float
    days_forward: int
    iv_change_pts: float
    pnl: float
    new_price: float
    new_delta: float
    new_gamma: float


# ── 통합 Snapshot ──────────────────────────────────────────────────────────

@dataclass
class Snapshot:
    stats: MarketStats
    option_df: pd.DataFrame
    candidates: list[TradeCandidate]
    scores: dict[str, Any]
    mental: MentalCheck
    trace: TraceHistory | None = None
    vol_term: VolTermStructure | None = None
    flow: FlowSummary | None = None
