from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd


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


@dataclass
class Snapshot:
    stats: MarketStats
    option_df: pd.DataFrame
    candidates: list[TradeCandidate]
    scores: dict[str, Any]
    mental: MentalCheck
