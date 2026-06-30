from __future__ import annotations

from copy import deepcopy
from typing import Iterable

import numpy as np
import pandas as pd

from .models import MarketStats, TradeCandidate, TradeLeg
from .utils import env_bool, env_float, fmt_level, is_valid_number, round_to_step, safe_float


def _valid_mark(row) -> float:
    px = safe_float(row.get("mark"), np.nan)
    return float(px) if is_valid_number(px) and px > 0 else np.nan


def _candidate_options(
    df: pd.DataFrame,
    option_type: str,
    spot: float,
    min_dist: float,
    max_dist: float,
    dte_max: int | None = None,
) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    sub = df[df["type"] == option_type].copy()
    if sub.empty:
        return sub
    sub["mark_f"] = sub.apply(_valid_mark, axis=1)
    sub = sub[np.isfinite(sub["mark_f"]) & (sub["mark_f"] > 0)]
    if sub.empty:
        return sub
    sub["dist"] = (sub["strike"].astype(float) - float(spot)).abs()
    if option_type == "C":
        sub = sub[(sub["strike"] >= spot + min_dist) & (sub["strike"] <= spot + max_dist)]
    else:
        sub = sub[(sub["strike"] <= spot - min_dist) & (sub["strike"] >= spot - max_dist)]
    if sub.empty:
        return sub
    if dte_max is not None and "expiration" in sub.columns:
        today = pd.Timestamp.today().normalize()
        exp = pd.to_datetime(sub["expiration"], errors="coerce")
        sub["dte"] = (exp - today).dt.days.clip(lower=0)
        sub = sub[sub["dte"] <= dte_max]
    return sub


def select_option_by_premium(
    df: pd.DataFrame,
    option_type: str,
    spot: float,
    target_premium: float,
    min_dist: float,
    max_dist: float,
) -> pd.Series | None:
    """Pick a liquid near-spot option by premium, not by fixed far OTM strike.

    Scoring priorities:
    1. Mid/mark close to target premium.
    2. Distance not too far from spot.
    3. More open interest as a tie breaker.
    """
    sub = _candidate_options(df, option_type, spot, min_dist, max_dist, dte_max=None)
    if sub.empty:
        return None
    target = max(0.01, float(target_premium))
    sub = sub.copy()
    sub["premium_score"] = (sub["mark_f"] - target).abs() / target
    sub["dist_score"] = sub["dist"] / max(max_dist, 1.0)
    sub["oi_score"] = -np.log1p(pd.to_numeric(sub.get("open_interest", 0), errors="coerce").fillna(0)) / 20.0
    sub["score"] = sub["premium_score"] * 0.70 + sub["dist_score"] * 0.25 + sub["oi_score"] * 0.05
    sub = sub.sort_values(["score", "premium_score", "dist"])
    return sub.iloc[0]


def _find_short_leg(df: pd.DataFrame, long_row: pd.Series, width: float) -> pd.Series | None:
    option_type = str(long_row.get("type"))
    exp = str(long_row.get("expiration"))
    long_strike = safe_float(long_row.get("strike"), np.nan)
    if not is_valid_number(long_strike):
        return None
    short_strike = long_strike + width if option_type == "C" else long_strike - width
    sub = df[(df["type"] == option_type) & (df["expiration"].astype(str) == exp)].copy()
    if sub.empty:
        return None
    sub["dist"] = (sub["strike"].astype(float) - short_strike).abs()
    sub["mark_f"] = sub.apply(_valid_mark, axis=1)
    sub = sub[np.isfinite(sub["mark_f"])]
    if sub.empty:
        return None
    return sub.sort_values("dist").iloc[0]


def _leg_from_row(side: str, row: pd.Series, qty: int = 1) -> TradeLeg:
    return TradeLeg(
        side=side,
        option_type=str(row.get("type")),
        strike=float(row.get("strike")),
        expiration=str(row.get("expiration")),
        symbol=str(row.get("symbol")),
        qty=qty,
    )


def premium_aware_dual_debit(candidate: TradeCandidate, df: pd.DataFrame, stats: MarketStats) -> TradeCandidate:
    """Replace generic long-vol legs with premium-aware near-spot dual debit spreads."""
    if not env_bool("ENABLE_PREMIUM_AWARE_OPTION_SELECTION", True):
        return candidate
    if candidate.name not in {"Near-Spot Dual Debit Spread", "Long Strangle / Long Volatility"}:
        return candidate

    spot = float(stats.spot)
    em = safe_float(stats.expected_move_1d, 60.0)
    min_dist = env_float("PREMIUM_SELECT_MIN_DISTANCE_PTS", 15.0)
    max_dist = env_float("PREMIUM_SELECT_MAX_DISTANCE_PTS", 55.0)
    if is_valid_number(em) and em > 0:
        max_dist = min(max_dist, max(min_dist + 5.0, em * env_float("PREMIUM_SELECT_EM_FRACTION", 0.55)))
    target = env_float("LONG_VOL_LEG_TARGET_PREMIUM", 2.0)
    width = env_float("MAX_SPREAD_WIDTH", 15.0)

    call_long = select_option_by_premium(df, "C", spot, target, min_dist, max_dist)
    put_long = select_option_by_premium(df, "P", spot, target, min_dist, max_dist)
    if call_long is None or put_long is None:
        return candidate
    call_short = _find_short_leg(df, call_long, width)
    put_short = _find_short_leg(df, put_long, width)
    if call_short is None or put_short is None:
        return candidate

    new = deepcopy(candidate)
    new.name = "Premium-Aware Dual Debit Spread"
    new.direction = "Long volatility / premium-aware two-sided"
    new.legs = [
        _leg_from_row("BUY", call_long), _leg_from_row("SELL", call_short),
        _leg_from_row("BUY", put_long), _leg_from_row("SELL", put_short),
    ]

    call_debit = _valid_mark(call_long) - _valid_mark(call_short)
    put_debit = _valid_mark(put_long) - _valid_mark(put_short)
    total_debit = max(0.0, call_debit) + max(0.0, put_debit)
    new.structure = (
        f"{fmt_level(call_long['strike'])}/{fmt_level(call_short['strike'])} Call debit "
        f"+ {fmt_level(put_long['strike'])}/{fmt_level(put_short['strike'])} Put debit. "
        f"Premium-aware target: long legs near ${target:.2f}; est. total debit ≈ ${total_debit:.2f}. Far OTM strangle 금지."
    )
    new.use_when = "Strong negative gamma with unconfirmed direction; buy convexity near spot using premium-aware strikes."
    new.rationale = (
        "Recent paper trades showed far OTM strangles lost despite intraday range. "
        "This selector chooses nearer options by target premium and caps strike distance from spot."
    )
    return new


def apply_premium_selection(df: pd.DataFrame, stats: MarketStats, candidates: list[TradeCandidate]) -> list[TradeCandidate]:
    if not env_bool("ENABLE_PREMIUM_AWARE_OPTION_SELECTION", True):
        return candidates
    adjusted: list[TradeCandidate] = []
    for c in candidates:
        adjusted.append(premium_aware_dual_debit(c, df, stats))
    # Make sure premium-aware dual debit remains ahead of generic long-vol if scores tie.
    adjusted.sort(key=lambda c: (int(c.score), 1 if c.name == "Premium-Aware Dual Debit Spread" else 0), reverse=True)
    for i, c in enumerate(adjusted, start=1):
        c.rank = i
    return adjusted
