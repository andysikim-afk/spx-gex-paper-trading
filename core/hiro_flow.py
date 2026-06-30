"""
HIRO 스타일 — 실시간 옵션 체결 플로우로부터 딜러 헤징 압력 추정.

SpotGamma의 "Enhanced HIRO" 데모에 대응. 핵심 아이디어:
1. DXLink의 Trade 이벤트로 SPX 옵션 체결을 실시간 스트리밍
2. 체결가가 bid/ask 중 어디에 더 가까운지로 매수자 주도(aggressor) 추정 (Lee-Ready 알고리즘 근사)
3. 콜 매수 / 풋 매도 = 딜러가 델타를 매수해서 헤지해야 함 → "Bullish Flow"
   콜 매도 / 풋 매수 = 딜러가 델타를 매도해서 헤지해야 함 → "Bearish Flow"
4. 일정 시간 윈도우로 누적해서 net dealer delta pressure 계산

주의: SpotGamma의 정확한 알고리즘은 비공개이며, 이는 공개된 시장미시구조 이론
(Lee-Ready tick rule)에 기반한 근사치입니다. 완전히 동일한 수치는 기대할 수 없습니다.
"""
from __future__ import annotations

import asyncio
import os
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from .models import FlowSummary, FlowTick
from .options_calculator import full_greeks
from .utils import env_float, env_int, getattr_any, is_valid_number, safe_float

try:
    from tastytrade import DXLinkStreamer
    from tastytrade.dxfeed import Trade, Quote
except Exception:
    DXLinkStreamer = None
    Trade = None
    Quote = None


def classify_aggressor(trade_price: float, bid: float, ask: float) -> str:
    """
    Lee-Ready tick rule 근사:
    - 체결가가 ask에 더 가까우면 매수자 주도(BUY) — 시장가 매수가 체결됨
    - 체결가가 bid에 더 가까우면 매도자 주도(SELL)
    - 정확히 중간이면 UNKNOWN
    """
    if not all(is_valid_number(x) for x in [trade_price, bid, ask]) or ask <= bid:
        return "UNKNOWN"
    mid = (bid + ask) / 2.0
    threshold = (ask - bid) * 0.1  # mid 근처 10% 구간은 미분류
    if trade_price > mid + threshold:
        return "BUY"
    if trade_price < mid - threshold:
        return "SELL"
    return "UNKNOWN"


def estimate_dealer_delta_pressure(option_type: str, aggressor_side: str, delta: float, size: int, multiplier: int = 100) -> float:
    """
    고객이 BUY/SELL 했을 때 딜러(매도 상대방)가 헤지해야 하는 델타 방향 추정.

    고객이 콜을 사면(BUY) → 딜러는 콜을 팔았으므로 숏 델타 보유 → 델타를 매수해서 헤지 → +압력(bullish)
    고객이 콜을 팔면(SELL) → 딜러는 콜을 샀으므로 롱 델타 보유 → 델타를 매도해서 헤지 → -압력(bearish)
    고객이 풋을 사면(BUY) → 딜러는 풋을 팔았으므로 롱 델타(풋 delta가 음수라 -(-)=+지만 실제론 매도헤지) → -압력
    고객이 풋을 팔면(SELL) → 딜러는 풋을 샀으므로 숏 델타 → 매수헤지 → +압력
    """
    if aggressor_side == "UNKNOWN":
        return 0.0

    customer_sign = 1.0 if aggressor_side == "BUY" else -1.0
    # 딜러는 고객과 반대 포지션을 가짐. 딜러가 헤지로 사야 할 delta = -customer_delta_position
    customer_delta_position = customer_sign * delta * size * multiplier
    dealer_hedge_pressure = -customer_delta_position
    return float(dealer_hedge_pressure)


def market_data_to_quote(md: Any) -> tuple[float, float]:
    bid = safe_float(getattr_any(md, ["bid_price", "bidPrice", "bid"]), np.nan)
    ask = safe_float(getattr_any(md, ["ask_price", "askPrice", "ask"]), np.nan)
    return bid, ask


async def stream_flow_ticks(
    session: Any,
    symbols: list[str],
    symbol_meta: dict[str, dict],
    seconds: int = 30,
) -> list[FlowTick]:
    """
    DXLink Trade 이벤트를 구독해서 실시간 체결을 FlowTick으로 변환.

    symbol_meta: {streamer_symbol: {"strike":..., "option_type":..., "iv":..., "spot":..., "dte_days":...}}
    """
    if DXLinkStreamer is None or Trade is None or os.getenv("DISABLE_DXLINK", "0") == "1":
        return []

    ticks: list[FlowTick] = []
    quotes: dict[str, tuple[float, float]] = {}
    chunk = max(1, env_int("FLOW_STREAM_CHUNK_SIZE", 10))

    async with DXLinkStreamer(session) as streamer:
        for i in range(0, len(symbols), chunk):
            batch = symbols[i:i + chunk]
            await streamer.subscribe(Trade, batch)
            if Quote is not None:
                await streamer.subscribe(Quote, batch)
            await asyncio.sleep(0.2)

        deadline = asyncio.get_event_loop().time() + seconds

        async def consume_quotes():
            if Quote is None:
                return
            async for q in streamer.listen(Quote):
                sym = getattr_any(q, ["event_symbol", "eventSymbol"])
                bid, ask = market_data_to_quote(q)
                if sym:
                    quotes[str(sym)] = (bid, ask)
                if asyncio.get_event_loop().time() > deadline:
                    break

        async def consume_trades():
            async for t in streamer.listen(Trade):
                sym = str(getattr_any(t, ["event_symbol", "eventSymbol"], ""))
                meta = symbol_meta.get(sym)
                if not meta:
                    if asyncio.get_event_loop().time() > deadline:
                        break
                    continue

                price = safe_float(getattr_any(t, ["price"]), np.nan)
                size = int(safe_float(getattr_any(t, ["size"], 0), 0))
                bid, ask = quotes.get(sym, (np.nan, np.nan))
                aggressor = classify_aggressor(price, bid, ask)

                g = full_greeks(
                    spot=meta["spot"], strike=meta["strike"], dte_days=meta["dte_days"],
                    iv=meta["iv"], option_type=meta["option_type"],
                )
                pressure = estimate_dealer_delta_pressure(
                    meta["option_type"], aggressor, g.delta if is_valid_number(g.delta) else 0.0, size,
                )

                ticks.append(FlowTick(
                    timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    symbol=sym, strike=meta["strike"], option_type=meta["option_type"],
                    price=price, size=size, bid=bid, ask=ask, side=aggressor,
                    notional=float(price * size * 100) if is_valid_number(price) else 0.0,
                    delta_hedge_estimate=pressure,
                ))

                if asyncio.get_event_loop().time() > deadline:
                    break

        await asyncio.gather(consume_quotes(), consume_trades())

    return ticks


def summarize_flow(ticks: list[FlowTick]) -> FlowSummary:
    """누적된 tick들로부터 FlowSummary 집계."""
    if not ticks:
        now = datetime.now(timezone.utc).isoformat()
        return FlowSummary(window_start_utc=now, window_end_utc=now)

    summary = FlowSummary(
        window_start_utc=ticks[0].timestamp_utc,
        window_end_utc=ticks[-1].timestamp_utc,
    )
    for t in ticks:
        if t.option_type == "C":
            if t.side == "BUY":
                summary.call_buy_notional += t.notional
            elif t.side == "SELL":
                summary.call_sell_notional += t.notional
        elif t.option_type == "P":
            if t.side == "BUY":
                summary.put_buy_notional += t.notional
            elif t.side == "SELL":
                summary.put_sell_notional += t.notional
        summary.net_dealer_delta_pressure += t.delta_hedge_estimate
        summary.tick_count += 1

    return summary


def ticks_to_dataframe(ticks: list[FlowTick]) -> pd.DataFrame:
    if not ticks:
        return pd.DataFrame(columns=["timestamp_utc", "symbol", "strike", "option_type", "price", "size", "side", "notional", "delta_hedge_estimate"])
    return pd.DataFrame([t.__dict__ for t in ticks])


def build_symbol_meta(option_df: pd.DataFrame, spot: float, max_symbols: int = 60) -> dict[str, dict]:
    """option_df에서 ATM 근처 심볼들로 symbol_meta 딕셔너리 생성 (스트리밍 대상 선정)."""
    if option_df.empty:
        return {}
    work = option_df.copy()
    work["dist"] = (work["strike"].astype(float) - float(spot)).abs()
    work = work.sort_values("dist").head(max_symbols)

    today = pd.Timestamp.today().normalize()
    work["exp_dt"] = pd.to_datetime(work["expiration"], errors="coerce")
    work["dte"] = (work["exp_dt"] - today).dt.days.clip(lower=0)

    meta = {}
    for _, row in work.iterrows():
        sym = row.get("streamer_symbol") or row.get("symbol")
        if not sym:
            continue
        meta[str(sym)] = {
            "strike": float(row["strike"]),
            "option_type": str(row["type"]),
            "iv": safe_float(row.get("iv"), 0.20),
            "spot": float(spot),
            "dte_days": max(float(row.get("dte", 1)), 0.5),
        }
    return meta
