from __future__ import annotations

import asyncio
import os
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from .models import MarketStats, OptionRow, Snapshot
from .strategy import mental_check, rank_trades, validate_zero_gamma
from .option_selector import apply_premium_selection
from .utils import bs_gamma, env_float, env_int, getattr_any, is_valid_number, normalize_iv, safe_float
from . import trace as trace_mod
from .volatility_dashboard import build_term_structure
from .hiro_flow import build_symbol_meta, stream_flow_ticks, summarize_flow

load_dotenv()

try:
    from tastytrade import DXLinkStreamer, Session
    from tastytrade.dxfeed import Greeks
    try:
        from tastytrade.dxfeed import Summary
    except Exception:
        Summary = None
    from tastytrade.instruments import NestedOptionChain
    from tastytrade.market_data import get_market_data, get_market_data_by_type
    from tastytrade.order import InstrumentType
except Exception as exc:  # pragma: no cover
    DXLinkStreamer = Session = Greeks = Summary = NestedOptionChain = None
    get_market_data = get_market_data_by_type = None
    InstrumentType = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


def create_session() -> Any:
    if IMPORT_ERROR:
        raise RuntimeError(f"tastytrade import failed: {IMPORT_ERROR}")
    secret = os.getenv("TASTY_CLIENT_SECRET")
    refresh = os.getenv("TASTY_REFRESH_TOKEN")
    if not secret or not refresh:
        raise RuntimeError("Set TASTY_CLIENT_SECRET and TASTY_REFRESH_TOKEN in .env")
    return Session(secret, refresh)


def iter_chains(chain_response: Any) -> list[Any]:
    if chain_response is None:
        return []
    if isinstance(chain_response, (list, tuple)):
        return list(chain_response)
    items = getattr_any(chain_response, ["items", "data"], None)
    if isinstance(items, (list, tuple)):
        return list(items)
    return [chain_response]


def chain_to_rows(chain_response: Any, max_dte: int) -> list[OptionRow]:
    today = date.today()
    rows: list[OptionRow] = []
    for chain in iter_chains(chain_response):
        expirations = getattr_any(chain, ["expirations"], []) or []
        multiplier = int(safe_float(getattr_any(chain, ["shares_per_contract", "sharesPerContract", "shares-per-contract"], 100), 100))
        for exp in expirations:
            exp_date = getattr_any(exp, ["expiration_date", "expirationDate", "expiration", "expiration-date"], None)
            if exp_date is None:
                continue
            if isinstance(exp_date, str):
                exp_date = date.fromisoformat(exp_date[:10])
            dte = (exp_date - today).days
            if dte < 0 or dte > max_dte:
                continue
            for strike_obj in getattr_any(exp, ["strikes"], []) or []:
                strike = safe_float(getattr_any(strike_obj, ["strike_price", "strikePrice", "strike", "strike-price"]))
                call_symbol = getattr_any(strike_obj, ["call"], None)
                put_symbol = getattr_any(strike_obj, ["put"], None)
                call_streamer = getattr_any(strike_obj, ["call_streamer_symbol", "callStreamerSymbol", "call-streamer-symbol"], "")
                put_streamer = getattr_any(strike_obj, ["put_streamer_symbol", "putStreamerSymbol", "put-streamer-symbol"], "")
                if is_valid_number(strike):
                    if call_symbol:
                        rows.append(OptionRow(exp_date, float(strike), "C", str(call_symbol), str(call_streamer or call_symbol), multiplier))
                    if put_symbol:
                        rows.append(OptionRow(exp_date, float(strike), "P", str(put_symbol), str(put_streamer or put_symbol), multiplier))
    return rows


def md_price(md: Any) -> float:
    return safe_float(getattr_any(md, ["mark", "mid", "last", "close"]), np.nan)


async def fetch_spot(session: Any, symbol: str) -> tuple[float, float | None]:
    sym = symbol.upper()
    ref_spx = None
    if sym in {"SPX", "NDX", "RUT", "VIX"}:
        data = await get_market_data_by_type(session, indices=[sym])
        if data:
            px = md_price(data[0])
            if is_valid_number(px) and px > 0:
                return px, None
        if sym == "SPX":
            spy_md = await get_market_data(session, "SPY", InstrumentType.EQUITY)
            spy = md_price(spy_md)
            if is_valid_number(spy) and spy > 0:
                ref_spx = spy * 10.0
                return ref_spx, ref_spx
        raise RuntimeError(f"No spot market data returned for {sym}; fallback unavailable")
    md = await get_market_data(session, sym, InstrumentType.EQUITY)
    px = md_price(md)
    if is_valid_number(px) and px > 0:
        return px, None
    raise RuntimeError(f"No spot market data returned for {sym}")


async def fetch_ref_spx(session: Any) -> float | None:
    try:
        spy_md = await get_market_data(session, "SPY", InstrumentType.EQUITY)
        spy = md_price(spy_md)
        if is_valid_number(spy) and spy > 0:
            return spy * 10.0
    except Exception:
        pass
    return None


async def fetch_chain(session: Any, symbol: str, max_dte: int) -> list[OptionRow]:
    chain = await NestedOptionChain.get(session, symbol.upper())
    rows = chain_to_rows(chain, max_dte)
    if not rows:
        raise RuntimeError(f"No option rows parsed for {symbol}")
    return rows


def market_data_to_dict(md: Any) -> dict[str, Any]:
    return {
        "symbol": getattr_any(md, ["symbol"]),
        "mark": getattr_any(md, ["mark"]),
        "mid": getattr_any(md, ["mid"]),
        "last": getattr_any(md, ["last"]),
        "close": getattr_any(md, ["close"]),
        "volume": getattr_any(md, ["volume"]),
        "implied_volatility": getattr_any(md, ["implied_volatility", "impliedVolatility", "volatility"]),
        "open_interest": getattr_any(md, ["open_interest", "openInterest", "openInterestQuantity", "open_interest_quantity"]),
    }


async def fetch_market_data(session: Any, rows: list[OptionRow]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    symbols = [r.symbol for r in rows]
    for i in range(0, len(symbols), 250):
        try:
            batch = await get_market_data_by_type(session, options=symbols[i:i+250])
        except Exception:
            batch = []
        for md in batch or []:
            d = market_data_to_dict(md)
            if d.get("symbol"):
                out[str(d["symbol"])] = d
    return out


def select_rows_for_stream(rows: list[OptionRow], spot: float) -> tuple[list[OptionRow], list[OptionRow]]:
    max_g = env_int("MAX_GREEKS_STREAM_SYMBOLS", 60)
    max_s = env_int("MAX_SUMMARY_STREAM_SYMBOLS", 500)
    def dte(r: OptionRow) -> int:
        return max(0, (r.expiration - date.today()).days)
    rows_g = sorted(rows, key=lambda r: (abs(r.strike - spot), dte(r)))[:max_g]
    rows_s = sorted(rows, key=lambda r: (dte(r), abs(r.strike - spot)))[:max_s]
    return rows_g, rows_s


async def fetch_greeks_stream(session: Any, rows: list[OptionRow], seconds: int) -> dict[str, Any]:
    if not rows or DXLinkStreamer is None or Greeks is None or os.getenv("DISABLE_DXLINK", "0") == "1":
        return {}
    symbols = [r.streamer_symbol for r in rows if r.streamer_symbol]
    out: dict[str, Any] = {}
    chunk = max(1, env_int("STREAM_CHUNK_SIZE", 5))
    delay = env_float("STREAM_SUBSCRIBE_DELAY_SEC", 0.35)
    async with DXLinkStreamer(session) as streamer:
        for i in range(0, len(symbols), chunk):
            await streamer.subscribe(Greeks, symbols[i:i+chunk])
            if delay:
                await asyncio.sleep(delay)
        deadline = asyncio.get_event_loop().time() + seconds
        async for event in streamer.listen(Greeks):
            sym = getattr_any(event, ["event_symbol", "eventSymbol"])
            if sym:
                out[str(sym)] = event
            if len(out) >= len(symbols) or asyncio.get_event_loop().time() > deadline:
                break
    return out


async def fetch_summary_stream(session: Any, rows: list[OptionRow], seconds: int) -> dict[str, Any]:
    if not rows or DXLinkStreamer is None or Summary is None or os.getenv("DISABLE_DXLINK", "0") == "1":
        return {}
    symbols = [r.streamer_symbol for r in rows if r.streamer_symbol]
    out: dict[str, Any] = {}
    chunk = max(1, env_int("SUMMARY_STREAM_CHUNK_SIZE", 5))
    delay = env_float("SUMMARY_STREAM_SUBSCRIBE_DELAY_SEC", 0.35)
    async with DXLinkStreamer(session) as streamer:
        for i in range(0, len(symbols), chunk):
            await streamer.subscribe(Summary, symbols[i:i+chunk])
            if delay:
                await asyncio.sleep(delay)
        deadline = asyncio.get_event_loop().time() + seconds
        async for event in streamer.listen(Summary):
            sym = getattr_any(event, ["event_symbol", "eventSymbol"])
            if sym:
                out[str(sym)] = event
            if len(out) >= len(symbols) or asyncio.get_event_loop().time() > deadline:
                break
    return out


def build_frame(rows: list[OptionRow], market: dict[str, dict[str, Any]], greeks: dict[str, Any], summaries: dict[str, Any], spot: float) -> pd.DataFrame:
    default_iv = normalize_iv(os.getenv("DEFAULT_GEX_IV", "0.268"))
    ivs: list[float] = []
    for r in rows:
        md = market.get(r.symbol, {})
        g = greeks.get(r.streamer_symbol)
        iv = normalize_iv(getattr_any(g, ["volatility", "vol"], np.nan))
        if not is_valid_number(iv):
            iv = normalize_iv(md.get("implied_volatility"))
        if is_valid_number(iv) and iv > 0:
            ivs.append(iv)
    global_iv = float(np.nanmedian(ivs)) if ivs else default_iv

    recs = []
    for r in rows:
        md = market.get(r.symbol, {})
        g = greeks.get(r.streamer_symbol)
        sm = summaries.get(r.streamer_symbol)
        mark = safe_float(getattr_any(md, ["mark", "mid", "last", "close"]), np.nan)
        iv = normalize_iv(getattr_any(g, ["volatility", "vol"], np.nan))
        if not is_valid_number(iv):
            iv = normalize_iv(md.get("implied_volatility"))
        if not is_valid_number(iv):
            iv = global_iv
        gamma = safe_float(getattr_any(g, ["gamma"], np.nan), np.nan)
        if not is_valid_number(gamma):
            gamma = bs_gamma(spot, r.strike, (r.expiration - date.today()).days, iv)
        oi = safe_float(getattr_any(sm, ["open_interest", "openInterest", "open-interest"], np.nan), np.nan)
        if not is_valid_number(oi):
            oi = safe_float(md.get("open_interest"), 0.0)
        sign = 1.0 if r.option_type == "C" else -1.0
        gex = sign * gamma * max(0.0, oi) * r.multiplier * (spot ** 2) * 0.01 if is_valid_number(gamma) else 0.0
        recs.append({
            "expiration": r.expiration.isoformat(), "strike": r.strike, "type": r.option_type,
            "symbol": r.symbol, "streamer_symbol": r.streamer_symbol, "mark": mark,
            "iv": iv, "gamma": gamma, "open_interest": oi, "gex": gex,
            "call_gex": gex if r.option_type == "C" else 0.0,
            "put_gex": gex if r.option_type == "P" else 0.0,
        })
    return pd.DataFrame(recs)


def projected_net_gex(df: pd.DataFrame, price: float) -> float:
    total = 0.0
    for _, r in df.iterrows():
        oi = safe_float(r.get("open_interest"), 0.0)
        if oi <= 0:
            continue
        iv = safe_float(r.get("iv"), np.nan)
        gamma = bs_gamma(price, safe_float(r.get("strike")), 0, iv)
        if not is_valid_number(gamma):
            gamma = safe_float(r.get("gamma"), 0.0)
        sign = 1.0 if r.get("type") == "C" else -1.0
        total += sign * gamma * oi * 100.0 * (price ** 2) * 0.01
    return float(total)


def find_zero_gamma(df: pd.DataFrame, spot: float) -> float | None:
    if df.empty or not is_valid_number(spot) or spot <= 0:
        return None
    lo, hi = spot * 0.85, spot * 1.15
    grid = np.linspace(lo, hi, env_int("ZERO_GAMMA_GRID", 61))
    vals = np.array([projected_net_gex(df, p) for p in grid], dtype=float)
    if not np.isfinite(vals).any():
        return None
    signs = np.sign(vals)
    flips = []
    for i in range(len(grid) - 1):
        if not np.isfinite(vals[i]) or not np.isfinite(vals[i+1]):
            continue
        if signs[i] == 0:
            flips.append(float(grid[i]))
        elif signs[i] != signs[i+1]:
            y0, y1 = vals[i], vals[i+1]
            x0, x1 = grid[i], grid[i+1]
            flips.append(float(x0 + (0-y0)*(x1-x0)/(y1-y0)) if y1 != y0 else float((x0+x1)/2))
    if not flips:
        return None
    return min(flips, key=lambda x: abs(x - spot))


def aggregate(df: pd.DataFrame, symbol: str, spot: float, ref_spx: float | None) -> MarketStats:
    if df.empty:
        raise RuntimeError("empty option frame")
    call_gex = float(df["call_gex"].sum())
    put_gex = float(df["put_gex"].sum())
    net_gex = call_gex + put_gex
    call_by = df[df["type"] == "C"].groupby("strike")["call_gex"].sum()
    put_by = df[df["type"] == "P"].groupby("strike")["put_gex"].sum().abs()
    call_win = call_by[(call_by.index >= spot * 0.97) & (call_by.index <= spot * 1.10)]
    put_win = put_by[(put_by.index >= spot * 0.90) & (put_by.index <= spot * 1.03)]
    call_wall = float(call_win.idxmax()) if len(call_win) and call_win.max() > 0 else None
    put_wall = float(put_win.idxmax()) if len(put_win) and put_win.max() > 0 else None
    raw_zg = find_zero_gamma(df, spot)
    zg, method = validate_zero_gamma(raw_zg, spot)
    atm = df.iloc[(df["strike"] - spot).abs().argsort()[:10]]
    atm_iv = float(np.nanmedian(atm["iv"])) if len(atm) else None
    move = spot * (atm_iv or env_float("DEFAULT_GEX_IV", 0.268)) / np.sqrt(252.0)
    return MarketStats(
        symbol=symbol.upper(), spot=spot, ref_spx=ref_spx,
        net_gex=net_gex, call_gex=call_gex, put_gex=put_gex,
        call_oi=float(df.loc[df["type"] == "C", "open_interest"].sum()),
        put_oi=float(df.loc[df["type"] == "P", "open_interest"].sum()),
        call_wall=call_wall, put_wall=put_wall, zero_gamma=zg, zero_gamma_raw=raw_zg,
        zero_gamma_method=method, expected_move_1d=float(move), atm_iv=atm_iv,
        rows=len(df), rows_with_oi=int((df["open_interest"] > 0).sum()),
    )



async def load_snapshot(
    symbol: str = "SPX",
    max_dte: int = 45,
    strike_window_pct: float = 0.08,
    stream_seconds: int = 5,
    enable_trace: bool = True,
    enable_vol_term: bool = True,
    term_max_dte: int = 60,
    term_strike_window_pct: float = 0.03,
    enable_flow: bool = False,
    flow_seconds: int = 20,
) -> Snapshot:
    """
    통합 스냅샷 로더.

    - GEX/전략 코어는 기존과 동일 (max_dte, strike_window_pct 기준)
    - enable_vol_term=True면 term_max_dte까지 더 넓게 체인을 받아 term structure 생성
      (ATM 근처만 필요하므로 term_strike_window_pct로 좁게 필터링해 비용 절감)
    - enable_trace=True면 현재 스냅샷을 TRACE 히스토리에 기록
    - enable_flow=True면 HIRO 스타일 실시간 플로우를 flow_seconds만큼 스트리밍 (비용이 큼, 기본 비활성)
    """
    session = create_session()
    spot, fallback_ref = await fetch_spot(session, symbol)
    ref = await fetch_ref_spx(session) if symbol.upper() == "SPX" else None
    ref_spx = ref or fallback_ref

    rows_all = await fetch_chain(session, symbol, max(max_dte, term_max_dte if enable_vol_term else max_dte))

    rows = [r for r in rows_all if spot * (1 - strike_window_pct) <= r.strike <= spot * (1 + strike_window_pct) and (r.expiration - date.today()).days <= max_dte]
    if not rows:
        raise RuntimeError("No option rows remain after filters")

    market = await fetch_market_data(session, rows)
    rows_g, rows_s = select_rows_for_stream(rows, spot)
    greeks, summaries = {}, {}
    if os.getenv("DISABLE_DXLINK", "0") != "1":
        try:
            greeks = await fetch_greeks_stream(session, rows_g, stream_seconds)
        except Exception:
            greeks = {}
        try:
            summaries = await fetch_summary_stream(session, rows_s, stream_seconds)
        except Exception:
            summaries = {}
    df = build_frame(rows, market, greeks, summaries, spot)
    stats = aggregate(df, symbol, spot, ref_spx)
    scores, candidates = rank_trades(stats)
    candidates = apply_premium_selection(df, stats, candidates)
    mental = mental_check(stats, scores, candidates)

    # ── TRACE: 현재 시점을 시계열에 기록하고 히스토리 로드 ──
    trace_history = None
    if enable_trace:
        try:
            trace_mod.append_point(stats)
            trace_history = trace_mod.load_today_history()
        except Exception:
            trace_history = None

    # ── Volatility Term Structure: 더 넓은 만기 범위로 ATM 옵션만 추출 ──
    vol_term = None
    if enable_vol_term:
        try:
            term_rows = [
                r for r in rows_all
                if spot * (1 - term_strike_window_pct) <= r.strike <= spot * (1 + term_strike_window_pct)
            ]
            term_market = await fetch_market_data(session, term_rows)
            term_rows_g, term_rows_s = select_rows_for_stream(term_rows, spot)
            term_greeks, term_summaries = {}, {}
            if os.getenv("DISABLE_DXLINK", "0") != "1":
                try:
                    term_greeks = await fetch_greeks_stream(session, term_rows_g, max(2, stream_seconds // 2))
                except Exception:
                    term_greeks = {}
            term_df = build_frame(term_rows, term_market, term_greeks, term_summaries, spot)
            vol_term = build_term_structure(term_df, spot)
        except Exception:
            vol_term = None

    # ── HIRO Flow: 기본 비활성 (비용이 크므로 명시적 호출 시에만) ──
    flow = None
    if enable_flow:
        try:
            meta = build_symbol_meta(df, spot, max_symbols=env_int("FLOW_MAX_SYMBOLS", 60))
            ticks = await stream_flow_ticks(session, list(meta.keys()), meta, seconds=flow_seconds)
            flow = summarize_flow(ticks)
        except Exception:
            flow = None

    return Snapshot(
        stats=stats, option_df=df, candidates=candidates, scores=scores, mental=mental,
        trace=trace_history, vol_term=vol_term, flow=flow,
    )
