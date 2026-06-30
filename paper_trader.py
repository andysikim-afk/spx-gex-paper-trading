from __future__ import annotations

import csv
import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.models import TradeCandidate, TradeLeg
from core.utils import env_bool, fmt_price, is_valid_number, safe_float

STATE_FILE = Path(os.getenv("PAPER_STATE_FILE", "paper_trade_state.json"))
CSV_FILE = Path(os.getenv("PAPER_CSV_FILE", "paper_trades.csv"))


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def today_key() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def load_state() -> dict[str, Any] | None:
    if not STATE_FILE.exists():
        return None
    try:
        with STATE_FILE.open("r") as f:
            return json.load(f)
    except Exception:
        return None


def save_state(state: dict[str, Any]) -> None:
    tmp = STATE_FILE.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    tmp.replace(STATE_FILE)


def clear_state() -> None:
    try:
        STATE_FILE.unlink()
    except FileNotFoundError:
        pass


def nearest_option(df: pd.DataFrame, strike: float, option_type: str) -> pd.Series | None:
    if df.empty:
        return None
    sub = df[df["type"] == option_type].copy()
    if sub.empty:
        return None
    sub["_dist"] = (sub["strike"] - strike).abs()
    sub = sub.sort_values(["_dist", "expiration"])
    return sub.iloc[0]


def resolve_legs(candidate: TradeCandidate, df: pd.DataFrame) -> list[dict[str, Any]]:
    out = []
    for leg in candidate.legs:
        row = nearest_option(df, leg.strike, leg.option_type)
        if row is None:
            continue
        mark = safe_float(row.get("mark"), np.nan)
        if not is_valid_number(mark):
            mark = 0.0
        out.append({
            "side": leg.side,
            "option_type": leg.option_type,
            "strike": float(row.get("strike")),
            "expiration": str(row.get("expiration")),
            "symbol": str(row.get("symbol")),
            "qty": int(leg.qty),
            "entry_price": float(mark),
            "current_price": float(mark),
        })
    return out


def position_value(legs: list[dict[str, Any]], df: pd.DataFrame, use_entry: bool = False) -> float:
    total = 0.0
    for leg in legs:
        sign = 1.0 if leg["side"] == "BUY" else -1.0
        px = safe_float(leg.get("entry_price") if use_entry else leg.get("current_price"), np.nan)
        if not use_entry:
            sub = df[df["symbol"] == leg.get("symbol")]
            if not sub.empty:
                px = safe_float(sub.iloc[0].get("mark"), px)
        total += sign * px * int(leg.get("qty", 1)) * 100.0
    return float(total)


def enrich_current_prices(legs: list[dict[str, Any]], df: pd.DataFrame) -> list[dict[str, Any]]:
    out = []
    for leg in legs:
        d = dict(leg)
        sub = df[df["symbol"] == d.get("symbol")]
        if not sub.empty:
            px = safe_float(sub.iloc[0].get("mark"), np.nan)
            if is_valid_number(px):
                d["current_price"] = float(px)
        out.append(d)
    return out


def append_csv(event: str, state: dict[str, Any], pnl: float | None = None, spot: float | None = None, note: str = "") -> None:
    first = not CSV_FILE.exists()
    fields = ["time_utc", "event", "trade_id", "trade_date", "strategy", "score", "status", "spot", "pnl", "mfe", "mae", "entry_value", "current_value", "note"]
    with CSV_FILE.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if first:
            w.writeheader()
        w.writerow({
            "time_utc": now_utc(), "event": event,
            "trade_id": state.get("trade_id"), "trade_date": state.get("trade_date"),
            "strategy": state.get("strategy"), "score": state.get("score"), "status": state.get("status"),
            "spot": spot, "pnl": pnl, "mfe": state.get("mfe"), "mae": state.get("mae"),
            "entry_value": state.get("entry_value"), "current_value": state.get("current_value"), "note": note,
        })


def create_trade(candidate: TradeCandidate, df: pd.DataFrame, spot: float) -> dict[str, Any]:
    legs = resolve_legs(candidate, df)
    entry_value = position_value(legs, df, use_entry=True)
    state = {
        "trade_id": f"SPX-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}",
        "trade_date": today_key(), "entry_time_utc": now_utc(), "status": "OPEN",
        "strategy": candidate.name, "score": int(candidate.score), "structure": candidate.structure,
        "entry_spot": float(spot), "legs": legs, "entry_value": entry_value,
        "current_value": entry_value, "pnl": 0.0, "mfe": 0.0, "mae": 0.0,
        "switch_count": 0,
    }
    save_state(state)
    append_csv("ENTRY", state, pnl=0.0, spot=spot)
    return state


def update_trade(df: pd.DataFrame, spot: float, close: bool = False) -> tuple[dict[str, Any] | None, float | None]:
    state = load_state()
    if not state:
        return None, None
    if state.get("status") != "OPEN":
        return state, safe_float(state.get("pnl"), 0.0)
    legs = enrich_current_prices(state.get("legs", []), df)
    cur_val = position_value(legs, df, use_entry=False)
    entry_val = safe_float(state.get("entry_value"), 0.0)
    pnl = cur_val - entry_val
    state["legs"] = legs
    state["current_value"] = cur_val
    state["pnl"] = pnl
    state["mfe"] = max(safe_float(state.get("mfe"), 0.0), pnl)
    state["mae"] = min(safe_float(state.get("mae"), 0.0), pnl)
    if close:
        state["status"] = "CLOSED"
        state["close_time_utc"] = now_utc()
    save_state(state)
    append_csv("CLOSE" if close else "UPDATE", state, pnl=pnl, spot=spot)
    return state, pnl


def trade_report(state: dict[str, Any] | None, pnl: float | None = None, prefix: str = "Paper Trade") -> str:
    if not state:
        return f"[{prefix}]\nNo active paper trade."
    lines = [
        f"[{prefix}]",
        f"Trade ID: {state.get('trade_id')}",
        f"Strategy: {state.get('strategy')} | Score {state.get('score')}/100 | Status {state.get('status')}",
        f"Entry Spot: {fmt_price(state.get('entry_spot'))} | P&L: ${safe_float(pnl if pnl is not None else state.get('pnl'), 0.0):,.0f}",
        f"MFE: ${safe_float(state.get('mfe'), 0.0):,.0f} | MAE: ${safe_float(state.get('mae'), 0.0):,.0f}",
        f"Structure: {state.get('structure')}",
    ]
    return "\n".join(lines)
