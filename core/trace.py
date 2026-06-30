"""
TRACE — S&P 지지/저항/변동성 시계열 추적.

SpotGamma의 "TRACE" 데모에 대응:
- GEX 스냅샷을 시간대별로 누적 저장
- call_wall / put_wall / zero_gamma가 시간이 지나며 안정화되는지(strengthen) vs
  무너지는지(erode)를 추적
- "강한 지지/저항" vs "약한(곧 깨질) 지지/저항" 구분
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .models import GexSnapshotPoint, MarketStats, TraceHistory
from .utils import env_int, is_valid_number, safe_float

TRACE_FILE = Path(os.getenv("TRACE_HISTORY_FILE", "trace_history.jsonl"))


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_point(stats: MarketStats) -> None:
    """현재 MarketStats를 TRACE 히스토리 파일에 한 줄 추가."""
    point = GexSnapshotPoint(
        timestamp_utc=now_utc(),
        spot=float(stats.spot),
        net_gex=float(stats.net_gex),
        call_wall=stats.call_wall,
        put_wall=stats.put_wall,
        zero_gamma=stats.zero_gamma,
        regime=stats.regime,
    )
    with TRACE_FILE.open("a") as f:
        f.write(json.dumps(point.__dict__) + "\n")


def load_today_history(max_points: int | None = None) -> TraceHistory:
    """오늘 날짜의 TRACE 포인트만 로드 (날짜 변경 시 자동 리셋 효과)."""
    if not TRACE_FILE.exists():
        return TraceHistory(points=[])

    today_key = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    points: list[GexSnapshotPoint] = []
    with TRACE_FILE.open("r") as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                continue
            if not str(d.get("timestamp_utc", "")).startswith(today_key):
                continue
            points.append(GexSnapshotPoint(**d))

    limit = max_points or env_int("TRACE_MAX_POINTS", 200)
    return TraceHistory(points=points[-limit:])


def to_dataframe(history: TraceHistory) -> pd.DataFrame:
    if not history.points:
        return pd.DataFrame(columns=["timestamp_utc", "spot", "net_gex", "call_wall", "put_wall", "zero_gamma", "regime"])
    return pd.DataFrame([p.__dict__ for p in history.points])


def wall_trend_signal(history: TraceHistory) -> dict:
    """
    call_wall / put_wall의 시간대별 안정성으로부터 신호 생성.

    - stability가 높으면(0.7+) "강한 지지/저항선" → 해당 레벨에서 반전 가능성 높음
    - stability가 낮으면(0.3 이하) "약한/무너지는 지지선" → 돌파 가능성 높음
    """
    if len(history.points) < 3:
        return {"status": "insufficient_data", "call_wall_stability": None, "put_wall_stability": None}

    cw_stab = history.call_wall_stability()
    pw_stab = history.put_wall_stability()

    latest = history.points[-1]
    first = history.points[0]

    call_wall_drift = None
    put_wall_drift = None
    if latest.call_wall is not None and first.call_wall is not None:
        call_wall_drift = latest.call_wall - first.call_wall
    if latest.put_wall is not None and first.put_wall is not None:
        put_wall_drift = latest.put_wall - first.put_wall

    def classify(stability: float) -> str:
        if stability >= 0.7:
            return "Strong / Fishbone (반전 가능성 높음)"
        if stability >= 0.4:
            return "Moderate"
        return "Weak / Wishbone (돌파 가능성 높음)"

    return {
        "status": "ok",
        "call_wall_stability": round(cw_stab, 2),
        "put_wall_stability": round(pw_stab, 2),
        "call_wall_classification": classify(cw_stab),
        "put_wall_classification": classify(pw_stab),
        "call_wall_drift_pts": round(call_wall_drift, 1) if call_wall_drift is not None else None,
        "put_wall_drift_pts": round(put_wall_drift, 1) if put_wall_drift is not None else None,
        "current_call_wall": latest.call_wall,
        "current_put_wall": latest.put_wall,
        "points_tracked": len(history.points),
    }


def regime_change_events(history: TraceHistory) -> list[dict]:
    """regime이 바뀐 시점들을 추출 (예: Positive Gamma → Negative Gamma 전환)."""
    events = []
    prev_regime = None
    for p in history.points:
        if prev_regime is not None and p.regime != prev_regime:
            events.append({
                "timestamp_utc": p.timestamp_utc,
                "from_regime": prev_regime,
                "to_regime": p.regime,
                "spot_at_change": p.spot,
            })
        prev_regime = p.regime
    return events
