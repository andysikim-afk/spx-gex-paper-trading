"""
Volatility Dashboard — 만기별 ATM IV term structure 분석.

SpotGamma의 "Volatility Dashboard" 데모에 대응:
- 만기별 ATM IV를 모아 term structure curve 생성
- contango(정상, 장기물이 더 비쌈) / backwardation(역전, 단기물이 더 비쌈 — 이벤트 리스크 신호) 판별
- 각 만기의 implied move(예상 이동폭) 계산
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models import MarketStats, TermPoint, VolTermStructure
from .utils import env_float, is_valid_number, safe_float


def build_term_structure(df: pd.DataFrame, spot: float) -> VolTermStructure:
    """
    옵션 프레임(df)에서 만기별로 그룹핑해 ATM IV term structure를 생성.
    df는 core/market.py의 build_frame() 결과와 동일한 컬럼을 가져야 함:
    expiration, strike, type, iv, mark
    """
    if df.empty:
        return VolTermStructure(points=[])

    today = pd.Timestamp.today().normalize()
    work = df.copy()
    work["exp_dt"] = pd.to_datetime(work["expiration"], errors="coerce")
    work["dte"] = (work["exp_dt"] - today).dt.days.clip(lower=0)
    work["dist"] = (work["strike"].astype(float) - float(spot)).abs()

    points: list[TermPoint] = []
    for exp, grp in work.groupby("expiration"):
        dte = int(grp["dte"].iloc[0])
        if dte < 0:
            continue
        atm = grp.nsmallest(6, "dist")
        ivs = atm["iv"].dropna()
        if ivs.empty:
            continue
        atm_iv = float(ivs.median())

        # ATM call/put 가격으로 straddle 추정
        atm_call = grp[(grp["type"] == "C")].nsmallest(1, "dist")
        atm_put = grp[(grp["type"] == "P")].nsmallest(1, "dist")
        straddle = None
        implied_move = None
        if not atm_call.empty and not atm_put.empty:
            c_mark = safe_float(atm_call.iloc[0].get("mark"), np.nan)
            p_mark = safe_float(atm_put.iloc[0].get("mark"), np.nan)
            if is_valid_number(c_mark) and is_valid_number(p_mark):
                straddle = float(c_mark + p_mark)
                implied_move = float(straddle * 0.85)

        points.append(TermPoint(
            expiration=str(exp), dte=dte, atm_iv=atm_iv,
            straddle_price=straddle, implied_move_pts=implied_move,
        ))

    points.sort(key=lambda p: p.dte)
    return VolTermStructure(points=points)


def term_structure_signal(term: VolTermStructure) -> dict:
    """
    Term structure 형태로부터 트레이딩 신호 추출.
    - backwardation(단기 IV > 장기 IV): 이벤트 리스크 임박, 단기 변동성 매수 유리
    - steep contango: 단기물이 저평가, calendar spread 후보
    """
    if len(term.points) < 2:
        return {"shape": "insufficient_data", "signal": "n/a", "front_iv": None, "back_iv": None}

    front = term.points[0]
    back = term.points[-1]
    spread = front.atm_iv - back.atm_iv

    backwardation_threshold = env_float("VOL_BACKWARDATION_THRESHOLD", 0.02)
    contango_threshold = env_float("VOL_STEEP_CONTANGO_THRESHOLD", -0.04)

    if spread > backwardation_threshold:
        shape = "Backwardation"
        signal = "이벤트 리스크 임박 — 단기 변동성이 비쌈. 단기 매도(theta 수취) 또는 캘린더 스프레드 매수 고려."
    elif spread < contango_threshold:
        shape = "Steep Contango"
        signal = "장기물이 단기물보다 훨씬 비쌈 — 단기 변동성 매수(롱 콜/풋) 또는 캘린더 매도 유리."
    else:
        shape = "Normal Contango"
        signal = "정상적인 term structure. 방향성 신호 약함."

    return {
        "shape": shape,
        "signal": signal,
        "front_iv": round(front.atm_iv * 100, 2),
        "back_iv": round(back.atm_iv * 100, 2),
        "spread_pts": round(spread * 100, 2),
        "front_dte": front.dte,
        "back_dte": back.dte,
    }


def expected_move_table(term: VolTermStructure, spot: float) -> pd.DataFrame:
    """만기별 예상 이동폭을 표로 정리 (Volatility Dashboard 핵심 출력)."""
    rows = []
    for p in term.points:
        move = p.implied_move_pts
        rows.append({
            "expiration": p.expiration,
            "dte": p.dte,
            "atm_iv_pct": round(p.atm_iv * 100, 2),
            "straddle_price": round(p.straddle_price, 2) if p.straddle_price else None,
            "implied_move_pts": round(move, 1) if move else None,
            "implied_move_pct": round(move / spot * 100, 2) if move and spot else None,
            "upper_bound": round(spot + move, 0) if move else None,
            "lower_bound": round(spot - move, 0) if move else None,
        })
    return pd.DataFrame(rows)
