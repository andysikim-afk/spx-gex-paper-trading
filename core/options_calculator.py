"""
Options Calculator — Black-Scholes 기반 전체 그릭스 + What-If 시나리오.

SpotGamma의 "Options Calculator" 데모에 대응:
- 임의 spot/strike/dte/iv로 delta, gamma, theta, vega, rho 계산
- spot 변화 / 시간 경과 / IV 변화를 동시에 적용한 P&L 시뮬레이션
"""
from __future__ import annotations

import math
from datetime import date

import numpy as np

from .models import GreeksResult, ScenarioResult
from .utils import is_valid_number, normalize_iv, safe_float


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _d1_d2(spot: float, strike: float, t: float, iv: float, rate: float) -> tuple[float, float]:
    d1 = (math.log(spot / strike) + (rate + 0.5 * iv * iv) * t) / (iv * math.sqrt(t))
    d2 = d1 - iv * math.sqrt(t)
    return d1, d2


def bs_price(spot: float, strike: float, dte_days: float, iv: float, option_type: str, rate: float = 0.045) -> float:
    """Black-Scholes 유럽형 옵션 가격."""
    spot, strike, iv = safe_float(spot), safe_float(strike), normalize_iv(iv)
    if not all(is_valid_number(x) for x in [spot, strike, iv]) or spot <= 0 or strike <= 0 or iv <= 0:
        return float("nan")
    t = max(dte_days / 365.0, 1e-6)
    d1, d2 = _d1_d2(spot, strike, t, iv, rate)
    if option_type.upper() == "C":
        return spot * _norm_cdf(d1) - strike * math.exp(-rate * t) * _norm_cdf(d2)
    return strike * math.exp(-rate * t) * _norm_cdf(-d2) - spot * _norm_cdf(-d1)


def full_greeks(spot: float, strike: float, dte_days: float, iv: float, option_type: str, rate: float = 0.045) -> GreeksResult:
    """전체 그릭스: delta, gamma, theta(연율→1일 변환), vega(1% IV당), rho(1% rate당)."""
    spot, strike, iv = safe_float(spot), safe_float(strike), normalize_iv(iv)
    nan_result = GreeksResult(float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"))
    if not all(is_valid_number(x) for x in [spot, strike, iv]) or spot <= 0 or strike <= 0 or iv <= 0:
        return nan_result

    t = max(dte_days / 365.0, 1e-6)
    d1, d2 = _d1_d2(spot, strike, t, iv, rate)
    pdf_d1 = _norm_pdf(d1)
    sqrt_t = math.sqrt(t)
    is_call = option_type.upper() == "C"

    delta = _norm_cdf(d1) if is_call else _norm_cdf(d1) - 1.0
    gamma = pdf_d1 / (spot * iv * sqrt_t)
    vega = spot * pdf_d1 * sqrt_t / 100.0  # 1% IV 변화당

    theta_annual = (
        -(spot * pdf_d1 * iv) / (2 * sqrt_t)
        - (rate * strike * math.exp(-rate * t) * (_norm_cdf(d2) if is_call else _norm_cdf(-d2)) * (1 if is_call else -1))
    )
    theta_daily = theta_annual / 365.0

    rho = (
        strike * t * math.exp(-rate * t) * (_norm_cdf(d2) if is_call else -_norm_cdf(-d2))
    ) / 100.0  # 1% rate 변화당

    price = bs_price(spot, strike, dte_days, iv, option_type, rate)

    return GreeksResult(
        delta=float(delta), gamma=float(gamma), theta=float(theta_daily),
        vega=float(vega), rho=float(rho), price_estimate=float(price),
    )


def what_if_scenario(
    spot: float, strike: float, dte_days: float, iv: float, option_type: str,
    spot_move_pts: float = 0.0, days_forward: int = 0, iv_change_pts: float = 0.0,
    qty: int = 1, side: str = "BUY", entry_price: float | None = None, rate: float = 0.045,
) -> ScenarioResult:
    """
    spot 이동 + 시간 경과 + IV 변화를 동시에 적용했을 때 포지션 P&L 시뮬레이션.

    side="BUY"면 entry_price 대비 가격 상승이 이익, "SELL"이면 가격 하락이 이익.
    entry_price가 None이면 현재 이론가를 진입가로 사용.
    """
    base_price = bs_price(spot, strike, dte_days, iv, option_type, rate)
    if entry_price is None:
        entry_price = base_price

    new_spot = spot + spot_move_pts
    new_dte = max(dte_days - days_forward, 0.0)
    new_iv = normalize_iv(iv * 100 + iv_change_pts) if iv < 3 else normalize_iv(iv + iv_change_pts)
    if not is_valid_number(new_iv) or new_iv <= 0:
        new_iv = max(0.01, iv)

    new_price = bs_price(new_spot, strike, new_dte, new_iv, option_type, rate)
    g = full_greeks(new_spot, strike, max(new_dte, 0.5), new_iv, option_type, rate)

    sign = 1.0 if side.upper() == "BUY" else -1.0
    pnl = sign * (new_price - entry_price) * qty * 100.0

    return ScenarioResult(
        spot_move_pts=spot_move_pts, days_forward=days_forward, iv_change_pts=iv_change_pts,
        pnl=float(pnl) if is_valid_number(pnl) else float("nan"),
        new_price=float(new_price) if is_valid_number(new_price) else float("nan"),
        new_delta=g.delta, new_gamma=g.gamma,
    )


def spread_greeks(legs: list[dict]) -> GreeksResult:
    """
    여러 레그(스프레드)의 합산 그릭스.
    legs: [{"side": "BUY"/"SELL", "strike":..., "dte_days":..., "iv":..., "option_type": "C"/"P", "qty": 1}, ...]
    """
    total = GreeksResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for leg in legs:
        sign = 1.0 if leg.get("side", "BUY").upper() == "BUY" else -1.0
        qty = leg.get("qty", 1)
        g = full_greeks(
            spot=leg["spot"], strike=leg["strike"], dte_days=leg["dte_days"],
            iv=leg["iv"], option_type=leg["option_type"], rate=leg.get("rate", 0.045),
        )
        if not is_valid_number(g.delta):
            continue
        total.delta += sign * g.delta * qty
        total.gamma += sign * g.gamma * qty
        total.theta += sign * g.theta * qty
        total.vega += sign * g.vega * qty
        total.rho += sign * g.rho * qty
        total.price_estimate += sign * g.price_estimate * qty
    return total


def implied_move_from_straddle(call_price: float, put_price: float) -> float | None:
    """ATM 스트래들 가격으로부터 시장이 가격에 반영한 예상 이동폭 추정."""
    c, p = safe_float(call_price), safe_float(put_price)
    if not is_valid_number(c) or not is_valid_number(p):
        return None
    straddle = c + p
    return float(straddle * 0.85)  # 표준적인 스트래들→이동폭 변환 근사 계수
