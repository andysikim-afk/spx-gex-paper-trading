from __future__ import annotations

import os
from typing import Any

import numpy as np

from .models import MarketStats, MentalCheck, TradeCandidate, TradeLeg
from .utils import env_bool, env_float, fmt_level, is_valid_number, pct_level, round_to_step, safe_float


def validate_zero_gamma(raw: Any, spot: float) -> tuple[float | None, str]:
    z = safe_float(raw, np.nan)
    s = safe_float(spot, np.nan)
    if not is_valid_number(z) or not is_valid_number(s) or s <= 0:
        return None, "unavailable"
    if not env_bool("ENABLE_ZERO_GAMMA_GUARD", True):
        return z, "raw"
    band = env_float("ZERO_GAMMA_VALID_RANGE_PCT", 15.0) / 100.0
    if z < s * (1.0 - band) or z > s * (1.0 + band):
        return None, "guarded_out_of_range"
    return z, "valid"


def wall_distance_confirmed_bear(stats: MarketStats) -> bool:
    put_wall = safe_float(stats.put_wall, np.nan)
    if not is_valid_number(put_wall) or put_wall <= 0:
        return False
    confirm_pct = env_float("BEAR_DIRECTION_CONFIRM_PCT", 0.15) / 100.0
    return stats.spot <= put_wall * (1.0 - confirm_pct)


# ★ 신규: call debit 진입 전 방향성 확인
def spot_momentum_bullish(stats: MarketStats, buffer_pts: float | None = None) -> bool:
    """
    콜 데빗 진입 허용 여부를 결정하는 방향성 필터.

    페이퍼 트레이딩 결과 분석:
    - Gamma Flip Call Debit 3회 → 3회 max loss (spot 평균 -36pt 하락)
    - zero_gamma 위라는 조건만으로는 상승 momentum을 보장하지 않음
    - put_wall 위에 있고, zero_gamma로부터 충분한 버퍼가 있을 때만 허용

    조건:
    1. spot >= zero_gamma + buffer_pts (단순히 위가 아니라 충분히 위)
    2. put_wall이 있으면 spot > put_wall (하락 국면 필터)
    3. bear_confirmed=False는 rank_trades()에서 별도 체크
    """
    if buffer_pts is None:
        buffer_pts = env_float("CALL_DEBIT_MIN_BUFFER_PTS", 10.0)

    zg = safe_float(stats.zero_gamma, np.nan)
    pw = safe_float(stats.put_wall, np.nan)
    spot = safe_float(stats.spot, np.nan)

    if not is_valid_number(spot):
        return False

    # zero_gamma가 없으면 상승 확인 불가 → 콜 금지
    if not is_valid_number(zg):
        return False

    # zero_gamma + buffer_pts 이상이어야 함
    if spot < zg + buffer_pts:
        return False

    # put_wall이 있으면 spot이 put_wall 위여야 함
    if is_valid_number(pw) and pw > 0 and spot < pw:
        return False

    return True


def dte_for_score(score: int, strong: bool, event_risk: bool = False) -> tuple[str, str]:
    if event_risk:
        return "No new 0DTE", "Event risk day; paper entry should be blocked or delayed."
    if score >= 85 and strong:
        return "0-1 DTE", "Strong intraday signal; use only defined-risk and smaller size for 0DTE."
    if score >= 75:
        return "1-3 DTE", "Good signal, but add time to reduce pure 0DTE path dependency."
    return "3-7 DTE", "Lower conviction; use more time or wait for confirmation."


def make_dual_debit(stats: MarketStats, score: int) -> TradeCandidate:
    step = env_float("STRIKE_STEP", 5.0)
    width = env_float("MAX_SPREAD_WIDTH", 15.0)
    em = safe_float(stats.expected_move_1d, 60.0)
    dist = min(max(env_float("LONG_VOL_DEFAULT_DISTANCE_PTS", 35.0), env_float("MIN_LONG_VOL_STRIKE_DISTANCE_PTS", 20.0)), env_float("MAX_LONG_VOL_STRIKE_DISTANCE_PTS", 50.0))
    if is_valid_number(em) and em > 0:
        dist = min(dist, max(env_float("MIN_LONG_VOL_STRIKE_DISTANCE_PTS", 20.0), em * env_float("LONG_VOL_EM_FRACTION", 0.50)))
    call_long = round_to_step(stats.spot + dist, step)
    call_short = round_to_step(call_long + width, step)
    put_long = round_to_step(stats.spot - dist, step)
    put_short = round_to_step(put_long - width, step)
    dte, reason = dte_for_score(score, strong=True)
    legs = [
        TradeLeg("BUY", "C", call_long), TradeLeg("SELL", "C", call_short),
        TradeLeg("BUY", "P", put_long), TradeLeg("SELL", "P", put_short),
    ]

    # ★ regime에 따라 use_when/rationale을 동적으로 생성 (positive gamma에서도 호출되므로
    #   "Strong negative gamma" 문구를 무조건 고정하면 실제 시장 상태와 모순될 수 있음)
    net_b = stats.net_gex / 1e9
    if stats.net_gex <= -20e9:
        use_when = "Strong negative gamma with no confirmed directional breakdown; use near-spot convexity instead of far OTM strangles."
        rationale = "Strong negative gamma favors volatility expansion, but recent paper results showed far OTM strangles lose theta; use near-spot dual debit spreads."
    elif stats.net_gex < 0:
        use_when = f"Negative gamma (net {net_b:.1f}B) without strong confirmation; modest convexity bet while waiting for directional confirmation."
        rationale = "Negative gamma typically loosens pinning, but conviction is moderate; near-spot dual debit limits cost versus far OTM strangles."
    else:
        use_when = f"Positive gamma (net {net_b:.1f}B), low directional conviction; speculative low-cost convexity bet only — not the primary setup in this regime."
        rationale = "Positive gamma usually favors range-bound/pinning behavior, so this is a low-conviction backup candidate, not the regime's natural trade. Prefer Iron Condor or Call Debit unless other signals (TRACE/VolTerm/Flow) confirm a breakout."

    return TradeCandidate(
        name="Near-Spot Dual Debit Spread",
        score=score,
        direction="Long volatility / two-sided",
        use_when=use_when,
        structure=f"{fmt_level(call_long)}/{fmt_level(call_short)} Call debit + {fmt_level(put_long)}/{fmt_level(put_short)} Put debit. Far OTM strangle 금지.",
        target="One side reaches 60-100% gain, or SPX expands toward either intraday expected-move boundary.",
        invalidation="First 30-60 minutes after entry remain pinned and realized volatility contracts.",
        rationale=rationale,
        max_loss="Total debit paid across both spreads.",
        recommended_dte=dte,
        dte_reason=reason,
        legs=legs,
    )


def make_expected_ic(stats: MarketStats, score: int) -> TradeCandidate:
    step = env_float("STRIKE_STEP", 5.0)
    width = env_float("MAX_SPREAD_WIDTH", 15.0)
    move = safe_float(stats.expected_move_1d, 60.0) * env_float("EXPECTED_IC_EM_MULTIPLIER", 1.0)
    min_gap = env_float("EXPECTED_IC_MIN_SHORT_GAP_PTS", 25.0)
    put_short = round_to_step(min(stats.spot - min_gap, stats.spot - move), step)
    put_long = round_to_step(put_short - width, step)
    call_short = round_to_step(max(stats.spot + min_gap, stats.spot + move), step)
    call_long = round_to_step(call_short + width, step)
    dte, reason = dte_for_score(score, strong=False)
    legs = [
        TradeLeg("SELL", "P", put_short), TradeLeg("BUY", "P", put_long),
        TradeLeg("SELL", "C", call_short), TradeLeg("BUY", "C", call_long),
    ]
    return TradeCandidate(
        name="Expected-Move Iron Condor",
        score=score,
        direction="Range / premium",
        use_when="Expected move is wide, direction is unconfirmed, and credit is attractive versus max risk.",
        structure=f"{fmt_level(put_short)}/{fmt_level(put_long)} Put spread + {fmt_level(call_short)}/{fmt_level(call_long)} Call spread. 반드시 defined-risk.",
        target="Premium 40-60% captured or realized volatility fades.",
        invalidation="One short strike is strongly breached or spread value expands beyond risk limits.",
        rationale="Expected move contained recent realized range better than directional spreads; use only if credit/risk is acceptable.",
        max_loss="Spread width - credit received. Naked short 금지.",
        recommended_dte=dte,
        dte_reason=reason,
        legs=legs,
    )


def make_bear_put(stats: MarketStats, score: int) -> TradeCandidate:
    step = env_float("STRIKE_STEP", 5.0)
    width = env_float("MAX_SPREAD_WIDTH", 15.0)
    base = round_to_step(min(stats.spot - 10.0, safe_float(stats.put_wall, stats.spot) - 5.0), step)
    long_put = base
    short_put = round_to_step(base - width, step)
    dte, reason = dte_for_score(score, strong=score >= 85)
    return TradeCandidate(
        name="Bear Put Debit Spread",
        score=score,
        direction="Bearish convexity",
        use_when=f"SPX stays below Put Wall {fmt_level(stats.put_wall)} or fails a reclaim attempt.",
        structure=f"{fmt_level(long_put)} Put 매수 / {fmt_level(short_put)} Put 매도. 최대 폭 {fmt_level(width)}pt 기준.",
        target=f"Move toward {fmt_level(short_put)} or lower.",
        invalidation=f"SPX reclaims {fmt_level(stats.put_wall)} and holds for 30-60 minutes.",
        rationale="Use directional bearish only when negative gamma is paired with confirmed put-wall breakdown.",
        max_loss="Debit paid.",
        recommended_dte=dte,
        dte_reason=reason,
        legs=[TradeLeg("BUY", "P", long_put), TradeLeg("SELL", "P", short_put)],
    )


def make_call_debit(stats: MarketStats, score: int) -> TradeCandidate:
    step = env_float("STRIKE_STEP", 5.0)
    width = env_float("MAX_SPREAD_WIDTH", 15.0)
    base = round_to_step(stats.spot + 10.0, step)
    buffer = env_float("CALL_DEBIT_MIN_BUFFER_PTS", 10.0)
    return TradeCandidate(
        name="Gamma Flip Call Debit Spread",
        score=score,
        direction="Conditional bullish",
        # ★ use_when 강화: zero_gamma 위 + buffer + put_wall 위 조건 명시
        use_when=(
            f"Only after confirmed reclaim above Zero Gamma + {buffer:.0f}pt buffer AND spot above Put Wall. "
            f"현재 zero_gamma={fmt_level(stats.zero_gamma)}, put_wall={fmt_level(stats.put_wall)}. "
            f"조건 미충족 시 entry_allowed()가 자동 차단."
        ),
        structure=f"{fmt_level(base)} Call 매수 / {fmt_level(base + width)} Call 매도.",
        target=f"{fmt_level(base + width)} then extension.",
        invalidation="Re-enters below trigger level or put_wall breaks.",
        rationale=(
            "페이퍼 결과: zero_gamma 위라도 put_wall 아래 또는 버퍼 미달이면 spot 하락 시 즉시 max loss. "
            "spot_momentum_bullish() 필터로 방향 확인 후에만 진입."
        ),
        max_loss="Debit paid.",
        recommended_dte="1-3 DTE",
        dte_reason="Conditional signal; avoid pure 0DTE unless confirmation is strong.",
        legs=[TradeLeg("BUY", "C", base), TradeLeg("SELL", "C", base + width)],
    )


def rank_trades(stats: MarketStats) -> tuple[dict[str, Any], list[TradeCandidate]]:
    net_b = stats.net_gex / 1e9
    strong_neg = net_b <= -env_float("STRONG_NEG_GEX_BILLIONS", 20.0)
    bear_confirmed = wall_distance_confirmed_bear(stats)
    candidates: list[TradeCandidate] = []

    if strong_neg:
        long_vol_score = 88 + int(min(12, abs(net_b) / 5))
        if not bear_confirmed:
            candidates.append(make_dual_debit(stats, min(100, long_vol_score)))
            if env_bool("ENABLE_EXPECTED_MOVE_IRON_CONDOR", True):
                candidates.append(make_expected_ic(stats, env_float("EXPECTED_IC_BASE_SCORE", 76)))
            candidates.append(make_bear_put(stats, 60))
        else:
            candidates.append(make_bear_put(stats, 92))
            candidates.append(make_dual_debit(stats, 82))
            if env_bool("ENABLE_EXPECTED_MOVE_IRON_CONDOR", True):
                candidates.append(make_expected_ic(stats, 70))
    elif stats.net_gex < 0:
        candidates.append(make_dual_debit(stats, 74))
        candidates.append(make_bear_put(stats, 68 if bear_confirmed else 55))
        if env_bool("ENABLE_EXPECTED_MOVE_IRON_CONDOR", True):
            candidates.append(make_expected_ic(stats, 64))
    else:
        if env_bool("ENABLE_EXPECTED_MOVE_IRON_CONDOR", True):
            candidates.append(make_expected_ic(stats, 75 if stats.net_gex > 20e9 else 68))
        candidates.append(make_call_debit(stats, 58))
        candidates.append(make_dual_debit(stats, 52))

    # ★ 수정: call debit 조건부 추가 — 단순 spot > zero_gamma → 방향성 필터 적용
    # 기존: if stats.zero_gamma is not None and stats.spot > stats.zero_gamma:
    # 개선: zero_gamma 위 + buffer + put_wall 위 + bear_confirmed=False 모두 충족해야 추가
    if (
        stats.zero_gamma is not None
        and not bear_confirmed
        and spot_momentum_bullish(stats)
    ):
        candidates.append(make_call_debit(stats, 72))

    candidates.sort(key=lambda c: int(c.score), reverse=True)
    for i, c in enumerate(candidates, start=1):
        c.rank = i

    scores = {
        "regime": stats.regime,
        "net_gex_b": net_b,
        "strong_negative": strong_neg,
        "bear_confirmed": bear_confirmed,
        "zero_gamma_valid": stats.zero_gamma is not None,
        # ★ 신규 디버그 필드
        "spot_momentum_bullish": spot_momentum_bullish(stats),
        "call_debit_eligible": (
            stats.zero_gamma is not None
            and not bear_confirmed
            and spot_momentum_bullish(stats)
        ),
    }
    return scores, candidates


def mental_check(stats: MarketStats, scores: dict[str, Any], candidates: list[TradeCandidate], recent_pnl: float | None = None) -> MentalCheck:
    top = candidates[0] if candidates else None
    confidence = "High" if top and top.score >= 85 else "Medium" if top and top.score >= 70 else "Low"
    fomo = "Low"
    if stats.ref_spx is not None and is_valid_number(stats.ref_spx) and stats.call_wall and stats.ref_spx >= stats.call_wall:
        fomo = "Medium"
    tilt = "Low"
    if recent_pnl is not None and recent_pnl < 0:
        tilt = "Medium"
    size = 1.0 if confidence == "High" else 0.5 if confidence == "Medium" else 0.0
    if tilt == "Medium":
        size = min(size, 0.5)
    if top and "WAIT" in top.name.upper():
        size = 0.0
    note = "A-game setup if bid/ask and max-loss rules are acceptable." if size > 0 else "WAIT / no new paper entry unless confirmation improves."
    return MentalCheck(confidence, fomo, tilt, size, note)


def entry_allowed(candidates: list[TradeCandidate], mental: MentalCheck, stats: MarketStats | None = None) -> tuple[bool, str]:
    """
    stats 인자 추가 (선택적, 하위 호환).
    call debit 계열은 spot_momentum_bullish() 추가 체크.
    """
    if not candidates:
        return False, "no candidate"
    top = candidates[0]
    min_score = env_float("MIN_ENTRY_SCORE", 70.0)
    if top.score < min_score:
        return False, f"score {top.score} < {min_score:.0f}"
    if env_bool("REQUIRE_SIZE_POSITIVE", True) and mental.suggested_size <= 0:
        return False, "suggested size is 0R"
    if env_bool("REQUIRE_CONFIDENCE_MEDIUM", True) and mental.confidence == "Low":
        return False, "confidence is Low"
    if env_bool("BLOCK_FAR_OTM_STRANGLE", True) and top.name == "Long Strangle / Long Volatility":
        return False, "far OTM strangle blocked"

    # ★ 신규: call debit 방향성 체크
    if stats is not None and "Call Debit" in top.name:
        buffer = env_float("CALL_DEBIT_MIN_BUFFER_PTS", 10.0)
        if not spot_momentum_bullish(stats, buffer):
            return False, (
                f"call debit blocked: spot not >{buffer:.0f}pt above zero_gamma "
                f"or spot below put_wall"
            )

    return True, "allowed"
