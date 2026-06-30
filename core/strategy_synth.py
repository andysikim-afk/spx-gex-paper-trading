"""
Strategy Synthesizer — GEX + TRACE + Volatility Term Structure + HIRO Flow를
종합해 "지금 가장 적합한 옵션 전략"을 하나로 압축해 추천.

core/strategy.py의 rank_trades()가 만든 GEX 기반 후보 리스트에,
TRACE(지지/저항 안정성), Vol Term Structure(이벤트 리스크), HIRO Flow(실시간 압력)
신호를 가중치로 적용해 최종 컨빅션 스코어를 재계산한다.

설계 원칙: 기존 GEX 후보 구조(TradeCandidate)는 그대로 두고, 점수만 보강한다.
즉 "새로운 전략 종류"를 만드는 게 아니라 "기존 전략의 확신도"를 다중 신호로 검증.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .models import FlowSummary, MarketStats, Snapshot, TradeCandidate, TraceHistory, VolTermStructure
from .trace import wall_trend_signal
from .volatility_dashboard import term_structure_signal
from .utils import env_float, is_valid_number, safe_float


@dataclass
class SignalAdjustment:
    source: str
    delta_score: int
    reason: str


@dataclass
class SynthesizedRecommendation:
    candidate: TradeCandidate
    base_score: int
    final_score: int
    adjustments: list[SignalAdjustment]
    confluence_count: int  # 몇 개의 독립 신호가 같은 방향을 가리키는지
    conviction_label: str


def _trace_adjustment(candidate: TradeCandidate, trace: TraceHistory | None, stats: MarketStats) -> SignalAdjustment | None:
    """
    TRACE 신호: call_wall/put_wall이 '강한'(stable) 레벨이면 그 레벨 기준 전략에 가점.
    - Bear Put Spread는 put_wall이 강할 때(반전 가능성 높음) 가점
    - Call Debit은 call_wall이 약할 때(돌파 가능성) 가점, 강할 때는 감점(돌파 실패 위험)
    - Iron Condor는 양쪽 wall이 안정적일 때만 가점 (range-bound 전제와 일치)
    - Dual Debit/Strangle(변동성 확장 베팅)은 양쪽 wall이 "불안정"할 때 가점해야 논리적으로 맞음
      (wall이 안정적이면 spot이 갇혀있다는 뜻 -> 변동성 확장 베팅과 모순되므로 가점하지 않음)
    """
    if trace is None or len(trace.points) < 3:
        return None
    sig = wall_trend_signal(trace)
    if sig.get("status") != "ok":
        return None

    name = candidate.name
    cw_stab = sig.get("call_wall_stability") or 0.0
    pw_stab = sig.get("put_wall_stability") or 0.0

    if "Bear Put" in name:
        if pw_stab >= 0.7:
            return SignalAdjustment("TRACE", +8, f"Put Wall 안정성 {pw_stab:.0%} — 강한 저항대 기준 반전 베팅 신뢰도 상승")
        if pw_stab <= 0.3:
            return SignalAdjustment("TRACE", -5, f"Put Wall 안정성 {pw_stab:.0%} — 레벨이 흔들려 reference point 신뢰도 낮음")
        return None
    if "Call Debit" in name:
        if cw_stab <= 0.3:
            return SignalAdjustment("TRACE", +6, f"Call Wall 안정성 {cw_stab:.0%} — 약한 저항대라 돌파 가능성 있음")
        if cw_stab >= 0.7:
            return SignalAdjustment("TRACE", -8, f"Call Wall 안정성 {cw_stab:.0%} — 강한 저항대, 돌파 실패 위험 높음")
        return None
    if "Iron Condor" in name:
        if cw_stab >= 0.6 and pw_stab >= 0.6:
            return SignalAdjustment("TRACE", +6, f"양쪽 wall 모두 안정적(call {cw_stab:.0%}, put {pw_stab:.0%}) — range-bound 전략에 유리")
        if cw_stab <= 0.3 or pw_stab <= 0.3:
            return SignalAdjustment("TRACE", -6, f"wall이 불안정(call {cw_stab:.0%}, put {pw_stab:.0%}) — range 이탈 위험, condor에 불리")
        return None
    if "Dual Debit" in name or "Strangle" in name:
        if cw_stab <= 0.3 or pw_stab <= 0.3:
            return SignalAdjustment("TRACE", +5, f"wall이 불안정(call {cw_stab:.0%}, put {pw_stab:.0%}) — 한쪽이 곧 돌파될 가능성, 변동성 확장 베팅에 유리")
        if cw_stab >= 0.7 and pw_stab >= 0.7:
            return SignalAdjustment("TRACE", -6, f"양쪽 wall 모두 강하게 고정(call {cw_stab:.0%}, put {pw_stab:.0%}) — spot이 갇혀있어 변동성 확장 베팅에 불리")
        return None
    return None


def _vol_term_adjustment(candidate: TradeCandidate, vol_term: VolTermStructure | None) -> SignalAdjustment | None:
    """
    Vol Term Structure 신호:
    - Backwardation(단기 IV 비쌈, 이벤트 리스크) → Iron Condor/Credit 전략 감점, Long Vol(Dual Debit/Strangle) 가점
    - Steep Contango → 단기 변동성 저평가 → Long Vol 가점, Condor도 무방
    """
    if vol_term is None or len(vol_term.points) < 2:
        return None
    sig = term_structure_signal(vol_term)
    shape = sig.get("shape")
    name = candidate.name

    if shape == "Backwardation":
        if "Iron Condor" in name or "Expected-Move" in name:
            return SignalAdjustment("VolTerm", -10, f"Term structure backwardation(전일 spread {sig.get('spread_pts')}pt) — 이벤트 리스크로 credit 전략 위험")
        if "Dual Debit" in name or "Strangle" in name:
            return SignalAdjustment("VolTerm", +10, f"Term structure backwardation — 단기 변동성 매수(long vol) 유리한 환경")
    elif shape == "Steep Contango":
        if "Dual Debit" in name or "Strangle" in name:
            return SignalAdjustment("VolTerm", +5, "단기물 저평가(steep contango) — 변동성 매수 비용 효율적")
    return None


def _flow_adjustment(candidate: TradeCandidate, flow: FlowSummary | None) -> SignalAdjustment | None:
    """
    HIRO Flow 신호: 실시간 딜러 헤징 압력 방향이 후보의 방향성과 일치하는지 확인.
    - net_dealer_delta_pressure > 0 → 딜러가 델타를 매수해야 함 → 가격 상승 압력 → bullish 후보에 가점
    - < 0 → bearish 후보에 가점
    """
    if flow is None or flow.tick_count < 5:
        return None

    pressure = flow.net_dealer_delta_pressure
    threshold = env_float("FLOW_SIGNIFICANT_PRESSURE", 50000.0)
    if abs(pressure) < threshold:
        return None

    name = candidate.name
    direction = candidate.direction.lower()

    if pressure > 0 and ("bullish" in direction or "Call Debit" in name):
        return SignalAdjustment("HIRO", +9, f"실시간 딜러 헤지 압력 +{pressure:,.0f} (매수 방향) — 상승 후보와 일치")
    if pressure < 0 and ("bearish" in direction or "Bear Put" in name):
        return SignalAdjustment("HIRO", +9, f"실시간 딜러 헤지 압력 {pressure:,.0f} (매도 방향) — 하락 후보와 일치")
    if pressure > 0 and "Bear Put" in name:
        return SignalAdjustment("HIRO", -7, f"실시간 플로우가 상승 압력인데 하락 후보 — 신호 충돌")
    if pressure < 0 and ("bullish" in direction or "Call Debit" in name):
        return SignalAdjustment("HIRO", -7, f"실시간 플로우가 하락 압력인데 상승 후보 — 신호 충돌")
    return None


def synthesize(snapshot: Snapshot) -> list[SynthesizedRecommendation]:
    """
    snapshot.candidates(GEX 기반 1차 후보)에 TRACE/VolTerm/Flow 신호를 적용해
    최종 컨빅션 스코어로 재정렬한 추천 리스트 반환.
    """
    results: list[SynthesizedRecommendation] = []

    for cand in snapshot.candidates:
        adjustments: list[SignalAdjustment] = []

        a1 = _trace_adjustment(cand, snapshot.trace, snapshot.stats)
        if a1:
            adjustments.append(a1)
        a2 = _vol_term_adjustment(cand, snapshot.vol_term)
        if a2:
            adjustments.append(a2)
        a3 = _flow_adjustment(cand, snapshot.flow)
        if a3:
            adjustments.append(a3)

        total_delta = sum(a.delta_score for a in adjustments)
        final_score = max(0, min(100, int(cand.score) + total_delta))
        confluence = sum(1 for a in adjustments if a.delta_score > 0)

        if final_score >= 85 and confluence >= 2:
            label = "A+ Setup (다중 신호 일치)"
        elif final_score >= 80:
            label = "A Setup"
        elif final_score >= 70:
            label = "B Setup (검증 필요)"
        elif final_score < cand.score - 10:
            label = "Downgraded (신호 충돌)"
        else:
            label = "Standard"

        results.append(SynthesizedRecommendation(
            candidate=cand, base_score=int(cand.score), final_score=final_score,
            adjustments=adjustments, confluence_count=confluence, conviction_label=label,
        ))

    results.sort(key=lambda r: r.final_score, reverse=True)
    return results


def best_recommendation(snapshot: Snapshot) -> SynthesizedRecommendation | None:
    results = synthesize(snapshot)
    return results[0] if results else None


def format_recommendation_report(rec: SynthesizedRecommendation, stats: MarketStats) -> str:
    """사람이 읽기 좋은 텍스트 리포트로 포맷."""
    lines = [
        f"=== 최적 전략 추천: {rec.candidate.name} ===",
        f"기본 GEX 스코어: {rec.base_score}/100 → 최종 컨빅션: {rec.final_score}/100 [{rec.conviction_label}]",
        "",
        f"구조: {rec.candidate.structure}",
        f"방향: {rec.candidate.direction}",
        f"진입 조건: {rec.candidate.use_when}",
        f"목표: {rec.candidate.target}",
        f"무효화 조건: {rec.candidate.invalidation}",
        f"권장 DTE: {rec.candidate.recommended_dte} ({rec.candidate.dte_reason})",
        f"최대손실: {rec.candidate.max_loss}",
        "",
        "[다중 신호 검증]",
    ]
    if not rec.adjustments:
        lines.append("  추가 신호 없음 (GEX 단독 스코어)")
    for adj in rec.adjustments:
        sign = "+" if adj.delta_score > 0 else ""
        lines.append(f"  [{adj.source}] {sign}{adj.delta_score}pt — {adj.reason}")
    lines.append("")
    lines.append(f"일치하는 긍정 신호 수: {rec.confluence_count}개")
    return "\n".join(lines)
