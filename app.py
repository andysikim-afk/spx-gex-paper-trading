from __future__ import annotations

import asyncio
import os
from datetime import datetime, timezone

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from core.market import load_snapshot
from core.utils import env_float, env_int, fmt_level, fmt_money, pct_level
from core.trace import to_dataframe as trace_to_df, wall_trend_signal, regime_change_events
from core.volatility_dashboard import term_structure_signal, expected_move_table
from core.hiro_flow import ticks_to_dataframe
from core.options_calculator import full_greeks, what_if_scenario, bs_price
from core.strategy_synth import synthesize, format_recommendation_report
from gex_mailer import make_brief
from paper_trader import load_state, trade_report

load_dotenv()
APP_VERSION = "v5.0-pro-suite (GEX + TRACE + VolDash + HIRO + Calculator)"


@st.cache_data(ttl=60, show_spinner=False)
def load_snapshot_cached(
    symbol: str, max_dte: int, strike_window_pct: float, stream_seconds: int,
    enable_flow: bool, flow_seconds: int,
):
    return asyncio.run(load_snapshot(
        symbol, max_dte, strike_window_pct, stream_seconds,
        enable_trace=True, enable_vol_term=True,
        enable_flow=enable_flow, flow_seconds=flow_seconds,
    ))


def render_gex_tab(snap):
    s = snap.stats
    st.markdown(f"Updated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')} | Common GEX convention, not investment advice")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Spot", f"{s.spot:,.2f}")
    c2.metric("Net GEX", fmt_money(s.net_gex))
    c3.metric("Regime", s.regime)
    c4.metric("Expected Move 1D", f"±{fmt_level(s.expected_move_1d)} pts")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Call GEX", fmt_money(s.call_gex), f"{s.call_oi:,.0f} OI")
    c6.metric("Put GEX", fmt_money(s.put_gex), f"{s.put_oi:,.0f} OI")
    c7.metric("Call Wall", fmt_level(s.call_wall), pct_level(s.call_wall, s.spot))
    c8.metric("Put Wall", fmt_level(s.put_wall), pct_level(s.put_wall, s.spot))

    c9, c10, c11, c12 = st.columns(4)
    c9.metric("Zero Gamma", "n/a" if s.zero_gamma is None else fmt_level(s.zero_gamma), "n/a" if s.zero_gamma is None else pct_level(s.zero_gamma, s.spot))
    c10.metric("Zero Gamma Method", s.zero_gamma_method)
    c11.metric("Rows", f"{s.rows:,}")
    c12.metric("Rows with OI", f"{s.rows_with_oi:,}")

    with st.expander("Data diagnostics"):
        st.json({"scores": snap.scores, "atm_iv": s.atm_iv, "ref_spx": s.ref_spx, "zero_gamma_raw": s.zero_gamma_raw})
        st.dataframe(snap.option_df.sort_values("gex", key=lambda x: x.abs(), ascending=False).head(100), width="stretch")


def render_trace_tab(snap):
    st.subheader("TRACE — 지지/저항 시계열 추적")
    if snap.trace is None or len(snap.trace.points) < 2:
        st.info("히스토리가 충분하지 않습니다. 대시보드를 여러 번 새로고침하면 시계열이 쌓입니다 (당일 기준 자동 누적).")
        return

    df = trace_to_df(snap.trace)
    st.line_chart(df.set_index("timestamp_utc")[["spot", "call_wall", "put_wall", "zero_gamma"]])

    sig = wall_trend_signal(snap.trace)
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Call Wall 안정성", f"{sig.get('call_wall_stability', 0):.0%}" if sig.get('call_wall_stability') is not None else "n/a")
        st.caption(sig.get("call_wall_classification", "n/a"))
    with c2:
        st.metric("Put Wall 안정성", f"{sig.get('put_wall_stability', 0):.0%}" if sig.get('put_wall_stability') is not None else "n/a")
        st.caption(sig.get("put_wall_classification", "n/a"))

    events = regime_change_events(snap.trace)
    if events:
        st.write("**Regime 전환 이력**")
        st.dataframe(pd.DataFrame(events), width="stretch")
    else:
        st.caption("오늘 regime 전환 없음")


def render_vol_dashboard_tab(snap):
    st.subheader("Volatility Dashboard — Term Structure")
    if snap.vol_term is None or not snap.vol_term.points:
        st.info("Term structure 데이터를 불러오지 못했습니다.")
        return

    sig = term_structure_signal(snap.vol_term)
    c1, c2, c3 = st.columns(3)
    c1.metric("Shape", sig.get("shape", "n/a"))
    c2.metric("Front IV", f"{sig.get('front_iv', 0):.2f}%" if sig.get("front_iv") else "n/a")
    c3.metric("Back IV", f"{sig.get('back_iv', 0):.2f}%" if sig.get("back_iv") else "n/a")
    st.info(sig.get("signal", ""))

    table = expected_move_table(snap.vol_term, snap.stats.spot)
    st.dataframe(table, width="stretch")
    if not table.empty:
        st.line_chart(table.set_index("dte")[["atm_iv_pct"]])


def render_hiro_tab(snap, enable_flow: bool):
    st.subheader("HIRO Flow — 실시간 옵션 헤징 압력 (근사)")
    st.caption("Lee-Ready tick rule 기반 근사치입니다. SpotGamma의 정확한 알고리즘과는 다를 수 있습니다.")
    if not enable_flow:
        st.warning("사이드바에서 'Enable HIRO Flow Stream'을 켜면 실시간 스트리밍을 시작합니다 (비용/지연 발생).")
        return
    if snap.flow is None or snap.flow.tick_count == 0:
        st.info("수집된 체결이 없습니다. 스트리밍 시간을 늘리거나 시장 활성 시간대에 다시 시도하세요.")
        return

    f = snap.flow
    c1, c2, c3 = st.columns(3)
    c1.metric("Net Call Flow", fmt_money(f.net_call_flow))
    c2.metric("Net Put Flow", fmt_money(f.net_put_flow))
    c3.metric("Dealer Delta Pressure", f"{f.net_dealer_delta_pressure:,.0f}")
    st.metric("Flow Bias", f.bias)
    st.caption(f"수집된 체결 수: {f.tick_count} | 윈도우: {f.window_start_utc} ~ {f.window_end_utc}")


def render_calculator_tab(snap):
    st.subheader("Options Calculator")
    spot = float(snap.stats.spot)

    c1, c2, c3, c4 = st.columns(4)
    strike = c1.number_input("Strike", value=float(round(spot / 5) * 5), step=5.0)
    dte = c2.number_input("DTE (days)", value=5, min_value=0, max_value=365)
    iv_pct = c3.number_input("IV (%)", value=float(snap.stats.atm_iv * 100) if snap.stats.atm_iv else 20.0, step=0.5)
    option_type = c4.selectbox("Type", ["C", "P"])

    g = full_greeks(spot, strike, max(dte, 0.5), iv_pct, option_type)
    c5, c6, c7, c8, c9 = st.columns(5)
    c5.metric("Theo Price", f"${g.price_estimate:,.2f}")
    c6.metric("Delta", f"{g.delta:.3f}")
    c7.metric("Gamma", f"{g.gamma:.5f}")
    c8.metric("Theta/day", f"${g.theta:,.2f}")
    c9.metric("Vega", f"${g.vega:,.2f}")

    st.divider()
    st.write("**What-If Scenario**")
    s1, s2, s3, s4 = st.columns(4)
    spot_move = s1.slider("Spot 이동 (pt)", -200.0, 200.0, 0.0, step=5.0)
    days_fwd = s2.slider("경과일", 0, int(dte), 0)
    iv_chg = s3.slider("IV 변화 (pt)", -20.0, 20.0, 0.0, step=0.5)
    side = s4.selectbox("Position", ["BUY", "SELL"])

    scenario = what_if_scenario(spot, strike, max(dte, 0.5), iv_pct, option_type, spot_move, days_fwd, iv_chg, qty=1, side=side)
    st.metric(f"시나리오 P&L ({side} 1계약)", f"${scenario.pnl:,.2f}", f"새 가격: ${scenario.new_price:,.2f}")


def render_recommendation_tab(snap):
    st.subheader("통합 최적 전략 추천")
    st.caption("GEX 후보 + TRACE 지지/저항 안정성 + Vol Term Structure + (옵션) HIRO Flow를 종합한 컨빅션 점수")

    recs = synthesize(snap)
    if not recs:
        st.warning("추천 가능한 후보가 없습니다.")
        return

    top = recs[0]
    st.success(f"**1순위: {top.candidate.name}** — 컨빅션 {top.final_score}/100 [{top.conviction_label}]")
    st.code(format_recommendation_report(top, snap.stats))

    st.write("**전체 후보 비교**")
    rows = []
    for r in recs:
        rows.append({
            "rank": recs.index(r) + 1,
            "name": r.candidate.name,
            "base_score": r.base_score,
            "final_score": r.final_score,
            "label": r.conviction_label,
            "confluence": r.confluence_count,
            "structure": r.candidate.structure,
        })
    st.dataframe(pd.DataFrame(rows), width="stretch")


def main():
    st.set_page_config(page_title="SPX Pro Suite", layout="wide")
    st.title("SPX Options Pro Suite")
    st.caption(f"{APP_VERSION} | live tastytrade adapter | paper trading only")

    with st.sidebar:
        symbol = st.text_input("Symbol", os.getenv("DEFAULT_SYMBOL", "SPX")).upper()
        max_dte = st.number_input("Max DTE (GEX)", 0, 365, env_int("GEX_MAX_DTE", 45))
        strike_window = st.slider("Strike window +/-", 0.02, 0.50, env_float("GEX_STRIKE_WINDOW_PCT", 0.08), 0.01)
        stream_seconds = st.slider("DXLink stream seconds", 0, 30, env_int("GEX_STREAM_SECONDS", 5))
        st.divider()
        enable_flow = st.checkbox("Enable HIRO Flow Stream", value=False)
        flow_seconds = st.slider("HIRO stream seconds", 5, 60, 20) if enable_flow else 20
        refresh = st.button("Refresh")
        if refresh:
            st.cache_data.clear()

    try:
        snap = load_snapshot_cached(symbol, int(max_dte), float(strike_window), int(stream_seconds), enable_flow, int(flow_seconds))
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    tabs = st.tabs(["📊 GEX Dashboard", "📈 TRACE", "🌊 Volatility Dashboard", "⚡ HIRO Flow", "🧮 Calculator", "🎯 통합 추천", "📝 Paper Trade"])

    with tabs[0]:
        render_gex_tab(snap)
    with tabs[1]:
        render_trace_tab(snap)
    with tabs[2]:
        render_vol_dashboard_tab(snap)
    with tabs[3]:
        render_hiro_tab(snap, enable_flow)
    with tabs[4]:
        render_calculator_tab(snap)
    with tabs[5]:
        render_recommendation_tab(snap)
    with tabs[6]:
        st.subheader("Paper Position")
        state = load_state()
        st.code(trade_report(state, state.get("pnl") if state else None, "Current Paper Trade"))
        st.subheader("Email Brief Preview")
        _, body = make_brief(snap)
        st.code(body)


if __name__ == "__main__":
    main()
