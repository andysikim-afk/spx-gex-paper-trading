from __future__ import annotations

import asyncio
import os
from datetime import datetime, timezone

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from core.market import load_snapshot
from core.utils import env_float, env_int, fmt_level, fmt_money, pct_level
from gex_mailer import make_brief
from paper_trader import load_state, trade_report

load_dotenv()
APP_VERSION = "v4.1-premium-aware-paper"


@st.cache_data(ttl=60, show_spinner=False)
def load_snapshot_cached(symbol: str, max_dte: int, strike_window_pct: float, stream_seconds: int):
    return asyncio.run(load_snapshot(symbol, max_dte, strike_window_pct, stream_seconds))


def main():
    st.set_page_config(page_title="SPX GEX Paper v4", layout="wide")
    st.title("SPX Gamma Exposure Paper Trading v4")
    st.caption(f"{APP_VERSION} | live tastytrade adapter | paper trading only")

    with st.sidebar:
        symbol = st.text_input("Symbol", os.getenv("DEFAULT_SYMBOL", "SPX")).upper()
        max_dte = st.number_input("Max DTE", 0, 365, env_int("GEX_MAX_DTE", 45))
        strike_window = st.slider("Strike window +/-", 0.02, 0.50, env_float("GEX_STRIKE_WINDOW_PCT", 0.08), 0.01)
        stream_seconds = st.slider("DXLink stream seconds", 0, 30, env_int("GEX_STREAM_SECONDS", 5))
        refresh = st.button("Refresh")
        if refresh:
            st.cache_data.clear()

    try:
        snap = load_snapshot_cached(symbol, int(max_dte), float(strike_window), int(stream_seconds))
    except Exception as exc:
        st.error(str(exc))
        st.stop()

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

    st.subheader("Institutional Gamma Strategy v4")
    top = snap.candidates[0]
    a, b, c = st.columns([2, 1, 1])
    a.metric("Top Trade", top.name)
    b.metric("Score", f"{top.score}/100")
    c.metric("DTE", top.recommended_dte)
    st.write(f"**Structure:** {top.structure}")
    st.write(f"**Use when:** {top.use_when}")
    st.write(f"**Rationale:** {top.rationale}")

    st.subheader("Mental Game Check")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Confidence", snap.mental.confidence)
    m2.metric("FOMO Risk", snap.mental.fomo_risk)
    m3.metric("Tilt Risk", snap.mental.tilt_risk)
    m4.metric("Suggested Size", f"{snap.mental.suggested_size:.1f}R")
    st.caption(snap.mental.note)

    st.subheader("Trade Ranking")
    rank_df = pd.DataFrame([{
        "rank": c.rank, "name": c.name, "score": c.score, "dte": c.recommended_dte,
        "structure": c.structure, "rationale": c.rationale,
    } for c in snap.candidates])
    st.dataframe(rank_df, width="stretch")

    st.subheader("Paper Position")
    state = load_state()
    st.code(trade_report(state, state.get("pnl") if state else None, "Current Paper Trade"))

    st.subheader("Email Brief Preview")
    _, body = make_brief(snap)
    st.code(body)

    with st.expander("Data diagnostics"):
        st.json({
            "scores": snap.scores,
            "atm_iv": s.atm_iv,
            "ref_spx": s.ref_spx,
            "zero_gamma_raw": s.zero_gamma_raw,
        })
        st.dataframe(snap.option_df.sort_values("gex", key=lambda x: x.abs(), ascending=False).head(100), width="stretch")


if __name__ == "__main__":
    main()
