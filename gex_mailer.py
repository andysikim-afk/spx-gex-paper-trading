from __future__ import annotations

import argparse
import asyncio
import os
import smtplib
from datetime import datetime
from email.mime.text import MIMEText

from dotenv import load_dotenv

from core.market import load_snapshot
from core.strategy import entry_allowed
from core.utils import env_bool, env_float, env_int, fmt_level, fmt_money, pct_level, safe_float
from paper_trader import create_trade, trade_report, update_trade, load_state

load_dotenv()


def make_brief(snapshot) -> tuple[str, str]:
    s = snapshot.stats
    top = snapshot.candidates[0] if snapshot.candidates else None
    zg = "n/a" if s.zero_gamma is None else f"{fmt_level(s.zero_gamma)} ({pct_level(s.zero_gamma, s.spot)})"
    subject = f"SPX | {s.regime} | {top.name if top else 'No Trade'}"
    lines = [
        "SPX GEX Brief",
        f"Time: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "[Market]",
        f"Spot {s.spot:,.2f} | Ref {fmt_level(s.ref_spx)} | Net GEX {fmt_money(s.net_gex)} | Regime {s.regime}",
        f"Put Wall {fmt_level(s.put_wall)} | Zero Gamma {zg} | Call Wall {fmt_level(s.call_wall)}",
        f"Expected Move 1D: +/- {fmt_level(s.expected_move_1d)} pts",
        "",
        "[Action]",
        f"Top Trade: {top.name if top else 'n/a'} | {top.score if top else 0}/100",
        f"DTE: {top.recommended_dte if top else 'n/a'}",
        f"Structure: {top.structure if top else 'n/a'}",
        f"Trigger: {top.use_when if top else 'n/a'}",
        "",
        "[Mental Check]",
        f"Confidence: {snapshot.mental.confidence} | FOMO: {snapshot.mental.fomo_risk} | Tilt: {snapshot.mental.tilt_risk} | Size: {snapshot.mental.suggested_size:.1f}R",
        f"Process Note: {snapshot.mental.note}",
        "",
        "[Risk]",
        "Defined-risk only. Skip if bid/ask, credit/debit, or max-loss is unattractive.",
    ]
    return subject, "\n".join(lines)


def send_email(subject: str, body: str) -> None:
    to_addr = os.getenv("EMAIL_TO") or os.getenv("GEX_EMAIL_TO")
    from_addr = os.getenv("EMAIL_FROM") or os.getenv("SMTP_USERNAME")
    host = os.getenv("SMTP_SERVER") or os.getenv("EMAIL_SMTP_HOST")
    user = os.getenv("SMTP_USERNAME")
    password = os.getenv("SMTP_PASSWORD")
    port = int(os.getenv("SMTP_PORT", "587"))
    if not to_addr or not from_addr or not host:
        print("Email not configured; printing report only.")
        print(body)
        return
    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = subject
    msg["From"] = from_addr
    msg["To"] = to_addr
    with smtplib.SMTP(host, port) as smtp:
        smtp.starttls()
        if user and password:
            smtp.login(user, password)
        smtp.send_message(msg)


async def build_and_optionally_trade(paper_mode: str) -> tuple[str, str]:
    snap = await load_snapshot(
        symbol=os.getenv("DEFAULT_SYMBOL", "SPX"),
        max_dte=env_int("GEX_MAX_DTE", 45),
        strike_window_pct=env_float("GEX_STRIKE_WINDOW_PCT", 0.08),
        stream_seconds=env_int("GEX_STREAM_SECONDS", 5),
    )
    subject, body = make_brief(snap)
    if env_bool("PAPER_TRADE_ENABLED", True) and paper_mode != "none":
        if paper_mode == "entry":
            allowed, reason = entry_allowed(snap.candidates, snap.mental, snap.stats)
            active = load_state()
            if active and active.get("status") == "OPEN" and active.get("trade_date") == datetime.utcnow().strftime("%Y-%m-%d"):
                state, pnl = update_trade(snap.option_df, snap.stats.spot)
                body += "\n\n" + trade_report(state, pnl, "Paper Trade Update; existing entry kept")
            elif allowed:
                state = create_trade(snap.candidates[0], snap.option_df, snap.stats.spot)
                body += "\n\n" + trade_report(state, 0.0, "Paper Trade Entry")
                subject += " | Paper Entry"
            else:
                body += f"\n\n[Paper Trade]\nNo new paper entry: {reason}"
                subject += " | Entry Blocked"
        else:
            state, pnl = update_trade(snap.option_df, snap.stats.spot, close=(paper_mode == "close"))
            body += "\n\n" + trade_report(state, pnl, "Paper Trade Close" if paper_mode == "close" else "Paper Trade Update")
            if pnl is not None:
                subject += f" | Paper P&L ${pnl:,.0f}"
    return subject, body


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--paper-entry", action="store_true")
    parser.add_argument("--update", action="store_true")
    parser.add_argument("--close", action="store_true")
    args = parser.parse_args()
    mode = "none"
    if args.paper_entry:
        mode = "entry"
    elif args.update or args.test:
        mode = "update"
    elif args.close:
        mode = "close"
    subject, body = asyncio.run(build_and_optionally_trade(mode))
    send_email(subject, body)
    print("Email/report generated:", subject)


if __name__ == "__main__":
    main()
