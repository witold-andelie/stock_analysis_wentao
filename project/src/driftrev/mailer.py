"""Emailing Brief (OPM SD7, R5.1 push channel): the two-market brief as a Chinese email over SMTP.

Some agents' web tools refuse new, unindexed URLs (ChatGPT, 2026-12-03), so the daily brief is pushed instead of
fetched. Standard library only: the manual resend workflow runs it without installing the project.

Configuration (GitHub Actions secrets; recipients never enter the repository):
    SMTP_USER        sending account, e.g. a Gmail address
    SMTP_PASSWORD    its app password (Gmail: Google Account → Security → App passwords)
    BRIEF_EMAIL_TO   recipients, comma-separated
    SMTP_HOST, SMTP_PORT   optional, default smtp.gmail.com and 465 (SSL)

    # after a daily run: send only if this run's market reached a new session vs. the brief still on Pages
    python -m driftrev.mailer pages/brief.json --market de --previous https://…/brief.json
    # resend the brief that is live now (manual workflow); --dry-run prints instead of sending
    python -m driftrev.mailer https://…/brief.json --force
"""

from __future__ import annotations

import argparse
import html
import json
import os
import smtplib
import ssl
import sys
import urllib.request
from email.message import EmailMessage
from email.utils import formataddr
from pathlib import Path

PAGES = "https://witold-andelie.github.io/stock_analysis_wentao/"
MARKET_ZH = {"us": "美股 · S&P 1500", "de": "德股 · DAX / MDAX / SDAX"}
SHORT_ZH = {"us": "美股", "de": "德股"}
FAMILY_ZH = {"earnings_up": "财报后上涨", "earnings_down": "财报后下跌", "earnings_crash": "财报后暴跌",
             "shock_crash": "单日暴跌", "momentum_breakout": "动量突破", "earnings": "财报", "shock": "单日暴跌"}


def _tls() -> ssl.SSLContext:
    """Default TLS context, with certifi's CA bundle when installed (python.org builds on macOS ship none)."""
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def load(src: str) -> dict | None:
    """brief.json from a path or an http(s) URL; None if it cannot be read (e.g. nothing deployed yet)."""
    try:
        if src.startswith(("http://", "https://")):
            req = urllib.request.Request(src, headers={"User-Agent": "driftrev-mailer", "Cache-Control": "no-cache"})
            with urllib.request.urlopen(req, timeout=20, context=_tls()) as resp:  # noqa: S310 - fixed https Pages URL or local path
                return json.loads(resp.read().decode("utf-8"))
        return json.loads(Path(src).read_text())
    except (OSError, ValueError):
        return None


def _market(brief: dict | None, code: str) -> dict:
    return next((m for m in (brief or {}).get("markets", []) if m.get("market") == code), {})


def is_new(brief: dict, previous: dict | None, market: str) -> bool:
    """True if `market` has published data and its session differs from the previously deployed brief."""
    now = _market(brief, market)
    if now.get("status") != "ok":
        return False
    return now.get("data_through") != _market(previous, market).get("data_through")


def _pct(v, signed: bool = False) -> str:
    return "–" if v is None else (f"{v:+.1%}" if signed else f"{v:.0%}")


def _money(v) -> str:
    return "–" if v is None else f"{v:,.2f}"


def _signal_zh(r: dict, currency: str) -> str:
    fam = FAMILY_ZH.get(r.get("event_family"), str(r.get("event_family", "")).replace("_", " "))
    return (f"{r.get('ticker')} {r.get('company') or ''}｜{fam}｜{r.get('tier')}｜P {_pct(r.get('prob'))}｜"
            f"预期净收益 {_pct(r.get('expected_net_return'), signed=True)}｜参考价 {_money(r.get('entry_ref_price'))} "
            f"{currency}｜止损 {_money(r.get('stop_loss_price'))} / 目标 {_money(r.get('take_profit_price'))}｜"
            f"最晚离场 {r.get('exit_by_date') or '–'}")


def _blocks(brief: dict, updated: str | None) -> list[tuple[str, str]]:
    """(kind, text) blocks shared by the text and HTML bodies: h (heading), p (paragraph), li (list item)."""
    out = [("p", f"DriftRev 每日简报，生成于 {brief.get('generated_at', '?')}。"),
           ("p", "P = 模型估计的概率：从下一个交易日开盘到 10 个交易日后收盘，涨幅至少 2%。"
                 "只有达到观察线（WATCH）及以上的信号才会被策略考虑。")]
    for code in ("de", "us"):
        m = _market(brief, code)
        name = MARKET_ZH[code]
        if m.get("status") != "ok":
            out += [("h", name), ("p", "暂无发布的结果。")]
            continue
        flag = "（本次更新）" if code == updated else ""
        out.append(("h", f"{name}｜数据日期 {m.get('data_through')}{flag}"))
        reg, model = m.get("regime") or {}, m.get("model") or {}
        state = f"市场状态：{reg.get('state')}（{reg.get('points')}/5 分）"
        out.append(("p", state + ("。市场处于 stressed 状态：策略今天不开新仓。" if reg.get("no_new_positions") else "。")))
        cur = m.get("currency") or ""
        if m.get("rated"):
            out.append(("p", f"当天事件 {m.get('n_events')} 个；达到观察线及以上的信号："))
            out += [("li", _signal_zh(r, cur)) for r in m["rated"]]
        elif m.get("n_events"):
            out.append(("p", f"当天事件 {m.get('n_events')} 个，没有达到观察线（WATCH）的信号。"
                             f"概率最高的 {len(m.get('top_by_prob') or [])} 只"
                             f"（门槛 {_pct(model.get('threshold'))}，未达观察线，仅供参考，策略不会交易）："))
            out += [("li", _signal_zh(r, cur)) for r in m.get("top_by_prob") or []]
        else:
            out.append(("p", "当天没有符合条件的事件（财报、单日暴跌或突破）。"))
    out += [("p", f"完整简报（英文）：{PAGES}brief.md"),
            ("p", "研究输出，不构成投资建议。此邮件由 GitHub Actions 在每日运行结束后自动发送。")]
    return out


def render(brief: dict, updated: str | None = None) -> tuple[str, str, str]:
    """(subject, plain text, HTML) in Chinese; `updated` marks the market this run refreshed."""
    parts = []
    for code in ("de", "us"):
        m = _market(brief, code)
        date = m.get("data_through") if m.get("status") == "ok" else "无数据"
        parts.append(f"{SHORT_ZH[code]} {date}" + ("（新）" if code == updated else ""))
    subject = "DriftRev 每日简报｜" + "｜".join(parts)
    blocks = _blocks(brief, updated)
    lines = []
    for i, (k, t) in enumerate(blocks):  # blank line before a heading and after a list
        gap = k == "h" or (k == "p" and i and blocks[i - 1][0] == "li")
        lines.append(("\n" if gap else "") + ("· " + t if k == "li" else t))
    text = "\n".join(lines) + "\n"
    body, in_list = "", False
    for k, t in blocks:
        if (k == "li") != in_list:
            body, in_list = body + ("<ul>" if k == "li" else "</ul>"), k == "li"
        tag = {"h": "h3", "p": "p", "li": "li"}[k]
        body += f"<{tag}>{html.escape(t)}</{tag}>"
    body += "</ul>" if in_list else ""
    page = ('<!doctype html><html lang="zh"><head><meta charset="utf-8"></head>'
            f'<body style="font-family:system-ui,sans-serif;max-width:46rem">{body}</body></html>')
    return subject, text, page


def recipients(env: dict | None = None) -> list[str]:
    raw = (env if env is not None else os.environ).get("BRIEF_EMAIL_TO", "")
    return [a.strip() for a in raw.split(",") if a.strip()]


def send(subject: str, text: str, page: str, env: dict | None = None) -> int:
    """Send over SMTP (SSL); returns the number of recipients. Never prints the password or the addresses."""
    env = env if env is not None else os.environ
    user, password, to = env.get("SMTP_USER", ""), env.get("SMTP_PASSWORD", ""), recipients(env)
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = formataddr(("DriftRev", user))
    msg["To"] = to[0] if len(to) == 1 else user  # several recipients go in Bcc, hidden from each other
    msg.set_content(text)
    msg.add_alternative(page, subtype="html")
    host, port = env.get("SMTP_HOST") or "smtp.gmail.com", int(env.get("SMTP_PORT") or 465)
    with smtplib.SMTP_SSL(host, port, context=_tls(), timeout=30) as smtp:
        smtp.login(user, password)
        smtp.send_message(msg, from_addr=user, to_addrs=to)
    return len(to)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Email the two-market brief (R5.1 push channel)")
    ap.add_argument("brief", help="brief.json path or URL")
    ap.add_argument("--market", choices=["us", "de"], help="the market this run refreshed (marks it, gates sending)")
    ap.add_argument("--previous", help="brief.json that was live before this run (path or URL)")
    ap.add_argument("--force", action="store_true", help="send even if no market reached a new session")
    ap.add_argument("--dry-run", action="store_true", help="print subject and text instead of sending")
    a = ap.parse_args(argv)
    brief = load(a.brief)
    if not brief:
        print("mailer: brief not readable, nothing sent")
        return 1
    if not a.force and a.market and not is_new(brief, load(a.previous) if a.previous else None, a.market):
        print(f"mailer: {a.market} has no new session since the last brief, nothing sent")
        return 0
    subject, text, page = render(brief, a.market)
    if a.dry_run:
        print(subject + "\n" + text)
        return 0
    if not (os.environ.get("SMTP_USER") and os.environ.get("SMTP_PASSWORD") and recipients()):
        print("mailer: SMTP_USER / SMTP_PASSWORD / BRIEF_EMAIL_TO not set, email skipped")
        return 0
    n = send(subject, text, page)
    print(f"mailer: sent to {n} recipient(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
