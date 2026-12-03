"""R5.1 push channel: the two-market brief as a Chinese email (driftrev.mailer)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

from driftrev import mailer

PROJECT = Path(__file__).resolve().parents[1]
WF = PROJECT.parent / ".github" / "workflows"


def _sig(ticker, prob, tier="SKIP", family="momentum_breakout"):
    return {"ticker": ticker, "company": f"{ticker} AG", "event_family": family, "tier": tier, "prob": prob,
            "expected_net_return": 0.009, "entry_ref_price": 67.3, "stop_loss_price": 64.09,
            "take_profit_price": 76.93, "exit_by_date": "2026-12-14"}


def _market(code, through, *, rated=(), top=(), n=3, state="normal", currency="EUR"):
    return {"market": code, "status": "ok", "currency": currency, "data_through": through,
            "regime": {"state": state, "points": 1, "no_new_positions": state == "stressed"},
            "model": {"name": "rf", "threshold": 0.5, "test_auc": 0.547, "test_base_rate": 0.37},
            "n_events": n, "rated": list(rated), "top_by_prob": list(top)}


def _brief(de, us):
    return {"generated_at": "2026-12-03 18:59 UTC", "markets": [us, de]}


BRIEF = _brief(_market("de", "2026-12-03", top=[_sig("FRA.DE", 0.38)]),
               _market("us", "2026-12-02", rated=[_sig("MRVL", 0.61, "BUY", "earnings_up")], currency="USD"))


def test_render_chinese_both_markets():
    subject, text, page = mailer.render(BRIEF, "de")
    assert subject == "DriftRev 每日简报｜德股 2026-12-03（新）｜美股 2026-12-02"
    assert text.index("德股 · DAX / MDAX / SDAX｜数据日期 2026-12-03（本次更新）") < text.index("美股 · S&P 1500")
    assert "没有达到观察线（WATCH）的信号" in text and "门槛 50%，未达观察线，仅供参考，策略不会交易" in text
    assert "· FRA.DE FRA.DE AG｜动量突破｜SKIP｜P 38%｜预期净收益 +0.9%｜参考价 67.30 EUR｜止损 64.09 / 目标 76.93" in text
    assert "达到观察线及以上的信号：\n· MRVL MRVL AG｜财报后上涨｜BUY｜P 61%" in text
    assert "\n\n完整简报（英文）：https://witold-andelie.github.io/stock_analysis_wentao/brief.md" in text
    assert "研究输出，不构成投资建议" in text and "onrender" not in text  # Pages only, no Render links
    assert "<ul><li>FRA.DE" in page and "<h3>美股 · S&amp;P 1500｜数据日期 2026-12-02</h3>" in page


def test_render_quiet_stressed_and_missing():
    brief = _brief(_market("de", "2026-12-03", n=0, state="stressed"), {"market": "us", "status": "missing"})
    subject, text, _ = mailer.render(brief)
    assert subject == "DriftRev 每日简报｜德股 2026-12-03｜美股 无数据"
    assert "策略今天不开新仓" in text and "当天没有符合条件的事件" in text and "暂无发布的结果" in text


def test_is_new_gates_on_this_markets_session():
    prev = _brief(_market("de", "2026-12-02"), _market("us", "2026-12-02"))
    assert mailer.is_new(BRIEF, prev, "de") and not mailer.is_new(BRIEF, prev, "us")
    assert mailer.is_new(BRIEF, None, "us")  # nothing deployed yet
    assert not mailer.is_new(_brief({"market": "de", "status": "missing"}, _market("us", "x")), None, "de")


class FakeSMTP:
    sent: list = []

    def __init__(self, host, port, context=None, timeout=None):
        self.host, self.port = host, port

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def login(self, user, password):
        FakeSMTP.sent.append(("login", user, password))

    def send_message(self, msg, from_addr=None, to_addrs=None):
        FakeSMTP.sent.append(("send", msg, from_addr, to_addrs, self.host, self.port))


def test_send_and_main(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(mailer.smtplib, "SMTP_SSL", FakeSMTP)
    FakeSMTP.sent = []
    new, old = tmp_path / "brief.json", tmp_path / "old.json"
    new.write_text(json.dumps(BRIEF))
    old.write_text(json.dumps(_brief(_market("de", "2026-12-02"), _market("us", "2026-12-02"))))
    for k in ("SMTP_USER", "SMTP_PASSWORD", "BRIEF_EMAIL_TO", "SMTP_HOST", "SMTP_PORT"):
        monkeypatch.delenv(k, raising=False)
    # not configured: skipped, exit 0 (the daily run must not fail)
    assert mailer.main([str(new), "--market", "de", "--previous", str(old)]) == 0
    assert "not set, email skipped" in capsys.readouterr().out and FakeSMTP.sent == []
    monkeypatch.setenv("SMTP_USER", "sender@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "app-password-123")
    monkeypatch.setenv("BRIEF_EMAIL_TO", "friend@example.com")
    # the US session did not change: nothing sent
    assert mailer.main([str(new), "--market", "us", "--previous", str(old)]) == 0
    assert "us has no new session" in capsys.readouterr().out and FakeSMTP.sent == []
    assert mailer.main([str(new), "--market", "de", "--previous", str(old)]) == 0
    out = capsys.readouterr().out
    assert out.strip() == "mailer: sent to 1 recipient(s)"  # no addresses, no password in the log
    (_, user, password), (_, msg, frm, to, host, port) = FakeSMTP.sent
    assert (user, password, frm, to, host, port) == ("sender@example.com", "app-password-123", "sender@example.com",
                                                     ["friend@example.com"], "smtp.gmail.com", 465)
    assert msg["To"] == "friend@example.com" and msg["From"] == "DriftRev <sender@example.com>"
    assert msg["Subject"].startswith("DriftRev 每日简报｜德股 2026-12-03（新）")
    assert {p.get_content_type() for p in msg.iter_parts()} == {"text/plain", "text/html"}
    # several recipients are hidden from each other (To = sender, all in the envelope)
    FakeSMTP.sent = []
    monkeypatch.setenv("BRIEF_EMAIL_TO", "a@example.com, b@example.com")
    assert mailer.main([str(new), "--force"]) == 0
    _, (_, msg, _, to, _, _) = FakeSMTP.sent
    assert to == ["a@example.com", "b@example.com"] and msg["To"] == "sender@example.com"
    assert mailer.main([str(tmp_path / "missing.json")]) == 1


def test_mailer_is_standard_library_only():
    """The manual resend workflow runs it without installing the project."""
    code = ("import sys; sys.path.insert(0, 'src'); import driftrev.mailer; "
            "bad = [m for m in ('pandas', 'numpy', 'requests', 'yaml') if m in sys.modules]; "
            "sys.exit(f'third-party import: {bad}' if bad else 0)")
    subprocess.run([sys.executable, "-I", "-c", code], cwd=PROJECT, check=True)


def test_workflows_email_the_brief():
    for name, market in (("daily.yml", "us"), ("daily_de.yml", "de")):
        text = (WF / name).read_text()
        step = text.split("- name: Email the brief\n", 1)[1].split("\n      - ", 1)[0].split("\n  deploy-pages:", 1)[0]
        assert "continue-on-error: true" in step
        for secret in ("SMTP_USER", "SMTP_PASSWORD", "BRIEF_EMAIL_TO"):
            assert f"{secret}: ${{{{ secrets.{secret} }}}}" in step
        assert (f"python -m driftrev.mailer pages/brief.json --market {market} "
                "--previous https://witold-andelie.github.io/stock_analysis_wentao/brief.json") in step
        assert text.index("python -m driftrev.report brief pages") < text.index("- name: Email the brief")
    manual = yaml.safe_load((WF / "brief_email.yml").read_text())
    assert list(manual[True]) == ["workflow_dispatch"]  # YAML reads the key `on` as True
    run = manual["jobs"]["send"]["steps"][-1]["run"]
    assert "driftrev.mailer https://witold-andelie.github.io/stock_analysis_wentao/brief.json --force" in run


def test_no_mail_addresses_in_tracked_files():
    """Recipients and the sending account live only in GitHub secrets, never in the public repository."""
    tracked = subprocess.run(["git", "ls-files", "-z"], cwd=PROJECT.parent, capture_output=True, check=True).stdout
    domain = "@" + "gmail.com"  # split so this file does not match itself
    hits = [name for name in tracked.decode().split("\0") if name and not name.endswith((".png", ".svg", ".parquet"))
            and domain in (PROJECT.parent / name).read_text(errors="ignore")]
    assert hits == []
