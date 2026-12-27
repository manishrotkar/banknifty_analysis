"""Zero-Dependency Telegram Mobile Alert Notifier for ISOQUANT Paper Portfolio & AWS Runner.

- Strictly read-only / paper-trading notifications ONLY (zero broker order placement).
- Uses Python standard library `urllib.request` so AWS `t3.micro` needs zero extra packages.
- Reads credentials from SQLite `paper_telegram_settings` OR environment variables
  (`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `TELEGRAM_ENABLED`) — never committed to Git.
"""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
import urllib.error
import urllib.request
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
DEFAULT_DB_PATH = Path.home() / ".local/share/isoquant/advanced_paper_portfolio.sqlite3"


def _tg_connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS paper_telegram_settings (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            enabled INTEGER NOT NULL DEFAULT 0,
            bot_token TEXT NOT NULL DEFAULT '',
            chat_id TEXT NOT NULL DEFAULT '',
            last_sent_at TEXT NOT NULL DEFAULT '',
            last_status TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        INSERT OR IGNORE INTO paper_telegram_settings
            (id, enabled, bot_token, chat_id, last_sent_at, last_status, updated_at)
        VALUES (1, 0, '', '', '', '', ?)
        """,
        (datetime.now(IST).isoformat(),),
    )
    conn.commit()
    return conn


def _mask_token(tok: str) -> str:
    t = str(tok or "").strip()
    if not t:
        return ""
    if len(t) <= 10:
        return "***"
    return f"{t[:6]}...{t[-4:]}"


def get_telegram_config(*, db_path: Path | str | None = None, mask_token: bool = True) -> dict:
    """Return effective Telegram alert config (SQLite values, falling back to env vars on AWS)."""
    with _tg_connect(db_path) as conn:
        row = dict(conn.execute("SELECT * FROM paper_telegram_settings WHERE id = 1").fetchone())

    env_tok = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    env_cid = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    env_en = os.environ.get("TELEGRAM_ENABLED", "").strip().lower() in ("1", "true", "yes", "on")

    tok = str(row.get("bot_token") or "").strip() or env_tok
    cid = str(row.get("chat_id") or "").strip() or env_cid
    enabled = bool(row.get("enabled")) or (env_en and bool(tok and cid))
    source = "SQLITE" if row.get("bot_token") else ("ENV" if env_tok else "UNCONFIGURED")

    return {
        "enabled": enabled,
        "has_token": bool(tok),
        "bot_token_masked": _mask_token(tok),
        "bot_token": _mask_token(tok) if mask_token else tok,
        "chat_id": cid,
        "source": source,
        "last_sent_at": row.get("last_sent_at") or "",
        "last_status": row.get("last_status") or "",
        "updated_at": row.get("updated_at") or "",
    }


def update_telegram_config(
    *,
    enabled: bool | None = None,
    bot_token: str | None = None,
    chat_id: str | None = None,
    db_path: Path | str | None = None,
) -> dict:
    """Persist Telegram alert settings locally in SQLite (keeps existing token if blank/masked)."""
    cur = get_telegram_config(db_path=db_path, mask_token=False)
    new_en = 1 if (cur["enabled"] if enabled is None else bool(enabled)) else 0
    raw_tok = str(bot_token or "").strip()
    # Ignore placeholder masked value when user only updates chat_id or enabled toggle
    if not raw_tok or "..." in raw_tok or raw_tok == "***":
        final_tok = cur["bot_token"]
    else:
        final_tok = raw_tok
    final_cid = cur["chat_id"] if chat_id is None else str(chat_id).strip()
    now_iso = datetime.now(IST).isoformat()
    with _tg_connect(db_path) as conn:
        conn.execute(
            """
            UPDATE paper_telegram_settings
               SET enabled = ?, bot_token = ?, chat_id = ?, updated_at = ?
             WHERE id = 1
            """,
            (new_en, final_tok, final_cid, now_iso),
        )
        conn.commit()
    return get_telegram_config(db_path=db_path, mask_token=True)


def send_telegram_alert(
    title: str,
    body: str,
    *,
    force: bool = False,
    db_path: Path | str | None = None,
) -> dict:
    """Send a Telegram mobile notification (never raises; returns delivery status dict)."""
    cfg = get_telegram_config(db_path=db_path, mask_token=False)
    if (not force) and (not cfg["enabled"]):
        return {"sent": False, "reason": "Telegram alerts disabled"}
    tok = cfg["bot_token"]
    cid = cfg["chat_id"]
    if not tok or not cid:
        return {"sent": False, "reason": "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID"}

    ts_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
    text = f"{title}\n\n{body}\n\nTime: {ts_ist}\n(ISOQUANT Paper Trading Alert — Manual Fyers Entry)"
    url = f"https://api.telegram.org/bot{tok}/sendMessage"
    payload = json.dumps({"chat_id": cid, "text": text, "disable_web_page_preview": True}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")

    status_msg = ""
    sent = False
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            raw = json.loads(resp.read().decode("utf-8") or "{}")
            sent = bool(raw.get("ok"))
            status_msg = "OK" if sent else str(raw.get("description") or "Telegram API returned ok=false")
    except urllib.error.HTTPError as exc:
        status_msg = f"HTTP {exc.code}: Check Bot Token & Chat ID"
    except Exception as exc:
        status_msg = f"Network error: {type(exc).__name__}"

    now_iso = datetime.now(IST).isoformat()
    try:
        with _tg_connect(db_path) as conn:
            conn.execute(
                "UPDATE paper_telegram_settings SET last_sent_at = ?, last_status = ?, updated_at = ? WHERE id = 1",
                (now_iso if sent else cfg["last_sent_at"], status_msg[:180], now_iso),
            )
            conn.commit()
    except Exception:
        pass
    return {"sent": sent, "reason": status_msg}


def send_test_telegram_alert(*, db_path: Path | str | None = None) -> dict:
    return send_telegram_alert(
        "⚡ ISOQUANT Telegram Alert Connected!",
        "Your BANKNIFTY Paper Trading Bot is connected to Telegram.\n"
        "You will receive instant alerts for:\n"
        "• 09:10 IST Morning Token & Bot Armed Check\n"
        "• Approaching Setup / Auto Paper Entry (Strike, LTP, SL, Target)\n"
        "• Auto Paper Exit (SL / Target / KAMA / 15:25 Square-Off + P&L)\n"
        "• 15:35 IST Daily Paper Summary",
        force=True,
        db_path=db_path,
    )
