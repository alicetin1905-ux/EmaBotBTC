"""De trading-agent: verwerkt gesloten candles (entry-timeframe, standaard 15m) één voor één.

Volgorde per candle:
  1. openstaande entry-orders (van signaal op vorige candle) vullen op de open
  2. positie + schaduw-trades bijwerken met high/low/close (SL / TP / time-out)
  3. afgeronde schaduw-trades -> leervoorbeeld voor het model
  4. nieuw signaal op deze candle? -> model beslist: nemen (met welke RR) of overslaan

Live en backtest gebruiken exact dezelfde code; alleen de bron van de candles verschilt.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import pandas as pd

from .broker import Tracker, fill_entry
from .config import Config
from .journal import Journal
from .learner import Learner
from . import strategy

log = logging.getLogger(__name__)
WARMUP_BARS = 60


def ts(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


class Agent:
    def __init__(self, cfg: Config, journal: Journal, source: str = "live"):
        self.cfg = cfg
        self.j = journal
        self.source = source
        self.learner = Learner(cfg)
        for feats, outcomes, exp_r, model_rr in journal.resolved_samples():
            self.learner.add_sample(feats, outcomes, exp_r, model_rr)

        st = journal.get(f"state:{source}") or {}
        self.balance: float = st.get("balance", cfg.starting_balance)
        self.last_time: int | None = st.get("last_time")
        self.pending: list[dict] = st.get("pending", [])
        self.shadows: dict[str, Tracker] = {k: Tracker.from_dict(v) for k, v in st.get("shadows", {}).items()}
        pos = st.get("position")
        if pos:
            pos["tracker"] = Tracker.from_dict(pos["tracker"])
        self.position: dict | None = pos
        self.events: list[str] = []

    # ------------------------------------------------------------ status
    def save(self) -> None:
        pos = None
        if self.position:
            pos = dict(self.position, tracker=self.position["tracker"].to_dict())
        self.j.set(f"state:{self.source}", {
            "balance": self.balance,
            "last_time": self.last_time,
            "pending": self.pending,
            "shadows": {k: t.to_dict() for k, t in self.shadows.items()},
            "position": pos,
        })
        self.j.commit()

    def _event(self, msg: str) -> None:
        self.events.append(msg)
        log.info(msg)

    # ------------------------------------------------------------ verwerken
    def process(self, frame: pd.DataFrame) -> list[str]:
        """Verwerkt alle candles in `frame` (uitvoer van strategy.prepare) die nieuwer zijn dan de vorige run."""
        self.events = []
        times = frame["open_time"].to_numpy()
        for i in range(WARMUP_BARS, len(frame)):
            if self.last_time is not None and times[i] <= self.last_time:
                continue
            self.on_bar(frame, i)
            self.last_time = int(times[i])
        self.save()
        return self.events

    def on_bar(self, frame: pd.DataFrame, i: int) -> None:
        bar = frame.iloc[i]
        t, o, h, l, c = int(bar.open_time), float(bar.open), float(bar.high), float(bar.low), float(bar.close)
        slip = self.cfg.slippage_bps / 10_000

        # 1. openstaande entry-orders vullen (market: op de open, break: als trigger geraakt wordt)
        still_pending = []
        for p in self.pending:
            status, entry = fill_entry(p, o, h, l, slip)
            if status == "wait":
                p["bars_left"] = p.get("bars_left", 1) - 1
                still_pending.append(p)
                continue
            if status == "cancel":
                self.j.resolve_signal(p["signal_id"], None)
                if p["take"]:
                    self._event(f"[{ts(t)}] order {p['side'].upper()} geannuleerd (niet getriggerd)")
                continue
            self.j.set_signal_entry(p["signal_id"], entry)
            self.shadows[str(p["signal_id"])] = Tracker(
                p["side"], entry, p["stop"], [float(r) for r in self.cfg.rr_candidates],
                self.cfg.max_bars_in_trade, self.cfg.taker_fee, slip, self.cfg.maker_fee)
            if p["take"] and self.position is None:
                self._open_position(p, entry, t)
        self.pending = still_pending

        # 2. positie bijwerken
        if self.position:
            tr: Tracker = self.position["tracker"]
            tr.step(h, l, c)
            if tr.done:
                self._close_position(t)

        # 3. schaduw-trades bijwerken -> leren
        for sid in list(self.shadows):
            tr = self.shadows[sid]
            tr.step(h, l, c)
            if tr.done:
                outcomes = tr.outcomes()
                self.j.resolve_signal(int(sid), outcomes)
                feats, exp_r, model_rr = self.j.sample(int(sid))
                self.learner.add_sample(feats, outcomes, exp_r, model_rr)
                del self.shadows[sid]

        # 4. nieuw signaal?
        sig = strategy.detect(frame, i, self.cfg)
        if sig is None:
            return
        dec = self.learner.decide(sig.features)
        busy = self.position is not None or any(p["take"] for p in self.pending)
        decision = "taken" if dec.take and not busy else ("blocked" if dec.take else "skipped")
        reason = dec.reason + (" | al in positie" if decision == "blocked" else "")
        sid = self.j.add_signal(self.source, sig.time, sig.side, sig.features, decision, dec.phase,
                                reason, dec.rr, dec.expected_r, sig.stop, dec.model_rr)
        self.pending.append({"signal_id": sid, "side": sig.side, "stop": sig.stop,
                             "take": decision == "taken", "rr": dec.rr, "mode": self.cfg.entry_mode,
                             "trigger": sig.trigger, "bars_left": self.cfg.break_valid_bars})
        entry_txt = f"break {sig.trigger:.1f}" if self.cfg.entry_mode == "break" else f"@ {sig.signal_close:.1f}"
        self._event(f"[{ts(t)}] SIGNAAL {sig.side.upper()} {entry_txt} stop {sig.stop:.1f} -> "
                    f"{decision.upper()} ({reason})")

    # ------------------------------------------------------------ positie
    def _open_position(self, p: dict, entry: float, t: int) -> None:
        risk_dist = abs(entry - p["stop"])
        qty = self.balance * self.cfg.risk_per_trade / risk_dist
        qty = min(qty, self.balance * self.cfg.max_leverage / entry)
        tr = Tracker(p["side"], entry, p["stop"], [float(p["rr"])], self.cfg.max_bars_in_trade,
                     self.cfg.taker_fee, self.cfg.slippage_bps / 10_000, self.cfg.maker_fee)
        trade_id = self.j.open_trade(p["signal_id"], self.source, p["side"], t, entry, p["stop"],
                                     tr.target(p["rr"]), p["rr"], qty)
        self.position = {"trade_id": trade_id, "signal_id": p["signal_id"], "qty": qty,
                         "entry_time": t, "tracker": tr}
        self._event(f"[{ts(t)}] OPEN {p['side'].upper()} {qty:.4f} BTC @ {entry:.1f} | SL {p['stop']:.1f} "
                    f"TP {tr.target(p['rr']):.1f} (RR {p['rr']})")

    def _close_position(self, t: int) -> None:
        pos, tr = self.position, self.position["tracker"]
        res = next(iter(tr.results.values()))
        qty, exit_px = pos["qty"], res["exit"]
        gross = tr.d * (exit_px - tr.entry) * qty
        fees = qty * (self.cfg.taker_fee * tr.entry + res["fee_rate"] * exit_px)
        pnl = gross - fees
        self.balance += pnl
        r = pnl / (tr.risk * qty)
        self.j.close_trade(pos["trade_id"], t, exit_px, res["reason"], pnl, fees, r, res["bars"], self.balance)
        self._event(f"[{ts(t)}] CLOSE {tr.side.upper()} @ {exit_px:.1f} ({res['reason']}) "
                    f"PnL {pnl:+.2f} USDT ({r:+.2f}R) | balans {self.balance:.2f}")
        self.position = None
