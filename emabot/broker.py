"""Paper-trading logica: posities volgen tot SL / TP / time-out.

Exits worden bepaald met de high/low van elke gesloten 5m candle. Raakt een candle zowel
SL als TP, dan wordt (conservatief) de SL aangenomen.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


def fee_r(entry: float, exit: float, risk: float, entry_fee: float, exit_fee: float) -> float:
    """Fees (entry + exit) uitgedrukt in R."""
    return (entry_fee * entry + exit_fee * exit) / risk


def fill_entry(p: dict, o: float, h: float, low: float, slippage: float) -> tuple[str, float | None]:
    """Probeert een entry-order te vullen op een candle.

    p: {"side", "stop", "mode": "market"|"break", "trigger", "bars_left"}
    Geeft ("fill", prijs), ("wait", None) of ("cancel", None).
    """
    d = 1 if p["side"] == "long" else -1
    stop = p["stop"]
    if p.get("mode", "market") == "market":
        entry = o * (1 + d * slippage)
        if d * (entry - stop) <= 0:
            return "cancel", None          # prijs al voorbij de stop
        return "fill", entry
    trig = p["trigger"]
    if d * (o - trig) >= 0:                # gap voorbij trigger -> vullen op de open
        if d * (o - stop) <= 0:
            return "cancel", None
        return "fill", o * (1 + d * slippage)
    if (h >= trig) if d == 1 else (low <= trig):
        return "fill", trig * (1 + d * slippage)
    if (low <= stop) if d == 1 else (h >= stop):
        return "cancel", None              # stop geraakt voordat de break kwam
    if p.get("bars_left", 1) <= 1:
        return "cancel", None              # order verlopen
    return "wait", None


@dataclass
class Tracker:
    """Volgt één entry met meerdere mogelijke targets (één per RR)."""

    side: str
    entry: float
    stop: float
    rrs: list[float]
    max_bars: int
    fee: float
    slippage: float                       # als fractie, bijv. 0.0001
    maker_fee: float | None = None        # fee voor TP (limit); None = zelfde als fee
    bars: int = 0
    results: dict = field(default_factory=dict)   # rr(str) -> {"r", "exit", "reason", "bars"}

    @property
    def d(self) -> int:
        return 1 if self.side == "long" else -1

    @property
    def risk(self) -> float:
        return abs(self.entry - self.stop)

    def target(self, rr: float) -> float:
        return self.entry + self.d * rr * self.risk

    @property
    def done(self) -> bool:
        return all(str(rr) in self.results for rr in self.rrs)

    def _close(self, rr: float, exit_px: float, reason: str) -> None:
        gross = self.d * (exit_px - self.entry) / self.risk
        exit_fee = self.fee if reason != "TP" or self.maker_fee is None else self.maker_fee
        net = gross - fee_r(self.entry, exit_px, self.risk, self.fee, exit_fee)
        self.results[str(rr)] = {"r": net, "fee_rate": exit_fee, "exit": exit_px, "reason": reason, "bars": self.bars}

    def step(self, high: float, low: float, close: float) -> None:
        if self.done:
            return
        self.bars += 1
        stop_hit = low <= self.stop if self.d == 1 else high >= self.stop
        stop_px = self.stop * (1 - self.d * self.slippage)
        for rr in self.rrs:
            if str(rr) in self.results:
                continue
            if stop_hit:  # conservatief: stop gaat voor als beide geraakt zijn
                self._close(rr, stop_px, "SL")
                continue
            tp = self.target(rr)
            if (high >= tp) if self.d == 1 else (low <= tp):
                self._close(rr, tp, "TP")
            elif self.bars >= self.max_bars:
                self._close(rr, close * (1 - self.d * self.slippage), "TIMEOUT")

    def outcomes(self) -> dict[float, float]:
        return {float(k): v["r"] for k, v in self.results.items()}

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Tracker":
        return cls(**d)
