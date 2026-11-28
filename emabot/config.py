"""Configuratie van de bot. Alle instellingen kunnen overschreven worden via config.json."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class Config:
    # --- Markt / data ---
    symbol: str = "BTCUSDT"              # BTCUSDT.P = Binance USDT-M perpetual
    provider: str = "auto"               # auto | binance_futures | okx_swap | binance_spot
    trend_interval: str = "15m"
    entry_interval: str = "5m"

    # --- Indicatoren ---
    ema_fast: int = 9
    ema_slow: int = 21
    atr_period: int = 14

    # --- Strategie ---
    # Trend op 15m: "up" als EMA9 > EMA21 en close > EMA21, "down" als omgekeerd.
    # Pullback op 5m:
    #   "both" = candle moet door BEIDE EMA's prikken en terug sluiten aan de trendkant
    #   "ema9" = candle hoeft alleen EMA9 te raken en terug te sluiten aan de trendkant
    long_touch: str = "both"
    short_touch: str = "ema9"
    require_fresh_signal: bool = True    # geen signaal als vorige candle ook al signaal gaf
    sl_buffer_atr: float = 0.10          # SL = signaalcandle low/high +/- buffer * ATR(5m)
    min_sl_pct: float = 0.0010           # SL afstand minimaal 0.10% (anders eten fees alles op)
    max_sl_atr: float = 3.0              # SL verder dan 3x ATR -> signaal overslaan
    max_bars_in_trade: int = 72          # time-out: 72 x 5m = 6 uur

    # --- Paper account ---
    starting_balance: float = 10_000.0
    risk_per_trade: float = 0.01         # 1% van equity riskeren per trade
    max_leverage: float = 20.0
    taker_fee: float = 0.0005            # 0.05% (Binance futures taker): entry, SL en time-out
    maker_fee: float = 0.0002            # 0.02% (maker): take-profit staat als limit-order klaar
    slippage_bps: float = 1.0            # 0.01% slippage op market orders

    # --- Leren ---
    rr_candidates: list[float] = field(default_factory=lambda: [1.0, 1.5, 2.0, 2.5, 3.0])
    default_rr: float = 2.0              # RR tijdens de leerfase
    min_samples: int = 150               # zo veel afgeronde signalen nodig voordat het model beslist
    trade_during_learning: bool = False  # False = in de leerfase alleen observeren (schaduw-trades)
    min_expected_r: float = 0.10         # trade alleen als verwachte R (na fees) hoger is
    ridge_lambda: float = 10.0           # regularisatie (hoger = voorzichtiger model)
    half_life: int = 500                 # recente signalen wegen zwaarder (halfwaardetijd in signalen)
    max_train_samples: int = 1000

    # --- Opslag ---
    db_path: str = "data/emabot.db"

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        cfg = cls()
        if path is None:
            path = Path("config.json")
            if not path.exists():
                return cfg
        data = json.loads(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Onbekende config-sleutels: {sorted(unknown)}")
        for k, v in data.items():
            setattr(cfg, k, v)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        for name in ("long_touch", "short_touch"):
            if getattr(self, name) not in ("both", "ema9"):
                raise ValueError(f"{name} moet 'both' of 'ema9' zijn")
        if self.default_rr not in self.rr_candidates:
            raise ValueError("default_rr moet in rr_candidates staan")

    def to_dict(self) -> dict:
        return asdict(self)
