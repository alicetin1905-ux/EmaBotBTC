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
    trend_interval: str = "1h"
    entry_interval: str = "15m"

    # --- Indicatoren ---
    ema_fast: int = 9
    ema_slow: int = 21
    atr_period: int = 14

    # --- Strategie ---
    # Trend op trend_interval (1h): "up" als EMA9 > EMA21 (en close > EMA21 als trend_require_close).
    trend_require_close: bool = True
    min_trend_spread_atr: float = 1.5    # chop-filter: |EMA9-EMA21| op trend-TF minimaal x * ATR
    min_trend_slope_atr: float = 0.0     # chop-filter: EMA21 (trend-TF) moet x * ATR hellen over 3 candles
    # Pullback op entry_interval (15m):
    #   "both" = candle moet door BEIDE EMA's prikken en terug sluiten aan de trendkant
    #   "ema9" = candle hoeft alleen EMA9 te raken en terug te sluiten aan de trendkant
    long_touch: str = "ema9"
    short_touch: str = "ema9"
    require_5m_align: bool = False       # EMA9/EMA21 op de entry-TF moeten ook in trendrichting liggen
    require_fresh_signal: bool = True    # geen signaal als vorige candle ook al signaal gaf
    entry_mode: str = "break"            # market = open volgende candle | break = stop-order voorbij signaalcandle
    break_valid_bars: int = 3            # zo lang blijft een break-order staan
    sl_lookback: int = 5                 # SL voorbij laagste low / hoogste high van laatste n candles
    sl_buffer_atr: float = 0.10          # extra ruimte: buffer * ATR (entry-TF)
    min_sl_pct: float = 0.0040           # minimale stop-afstand (anders eten fees alles op)
    min_sl_action: str = "skip"          # skip = signaal overslaan | widen = stop verbreden tot minimum
    max_sl_atr: float = 3.0              # SL verder dan 3x ATR -> signaal overslaan
    max_bars_in_trade: int = 48          # time-out: 48 x 15m = 12 uur

    # --- Paper account ---
    starting_balance: float = 1_000.0
    risk_per_trade: float = 0.01         # 1% van equity riskeren per trade
    max_leverage: float = 20.0
    taker_fee: float = 0.0005            # 0.05% (Binance futures taker): entry, SL en time-out
    maker_fee: float = 0.0002            # 0.02% (maker): take-profit staat als limit-order klaar
    slippage_bps: float = 1.0            # 0.01% slippage op market orders

    # --- Leren ---
    rr_candidates: list[float] = field(default_factory=lambda: [1.0, 1.5, 2.0, 2.5, 3.0])
    default_rr: float = 2.0              # RR tijdens de leerfase
    min_samples: int = 150               # zo veel afgeronde signalen nodig voordat het model beslist
    trade_during_learning: bool = True   # False = in de leerfase alleen observeren (schaduw-trades)
    learner_mode: str = "auto"           # auto = filter pas aan na bewezen track record | filter | off
    gate_window: int = 100               # track record over de laatste n voorspellingen
    gate_min_approved: int = 20          # minimaal zo veel goedgekeurde signalen in het track record
    gate_margin: float = 0.05            # model-keuzes moeten zo veel R beter zijn dan alles nemen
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
        if self.entry_mode not in ("market", "break"):
            raise ValueError("entry_mode moet 'market' of 'break' zijn")
        if self.min_sl_action not in ("skip", "widen"):
            raise ValueError("min_sl_action moet 'skip' of 'widen' zijn")
        if self.learner_mode not in ("auto", "filter", "off"):
            raise ValueError("learner_mode moet 'auto', 'filter' of 'off' zijn")
        if self.default_rr not in self.rr_candidates:
            raise ValueError("default_rr moet in rr_candidates staan")

    def to_dict(self) -> dict:
        return asdict(self)
