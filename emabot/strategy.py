"""EMA9/EMA21 pullback-strategie.

1. Trend op 15m:  UP   als EMA9 > EMA21 en close > EMA21
                  DOWN als EMA9 < EMA21 en close < EMA21
2. Entry op 5m (alleen in de richting van de 15m trend):
   LONG  - candle prikt omlaag door de EMA's (standaard: door BEIDE, low <= min(EMA9, EMA21))
           en sluit weer boven beide EMA's (afwijzing = pullback voorbij).
   SHORT - candle prikt omhoog naar EMA9 (high >= EMA9; of door beide als short_touch="both")
           en sluit weer onder beide EMA's.
   Entry = open van de volgende 5m candle.
   SL    = low (long) / high (short) van de signaalcandle -/+ buffer * ATR.
   TP    = entry +/- RR * risico, waarbij RR door het lerende model gekozen wordt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config
from .indicators import atr, ema

FEATURE_NAMES = [
    "side",            # +1 long, -1 short
    "trend15_spread",  # (EMA9-EMA21)/ATR op 15m, in trade-richting
    "trend15_slope",   # helling EMA21 15m over 3 candles / ATR, in trade-richting
    "spread5",         # (EMA9-EMA21)/ATR op 5m, in trade-richting
    "body_dir",        # candle body / range, positief = candle in trade-richting
    "rejection_wick",  # lengte afwijzingswiek / range
    "close_vs_ema21",  # afstand close tot EMA21 (5m) / ATR, in trade-richting
    "sl_atr",          # stop-afstand in ATR
    "fee_r",           # geschatte fee-kosten in R (krappe stop = hoge fee-kosten)
    "vol_pct",         # ATR(5m) / prijs in %
    "volume_ratio",    # volume / gemiddeld volume 20 candles (log)
    "touched_both",    # 1 als candle door beide EMA's ging
    "hour_sin",
    "hour_cos",
]


@dataclass
class Signal:
    time: int            # open_time van de signaalcandle (ms)
    side: str            # "long" | "short"
    signal_close: float
    stop: float
    atr: float
    features: dict[str, float]

    @property
    def direction(self) -> int:
        return 1 if self.side == "long" else -1


def prepare(df5: pd.DataFrame, df15: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Berekent indicatoren op beide timeframes en zet de laatst GESLOTEN 15m candle naast elke 5m candle."""
    d5 = df5.copy()
    d5["ema_fast"] = ema(d5["close"], cfg.ema_fast)
    d5["ema_slow"] = ema(d5["close"], cfg.ema_slow)
    d5["atr"] = atr(d5, cfg.atr_period)
    d5["vol_avg"] = d5["volume"].rolling(20, min_periods=1).mean()

    d15 = df15.copy()
    d15["t_ema_fast"] = ema(d15["close"], cfg.ema_fast)
    d15["t_ema_slow"] = ema(d15["close"], cfg.ema_slow)
    d15["t_atr"] = atr(d15, cfg.atr_period)
    d15["t_slope"] = d15["t_ema_slow"].diff(3)
    d15["t_close"] = d15["close"]
    up = (d15["t_ema_fast"] > d15["t_ema_slow"]) & (d15["close"] > d15["t_ema_slow"])
    down = (d15["t_ema_fast"] < d15["t_ema_slow"]) & (d15["close"] < d15["t_ema_slow"])
    d15["trend"] = np.where(up, 1, np.where(down, -1, 0))
    d15 = d15[["close_time", "t_ema_fast", "t_ema_slow", "t_atr", "t_slope", "t_close", "trend"]]
    d15 = d15.rename(columns={"close_time": "t_close_time"})

    # 5m candle sluit op close_time; gebruik alleen 15m candles die op dat moment al gesloten zijn
    merged = pd.merge_asof(
        d5.sort_values("close_time"),
        d15.sort_values("t_close_time"),
        left_on="close_time",
        right_on="t_close_time",
        direction="backward",
    )
    merged["trend"] = merged["trend"].fillna(0).astype(int)
    return merged.reset_index(drop=True)


def _raw_signal(row, cfg: Config) -> int:
    """+1 long, -1 short, 0 niets - puur op basis van één candle."""
    trend = int(row.trend)
    if trend == 0 or pd.isna(row.ema_slow):
        return 0
    e9, e21 = row.ema_fast, row.ema_slow
    lo_ema, hi_ema = min(e9, e21), max(e9, e21)
    if trend == 1:
        touched = row.low <= (lo_ema if cfg.long_touch == "both" else e9)
        if touched and row.close > hi_ema:
            return 1
    else:
        touched = row.high >= (hi_ema if cfg.short_touch == "both" else e9)
        if touched and row.close < lo_ema:
            return -1
    return 0


def detect(frame: pd.DataFrame, i: int, cfg: Config) -> Signal | None:
    """Kijkt of de gesloten candle op index i een entry-signaal geeft."""
    row = frame.iloc[i]
    d = _raw_signal(row, cfg)
    if d == 0:
        return None
    if cfg.require_fresh_signal and i > 0 and _raw_signal(frame.iloc[i - 1], cfg) == d:
        return None

    a = float(row.atr)
    if not a or math.isnan(a):
        return None
    if d == 1:
        stop = float(row.low) - cfg.sl_buffer_atr * a
        sl_dist = float(row.close) - stop
    else:
        stop = float(row.high) + cfg.sl_buffer_atr * a
        sl_dist = stop - float(row.close)
    if sl_dist <= 0 or sl_dist / row.close < cfg.min_sl_pct or sl_dist / a > cfg.max_sl_atr:
        return None

    return Signal(
        time=int(row.open_time),
        side="long" if d == 1 else "short",
        signal_close=float(row.close),
        stop=stop,
        atr=a,
        features=features(row, d, sl_dist, cfg),
    )


def features(row, d: int, sl_dist: float, cfg: Config) -> dict[str, float]:
    rng = max(float(row.high - row.low), 1e-9)
    a = float(row.atr)
    t_atr = float(row.t_atr) if not pd.isna(row.t_atr) and row.t_atr else a
    body = float(row.close - row.open)
    if d == 1:
        wick = float(min(row.open, row.close) - row.low)
    else:
        wick = float(row.high - max(row.open, row.close))
    e9, e21 = row.ema_fast, row.ema_slow
    both = (row.low <= min(e9, e21) and row.high >= max(e9, e21))
    hour = (int(row.open_time) // 3_600_000) % 24
    vol_ratio = float(row.volume) / float(row.vol_avg) if row.vol_avg else 1.0
    slope = 0.0 if pd.isna(row.t_slope) else float(row.t_slope)
    return {
        "side": float(d),
        "trend15_spread": d * float(row.t_ema_fast - row.t_ema_slow) / t_atr,
        "trend15_slope": d * slope / t_atr,
        "spread5": d * float(e9 - e21) / a,
        "body_dir": d * body / rng,
        "rejection_wick": wick / rng,
        "close_vs_ema21": d * float(row.close - e21) / a,
        "sl_atr": sl_dist / a,
        "fee_r": (cfg.taker_fee + cfg.maker_fee) * float(row.close) / sl_dist,
        "vol_pct": 100.0 * a / float(row.close),
        "volume_ratio": math.log(max(vol_ratio, 1e-3)),
        "touched_both": 1.0 if both else 0.0,
        "hour_sin": math.sin(2 * math.pi * hour / 24),
        "hour_cos": math.cos(2 * math.pi * hour / 24),
    }
