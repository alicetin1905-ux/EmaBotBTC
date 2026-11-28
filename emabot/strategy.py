"""EMA9/EMA21 pullback-strategie.

Standaard: trend op 1h, entry op 15m (instelbaar via trend_interval / entry_interval).

1. Trend (1h):    UP   als EMA9 > EMA21 (en optioneel close > EMA21)
                  DOWN als EMA9 < EMA21 (en optioneel close < EMA21)
   Optioneel chop-filter: EMA's moeten genoeg uit elkaar liggen / EMA21 moet hellen.
2. Entry (15m), alleen in de richting van de trend:
   LONG  - candle prikt omlaag door de EMA's ("both": door beide, "ema9": alleen EMA9)
           en sluit weer boven beide EMA's (afwijzing = pullback voorbij).
   SHORT - candle prikt omhoog door de EMA's en sluit weer onder beide EMA's.
   Optioneel: EMA9/EMA21 op de entry-timeframe moeten ook in trendrichting liggen.
3. Entry: "market" = open van de volgende candle,
          "break"  = stop-order boven de high (long) / onder de low (short) van de signaalcandle.
4. SL: laagste low / hoogste high van de laatste `sl_lookback` candles -/+ buffer * ATR,
   minimaal `min_sl_pct` van de prijs (te krap -> overslaan of verbreden).
5. TP: entry +/- RR * risico, RR door het lerende model gekozen.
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
    trigger: float       # entry-niveau bij entry_mode="break" (anders = close)
    atr: float
    features: dict[str, float]

    @property
    def direction(self) -> int:
        return 1 if self.side == "long" else -1


def prepare(df5: pd.DataFrame, df15: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Indicatoren op beide timeframes; de laatst GESLOTEN 15m candle naast elke 5m candle; signalen."""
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
    d15 = d15[["close_time", "t_ema_fast", "t_ema_slow", "t_atr", "t_slope", "t_close"]]
    d15 = d15.rename(columns={"close_time": "t_close_time"})

    # 5m candle sluit op close_time; gebruik alleen 15m candles die op dat moment al gesloten zijn
    merged = pd.merge_asof(
        d5.sort_values("close_time"),
        d15.sort_values("t_close_time"),
        left_on="close_time",
        right_on="t_close_time",
        direction="backward",
    ).reset_index(drop=True)
    return add_signals(merged, cfg)


def add_signals(f: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Voegt (gevectoriseerd) de kolommen trend, sig (+1/-1/0), stop en trigger toe."""
    f = f.copy()
    tf, ts_, tc, tatr = f["t_ema_fast"], f["t_ema_slow"], f["t_close"], f["t_atr"]
    up = tf > ts_
    down = tf < ts_
    if cfg.trend_require_close:
        up &= tc > ts_
        down &= tc < ts_
    trend = np.where(up, 1, np.where(down, -1, 0))
    f["trend"] = trend

    e9, e21 = f["ema_fast"], f["ema_slow"]
    lo, hi = np.minimum(e9, e21), np.maximum(e9, e21)
    long_ok = (trend == 1) & (f["low"] <= (lo if cfg.long_touch == "both" else e9)) & (f["close"] > hi)
    short_ok = (trend == -1) & (f["high"] >= (hi if cfg.short_touch == "both" else e9)) & (f["close"] < lo)

    # chop-filter op 15m
    spread15 = (tf - ts_).abs() / tatr
    slope15 = trend * f["t_slope"] / tatr
    strong = (spread15 >= cfg.min_trend_spread_atr) & (slope15.fillna(0) >= cfg.min_trend_slope_atr)
    long_ok &= strong
    short_ok &= strong
    if cfg.require_5m_align:
        long_ok &= e9 > e21
        short_ok &= e9 < e21

    raw = pd.Series(np.where(long_ok, 1, np.where(short_ok, -1, 0)), index=f.index)
    if cfg.require_fresh_signal:
        raw = raw.where(raw != raw.shift(1), 0)

    a = f["atr"]
    n = max(int(cfg.sl_lookback), 1)
    lowest = f["low"].rolling(n, min_periods=1).min()
    highest = f["high"].rolling(n, min_periods=1).max()
    stop = np.where(raw == 1, lowest - cfg.sl_buffer_atr * a, highest + cfg.sl_buffer_atr * a)
    if cfg.entry_mode == "break":
        tick = 0.0001 * f["close"]
        trigger = np.where(raw == 1, f["high"] + tick, f["low"] - tick)
    else:
        trigger = f["close"].to_numpy()
    d = raw.to_numpy()
    min_dist = cfg.min_sl_pct * trigger
    dist = d * (trigger - stop)
    if cfg.min_sl_action == "widen":
        too_tight = (d != 0) & (dist < min_dist)
        stop = np.where(too_tight, trigger - d * min_dist, stop)
        dist = d * (trigger - stop)
        valid = dist > 0
    else:
        valid = (dist > 0) & (dist >= min_dist - 1e-9)
    valid &= (dist / a) <= cfg.max_sl_atr
    valid &= a.notna().to_numpy() & (a > 0).to_numpy()
    sig = np.where(valid, d, 0)

    f["sig"] = sig.astype(int)
    f["stop"] = np.where(sig != 0, stop, np.nan)
    f["trigger"] = np.where(sig != 0, trigger, np.nan)
    return f


def detect(frame: pd.DataFrame, i: int, cfg: Config) -> Signal | None:
    """Geeft het signaal van de gesloten candle op index i (uit de kolommen van add_signals)."""
    row = frame.iloc[i]
    d = int(row.sig)
    if d == 0:
        return None
    stop, trigger = float(row.stop), float(row.trigger)
    return Signal(
        time=int(row.open_time),
        side="long" if d == 1 else "short",
        signal_close=float(row.close),
        stop=stop,
        trigger=trigger,
        atr=float(row.atr),
        features=features(row, d, abs(trigger - stop), trigger, cfg),
    )


def signal_indices(frame: pd.DataFrame) -> np.ndarray:
    return np.flatnonzero(frame["sig"].to_numpy() != 0)


def features(row, d: int, sl_dist: float, ref_price: float, cfg: Config) -> dict[str, float]:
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
        "fee_r": (cfg.taker_fee + cfg.maker_fee) * ref_price / sl_dist,
        "vol_pct": 100.0 * a / float(row.close),
        "volume_ratio": math.log(max(vol_ratio, 1e-3)),
        "touched_both": 1.0 if both else 0.0,
        "hour_sin": math.sin(2 * math.pi * hour / 24),
        "hour_cos": math.cos(2 * math.pi * hour / 24),
    }
