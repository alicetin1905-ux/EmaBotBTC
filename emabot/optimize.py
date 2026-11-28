"""Zoekt de beste strategie-variant met een eerlijke train/test-splitsing.

* Train-periode (bijv. eerste 9 maanden): alle varianten testen, de beste kiezen.
* Test-periode (laatste 3 maanden): die de optimalisatie NOOIT gezien heeft. Alleen deze
  cijfers zeggen iets over hoe de variant het in de toekomst zou kunnen doen.

Elk signaal wordt geëvalueerd zoals een schaduw-trade van de agent (zelfde entry-, SL-,
TP-, time-out- en fee-regels), zonder de beperking van één positie tegelijk.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .broker import fill_entry
from .config import Config
from . import strategy

GRID = {
    "trend_require_close": [True, False],
    "min_trend_spread_atr": [0.0, 0.5, 1.0, 1.5, 2.0],
    "min_trend_slope_atr": [0.0, 0.3],
    "require_5m_align": [False, True],
    "touch": [("both", "ema9"), ("both", "both"), ("ema9", "ema9")],
    "entry_mode": ["market", "break"],
    "min_sl_pct": [0.0025, 0.004, 0.006],
    "min_sl_action": ["skip", "widen"],
    "sl_lookback": [1, 5],
}


def variants(base: Config) -> list[Config]:
    keys = list(GRID)
    out = []
    for combo in itertools.product(*(GRID[k] for k in keys)):
        kw = dict(zip(keys, combo))
        lt, st = kw.pop("touch")
        out.append(replace(base, long_touch=lt, short_touch=st, **kw))
    return out


def params_of(cfg: Config) -> dict:
    keys = [k for k in GRID if k != "touch"] + ["long_touch", "short_touch"]
    return {k: getattr(cfg, k) for k in keys}


# ---------------------------------------------------------------- evaluatie
def evaluate_signals(frame: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Uitkomst (R na fees) per signaal per kandidaat-RR."""
    o, h, l, c = (frame[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    t = frame["open_time"].to_numpy()
    n = len(frame)
    rrs = [float(r) for r in cfg.rr_candidates]
    slip, mb = cfg.slippage_bps / 10_000, cfg.max_bars_in_trade
    sig, stops, trig = frame["sig"].to_numpy(), frame["stop"].to_numpy(), frame["trigger"].to_numpy()
    rows = []
    for i in np.flatnonzero(sig != 0):
        d = int(sig[i])
        p = {"side": "long" if d == 1 else "short", "stop": float(stops[i]), "mode": cfg.entry_mode,
             "trigger": float(trig[i]), "bars_left": cfg.break_valid_bars}
        entry, e = None, None
        for j in range(i + 1, min(n, i + 1 + max(cfg.break_valid_bars, 1))):
            status, px = fill_entry(p, o[j], h[j], l[j], slip)
            if status == "fill":
                entry, e = px, j
                break
            if status == "cancel":
                break
            p["bars_left"] -= 1
        if entry is None:
            continue
        stop = p["stop"]
        risk = d * (entry - stop)
        end = min(e + mb, n)
        hi_w, lo_w = h[e:end], l[e:end]
        sl_hits = np.flatnonzero(lo_w <= stop) if d == 1 else np.flatnonzero(hi_w >= stop)
        ks = sl_hits[0] if len(sl_hits) else None
        full = (end - e) == mb
        res = {"i": i, "time": t[i], "side": d}
        ok = True
        for rr in rrs:
            tp = entry + d * rr * risk
            tp_hits = np.flatnonzero(hi_w >= tp) if d == 1 else np.flatnonzero(lo_w <= tp)
            kt = tp_hits[0] if len(tp_hits) else None
            if ks is not None and (kt is None or ks <= kt):
                ex, fee = stop * (1 - d * slip), cfg.taker_fee
            elif kt is not None:
                ex, fee = tp, cfg.maker_fee
            elif full:
                ex, fee = c[e + mb - 1] * (1 - d * slip), cfg.taker_fee
            else:
                ok = False  # einde data, nog niet afgelopen
                break
            res[rr] = d * (ex - entry) / risk - (cfg.taker_fee * entry + fee * ex) / risk
        if ok:
            rows.append(res)
    return pd.DataFrame(rows, columns=["i", "time", "side"] + rrs)


def summarize(res: pd.DataFrame, rrs: list[float], days: float, rr: float | None = None) -> dict:
    if res.empty:
        return {"n": 0, "per_day": 0.0, "rr": rr, "avg_r": float("nan"), "total_r": 0.0, "score": -1e9}
    means = {r: float(res[r].mean()) for r in rrs}
    rr = rr if rr is not None else max(means, key=means.get)
    x = res[rr].to_numpy()
    sd = float(x.std(ddof=1)) if len(x) > 1 else 1.0
    return {
        "n": len(x),
        "per_day": len(x) / days,
        "rr": rr,
        "avg_r": float(x.mean()),
        "total_r": float(x.sum()),
        "winrate": float((x > 0).mean()),
        "score": float(x.mean() / (sd or 1.0) * math.sqrt(len(x))),   # t-statistiek
    }


_BASE: pd.DataFrame | None = None


def _init(base_frame):
    global _BASE
    _BASE = base_frame


def _run(args):
    cfg, split_ms, train_days, test_days, min_per_day = args
    frame = strategy.add_signals(_BASE, cfg)
    res = evaluate_signals(frame, cfg)
    rrs = [float(r) for r in cfg.rr_candidates]
    train = summarize(res[res.time < split_ms], rrs, train_days)
    if train["per_day"] < min_per_day:
        train["score"] = -1e9
    test = summarize(res[res.time >= split_ms], rrs, test_days, rr=train["rr"])
    return params_of(cfg), train, test


def optimize(base_frame: pd.DataFrame, base: Config, split_ms: int, train_days: float, test_days: float,
             min_per_day: float = 0.3, processes: int = 4) -> list[tuple[dict, dict, dict]]:
    jobs = [(v, split_ms, train_days, test_days, min_per_day) for v in variants(base)]
    with Pool(processes, initializer=_init, initargs=(base_frame,)) as pool:
        out = pool.map(_run, jobs, chunksize=8)
    out.sort(key=lambda r: r[1]["score"], reverse=True)
    return out
