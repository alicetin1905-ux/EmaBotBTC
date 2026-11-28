import math

import numpy as np
import pandas as pd
import pytest

from emabot.agent import Agent
from emabot.broker import Tracker
from emabot.config import Config
from emabot.indicators import ema
from emabot.journal import Journal
from emabot.learner import Learner
from emabot import strategy
from emabot.strategy import FEATURE_NAMES

M5, M15 = 300_000, 900_000


# ------------------------------------------------------------------ helpers
def candles(closes, step, start=1_700_000_000_000, wick=0.0):
    closes = np.asarray(closes, dtype=float)
    opens = np.concatenate([[closes[0]], closes[:-1]])
    df = pd.DataFrame({
        "open_time": start + np.arange(len(closes)) * step,
        "open": opens,
        "high": np.maximum(opens, closes) + wick,
        "low": np.minimum(opens, closes) - wick,
        "close": closes,
        "volume": 10.0,
    })
    df["close_time"] = df["open_time"] + step
    return df


def synthetic_market(n5=3000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n5)
    closes = 60000 + 3000 * np.sin(t / 400) + np.cumsum(rng.normal(0, 25, n5))
    df5 = candles(closes, M5, wick=20)
    df5["high"] += rng.uniform(0, 40, n5)
    df5["low"] -= rng.uniform(0, 40, n5)
    df15 = df5.groupby(np.arange(n5) // 3).agg(
        open_time=("open_time", "first"), open=("open", "first"), high=("high", "max"),
        low=("low", "min"), close=("close", "last"), volume=("volume", "sum"))
    df15["close_time"] = df15["open_time"] + M15
    return df5, df15.reset_index(drop=True)


# ------------------------------------------------------------------ indicators
def test_ema_matches_recursive_definition():
    s = pd.Series([1, 2, 3, 4, 5, 4, 3, 2.0])
    alpha, e = 2 / 10, [1.0]
    for x in s[1:]:
        e.append(alpha * x + (1 - alpha) * e[-1])
    assert np.allclose(ema(s, 9), e)


# ------------------------------------------------------------------ broker
def make_tracker(side="long", rrs=(1.0, 2.0)):
    return Tracker(side, 100.0, 99.0 if side == "long" else 101.0, list(rrs), 10, 0.0, 0.0)


def test_long_tp_then_sl():
    tr = make_tracker()
    tr.step(high=101.2, low=99.5, close=101.0)   # TP 1R geraakt
    assert tr.results["1.0"]["reason"] == "TP" and math.isclose(tr.results["1.0"]["r"], 1.0)
    tr.step(high=100.5, low=98.9, close=99.0)    # daarna SL voor 2R
    assert tr.results["2.0"]["reason"] == "SL" and math.isclose(tr.results["2.0"]["r"], -1.0)
    assert tr.done


def test_same_bar_sl_and_tp_assumes_sl():
    tr = make_tracker("short")
    tr.step(high=101.5, low=97.0, close=99.0)
    assert all(v["reason"] == "SL" for v in tr.results.values())


def test_timeout_closes_at_close():
    tr = Tracker("long", 100.0, 99.0, [3.0], 2, 0.0, 0.0)
    tr.step(100.5, 99.5, 100.2)
    tr.step(100.6, 99.6, 100.5)
    assert tr.results["3.0"]["reason"] == "TIMEOUT" and math.isclose(tr.results["3.0"]["r"], 0.5)


def test_fees_reduce_r():
    tr = Tracker("long", 100.0, 99.0, [1.0], 10, 0.0005, 0.0, 0.0002)
    tr.step(101.5, 99.5, 101.0)
    expected = 1.0 - (0.0005 * 100 + 0.0002 * 101) / 1.0
    assert math.isclose(tr.results["1.0"]["r"], expected)


def test_tracker_roundtrip():
    tr = make_tracker()
    tr.step(100.5, 99.5, 100.0)
    assert Tracker.from_dict(tr.to_dict()) == tr


# ------------------------------------------------------------------ strategy
def test_long_pullback_signal_when_candle_pierces_both_emas():
    cfg = Config(max_sl_atr=10)  # synthetische data heeft een heel kleine ATR
    df5 = candles(np.linspace(60000, 62000, 120), M5, wick=5)
    df15 = candles(np.linspace(59000, 62000, 60), M15, start=df5.open_time[0] - 20 * M15, wick=5)
    frame = strategy.prepare(df5, df15, cfg)
    i = len(frame) - 1
    row = frame.iloc[i]
    assert row.trend == 1
    # laatste candle prikt door beide EMA's en sluit erboven
    frame.loc[i, "low"] = min(row.ema_fast, row.ema_slow) - 10
    frame.loc[i, "close"] = max(row.ema_fast, row.ema_slow) + 5
    frame.loc[i, "high"] = frame.loc[i, "close"] + 2
    sig = strategy.detect(frame, i, cfg)
    assert sig is not None and sig.side == "long"
    assert sig.stop < frame.loc[i, "low"]
    assert set(sig.features) == set(FEATURE_NAMES)


def test_no_signal_against_trend():
    cfg = Config()
    df5 = candles(np.linspace(62000, 60000, 120), M5, wick=5)
    df15 = candles(np.linspace(63000, 60000, 60), M15, start=df5.open_time[0] - 20 * M15, wick=5)
    frame = strategy.prepare(df5, df15, cfg)
    i = len(frame) - 1
    row = frame.iloc[i]
    assert row.trend == -1
    # 'long-achtige' candle in een downtrend -> geen signaal
    frame.loc[i, "low"] = min(row.ema_fast, row.ema_slow) - 10
    frame.loc[i, "close"] = max(row.ema_fast, row.ema_slow) + 5
    assert strategy.detect(frame, i, cfg) is None


def test_15m_alignment_uses_only_closed_candles():
    cfg = Config()
    df5, df15 = synthetic_market(300)
    frame = strategy.prepare(df5, df15, cfg)
    assert (frame["t_close_time"].dropna() <= frame.loc[frame["t_close_time"].notna(), "close_time"]).all()


# ------------------------------------------------------------------ learner
def test_learner_learns_to_skip_bad_signals():
    cfg = Config(min_samples=50, half_life=10_000)
    lr = Learner(cfg)
    rng = np.random.default_rng(1)
    for _ in range(400):
        f = {n: float(rng.normal()) for n in FEATURE_NAMES}
        good = f["trend15_spread"] > 0
        lr.add_sample(f, {rr: (0.8 if good else -0.8) + rng.normal(0, 0.3) for rr in cfg.rr_candidates})
    good = dict.fromkeys(FEATURE_NAMES, 0.0) | {"trend15_spread": 2.0}
    bad = dict.fromkeys(FEATURE_NAMES, 0.0) | {"trend15_spread": -2.0}
    assert lr.decide(good).take
    assert not lr.decide(bad).take


def test_learning_phase_observe_only_by_default():
    d = Learner(Config()).decide(dict.fromkeys(FEATURE_NAMES, 0.0))
    assert d.phase == "learning" and not d.take
    d = Learner(Config(trade_during_learning=True)).decide(dict.fromkeys(FEATURE_NAMES, 0.0))
    assert d.take and d.rr == 2.0


# ------------------------------------------------------------------ agent
def test_agent_end_to_end_and_restart_is_identical():
    cfg = Config(min_samples=20, trade_during_learning=True)
    df5, df15 = synthetic_market()
    frame = strategy.prepare(df5, df15, cfg)

    j1 = Journal(":memory:")
    a1 = Agent(cfg, j1, "backtest")
    a1.process(frame)

    # zelfde data in twee delen verwerken met een 'herstart' ertussen
    j2 = Journal(":memory:")
    a2 = Agent(cfg, j2, "backtest")
    a2.process(frame.iloc[:1500].reset_index(drop=True))
    a2 = Agent(cfg, j2, "backtest")          # nieuwe instantie laadt status uit de database
    a2.process(frame)

    assert len(j1.signals()) > 10
    assert len(j1.trades("backtest")) > 0
    assert a1.balance == pytest.approx(a2.balance)
    assert [r["pnl"] for r in j1.trades()] == pytest.approx([r["pnl"] for r in j2.trades()])
    # balans = start + som van pnl
    assert a1.balance == pytest.approx(cfg.starting_balance + sum(r["pnl"] for r in j1.trades()))
