import json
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

# Vaste test-instellingen (onafhankelijk van de standaardwaarden in config.py)
TEST_BASE = dict(min_sl_pct=0.001, min_trend_spread_atr=0.0, sl_lookback=1, max_sl_atr=10, default_rr=2.0,
                 long_touch="both", short_touch="ema9", entry_mode="market", require_5m_align=False,
                 max_bars_in_trade=72)


def C(**kw):
    return Config(**(TEST_BASE | kw))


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
    cfg = C(max_sl_atr=10, min_sl_pct=0.001, min_trend_spread_atr=0.0)  # synthetisch: kleine ATR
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
    frame = strategy.add_signals(frame, cfg)
    sig = strategy.detect(frame, i, cfg)
    assert sig is not None and sig.side == "long"
    assert sig.stop < frame.loc[i, "low"]
    assert set(sig.features) == set(FEATURE_NAMES)


def test_no_signal_against_trend():
    cfg = C()
    df5 = candles(np.linspace(62000, 60000, 120), M5, wick=5)
    df15 = candles(np.linspace(63000, 60000, 60), M15, start=df5.open_time[0] - 20 * M15, wick=5)
    frame = strategy.prepare(df5, df15, cfg)
    i = len(frame) - 1
    row = frame.iloc[i]
    assert row.trend == -1
    # 'long-achtige' candle in een downtrend -> geen signaal
    frame.loc[i, "low"] = min(row.ema_fast, row.ema_slow) - 10
    frame.loc[i, "close"] = max(row.ema_fast, row.ema_slow) + 5
    frame = strategy.add_signals(frame, cfg)
    assert strategy.detect(frame, i, cfg) is None


def test_15m_alignment_uses_only_closed_candles():
    cfg = C()
    df5, df15 = synthetic_market(300)
    frame = strategy.prepare(df5, df15, cfg)
    assert (frame["t_close_time"].dropna() <= frame.loc[frame["t_close_time"].notna(), "close_time"]).all()


# ------------------------------------------------------------------ learner
def test_learner_learns_to_skip_bad_signals():
    cfg = C(min_samples=50, half_life=10_000, learner_mode="filter")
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


def test_learning_phase():
    d = Learner(C(trade_during_learning=False)).decide(dict.fromkeys(FEATURE_NAMES, 0.0))
    assert d.phase == "learning" and not d.take
    d = Learner(C()).decide(dict.fromkeys(FEATURE_NAMES, 0.0))
    assert d.take and d.rr == 2.0


def _trained(cfg, good_r, bad_r, n=300):
    lr = Learner(cfg)
    rng = np.random.default_rng(2)
    for _ in range(n):
        f = {k: float(rng.normal()) for k in FEATURE_NAMES}
        good = f["trend15_spread"] > 0
        pred = lr.predict(f)
        exp_r, m_rr = (None, None) if pred is None else (max(pred.values()), max(pred, key=pred.get))
        lr.add_sample(f, {rr: (good_r if good else bad_r) + rng.normal(0, 0.3) for rr in cfg.rr_candidates},
                      exp_r, m_rr)
    return lr


def test_auto_gate_turns_on_only_with_proven_track_record():
    cfg = C(min_samples=50, half_life=10_000)
    bad = dict.fromkeys(FEATURE_NAMES, 0.0) | {"trend15_spread": -2.0}
    lr = _trained(cfg, 0.8, -0.8)        # echt voorspelbaar -> filter gaat aan
    assert lr.filter_active()
    assert not lr.decide(bad).take and lr.decide(bad).phase == "model"
    lr = _trained(cfg, -0.2, -0.2)       # niets te voorspellen -> filter blijft uit, alles nemen
    assert not lr.filter_active()
    d = lr.decide(bad)
    assert d.take and d.phase == "observe" and d.rr == 2.0


# ------------------------------------------------------------------ agent
def test_agent_end_to_end_and_restart_is_identical():
    cfg = C(min_samples=20, learner_mode="filter", min_expected_r=-1.0, min_trend_spread_atr=0.0,
                 require_5m_align=False, max_sl_atr=10)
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


# ------------------------------------------------------------------ optimizer
@pytest.mark.parametrize("kw", [
    {"entry_mode": "market", "min_sl_pct": 0.001, "min_trend_spread_atr": 0.0, "require_5m_align": False},
    {"min_trend_spread_atr": 0.3},
    {"entry_mode": "break", "min_sl_action": "widen", "min_sl_pct": 0.003, "sl_lookback": 5},
    {"long_touch": "ema9", "short_touch": "ema9", "min_trend_spread_atr": 0.0, "trend_require_close": False},
])
def test_fast_evaluator_matches_agent_shadow_trades(kw):
    from emabot.optimize import evaluate_signals

    cfg = C(max_sl_atr=10, **kw)
    df5, df15 = synthetic_market(2500, seed=3)
    frame = strategy.prepare(df5, df15, cfg)
    j = Journal(":memory:")
    Agent(cfg, j, "backtest").process(frame)
    agent_out = {r["time"]: json.loads(r["outcomes"]) for r in j.signals() if r["resolved"] == 1}

    fast = evaluate_signals(frame, cfg)
    fast = fast[fast.i >= 60]
    assert len(agent_out) > 5 and len(fast) == len(agent_out)
    for _, row in fast.iterrows():
        a = agent_out[int(row.time)]
        for rr in cfg.rr_candidates:
            assert row[float(rr)] == pytest.approx(a[str(float(rr))])


def test_break_entry_fill_rules():
    from emabot.broker import fill_entry

    p = {"side": "long", "stop": 99.0, "mode": "break", "trigger": 101.0, "bars_left": 2}
    assert fill_entry(p, 100.0, 100.5, 99.5, 0) == ("wait", None)
    assert fill_entry(p, 100.0, 101.5, 99.5, 0) == ("fill", 101.0)
    assert fill_entry(p, 102.0, 102.5, 101.5, 0) == ("fill", 102.0)      # gap boven trigger
    assert fill_entry(p, 100.0, 100.5, 98.5, 0) == ("cancel", None)      # stop eerst
    assert fill_entry(dict(p, bars_left=1), 100.0, 100.5, 99.5, 0) == ("cancel", None)  # verlopen


def test_okx_pagination_has_no_gaps(monkeypatch):
    from emabot import data

    now = 1_700_100_000_000 // M5 * M5

    def fake_get(url, params, retries=3):
        after = params.get("after", now)
        ts_ = [after - k * M5 for k in range(1, params["limit"] + 1)]
        return {"code": "0", "data": [[str(t), "1", "2", "0.5", "1.5", "10", "0.1", "0", "1"] for t in ts_]}

    monkeypatch.setattr(data, "_get", fake_get)
    monkeypatch.setattr(data.time, "time", lambda: now / 1000)
    start = now - 2000 * M5
    df = data.MarketData("okx_swap").history("BTCUSDT", "5m", start, now)
    assert df.open_time.iloc[0] == start
    assert (df.open_time.diff().dropna() == M5).all()
    assert len(df) == 2000
