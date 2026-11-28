"""Live paper-trading loop en backtest."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from .agent import WARMUP_BARS, Agent, ts
from .config import Config
from .data import INTERVAL_MS, DataError, MarketData, cached_history
from .journal import Journal
from .report import print_report
from . import strategy

log = logging.getLogger(__name__)


def _frame_since(md: MarketData, cfg: Config, since_ms: int | None):
    """Haalt genoeg 5m + 15m candles op om alles sinds `since_ms` te verwerken (incl. warm-up)."""
    step5, step15 = INTERVAL_MS[cfg.entry_interval], INTERVAL_MS[cfg.trend_interval]
    now = int(time.time() * 1000)
    need5 = 400
    if since_ms is not None:
        need5 = max(need5, (now - since_ms) // step5 + WARMUP_BARS + 50)
    if need5 <= 1400:
        df5 = md.latest(cfg.symbol, cfg.entry_interval, int(need5))
        df15 = md.latest(cfg.symbol, cfg.trend_interval, int(need5 * step5 // step15 + 100))
    else:  # lange onderbreking: geschiedenis pagineren
        start = now - need5 * step5
        df5 = md.history(cfg.symbol, cfg.entry_interval, start)
        df15 = md.history(cfg.symbol, cfg.trend_interval, start - 100 * step15)
    return strategy.prepare(df5, df15, cfg)


def run_live(cfg: Config, once: bool = False) -> None:
    journal = Journal(cfg.db_path)
    agent = Agent(cfg, journal, source="live")
    md = MarketData(cfg.provider)
    step = INTERVAL_MS[cfg.entry_interval]
    log.info("Live paper trading gestart: %s | balans %.2f | %d leervoorbeelden",
             cfg.symbol, agent.balance, agent.learner.n_samples)
    if agent.last_time is None:
        # eerste start: niet het verleden 'traden', begin bij de meest recente candle
        frame = _frame_since(md, cfg, None)
        agent.last_time = int(frame["open_time"].iloc[-2])

    while True:
        try:
            frame = _frame_since(md, cfg, agent.last_time)
            agent.process(frame)
            last = int(frame["open_time"].iloc[-1])
            pos = agent.position
            status = (f"{pos['tracker'].side.upper()} open @ {pos['tracker'].entry:.1f}" if pos else "geen positie")
            log.info("candle %s verwerkt | close %.1f | trend %s %s | %s | balans %.2f | data: %s",
                     ts(last), frame["close"].iloc[-1], cfg.trend_interval,
                     {1: "UP", -1: "DOWN", 0: "-"}[int(frame["trend"].iloc[-1])],
                     status, agent.balance, md.active)
        except DataError as e:
            log.error("Data-fout: %s (opnieuw over 30s)", e)
            if once:
                raise
            time.sleep(30)
            continue
        if once:
            break
        # wachten tot de volgende 5m candle gesloten is (+3s marge)
        now = time.time() * 1000
        nxt = (now // step + 1) * step + 3000
        time.sleep(max(1.0, (nxt - now) / 1000))


def run_backtest(cfg: Config, days: int, warm_start_live: bool = False) -> None:
    md = MarketData(cfg.provider)
    now = int(time.time() * 1000)
    start = now - days * 86_400_000
    step5 = INTERVAL_MS[cfg.entry_interval]
    log.info("Historische data ophalen: %d dagen ...", days)
    df5 = cached_history(md, cfg.symbol, cfg.entry_interval, start - WARMUP_BARS * step5)
    df15 = cached_history(md, cfg.symbol, cfg.trend_interval, start - 100 * INTERVAL_MS[cfg.trend_interval])
    log.info("%d x %s en %d x %s candles (bron: %s)", len(df5), cfg.entry_interval, len(df15),
             cfg.trend_interval, md.active or "lokale cache")
    frame = strategy.prepare(df5, df15, cfg)

    db = Path(cfg.db_path).with_name("backtest.db")
    if db.exists():
        db.unlink()
    journal = Journal(db)
    agent = Agent(cfg, journal, source="backtest")
    agent.process(frame)
    print(f"\nBacktest {ts(int(frame.open_time.iloc[WARMUP_BARS]))} -> {ts(int(frame.open_time.iloc[-1]))} "
          f"(journaal: {db})")
    print_report(journal, cfg, "backtest", agent.balance)

    if warm_start_live:
        live = Journal(cfg.db_path)
        live.db.execute("DELETE FROM signals WHERE source='backtest'")  # oude warm-start vervangen
        n = 0
        for r in journal.signals("backtest"):
            if r["resolved"] != 1:
                continue
            live.db.execute(
                "INSERT INTO signals(source,time,side,features,decision,phase,reason,chosen_rr,expected_r,"
                "model_rr,entry,stop,outcomes,resolved) VALUES('backtest',?,?,?,?,?,?,?,?,?,?,?,?,1)",
                (r["time"], r["side"], r["features"], r["decision"], r["phase"], r["reason"], r["chosen_rr"],
                 r["expected_r"], r["model_rr"], r["entry"], r["stop"], r["outcomes"]))
            n += 1
        live.commit()
        print(f"{n} leervoorbeelden uit de backtest toegevoegd aan {cfg.db_path} (warm start voor live).")


def run_optimize(cfg: Config, days: int, test_days: int, apply: bool, config_path: str | None) -> dict:
    import json

    from .optimize import optimize

    md = MarketData(cfg.provider)
    now = int(time.time() * 1000)
    start = now - days * 86_400_000
    split = now - test_days * 86_400_000
    log.info("Data ophalen: %d dagen (cache in data/cache) ...", days)
    df5 = cached_history(md, cfg.symbol, cfg.entry_interval, start - WARMUP_BARS * INTERVAL_MS[cfg.entry_interval])
    df15 = cached_history(md, cfg.symbol, cfg.trend_interval, start - 100 * INTERVAL_MS[cfg.trend_interval])
    base = strategy.prepare(df5, df15, cfg)
    from .optimize import variants
    train_days, n_var = days - test_days, len(variants(cfg))
    log.info("%d varianten testen | train %s -> %s | test %s -> nu", n_var, ts(start), ts(split), ts(split))
    results = optimize(base, cfg, split, train_days, test_days)

    print(f"\nTop 10 op de TRAIN-periode ({train_days} dagen), met hun resultaat op de ongeziene TEST-periode "
          f"({test_days} dagen). R = gemiddelde per signaal na fees.\n")
    print(f"{'#':>2} {'train R':>8} {'n/dag':>6} {'t':>5} | {'test R':>7} {'n/dag':>6} | RR  | instellingen")
    for k, (params, tr, te) in enumerate(results[:10], 1):
        short = {kk: v for kk, v in params.items() if getattr(Config(), kk) != v}
        print(f"{k:>2} {tr['avg_r']:+8.3f} {tr['per_day']:6.2f} {tr['score']:5.1f} | {te['avg_r']:+7.3f} "
              f"{te['per_day']:6.2f} | {tr['rr']:.1f} | {short}")

    cur = next((r for r in results if all(getattr(cfg, k) == v for k, v in r[0].items())), None)
    if cur:
        print(f"\nHuidige instellingen: train {cur[1]['avg_r']:+.3f}R ({cur[1]['per_day']:.1f}/dag) | "
              f"test {cur[2]['avg_r']:+.3f}R ({cur[2]['per_day']:.1f}/dag)")
    best_params, best_train, best_test = results[0]
    if apply:
        path = config_path or "config.json"
        from pathlib import Path
        existing = json.loads(Path(path).read_text()) if Path(path).exists() else {}
        existing.update(best_params)
        existing["default_rr"] = best_train["rr"]
        Path(path).write_text(json.dumps(existing, indent=2) + "\n")
        print(f"\nBeste variant opgeslagen in {path}")
    return {"params": best_params, "train": best_train, "test": best_test}
