"""Statistieken over trades en over wat de agent geleerd heeft."""

from __future__ import annotations

import json

from .config import Config
from .journal import Journal
from .learner import Learner


def trade_stats(rows, starting_balance: float) -> dict:
    if not rows:
        return {"trades": 0}
    pnls = [r["pnl"] for r in rows]
    rs = [r["r"] for r in rows]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    peak, max_dd, bal = starting_balance, 0.0, starting_balance
    for p in pnls:
        bal += p
        peak = max(peak, bal)
        max_dd = max(max_dd, (peak - bal) / peak)
    return {
        "trades": len(rows),
        "winrate": len(wins) / len(rows),
        "total_pnl": sum(pnls),
        "return_pct": 100 * sum(pnls) / starting_balance,
        "avg_r": sum(rs) / len(rs),
        "total_r": sum(rs),
        "profit_factor": (sum(wins) / -sum(losses)) if losses and sum(losses) < 0 else float("inf"),
        "max_drawdown_pct": 100 * max_dd,
        "longs": sum(1 for r in rows if r["side"] == "long"),
        "shorts": sum(1 for r in rows if r["side"] == "short"),
    }


def signal_stats(rows, cfg: Config) -> dict:
    """Vergelijkt: alle signalen blind nemen (default RR) vs. wat het model koos."""
    resolved = [r for r in rows if r["resolved"] == 1]
    if not resolved:
        return {"signals": len(rows)}
    out = {"signals": len(rows), "resolved": len(resolved)}
    dflt = str(float(cfg.default_rr))

    def avg(xs):
        return sum(xs) / len(xs) if xs else None

    all_r = [json.loads(r["outcomes"])[dflt] for r in resolved]
    out["blind_all_signals_avg_r"] = avg(all_r)
    out["blind_all_signals_total_r"] = sum(all_r)

    model = [r for r in resolved if r["phase"] == "model"]
    if model:
        picked = [json.loads(r["outcomes"])[str(float(r["chosen_rr"]))]
                  for r in model if r["decision"] in ("taken", "blocked")]
        skipped = [json.loads(r["outcomes"])[dflt] for r in model if r["decision"] == "skipped"]
        blind_model_phase = [json.loads(r["outcomes"])[dflt] for r in model]
        out["model_phase_signals"] = len(model)
        out["model_phase_blind_avg_r"] = avg(blind_model_phase)
        out["model_selected_count"] = len(picked)
        out["model_selected_avg_r"] = avg(picked)
        out["model_skipped_count"] = len(skipped)
        out["model_skipped_avg_r_if_taken"] = avg(skipped)
    return out


def _fmt(v):
    if isinstance(v, float):
        return f"{v:,.3f}" if abs(v) < 100 else f"{v:,.2f}"
    return str(v)


def print_report(journal: Journal, cfg: Config, source: str, balance: float | None = None) -> None:
    ts = trade_stats(journal.trades(source), cfg.starting_balance)
    ss = signal_stats(journal.signals(source), cfg)
    print("\n=== PAPER ACCOUNT ({}) ===".format(source))
    if balance is not None:
        print(f"  balans              {balance:,.2f} USDT (start {cfg.starting_balance:,.0f})")
    for k, v in ts.items():
        print(f"  {k:<20}{_fmt(v)}")
    print("\n=== SIGNALEN & LEREN ===")
    for k, v in ss.items():
        print(f"  {k:<32}{_fmt(v) if v is not None else '-'}")

    learner = Learner(cfg)
    for f, o, e, m in journal.resolved_samples():
        learner.add_sample(f, o, e, m)
    s = learner.summary()
    print("\n=== MODEL ===")
    print(f"  leervoorbeelden     {s['n_samples']}  (voorspellen vanaf {cfg.min_samples}, modus {cfg.learner_mode})")
    g = learner.gate()
    if g["n"]:
        print(f"  track record        laatste {g['n']} voorspellingen: model-keuzes {g['approved_mean']:+.3f}R "
              f"(n={g['n_approved']}) vs alles nemen {g['base_mean']:+.3f}R")
    print(f"  filter actief       {'JA' if learner.filter_active() else 'nee'} ({g['why']})")
    if "mean_r_per_rr" in s:
        print("  gem. R per RR       " + "  ".join(f"{rr}:{r:+.3f}" for rr, r in s["mean_r_per_rr"].items()))
        print(f"  beste RR gemiddeld  {s['best_rr_overall']}")
        print("  belangrijkste features (gewicht op verwachte R, + = beter):")
        for name, w in list(s["feature_weights_best_rr"].items())[:6]:
            print(f"    {name:<18}{w:+.3f}")
    print()
