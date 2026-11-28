"""EmaBotBTC - command line.

  python main.py live                 # paper trading live (draait door, elke 5m candle)
  python main.py live --once          # één keer verwerken en stoppen (handig voor cron)
  python main.py backtest --days 60   # strategie + leren testen op historische data
  python main.py backtest --days 90 --warm-start   # en de lessen meenemen naar live
  python main.py stats                # resultaten en wat het model geleerd heeft
  python main.py optimize --apply     # beste strategie-variant zoeken en toepassen
"""

from __future__ import annotations

import argparse
import logging

from emabot.agent import Agent
from emabot.config import Config
from emabot.journal import Journal
from emabot.report import print_report
from emabot.runner import run_backtest, run_live, run_optimize


def main() -> None:
    ap = argparse.ArgumentParser(description="EMA9/EMA21 pullback paper-trading agent")
    ap.add_argument("--config", help="pad naar config.json (standaard ./config.json indien aanwezig)")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_live = sub.add_parser("live", help="live paper trading")
    p_live.add_argument("--once", action="store_true", help="één ronde en stoppen")

    p_bt = sub.add_parser("backtest", help="backtest op historische data")
    p_bt.add_argument("--days", type=int, default=60)
    p_bt.add_argument("--warm-start", action="store_true",
                      help="leervoorbeelden uit de backtest meenemen naar de live database")

    sub.add_parser("stats", help="toon resultaten van live paper trading")

    p_opt = sub.add_parser("optimize", help="beste strategie-variant zoeken (train/test-splitsing)")
    p_opt.add_argument("--days", type=int, default=365)
    p_opt.add_argument("--test-days", type=int, default=90, help="laatste x dagen alleen voor controle")
    p_opt.add_argument("--apply", action="store_true", help="beste variant opslaan in config.json")

    args = ap.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    cfg = Config.load(args.config)

    if args.cmd == "live":
        run_live(cfg, once=args.once)
    elif args.cmd == "backtest":
        if not args.verbose:
            logging.getLogger("emabot.agent").setLevel(logging.WARNING)
        run_backtest(cfg, args.days, warm_start_live=args.warm_start)
    elif args.cmd == "optimize":
        run_optimize(cfg, args.days, args.test_days, args.apply, args.config)
    elif args.cmd == "stats":
        j = Journal(cfg.db_path)
        agent = Agent(cfg, j, source="live")
        print_report(j, cfg, "live", agent.balance)
        if agent.position:
            tr = agent.position["tracker"]
            print(f"Open positie: {tr.side.upper()} @ {tr.entry:.1f}  SL {tr.stop:.1f}  TP {tr.target(tr.rrs[0]):.1f}")


if __name__ == "__main__":
    main()
