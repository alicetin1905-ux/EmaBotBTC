"""Candle-data ophalen van publieke exchange API's (geen API-key nodig).

Standaard Binance USDT-M Futures (= BTCUSDT.P op TradingView). Als Binance niet
bereikbaar is (bijv. geo-blokkade) valt 'auto' terug op OKX BTC-USDT-SWAP en daarna
op Binance spot.
"""

from __future__ import annotations

import logging
import time

import pandas as pd
import requests

log = logging.getLogger(__name__)

INTERVAL_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000}
COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "close_time"]

_session = requests.Session()
_session.headers["User-Agent"] = "emabot/0.1"


class DataError(RuntimeError):
    pass


def _get(url: str, params: dict, retries: int = 3) -> object:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = _session.get(url, params=params, timeout=15)
            if r.status_code in (403, 451):
                raise DataError(f"{url} geblokkeerd ({r.status_code}): {r.text[:120]}")
            r.raise_for_status()
            return r.json()
        except DataError:
            raise
        except Exception as e:  # netwerkfout -> opnieuw proberen
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise DataError(f"Request naar {url} mislukt: {last}")


def _frame(rows: list[list], interval: str) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume"])
    df = df.astype({"open_time": "int64", "open": float, "high": float, "low": float,
                    "close": float, "volume": float})
    df["close_time"] = df["open_time"] + INTERVAL_MS[interval]
    df = df.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    return df[COLUMNS]


# ---------------------------------------------------------------- providers
class BinanceFutures:
    name = "binance_futures"
    url = "https://fapi.binance.com/fapi/v1/klines"
    limit = 1500

    def symbol(self, symbol: str) -> str:
        return symbol.replace(".P", "")

    def fetch(self, symbol: str, interval: str, start_ms: int | None, limit: int) -> list[list]:
        params = {"symbol": self.symbol(symbol), "interval": interval, "limit": min(limit, self.limit)}
        if start_ms is not None:
            params["startTime"] = start_ms
        data = _get(self.url, params)
        if isinstance(data, dict):
            raise DataError(f"{self.name}: {data}")
        return [[int(k[0]), k[1], k[2], k[3], k[4], k[5]] for k in data]


class BinanceSpot(BinanceFutures):
    name = "binance_spot"
    url = "https://data-api.binance.vision/api/v3/klines"
    limit = 1000


class OkxSwap:
    name = "okx_swap"
    limit = 100
    _bars = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1H"}

    def symbol(self, symbol: str) -> str:
        s = symbol.replace(".P", "")
        base = s[:-4] if s.endswith("USDT") else s
        return f"{base}-USDT-SWAP"

    def fetch(self, symbol: str, interval: str, start_ms: int | None, limit: int) -> list[list]:
        """OKX geeft nieuwste eerst; we pagineren achteruit met 'after'."""
        inst, bar = self.symbol(symbol), self._bars[interval]
        rows: list[list] = []
        after: int | None = None
        if start_ms is not None:
            # 'after' is exclusief: levert candles start_ms .. start_ms + (limit-1) * interval
            after = start_ms + limit * INTERVAL_MS[interval]
        while len(rows) < limit:
            params = {"instId": inst, "bar": bar, "limit": self.limit}
            if after is not None:
                params["after"] = after
            data = _get("https://www.okx.com/api/v5/market/history-candles", params)
            if data.get("code") != "0":
                raise DataError(f"okx: {data}")
            batch = data["data"]
            if not batch:
                break
            for k in batch:
                # [ts, o, h, l, c, vol(contracts), volCcy(BTC), volQuote, confirm]
                rows.append([int(k[0]), k[1], k[2], k[3], k[4], k[6]])
            after = int(batch[-1][0])
            if start_ms is not None and after <= start_ms:
                break
        if start_ms is not None:
            rows = [r for r in rows if r[0] >= start_ms]
        rows.sort(key=lambda r: r[0])
        return rows[-limit:] if start_ms is None else rows[:limit]


PROVIDERS = {p.name: p for p in (BinanceFutures(), OkxSwap(), BinanceSpot())}
AUTO_ORDER = ["binance_futures", "okx_swap", "binance_spot"]


class MarketData:
    def __init__(self, provider: str = "auto"):
        self.requested = provider
        self.active: str | None = None if provider == "auto" else provider

    def _providers(self) -> list:
        if self.active:
            return [PROVIDERS[self.active]]
        return [PROVIDERS[n] for n in AUTO_ORDER]

    def _call(self, fn):
        errors = []
        for p in self._providers():
            try:
                result = fn(p)
                if self.active != p.name:
                    log.info("Data provider: %s", p.name)
                self.active = p.name
                return result
            except DataError as e:
                errors.append(str(e))
                log.warning("Provider %s faalt: %s", p.name, e)
        if self.requested == "auto":
            self.active = None
        raise DataError("Geen data provider bereikbaar: " + " | ".join(errors))

    def latest(self, symbol: str, interval: str, limit: int = 500, closed_only: bool = True) -> pd.DataFrame:
        """Laatste candles. Met closed_only=True wordt de nog lopende candle weggelaten."""

        df = _frame(self._call(lambda p: p.fetch(symbol, interval, None, limit + 1)), interval)
        if closed_only:
            now_ms = int(time.time() * 1000)
            df = df[df["close_time"] <= now_ms]
        return df.tail(limit).reset_index(drop=True)

    def history(self, symbol: str, interval: str, start_ms: int, end_ms: int | None = None) -> pd.DataFrame:
        """Alle gesloten candles tussen start_ms en end_ms (pagineert automatisch)."""
        end_ms = end_ms or int(time.time() * 1000)
        step = INTERVAL_MS[interval]

        def fn(p):
            out: list[list] = []
            cursor = start_ms
            page = 1500 if p.name == "binance_futures" else (1000 if p.name == "binance_spot" else 300)
            while cursor < end_ms:
                rows = p.fetch(symbol, interval, cursor, page)
                if not rows:
                    break
                out.extend(rows)
                nxt = int(rows[-1][0]) + step
                if nxt <= cursor:
                    break
                cursor = nxt
                if len(rows) < page and p.name != "okx_swap":
                    break
            return out

        df = _frame(self._call(fn), interval)
        df = df[(df["open_time"] >= start_ms) & (df["close_time"] <= end_ms)]
        return df.reset_index(drop=True)


def cached_history(md: MarketData, symbol: str, interval: str, start_ms: int,
                   cache_dir: str = "data/cache") -> pd.DataFrame:
    """Zoals MarketData.history, maar bewaart candles lokaal zodat herhaalde backtests snel zijn."""
    from pathlib import Path

    path = Path(cache_dir) / f"{symbol}_{interval}.csv.gz"
    step = INTERVAL_MS[interval]
    now = int(time.time() * 1000)
    df = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
    parts = [df]
    if df.empty or int(df["open_time"].min()) > start_ms + step:
        end = int(df["open_time"].min()) if not df.empty else now
        parts.append(md.history(symbol, interval, start_ms, end))
    if not df.empty and int(df["close_time"].max()) < now - step:
        parts.append(md.history(symbol, interval, int(df["open_time"].max()) + step, now))
    out = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    out = out.astype({"open_time": "int64", "close_time": "int64"})
    out = out.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out[out["open_time"] >= start_ms].reset_index(drop=True)
