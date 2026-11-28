# EmaBotBTC

Een paper-trading agent voor **BTCUSDT.P** (Binance USDT-M perpetual) die handelt op een
EMA9/EMA21 pullback-strategie en **leert van zijn eigen trades**. Er wordt nooit echt geld
gebruikt: alle orders zijn gesimuleerd, inclusief fees en slippage.

## Strategie

| Stap | Timeframe | Regel |
|---|---|---|
| 1. Trend | 15m | **UP** als EMA9 > EMA21 en close > EMA21 · **DOWN** als EMA9 < EMA21 en close < EMA21 · anders geen trade |
| 2a. Long-entry | 5m | candle prikt omlaag door **beide** EMA's (`low <= min(EMA9, EMA21)`) en sluit weer **boven** beide |
| 2b. Short-entry | 5m | candle prikt omhoog naar **EMA9** (`high >= EMA9`) en sluit weer **onder** beide EMA's |
| 3. Order | 5m | market-entry op de open van de volgende candle |
| 4. Stop-loss | | low (long) / high (short) van de signaalcandle ± 0.1 × ATR |
| 5. Take-profit | | entry ± RR × risico. **RR wordt door het model gekozen** (1.0 – 3.0) |

Alleen signalen in de richting van de 15m trend. Eén positie tegelijk, 1% risico per trade.
Of een candle door beide EMA's moet of alleen EMA9 hoeft te raken, stel je per kant in
(`long_touch` / `short_touch`: `"both"` of `"ema9"`).

## Hoe leert de agent?

1. **Elk signaal wordt gevolgd**, ook als de agent het niet neemt of al in een positie zit
   (een "schaduw-trade"). Voor elke kandidaat-RR (1.0, 1.5, 2.0, 2.5, 3.0) wordt vastgelegd
   hoeveel R het **na fees** opgeleverd zou hebben.
2. Bij elk signaal worden **14 kenmerken** opgeslagen: sterkte en helling van de 15m trend,
   EMA-spread op 5m, candle-body, afwijzingswiek, stop-afstand in ATR, fee-kosten in R,
   volatiliteit, volume, uur van de dag, enz.
3. Per RR wordt een ridge-regressie gefit (kenmerken → verwachte R). Recente trades wegen
   zwaarder, zodat het model zich aanpast als de markt verandert.
4. **Leerfase** (< 150 afgeronde signalen): de agent observeert alleen.
   **Modelfase**: bij elk signaal kiest de agent de RR met de hoogste verwachte R. Ligt die
   onder +0.10R, dan slaat hij de trade over.

Omdat de agent ook leert van signalen die hij niet neemt, hoeft hij in de leerfase niets
te riskeren. Met `backtest --warm-start` leert hij eerst van historische data.

## Installatie

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Gebruik

```bash
# 1. strategie + leren testen op de laatste 90 dagen en de lessen meenemen naar live
python main.py backtest --days 90 --warm-start

# 2. live paper trading (laat dit draaien; verwerkt elke gesloten 5m candle)
python main.py live

# 3. resultaten bekijken (in een tweede terminal)
python main.py stats
```

* `python main.py live --once`: één ronde verwerken en stoppen (geschikt voor cron).
* Stoppen en later opnieuw starten mag: de status (balans, open positie, lopende
  schaduw-trades) staat in `data/emabot.db` en gemiste candles worden ingehaald.
* Instellingen aanpassen: `cp config.example.json config.json` en bewerk `config.json`.
* Tests: `python -m pytest`.

## Data

Publieke API's, geen API-key nodig. `provider: "auto"` probeert eerst **Binance Futures**
(= BTCUSDT.P op TradingView), daarna **OKX BTC-USDT-SWAP** en tot slot Binance spot.
Binance Futures blokkeert sommige landen en datacenters; dan wordt automatisch OKX gebruikt.
Die prijs ligt heel dicht bij de Binance-prijs, maar is niet identiek.

## Eerlijke resultaten (backtest 30 aug – 28 nov 2026, BTC 78k → 60k, via OKX)

| | signalen / trades | gem. R per trade (na fees) |
|---|---|---|
| Alle signalen blind nemen (RR 2) | 1598 | **−0.64 R** |
| Willekeurige entries (controle) | ~1300 | −0.64 R (vóór fees ≈ 0) |
| Gekozen door het model | 44 | **+0.06 R** |
| Paper account (29 trades) | +2.3% | max drawdown 5.7% |

Wat dit betekent:

* **Fees zijn de grootste kostenpost.** De mediane stop is ±0.22%. Dan kost alleen al de
  fee ±0.3–0.45R per trade. Vóór fees had de setup in deze periode ±0R verwachting.
* Het model leerde vooral: **sla trades met een krappe stop over** (`fee_r` heeft het
  sterkste negatieve gewicht) en neem alleen trades met een sterke 15m trend.
* **Let op:** de leer-instellingen (`min_samples`, `half_life`, `min_expected_r`) zijn op
  dezelfde periode gekozen. Bovendien waren 28 van de 29 trades shorts in een dalende markt.
  Dit is **geen bewijs** dat de strategie winstgevend is. Laat hem weken op paper draaien
  voordat je er conclusies aan verbindt.

## Opbouw

```
main.py              command line (live / backtest / stats)
emabot/config.py     alle instellingen
emabot/data.py       candles ophalen (Binance Futures / OKX / Binance spot)
emabot/indicators.py EMA, ATR
emabot/strategy.py   15m trend, 5m pullback-signaal, kenmerken voor het model
emabot/broker.py     paper-positie: SL / TP / time-out, fees, slippage
emabot/learner.py    het lerende model (schaduw-trades -> verwachte R per RR)
emabot/agent.py      verwerkt candles: entries, exits, leren, beslissen
emabot/journal.py    SQLite journaal: signalen, trades, status
emabot/report.py     statistieken
```
