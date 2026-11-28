# EmaBotBTC

Een paper-trading agent voor **BTCUSDT.P** (Binance USDT-M perpetual) die handelt op een
EMA9/EMA21 pullback-strategie en **leert van zijn eigen trades**. Er wordt nooit echt geld
gebruikt: alle orders zijn gesimuleerd, inclusief fees en slippage.

## Strategie (geoptimaliseerde standaardinstellingen)

| Stap | Timeframe | Regel |
|---|---|---|
| 1. Trend | 15m | **UP** als EMA9 > EMA21 en close > EMA21 · **DOWN** omgekeerd |
| 2. Chop-filter | 15m | EMA9 en EMA21 liggen minstens **1× ATR** uit elkaar (anders zijwaarts: niet traden) |
| 3. Pullback | 5m | candle prikt door **beide** EMA's en sluit weer aan de trendkant van beide EMA's |
| 4. Bevestiging | 5m | 5m EMA9/EMA21 liggen ook in trendrichting |
| 5. Entry | 5m | **stop-order** net boven de high (long) / onder de low (short) van de signaalcandle, 3 candles geldig |
| 6. Stop-loss | | voorbij de signaalcandle ± 0.1 × ATR, minimaal **0.25%** (krappere setups worden overgeslagen) |
| 7. Take-profit | | **3R** (3 × het risico) · time-out na 6 uur |

Eén positie tegelijk. Standaard $1.000 start en 1% risico per trade.
Alle regels zijn instelbaar in `config.json` (zie `config.example.json`).

## Hoe leert de agent?

1. **Elk signaal wordt gevolgd**, ook als de agent het niet neemt (een "schaduw-trade").
   Voor elke kandidaat-RR (1.0 t/m 3.0) wordt vastgelegd hoeveel R het **na fees** opleverde.
2. Per signaal worden **14 kenmerken** opgeslagen: trendsterkte, helling, EMA-spread,
   candle-vorm, stop-afstand, fee-kosten, volatiliteit, volume, uur van de dag, enz.
3. Per RR wordt een ridge-regressie gefit (kenmerken → verwachte R). Recente trades wegen zwaarder.
4. **Het model moet zich eerst bewijzen** (`learner_mode: "auto"`):
   * Vanaf 150 signalen voorspelt het model bij elk signaal de verwachte R. De agent blijft dan
     nog alle signalen traden en houdt een **track record** bij.
   * Pas als de signalen die het model goedkeurde in de laatste 100 voorspellingen
     aantoonbaar beter uitpakten dan alles nemen, gaat het filter aan. Vanaf dan kiest het
     model de RR en slaat het slechte setups over.
   * Zakt het track record weer terug, dan gaat het filter weer uit.

`python main.py stats` toont het track record en of het filter aan staat.

## Installatie

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Gebruik

```bash
python main.py backtest --days 365 --warm-start  # backtest + lessen meenemen naar live
python main.py live                              # live paper trading (laten draaien)
python main.py stats                             # resultaten, track record van het model
python main.py optimize --days 697 --test-days 150 [--apply]   # varianten opnieuw doorrekenen
```

* `live --once` verwerkt één ronde en stopt (geschikt voor cron).
* Herstarten mag: balans, open positie en lopende orders staan in `data/emabot.db`.
  Gemiste candles worden ingehaald.
* Historische candles worden lokaal bewaard in `data/cache/`. Alleen de eerste keer duurt
  het downloaden een paar minuten.
* Tests: `python -m pytest`.

## Data

Publieke API's, geen API-key nodig. `provider: "auto"` probeert eerst **Binance Futures**
(= BTCUSDT.P), daarna **OKX BTC-USDT-SWAP** en tot slot Binance spot. Binance Futures blokkeert
sommige landen en datacenters; dan wordt automatisch OKX gebruikt. De OKX-prijs ligt zeer
dicht bij die van Binance, maar is niet identiek.

## Optimalisatie: eerlijke resultaten

Data: 1 jan 2025 – 28 nov 2026 (OKX, 201.000 × 5m candles; BTC 94k → 60k).
**Train** = jan 2025 – jun 2026 (hier is gekozen). **Test** = laatste 150 dagen (nooit gezien bij het kiezen).
Gemiddelde R per signaal na fees:

| Variant | Train | Test | Signalen per dag |
|---|---|---|---|
| Oorspronkelijke regels | −0.54 R | −0.62 R | ~17 |
| **Geoptimaliseerd (nu standaard)** | **−0.04 R** | **−0.10 R** | ~0.3 |

* Van de 2.304 varianten was **geen enkele winstgevend op de trainperiode**. In een tweede
  ronde leken 561 varianten op train positief, maar dat was toeval: op de testperiode bleven
  er maar 130 van over.
* Het lerende model **verbeterde de resultaten niet** in de walk-forward test over 23
  maanden. Daarom mag het nu pas filteren als het zich bewezen heeft.
* De geoptimaliseerde variant verliest ±12× minder per signaal dan de oorspronkelijke,
  maar heeft **geen bewezen edge**: hij is ongeveer break-even na fees.

### Risico per trade ($1.000 start, 180 trades, jan 2025 – nu)

| Risico/trade | Eindbalans backtest | Max drawdown | Kans op verlies* | Kans op −50%* | Kans < $100* |
|---|---|---|---|---|---|
| **1%** | **$922** | 23% | 63% | 1% | 0% |
| 2% | $804 | 43% | 69% | 26% | 0% |
| 5% | $384 | 81% | 79% | 79% | 18% |

\* Monte Carlo: 10.000 keer 177 trades getrokken uit de echte trades (bootstrap).

Bij een strategie zonder bewezen edge vergroot een hoger risico alleen de schommelingen,
niet de verwachte winst. Met 5% risico komen 11 verliezen op rij (dat gebeurde in de
backtest) neer op −43%. Hou het risico op 1% totdat de paper-resultaten over een langere
periode positief zijn.

## Opbouw

```
main.py              command line (live / backtest / stats / optimize)
emabot/config.py     alle instellingen
emabot/data.py       candles ophalen + lokale cache (Binance Futures / OKX / Binance spot)
emabot/indicators.py EMA, ATR
emabot/strategy.py   15m trend, chop-filter, 5m pullback-signaal, kenmerken voor het model
emabot/broker.py     entry-orders (market / break), SL / TP / time-out, fees, slippage
emabot/learner.py    het lerende model + track record ("eerst bewijzen")
emabot/agent.py      verwerkt candles: entries, exits, leren, beslissen
emabot/optimize.py   grid search met train/test-splitsing
emabot/journal.py    SQLite journaal: signalen, trades, status
emabot/report.py     statistieken
```
