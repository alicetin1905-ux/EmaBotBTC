# EmaBotBTC

Een paper-trading agent voor **BTCUSDT.P** (Binance USDT-M perpetual) die handelt op een
EMA9/EMA21 pullback-strategie en **leert van zijn eigen trades**. Er wordt nooit echt geld
gebruikt: alle orders zijn gesimuleerd, inclusief fees en slippage.

## Strategie (geoptimaliseerde standaardinstellingen: 1h trend, 15m entry)

| Stap | Timeframe | Regel |
|---|---|---|
| 1. Trend | 1h | **UP** als EMA9 > EMA21 en close > EMA21 · **DOWN** omgekeerd |
| 2. Chop-filter | 1h | EMA9 en EMA21 liggen minstens **1.5× ATR** uit elkaar (alleen sterke trends) |
| 3. Pullback | 15m | candle raakt **EMA9** en sluit weer aan de trendkant van beide EMA's |
| 4. Entry | 15m | **stop-order** net boven de high (long) / onder de low (short) van de signaalcandle, 3 candles geldig |
| 5. Stop-loss | | voorbij de laagste low / hoogste high van de laatste 5 candles ± 0.1 × ATR, minimaal **0.40%** |
| 6. Take-profit | | **2R** · time-out na 12 uur |

Eén positie tegelijk. Standaard $1.000 start en 1% risico per trade.
Alle regels zijn instelbaar in `config.json` (zie `config.example.json`). Wil je terug naar
5m/15m, zet dan `trend_interval: "15m"` en `entry_interval: "5m"`.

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
python main.py optimize --days 697 --test-days 150 [--apply]   # varianten opnieuw doorrekenen (gebruikt trend_interval/entry_interval uit config)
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

Data: 1 jan 2025 – 28 nov 2026 (OKX; BTC 94k → 60k).
**Train** = jan 2025 – jun 2026 (hier is gekozen). **Test** = laatste 150 dagen (nooit gezien bij het kiezen).
Gemiddelde R per signaal na fees:

| Variant | Train | Test | Signalen per dag |
|---|---|---|---|
| 5m/15m, oorspronkelijke regels | −0.54 R | −0.62 R | ~17 |
| 5m/15m, beste variant | −0.04 R | −0.10 R | ~0.3 |
| 1h/15m, oorspronkelijke regels | −0.42 R | −0.48 R | ~8 |
| **1h/15m, beste variant (nu standaard)** | **+0.29 R** | **+0.57 R** | ~0.15 |

* **5m/15m:** geen enkele van 2.304 varianten was winstgevend op train. Varianten die in een
  tweede ronde positief leken, bleven op test maar in 23% van de gevallen positief (toeval).
* **1h/15m:** van de 1.450 varianten die op train positief waren, waren er op test **1.282 (88%)
  ook positief**. Dat wijst op meer dan toeval: met minder ruis en ruimere stops wegen de fees
  veel minder zwaar.

**Realistische agent** (één positie tegelijk, $1.000, 1% risico, jan 2025 – nu):
**+16.5%**, 63 trades, winrate 49%, profit factor 1.42, max drawdown 7.4%, langste verliesreeks 5.

**Kanttekeningen:**
* Op train is de variant alleen positief bij een chop-filter van 1.4–1.6 (bij 1.0–1.3 negatief).
  Op test is elk filter vanaf 1.0 positief, dus de testperiode was gunstig voor deze strategie.
* 63 trades in 23 maanden is weinig. Per kwartaal: 4 van de 8 kwartalen waren negatief.
* De variant is gekozen uit 6.912 varianten. Een deel van het resultaat is daardoor waarschijnlijk geluk.
* Het lerende model heeft hier nog te weinig data (~60 signalen per jaar) en staat in de leerfase.

### Risico per trade (1h/15m, $1.000 start)

| Risico/trade | Eindbalans backtest | Max drawdown | Kans op verlies* | Kans op −50%* |
|---|---|---|---|---|
| **1%** | **$1.165** | 7% | 10% | 0% |
| 2% | $1.339 | 15% | 10% | 0% |
| 5% | $1.875 | 35% | 14% | 3% |

\* Monte Carlo: 10.000 keer de trades opnieuw getrokken (bootstrap). Dit gaat ervan uit dat
de toekomst lijkt op de backtest. Met 5% risico en een stop van 0.4% handel je met 12.5× hefboom;
een slechtere periode komt dan hard aan. Begin met 1% en verhoog pas als de paper-resultaten
het bevestigen.

### 5m trend / 15m (vorige standaard), ter vergelijking

$1.000 bij 1% → $922 (−7.8%), bij 5% → $384 (−62%). Bij een strategie zonder edge vergroot
meer risico alleen het verlies.

## Opbouw

```
main.py              command line (live / backtest / stats / optimize)
emabot/config.py     alle instellingen
emabot/data.py       candles ophalen + lokale cache (Binance Futures / OKX / Binance spot)
emabot/indicators.py EMA, ATR
emabot/strategy.py   trend, chop-filter, pullback-signaal, kenmerken voor het model
emabot/broker.py     entry-orders (market / break), SL / TP / time-out, fees, slippage
emabot/learner.py    het lerende model + track record ("eerst bewijzen")
emabot/agent.py      verwerkt candles: entries, exits, leren, beslissen
emabot/optimize.py   grid search met train/test-splitsing
emabot/journal.py    SQLite journaal: signalen, trades, status
emabot/report.py     statistieken
```
