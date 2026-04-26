# BTC 15-min Predictor — A Negative Result, Carefully

A Python project that builds, backtests, and **honestly disproves** a Bitcoin short-window directional predictor. Started as a Coinbase prediction-markets trading bot, pivoted twice as the API surface and the data both refused to cooperate, and ended at a rigorous diagnostic that disproved its own apparent edge.

The interesting result isn't the 72.3% hit rate it appeared to achieve — it's the diagnostic that proved that 72.3% was a **clock, not a model**.

## TL;DR

| | |
|---|---|
| Apparent backtest hit rate | **72.3%** (logistic, 7-day, 202-sample test) |
| Trivial baseline (sign of price-at-lock vs price-at-start) | **80.6%** (theoretical Brownian motion: 80.4%) |
| Logistic vs trivial baseline | **−6.4 pp** — model *underperforms* simple sign comparison |
| Residual prediction (post-lock 5 min only) | **58.4%** (marginal mean-reversion signal) |

The "edge" was an artifact of locking decisions 10 minutes into a 15-minute period — at lock time, two-thirds of the path is already realized, so any predictor that observes the realized state inherits an ~80% hit rate from timing alone. The actual predictive content of the engineered features is a small mean-reversion signal worth ~58% on the residual move — almost certainly not enough to beat Polymarket's spread + fees.

## What's in this repo

```
coinbase-predictions-poc/
├── src/
│   ├── coinbase.py        # async REST client (spot + 1m / 15m candles)
│   ├── chainlink.py       # raw JSON-RPC reader for Chainlink BTC/USD on Polygon,
│   │                      # with multi-RPC rotation + exponential-search round walking
│   ├── predictor.py       # Sample, feature extraction, BaselineThreshold + LogisticModel
│   ├── store.py           # SQLite persistence for live-locked predictions
│   ├── backtest.py        # historical replay + diagnostic battery
│   └── tui.py             # Textual TUI: live spot, Chainlink price, EMA predictors
├── verify_api.py          # one-shot: confirms Coinbase CDP credentials work
├── requirements.txt
├── .env.example
└── README.md
```

## Live TUI

`python -m src.tui` launches a two-tab terminal app:

- **Live tab** — Coinbase BTC-USD spot at 1 Hz, Chainlink BTC/USD on Polygon every 30 s, with the spread between them shown live (this is where you can watch Polymarket's "Price To Beat" diverge from your exchange feed in real time).
- **15-min tab** — current period countdown, three rolling predictors (10-tick, short EMA, medium EMA), the synthetic prediction-market signal (last N closes vs previous 15-min close, EMA-weighted), and a history table of the last 16 fifteen-minute closes with HIT/MISS scoring against locked predictions.

The bot locks one prediction per 15-min period at the 5-min-remaining mark, persisted to `data/poc.db`, and scores it when the period closes — using **Chainlink prices for both the reference and the resolution**, matching how Polymarket actually settles its BTC up/down markets.

## The pivot story (this is the interesting part)

### Pivot 1: Coinbase doesn't expose prediction markets via API

Original goal: trade 15-minute BTC YES/NO event contracts on Coinbase. `verify_api.py` confirms what `src/backtest.py` later confirms more rigorously: Coinbase Advanced Trade API has only `SPOT` and `FUTURE` product types. Asking for `EVENT`, `PREDICTION`, or `BINARY` returns HTTP 400. The shortest-duration BTC contract on Coinbase Derivatives is a monthly future. **No 15-minute event contracts exist on this API.**

### Pivot 2: Build a synthetic predictor against Polymarket's resolution

Polymarket's BTC up/down markets resolve on **Chainlink BTC/USD on Polygon**, not Coinbase. So the project pivoted to:

1. Predicting whether the next 15-min Coinbase candle close will be above or below the previous one (the same question Polymarket asks).
2. Aligning the predictor's reference price with Chainlink (not Coinbase) so the locked predictions are scored exactly the way Polymarket would settle them.

`src/chainlink.py` does this without any Web3 dependency — raw JSON-RPC `eth_call`, manual ABI decode, with multi-RPC rotation and exponential-search round walking that can backtest months of historical Chainlink rounds in minutes.

### Pivot 3: The headline number was a clock, not a model

The first 7-day backtest produced a 72.3% hit rate that *looked* like alpha. Then external review pointed out the obvious thing I'd missed: **at lock time we've observed 10 of the 15 minutes, and Brownian-motion theory gives the trivial sign-comparison baseline a hit rate of `½ + arcsin(√(2/3))/π ≈ 80.4%`**.

I added a diagnostic that computes that naive baseline on the same test set, plus a "residual logistic" that tries to predict only the post-lock 5 minutes. Result:

```
naive_pred (full backtest):    540/670 = 80.6%   ← matches BM theory to 0.2pp
naive_pred (test set only):    157/202 = 77.7%
whole-period logistic:         144/202 = 71.3%   ← UNDERPERFORMS naive by 6.4pp
residual logistic:             118/202 = 58.4%   ← marginally above 50% chance
```

The whole-period logistic was a noisier proxy for the trivial sign comparison. The features (`direction_ratio`, `z_mean`, `volume_imbalance`, `range_mean`) added negative value vs. just observing realized state. The only genuine predictive content is a small mean-reversion signal in the residual — far below what's needed to clear Polymarket's ~3-5% round-trip cost.

## Quick start

Requires Python 3.11+ and a Coinbase Developer Platform read-only API key.

```bash
git clone <this repo>
cd coinbase-predictions-poc

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env: paste your CDP_API_KEY_NAME and CDP_PRIVATE_KEY (read-only is fine)

# Step 0 — confirm you can talk to Coinbase
python verify_api.py

# Live TUI
python -m src.tui

# Backtest with diagnostic battery (~3-5 min for 7 days; downloads
# Coinbase 1-min candles + walks Chainlink rounds via free public RPCs)
python -m src.backtest --hours 168 --train-frac 0.7
```

The TUI uses public Coinbase endpoints for spot data, so the API key is technically unused by the live bot today — it's wired in for the next iteration where we'd evolve toward live trading. The credentials never leave your machine; `.env` is gitignored.

## Methodology details

**Reference and resolution prices**: Chainlink BTC/USD aggregator on Polygon mainnet (`0xc907E116054Ad103354f2D350FD2514433D57F6f`). Read via free public RPCs (`polygon.publicnode.com`, `polygon-bor-rpc.publicnode.com`, `polygon.drpc.org`) with rotation + exponential backoff. Historical rounds are found via exponential search over round IDs (~log₂ N RPC calls) and binary refinement, with parallel batched fetching for backtests covering thousands of rounds.

**Lock timing**: predictions are committed at 5 minutes remaining in each 15-min period (i.e., 10 minutes after period start). This is intentionally informative-but-costly: more data = better predictions, but less time to actually act on them in a real trading scenario.

**Features extracted at lock time**: the last 15 one-minute Coinbase candles ending at lock_ts.
- `direction_ratio` — EMA-weighted ratio of closes above the reference price (5-min half-life)
- `z_mean` — EMA-weighted relative price displacement
- `volume_imbalance` — directionally-weighted volume share
- `range_mean` — EMA-weighted intra-candle range
- (Per-candle weights: `2^(-(n-1-i) / halflife_minutes)`.)

**Models compared**:
- `BaselineThreshold` — `OVER` if `direction_ratio > 0.5`, else `UNDER`
- `LogisticModel` — L2-regularized scikit-learn logistic regression on the four features above

**Validation**:
- 70/30 chronological train/test split (no peeking)
- Walk-forward cross-validation supported in the backtest (`run_backtest`'s `walk_forward()`)
- Regime split: hit rate broken down by absolute realized move size (small vs. large)
- The diagnostic battery computes the naive baseline and residual model on the same test set so the apparent hit rate is contextualized against trivial timing alone

## Honest reading of the result

The 72.3% headline number is not predictive skill. It's the cost of asking the wrong question.

- **Asking "will the period close above the start?"** is largely answered by realized state at lock time.
- **Asking "will the post-lock 5 minutes go up or down?"** — the only thing not yet known — yields ~58% on a logistic with a small mean-reversion signal.
- **Beating a real prediction market** requires `our_prob` to differ from `market_prob` by more than the spread you'd cross. Without historical Polymarket orderbook data (which this project does not collect), there is no way to know whether the small residual edge clears the cost of trading.

The honest next step for this project would be to **collect Polymarket BTC up/down orderbook history** at 5-min-remaining marks, compare `our_prob` to `market_prob`, and measure expected value per trade after fees. Until then, every model improvement is theater.

## What I'd build differently next time

- Pre-register the diagnostic baseline before measuring the model. The naive sign-comparison ceiling should be the first thing computed, not the last.
- Walk-forward cross-validation as the default validation, not a single chronological split.
- Test on multiple non-overlapping historical windows to control for regime effects before drawing any conclusion.
- Don't stack feature engineering before validating that the simplest possible baseline is beaten.

## Tech stack

- **Python 3.11+**, asyncio
- **Textual** for the TUI
- **httpx** for async HTTP (Coinbase REST + Polygon JSON-RPC)
- **PyJWT + cryptography** for ES256 JWT signing of Coinbase Advanced Trade requests
- **scikit-learn + numpy** for the logistic regression
- **SQLite** (stdlib) for live prediction persistence
- No Web3 / web3.py dependency — Chainlink calls are raw JSON-RPC with manual ABI decoding

## License

MIT — see [LICENSE](LICENSE).
